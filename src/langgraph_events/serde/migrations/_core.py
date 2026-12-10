"""Event-identity migrations for ``NamespaceAwareSerde``.

Migrations are ordered, idempotent rewrites of the encoded
``(module, qualname, kwargs)`` tuple. They run inside the serde's
ext-hook between unpack and revive. The wire format is unchanged from
prior library versions — this is a read-side affordance only. See #70.
"""

import dataclasses
import enum
import functools
import hashlib
import importlib
import itertools
import re
import sys
import typing
from dataclasses import dataclass, fields, is_dataclass
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    NamedTuple,
    Protocol,
    TypeVar,
)

from langgraph_events._event import Event, _iter_nested_events
from langgraph_events._identity import Identity
from langgraph_events._labels import distinct_labels

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Collection,
        Iterable,
        Mapping,
        Sequence,
    )

PROGRAM = "python -m langgraph_events.serde.migrations"
TARGET_PLACEHOLDER = "<module:attr of the MigrationTarget>"

# Local sentinel for "no ``default`` supplied". ``dataclasses.MISSING`` looks
# like the canonical choice but it's special-cased by ``@dataclass`` itself
# to mean "this field has no default" — passing it as the value of
# ``AddField.default`` collides with that contract.
_MISSING: Any = object()


@dataclass(frozen=True)
class RenameEvent:
    """Rewrite ``(old_module, old_qualname)`` to ``(new_module, new_qualname)``.

    Idempotent: if the input tuple does not match, returns it unchanged.
    """

    old_module: str
    old_qualname: str
    new_module: str
    new_qualname: str


@dataclass(frozen=True)
class AddField:
    """Inject a dataclass ``field`` into kwargs for events with this identity.

    Scoped to a specific event identity (``module`` + ``qualname``) so it
    doesn't touch unrelated payloads. The identity decides WHEN it runs:
    name the CURRENT (live) class and it applies AFTER any matching
    :class:`RenameEvent` — the common "class gained a required field"
    case. Name a HISTORIC identity covered by a rename and it applies
    BEFORE the rename, only to payloads written under that exact origin —
    the fan-in case where collapsed origins each pin their own value
    (see ``migrate_from(backfill=...)`` for the decorator form).

    Use ``default`` for immutable values (``str``, ``int``, ``None``,
    tuples). Use ``default_factory`` for anything that could be mutated
    in place by a consumer (``list``, ``dict``, custom objects) — the
    serde invokes it per-read so two migrated payloads never share the
    same object.
    """

    module: str
    qualname: str
    field: str
    default: Any = _MISSING
    default_factory: Callable[[], Any] | None = None

    def __post_init__(self) -> None:
        if (self.default is _MISSING) == (self.default_factory is None):
            raise ValueError(
                f"AddField({self.module}:{self.qualname}, {self.field!r}): "
                f"exactly one of `default` or `default_factory` is required."
            )
        if isinstance(self.default, (list, dict, set, bytearray)):
            raise ValueError(
                f"AddField({self.module}:{self.qualname}, {self.field!r}): "
                f"mutable `default` of type {type(self.default).__name__} "
                f"would be shared across every migrated payload of this "
                f"class. Use `default_factory={type(self.default).__name__}` "
                f"instead."
            )


@dataclass(frozen=True)
class TransformFields:
    """Rewrite the stored kwargs of events with this identity.

    ``transform`` receives a fresh copy of the stored kwargs and returns
    the kwargs the class constructor receives. The return value replaces
    the stored kwargs. It does not merge with them. Use it for a field the
    class dropped, two fields merged into one, or a field whose type
    changed. A :class:`RenameEvent` moves the identity and an
    :class:`AddField` fills a gained field. Neither can remove or reshape
    a stored value.

    The identity picks the stage, the same rule as :class:`AddField`.
    Name a historic identity covered by a rename and the transform is the
    origin stage: it runs BEFORE the rename, only on payloads written
    under that exact origin. Name the live class and the transform is the
    class stage: it runs AFTER any rename, on payloads from every era,
    including payloads the current release writes. A class-stage
    transform must be idempotent: a key it removes is absent on the next
    read. Use ``kw.pop("x", None)``, not ``del kw["x"]``. A transform
    runs before the fills of its stage.
    """

    module: str
    qualname: str
    transform: Callable[[dict[str, Any]], dict[str, Any]]


@dataclass(frozen=True)
class SplitEvent:
    """Build one of several live classes from a stored identity, picked
    by a payload value.

    ``(module, qualname)`` is the stored identity. It stays LIVE: a
    payload the current release writes carries it too. ``select``
    receives a fresh copy of the stored kwargs. It returns ``None`` to
    keep the stored class and kwargs unchanged, or ``(target_class,
    new_kwargs)`` to build ``target_class`` from ``new_kwargs`` instead.
    The class object is the return value, not a string, so an IDE rename
    follows it. ``targets`` lists every class ``select`` can return, for
    validation at serde construction. Any iterable is accepted and
    normalised to a tuple. An empty one is refused here.

    A split runs in the class stage only, keyed on the live identity:
    after the rename and the class-stage :class:`TransformFields`,
    before the fills. The fills applied afterwards are those of the
    RESULTING identity. A split has no inverse, so ``legacy_write=True``
    is refused with one declared.
    """

    module: str
    qualname: str
    select: Callable[[dict[str, Any]], tuple[type, dict[str, Any]] | None]
    targets: Iterable[type]

    def __post_init__(self) -> None:
        # One normalisation point for the decorator, the sugar and the raw
        # op: a list author gets the same op as a tuple author, and the
        # frozen op stays hashable. ``object.__setattr__`` because frozen.
        targets = tuple(self.targets)
        if not targets:
            raise ValueError(
                f"SplitEvent({self.module}:{self.qualname!r}): `targets` must "
                f"list at least one class `select` can return."
            )
        object.__setattr__(self, "targets", targets)


@dataclass(frozen=True)
class MoveValue:
    """The stored value identity ``(old_module, old_name)`` now revives as
    *target*, an enum, a dataclass, a ``NamedTuple`` or a pydantic model.

    The key names the stored source, as a rename key does.
    """

    old_module: str
    old_name: str
    target: type


Operation = RenameEvent | AddField | TransformFields | SplitEvent | MoveValue


@dataclass(frozen=True)
class Migration:
    """A named, ordered group of operations.

    Migrations exist as an authoring grouping — the serde flattens all
    operations across all migrations into lookup tables at construction
    time.

    ``name`` is an optional label used in validation diagnostics. It costs
    nothing to omit and helps when the validator surfaces a collision
    between two hand-authored migrations.
    """

    operations: tuple[Operation, ...]
    name: str = ""

    @classmethod
    def rename(
        cls,
        name: str = "",
        *,
        old_module: str,
        old_qualname: str,
        to: type | None = None,
        new_module: str | None = None,
        new_qualname: str | None = None,
    ) -> Migration:
        """Single-op rename sugar — the common case is one rewrite per
        migration.

        The new (post-rename) identity always names a live class, so pass
        it as ``to=<class>`` for refactor-safety (an IDE rename moves with
        it). ``new_module``/``new_qualname`` remain for the cross-module
        case where the live class can't be imported at authoring time. The
        old identity stays a string — that class is gone.
        """
        new_module, new_qualname = _target_identity(
            "Migration.rename",
            "to",
            ("new_module", "new_qualname"),
            "live target",
            to,
            new_module,
            new_qualname,
        )
        return cls(
            name=name,
            operations=(
                RenameEvent(
                    old_module=old_module,
                    old_qualname=old_qualname,
                    new_module=new_module,
                    new_qualname=new_qualname,
                ),
            ),
        )

    @classmethod
    def add_field(
        cls,
        name: str = "",
        *,
        target: type | None = None,
        module: str | None = None,
        qualname: str | None = None,
        field: str,
        default: object = _MISSING,
        default_factory: Callable[[], Any] | None = None,
    ) -> Migration:
        """Single-op add-field sugar.

        ``name`` labels the migration; ``field`` is the dataclass field
        being added. For the common post-rename fill the target is the
        live class — pass it as ``target=<class>`` for refactor-safety.
        ``module``/``qualname`` remain for a class that can't be imported
        at authoring time, and for the origin-scoped fill keyed on a
        HISTORIC identity (that class is gone — strings are the only
        spelling). Same convention as :class:`AddField` — moving between
        the sugar and the raw form needs no kwarg rename.
        """
        module, qualname = _target_identity(
            "Migration.add_field",
            "target",
            ("module", "qualname"),
            "target",
            target,
            module,
            qualname,
        )
        return cls(
            name=name,
            operations=(
                AddField(
                    module=module,
                    qualname=qualname,
                    field=field,
                    default=default,
                    default_factory=default_factory,
                ),
            ),
        )

    @classmethod
    def transform_fields(
        cls,
        name: str = "",
        *,
        target: type | None = None,
        module: str | None = None,
        qualname: str | None = None,
        transform: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> Migration:
        """Single-op transform sugar.

        ``name`` labels the migration. ``transform`` rewrites the stored
        kwargs. Pass the live class as ``target=<class>`` for the class
        stage. Pass ``module``/``qualname`` for a class that cannot be
        imported at authoring time, and for the origin stage keyed on a
        HISTORIC identity. Same convention as
        :class:`TransformFields` and :meth:`add_field`.
        """
        module, qualname = _target_identity(
            "Migration.transform_fields",
            "target",
            ("module", "qualname"),
            "target",
            target,
            module,
            qualname,
        )
        return cls(
            name=name,
            operations=(
                TransformFields(module=module, qualname=qualname, transform=transform),
            ),
        )

    @classmethod
    def split_event(
        cls,
        name: str = "",
        *,
        source: type | None = None,
        module: str | None = None,
        qualname: str | None = None,
        select: Callable[[dict[str, Any]], tuple[type, dict[str, Any]] | None],
        targets: Iterable[type],
    ) -> Migration:
        """Single-op split sugar.

        ``name`` labels the migration. ``select`` picks the target and
        shapes its kwargs, and ``targets`` lists every class it can
        return. Pass the live source class as ``source=<class>``. Pass
        ``module``/``qualname`` for a class that cannot be imported at
        authoring time. Same convention as :class:`SplitEvent` and
        :meth:`transform_fields`.
        """
        module, qualname = _target_identity(
            "Migration.split_event",
            "source",
            ("module", "qualname"),
            "source",
            source,
            module,
            qualname,
        )
        return cls(
            name=name,
            operations=(
                SplitEvent(
                    module=module, qualname=qualname, select=select, targets=targets
                ),
            ),
        )


def _target_identity(
    method: str,
    cls_kw: str,
    str_kws: tuple[str, str],
    target_noun: str,
    cls: type | None,
    module: str | None,
    qualname: str | None,
) -> tuple[str, str]:
    """Resolve a ``(module, qualname)`` from either a live class or the
    explicit string pair, enforcing "exactly one of the two".

    Shared by ``Migration.rename`` and ``Migration.add_field`` — the only
    differences are the kwarg names and noun in the diagnostics, threaded
    through *method* / *cls_kw* / *str_kws* / *target_noun* so the
    user-facing messages stay identical to the hand-written ones.
    """
    kw1, kw2 = str_kws
    if cls is not None:
        if module is not None or qualname is not None:
            raise ValueError(
                f"{method}: pass either `{cls_kw}=<class>` or "
                f"`{kw1}`/`{kw2}`, not both."
            )
        return cls.__module__, cls.__qualname__
    if module is None or qualname is None:
        raise ValueError(
            f"{method}: provide the {target_noun} as `{cls_kw}=<class>` "
            f"or both `{kw1}` and `{kw2}`."
        )
    return module, qualname


MigrationKind = typing.Literal["rename", "fill", "transform", "split", "move"]
_KINDS: tuple[MigrationKind, ...] = typing.get_args(MigrationKind)
_IDENT = r"[^\W\d]\w*"
_QUALPART = rf"(?:{_IDENT}|<locals>|<lambda>)"
_MODULE = rf"{_IDENT}(?:\.{_IDENT})*"
_QUALNAME = rf"{_QUALPART}(?:\.{_QUALPART})*"
_DIGEST = r"#[0-9a-f]{12}"
_VIA = rf"{_MODULE}:{_QUALNAME}(?:\(\)|{_DIGEST})?"
# One grammar for construction and parse: no part can hold a separator.
_PARTS = {
    "module": re.compile(_MODULE),
    "qualname": re.compile(_QUALNAME),
    "field": re.compile(_IDENT),
    "via": re.compile(_VIA),
}
_LABEL = re.compile(
    rf"(?P<kind>\w+) (?P<module>{_MODULE}):(?P<qualname>{_QUALNAME})"
    rf"(?:\[(?P<field>{_IDENT})\])?(?: via (?P<via>{_VIA}))?"
)


@dataclass(frozen=True, order=True)
class MigrationKey:
    """The natural key of one client read-time operation.

    The serde derives it from its tables. An author never writes it. A
    ``rename`` key names the stored source identity. A ``fill`` key names
    the identity it fills and the ``field``. A ``transform`` or ``split``
    key names the identity and ``via``, the ``module:qualname`` of the
    transform or select callable. A ``move`` key names the stored source
    identity of a value class. The stage is not stored: a key is in the
    origin stage when its identity is a rename source of the same set.
    """

    kind: MigrationKind
    module: str
    qualname: str
    field: str | None = None
    via: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise ValueError(
                f"MigrationKey kind {self.kind!r} is not one of {', '.join(_KINDS)}."
            )
        if (self.field is not None) != (self.kind == "fill"):
            raise ValueError(
                f"MigrationKey {self.kind} {self.module}:{self.qualname}: a field "
                f"must be set for a fill and only for a fill."
            )
        if (self.via is not None) != (self.kind in ("transform", "split")):
            raise ValueError(
                f"MigrationKey {self.kind} {self.module}:{self.qualname}: `via` "
                f"must be set for a transform or a split and only for those."
            )
        for name, pattern in _PARTS.items():
            value = getattr(self, name)
            if value is not None and not pattern.fullmatch(value):
                raise ValueError(
                    f"MigrationKey {self.kind} {self.module}:{self.qualname}: the "
                    f"{name} {value!r} is not a dotted Python name, so its label "
                    f"could not be read back."
                )

    @property
    def anonymous(self) -> bool:
        """True when ``via`` names no stable callable.

        A lambda or a callable object has no name of its own, so a
        replacement reads as the same key. A local function is stable only
        with the digest of the values it captures. Without a digest, a
        captured value has no stable form. Name the callable at module level
        to give it a stable key.
        """
        return self.via is not None and _anonymous_via(self.via)

    @property
    def identity(self) -> Identity:
        """The identity the key is keyed on."""
        return Identity(self.module, self.qualname)

    @property
    def label(self) -> str:
        """``<kind> <module>:<qualname>[<field>] [via <module>:<qualname>]``."""
        label = f"{self.kind} {self.module}:{self.qualname}"
        if self.field is not None:
            label += f"[{self.field}]"
        if self.via is not None:
            label += f" via {self.via}"
        return label

    @classmethod
    def parse(cls, label: str) -> MigrationKey:
        """The key whose :attr:`label` is *label*.

        Raises:
            ValueError: when *label* is not a migration label.
        """
        match = _LABEL.fullmatch(label)
        if match is None or match["kind"] not in _KINDS:
            raise ValueError(_malformed_label(label))
        try:
            return cls(
                typing.cast("MigrationKind", match["kind"]),
                match["module"],
                match["qualname"],
                field=match["field"],
                via=match["via"],
            )
        except ValueError as error:
            raise ValueError(_malformed_label(label)) from error


def _malformed_label(label: str) -> str:
    return (
        f"{label!r} is not a migration label. Expected "
        f"'<kind> <module>:<qualname>[<field>] [via <module>:<qualname>]' "
        f"with a kind of {', '.join(_KINDS)}."
    )


def _anonymous_via(via: str) -> bool:
    """See :attr:`MigrationKey.anonymous`."""
    return (
        "<lambda>" in via
        or via.endswith("()")
        or ("<locals>" in via and "#" not in via)
    )


def _callable_id(fn: Callable[..., Any], _seen: frozenset[int] = frozenset()) -> str:
    """``module:qualname`` of *fn*, with ``#`` and a digest of the values it binds.

    A local function, such as the one a factory returns, gets the digest of
    the values it captures. A ``functools.partial`` gets the digest of its
    function and its arguments, under the name of its function. So a new
    factory argument gives a new key. A bound value with no stable form
    leaves the local function without a digest, which makes its key
    anonymous, and leaves a partial as ``functools:partial()``. A callable
    object is ``module:Class()``.
    """
    seen = _seen | {id(fn)}
    if isinstance(fn, functools.partial):
        inner = _callable_id(fn.func, seen)
        bound = _stable_form((inner, fn.args, fn.keywords), seen)
        if bound is None or _anonymous_via(inner):
            return "functools:partial()"
        return f"{inner.partition('#')[0]}{_digest(bound)}"
    if not hasattr(fn, "__qualname__"):
        owner = type(fn)
        return f"{owner.__module__}:{owner.__qualname__}()"
    via = f"{fn.__module__}:{fn.__qualname__}"
    if "<locals>" not in fn.__qualname__ or "<lambda>" in fn.__qualname__:
        return via
    try:
        captured = tuple(cell.cell_contents for cell in fn.__closure__ or ())
    except ValueError:  # an empty cell: the factory has not bound it yet
        return via
    bound = _stable_form(captured, seen)
    return via if bound is None else f"{via}{_digest(bound)}"


def _digest(form: str) -> str:
    return "#" + hashlib.sha256(form.encode()).hexdigest()[:12]


def _stable_form(value: object, seen: frozenset[int]) -> str | None:
    """A text that is equal for equal *value* in every process, or ``None``.

    Scalars give their ``repr``. A tuple, list, set or dict gives the form
    of each item, sorted for a set and a dict. A class or an enum member
    gives its name. A callable gives :func:`_callable_id`, and is ``None``
    when that id is anonymous. A callable in *seen* captures itself. Any
    other value has no stable form.
    """
    if isinstance(value, (tuple, list, set, frozenset, dict)):
        return _container_form(value, seen)
    if isinstance(value, enum.Enum):
        return f"{_type_name(type(value))}.{value.name}"
    if isinstance(value, type):
        return None if "<locals>" in value.__qualname__ else _type_name(value)
    if callable(value):
        via = None if id(value) in seen else _callable_id(value, seen)
        return None if via is None or _anonymous_via(via) else via
    scalar = value is None or isinstance(value, (bool, int, float, str, bytes))
    return repr(value) if scalar else None


def _container_form(
    value: tuple[Any, ...] | list[Any] | set[Any] | frozenset[Any] | dict[Any, Any],
    seen: frozenset[int],
) -> str | None:
    if isinstance(value, dict):
        items = [_pair_form(k, v, seen) for k, v in value.items()]
    else:
        items = [_stable_form(item, seen) for item in value]
    known = [item for item in items if item is not None]
    if len(known) != len(items):
        return None
    if not isinstance(value, (tuple, list)):
        known.sort()
    return f"{type(value).__name__}({','.join(known)})"


def _pair_form(key: object, value: object, seen: frozenset[int]) -> str | None:
    key_form, value_form = _stable_form(key, seen), _stable_form(value, seen)
    if key_form is None or value_form is None:
        return None
    return f"{key_form}={value_form}"


def _type_name(cls: type) -> str:
    return f"{cls.__module__}:{cls.__qualname__}"


@dataclass(frozen=True)
class MigrationSet:
    """The client read-time migrations of one serde.

    ``keys`` holds one :class:`MigrationKey` per operation. ``renames``
    maps each rename source to its live terminus. lge's own framework
    migrations are never in it.
    """

    keys: frozenset[MigrationKey]
    renames: Mapping[tuple[str, str], tuple[str, str]]

    @property
    def fingerprint(self) -> str:
        """A short name of :attr:`keys`. Equal sets give equal fingerprints."""
        return migration_fingerprint(self.keys)

    def shipped_in(self, previous: frozenset[MigrationKey]) -> frozenset[MigrationKey]:
        """The keys of this set that *previous* also holds.

        A previous key matches as recorded, or moved through :attr:`renames`
        onto the live class. A key whose identity is a rename source in
        *previous* never moves: it names a stored identity on purpose.
        """
        sources = _rename_sources(previous)
        return frozenset(
            match for key in previous for match in self._matches(key, sources)
        )

    def deleted_since(
        self, previous: frozenset[MigrationKey]
    ) -> frozenset[MigrationKey]:
        """The keys of *previous* that no key of this set matches.

        The match rule is the rule of :meth:`shipped_in`.
        """
        sources = _rename_sources(previous)
        return frozenset(key for key in previous if not self._matches(key, sources))

    def _matches(
        self, key: MigrationKey, sources: frozenset[tuple[str, str]]
    ) -> frozenset[MigrationKey]:
        candidates = {key}
        terminus = self.renames.get(key.identity)
        if terminus is not None and key.identity not in sources:
            candidates.add(
                dataclasses.replace(key, module=terminus[0], qualname=terminus[1])
            )
        return frozenset(candidates & self.keys)


def migration_fingerprint(keys: Iterable[MigrationKey]) -> str:
    """``lge-m1-`` and 16 hex digits of the SHA-256 of the sorted labels."""
    labels = "\n".join(sorted(key.label for key in keys))
    return "lge-m1-" + hashlib.sha256(labels.encode()).hexdigest()[:16]


def _rename_sources(keys: frozenset[MigrationKey]) -> frozenset[tuple[str, str]]:
    return frozenset(key.identity for key in keys if key.kind == "rename")


@dataclass(frozen=True)
class MigrationTables:
    """The per-purpose lookup tables one serde reads through.

    :func:`_flatten_and_validate` builds them from a migration list, so
    every table is already validated. Keys are ``(module, qualname)``.
    """

    rename_table: dict[tuple[str, str], tuple[str, str]]
    addfield_table: dict[tuple[str, str], tuple[AddField, ...]]
    origin_addfield_table: dict[tuple[str, str], tuple[AddField, ...]]
    transform_table: dict[tuple[str, str], TransformFields]
    """The class-stage transforms of live event classes."""
    origin_transform_table: dict[tuple[str, str], TransformFields]
    split_table: dict[tuple[str, str], SplitEvent]
    value_move_table: dict[tuple[str, str], type]
    value_transform_table: dict[tuple[str, str], TransformFields]
    """The transforms of value classes that a checkpoint stores by name.
    The value reader runs them on the raw record, before LangGraph builds
    the class."""

    def _named(self) -> tuple[tuple[str, dict[tuple[str, str], Any]], ...]:
        return (
            ("rename", self.rename_table),
            ("AddField", self.addfield_table),
            ("origin AddField", self.origin_addfield_table),
            ("TransformFields", self.transform_table),
            ("origin TransformFields", self.origin_transform_table),
            ("SplitEvent", self.split_table),
            ("MoveValue", self.value_move_table),
            ("value TransformFields", self.value_transform_table),
        )

    def keys(self) -> frozenset[MigrationKey]:
        """One :class:`MigrationKey` per table entry, both stages."""
        fills = itertools.chain(
            *self.addfield_table.values(), *self.origin_addfield_table.values()
        )
        transforms = itertools.chain(
            self.transform_table.values(),
            self.origin_transform_table.values(),
            self.value_transform_table.values(),
        )
        return frozenset(
            (
                *(MigrationKey("rename", *source) for source in self.rename_table),
                *(
                    MigrationKey("fill", op.module, op.qualname, field=op.field)
                    for op in fills
                ),
                *(
                    MigrationKey(
                        "transform",
                        op.module,
                        op.qualname,
                        via=_callable_id(op.transform),
                    )
                    for op in transforms
                ),
                *(
                    MigrationKey(
                        "split", op.module, op.qualname, via=_callable_id(op.select)
                    )
                    for op in self.split_table.values()
                ),
                *(MigrationKey("move", *source) for source in self.value_move_table),
            )
        )

    def with_framework(self, framework: MigrationTables) -> MigrationTables:
        """These client tables plus lge's *framework* tables.

        lge owns the read migrations of its own identities. A client entry
        on one of them is refused, in any table, event or value: a second
        split would be ignored, and a class-stage event transform runs
        before lge's split, so it could drop the field that the split reads.
        """
        owned = {key for _, table in framework._named() for key in table}
        for kind, table in self._named():
            for module, qualname in sorted(table.keys() & owned):
                raise ValueError(
                    f"lge already migrates {module}:{qualname!r} on read. A "
                    f"{kind} of your own on that identity would conflict with "
                    f"it. Declare the migration on a subclass of your own, "
                    f"which has its own identity. See 'Framework events' in "
                    f"docs/event-migrations.md."
                )
        return MigrationTables(
            *(
                {**mine, **theirs}
                for (_, mine), (_, theirs) in zip(
                    self._named(), framework._named(), strict=True
                )
            )
        )

    def refuse_legacy_write(self) -> None:
        """Raise ``ValueError`` when ``legacy_write=True`` cannot invert
        these tables for an old reader."""
        # Origin-scoped fills are the fan-in signal, and a fan-in cannot
        # ride legacy_write: writes would relabel EVERY instance under the
        # oldest historic identity, collapsing the per-origin distinction
        # the fills exist to preserve — and the old releases' classes do
        # not accept the back-filled field anyway.
        if self.origin_addfield_table:
            raise ValueError(
                "legacy_write=True cannot be combined with origin-scoped "
                "back-fills (migrate_from(backfill=...) or AddField keyed "
                "on a historic identity). Drain in-flight threads before "
                "the consolidation cutover, or drop legacy_write and accept "
                "read-only compatibility. See 'Consolidating N classes into "
                "one' in docs/event-migrations.md."
            )
        # A transform has no inverse. A write carries the CURRENT shape of
        # an event or a value, which the old release's class does not
        # accept, and the transform only runs on read.
        if (
            self.transform_table
            or self.origin_transform_table
            or self.value_transform_table
        ):
            raise ValueError(
                "legacy_write=True cannot be combined with a TransformFields "
                "(transform_fields, migrate_from(transform=...) or a "
                "hand-authored TransformFields), on an event or on a value "
                "class. A transform runs on read and has no inverse, so an "
                "old release cannot read what this one writes. Drain "
                "in-flight threads before the cutover, or drop legacy_write "
                "and accept read-only compatibility. See 'Dropping, merging "
                "or retyping a field' in docs/event-migrations.md."
            )
        # A split has no inverse either: an old release has no class for
        # the target, and select only runs on read.
        if self.split_table:
            raise ValueError(
                "legacy_write=True cannot be combined with a SplitEvent "
                "(split_event, Migration.split_event or a hand-authored "
                "SplitEvent). A split runs on read and has no inverse, so an "
                "old release cannot read what this one writes. Drain "
                "in-flight threads before the cutover, or drop legacy_write "
                "and accept read-only compatibility. See 'Splitting one "
                "stored event into two on a payload value' in "
                "docs/event-migrations.md."
            )
        # An old release cannot import the new module, and the write path
        # has no way to name the old one.
        if self.value_move_table:
            raise ValueError(
                "legacy_write=True cannot be combined with a MoveValue or "
                "@migrate_value_from. An old release cannot read the new "
                "module of the value. Drain in-flight threads before the "
                "cutover, or drop legacy_write and accept read-only "
                "compatibility. See 'Moving a value class' in "
                "docs/event-migrations.md."
            )

    def migrate(
        self, module: str, qualname: str, kwargs: dict[str, Any]
    ) -> tuple[str, str, dict[str, Any]]:
        """Run the read-side migration rule and return ``(module, qualname,
        kwargs)`` for the constructor.

        Order: the origin stage (transform, then origin-scoped fills), the
        rename, then the class stage (transform, then split, then
        class-global fills). A transform runs before the fills of its
        stage, and its return value replaces the kwargs. A split can change
        the identity, so the class fills applied after it are those of the
        RESULTING identity. Origin fills run before class fills so the
        precedence is: explicit payload value > origin-scoped fill >
        class-global fill (``setdefault`` never overwrites). An op lives in
        exactly one table — origin keys are rename sources, post keys are
        live identities, disjoint by validation — and each table is read at
        its own stage, so no op is ever applied twice.
        """
        key = (module, qualname)
        kwargs = _transform_kwargs(self.origin_transform_table.get(key), kwargs)
        _inject_addfields(self.origin_addfield_table.get(key, ()), kwargs)
        module, qualname = _resolve_rename(module, qualname, self.rename_table)
        key = (module, qualname)
        kwargs = _transform_kwargs(self.transform_table.get(key), kwargs)
        module, qualname, kwargs = _split_kwargs(
            self.split_table.get(key), module, qualname, kwargs
        )
        _inject_addfields(self.addfield_table.get((module, qualname), ()), kwargs)
        return module, qualname, kwargs


def _flatten_and_validate(
    migrations: Sequence[Migration],
    scope: Mapping[tuple[str, str], type] | None = None,
    values: Mapping[ValueIdentity, type] = MappingProxyType({}),
) -> MigrationTables:
    """Collapse all operations into per-purpose lookup tables.

    Rename ops fold into a direct historic→final map (chain ``A→B→C``
    becomes ``A→C`` and ``B→C``) so reads do a single dict lookup
    regardless of chain depth. AddField ops are bucketed by their target
    identity: a target that is a rename source goes into the origin table
    (applied pre-rename), a live target into the post-rename table.
    TransformFields ops are bucketed the same way, into
    ``(transform_table, origin_transform_table)``. SplitEvent ops have
    the class stage only, so they fill one ``split_table``.

    Validation is intentionally strict — every error here would otherwise
    surface as a ``ValueError`` on first production read, which is the
    worst possible time to discover it. It asks the same "does this
    identity reach a live class?" question the read path asks, so it takes
    the same *scope* map and answers it the same way (see
    :func:`_resolve_identity`); validating import-only would reject a
    chain that terminates on a class the reader resolves perfectly well.

    Raises:
        ValueError: on duplicate rename sources, dead-end chains, cycles,
            shadowing of live classes, or AddField targets that don't
            resolve.
    """
    rename_edges: dict[tuple[str, str], tuple[str, str]] = {}
    # Remember which migration each edge came from so the duplicate-source
    # diagnostic can name the conflicting migrations, not just their targets.
    edge_origin: dict[tuple[str, str], str] = {}
    # AddField ops carry their migration's name for the same reason.
    addfield_ops: list[tuple[AddField, str]] = []
    transform_ops: list[tuple[TransformFields, str]] = []
    split_ops: list[tuple[SplitEvent, str]] = []
    value_moves: list[MoveValue] = []
    for migration in migrations:
        for op in migration.operations:
            if isinstance(op, RenameEvent):
                old_key = (op.old_module, op.old_qualname)
                new_key = (op.new_module, op.new_qualname)
                if old_key in rename_edges and rename_edges[old_key] != new_key:
                    first_label = _migration_label(edge_origin[old_key])
                    second_label = _migration_label(migration.name)
                    raise ValueError(
                        f"Duplicate rename source: {op.old_module}:"
                        f"{op.old_qualname!r} is targeted by both "
                        f"{first_label} → {rename_edges[old_key]!r} and "
                        f"{second_label} → {new_key!r}. Each historic identity "
                        f"may map to at most one successor."
                    )
                rename_edges[old_key] = new_key
                edge_origin[old_key] = migration.name
            elif isinstance(op, AddField):
                addfield_ops.append((op, migration.name))
            elif isinstance(op, TransformFields):
                transform_ops.append((op, migration.name))
            elif isinstance(op, SplitEvent):
                split_ops.append((op, migration.name))
            elif isinstance(op, MoveValue):
                value_moves.append(op)
            else:
                # ``Operation`` is closed by design. Silently ignoring an
                # unknown type hides authoring errors — surface them at
                # construction with a targeted diagnostic.
                raise TypeError(
                    f"Unknown migration operation type "
                    f"{type(op).__name__!r} in {_migration_label(migration.name)}. "
                    f"Expected RenameEvent, AddField, TransformFields, "
                    f"SplitEvent or MoveValue."
                )

    rename_table: dict[tuple[str, str], tuple[str, str]] = {}
    for start in list(rename_edges):
        rename_table[start] = _resolve_chain_terminus(start, rename_edges, scope)

    addfield_table, origin_addfield_table = _bucket_addfields(
        addfield_ops, rename_table, scope
    )
    transform_table, origin_transform_table, value_transform_table = _bucket_transforms(
        transform_ops, rename_table, scope, values
    )
    split_table = _bucket_splits(split_ops, rename_table, scope)
    return MigrationTables(
        rename_table,
        addfield_table,
        origin_addfield_table,
        transform_table,
        origin_transform_table,
        split_table,
        _value_move_table(value_moves),
        value_transform_table,
    )


def _value_move_table(moves: Sequence[MoveValue]) -> dict[tuple[str, str], type]:
    """Key each move on its stored source, and validate it.

    A source can still import the target, because the relabel runs before
    the import. A source that resolves to another class is refused, because
    the move would hide that class.

    Raises:
        ValueError: on an invalid target or source.
    """
    table: dict[tuple[str, str], type] = {}
    for op in moves:
        source = (op.old_module, op.old_name)
        label = f"MoveValue({op.old_module}:{op.old_name!r})"
        if issubclass(op.target, Event):
            raise ValueError(
                f"{label}: the target {op.target.__qualname__} is an event. "
                f"Use @migrate_from for an event."
            )
        try:
            target = ValueIdentity.of(op.target)
        except ValueError as error:
            raise ValueError(f"{label}: {error}") from error
        if source == tuple(target):
            raise ValueError(f"{label} moves onto itself. Remove the move.")
        if table.get(source, op.target) is not op.target:
            raise ValueError(
                f"{label} has two targets: {table[source].__qualname__} and "
                f"{op.target.__qualname__}. Each source maps to one class."
            )
        if Identity(*source).owned_by_library:
            raise ValueError(
                f"{label}: this library owns that module. Do not move its names."
            )
        live = live_value_class(*source)
        if live is not None and live is not op.target:
            raise ValueError(
                f"{label} names another live class, {live.__qualname__}. A move "
                f"would hide that class on read."
            )
        table[source] = op.target
    return table


def _bucket_splits(
    split_ops: Sequence[tuple[SplitEvent, str]],
    rename_table: dict[tuple[str, str], tuple[str, str]],
    scope: Mapping[tuple[str, str], type] | None = None,
) -> dict[tuple[str, str], SplitEvent]:
    """Key SplitEvent ops on their source identity and validate each one.

    A split has the class stage only, so the source must resolve live.
    A rename source never resolves live (the chain walk rejects
    shadowing), so a split keyed on one is refused with a pointer at the
    live target. Every declared target must be an ``Event`` subclass that
    the read path resolves to that same class object, by *scope* or by
    import. One split per identity: the read path runs one, so a second
    would be ignored in silence.
    """
    split_table: dict[tuple[str, str], SplitEvent] = {}
    source: dict[tuple[str, str], str] = {}
    for op, migration_name in split_ops:
        key = (op.module, op.qualname)
        label = (
            f"SplitEvent({op.module}:{op.qualname!r}) in "
            f"{_migration_label(migration_name)}"
        )
        if not callable(op.select):
            raise TypeError(
                f"{label}: `select` must be callable, got {type(op.select).__name__}."
            )
        if key in rename_table:
            live_module, live_qualname = rename_table[key]
            raise ValueError(
                f"SplitEvent source {op.module}:{op.qualname!r} is a rename "
                f"source. A split keys on a live identity, and the rename "
                f"already moves that payload to {live_module}:"
                f"{live_qualname!r}. Declare the split on the live target "
                f"instead: it runs after the rename, on every era."
            )
        if not _resolves(*key, scope=scope):
            raise ValueError(
                f"SplitEvent source {op.module}:{op.qualname!r} does not "
                f"resolve to a live class — by this serde's namespace scope "
                f"or by import. A split keys on the live identity that stays "
                f"stored. Either the module/qualname has a typo, or the class "
                f"was deleted after the migration was authored."
            )
        _refuse_value_target(label, key, scope)
        for target in op.targets:
            _validate_split_target(label, target, scope)
        if key in source:
            raise ValueError(
                f"Duplicate SplitEvent: {op.module}:{op.qualname!r} is split "
                f"{_declared_by(source[key], migration_name)}. Each identity "
                f"may carry at most one split. Compose the cases in one "
                f"select."
            )
        split_table[key] = op
        source[key] = migration_name
    return split_table


def _validate_split_target(
    label: str,
    target: object,
    scope: Mapping[tuple[str, str], type] | None,
) -> None:
    """Refuse *target* unless it is an ``Event`` subclass the read path
    resolves to that same object. The read path builds the class it
    resolves for ``(target.__module__, target.__qualname__)``, so a
    different object there would build a class the author never named.
    """
    name = getattr(target, "__qualname__", repr(target))
    if not (isinstance(target, type) and issubclass(target, Event)):
        raise ValueError(
            f"{label}: SplitEvent target {name} is not an Event subclass. "
            f"`targets` lists the event classes `select` can return."
        )
    try:
        resolved = _resolve_identity(
            target.__module__, target.__qualname__, scope=scope
        )
    except ImportError, AttributeError:
        resolved = None
    if resolved is not target:
        raise ValueError(
            f"{label}: SplitEvent target {target.__module__}:{name} does not "
            f"resolve to that class — by this serde's namespace scope or by "
            f"import. Nest it inside a Namespace passed via namespaces=, or "
            f"pass it directly in events=."
        )


def _bucket_transforms(
    transform_ops: Sequence[tuple[TransformFields, str]],
    rename_table: dict[tuple[str, str], tuple[str, str]],
    scope: Mapping[tuple[str, str], type] | None,
    values: Mapping[ValueIdentity, type],
) -> tuple[
    dict[tuple[str, str], TransformFields],
    dict[tuple[str, str], TransformFields],
    dict[tuple[str, str], TransformFields],
]:
    """Bucket TransformFields ops by target kind and validate each one.

    Returns ``(post_rename_table, origin_table, value_table)``. A target
    that is a rename source goes into the origin table. A live event goes
    into the post-rename table. A value class of *values*, which a
    checkpoint stores by name, goes into the value table. Any other target
    is rejected. The stage is explicit in the table, so a live identity
    with no rename runs its transform once, not once per lookup. One
    transform per identity: the read path runs one per stage, so a second
    would be ignored in silence.
    """
    transform_table: dict[tuple[str, str], TransformFields] = {}
    origin_transform_table: dict[tuple[str, str], TransformFields] = {}
    value_transform_table: dict[tuple[str, str], TransformFields] = {}
    source: dict[tuple[str, str], str] = {}
    for op, migration_name in transform_ops:
        target = (op.module, op.qualname)
        if not callable(op.transform):
            raise TypeError(
                f"TransformFields({op.module}:{op.qualname!r}) in "
                f"{_migration_label(migration_name)}: `transform` must be "
                f"callable, got {type(op.transform).__name__}."
            )
        if target in rename_table:
            bucket = origin_transform_table
        elif (value := values.get(ValueIdentity(*target))) is not None:
            _refuse_fieldless_value(value, op)
            bucket = value_transform_table
        elif _resolves(*target, scope=scope):
            if not _is_event(target, scope):
                raise ValueError(
                    f"TransformFields({op.module}:{op.qualname!r}) names a class "
                    f"that is neither an event nor a value class that this "
                    f"serde stores by name, so the transform would never run. "
                    f"Reach the value class from an event field or a channel "
                    f"type, or pass it in values= of the serde. A class that "
                    f"only a pydantic dump holds has no record: put the "
                    f"transform on the class that holds the dump. "
                    f"{_RESHAPING_A_VALUE}"
                )
            bucket = transform_table
        else:
            raise ValueError(
                f"TransformFields target {op.module}:{op.qualname!r} neither "
                f"resolves to a live class — by this serde's namespace "
                f"scope or by import — nor matches a historic identity "
                f"covered by a rename migration. Either the target was "
                f"deleted after the migration was authored, the "
                f"module/qualname has a typo, or the historic identity is "
                f"missing its @migrate_from / RenameEvent."
            )
        if target in source:
            by = _declared_by(source[target], migration_name)
            raise ValueError(
                f"Duplicate TransformFields: {op.module}:{op.qualname!r} is "
                f"transformed {by}. Each identity may carry at most one "
                f"transform per stage. Compose the steps in one callable."
            )
        bucket[target] = op
        source[target] = migration_name
    return transform_table, origin_transform_table, value_transform_table


_RESHAPING_A_VALUE = (
    "See 'Reshaping the fields of a value class' in docs/event-migrations.md."
)


def _is_root_model(tp: object) -> bool:
    """*tp* is a pydantic ``RootModel``, which stores its root value with
    no field names."""
    return bool(getattr(tp, "__pydantic_root_model__", False))


def _refuse_fieldless_value(value: type, op: TransformFields) -> None:
    """Raise when *value* stores no field names, so no transform can
    reshape it: an enum stores its value only, and a pydantic root model
    stores its root only."""
    where = f"TransformFields({op.module}:{op.qualname!r}): {value.__qualname__}"
    if issubclass(value, enum.Enum):
        raise ValueError(
            f"{where} is an enum. LangGraph stores a member by its value, with "
            f"no field names, so a transform cannot reshape it. To replace a "
            f"member, move or tombstone the enum. {_RESHAPING_A_VALUE}"
        )
    if _is_root_model(value):
        raise ValueError(
            f"{where} is a pydantic root model. LangGraph stores its root "
            f"value, with no field names, so a transform cannot reshape it. "
            f"Put the transform on the class that holds it. {_RESHAPING_A_VALUE}"
        )


def _is_event(
    target: tuple[str, str], scope: Mapping[tuple[str, str], type] | None
) -> bool:
    """The resolvable identity *target* is an event class."""
    found = _resolve_identity(*target, scope=scope)
    return isinstance(found, type) and issubclass(found, Event)


def _refuse_value_target(
    label: str,
    target: tuple[str, str],
    scope: Mapping[tuple[str, str], type] | None,
) -> None:
    """Raise when the live *target* of a fill or a split is not an event:
    the event hook never sees it, so the operation would never run."""
    if not _is_event(target, scope):
        raise ValueError(
            f"{label} names a class that is not an event, so it would never "
            f"run. For a value class, use @transform_fields to add or reshape "
            f"its stored fields. {_RESHAPING_A_VALUE}"
        )


def _declared_by(first_name: str, second_name: str) -> str:
    """The "by ..." clause of a duplicate-operation diagnostic.

    Two blank names would read "by both an unnamed migration and an
    unnamed migration", which names nothing. Say so, and ask for names.
    """
    first_label = _migration_label(first_name)
    second_label = _migration_label(second_name)
    if first_label == second_label:
        return "by two unnamed migrations. Pass name= to each to tell them apart"
    return f"by both {first_label} and {second_label}"


def _bucket_addfields(
    addfield_ops: Sequence[tuple[AddField, str]],
    rename_table: dict[tuple[str, str], tuple[str, str]],
    scope: Mapping[tuple[str, str], type] | None = None,
) -> tuple[
    dict[tuple[str, str], tuple[AddField, ...]],
    dict[tuple[str, str], tuple[AddField, ...]],
]:
    """Bucket AddField ops by target kind and validate each one.

    Returns ``(post_rename_table, origin_table)``. Each op carries the
    name of the migration that declared it, for diagnostics.
    """
    addfield_table: dict[tuple[str, str], list[AddField]] = {}
    origin_addfield_table: dict[tuple[str, str], list[AddField]] = {}
    # (identity, field) → migration name, for the duplicate-fill diagnostic.
    # "source" as in "which migration declared it" — NOT "origin", which in
    # this module means the historic identity a payload was written under.
    fill_source: dict[tuple[tuple[str, str], str], str] = {}
    for op, migration_name in addfield_ops:
        target = (op.module, op.qualname)
        # Rename-table membership decides the bucket BEFORE the resolve
        # probe: a rename source can never resolve live (the chain walk
        # rejects shadowing), so the buckets are disjoint by construction.
        if target in rename_table:
            bucket = origin_addfield_table
            live_identity = rename_table[target]
        elif _resolves(*target, scope=scope):
            _refuse_value_target(
                f"AddField({op.module}:{op.qualname!r}, {op.field!r})", target, scope
            )
            bucket = addfield_table
            live_identity = target
        else:
            raise ValueError(
                f"AddField target {op.module}:{op.qualname!r} neither "
                f"resolves to a live class — by this serde's namespace "
                f"scope or by import — nor matches a "
                f"historic identity covered by a rename migration. Either "
                f"the target was deleted after the migration was authored, "
                f"the module/qualname has a typo, or the historic identity "
                f"is missing its @migrate_from / RenameEvent."
            )
        # A fill naming a field the live class doesn't have would surface
        # as a dataclass TypeError at first production read — catch the
        # typo here instead. ``live_identity`` always resolves: post-rename
        # targets were just probed, origin targets point at a chain
        # terminus ``_resolve_chain_terminus`` already validated. Only
        # ``init=True`` fields count: an ``init=False`` field is not a kwarg
        # the constructor accepts, so a fill on it breaks every read (#172).
        live_cls = _resolve_identity(*live_identity, scope=scope)
        if is_dataclass(live_cls) and op.field not in {
            f.name for f in fields(live_cls) if f.init
        }:
            raise ValueError(
                f"AddField({op.module}:{op.qualname!r}, {op.field!r}) in "
                f"{_migration_label(migration_name)}: the live class "
                f"{live_identity[1]} has no field {op.field!r} — likely a "
                f"typo in the back-fill field name."
            )
        # The read path applies the FIRST fill for a field and silently
        # skips the rest (``setdefault``) — a second fill on the same
        # (identity, field) is always an authoring mistake, and with
        # origin-scoped fills a likely copy-paste one. Same philosophy as
        # the duplicate-rename-source guard above.
        if (key := (target, op.field)) in fill_source:
            first_label = _migration_label(fill_source[key])
            second_label = _migration_label(migration_name)
            raise ValueError(
                f"Duplicate AddField: {op.module}:{op.qualname!r} field "
                f"{op.field!r} is filled by both {first_label} and "
                f"{second_label}. Each (identity, field) pair may carry "
                f"at most one back-fill."
            )
        fill_source[key] = migration_name
        bucket.setdefault(target, []).append(op)

    return (
        {k: tuple(v) for k, v in addfield_table.items()},
        {k: tuple(v) for k, v in origin_addfield_table.items()},
    )


def _resolve_chain_terminus(
    start: tuple[str, str],
    rename_edges: dict[tuple[str, str], tuple[str, str]],
    scope: Mapping[tuple[str, str], type] | None = None,
) -> tuple[str, str]:
    """Walk *start* through *rename_edges* and return the terminus.

    Raises ``ValueError`` with a specific message for each detectable
    failure: trivial self-loop, cycle, dead-end (non-resolvable terminus),
    or shadowing of a currently-live class.
    """
    # Diagnose the trivial cycle (``A → A``) ahead of the chain walk —
    # "Cycle in migration chain" is technically true but misleads. A
    # self-loop is almost always a typo or stale paste; say so directly.
    if rename_edges[start] == start:
        raise ValueError(
            f"Migration source {start[0]}:{start[1]!r} maps to itself "
            f"— a self-loop trivially shadows the live class. Remove "
            f"the RenameEvent, or fix old_qualname/new_qualname if "
            f"the duplication is a typo."
        )
    seen: set[tuple[str, str]] = {start}
    current = start
    while current in rename_edges:
        current = rename_edges[current]
        if current in seen:
            raise ValueError(
                f"Cycle in migration chain starting at "
                f"{start[0]}:{start[1]!r}. Migrations must form a DAG."
            )
        seen.add(current)
    if not _resolves(*current, scope=scope):
        raise ValueError(
            f"Migration chain from {start[0]}:{start[1]!r} terminates at "
            f"{current[0]}:{current[1]!r}, which does not resolve to a "
            f"live class — by this serde's namespace scope or by import. "
            f"Either the chain target was "
            f"renamed/deleted after the migration was authored, or the "
            f"new module/qualname has a typo."
        )
    # Reject migrations whose old name shadows a class that still exists
    # — would silently rewrite live payloads on read.
    if _resolves(*start, scope=scope):
        raise ValueError(
            f"Migration source {start[0]}:{start[1]!r} resolves to a "
            f"currently-live class — reachable through this serde's "
            f"namespace scope, or by import. A rename whose old name is "
            f"still live would shadow it on read. Remove the old class, "
            f"or drop it from namespaces=, before declaring this migration."
        )
    return current


def _migration_label(name: str) -> str:
    """Render a migration's name for diagnostics, with a placeholder for blanks."""
    return f"migration {name!r}" if name else "an unnamed migration"


def live_value_class(module: str, name: str) -> type | None:
    """The class that *module* itself defines under *name*, or ``None``.

    A class that *module* only imports does not count, because the bytes
    that name *module* then depend on an import that nothing records.
    """
    try:
        found = getattr(importlib.import_module(module), name, None)
    except ImportError, AttributeError:
        return None
    if isinstance(found, type) and (found.__module__, found.__name__) == (module, name):
        return found
    return None


class ValueIdentity(NamedTuple):
    """The stored name of a value class: its module and its ``__name__``.

    LangGraph stores ``__name__``, not ``__qualname__``, and revives with
    one ``getattr`` on the module. So a class nested in another class has no
    identity that revives.
    """

    module: str
    name: str

    @classmethod
    def of(cls, value_cls: type) -> ValueIdentity:
        """The identity of *value_cls*.

        Raises:
            ValueError: when the module does not bind *value_cls* under its
                ``__name__``.
        """
        if live_value_class(value_cls.__module__, value_cls.__name__) is value_cls:
            return cls(value_cls.__module__, value_cls.__name__)
        remedy = (
            f"Move {value_cls.__qualname__} to module scope in {value_cls.__module__}."
            if "." in value_cls.__qualname__
            else f"Bind it on module {value_cls.__module__} under the name "
            f"{value_cls.__name__!r}. Alias a parametrized generic at module "
            f"level, for example IntBox = Box[int]."
        )
        raise ValueError(
            f"Its checkpoint identity {value_cls.__module__}."
            f"{value_cls.__name__} does not import. {remedy}"
        )

    @property
    def label(self) -> str:
        """``<module>:<name>``, the form every message and report uses."""
        return f"{self.module}:{self.name}"


def _resolve_identity(
    module: str,
    qualname: str,
    *,
    scope: Mapping[tuple[str, str], type] | None = None,
) -> Any:  # noqa: ANN401 - returns whatever the qualname names; a caller checks or calls it
    """Resolve an event identity to its live class — *scope* first, import
    walk as the fallback.

    *scope* is the ``(module, qualname) → class`` map a serde builds from
    its own ``namespaces=`` walk, the mirror of the encode-side
    ``oldest_historic`` map. It wins over the import walk because it is
    the authority on which classes THIS serde speaks for: it reaches
    classes no import can (a namespace defined inside a function carries
    ``<locals>`` in its qualname) and it keeps two lifetimes of one module
    apart, which ``(module, qualname)`` alone cannot (#150).

    The import walk still covers every identity the namespace walk never
    reached — module-level ``IntegrationEvent``s, framework
    ``SystemEvent``s, and anything outside ``namespaces=``.

    Raises ``ImportError`` if the module is gone, ``AttributeError`` if the
    qualname no longer resolves — callers decide which to treat as
    "missing". Single source of truth for the identity → live-class walk
    shared by the read path, ``_resolves``, and the test helpers.
    """
    if scope is not None and (in_scope := scope.get((module, qualname))) is not None:
        return in_scope
    obj: Any = importlib.import_module(module)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj


def _resolves(
    module: str,
    qualname: str,
    *,
    scope: Mapping[tuple[str, str], type] | None = None,
) -> bool:
    """``True`` iff ``(module, qualname)`` reaches a live class — found in
    *scope*, or importable and walkable. Mirrors :func:`_resolve_identity`
    exactly, so "resolvable" means the same thing to migration validation
    as it does to the read path."""
    try:
        _resolve_identity(module, qualname, scope=scope)
    except ImportError, AttributeError:
        return False
    return True


def _resolve_rename(
    module: str,
    qualname: str,
    rename_table: dict[tuple[str, str], tuple[str, str]],
) -> tuple[str, str]:
    """Map a (possibly historic) identity to its current one.

    Returns the input unchanged when no rename applies. The table holds the
    transitive closure (every historic identity points at the FINAL current
    one), so a single lookup covers chains of arbitrary depth. Single source
    of this rule for the read path and the baseline test helper.
    """
    return rename_table.get((module, qualname), (module, qualname))


def _inject_addfields(
    ops: tuple[AddField, ...],
    kwargs: dict[str, Any],
) -> None:
    """Inject each op's default into *kwargs* in place, never overwriting.

    ``setdefault`` is idempotent — a value already present is preserved.
    Mutable defaults go through ``default_factory`` so each migrated
    payload gets its own instance; the ``not in`` guard keeps the factory
    from firing when the field is already supplied.
    """
    for op in ops:
        if op.default_factory is not None:
            if op.field not in kwargs:
                kwargs[op.field] = op.default_factory()
        else:
            kwargs.setdefault(op.field, op.default)


class _CallableError(Exception):
    """A migration callable raised, or returned a value of the wrong shape.

    Raised by the read path and caught by the serde's ext-hook, which
    turns it into the ``Cannot revive`` message or, under
    ``serde.tolerate_unresolved()``, an ``UnrevivedIdentity``. ``op`` is
    the operation that failed and ``cause`` is the exception it raised.
    ``label`` names the operation type in the message.
    """

    label: ClassVar[str]

    def __init__(self, op: TransformFields | SplitEvent, cause: Exception) -> None:
        super().__init__(f"{self.label} raised {type(cause).__name__}: {cause}")
        self.op = op
        self.cause = cause


class TransformError(_CallableError):
    """A :class:`TransformFields` raised, or returned a value that is not
    a ``dict``."""

    label = "TransformFields"
    op: TransformFields


class SplitError(_CallableError):
    """A :class:`SplitEvent` raised, or returned a value that is not
    ``None`` or a ``(target, kwargs)`` tuple with a declared target."""

    label = "SplitEvent"


def _transform_kwargs(
    op: TransformFields | None,
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Run *op* on a copy of *kwargs* and return the result. No op: return
    *kwargs* unchanged.

    Raises :class:`TransformError` when the transform raises or returns
    a value that is not a ``dict``. The ext-hook catches that one type,
    so no exception the transform raises can escape as a bare
    ``ext_hook failed``.
    """
    if op is None:
        return kwargs
    try:
        out = op.transform(dict(kwargs))
    except Exception as exc:
        raise TransformError(op, exc) from exc
    if not isinstance(out, dict):
        raise TransformError(
            op,
            TypeError(f"transform returned {type(out).__name__}, expected dict"),
        )
    return out


def _split_kwargs(
    op: SplitEvent | None,
    module: str,
    qualname: str,
    kwargs: dict[str, Any],
) -> tuple[str, str, dict[str, Any]]:
    """Run *op* on a copy of *kwargs* and return the resulting identity
    and kwargs. No op, or ``select`` returns ``None``: return the input
    unchanged.

    Raises :class:`SplitError` when ``select`` raises, returns a value
    that is not ``None`` or a ``(target, kwargs)`` tuple, returns a target
    outside ``op.targets``, or returns kwargs that are not a ``dict``. The
    ext-hook catches that type, so no exception ``select`` raises can
    escape as a bare ``ext_hook failed``.
    """
    if op is None:
        return module, qualname, kwargs
    try:
        out = op.select(dict(kwargs))
    except Exception as exc:
        raise SplitError(op, exc) from exc
    if out is None:
        return module, qualname, kwargs
    if not (isinstance(out, tuple) and len(out) == 2):
        raise SplitError(
            op,
            TypeError(
                f"select returned {type(out).__name__}, expected None or a "
                f"(target, kwargs) tuple"
            ),
        )
    target, new_kwargs = out
    if target not in op.targets:
        raise SplitError(
            op,
            ValueError(
                f"select returned {getattr(target, '__qualname__', target)}, "
                f"which is not in targets="
                f"{tuple(t.__qualname__ for t in op.targets)}"
            ),
        )
    if not isinstance(new_kwargs, dict):
        raise SplitError(
            op,
            TypeError(
                f"select returned kwargs of type {type(new_kwargs).__name__}, "
                f"expected dict"
            ),
        )
    return target.__module__, target.__qualname__, new_kwargs


_MIGRATE_FROM_ATTR = "__lge_migrate_from__"
_ORIGIN_BACKFILL_ATTR = "__lge_origin_backfill__"
_ORIGIN_TRANSFORM_ATTR = "__lge_origin_transform__"
_VALUE_SOURCES_ATTR = "__lge_value_sources__"


def migrate_value_from(
    *old_modules: str, name: str | None = None
) -> Callable[[type], type]:
    """Revive a value class that a checkpoint stores under an old module.

    Decorate the enum, dataclass, ``NamedTuple`` or pydantic model at its new
    location::

        @migrate_value_from("shop.old_types")
        class Currency(StrEnum):
            EUR = "eur"

    *name* is the stored ``__name__`` when the class was also renamed. The
    read relabels the old identity at any depth, and ``rewrite --apply``
    writes the new module back. The release rule then asks you to delete
    the decorator.

    Raises:
        ValueError: when no old module is given.
        TypeError: when the decorated class is an ``Event``.
    """
    if not old_modules:
        raise ValueError("migrate_value_from needs at least one old module.")

    def decorate(cls: type) -> type:
        if issubclass(cls, Event):
            raise TypeError(
                f"{cls.__qualname__} is an Event. @migrate_value_from is for a "
                f"value class. Use @migrate_from on an event class."
            )
        sources = tuple((module, name or cls.__name__) for module in old_modules)
        setattr(
            cls,
            _VALUE_SOURCES_ATTR,
            (*cls.__dict__.get(_VALUE_SOURCES_ATTR, ()), *sources),
        )
        return cls

    return decorate


def migrate_from(
    *old_qualnames: str,
    in_module: str | None = None,
    backfill: dict[str, Any] | None = None,
    transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> Callable[[type], type]:
    """Mark that this ``Event`` class formerly lived at ``old_qualnames``.

    Multiple positional args declare a chain in temporal order — oldest
    first. ``in_module`` defaults to the decorated class's ``__module__``
    and applies to all historic qualnames. Use the manual :class:`Migration`
    list directly for cross-module relocations or per-step module changes.

    ``backfill`` maps field names to defaults injected ONLY into payloads
    that were written under this decorator's historic qualname — the
    fan-in case where N classes collapse into one and each origin pins a
    different value for a discriminator the old payloads never carried.
    Precedence: payload value > origin fill > class-global
    :func:`backfill` (the fallback for origins without a scoped entry).
    Requires exactly one historic qualname per decorator (a multi-qualname
    chain is ambiguous about which origin the fill belongs to); a fill for
    payloads from *every* era is class-global :func:`backfill`'s job.
    Mutable values are rejected at decoration — for a per-origin
    ``default_factory`` hand-author ``Migration.add_field`` keyed on the
    historic identity.

    ``transform`` rewrites the stored kwargs of payloads written under
    this decorator's historic qualname ONLY, before the rename and before
    the origin fills. It is the retirement tool for an identity with no
    field-compatible survivor: ``transform=lambda kw: {}`` maps it onto a
    tombstone or a sibling whose fields all have defaults. Same
    one-qualname rule as ``backfill``. This is the origin stage. A
    transform for payloads from *every* era is the class stage,
    :func:`transform_fields`'s job.

    Metadata is stashed on the class as ``__lge_migrate_from__`` (plus
    ``__lge_origin_backfill__`` for the per-origin fills and
    ``__lge_origin_transform__`` for the per-origin transform).
    :class:`NamespaceAwareSerde` walks the namespaces passed to its
    ``namespaces=`` argument at construction and assembles a
    :class:`Migration` per decorated class automatically — no separate
    collection step is required.
    """
    if not old_qualnames:
        raise ValueError("@migrate_from requires at least one historic qualname.")
    if transform is not None and len(old_qualnames) != 1:
        raise ValueError(
            "@migrate_from(transform=...) requires exactly one historic "
            "qualname per decorator — a multi-qualname chain is ambiguous "
            "about which origin the transform belongs to. Stack one "
            "decorator per origin, or use @transform_fields, the class stage, "
            "for a transform that applies to every era."
        )
    if backfill is not None:
        if len(old_qualnames) != 1:
            raise ValueError(
                "@migrate_from(backfill=...) requires exactly one historic "
                "qualname per decorator — a multi-qualname chain is ambiguous "
                "about which origin the back-fill belongs to. Stack one "
                "decorator per origin, or use class-global @backfill for a "
                "fill that applies to every era."
            )
        if not backfill:
            raise ValueError(
                "@migrate_from(backfill=...) requires at least one field — "
                "an empty dict back-fills nothing; drop the argument."
            )
        # Mirror AddField's mutable-default guard here, at decoration, where
        # the dict is in hand — and steer to the escape hatch that exists
        # for THIS form (the dict cannot spell `default_factory=`).
        for field_name, value in backfill.items():
            if isinstance(value, (list, dict, set, bytearray)):
                raise ValueError(
                    f"@migrate_from(backfill=...): mutable value of type "
                    f"{type(value).__name__} for {field_name!r} would be "
                    f"shared across every revived payload of this origin. "
                    f"For a per-origin default_factory, hand-author "
                    f"Migration.add_field(module=..., "
                    f"qualname={old_qualnames[0]!r}, field={field_name!r}, "
                    f"default_factory={type(value).__name__})."
                )

    def _wrap(cls: type) -> type:
        module = in_module if in_module is not None else cls.__module__
        history = tuple((module, q) for q in old_qualnames)
        # ``cls.__dict__.get`` (not ``getattr``) so the marker doesn't leak
        # through MRO when a class inherits from a decorated parent — see
        # the read-side ``getattr`` companion in ``_jsonplus._make_default``.
        existing = cls.__dict__.get(_MIGRATE_FROM_ATTR, ())
        # A repeated origin would otherwise build the chain Old → Old →
        # current and surface as a baffling "Duplicate rename source …
        # → itself" at serde construction — say "duplicate origin" here,
        # where the duplication actually happens.
        seen = set(existing)
        for identity in history:
            if identity in seen:
                raise ValueError(
                    f"@migrate_from: duplicate origin {identity[1]!r} (in "
                    f"module {identity[0]!r}) on {cls.__qualname__}. Each "
                    f"historic identity may be declared once — stacked "
                    f"decorators and multi-arg chains accumulate into one "
                    f"history."
                )
            seen.add(identity)
        # Python applies decorators bottom-up, so the bottom decorator runs
        # first and its qualnames are the OLDEST in the chain. Place
        # ``existing`` (from the inner, earlier-applied decorator) ahead of
        # ``history`` (from the outer one). Aligns stacked decorators with
        # the multi-arg form ``@migrate_from("A", "B")`` where A is oldest.
        setattr(cls, _MIGRATE_FROM_ATTR, existing + history)
        if backfill:
            existing_fills = cls.__dict__.get(_ORIGIN_BACKFILL_ATTR, ())
            entry = ((module, old_qualnames[0]), dict(backfill))
            setattr(cls, _ORIGIN_BACKFILL_ATTR, (*existing_fills, entry))
        if transform is not None:
            existing_transforms = cls.__dict__.get(_ORIGIN_TRANSFORM_ATTR, ())
            transform_entry = ((module, old_qualnames[0]), transform)
            setattr(
                cls, _ORIGIN_TRANSFORM_ATTR, (*existing_transforms, transform_entry)
            )
        return cls

    return _wrap


_BACKFILL_ATTR = "__lge_backfill__"


def backfill(
    field: str,
    *,
    default: object = _MISSING,
    default_factory: Callable[[], Any] | None = None,
) -> Callable[[type], type]:
    """Back-fill ``field`` for payloads written before it existed.

    The class-scoped, auto-collected sibling of :func:`migrate_from` for
    the "added a now-required field" case. Use it when ``field`` is
    required when the event is constructed in code, but pre-existing
    checkpoints predate it and must revive with a legacy value — an
    asymmetry a plain dataclass default cannot express (a default would
    relax the constructor for everyone). A field that *can* carry a
    dataclass default needs no decorator at all; it revives for free.

    ``default`` / ``default_factory`` follow the exact :class:`AddField`
    convention (one is required; mutable ``default`` is rejected) — the
    metadata becomes an :class:`AddField` keyed on this class's current
    identity, so moving between this and the raw form needs no rename.

    Metadata is stashed as ``__lge_backfill__``. :class:`NamespaceAwareSerde`
    collects it from the namespaces it is built with — exactly like
    ``@migrate_from`` — so no ``migrations=`` list is required. Stacked
    decorators accumulate. Composes with ``@migrate_from`` on the same
    class: the rename is applied first, then the back-fill on the
    resulting (current) identity — so the fill is CLASS-GLOBAL, one value
    for payloads from every origin and era. When collapsed origins each
    need their own value, use ``migrate_from(backfill=...)`` instead; a
    class-global fill then acts as the fallback for unscoped origins.
    """

    def _wrap(cls: type) -> type:
        entry = {
            "field": field,
            "default": default,
            "default_factory": default_factory,
        }
        # ``cls.__dict__.get`` (not ``getattr``) so the marker doesn't leak
        # through MRO when a subclass inherits a decorated parent — same
        # contract as ``_MIGRATE_FROM_ATTR``.
        existing = cls.__dict__.get(_BACKFILL_ATTR, ())
        setattr(cls, _BACKFILL_ATTR, (*existing, entry))
        return cls

    return _wrap


_TRANSFORM_ATTR = "__lge_transform__"


def transform_fields(
    transform: Callable[[dict[str, Any]], dict[str, Any]],
) -> Callable[[type], type]:
    """Rewrite the stored kwargs of every payload that revives as this class.

    The class-scoped, auto-collected sibling of :func:`backfill` for a
    field the class dropped, two fields merged into one, or a field whose
    type changed. The metadata becomes a :class:`TransformFields` keyed on
    this class's current identity: the class stage. It runs AFTER any
    ``@migrate_from`` rename, on payloads from every era, including the
    payloads the current release writes. It must be idempotent: use
    ``kw.pop("x", None)`` for a key that is absent after the first read.
    For the origin stage, a transform that runs on one historic origin
    only, use ``migrate_from(..., transform=...)``.

    Metadata is stashed as ``__lge_transform__``. One transform per class:
    a second decorator is rejected at decoration. Compose several steps in
    one callable.
    """

    def _wrap(cls: type) -> type:
        # ``cls.__dict__`` (not ``getattr``) so the marker doesn't leak
        # through MRO when a subclass inherits a decorated parent — same
        # contract as ``_BACKFILL_ATTR``. A second decorator would surface
        # at serde construction as a "Duplicate TransformFields" naming the
        # same auto-migration twice — say it here, where it happens.
        if _TRANSFORM_ATTR in cls.__dict__:
            raise ValueError(
                f"@transform_fields: {cls.__qualname__} already carries a "
                f"transform: one transform per class; compose in code, in "
                f"one callable."
            )
        setattr(cls, _TRANSFORM_ATTR, transform)
        return cls

    return _wrap


_SPLIT_ATTR = "__lge_split__"


def split_event(
    select: Callable[[dict[str, Any]], tuple[type, dict[str, Any]] | None],
    *,
    targets: Iterable[type],
) -> Callable[[type], type]:
    """Split payloads stored under this class onto ``targets`` by a
    payload value.

    Apply it to the SOURCE class, the one whose identity stays stored.
    The class-scoped, auto-collected sibling of :func:`transform_fields`.
    The metadata becomes a :class:`SplitEvent` keyed on this class's
    current identity. ``select`` receives a copy of the stored kwargs and
    returns ``None`` to keep this class, or ``(target_class, kwargs)`` to
    build one of ``targets`` instead. It runs after any ``@migrate_from``
    rename and any ``@transform_fields``, on payloads from every era,
    including the payloads the current release writes.

    Metadata is stashed as ``__lge_split__``. One split per class: a
    second decorator is rejected at decoration. Compose the cases in one
    ``select``. ``targets`` is normalised to a tuple, and refused when
    empty, where the :class:`SplitEvent` is built at serde construction.
    """

    def _wrap(cls: type) -> type:
        # ``cls.__dict__`` (not ``getattr``) so the marker doesn't leak
        # through MRO when a subclass inherits a decorated parent — same
        # contract as ``_TRANSFORM_ATTR``.
        if _SPLIT_ATTR in cls.__dict__:
            raise ValueError(
                f"@split_event: {cls.__qualname__} already carries a split: "
                f"one split per class; compose the cases in one select."
            )
        setattr(cls, _SPLIT_ATTR, (select, targets))
        return cls

    return _wrap


def _serde_event_classes(
    namespaces: Sequence[type], events: Sequence[type]
) -> list[type]:
    """Every event class a serde speaks for, in order, without repeats.

    The namespace walk plus any loose events passed directly — module-level
    ``IntegrationEvent``s and framework ``SystemEvent``s live outside every
    namespace, so nothing else reaches them.

    De-duplicated by class object: one class reached twice would have its
    ``@migrate_from`` migration collected twice, and a duplicated ``AddField``
    is rejected by ``_flatten_and_validate`` as a double fill.
    """
    seen: set[int] = set()
    out: list[type] = []
    for source in (
        (
            cls
            for ns in namespaces
            for cls in _iter_nested_events(ns, recurse_commands=True)
        ),
        events,
    ):
        for cls in source:
            if id(cls) not in seen:
                seen.add(id(cls))
                out.append(cls)
    return out


def _init_fields(cls: type) -> frozenset[str]:
    """The init fields of the event class *cls*: the fields a serde writes.

    The constructor rebuilds an ``init=False`` field.
    """
    return frozenset(f.name for f in fields(cls) if f.init)


def _declares_migration(cls: type) -> bool:
    """*cls* itself carries a read-time migration decorator.

    ``__dict__``, not ``getattr``: a subclass of a decorated class
    inherits no migration.
    """
    return any(
        cls.__dict__.get(attr)
        for attr in (
            _MIGRATE_FROM_ATTR,
            _BACKFILL_ATTR,
            _ORIGIN_BACKFILL_ATTR,
            _TRANSFORM_ATTR,
            _ORIGIN_TRANSFORM_ATTR,
            _SPLIT_ATTR,
        )
    )


def _collect_decorated_migrations(
    namespaces: Sequence[type],
    events: Sequence[type] = (),
) -> tuple[
    tuple[Migration, ...],
    dict[tuple[str, str], tuple[str, str]],
    dict[tuple[str, str], type],
]:
    """Walk *namespaces* and assemble a :class:`Migration` per
    ``@migrate_from``-decorated class, plus an ``oldest_historic`` map for
    the encode-side ``legacy_write`` path.

    Internal — invoked by :class:`NamespaceAwareSerde` at construction
    with whatever ``namespaces=`` argument the caller passed. An empty
    iterable yields no migrations and an empty map, which is the right
    behaviour when the user opts out of decorator collection entirely.

    For each decorated class with history ``[h0, h1, ..., hn]`` (oldest to
    newest), emit a :class:`Migration` whose operations form the chain
    ``h0 → h1 → ... → hn → current``. ``_flatten_and_validate`` (called by
    the serde) collapses each chain into a single dict lookup.

    The ``oldest_historic`` map keys current ``(module, qualname)`` to the
    oldest historic identity (``history[0]``). The encoder consults it
    under ``legacy_write=True`` so an out-of-scope decorated class is NOT
    relabelled — bytes always go out under a name the read-side rename
    table knows how to migrate back.

    The third element is the serde's *scope*: every live ``(module,
    qualname)`` the namespace walk reached, mapped to the class object
    itself. Events in it revive directly with no migration.
    ``NamespaceAwareSerde`` stores it as the read path's first port of call
    (:func:`_resolve_identity`) and derives its ``revivable_identities`` /
    the gate's coverage key set from it; the walk already
    happens here so the map is free.
    """
    out: list[Migration] = []
    oldest_historic: dict[tuple[str, str], tuple[str, str]] = {}
    scope: dict[tuple[str, str], type] = {}
    for cls in _serde_event_classes(namespaces, events):
        current = (cls.__module__, cls.__qualname__)
        claimed = scope.setdefault(current, cls)
        if claimed is not cls:
            # Two lifetimes of one module share (module, qualname), so
            # last-wins would make revival depend on the order of a
            # sequence that reads as insignificant. Each lifetime gets
            # its own serde — EventGraph rejects the same mistake at
            # graph build.
            here, there = distinct_labels(claimed, cls)
            raise ValueError(
                f"Two classes passed to this serde (via namespaces= or "
                f"events=) claim the same event identity "
                f"{current[0]}.{current[1]}: {here} and {there}. Most "
                f"likely two engine lifetimes of one module — give each "
                f"lifetime its own serde, and its own EventGraph if this "
                f"came from EventGraph.from_namespaces, which builds one "
                f"for you."
            )
        # ``__dict__.get`` (not ``getattr``) — neither marker may leak
        # through MRO when a subclass inherits from a decorated parent.
        if not _declares_migration(cls):
            continue
        history = cls.__dict__.get(_MIGRATE_FROM_ATTR, ())
        backfills = cls.__dict__.get(_BACKFILL_ATTR, ())
        origin_backfills = cls.__dict__.get(_ORIGIN_BACKFILL_ATTR, ())
        transform = cls.__dict__.get(_TRANSFORM_ATTR)
        origin_transforms = cls.__dict__.get(_ORIGIN_TRANSFORM_ATTR, ())
        split = cls.__dict__.get(_SPLIT_ATTR)
        ops: list[Operation] = []
        if history:
            oldest_historic[current] = history[0]
            chain = [*history, current]
            for (old_mod, old_qn), (new_mod, new_qn) in itertools.pairwise(chain):
                ops.append(
                    RenameEvent(
                        old_module=old_mod,
                        old_qualname=old_qn,
                        new_module=new_mod,
                        new_qualname=new_qn,
                    )
                )
        # Class-global AddField keys on the CURRENT identity — the same
        # identity the rename chain (if any) resolves to — so renames and
        # back-fills on one class compose with no extra logic. ``AddField``
        # runs its own ``__post_init__`` validation (mutable-default guard).
        for bf in backfills:
            ops.append(
                AddField(
                    module=cls.__module__,
                    qualname=cls.__qualname__,
                    field=bf["field"],
                    default=bf["default"],
                    default_factory=bf["default_factory"],
                )
            )
        # Origin-scoped fills key on the HISTORIC identity the decorator
        # was declared with — applied before the rename on the read path,
        # so each collapsed origin can pin its own value.
        for (origin_module, origin_qualname), fill_fields in origin_backfills:
            for field_name, default in fill_fields.items():
                ops.append(
                    AddField(
                        module=origin_module,
                        qualname=origin_qualname,
                        field=field_name,
                        default=default,
                    )
                )
        # Origin-scoped transforms key on the HISTORIC identity, like the
        # origin fills. An origin transform always rides a ``migrate_from``,
        # so ``history`` is non-empty whenever ``origin_transforms`` is.
        ops.extend(
            TransformFields(
                module=origin_module,
                qualname=origin_qualname,
                transform=origin_transform,
            )
            for (origin_module, origin_qualname), origin_transform in origin_transforms
        )
        # Class-global transform keys on the CURRENT identity, like the
        # class-global AddField above.
        if transform is not None:
            ops.append(
                TransformFields(
                    module=cls.__module__,
                    qualname=cls.__qualname__,
                    transform=transform,
                )
            )
        # The split keys on the CURRENT identity too: the source stays
        # live, so it is the class stage by construction.
        if split is not None:
            select, targets = split
            ops.append(
                SplitEvent(
                    module=cls.__module__,
                    qualname=cls.__qualname__,
                    select=select,
                    targets=targets,
                )
            )
        out.append(
            Migration(
                name=f"{cls.__module__}:{cls.__qualname__}",
                operations=tuple(ops),
            )
        )
    return tuple(out), oldest_historic, scope


def _unreachable_migrate_from_siblings(
    scope: Collection[tuple[str, str]],
    *,
    marker: str = _MIGRATE_FROM_ATTR,
    modules: Iterable[str] = (),
) -> list[type]:
    """Classes with the decorator *marker* in a module that *scope* or
    *modules* already reaches, that were themselves never passed to the
    serde. Their migration is silently never collected.

    Scoped to modules ``scope`` already reaches, not a process-wide
    class scan. A decorated class in a module this serde was never told
    about is out of scope by design (e.g. a different engine lifetime),
    not a bug. Flagging it would be a false positive with no fix the
    caller could act on.

    The common trigger this catches: a tombstone class left at module
    scope, in the same file as the namespace it retires an identity for,
    passed via ``namespaces=`` alone with no ``events=`` to carry it.
    """
    reached_modules = {*modules, *(module for module, _name in scope)}
    seen: set[int] = set()
    found: list[type] = []
    for module_name in reached_modules:
        module = sys.modules.get(module_name)
        if module is None:
            continue
        for value in vars(module).values():
            if (
                isinstance(value, type)
                and id(value) not in seen
                and marker in value.__dict__
                and (
                    marker == _MIGRATE_FROM_ATTR or value.__module__ in reached_modules
                )
                and (value.__module__, value.__qualname__) not in scope
            ):
                seen.add(id(value))
                found.append(value)
    return found


V_co = TypeVar("V_co", covariant=True)


class _Replayable(Protocol[V_co]):
    def seed(self, events: list[Event]) -> V_co: ...


def replay_reducer[V](reducer: _Replayable[V], events: Iterable[Event]) -> V:
    """Rebuild a reducer's channel value from *events*.

    Use after a reducer's projection function or output shape changed
    between releases — the cached value in the checkpoint is stale, but
    events are the source of truth and can be replayed.

    Delegates to :meth:`BaseReducer.seed` so the reducer's default,
    namespace filter, and event-type predicate all apply uniformly.
    Events that don't match the reducer's filter are silently skipped,
    matching how the reducer would behave on a fresh run.

    The library does not iterate the checkpointer for you — saver
    semantics vary across MemorySaver / Sqlite / Postgres. Typical
    recipe::

        tup = checkpointer.get_tuple(config)
        events = tup.checkpoint["channel_values"][<your event-log channel>]
        rebuilt = replay_reducer(my_reducer, events)
        # write `rebuilt` back through the checkpointer's put API
    """
    return reducer.seed(list(events))
