"""The value classes a checkpoint stores by name, and the read of a moved one.

LangGraph stores an enum, a dataclass, a ``NamedTuple`` or a pydantic model
under ``(module, __name__)``, and it decodes nested values with its own hook. So
this module does not decode a value. It relabels the stored names in the
bytes, at every depth, and then hands the bytes to LangGraph. LangGraph
keeps the allowlist and every constructor.
"""

import annotationlib
import contextlib
import dataclasses
import enum
import functools
import struct
import sys
import typing
from collections import Counter
from dataclasses import dataclass, fields, is_dataclass
from typing import TYPE_CHECKING, Any, NamedTuple, TypeGuard, cast

import ormsgpack
from langgraph.checkpoint.serde.jsonplus import (
    EXT_CONSTRUCTOR_KW_ARGS,
    EXT_CONSTRUCTOR_POS_ARGS,
    EXT_CONSTRUCTOR_SINGLE_ARG,
    EXT_PYDANTIC_V1,
    EXT_PYDANTIC_V2,
    _msgpack_default,
    _option,
)

from langgraph_events._event import Event, Namespace
from langgraph_events.serde._ext_codes import EXT_NAMESPACE_AWARE_EVENT
from langgraph_events.serde.migrations._core import (
    BACKFILL_ATTR,
    RESHAPING_A_VALUE,
    SPLIT_ATTR,
    TRANSFORM_ATTR,
    VALUE_SOURCES_ATTR,
    Migration,
    MoveValue,
    TransformError,
    TransformFields,
    ValueIdentity,
    live_value_class,
    transform_kwargs,
    unreached_decorated_classes,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Iterator, Mapping

_NAMED_RECORD_CODES = frozenset(
    {
        EXT_CONSTRUCTOR_SINGLE_ARG,
        EXT_CONSTRUCTOR_POS_ARGS,
        EXT_CONSTRUCTOR_KW_ARGS,
        EXT_PYDANTIC_V1,
        EXT_PYDANTIC_V2,
        EXT_NAMESPACE_AWARE_EVENT,
    }
)
"""The ext codes whose payload starts ``[module, name, ...]`` and whose name
can revive a class. A method record is absent: LangGraph allows only
``datetime.datetime.fromisoformat``, so a subclass name holds no fact."""

_RAW_DATA_TYPES = (dict, list, str, int, float, bool, bytes, type(None))
"""The types that LangGraph returns for a record that it cannot revive."""

_FRAMEWORK_ROOTS = frozenset(
    {"langchain_core", "langgraph", "langgraph_events", "pydantic"}
)
"""Packages whose classes their own releases keep readable."""


def _client_module(module: str) -> bool:
    """*module* is outside the standard library and the framework packages."""
    root = module.partition(".")[0]
    return root not in sys.stdlib_module_names and root not in _FRAMEWORK_ROOTS


def annotation_types(
    tp: object, followed: set[object] | None = None
) -> Iterator[object]:
    """*tp* and every type under it, depth first: each type argument, the
    class of a generic alias, the value of a type alias, the type of a
    ``NewType``, and the enum of a ``Literal`` member. *followed* holds each
    alias of this walk, so each alias is evaluated once. A name that only
    ``TYPE_CHECKING`` imports stays an unresolved reference. An alias that
    cannot be evaluated is opaque.
    """
    followed = set() if followed is None else followed
    yield tp
    if isinstance(tp, typing.NewType):
        yield from annotation_types(tp.__supertype__, followed)
        return
    origin = typing.get_origin(tp)
    if origin is typing.Literal:
        members = typing.get_args(tp)
        yield from dict.fromkeys(type(m) for m in members if isinstance(m, enum.Enum))
        return
    alias = origin if isinstance(origin, typing.TypeAliasType) else tp
    if isinstance(alias, typing.TypeAliasType):
        if alias not in followed:
            followed.add(alias)
            with contextlib.suppress(NameError, TypeError, AttributeError):
                value = annotationlib.call_evaluate_function(
                    alias.evaluate_value, annotationlib.Format.FORWARDREF
                )
                yield from annotation_types(value, followed)
    elif isinstance(origin, type):
        yield origin
    for arg in typing.get_args(tp):
        yield from annotation_types(arg, followed)


def is_pydantic_model(tp: object) -> TypeGuard[type]:
    """Duck-typed the same way the LangGraph serializer decides to write
    a pydantic ext record: a class with a callable ``model_dump`` (v2)
    or a callable ``dict`` (v1). Both decode branches upstream revive by
    ``__name__`` and return the dump dict on a miss."""
    return isinstance(tp, type) and (
        callable(getattr(tp, "model_dump", None)) or callable(getattr(tp, "dict", None))
    )


def is_root_model(tp: object) -> bool:
    """*tp* is a pydantic ``RootModel``, which stores its root value with
    no field names."""
    return bool(getattr(tp, "__pydantic_root_model__", False))


def _enclosing_names(cls: type) -> dict[str, Any]:
    """Names visible from *cls*'s enclosing class bodies, outermost first.

    ``typing.get_type_hints`` resolves a forward reference against the
    module only. A field typed as a sibling nested in the same
    ``Namespace`` needs the enclosing class's names as ``localns``. Stops
    at the first level it cannot walk, such as ``<locals>``.
    """
    names: dict[str, Any] = {}
    obj: Any = sys.modules.get(cls.__module__)
    for part in cls.__qualname__.split(".")[:-1]:
        obj = getattr(obj, part, None) if obj is not None else None
        if obj is None:
            break
        names.update(vars(obj))
    return names


def _field_hints(cls: type) -> dict[str, Any]:
    """Resolved annotation per dataclass field of *cls*.

    Restricted to ``dataclasses.fields()``: a ``ClassVar`` or ``InitVar``
    is never checkpointed, so it must not be checked. A name that cannot
    resolve stays a ``ForwardRef`` in the ``FORWARDREF`` format, so it
    hides one field only, not the class. The event class is the
    caller's. This check must not turn its own annotation problem into
    a serde build failure.
    """
    if not is_dataclass(cls):
        return {}
    names = {f.name for f in fields(cls)}
    hints = typing.get_type_hints(
        cls, localns=_enclosing_names(cls), format=annotationlib.Format.FORWARDREF
    )
    return {name: tp for name, tp in hints.items() if name in names}


def _is_named_tuple(tp: object) -> bool:
    return isinstance(tp, type) and issubclass(tp, tuple) and hasattr(tp, "_fields")


def is_value_class(tp: object, first_party: Collection[str] = ()) -> bool:
    """*tp* is a class that LangGraph stores by name, for this client.

    An event, a namespace, a standard-library class and a framework class
    are not value classes of the client, unless *first_party* names the
    module of *tp*.
    """
    if not isinstance(tp, type) or issubclass(tp, (Event, Namespace)):
        return False
    if tp.__module__ not in first_party and not _client_module(tp.__module__):
        return False
    return (
        issubclass(tp, enum.Enum)
        or is_pydantic_model(tp)
        or dataclasses.is_dataclass(tp)
        or _is_named_tuple(tp)
    )


def _is_field_container(tp: object) -> bool:
    """*tp* is a ``TypedDict`` or a ``NamedTuple``, whose fields can hold a
    value class."""
    return typing.is_typeddict(tp) or _is_named_tuple(tp)


def value_field_hints(cls: type) -> dict[str, object]:
    """The annotation of each stored field of *cls*, by field name."""
    if _is_field_container(cls):
        return typing.get_type_hints(
            cls, localns=_enclosing_names(cls), format=annotationlib.Format.FORWARDREF
        )
    if dataclasses.is_dataclass(cls):
        return _field_hints(cls)
    model_fields: Mapping[str, Any] = getattr(cls, "model_fields", {})
    return {name: info.annotation for name, info in model_fields.items()}


_Dump = tuple[type, tuple[str, ...]]
"""Where a pydantic dump holds a class: the named record whose dump holds
it, and the field path from that record down to the class."""


@dataclass(frozen=True)
class ValueScope:
    """Every value class whose identity a checkpoint can store.

    The walk starts at the event fields, the channel types and the explicit
    *roots*. Below a dataclass, each enum, dataclass or model is its own
    record, and so is a ``NamedTuple``. Below a pydantic model only an enum
    is, because a model dump keeps an enum member and flattens the rest to a
    dict or a plain tuple. A ``TypedDict`` passes the walk through and is
    not recorded.
    """

    classes: Mapping[ValueIdentity, type]
    dumped_in: Mapping[type, tuple[_Dump, ...]]
    """Each value class with fields that a pydantic dump holds, with each
    place that holds it. A dump stores it as plain data, with no name, so
    only the transform of the named record can reshape it."""

    @classmethod
    def reach(
        cls,
        events: Iterable[type],
        channel_types: Mapping[str, object],
        roots: Iterable[type] = (),
    ) -> ValueScope:
        """Raises ``ValueError`` for a reached class that is not bound at
        module level under its ``__name__``, and for ``@transform_fields``
        on a class that LangGraph stores with no name. The message names
        the field or the channel."""
        roots = tuple(roots)
        first_party = {root.__module__ for root in roots}
        classes: dict[ValueIdentity, type] = {}
        dumped_in: dict[type, list[_Dump]] = {}
        seen: set[tuple[object, type | None]] = set()

        def visit(tp: object, where: str, *, inside: _Dump | None) -> None:
            for inner in annotation_types(tp):
                stored_by_name = is_value_class(inner, first_party)
                if not stored_by_name and not _is_field_container(inner):
                    continue
                holder = None if inside is None else inside[0]
                if (inner, holder) in seen:
                    continue
                seen.add((inner, holder))
                value = cast("type", inner)
                if not stored_by_name and TRANSFORM_ATTR in value.__dict__:
                    _refuse_unread_transform(value, where)
                _refuse_event_decorators(value, where)
                is_enum = issubclass(value, enum.Enum)
                # An enum in a model dump with no identity is not an error:
                # a read can still validate the raw value into the field.
                if stored_by_name and (
                    inside is None
                    or (
                        is_enum
                        and live_value_class(value.__module__, value.__name__) is value
                    )
                ):
                    classes[_bound(value, where)] = value
                if is_enum:
                    continue
                if inside is not None and stored_by_name:
                    dumped_in.setdefault(value, []).append(inside)
                for name, hint in value_field_hints(value).items():
                    if inside is not None:
                        child: _Dump | None = (inside[0], (*inside[1], name))
                    elif is_pydantic_model(value):
                        child = (value, (name,))
                    else:
                        child = None
                    visit(hint, where, inside=child)

        for event in events:
            for field, tp in _field_hints(event).items():
                visit(tp, f"{event.__qualname__}.{field}", inside=None)
        for channel, tp in channel_types.items():
            visit(tp, f"channel {channel!r}", inside=None)
        for root in roots:
            visit(root, f"values= entry {root.__qualname__}", inside=None)
        return cls(classes, {k: tuple(v) for k, v in dumped_in.items()})

    def decorated_transforms(self) -> tuple[Migration, ...]:
        """One transform per ``@transform_fields`` value class that a
        checkpoint stores by name. Its key is ``transform <module>:<name>
        via <callable>``."""
        return tuple(
            Migration(
                (
                    TransformFields(
                        identity.module,
                        identity.name,
                        value.__dict__[TRANSFORM_ATTR],
                    ),
                ),
                name=f"transform {identity.label}",
            )
            for identity, value in self.classes.items()
            if TRANSFORM_ATTR in value.__dict__
        )

    def decorated_moves(self) -> tuple[Migration, ...]:
        """One migration per reached class with ``@migrate_value_from``."""
        return tuple(
            Migration(
                tuple(
                    MoveValue(module, name, value)
                    for module, name in value.__dict__[VALUE_SOURCES_ATTR]
                ),
                name=identity.label,
            )
            for identity, value in self.classes.items()
            if VALUE_SOURCES_ATTR in value.__dict__
        )

    def unreached_transforms(
        self, modules: Collection[str]
    ) -> tuple[ValueIdentity, ...]:
        """Each ``@transform_fields`` value class in *modules* or in a module
        of this scope that the walk did not reach, so that its transform
        does nothing. A class inside a dump counts as reached, because the
        transform of the named record that holds the dump calls it."""
        known = {
            *self.classes,
            *(ValueIdentity(c.__module__, c.__name__) for c in self.dumped_in),
        }
        return _unreached(TRANSFORM_ATTR, known, modules)

    def unreached_moves(self, modules: Collection[str]) -> tuple[ValueIdentity, ...]:
        """Each ``@migrate_value_from`` class in *modules* or in a module of
        this scope that the walk did not reach, so that its move does
        nothing. A class inside a dump does not count: a dump stores no
        name to move."""
        return _unreached(VALUE_SOURCES_ATTR, set(self.classes), modules)

    def refuse_transforms(
        self, value_transforms: Mapping[tuple[str, str], TransformFields]
    ) -> None:
        """Raise ``ValueError`` for each value transform that no read can run.

        An enum and a pydantic root model store no field names. A pydantic
        dump stores a class as plain data with no name, so only the
        transform of the named record that holds the dump can reshape it.
        """
        for key, op in value_transforms.items():
            _refuse_fieldless_value(self.classes[ValueIdentity(*key)], op)
        self._refuse_unplaced(value_transforms)

    def _refuse_unplaced(self, value_transforms: Collection[tuple[str, str]]) -> None:
        """Raise when a pydantic dump holds a class with a transform, and the
        named record whose dump holds it has no transform of its own."""
        transformed = {self.classes[ValueIdentity(*key)] for key in value_transforms}
        transformed.update(c for c in self.dumped_in if TRANSFORM_ATTR in c.__dict__)
        for value in sorted(transformed, key=lambda c: c.__qualname__):
            for record, path in self.dumped_in.get(value, ()):
                if is_root_model(record):
                    raise ValueError(
                        f"{record.__qualname__} holds {value.__qualname__}, a "
                        f"class with a transform, but a class with a transform "
                        f"cannot sit inside a pydantic root model. A root model "
                        f"stores its root with no field names, so no transform "
                        f"can run there. Hold the class in a pydantic model or "
                        f"a dataclass instead. {RESHAPING_A_VALUE}"
                    )
                if (record.__module__, record.__name__) in value_transforms:
                    continue
                at = "".join(f"[{name!r}]" for name in path)
                form = (
                    f"fields{at}. The dump holds {value.__qualname__} as a list "
                    f"of its items, so build its fields with dict(zip("
                    f"{value.__qualname__}._fields, fields{at}))"
                    if _is_named_tuple(value)
                    else f"fields{at}, a plain dict, or on each dict of it for "
                    f"a collection"
                )
                raise ValueError(
                    f"{record.__qualname__}.{path[0]} holds {value.__qualname__} "
                    f"in a pydantic dump, which stores it as plain data with "
                    f"no class name, so its transform cannot run there. "
                    f"Decorate {record.__qualname__} with @transform_fields, "
                    f"and in that transform call the transform of "
                    f"{value.__qualname__} on {form}. "
                    f"{RESHAPING_A_VALUE}"
                )


def _unreached(
    marker: str, known: Collection[tuple[str, str]], modules: Collection[str]
) -> tuple[ValueIdentity, ...]:
    """Each value class with the decorator *marker* that is not in *known*.
    An event class is not a value class."""
    return tuple(
        sorted(
            ValueIdentity(cls.__module__, cls.__name__)
            for cls in unreached_decorated_classes(
                known, marker=marker, modules=modules
            )
            if not issubclass(cls, (Event, Namespace))
        )
    )


def _refuse_fieldless_value(value: type, op: TransformFields) -> None:
    """Raise when *value* stores no field names, so no transform can
    reshape it: an enum stores its value only, and a pydantic root model
    stores its root only."""
    where = f"TransformFields({op.module}:{op.qualname!r}): {value.__qualname__}"
    if issubclass(value, enum.Enum):
        raise ValueError(
            f"{where} is an enum. LangGraph stores a member by its value, with "
            f"no field names, so a transform cannot reshape it. To replace a "
            f"member, move or tombstone the enum. {RESHAPING_A_VALUE}"
        )
    if is_root_model(value):
        raise ValueError(
            f"{where} is a pydantic root model. LangGraph stores its root "
            f"value, with no field names, so a transform cannot reshape it. "
            f"Put the transform on the class that holds it. {RESHAPING_A_VALUE}"
        )


def _refuse_unread_transform(value: type, where: str) -> None:
    """Raise for ``@transform_fields`` on a ``TypedDict``, or on a
    ``NamedTuple`` outside the client modules. The serde reads neither by
    name."""
    if typing.is_typeddict(value):
        raise ValueError(
            f"{where}: {value.__qualname__} has @transform_fields, but LangGraph "
            f"stores a TypedDict as a plain dict with no class name, so no read "
            f"can find it. Put the transform on the dataclass, pydantic model or "
            f"event that holds it. {RESHAPING_A_VALUE}"
        )
    raise ValueError(
        f"{where}: {value.__qualname__} has @transform_fields, but it is a "
        f"NamedTuple of the module {value.__module__}, outside the client "
        f"modules, so the serde does not read it by name. Pass the class in "
        f"values=. {RESHAPING_A_VALUE}"
    )


def _refuse_event_decorators(value: type, where: str) -> None:
    """Raise when *value* has a decorator that only an event can use. The
    serde never collects it from a value class."""
    for marker, name in ((BACKFILL_ATTR, "backfill"), (SPLIT_ATTR, "split_event")):
        if marker in value.__dict__:
            raise ValueError(
                f"{where}: {value.__qualname__} has @{name}, but it is a value "
                f"class, not an event, so the decorator does nothing. Use "
                f"@transform_fields to add or reshape its stored fields. "
                f"{RESHAPING_A_VALUE}"
            )


class StoredFields(NamedTuple):
    """The field names that LangGraph stores for a value class, and the
    names its constructor requires. An enum stores none."""

    accepted: frozenset[str]
    required: frozenset[str]

    @classmethod
    def of(cls, value: type) -> StoredFields:
        """The stored fields of *value*: the init fields of a dataclass,
        the fields of a ``NamedTuple`` or a ``TypedDict``, the dump keys of a
        pydantic model."""
        if typing.is_typeddict(value):
            return cls(
                frozenset(value_field_hints(value)),
                frozenset(getattr(value, "__required_keys__", ())),
            )
        if issubclass(value, enum.Enum):
            return cls(frozenset(), frozenset())
        if _is_named_tuple(value):
            names = frozenset(getattr(value, "_fields", ()))
            defaults = frozenset(getattr(value, "_field_defaults", {}))
            return cls(names, names - defaults)
        if is_pydantic_model(value):
            model_fields: Mapping[str, Any] = getattr(value, "model_fields", {})
            return cls(
                frozenset(model_fields),
                frozenset(n for n, info in model_fields.items() if info.is_required()),
            )
        if not is_dataclass(value):
            return cls(frozenset(), frozenset())
        init = [f for f in fields(value) if f.init]
        return cls(
            frozenset(f.name for f in init),
            frozenset(
                f.name
                for f in init
                if f.default is dataclasses.MISSING
                and f.default_factory is dataclasses.MISSING
            ),
        )


def _bound(cls: type, where: str) -> ValueIdentity:
    try:
        return ValueIdentity.of(cls)
    except ValueError as error:
        raise ValueError(
            f"{where} is annotated with {cls.__qualname__}. {error} The "
            f"LangGraph serializer stores a value by __name__ and revives it "
            f"with getattr on the module. On a miss it returns raw data with "
            f"no error."
        ) from error


class StoredValue(NamedTuple):
    """One named record that LangGraph stores, under the ext *code*.

    Its payload is ``[module, name, fields, *tail]``. *tail* holds what
    follows the fields, such as the method name of a pydantic record. A
    record nested in *fields* stays an ``ormsgpack.Ext``.
    """

    code: int
    module: str
    name: str
    fields: object
    tail: tuple[object, ...] = ()

    @classmethod
    def parse(cls, code: int, record: object) -> StoredValue | None:
        """The named record that the decoded payload *record* of an ext
        record with *code* holds, or ``None`` for another record."""
        if (
            code in _NAMED_RECORD_CODES
            and isinstance(record, list)
            and len(record) >= 3
            and isinstance(record[0], str)
            and isinstance(record[1], str)
        ):
            return cls(code, record[0], record[1], record[2], tuple(record[3:]))
        return None

    @classmethod
    def read(cls, code: int, payload: bytes) -> StoredValue:
        """The named record in the packed *payload* of an ext record.

        Raises:
            ValueError: when *payload* holds no named record.
        """
        stored = cls.parse(
            code,
            ormsgpack.unpackb(
                payload, ext_hook=ormsgpack.Ext, option=ormsgpack.OPT_NON_STR_KEYS
            ),
        )
        if stored is None:
            raise ValueError(f"ext {code} holds no named record")
        return stored

    @classmethod
    def written(
        cls, identity: tuple[str, str], live: type, fields: object
    ) -> StoredValue:
        """The record that LangGraph writes for a value of the class *live*
        under *identity*: a pydantic dump, or constructor keywords."""
        if is_pydantic_model(live):
            return cls(EXT_PYDANTIC_V2, *identity, fields, ("model_validate_json",))
        return cls(EXT_CONSTRUCTOR_KW_ARGS, *identity, fields)

    @property
    def identity(self) -> tuple[str, str]:
        return self.module, self.name

    def pack(self) -> bytes:
        """The payload of this record."""
        return ormsgpack.packb(
            [self.module, self.name, self.fields, *self.tail], option=_option
        )

    def ext(self) -> ormsgpack.Ext:
        """This record as the ext record that LangGraph stores."""
        return ormsgpack.Ext(self.code, self.pack())

    def renamed(self, identity: tuple[str, str]) -> StoredValue:
        return self._replace(module=identity[0], name=identity[1])


class FieldsNotStoredError(ValueError):
    """The stored record of a value class with a transform holds no dict of
    fields, so the transform *op* does not run. LangGraph writes a dict for
    each class that can have a transform, so another writer stored the
    record."""

    remedy = (
        "To remove the value, see 'Removing a damaged value on purpose' in "
        "docs/event-migrations.md."
    )

    def __init__(self, op: TransformFields, fields: object) -> None:
        self.op = op
        super().__init__(
            f"the stored record holds a {type(fields).__name__}, not a dict of "
            f"fields, so the transform cannot run"
        )


type ValueReadError = TransformError | FieldsNotStoredError
"""Why a read of a value record with a transform fails."""


class ValueRead(NamedTuple):
    """One named record that a read met in the stored bytes. *source* is its
    ext code and its bytes after the relabel."""

    stored: tuple[str, str]
    resolved: tuple[str, str]
    source: tuple[int, bytes]
    lost: tuple[tuple[str, str], ...] = ()
    reshaped: tuple[bytes, bytes] | None = None
    """The packed fields before and after a transform that changed bytes."""
    unfit: str = ""
    """Why the pydantic class of the record refuses its stored fields,
    after every value migration, as the place and the message of each
    error. LangGraph then builds it with no validation, so its fields hold
    raw data. Empty when the class accepts them, or when the record is no
    pydantic model."""

    @property
    def touched(self) -> bool:
        """A rewrite stores this value under another identity, or with
        other fields. A changed order of keys or of set members is not a
        change, so a rewrite settles. A changed type is one."""
        if self.stored != self.resolved:
            return True
        if self.reshaped is None:
            return False
        before, after = self.reshaped
        return not same_stored_value(before, after)

    @property
    def body(self) -> bytes:
        """The stored record without its ``module`` and ``name``."""
        stored = StoredValue.read(*self.source)
        return ormsgpack.packb([stored.fields, *stored.tail], option=_option)


type _Step = Callable[[StoredValue], tuple[StoredValue, tuple[bytes, bytes] | None]]
"""What a walk of the stored bytes does to one named record: the record
to store, and the packed fields before and after a transform that changed
bytes."""


@dataclass(frozen=True)
class ValueReader:
    """Relabels each moved value in the stored bytes, and reshapes the
    fields of each transformed value, then calls LangGraph."""

    moves: Mapping[tuple[str, str], tuple[str, str]]
    transforms: Mapping[tuple[str, str], TransformFields]
    needles: tuple[tuple[bytes, ...], ...]
    """A record is read here only when its bytes hold every part of one
    needle: the module of a move, or the module and the name of a class
    with a transform."""

    @classmethod
    def build(
        cls,
        move_table: Mapping[tuple[str, str], type],
        value_transform_table: Mapping[tuple[str, str], TransformFields],
    ) -> ValueReader:
        """The reader of the moves in *move_table* and of the transforms in
        *value_transform_table*."""
        return cls(
            moves={
                source: (target.__module__, target.__name__)
                for source, target in move_table.items()
            },
            transforms=dict(value_transform_table),
            needles=(
                *((module.encode(),) for module in {m for m, _n in move_table}),
                *(
                    (module.encode(), name.encode())
                    for module, name in value_transform_table
                ),
            ),
        )

    def hook(
        self,
        fallback: Callable[[int, bytes], Any],
        reads: list[Any] | None,
        encode: Callable[[object], tuple[str, bytes]] | None = None,
    ) -> Callable[[int, bytes], Any]:
        """The read of one value record. With no move and no read to
        record, this is *fallback* itself, so a read pays nothing.

        A transform receives the fields as LangGraph revives them, through
        *fallback*, because LangGraph wrote the value.

        With *encode*, each outermost record is judged here, before any event
        migration can see its value."""
        if not self.needles and reads is None:
            return fallback

        def migrate(
            stored: StoredValue,
        ) -> tuple[StoredValue, tuple[bytes, bytes] | None]:
            return self._reshaped(self._renamed(stored), fallback)

        def read(code: int, data: bytes) -> object:
            if reads is None and not self._may_hold(data):
                return fallback(code, data)
            met: list[ValueRead] = []
            relabelled = self._walk(code, data, met, migrate)
            value = fallback(code, relabelled)
            if reads is not None:
                if encode is not None and met:
                    lost = self._lost(value, met, fallback, encode)
                    met[-1] = met[-1]._replace(lost=lost)
                    met[:] = [r._replace(unfit=_refusal(r, fallback)) for r in met]
                reads.extend(met)
            return value

        return read

    def _may_hold(self, data: bytes) -> bool:
        """*data* holds every part of one needle. A plain loop, because this
        runs once per value record of every read."""
        for needle in self.needles:
            for part in needle:
                if part not in data:
                    break
            else:
                return True
        return False

    def names(self, data: bytes) -> Counter[tuple[str, str]]:
        """The live name of each value record in *data*, counted per name."""
        return Counter(read.resolved for read in self._scan(data))

    def _scan(self, data: bytes) -> list[ValueRead]:
        """Each value record in *data*, relabelled. No transform runs."""
        met: list[ValueRead] = []
        self._walk(-1, data, met, lambda stored: (self._renamed(stored), None))
        return met

    def _lost(
        self,
        value: object,
        met: list[ValueRead],
        fallback: Callable[[int, bytes], Any],
        encode: Callable[[object], tuple[str, bytes]],
    ) -> tuple[tuple[str, str], ...]:
        """Each name of *met* that is lost. A loss needs two facts: a write
        of *value* removes the name or changes its stored payload, and the
        stored record does not revive alone. So a healthy enum that a model
        coerces to ``str`` is no loss, and neither is a raw enum that its
        model rebuilds.

        A second read proves that the allowlist admits a name the write
        changed, for example the defining module of a re-export.
        """
        defined = [(_defining_name(read.resolved, value), read) for read in met]
        names = {name: read.resolved for name, read in defined}
        stored = Counter(name for name, _read in defined)
        try:
            kind, written = encode(value)
            if kind != "msgpack":
                return tuple(names.values())
            rewritten = self._scan(written)
            after = Counter(read.resolved for read in rewritten)
            kept = {(read.resolved, read.body) for read in rewritten}
            gone = stored - after
            changed = [
                (name, read)
                for name, read in defined
                if name in gone or (name, read.body) not in kept
            ]
            if not changed and after == Counter(read.resolved for read in met):
                return ()
            again = ormsgpack.unpackb(
                written, ext_hook=fallback, option=ormsgpack.OPT_NON_STR_KEYS
            )
            second = self.names(encode(again)[1])
        except ValueError, TypeError:
            return tuple(names.values())
        return (
            *(
                read.resolved
                for name, read in changed
                if not _revives_alone(read, name, fallback)
            ),
            *(after - second).elements(),
        )

    def _walk(self, code: int, data: bytes, met: list[ValueRead], step: _Step) -> bytes:
        """*data* with *step* applied to each named record, at every depth.
        It is the same object when nothing inside it changed, so an
        unchanged record is never repacked."""
        changed = False
        failed: list[ValueReadError] = []

        def nested(inner_code: int, payload: bytes) -> ormsgpack.Ext:
            nonlocal changed
            try:
                relabelled = self._walk(inner_code, payload, met, step)
            except (TransformError, FieldsNotStoredError) as error:
                # ormsgpack replaces the error of a hook with its own.
                failed.append(error)
                raise
            changed = changed or relabelled is not payload
            return ormsgpack.Ext(inner_code, relabelled)

        try:
            record = ormsgpack.unpackb(
                data, ext_hook=nested, option=ormsgpack.OPT_NON_STR_KEYS
            )
        except ormsgpack.MsgpackDecodeError:
            if failed:
                raise failed[0] from None
            return data
        stored = StoredValue.parse(code, record)
        if stored is None:
            return ormsgpack.packb(record, option=_option) if changed else data
        after, reshaped = step(stored)
        if changed or after.identity != stored.identity or reshaped is not None:
            payload = after.pack()
        else:
            payload = data
        met.append(
            ValueRead(stored.identity, after.identity, (code, payload), (), reshaped)
        )
        return payload

    def _renamed(self, stored: StoredValue) -> StoredValue:
        """*stored* under the live name of its move."""
        return stored.renamed(self.moves.get(stored.identity, stored.identity))

    def _reshaped(
        self, stored: StoredValue, fallback: Callable[[int, bytes], Any]
    ) -> tuple[StoredValue, tuple[bytes, bytes] | None]:
        """*stored* with the fields that its transform returns, and the
        packed fields before and after the transform. The pair is ``None``
        when there is no transform, or when the bytes are the same.
        LangGraph always receives the fields that the transform returned.

        Raises:
            TransformError: when the transform raises, returns a non-dict, or
                returns a value that does not encode.
            FieldsNotStoredError: when the record holds no dict of fields.
        """
        op = self.transforms.get(stored.identity)
        if op is None:
            return stored, None
        before = ormsgpack.packb(stored.fields, option=_option)
        fields = ormsgpack.unpackb(
            before, ext_hook=fallback, option=ormsgpack.OPT_NON_STR_KEYS
        )
        if not isinstance(fields, dict):
            raise FieldsNotStoredError(op, fields)
        result = transform_kwargs(op, fields)
        try:
            after = ormsgpack.packb(result, default=_msgpack_default, option=_option)
        except (TypeError, ValueError) as error:
            raise TransformError(op, error) from error
        if after == before:
            return stored, None
        reshaped = stored._replace(
            fields=ormsgpack.unpackb(
                after, ext_hook=ormsgpack.Ext, option=ormsgpack.OPT_NON_STR_KEYS
            )
        )
        return reshaped, (before, after)


_SET_NAMES = frozenset({("builtins", "set"), ("builtins", "frozenset")})


def same_stored_value(left: bytes, right: bytes) -> bool:
    """The packed *left* and *right* store the same values with the same
    types. The order of dict keys and of set members does not count. ``1``,
    ``True`` and ``1.0`` differ. A float compares by its stored bits, so a
    NaN is the same as itself, and ``-0.0`` differs from ``0.0``. An event
    and a value use this one rule."""
    return _canonical(left) == _canonical(right)


def _canonical(packed: bytes) -> object:
    """A form of *packed* that compares by stored value and stored type. Each
    node is a tuple that starts with its kind. A decoded node is never a
    tuple, so the form of an ext record cannot be mistaken for data."""
    return _form(
        ormsgpack.unpackb(packed, ext_hook=_ext_form, option=ormsgpack.OPT_NON_STR_KEYS)
    )


def _ext_form(code: int, data: bytes) -> tuple[object, ...]:
    try:
        record = ormsgpack.unpackb(
            data, ext_hook=_ext_form, option=ormsgpack.OPT_NON_STR_KEYS
        )
    except ormsgpack.MsgpackDecodeError:
        return ("ext", code, data)
    stored = StoredValue.parse(code, record)
    if (
        stored is not None
        and code == EXT_CONSTRUCTOR_SINGLE_ARG
        and stored.identity in _SET_NAMES
        and isinstance(stored.fields, list)
    ):
        return ("set", stored.name, tuple(sorted(_form(i) for i in stored.fields)))
    return ("ext", code, _form(record))


def _form(node: object) -> tuple[object, ...]:
    if isinstance(node, tuple):
        return node
    if isinstance(node, dict):
        return ("map", tuple(sorted((_form(k), _form(v)) for k, v in node.items())))
    if isinstance(node, list):
        return ("array", tuple(_form(item) for item in node))
    if isinstance(node, float):
        return ("float", struct.pack(">d", node))
    return (type(node).__name__, node)


def _refusal(read: ValueRead, fallback: Callable[[int, bytes], Any]) -> str:
    """Why the pydantic class of *read* refuses its stored fields, or empty.

    LangGraph builds the record with the constructor of its class, and on a
    refusal with ``model_construct``, with no validation. This builds it
    once more with the constructor, so its validators run again. The class
    comes from a module that the read already imported, so a stored name
    never triggers an import. Each other record counts as accepted. A
    record that LangGraph cannot build reads as raw data, and ``_lost``
    judges it. A class that does not rebuild its own dump is not judged.
    The text holds the place and the message of each error, not the stored
    value.
    """
    stored = StoredValue.read(*read.source)
    if stored.code not in (EXT_PYDANTIC_V1, EXT_PYDANTIC_V2):
        return ""
    live = getattr(sys.modules.get(stored.module), stored.name, None)
    if not is_pydantic_model(live) or not _rebuilds_its_dump(live):
        return ""
    fields = ormsgpack.unpackb(
        ormsgpack.packb(stored.fields, option=_option),
        ext_hook=fallback,
        option=ormsgpack.OPT_NON_STR_KEYS,
    )
    try:
        live(**fields)
    except Exception as error:  # LangGraph catches any type from a constructor
        errors = getattr(error, "errors", None)
        if not callable(errors):  # not a pydantic ValidationError
            return f"the constructor raised {type(error).__name__}"
        return "; ".join(
            f"{'.'.join(map(str, e['loc'])) or 'the value'}: {e['msg']}"
            for e in errors()
        )
    return ""


@functools.cache
def _rebuilds_its_dump(live: type) -> bool:
    """The pydantic class *live* builds a value from each live sample, and
    its constructor accepts the dump of that value.

    LangGraph builds every stored value of a class that fails this, for
    example a class with a field alias, with ``model_construct``. So a
    refusal of its stored fields does not show a stale shape.
    """
    from langgraph_events.serde.migrations._value_shapes import (  # noqa: PLC0415 - a gate module, read only when a plan judges a model
        LiveShape,
    )

    samples = LiveShape.of(live).samples
    try:
        for sample in samples:
            live(**cast("Any", live)(**sample).model_dump())
    except Exception:  # a constructor can raise any type
        return False
    return bool(samples)


def _revives_alone(
    read: ValueRead, name: tuple[str, str], fallback: Callable[[int, bytes], Any]
) -> bool:
    """The stored record of *read* alone revives as the class *name*.

    A raw data type never counts, even when the stored name is bound to it,
    because LangGraph returns that same type for a record it cannot revive.
    """
    revived = type(fallback(*read.source))
    return (
        revived not in _RAW_DATA_TYPES
        and (
            revived.__module__,
            revived.__name__,
        )
        == name
    )


def _defining_name(identity: tuple[str, str], value: object) -> tuple[str, str]:
    """The name that a write of the class bound at *identity* stores.

    Only a module that is already imported counts, so a stored name never
    triggers an import. An unbound name stays as it is. When a module
    ``__getattr__`` raises, *value*, the revived record, names the class.
    """
    try:
        found = getattr(sys.modules.get(identity[0]), identity[1], None)
    except Exception:  # a module __getattr__ can raise any type
        found = type(value) if type(value).__name__ == identity[1] else None
        if found is None:
            return identity
    return (found.__module__, found.__name__) if isinstance(found, type) else identity
