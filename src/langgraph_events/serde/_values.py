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
import sys
import types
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
    _TRANSFORM_ATTR,
    _VALUE_SOURCES_ATTR,
    Migration,
    MoveValue,
    TransformFields,
    ValueIdentity,
    _resolve_identity,
    _transform_kwargs,
    _unreachable_migrate_from_siblings,
    live_value_class,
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


def _annotation_types(
    tp: object, followed: set[object] | None = None
) -> Iterator[object]:
    """*tp* and every type under it, depth first: each type argument, the
    class of a generic alias, the value of a type alias, and the enum of a
    ``Literal`` member. *followed* holds each alias of this walk, so each
    alias is evaluated once. A name that only ``TYPE_CHECKING`` imports stays
    an unresolved reference. An alias that cannot be evaluated is opaque.
    """
    followed = set() if followed is None else followed
    yield tp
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
                yield from _annotation_types(value, followed)
    elif isinstance(origin, type):
        yield origin
    for arg in typing.get_args(tp):
        yield from _annotation_types(arg, followed)


def _is_pydantic_model(tp: object) -> TypeGuard[type]:
    """Duck-typed the same way the LangGraph serializer decides to write
    a pydantic ext record: a class with a callable ``model_dump`` (v2)
    or a callable ``dict`` (v1). Both decode branches upstream revive by
    ``__name__`` and return the dump dict on a miss."""
    return isinstance(tp, type) and (
        callable(getattr(tp, "model_dump", None)) or callable(getattr(tp, "dict", None))
    )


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


def _is_value_class(tp: object, first_party: Collection[str] = ()) -> bool:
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
        or _is_pydantic_model(tp)
        or dataclasses.is_dataclass(tp)
        or _is_named_tuple(tp)
    )


def _is_field_container(tp: object) -> bool:
    """*tp* is a ``TypedDict`` or a ``NamedTuple``, whose fields can hold a
    value class."""
    return typing.is_typeddict(tp) or _is_named_tuple(tp)


def _value_hints(cls: type) -> Iterable[object]:
    """The annotation of each stored field of *cls*."""
    if _is_field_container(cls):
        return typing.get_type_hints(
            cls, localns=_enclosing_names(cls), format=annotationlib.Format.FORWARDREF
        ).values()
    if dataclasses.is_dataclass(cls):
        return _field_hints(cls).values()
    model_fields: Mapping[str, Any] = getattr(cls, "model_fields", {})
    return [info.annotation for info in model_fields.values()]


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
    reached: Mapping[ValueIdentity, type] = dataclasses.field(default_factory=dict)
    """Each reached value class that its module binds, at any depth, also
    inside a model dump, where a model has no record of its own."""

    @classmethod
    def reach(
        cls,
        events: Iterable[type],
        channel_types: Mapping[str, object],
        roots: Iterable[type] = (),
    ) -> ValueScope:
        """Raises ``ValueError`` for a reached class that is not bound at
        module level under its ``__name__``. The message names the field or
        the channel."""
        roots = tuple(roots)
        first_party = {root.__module__ for root in roots}
        classes: dict[ValueIdentity, type] = {}
        reached: dict[ValueIdentity, type] = {}
        seen: set[tuple[object, bool]] = set()

        def visit(tp: object, where: str, *, dumped: bool) -> None:
            for inner in _annotation_types(tp):
                stored_by_name = _is_value_class(inner, first_party)
                if not stored_by_name and not _is_field_container(inner):
                    continue
                if (inner, dumped) in seen:
                    continue
                seen.add((inner, dumped))
                value = cast("type", inner)
                is_enum = issubclass(value, enum.Enum)
                # An enum in a model dump with no identity is not an error:
                # a read can still validate the raw value into the field.
                if stored_by_name and (
                    not dumped
                    or (
                        is_enum
                        and live_value_class(value.__module__, value.__name__) is value
                    )
                ):
                    classes[_bound(value, where)] = value
                if _TRANSFORM_ATTR in value.__dict__:
                    reached[_bound(value, where)] = value
                elif (
                    stored_by_name
                    and live_value_class(value.__module__, value.__name__) is value
                ):
                    reached[ValueIdentity(value.__module__, value.__name__)] = value
                if not is_enum:
                    below_model = dumped or _is_pydantic_model(value)
                    for hint in _value_hints(value):
                        visit(hint, where, dumped=below_model)

        for event in events:
            for field, tp in _field_hints(event).items():
                visit(tp, f"{event.__qualname__}.{field}", dumped=False)
        for channel, tp in channel_types.items():
            visit(tp, f"channel {channel!r}", dumped=False)
        for root in roots:
            visit(root, f"values= entry {root.__qualname__}", dumped=False)
        return cls(classes, reached)

    def decorated_transforms(self) -> tuple[Migration, ...]:
        """One class-stage transform per reached ``@transform_fields`` value
        class. Its key is ``transform <module>:<name> via <callable>``."""
        return tuple(
            Migration(
                (
                    TransformFields(
                        identity.module,
                        identity.name,
                        value.__dict__[_TRANSFORM_ATTR],
                    ),
                ),
                name=f"transform {identity.label}",
            )
            for identity, value in self.reached.items()
            if _TRANSFORM_ATTR in value.__dict__
        )

    def value_transforms(
        self,
        transform_table: Mapping[tuple[str, str], TransformFields],
        events: Mapping[tuple[str, str], type],
    ) -> dict[tuple[str, str], type]:
        """The reached value class of each transform in *transform_table*
        that is not keyed on an event.

        Raises:
            ValueError: when a transform names a class that is neither an
                event nor a value class of this scope, or a value class
                that stores no field names.
        """
        found: dict[tuple[str, str], type] = {}
        for key, op in transform_table.items():
            value = self.reached.get(ValueIdentity(*key))
            label = f"TransformFields({op.module}:{op.qualname!r})"
            if value is not None:
                found[key] = _transformable(value, label)
            elif not _is_event_identity(key, events):
                raise ValueError(
                    f"{label} names a class that is neither an event nor a "
                    f"value class that this serde reaches, so the transform "
                    f"would never run. Key a value transform on a class that "
                    f"an event field or a channel type reaches, or pass the "
                    f"class in values=."
                )
        return found

    def decorated_moves(self) -> tuple[Migration, ...]:
        """One migration per reached class with ``@migrate_value_from``."""
        return tuple(
            Migration(
                tuple(
                    MoveValue(module, name, value)
                    for module, name in value.__dict__[_VALUE_SOURCES_ATTR]
                ),
                name=identity.label,
            )
            for identity, value in self.classes.items()
            if _VALUE_SOURCES_ATTR in value.__dict__
        )

    def unreached_siblings(self, modules: Iterable[str]) -> list[type]:
        """Each ``@migrate_value_from`` class in *modules* or in a module
        of this scope that the walk did not reach. Its move does nothing."""
        return _unreachable_migrate_from_siblings(
            self.classes, marker=_VALUE_SOURCES_ATTR, modules=modules
        )

    def unreached_transforms(self, modules: Iterable[str]) -> list[type]:
        """Each ``@transform_fields`` value class in *modules* or in a module
        of this scope that the walk did not reach. Its transform does
        nothing. An event class is not a value class, so it is left out."""
        return [
            cls
            for cls in _unreachable_migrate_from_siblings(
                self.reached, marker=_TRANSFORM_ATTR, modules=modules
            )
            if not issubclass(cls, (Event, Namespace))
        ]


def _is_event_identity(
    key: tuple[str, str], events: Mapping[tuple[str, str], type]
) -> bool:
    """*key* resolves to an event class, by *events* first, then by import."""
    try:
        found = _resolve_identity(*key, scope=events)
    except ImportError, AttributeError:
        return False
    return isinstance(found, type) and issubclass(found, Event)


def _transformable(cls: type, label: str) -> type:
    """*cls*, when a transform can reshape its stored fields.

    An enum and a ``NamedTuple`` store no field names, so they are refused.
    """
    if issubclass(cls, enum.Enum) or _is_named_tuple(cls):
        raise ValueError(
            f"{label}: {cls.__qualname__} stores no field names, so a "
            f"transform cannot reshape it. Only a dataclass or a pydantic "
            f"model can carry a value transform."
        )
    return cls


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


class ValueRead(NamedTuple):
    """One named record that a read met in the stored bytes. *source* is its
    ext code and its bytes after the relabel."""

    stored: tuple[str, str]
    resolved: tuple[str, str]
    source: tuple[int, bytes]
    lost: tuple[tuple[str, str], ...] = ()
    transformed: bool = False

    @property
    def touched(self) -> bool:
        """A rewrite stores this value under another identity, or with
        other fields."""
        return self.stored != self.resolved or self.transformed


class _Nested(NamedTuple):
    """A field of a pydantic model whose dump holds a model that a
    transform reshapes. A dump stores that model as a plain dict."""

    field: str
    many: bool
    identity: tuple[str, str]


def _nested_plans(
    transformed: Collection[type], roots: Iterable[type]
) -> dict[tuple[str, str], tuple[_Nested, ...]]:
    """For each pydantic model under *roots*, the fields whose dump holds a
    class of *transformed*, at any depth.

    A dump stores every nested class as a plain dict, so only a pydantic
    model under ``T``, ``T | None`` or a list, tuple, set or frozenset of
    ``T`` is placed. Any other annotation that leads to a transformed class
    is refused, because the dump does not say which class a dict is.

    Raises:
        ValueError: on a field that leads to a transformed class through an
            annotation that is not placed.
    """
    plans: dict[type, tuple[_Nested, ...]] = {}
    walking: set[type] = set()

    def carries(tp: object) -> bool:
        """A dump of *tp* can hold a transformed class."""
        if tp in transformed:
            return True
        if not isinstance(tp, type) or tp in walking:
            return False
        if _is_pydantic_model(tp):
            return bool(plan(tp))
        if not (dataclasses.is_dataclass(tp) or _is_field_container(tp)):
            return False
        walking.add(tp)
        try:
            return any(
                carries(inner)
                for hint in _value_hints(tp)
                for inner in _annotation_types(hint)
            )
        finally:
            walking.discard(tp)

    def plan(cls: type) -> tuple[_Nested, ...]:
        if cls in plans or cls in walking:
            return plans.get(cls, ())
        walking.add(cls)
        found: list[_Nested] = []
        for name, info in getattr(cls, "model_fields", {}).items():
            held = {
                tp
                for tp in _annotation_types(info.annotation)
                if tp is not cls and carries(tp)
            }
            if not held:
                continue
            placed = _placed_model(info.annotation)
            if placed is None or {placed[1]} != held:
                raise ValueError(
                    f"{cls.__qualname__}.{name} is annotated "
                    f"{info.annotation!r}, and its dump can hold a value class "
                    f"that a transform reshapes. A transform runs inside a "
                    f"dump only on a pydantic model T annotated T, T | None, "
                    f"or a list, tuple, set or frozenset of T."
                )
            many, model = placed
            found.append(_Nested(name, many, (model.__module__, model.__name__)))
        walking.discard(cls)
        plans[cls] = tuple(found)
        return plans[cls]

    for root in (*roots, *transformed):
        if _is_pydantic_model(root):
            plan(root)
    return {
        (cls.__module__, cls.__name__): found for cls, found in plans.items() if found
    }


_COLLECTIONS = (list, tuple, set, frozenset)


def _placed_model(annotation: object) -> tuple[bool, type] | None:
    """``(many, model)`` when *annotation* is ``T``, ``T | None``, or a
    list, ``tuple[T, ...]``, set or frozenset of ``T``, for one pydantic
    model ``T``."""
    args = typing.get_args(annotation)
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        rest = [arg for arg in args if arg is not type(None)]
        return _placed_model(rest[0]) if len(rest) == 1 else None
    origin = typing.get_origin(annotation)
    if origin is tuple and args[1:] != (Ellipsis,):
        return None
    if origin in _COLLECTIONS and args:
        inner = _placed_model(args[0])
        return None if inner is None or inner[0] else (True, inner[1])
    if _is_pydantic_model(annotation):
        return False, annotation
    return None


@dataclass(frozen=True)
class ValueReader:
    """Relabels each moved value in the stored bytes, then calls LangGraph."""

    moves: Mapping[tuple[str, str], tuple[str, str]]
    needles: tuple[tuple[bytes, ...], ...]
    """A record is read here only when its bytes hold every part of one
    needle: the module of a move, or the module and the name of a class
    that a transform reshapes or whose dump holds one."""
    transforms: Mapping[tuple[str, str], TransformFields]
    nested: Mapping[tuple[str, str], tuple[_Nested, ...]]

    @classmethod
    def build(
        cls,
        move_table: Mapping[tuple[str, str], type],
        transform_table: Mapping[tuple[str, str], TransformFields],
        transformed: Mapping[tuple[str, str], type],
        scope: ValueScope,
    ) -> ValueReader:
        """The reader of the moves in *move_table* and of the transforms in
        *transform_table* that *transformed* names as value transforms."""
        nested = _nested_plans(frozenset(transformed.values()), scope.classes.values())
        reshaped = {*transformed, *nested}
        return cls(
            moves={
                source: (target.__module__, target.__name__)
                for source, target in move_table.items()
            },
            needles=(
                *((module.encode(),) for module in {m for m, _n in move_table}),
                *((module.encode(), name.encode()) for module, name in reshaped),
            ),
            transforms={key: transform_table[key] for key in transformed},
            nested=nested,
        )

    def hook(
        self,
        fallback: Callable[[int, bytes], Any],
        reads: list[Any] | None,
        encode: Callable[[object], tuple[str, bytes]] | None = None,
    ) -> Callable[[int, bytes], Any]:
        """The read of one value record. With no move and no read to
        record, this is *fallback* itself, so a read pays nothing.

        With *encode*, each outermost record is judged here, before any event
        migration can see its value."""
        if not self.needles and reads is None:
            return fallback

        def read(code: int, data: bytes) -> object:
            if reads is None and not self._may_hold(data):
                return fallback(code, data)
            met: list[ValueRead] = []
            relabelled = self._relabel(code, data, met, fallback)
            value = fallback(code, relabelled)
            if reads is not None:
                if encode is not None and met:
                    lost = self._lost(value, met, fallback, encode)
                    met[-1] = met[-1]._replace(lost=lost)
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
        met: list[ValueRead] = []
        self._relabel(-1, data, met)
        return Counter(read.resolved for read in met)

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
            rewritten: list[ValueRead] = []
            self._relabel(-1, written, rewritten)
            after = Counter(read.resolved for read in rewritten)
            kept = {(read.resolved, _stored_body(read)) for read in rewritten}
            gone = stored - after
            changed = [
                (name, read)
                for name, read in defined
                if name in gone or (name, _stored_body(read)) not in kept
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

    def _relabel(
        self,
        code: int,
        data: bytes,
        met: list[ValueRead],
        fallback: Callable[[int, bytes], Any] | None = None,
    ) -> bytes:
        """*data* with each moved name replaced, and, with *fallback*, each
        transformed record reshaped. It is the same object when nothing
        inside it changed, so an unchanged record is never repacked."""
        changed = False
        transformed = False

        def nested(inner_code: int, payload: bytes) -> ormsgpack.Ext:
            nonlocal changed
            relabelled = self._relabel(inner_code, payload, met, fallback)
            changed = changed or relabelled is not payload
            return ormsgpack.Ext(inner_code, relabelled)

        try:
            record = ormsgpack.unpackb(
                data, ext_hook=nested, option=ormsgpack.OPT_NON_STR_KEYS
            )
        except ormsgpack.MsgpackDecodeError:
            return data
        identity = _named_record(code, record)
        resolved = None if identity is None else self.moves.get(identity, identity)
        if identity is not None and resolved != identity:
            record[0:2] = resolved
            changed = True
        if (
            fallback is not None
            and resolved is not None
            and isinstance(record[2], dict)
        ):
            reshaped = self._reshape(resolved, record[2], fallback)
            if reshaped is not record[2]:
                record[2] = reshaped
                changed = transformed = True
        payload = ormsgpack.packb(record, option=_option) if changed else data
        if identity is not None and resolved is not None:
            met.append(
                ValueRead(identity, resolved, (code, payload), transformed=transformed)
            )
        return payload

    def _reshape(
        self,
        identity: tuple[str, str],
        fields: dict[str, Any],
        fallback: Callable[[int, bytes], Any],
    ) -> dict[str, Any]:
        """*fields* of a record of *identity* after the transforms of its
        nested dumps and then its own. It is the same object when no
        transform changed it."""
        result = fields
        for slot in self.nested.get(identity, ()):
            held = result.get(slot.field)
            if slot.many and isinstance(held, list):
                items = [
                    self._reshape(slot.identity, item, fallback)
                    if isinstance(item, dict)
                    else item
                    for item in held
                ]
                if any(a is not b for a, b in zip(items, held, strict=True)):
                    result = {**result, slot.field: items}
            elif not slot.many and isinstance(held, dict):
                inner = self._reshape(slot.identity, held, fallback)
                if inner is not held:
                    result = {**result, slot.field: inner}
        op = self.transforms.get(identity)
        if op is None:
            return result
        before = ormsgpack.packb(result, option=_option)
        revived = ormsgpack.unpackb(
            before, ext_hook=fallback, option=ormsgpack.OPT_NON_STR_KEYS
        )
        after = ormsgpack.packb(
            _transform_kwargs(op, revived), default=_msgpack_default, option=_option
        )
        if after == before:
            return result
        return cast(
            "dict[str, Any]",
            ormsgpack.unpackb(
                after, ext_hook=ormsgpack.Ext, option=ormsgpack.OPT_NON_STR_KEYS
            ),
        )


def _stored_body(read: ValueRead) -> bytes:
    """The stored record of *read* without its ``module`` and ``name``."""
    record = ormsgpack.unpackb(
        read.source[1], ext_hook=ormsgpack.Ext, option=ormsgpack.OPT_NON_STR_KEYS
    )
    return ormsgpack.packb(record[2:], option=_option)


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


def _named_record(code: int, record: object) -> tuple[str, str] | None:
    """The ``(module, name)`` that the LangGraph record *record* stores."""
    if (
        code in _NAMED_RECORD_CODES
        and isinstance(record, list)
        and len(record) >= 3
        and isinstance(record[0], str)
        and isinstance(record[1], str)
    ):
        return record[0], record[1]
    return None
