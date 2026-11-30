"""``NamespaceAwareSerde`` — qualname-keyed roundtrip for nested events.

LangGraph's ``JsonPlusSerializer`` encodes dataclass identity by
``(__module__, __name__)``. For events nested inside a ``Namespace``,
``__name__`` is leaf-only (e.g. ``"Approved"`` for ``Persona.Approve.Approved``)
and therefore collides across namespaces. We override the dataclass branch
to encode by ``(__module__, __qualname__)`` and revive via attribute walk.

We depend on a few private helpers from
``langgraph.checkpoint.serde.jsonplus`` (``_msgpack_default``, ``_option``).
They have been stable for some time but are technically private — pin a
compatible LangGraph version.
"""

import contextlib
import dataclasses
import re
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NamedTuple

import ormsgpack
from langgraph.types import Interrupt

from langgraph_events.serde._ext_codes import (
    EXT_FOLD_CONTRIBUTIONS,
    EXT_INTERRUPT,
    EXT_NAMESPACE_AWARE_EVENT,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    from langgraph_events.serde.migrations._core import Migration, MigrationTables
from langgraph.checkpoint.serde.jsonplus import (
    EXT_CONSTRUCTOR_KW_ARGS,
    JsonPlusSerializer,
)

try:
    from langgraph.checkpoint.serde.jsonplus import (
        _msgpack_default,
        _option,
    )
except ImportError as exc:  # pragma: no cover - smoke fence on LangGraph drift
    raise ImportError(
        "langgraph_events.serde.NamespaceAwareSerde depends on private "
        "helpers from langgraph.checkpoint.serde.jsonplus "
        "(_msgpack_default, _option). They appear to have moved or been "
        "renamed. Pin a compatible LangGraph version, or open an issue "
        "against langgraph-events."
    ) from exc

# Smoke fence on the per-instance ``_unpack_ext_hook`` attribute: ``loads_typed``
# threads it through ``_make_ext_hook`` as the fallback for ext codes we don't
# own (#68). Failing fast at import time gives a single actionable error
# instead of an ``AttributeError`` deep in the first checkpoint load if a
# future LangGraph rev renames or hides the attribute.
if not hasattr(JsonPlusSerializer(), "_unpack_ext_hook"):  # pragma: no cover
    raise ImportError(
        "langgraph_events.serde.NamespaceAwareSerde depends on the "
        "per-instance ``JsonPlusSerializer._unpack_ext_hook`` attribute. "
        "It appears to have been renamed or removed. Pin a compatible "
        "LangGraph version (langgraph-checkpoint>=4.0.3 is supported), "
        "or open an issue against langgraph-events."
    )

# The dataclass ``TypeError`` for a kwarg the class does not declare.
# ``_revival_remedy`` and the revive gate's failure hint both read the
# field name out of it.
_UNEXPECTED_KWARG_RE = re.compile(r"unexpected keyword argument '(\w+)'")

# Imported AFTER ``_UNEXPECTED_KWARG_RE`` and ``_option`` are bound: ``_core``
# pulls in the ``serde.migrations`` package whose ``__init__`` re-exports
# ``testing``, which imports those names back from this module. Defining them
# first lets that re-entry resolve against a partially-initialized
# ``_jsonplus`` without a circular import.
from langgraph_events._identity import Identity  # noqa: E402
from langgraph_events.serde._framework import FRAMEWORK_MIGRATIONS  # noqa: E402
from langgraph_events.serde._value_shapes import ValueShape  # noqa: E402
from langgraph_events.serde._values import (  # noqa: E402
    FieldCodec,
    ValueRead,
    ValueReader,
    ValueScope,
)
from langgraph_events.serde.migrations._core import (  # noqa: E402
    _TRANSFORM_ATTR,
    _VALUE_SOURCES_ATTR,
    PROGRAM,
    TARGET_PLACEHOLDER,
    MigrationSet,
    SplitEvent,
    TransformFields,
    ValueIdentity,
    _callable_id,
    _CallableError,
    _collect_decorated_migrations,
    _flatten_and_validate,
    _init_fields,
    _resolve_identity,
    _unreachable_migrate_from_siblings,
)


class UnrevivedIdentity(NamedTuple):
    """Placeholder for an interrupt identity that could not be revived,
    produced only inside :meth:`NamespaceAwareSerde.tolerate_unresolved`.

    Carries the identity exactly as stored: ``module`` and ``qualname``.
    None of the original fields carry over. There is no live class to
    hold them. Not an ``Event`` subclass: a caller must never mistake
    this for a real, dispatchable event.

    Exists for ``EventStore.threads_paused_on()``/``abandon()``. These
    are the retirement tools that must keep working on a thread whose
    paused class was deleted before every thread was settled. Every
    other read path stays strict: an unrevivable identity there is a
    genuine bug and must raise, not degrade silently.
    """

    module: str
    qualname: str


class EventRead(NamedTuple):
    """One stored event record that a read revived.

    *stored* and *resolved* are ``(module, qualname)`` identities. *touched*
    is ``True`` when the migration table rewrote the record. *built* holds
    each field value that the migration added or replaced, as the object
    the event holds. A stored value that the migration kept is not in it.
    *nested* counts the reads inside this record. They come just before it.
    """

    stored: tuple[str, str]
    resolved: tuple[str, str]
    touched: bool
    built: tuple[object, ...]
    nested: int


StoredRead = EventRead | ValueRead


"""One stored record that a read met: an event or a recorded value."""

DecodedValue = tuple[object, tuple[StoredRead, ...]]
"""One value that ``loads_typed`` returned, and the :data:`StoredRead` of
each stored record that its decode read, in read order."""


def _scan_identities(data: bytes) -> list[tuple[str, str]]:
    """Every ``(module, qualname)`` event identity stored in *data*, in
    read order, outer record before the records nested inside it.

    Class-blind: imports nothing and constructs nothing, so it cannot go
    stale when a class moves. Recurses into every ext payload, ours and
    upstream's, and ignores a payload that is not itself msgpack. An
    event inside a pydantic field is upstream ext 5 under ``__name__``
    only, so it is not seen here, as it is not seen by the migration
    tables on read.
    """
    found: list[tuple[str, str]] = []

    def hook(code: int, payload: bytes) -> None:
        # Remember the slot before recursing, so the outer record lands
        # ahead of the records nested inside its kwargs.
        slot = len(found)
        try:
            inner = ormsgpack.unpackb(
                payload, ext_hook=hook, option=ormsgpack.OPT_NON_STR_KEYS
            )
        except ormsgpack.MsgpackDecodeError:
            return None
        if (
            code == EXT_NAMESPACE_AWARE_EVENT
            and isinstance(inner, (list, tuple))
            and len(inner) == 3
            and isinstance(inner[0], str)
            and isinstance(inner[1], str)
        ):
            found.insert(slot, (inner[0], inner[1]))
        return None

    ormsgpack.unpackb(data, ext_hook=hook, option=ormsgpack.OPT_NON_STR_KEYS)
    return found


def _revival_remedy(qualname: str, exc: Exception) -> str:
    """The actionable second sentence of a ``Cannot revive`` message.

    *exc* is ``ImportError``/``AttributeError`` (the identity resolves to
    no live class at all), ``TypeError`` (it resolves, but the stored
    kwargs and the class's fields disagree), ``TransformError`` (a
    ``TransformFields`` raised, or returned a non-dict), or
    ``SplitError`` (a ``SplitEvent`` raised, or returned the wrong
    shape). Each needs a different remedy. "Map onto a tombstone with
    @migrate_from" is right for the first case: there is no live class
    yet. It is wrong for the second case, where *qualname* may already
    **be** the tombstone: redecorating it with the decorator it already
    carries fixes nothing.
    """
    op = exc.op if isinstance(exc, _CallableError) else None
    if isinstance(op, SplitEvent):
        return (
            f"The migration split {op.module}:{op.qualname} via "
            f"{_callable_id(op.select)} must accept a "
            f"payload of every era. It must return None when the "
            f"discriminating value is absent or None, or a (target, kwargs) "
            f"tuple whose target is in targets=. See 'Splitting one stored "
            f"event into two on a payload value' in docs/event-migrations.md."
        )
    if isinstance(op, TransformFields):
        return (
            f"The migration transform {op.module}:{op.qualname} via "
            f"{_callable_id(op.transform)} must accept a "
            f"payload from every era and return a dict. Guard a key that can "
            f"be absent or None: kw.pop('x', None) and a None check. See "
            f"'Dropping, merging or retyping a field' in "
            f"docs/event-migrations.md."
        )
    if not isinstance(exc, TypeError):
        return (
            "The class may have been renamed or removed since the "
            "checkpoint was written. Settle the thread with "
            "abandon()/aabandon() before deleting the class, or map the "
            f"dead identity onto a tombstone class with "
            f"@migrate_from({qualname!r})."
        )
    match = _UNEXPECTED_KWARG_RE.search(str(exc))
    if match is None:
        return (
            f"{qualname}'s fields no longer match the stored payload — "
            f"the class may have gained a required field with no default "
            f"and no AddField. Align the class with the payload's shape, "
            f"or back-fill the field with a migration."
        )
    field = match.group(1)
    return (
        f"{qualname} does not declare the field {field!r} the stored "
        f"payload carries. Add {field!r} to the class, matching the "
        f"old class's shape, or drop it from the payload with "
        f"@transform_fields. If a release deleted the migration that dropped "
        f"{field!r}, the store was not rewritten. Roll back to the release "
        f"that holds the migration, then run: {PROGRAM} rewrite "
        f"{TARGET_PLACEHOLDER} --apply --expect <fingerprint of that release>"
    )


def _make_default(
    legacy_write: bool,
    oldest_historic: dict[tuple[str, str], tuple[str, str]],
    refusals: list[str],
) -> Callable[[Any], Any]:
    """Build the ``default=`` hook ormsgpack uses for unknown types.

    Closure so the per-serde ``legacy_write`` flag and ``oldest_historic``
    map thread down into recursive sub-encodes (Interrupt-wrapped values,
    etc.) without relying on module-level state.

    *refusals* collects the message of every write this hook refuses.
    ormsgpack swallows an exception raised inside ``default`` and raises
    its own ``MsgpackEncodeError`` with no cause chained. The caller
    reads *refusals* after that error to raise the real ``ValueError``.
    This mirrors *errors* in :func:`_make_ext_hook` on the read path.

    ``oldest_historic`` is built at construction from the serde's
    ``namespaces=`` scope. Encoding under an oldest historic identity is
    gated on the class being in this map — out-of-scope decorated classes
    fall through to their current qualname so bytes never reference a
    historic name the serde's own read path can't migrate back.

    Only fields with ``init=True`` are written: an ``init=False`` field is
    rebuilt by the constructor on read, which rejects it as a kwarg (#172).
    """

    def _default(obj: object) -> object:
        if isinstance(obj, UnrevivedIdentity):
            # #170: a read-side placeholder must never become a stored
            # value. Upstream's hook would encode this named tuple by
            # class name, so it would round-trip and a strict read could
            # not tell it from a real event.
            refusals.append(
                f"Refusing to store {obj.module}:{obj.qualname}: it is an "
                f"UnrevivedIdentity placeholder, and a placeholder must never "
                f"be stored. Recover the class with a tombstone, see "
                f"'Recovering a delete-first deployment' in "
                f"docs/retiring-interrupted.md."
            )
            raise ValueError(refusals[-1])
        if isinstance(obj, Event) and dataclasses.is_dataclass(obj):
            cls = obj.__class__
            module, qualname = cls.__module__, cls.__qualname__
            if legacy_write:
                # Consult the serde's scoped map (not ``__lge_migrate_from__``
                # on the class) so encode/decode scope stays symmetric: bytes
                # are only relabelled under a historic identity the read-side
                # rename table knows how to migrate. Subclasses inherit
                # neither the parent's history nor its scope mapping —
                # ``oldest_historic`` only records identities the namespace
                # walk reached directly via ``__dict__``.
                if (oldest := oldest_historic.get((module, qualname))) is not None:
                    module, qualname = oldest
            return ormsgpack.Ext(
                EXT_NAMESPACE_AWARE_EVENT,
                ormsgpack.packb(
                    (
                        module,
                        qualname,
                        {
                            f.name: getattr(obj, f.name)
                            for f in dataclasses.fields(obj)
                            if f.init
                        },
                    ),
                    default=_default,
                    option=_option,
                ),
            )
        if isinstance(obj, Interrupt):
            # LangGraph wraps every interrupted value in this dataclass
            # before checkpointing. Re-encoding through our own ``default``
            # (rather than letting upstream's dataclass branch handle it)
            # is what keeps a nested namespaced ``Interrupted`` subclass
            # inside ``obj.value`` reachable through this hook and revivable
            # under EXT_NAMESPACE_AWARE_EVENT.
            #
            # Tracks (value, id, response_schema) explicitly rather than
            # walking ``dataclasses.fields(obj)`` — Interrupt has a custom
            # ``__init__`` that doesn't accept arbitrary kwargs, so a
            # generic walk would not round-trip cleanly anyway.
            # ``it_matches_the_schema_we_encode`` in tests/test_serde.py
            # guards against silent field drift.
            #
            # LangGraph 1.2 adds ``response_schema``. Without one, the pair
            # encoding stays. So a langgraph-events version without LangGraph
            # 1.2 support can still read the checkpoint.
            schema = getattr(obj, "response_schema", None)
            fields = (
                (obj.value, obj.id) if schema is None else (obj.value, obj.id, schema)
            )
            return ormsgpack.Ext(
                EXT_INTERRUPT,
                ormsgpack.packb(fields, default=_default, option=_option),
            )
        if isinstance(obj, _Contributions):
            return ormsgpack.Ext(
                EXT_FOLD_CONTRIBUTIONS,
                ormsgpack.packb(obj.events, default=_default, option=_option),
            )
        return _msgpack_default(obj)

    return _default


def _same_bytes(left: dict[str, Any], right: dict[str, Any]) -> bool:
    """Whether two kwargs encode to the same bytes. A tuple and a list
    differ in Python, but both encode as one msgpack array.

    A value that does not encode makes the kwargs differ. The rewrite
    then refuses the record when it encodes the value.
    """
    default = _make_default(False, {}, [])
    try:
        return ormsgpack.packb(
            left, default=default, option=_option
        ) == ormsgpack.packb(right, default=default, option=_option)
    except TypeError:
        return False


def _encode_fields(fields: object) -> bytes:
    """*fields* packed as LangGraph packs the fields of a value. LangGraph
    writes an event inside a value as a plain dataclass record."""
    return ormsgpack.packb(fields, default=_msgpack_default, option=_option)


def _value_transform_remedy(exc: _CallableError) -> str:
    """The second sentence of a failed value transform. A value has no
    split, so the operation is a transform."""
    op = exc.op
    via = _callable_id(op.transform if isinstance(op, TransformFields) else op.select)
    return (
        f"The transform {op.module}:{op.qualname} via {via} "
        f"must accept the fields of every era, including the fields that the "
        f"current release writes, and return a dict that LangGraph can encode. "
        f"Guard a key that can be absent or None. See 'Reshaping the fields of "
        f"a value class' in docs/event-migrations.md."
    )


def _make_ext_hook(
    errors: list[str],
    fallback: Callable[[int, bytes], Any],
    tables: MigrationTables,
    scope: dict[tuple[str, str], type],
    *,
    values: ValueReader,
    unresolved: list[UnrevivedIdentity] | None = None,
    reads: list[StoredRead] | None = None,
    encode: Callable[[object], tuple[str, bytes]] | None = None,
) -> Callable[[int, bytes], Any]:
    """Build an ext-hook that records revival errors into *errors*.

    *scope* is the serde's ``namespaces=`` map, consulted ahead of the
    import walk so revival lands on the classes this serde was built with
    — the read-side mirror of the encoder's ``oldest_historic`` map.

    ormsgpack swallows the original exception from an ext-hook and re-raises
    a generic ``ValueError("ext_hook failed")``. The error list lets
    ``loads_typed`` reconstruct an actionable message after the fact.

    *fallback* handles ext codes we don't own (everything emitted by
    upstream's ``_msgpack_default`` — Pydantic models, plain dataclasses,
    ``UUID``s, ``datetime``s, etc.). Callers thread the parent's
    *per-instance* ``_unpack_ext_hook`` here rather than the module-level
    alias from ``langgraph.checkpoint.serde.jsonplus``: in
    ``langgraph-checkpoint>=4.0.3`` that alias is hardcoded strict
    (``allowed_modules=None``) and silently demotes non-event payloads to
    plain ``dict`` regardless of ``LANGGRAPH_STRICT_MSGPACK`` or the
    constructor's ``allowed_msgpack_modules`` argument (#68).

    *unresolved*, when not ``None``, is a collector. An unrevivable
    ``EXT_NAMESPACE_AWARE_EVENT`` identity is then appended to it and
    returned as an :class:`UnrevivedIdentity` instead of raising. Only
    ``NamespaceAwareSerde.tolerate_unresolved`` passes one. Every other
    caller keeps the strict default.

    *reads*, when not ``None``, is a second collector. Every stored
    ``EXT_NAMESPACE_AWARE_EVENT`` record is appended to it as a
    :class:`EventRead`, touched or not, and each named value as a
    :class:`ValueRead`. Only ``NamespaceAwareSerde._record_reads``
    passes one.

    *values* reads every record that LangGraph owns. With no move and
    no *reads*, its hook is *fallback* itself.
    """

    def revive_fields(payload: bytes) -> Any:  # noqa: ANN401 - any stored record
        # LangGraph wrote the value, events inside it included, so its own
        # hook reads the fields. Nested values were already reshaped.
        return ormsgpack.unpackb(
            payload, ext_hook=fallback, option=ormsgpack.OPT_NON_STR_KEYS
        )

    read_value = values.hook(
        fallback, reads, FieldCodec(revive_fields, _encode_fields), encode
    )

    def _read_value(code: int, data: bytes) -> object:
        try:
            return read_value(code, data)
        except _CallableError as exc:
            if unresolved is not None:
                # As for an event: a retirement or rewrite read degrades, so
                # the plan refuses the thread with a reason.
                placeholder = UnrevivedIdentity(exc.op.module, exc.op.qualname)
                unresolved.append(placeholder)
                return placeholder
            errors.append(
                f"Cannot revive the value {exc.op.module}:{exc.op.qualname}: "
                f"{exc}. {_value_transform_remedy(exc)}"
            )
            raise

    def _ext_hook(code: int, data: bytes) -> object:
        start = 0 if reads is None else len(reads)
        if code == EXT_INTERRUPT:
            # Inner unpack uses our hook so a nested EXT_NAMESPACE_AWARE_EVENT
            # inside ``value`` resolves back to its namespaced class.
            value, id_, *schema = ormsgpack.unpackb(
                data, ext_hook=_ext_hook, option=ormsgpack.OPT_NON_STR_KEYS
            )
            # A pair is a checkpoint with no response_schema, or one written
            # before LangGraph 1.2. Only a triple passes the keyword, so an
            # older LangGraph still revives the pair.
            extra = {"response_schema": schema[0]} if schema else {}
            try:
                return Interrupt(value=value, id=id_, **extra)
            except TypeError as exc:
                # Mirrors the EXT_NAMESPACE_AWARE_EVENT branch below: degrade
                # gracefully through ``loads_typed``'s ``errors`` channel if
                # ``Interrupt.__init__`` shape changes upstream (the static
                # schema guard in tests/test_serde.py catches drift at test
                # time, but this covers an unpinned-LangGraph runtime gap).
                errors.append(
                    f"Cannot revive langgraph.types.Interrupt(value=..., "
                    f"id=..., response_schema=...): {type(exc).__name__}: "
                    f"{exc}. A response_schema needs LangGraph 1.2. The Interrupt "
                    f"dataclass shape may have changed since the checkpoint "
                    f"was written; update NamespaceAwareSerde to track the "
                    f"new fields."
                )
                raise
        if code == EXT_FOLD_CONTRIBUTIONS:
            return _Contributions(
                ormsgpack.unpackb(
                    data, ext_hook=_ext_hook, option=ormsgpack.OPT_NON_STR_KEYS
                )
            )
        if code == EXT_CONSTRUCTOR_KW_ARGS and _legacy_contributions(data):
            # 0.51.0 or older let LangGraph store the wrapper. Unpack it
            # through this hook, so LangGraph's allowlist cannot demote it to
            # a dict that the fold merge takes as its state.
            _module, _name, kwargs = ormsgpack.unpackb(
                data, ext_hook=_ext_hook, option=ormsgpack.OPT_NON_STR_KEYS
            )
            return _Contributions(kwargs["events"])
        if code == EXT_CONSTRUCTOR_KW_ARGS and _library_event_record(
            data, tables, scope
        ):
            # LangGraph's own serializer wrote this lge event, before 0.6.0
            # added this serde. The record takes lge's migrations, and a
            # rewrite stores it in this serde's form.
            return _revive(
                *ormsgpack.unpackb(
                    data, ext_hook=_ext_hook, option=ormsgpack.OPT_NON_STR_KEYS
                ),
                start=start,
                reformat=True,
            )
        if code != EXT_NAMESPACE_AWARE_EVENT:
            return _read_value(code, data)
        return _revive(
            *ormsgpack.unpackb(
                data, ext_hook=_ext_hook, option=ormsgpack.OPT_NON_STR_KEYS
            ),
            start=start,
            reformat=False,
        )

    def _revive(
        module_name: str,
        qualname: str,
        kwargs: dict[str, Any],
        *,
        start: int,
        reformat: bool,
    ) -> object:
        """Migrate and construct one stored event record. *reformat* says
        that a rewrite stores the record in another form, so it is touched."""
        try:
            # Rewrite historic identity to current, run any TransformFields
            # and inject any AddField defaults — shared with the baseline
            # test helper so the read-side migration rule lives in exactly
            # one place. Inside the ``try``: a transform that raises must
            # reach the ``errors`` channel like every other failure, or
            # ormsgpack reports a bare ``ext_hook failed``. The identity
            # stays the STORED one when the migration itself fails.
            stored = (module_name, qualname)
            # A fill mutates ``kwargs`` in place: snapshot it first.
            before = dict(kwargs) if reads is not None else {}
            module_name, qualname, kwargs = tables.migrate(
                module_name, qualname, kwargs
            )
            instance = _resolve_identity(module_name, qualname, scope=scope)(**kwargs)
            if reads is not None:
                # Recorded after the record revived, so a degraded record
                # lands in *unresolved* only. Touched means the table
                # changed the identity or the kwargs: a rewrite would
                # store different bytes. A table entry that changed
                # nothing (a fill whose field the payload already held,
                # or a tuple built from a stored list) is untouched, so a
                # second rewrite converges.
                touched = (
                    reformat
                    or stored != (module_name, qualname)
                    or (kwargs != before and not _same_bytes(kwargs, before))
                )
                built = tuple(
                    value
                    for name, value in kwargs.items()
                    if name not in before or before[name] is not value
                )
                reads.append(
                    EventRead(
                        stored,
                        (module_name, qualname),
                        touched,
                        built,
                        len(reads) - start,
                    )
                )
            return instance
        except (ImportError, AttributeError, TypeError, _CallableError) as exc:
            # ``TypeError`` is the field-shape mismatch: the identity
            # resolves, but the stored kwargs carry a key the live class
            # has dropped, or omit a field it has gained with no AddField.
            # ``_CallableError`` wraps whatever a transform or a select
            # raised.
            if unresolved is not None:
                # Retirement cleanup only (see the *unresolved* parameter
                # docstring above). The caller is a tool that exists to
                # settle exactly this thread, not a normal read. Degrade
                # instead of raising. Keep no partial kwargs: there is
                # no live class to hold them. The collector sees every
                # degrade, however deep the identity sat in the blob.
                placeholder = UnrevivedIdentity(module=module_name, qualname=qualname)
                unresolved.append(placeholder)
                return placeholder
            failure = (
                str(exc)
                if isinstance(exc, _CallableError)
                else f"{type(exc).__name__}: {exc}"
            )
            errors.append(
                f"Cannot revive {module_name}:{qualname}: {failure}. "
                f"{_revival_remedy(qualname, exc)}"
            )
            raise

    return _ext_hook


def _legacy_contributions(data: bytes) -> bool:
    """*data*, a LangGraph constructor record, holds a ``FoldReducer`` write
    that 0.51.0 or older stored."""
    record = ormsgpack.unpackb(
        data, ext_hook=lambda _code, _payload: None, option=ormsgpack.OPT_NON_STR_KEYS
    )
    return (
        isinstance(record, list)
        and len(record) == 3
        and record[0] == _Contributions.__module__
        and record[1] == _Contributions.__qualname__
    )


def _library_event_record(
    data: bytes, tables: MigrationTables, scope: dict[tuple[str, str], type]
) -> bool:
    """*data*, a LangGraph constructor record, holds an event of this library.

    The record is ``(module, name, kwargs)``. Its identity is an lge event
    when a migration renames it, or when it resolves to an ``Event``. Any
    other record, a client class or an lge value that is not an event,
    stays with LangGraph's own reader.
    """
    record = ormsgpack.unpackb(
        data, ext_hook=lambda _code, _payload: None, option=ormsgpack.OPT_NON_STR_KEYS
    )
    if not (isinstance(record, list) and len(record) == 3):
        return False
    module, name = record[0], record[1]
    if not (isinstance(module, str) and isinstance(name, str)):
        return False
    if not Identity(module, name).owned_by_library:
        return False
    if (module, name) in tables.rename_table:
        return True
    try:
        cls = _resolve_identity(module, name, scope=scope)
    except ImportError, AttributeError:
        return False
    return isinstance(cls, type) and issubclass(cls, Event)


from langgraph_events._event import Event  # noqa: E402  (avoid circular import order)
from langgraph_events._reducer import _Contributions  # noqa: E402
from langgraph_events._warn import warn_user  # noqa: E402


class UnreachableMigrationWarning(UserWarning):
    """A ``@migrate_from``-decorated class was not collected into a
    :class:`NamespaceAwareSerde`'s scope. Its migration does nothing."""


class NamespaceAwareSerde(JsonPlusSerializer):
    """JsonPlusSerializer that keys ``Event`` identity by ``__qualname__``.

    Drop-in for any LangGraph checkpointer that accepts ``serde=``::

        MemorySaver(serde=NamespaceAwareSerde())

    Non-event payloads are encoded exactly as the default
    ``JsonPlusSerializer`` would — the override applies only to ``Event``
    subclasses.

    Pass ``namespaces=`` to scope decorator-driven (``@migrate_from``)
    collection to the namespaces in play for this graph. Pass ``events=``
    for event classes that live outside every namespace — module-level
    ``IntegrationEvent``s and framework ``SystemEvent``s — which the
    namespace walk cannot reach; without them those identities resolve by
    import and so are shared between engine lifetimes of one module.
    ``EventGraph.from_namespaces`` fills this in automatically from the
    graph it builds. Pass
    ``migrations=`` for hand-authored cross-module renames or composite
    operations; the two compose. See :mod:`langgraph_events.serde.migrations`.

    ``channel_types`` maps each channel to its stored type, and ``values``
    names a value class that no annotation reaches, for a field typed
    ``Any`` or ``object``. Each reached enum, dataclass or pydantic model
    is a stored identity. See 'Moving a value class' in
    ``docs/event-migrations.md``.
    """

    def __init__(
        self,
        migrations: Sequence[Migration] = (),
        *,
        namespaces: Sequence[type] = (),
        events: Sequence[type] = (),
        channel_types: Mapping[str, object] = MappingProxyType({}),
        values: Sequence[type] = (),
        legacy_write: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        # Decorator-driven migrations come first so the duplicate-source
        # diagnostic, when a user-passed hand-authored entry conflicts,
        # names the user's migration as the second (more actionable than
        # naming the auto-collected one).
        decorated, oldest_historic, scope = _collect_decorated_migrations(
            namespaces, events
        )
        # The legacy_write guards judge the client's tables only. lge's
        # framework migrations are never relabelled on write, so a framework
        # event is always written under its own live identity.
        value_scope = ValueScope.reach(scope.values(), channel_types, values)
        client = _flatten_and_validate(
            (
                *decorated,
                *value_scope.decorated_moves(),
                *value_scope.decorated_transforms(),
                *migrations,
            ),
            scope,
            values=value_scope.classes,
        )
        if legacy_write:
            client.refuse_legacy_write()
        self._client_tables = client
        self._tables = client.with_framework(
            _flatten_and_validate(FRAMEWORK_MIGRATIONS, scope)
        )
        # The read path resolves through ``_scope`` before it falls back to
        # importing — see ``_resolve_identity``. ``_live_identities`` is its
        # key set: the identities revivable with no migration at all.
        self._scope = scope
        self._value_scope = value_scope
        value_scope.refuse_unplaced(client.value_transform_table)
        self._value_reader = ValueReader.build(
            client.value_move_table, client.value_transform_table
        )
        self._live_identities = frozenset(scope)
        self._legacy_write = legacy_write
        self._oldest_historic = oldest_historic
        self._tolerant_depth = 0
        self._unresolved: list[UnrevivedIdentity] | None = None
        self._record_depth = 0
        self._reads: list[StoredRead] | None = None
        self._decoded: list[DecodedValue] | None = None
        for cls in _unreachable_migrate_from_siblings(scope):
            warn_user(
                f"{cls.__qualname__} is decorated with @migrate_from, but "
                f"this serde's namespaces=/events= never reaches it — its "
                f"migration will not be collected, so a payload under its "
                f"historic identity will not revive. Nest it inside a "
                f"Namespace passed via namespaces=, or pass it directly "
                f"in events=.",
                UnreachableMigrationWarning,
            )
        for decorator, identities in (
            ("@migrate_value_from", self.unreached_value_moves()),
            ("@transform_fields", self.unreached_value_transforms()),
        ):
            for identity in identities:
                warn_user(
                    f"{identity.label} is a value class decorated with "
                    f"{decorator}, but no event field or channel type of this "
                    f"serde reaches it, so the decorator does nothing. Pass it "
                    f"in values=.",
                    UnreachableMigrationWarning,
                )

    @contextlib.contextmanager
    def tolerate_unresolved(self) -> Iterator[list[UnrevivedIdentity]]:
        """Degrade an unrevivable event identity to
        :class:`UnrevivedIdentity` instead of raising ``Cannot revive``,
        for the duration of the ``with`` block.

        Yields a collector. Every identity degraded inside the block is
        appended to it, in read order, wherever it sat in the blob: a
        top-level event, a pending write, or a field nested inside a
        live event. ``EventStore.unrevivable_threads()`` reads this
        collector. A reader that walked the checkpoint structure instead
        would miss the nested shapes.

        For the retirement tools only: ``EventStore.threads_paused_on()``,
        ``abandon()`` and ``unrevivable_threads()``. These must keep
        working on a thread whose class was already deleted.
        ``loads_typed()`` stays strict outside this block, so a genuine
        revival bug elsewhere still raises.

        Reentrant: a depth counter, not a flag. ``abandon()`` opens this
        block and then calls a helper that opens it again for one read.
        The inner exit must not turn tolerance off out from under the
        still-open outer block. An inner block shares the outer block's
        collector.

        WARNING: toggles per-instance state. Do not read through this
        same serde instance from another thread/task while the block is
        open. This is the same caveat as calling ``abandon()``
        concurrently with another run on the thread it targets.
        """
        collector = self._unresolved
        if collector is None:
            collector = self._unresolved = []
        self._tolerant_depth += 1
        try:
            yield collector
        finally:
            self._tolerant_depth -= 1
            if self._tolerant_depth == 0:
                self._unresolved = None

    @contextlib.contextmanager
    def _record_reads(
        self, decoded: list[DecodedValue] | None = None
    ) -> Iterator[list[StoredRead]]:
        """Collect every stored record this serde reads, for the duration
        of the ``with`` block.

        Yields a collector of :data:`StoredRead` entries. There is one
        :class:`ValueRead` per named record of any class, and one
        :class:`EventRead` per stored ``EXT_NAMESPACE_AWARE_EVENT`` record
        that revived, wherever the record sat in the blob. A record that degraded to an
        :class:`UnrevivedIdentity` is not collected. The ``touched`` flag
        is ``True`` when the migration table changed the identity, or
        changed the kwargs to values that encode to other bytes. Then a
        re-encode would store different bytes. A class that
        gained a dataclass default with no ``AddField`` is untouched: the
        table never saw the missing field.

        *decoded*, when given, collects one :data:`DecodedValue` per
        ``loads_typed`` call inside the block. So the caller knows which
        records each returned value holds.

        For ``EventStore.plan_rewrite()`` and ``rewrite_store()`` only.
        Reentrant like :meth:`tolerate_unresolved`, and with the same
        per-instance-state caveat: do not read through this serde from
        another thread or task while the block is open.
        """
        collector = self._reads
        if collector is None:
            collector = self._reads = []
        outer = self._decoded
        if decoded is not None:
            self._decoded = decoded
        self._record_depth += 1
        try:
            yield collector
        finally:
            self._record_depth -= 1
            self._decoded = outer
            if self._record_depth == 0:
                self._reads = None

    def revivable_identities(self) -> frozenset[Identity]:
        """Every ``(module, qualname)`` this serde can revive — either still
        live in the namespaces and loose events it was constructed with
        (``namespaces=`` / ``events=``), or covered by a rename
        migration (``@migrate_from`` decorators in ``namespaces=``
        and hand-authored ``migrations=``).

        Read-only view. AddField targets are not added: a fill modifies
        kwargs for an identity revived by other means (a live class or a
        rename), it does not make an identity revivable by itself.
        """
        return frozenset(
            Identity(*identity)
            for identity in self._live_identities | self._tables.rename_table.keys()
        )

    def value_identities(self) -> frozenset[ValueIdentity]:
        """Each value class this serde reaches."""
        return frozenset(self._value_scope.classes)

    def value_shapes(self) -> dict[ValueIdentity, ValueShape]:
        """The stored shape of each value class this serde reaches. The
        shape of an enum holds no field."""
        return {
            identity: ValueShape.of(cls)[0]
            for identity, cls in self._value_scope.classes.items()
        }

    def unverified_value_places(self) -> tuple[str, ...]:
        """Each place in a pydantic dump whose stored fields a shape does
        not hold, as ``<module>:<name> at <path>``."""
        return tuple(
            f"{identity.label} at {path}"
            for identity, cls in sorted(self._value_scope.classes.items())
            for path in ValueShape.of(cls)[1]
        )

    def _read_value_record(self, record: ormsgpack.Ext) -> Any:  # noqa: ANN401 - any stored fields
        """The packed fields that LangGraph receives for the stored *record*
        after every value migration.

        Raises:
            ValueError: when the read fails, with the message of the read.
        """
        received: list[bytes] = []

        def spy(code: int, data: bytes) -> Any:  # noqa: ANN401 - any stored value
            received.append(data)
            return self._unpack_ext_hook(code, data)

        errors: list[str] = []
        hook = _make_ext_hook(
            errors, spy, self._tables, self._scope, values=self._value_reader
        )
        try:
            ormsgpack.unpackb(
                ormsgpack.packb(record, option=_option),
                ext_hook=hook,
                option=ormsgpack.OPT_NON_STR_KEYS,
            )
        except ValueError as exc:
            if errors:
                raise ValueError(errors[-1]) from exc
            raise
        stored = ormsgpack.unpackb(
            received[-1], ext_hook=ormsgpack.Ext, option=ormsgpack.OPT_NON_STR_KEYS
        )
        return stored[2]

    def _unreached_values(self, marker: str) -> tuple[ValueIdentity, ...]:
        """Each value class with the decorator *marker* that this serde does
        not reach, so that the decorator does nothing."""
        modules = {module for module, _qualname in self._scope}
        return tuple(
            sorted(
                ValueIdentity(cls.__module__, cls.__name__)
                for cls in self._value_scope.unreached(marker, modules)
            )
        )

    def unreached_value_transforms(self) -> tuple[ValueIdentity, ...]:
        """Each ``@transform_fields`` value class that this serde does not
        reach, so that its transform does nothing."""
        return self._unreached_values(_TRANSFORM_ATTR)

    def unreached_value_moves(self) -> tuple[ValueIdentity, ...]:
        """Each ``@migrate_value_from`` class that this serde does not
        reach, so that its move does nothing."""
        return self._unreached_values(_VALUE_SOURCES_ATTR)

    def live_fields(self) -> dict[Identity, frozenset[str]]:
        """The init fields of every live event class this serde speaks for.

        The keys are the identities that :meth:`revivable_identities`
        revives with no migration. Init fields only: the serde writes
        those, and the constructor rebuilds an ``init=False`` field.
        """
        return {
            Identity(*identity): _init_fields(cls)
            for identity, cls in self._scope.items()
        }

    def client_migrations(self) -> MigrationSet:
        """The read-time migrations the client declared on this serde.

        It holds the decorated migrations and the ``migrations=`` list.
        lge's own framework migrations are not in it: lge deletes them on
        its own release schedule.
        """
        return MigrationSet(
            self._client_tables.keys(),
            MappingProxyType(self._client_tables.rename_table),
        )

    def dumps_typed(self, obj: object) -> tuple[str, bytes]:
        if obj is None or isinstance(obj, (bytes, bytearray)):
            return super().dumps_typed(obj)
        # The hook from ``_make_default`` is a strict superset of
        # upstream's ``_msgpack_default``: anything upstream encodes, we
        # encode the same way. So an ``MsgpackEncodeError`` here is
        # genuinely unencodable, unless the hook refused the write on
        # purpose (#170). The old behaviour warned and called
        # ``super().dumps_typed`` — which in the default config simply
        # re-raised, and with the parent's binary-fallback kwarg enabled
        # would silently emit unsafe-binary bytes that bypass the
        # migration table. Let the encode error propagate at the source
        # so the caller widens ``_default`` or removes the payload from
        # state explicitly.
        #
        # The hook is built per call so *refusals* is local to this
        # write. A per-instance list would leak across concurrent writes.
        refusals: list[str] = []
        default = _make_default(self._legacy_write, self._oldest_historic, refusals)
        try:
            return "msgpack", ormsgpack.packb(obj, default=default, option=_option)
        except ormsgpack.MsgpackEncodeError as exc:
            if refusals:
                raise ValueError(refusals[-1]) from exc
            raise

    def loads_typed(self, data: tuple[str, bytes]) -> Any:  # noqa: ANN401 - returns any value LangGraph stored, as SerializerProtocol declares
        reads, decoded = self._reads, self._decoded
        start = len(reads) if reads is not None else 0
        value = self._decode(data)
        if decoded is not None and reads is not None:
            decoded.append((value, tuple(reads[start:])))
        return value

    def _decode(self, data: tuple[str, bytes]) -> Any:  # noqa: ANN401 - see loads_typed
        type_, data_ = data
        if type_ != "msgpack":
            return super().loads_typed(data)
        errors: list[str] = []
        # Route fallback through the parent's *per-instance* hook — see the
        # docstring on ``_make_ext_hook`` for the #68 backstory.
        try:
            return ormsgpack.unpackb(
                data_,
                ext_hook=_make_ext_hook(
                    errors,
                    self._unpack_ext_hook,
                    self._tables,
                    self._scope,
                    values=self._value_reader,
                    unresolved=self._unresolved,
                    reads=self._reads,
                    encode=self.dumps_typed if self._decoded is not None else None,
                ),
                option=ormsgpack.OPT_NON_STR_KEYS,
            )
        except ValueError as exc:
            if errors:
                raise ValueError(errors[-1]) from exc
            raise
