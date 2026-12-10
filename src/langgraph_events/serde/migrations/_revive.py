"""Revive one recorded shape through the real read path.

The gate's ``revive`` rule calls :func:`revival_failure` once per recorded
identity. :func:`synthesize_legacy_payload` is the public byte assembly
behind it.
"""

import annotationlib
import dataclasses
import enum
import inspect
import json
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

import ormsgpack

# ``_option`` comes straight from its langgraph source (mypy treats
# ``langgraph.*`` as untyped, so no strict ``no_implicit_reexport``
# tripwire). Importing ``_jsonplus`` first means its LangGraph-drift smoke
# fence runs before the line below, so the actionable error is still preserved.
from langgraph.checkpoint.serde.event_hooks import register_serde_event_listener
from langgraph.checkpoint.serde.jsonplus import (
    EXT_CONSTRUCTOR_KW_ARGS,
    _msgpack_default,
    _option,
)

from langgraph_events._event import Event
from langgraph_events._identity import Identity
from langgraph_events.serde._ext_codes import EXT_NAMESPACE_AWARE_EVENT
from langgraph_events.serde._jsonplus import UNEXPECTED_KWARG_RE
from langgraph_events.serde._stored import (
    StoredValue,
    is_pydantic_model,
    same_stored_value,
)
from langgraph_events.serde._values import (
    ValueRead,
    is_root_model,
)
from langgraph_events.serde.migrations._core import (
    ValueIdentity,
    resolve_identity,
    resolve_rename,
)
from langgraph_events.serde.migrations._value_shapes import (
    LiveShape,
    Problem,
    ValueShape,
    converts_its_fields,
    shape_problems,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from langgraph.checkpoint.serde.event_hooks import SerdeEvent

    from langgraph_events.serde._jsonplus import NamespaceAwareSerde
    from langgraph_events.serde.migrations._target import Snapshot


def synthesize_legacy_payload(
    module: str,
    qualname: str,
    kwargs: dict[str, Any],
) -> tuple[str, bytes]:
    """Synthesize the ``(format, bytes)`` tuple a prior release would have
    written for an Event at ``(module, qualname)`` with these ``kwargs``.

    The wire format hasn't changed across releases — these bytes are what
    :class:`~langgraph_events.serde.NamespaceAwareSerde` would emit today
    if the legacy class still existed. Pair with ``serde.loads_typed(...)``
    to assert revival succeeds under the current migration table.
    """
    inner = ormsgpack.packb((module, qualname, kwargs), option=_option)
    outer = ormsgpack.packb(
        ormsgpack.Ext(EXT_NAMESPACE_AWARE_EVENT, inner), option=_option
    )
    return ("msgpack", outer)


def revival_failure(
    serde: NamespaceAwareSerde,
    identity: tuple[str, str],
    recorded: frozenset[str] | None,
) -> str | None:
    """Why a stored payload of *identity* does not revive, or ``None``.

    A client identity revives a synthesized payload through the real read
    path: see :func:`_revive_failure`. An identity of this library only has
    to resolve to a live ``Event``. The library proves its own shapes in
    its own suite, and a placeholder cannot satisfy a library class that
    validates a value in ``__post_init__``.
    """
    if Identity(*identity).owned_by_library:
        return _resolve_failure(serde, identity)
    return _revive_failure(serde, identity, recorded)


def value_revival_failure(serde: NamespaceAwareSerde, live: type) -> str | None:
    """Why a stored record of the value class *live* cannot revive, or
    ``None``.

    LangGraph passes each dataclass field to the constructor, so the
    constructor signature must accept exactly those names. No constructor
    runs. The allowlist is read from LangGraph's own ``msgpack_blocked``
    event, from this thread only, because the listener registry is
    process-global. The probe record holds no payload, so LangGraph checks
    the allowlist and then stops before the constructor.
    """
    if dataclasses.is_dataclass(live) and not is_pydantic_model(live):
        stored = dict.fromkeys(f.name for f in dataclasses.fields(live))
        try:
            signature = inspect.signature(
                live, annotation_format=annotationlib.Format.FORWARDREF
            )
            signature.bind(**stored)
        except TypeError as error:
            return (
                f"LangGraph stores every field of {live.__qualname__} and passes "
                f"each one to the constructor, which refuses them: {error}. Make "
                f"the constructor accept exactly the stored fields."
            )
    identity = (live.__module__, live.__name__)
    probe = ormsgpack.Ext(
        EXT_CONSTRUCTOR_KW_ARGS, ormsgpack.packb(identity, option=_option)
    )
    events: list[SerdeEvent] = []
    probing_thread = threading.get_ident()

    def keep_own_event(event: SerdeEvent) -> None:
        if threading.get_ident() == probing_thread:
            events.append(event)

    unregister = register_serde_event_listener(keep_own_event)
    try:
        serde.loads_typed(("msgpack", ormsgpack.packb(probe, option=_option)))
    finally:
        unregister()
    if not any(
        e["kind"] == "msgpack_blocked" and (e["module"], e["name"]) == identity
        for e in events
    ):
        return None
    return (
        f"LangGraph blocks {live.__qualname__}. "
        f"Add ({live.__module__!r}, {live.__name__!r}) to allowed_msgpack_modules."
    )


class ValidationIssue(NamedTuple):
    """One error of a pydantic validation: its place and its type, with no
    message, because a message can hold a stored value. The place is the
    ``loc`` that pydantic gives, so a place inside a dict holds the stored
    key."""

    loc: tuple[str | int, ...]
    type: str

    def __str__(self) -> str:
        return f"{'.'.join(map(str, self.loc)) or 'the value'}: {self.type}"


class ConstructorRaised(NamedTuple):
    """The constructor raised an error that is not a validation error."""

    type_name: str

    def __str__(self) -> str:
        return f"the constructor raised {self.type_name}"


def constructor_error(
    cls: type,
    fields: Any,  # noqa: ANN401 - any stored fields
) -> tuple[ValidationIssue, ...] | ConstructorRaised | None:
    """Why the call ``cls(**fields)`` of LangGraph's reader raises, or
    ``None`` when it builds the value. The validators of *cls* run in the
    call."""
    try:
        cls(**fields)
    except Exception as error:  # LangGraph catches any Exception here
        errors = getattr(error, "errors", None)
        return (
            tuple(ValidationIssue(tuple(e["loc"]), e["type"]) for e in errors())
            if callable(errors)
            else ConstructorRaised(type(error).__name__)
        )
    return None


@dataclass(frozen=True)
class UnjudgedConversion:
    """A validator or an alias of a value class converts the stored fields,
    the names of a stored shape do not fit, and the constructor raised an
    error that is not a missing or an extra field. The gate sends its own
    sample values, so it cannot judge that error."""

    label: str
    cause: tuple[ValidationIssue, ...] | ConstructorRaised

    def __str__(self) -> str:
        cause = (
            str(self.cause)
            if isinstance(self.cause, ConstructorRaised)
            else "; ".join(map(str, self.cause))
        )
        return (
            f"{self.label}: a validator or an alias converts the stored fields; "
            f"the gate cannot judge them: {cause}"
        )


class ShapeVerdict(NamedTuple):
    """What the ``revive`` rule finds for the recorded shapes of one value
    identity."""

    misfit: str | None
    """Why a stored value loses a field or lacks a required one, or
    ``None``."""
    unjudged: UnjudgedConversion | None
    """The first build that the gate cannot judge, or ``None``."""


def value_shape_verdict(
    code: Snapshot,
    identity: ValueIdentity,
    live: type,
    shapes: frozenset[ValueShape],
) -> ShapeVerdict:
    """Why a stored value of *identity* loses a field, or lacks a required
    one, when it revives as the live class *live*. The misfit is ``None``
    when each of *shapes* passes. Each cause gives one line, which names
    the first payload that shows it.

    Each payload of each shape goes through the real read path, value moves
    and value transforms included. A payload of the live shape holds a
    value of its type at each plain place, stored as LangGraph stores it,
    and its read must return it unchanged. When a place of the live shape
    gives no such value, the payload holds ``None`` there and its read is
    not compared. The gate lists the class as not verified. The result of
    each read then goes through the read path again, and a change fails.
    A change that depends on a stored value, such as a counter, is not
    detected, because only the payloads of *shapes* are read. Pydantic
    drops an unknown field with no error, so the field names are judged,
    at each place of a pydantic dump, not the construction. When the names
    do not fit, and a validator or an alias converts the fields of each
    class that holds a misfit, the constructor that LangGraph calls judges
    the payload instead, with the first live sample at each place where
    the payload holds ``None``. A missing or an extra field is a misfit.
    Another error makes the build unjudged. An enum and a pydantic root
    model store no field names, so no shape of theirs is judged.
    """
    if issubclass(live, enum.Enum) or is_root_model(live):
        return ShapeVerdict(None, None)
    current = code.live_shape(live)
    found: dict[str, str] = {}
    unjudged: UnjudgedConversion | None = None
    for shape in sorted(shapes):
        sampled = shape == current.shape and bool(current.samples)
        payloads = (
            [_stored_form(sample) for sample in current.samples]
            if sampled
            else shape.payloads()
        )
        for payload in payloads:
            failure = _payload_failure(
                code, identity, live, payload, current, shape == current.shape, sampled
            )
            if isinstance(failure, UnjudgedConversion):
                unjudged = unjudged or failure
            elif failure is not None:
                found.setdefault(*failure)
    return ShapeVerdict("\n".join(found.values()) or None, unjudged)


def _payload_failure(
    code: Snapshot,
    identity: ValueIdentity,
    live: type,
    payload: Any,  # noqa: ANN401 - any stored fields
    current: LiveShape,
    of_live: bool,
    sampled: bool,
) -> tuple[str, str] | UnjudgedConversion | None:
    """Why the read of one stored *payload* of *identity* fails, as a key
    that is the same for the same cause, and the message. ``None`` when
    the read passes. *current* is the live shape of *live*. *of_live* says
    that *payload* is of the live shape. *sampled* says that the read must
    return the payload unchanged."""
    label = (
        "a value that the current release writes"
        if of_live
        else f"a stored value {json.dumps(payload, sort_keys=True)}"
    )
    serde = code.serde
    own = ValueIdentity(live.__module__, live.__name__)
    remedy = (
        f"The transform of {live.__qualname__} must return its input unchanged "
        f"when the input already has the live shape."
    )
    try:
        fields = _received_fields(serde, StoredValue.written(identity, live, payload))
        again = _received_fields(serde, StoredValue.written(own, live, fields))
    except Exception as exc:  # report every failure, do not abort the sweep
        cause = f"{type(exc).__name__}: {str(exc).rstrip('.')}"
        hint = _none_hint(payload, live=of_live)
        return cause, f"The read of {label} raised {cause}.{hint}"
    if sampled and not _same_fields(payload, fields):
        change = _first_change(payload, fields)
        return change, f"A read of {label} changes it{change}. {remedy}"
    if not _same_fields(fields, again):
        change = _first_change(fields, again)
        return change, f"A second read of {label} changes it again{change}. {remedy}"
    misfits = _misfits(identity, live, fields, current)
    if isinstance(misfits, UnjudgedConversion):
        return misfits
    if not misfits:
        return None
    problems = ". ".join(p.text for p in misfits)
    if is_pydantic_model(live):
        effect = (
            "Pydantic ignores an unknown field by default, and LangGraph builds "
            "a model that its class refuses with no validation."
        )
    else:
        effect = (
            f"LangGraph cannot build {live.__qualname__} from these fields. It "
            f"logs 'Could not reconstruct {live.__module__}.{live.__name__} from "
            f"checkpoint' and returns the stored fields, or an older "
            f"langgraph-checkpoint returns None."
        )
    fix = (
        f"Make the transform of {live.__qualname__} return the live fields at "
        f"each place."
        if (live.__module__, live.__name__) in serde.client_tables.value_transform_table
        else f"Add @transform_fields to {live.__qualname__}, and return the live "
        f"fields at each place."
    )
    return problems, (
        f"After every migration, {label} does not fit: {problems}. {effect} "
        f"{fix} See 'Reshaping the fields of a value class' in "
        f"docs/event-migrations.md."
    )


def _misfits(
    identity: ValueIdentity,
    live: type,
    fields: Any,  # noqa: ANN401 - any stored fields
    current: LiveShape,
) -> list[Problem] | UnjudgedConversion:
    """Why *fields* do not fit *live*, by their names. When a validator or
    an alias converts the fields of each class that holds a misfit, the
    constructor of *live* judges *fields* instead, filled with the live
    sample of *current*: no misfit when it builds the value, the misfits
    when each error is a missing or an extra field, and an unjudged build
    for any other error."""
    misfits = shape_problems(live, fields)
    if not misfits or not all(
        p.owner is not None and converts_its_fields(p.owner) for p in misfits
    ):
        return misfits
    error = constructor_error(live, current.filled(fields))
    if error is None:
        return []
    if not isinstance(error, ConstructorRaised) and all(
        issue.type in ("missing", "extra_forbidden") for issue in error
    ):
        return misfits
    return UnjudgedConversion(identity.label, error)


def _same_fields(left: object, right: object) -> bool:
    return same_stored_value(
        ormsgpack.packb(left, option=_option), ormsgpack.packb(right, option=_option)
    )


def _stored_form(sample: object) -> Any:  # noqa: ANN401 - any stored fields
    """*sample* as LangGraph stores it: an enum member or a ``datetime``
    becomes an ext record."""
    return ormsgpack.unpackb(
        ormsgpack.packb(sample, default=_msgpack_default, option=_option),
        ext_hook=ormsgpack.Ext,
        option=ormsgpack.OPT_NON_STR_KEYS,
    )


class _Absent:
    def __repr__(self) -> str:
        return "no field"


_ABSENT = _Absent()


def _first_change(before: object, after: object, path: str = "") -> str:
    """`` at <path>: <before> -> <after>`` for the first place where the
    stored fields *before* and *after* differ, or empty when none does."""
    if isinstance(before, dict) and isinstance(after, dict):
        pairs: Iterable[tuple[str, object, object]] = (
            (
                f"{path}.{key}" if path else str(key),
                before.get(key, _ABSENT),
                after.get(key, _ABSENT),
            )
            for key in dict.fromkeys([*before, *after])
        )
    elif (
        isinstance(before, list)
        and isinstance(after, list)
        and len(before) == len(after)
    ):
        pairs = (
            (f"{path}[{i}]", left, right)
            for i, (left, right) in enumerate(zip(before, after, strict=True))
        )
    elif _ABSENT not in (before, after) and _same_fields(before, after):
        return ""
    else:
        return f" at {path or 'the root'}: {before!r} -> {after!r}"
    return next(
        (
            found
            for where, left, right in pairs
            if (found := _first_change(left, right, where))
        ),
        "",
    )


def _none_hint(payload: object, live: bool) -> str:
    """The cause when *payload* holds ``None``: the gate sent it, and a real
    value can differ. *live* says that *payload* is of the live shape. Empty
    when the payload holds no ``None``."""
    if not _holds_none(payload):
        return ""
    sent = (
        "The live shape has no typed sample at a place, so for the live shape"
        if live
        else "For a shape that an earlier release stored,"
    )
    return (
        f" {sent} the gate sends the value of a Literal field with one str, int "
        f"or bool value. It sends None for each other plain value, an enum "
        f"member included, and for each optional class, so a transform must "
        f"accept None."
    )


def _holds_none(node: object) -> bool:
    if isinstance(node, dict):
        return any(_holds_none(value) for value in node.values())
    if isinstance(node, list):
        return any(_holds_none(item) for item in node)
    return node is None


def _received_fields(serde: NamespaceAwareSerde, record: StoredValue) -> Any:  # noqa: ANN401 - any stored fields
    """The fields that LangGraph receives for the stored *record*, after
    every value migration. The record goes through the real read path.

    Raises:
        ValueError: when the read fails, with the message of the read.
    """
    with serde.record_reads() as reads:
        serde.loads_typed(("msgpack", ormsgpack.packb(record.ext(), option=_option)))
    received = [read for read in reads if isinstance(read, ValueRead)][-1]
    return received.record.fields


def _resolve_failure(
    serde: NamespaceAwareSerde, identity: tuple[str, str]
) -> str | None:
    """Resolves through *serde*'s own scope first, exactly as its read path
    does, so the answer matches the reader in both directions."""
    target_module, target_qualname = resolve_rename(
        *identity, serde.tables.rename_table
    )
    try:
        obj = resolve_identity(target_module, target_qualname, scope=serde.scope)
    except (ImportError, AttributeError) as exc:
        return f"{type(exc).__name__}: {exc}"
    if not (isinstance(obj, type) and issubclass(obj, Event)):
        return f"resolved to non-Event {obj!r}"
    return None


def _revive_failure(
    serde: NamespaceAwareSerde,
    identity: tuple[str, str],
    recorded: frozenset[str] | None,
) -> str | None:
    """The payload carries a placeholder for every required field of the
    live class, plus one for every recorded field the live class no longer
    accepts. Fields the migration table back-fills, origin-scoped or
    class-global, get no placeholder, so the rule proves the fills inject.

    Blind spot: an origin fill keyed mid-chain leaves EARLIER eras
    placeholder-masked. A real payload from such an era raises at read.
    """
    module, qualname = identity
    target_module, target_qualname = resolve_rename(
        module, qualname, serde.tables.rename_table
    )
    backfilled = frozenset(
        op.field
        for op in (
            *serde.tables.origin_addfield_table.get(identity, ()),
            *serde.tables.addfield_table.get((target_module, target_qualname), ()),
        )
    )
    kwargs = _placeholder_kwargs(
        target_module,
        target_qualname,
        recorded,
        skip=backfilled,
        scope=serde.scope,
    )
    try:
        revived = serde.loads_typed(synthesize_legacy_payload(module, qualname, kwargs))
    except Exception as exc:  # report every failure, don't abort the sweep
        return f"{type(exc).__name__}: {exc}" + _failure_hint(exc)
    if not isinstance(revived, Event):
        return f"revived as non-Event {revived!r}"
    return None


def _placeholder_kwargs(
    module: str,
    qualname: str,
    recorded: frozenset[str] | None,
    *,
    skip: frozenset[str] = frozenset(),
    scope: Mapping[tuple[str, str], type] | None = None,
) -> dict[str, Any]:
    """``{name: None}`` for every field the rule must send to the live class
    at ``(module, qualname)``, except those in *skip*.

    A required init field gets a placeholder, so a healthy class
    constructs. A recorded field the live class no longer accepts gets one
    too: a stored payload still carries it. A recorded field the live class
    still accepts gets none. A ``None`` there could trip a ``__post_init__``
    validator that a real payload never trips. An unresolvable target
    yields ``{}``, so ``loads_typed`` reports the real failure.
    """
    try:
        obj = resolve_identity(module, qualname, scope=scope)
    except ImportError, AttributeError:
        return {}
    if not dataclasses.is_dataclass(obj):
        return {}
    fields = dataclasses.fields(obj)
    accepted = {f.name for f in fields if f.init}
    required = {
        f.name
        for f in fields
        if f.init
        and f.default is dataclasses.MISSING
        and f.default_factory is dataclasses.MISSING
    }
    dropped = (recorded or frozenset()) - accepted
    return dict.fromkeys(sorted((required | dropped) - skip))


def _failure_hint(exc: Exception) -> str:
    """The cause that ties *exc* back to what the rule sent.

    A kwarg the live class rejected: the baseline recorded it, the class
    dropped it, and a stored payload still carries it. A transform or a
    select that raised: the rule sent a ``None`` placeholder for each
    required or dropped field, and the callable may need a real value.
    Empty for every other failure.
    """
    text = str(exc)
    if "TransformFields raised" in text or "SplitEvent raised" in text:
        return (
            " The gate sent a None placeholder for every required field and "
            "every recorded field the live class no longer accepts. Pin real "
            "values with synthesize_legacy_payload if the transform or the "
            "select reads them."
        )
    match = UNEXPECTED_KWARG_RE.search(text)
    if match is None:
        return ""
    return f" The baseline recorded {match.group(1)!r}."
