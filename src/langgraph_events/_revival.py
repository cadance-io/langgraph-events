"""What LangGraph builds from each stored value that a rewrite plan read.

The read path only records facts: each named record, after every value
migration. This module judges them after the read, outside the read path.
It calls LangGraph's own ext hook on the real stored bytes, so it judges
the data that a read in production meets, not a sample.
"""

import sys
import warnings
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

import ormsgpack
from langgraph.checkpoint.serde.jsonplus import EXT_PYDANTIC_V1, EXT_PYDANTIC_V2

from langgraph_events._identity import Identity
from langgraph_events.serde._jsonplus import EventRead
from langgraph_events.serde._stored import PYDANTIC_WARNING, is_pydantic_model
from langgraph_events.serde._values import ExtRead

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence

    from langgraph_events.serde._jsonplus import NamespaceAwareSerde, StoredRead
    from langgraph_events.serde._values import ValueRead

_RAW_DATA_TYPES = (dict, list, str, int, float, bool, bytes, type(None))
"""The types that LangGraph returns for a record that it cannot revive."""


class ValidationIssue(NamedTuple):
    """One error of a pydantic validation: its place and its type, with no
    message, because a message can hold a stored value. The place is the
    ``loc`` that pydantic gives, so a place inside a dict holds the stored
    key."""

    loc: tuple[str | int, ...]
    type: str

    def __str__(self) -> str:
        return f"{'.'.join(map(str, self.loc)) or 'the value'}: {self.type}"


class ValidationFailed(NamedTuple):
    """The constructor raised a validation error with these issues."""

    issues: tuple[ValidationIssue, ...]

    def __str__(self) -> str:
        return "; ".join(map(str, self.issues))


class ConstructorRaised(NamedTuple):
    """The constructor raised an error that is not a validation error."""

    type_name: str

    def __str__(self) -> str:
        return f"the constructor raised {self.type_name}"


def constructor_error(
    cls: type,
    fields: Any,  # noqa: ANN401 - any stored fields
) -> ValidationFailed | ConstructorRaised | None:
    """Why the call ``cls(**fields)`` of LangGraph's reader raises, or
    ``None`` when it builds the value. The validators of *cls* run in the
    call."""
    try:
        cls(**fields)
    except Exception as error:  # LangGraph catches any Exception here
        errors = getattr(error, "errors", None)
        if callable(errors):
            return ValidationFailed(
                tuple(ValidationIssue(tuple(e["loc"]), e["type"]) for e in errors())
            )
        return ConstructorRaised(type(error).__name__)
    return None


@dataclass(frozen=True)
class RevivedRaw:
    """LangGraph called the class of a stored pydantic value on its stored
    fields, the call raised, and LangGraph built the value with
    ``model_construct`` (``construct`` for pydantic v1). The value then
    holds raw data with no validation, and LangGraph logs nothing."""

    label: str
    cause: ValidationFailed | ConstructorRaised

    def __str__(self) -> str:
        return f"{self.label}: {self.cause}"


@dataclass(frozen=True)
class UnjudgedLoss:
    """No rule can tell whether a write of a stored value keeps its class
    names, for the *reason*."""

    labels: tuple[str, ...]
    reason: str

    def __str__(self) -> str:
        return f"{', '.join(self.labels)}: {self.reason}"


@dataclass(frozen=True)
class ValueJudgment:
    """What a rewrite plan finds in the stored values of a thread."""

    lost: tuple[str, ...] = ()
    """Each class label that a write removes or changes, and that does not
    revive alone."""
    unjudged: tuple[UnjudgedLoss, ...] = ()
    """Each value whose loss no rule can judge."""
    raw: tuple[RevivedRaw, ...] = ()
    """Each pydantic value that LangGraph builds with no validation."""

    @classmethod
    def merged(cls, judgments: Iterable[ValueJudgment]) -> ValueJudgment:
        """The facts of each of *judgments*, each once, in read order."""
        judgments = tuple(judgments)
        return cls(
            tuple(dict.fromkeys(x for j in judgments for x in j.lost)),
            tuple(dict.fromkeys(x for j in judgments for x in j.unjudged)),
            tuple(dict.fromkeys(x for j in judgments for x in j.raw)),
        )

    def refusal(self, *, accept_raw_revive: bool) -> str | None:
        """Why these values refuse their thread, or ``None``. A raw revive
        refuses it, unless *accept_raw_revive*. A value that no rule can
        judge always refuses it."""
        if self.raw and not accept_raw_revive:
            return (
                "; ".join(f"{raw} revives raw" for raw in self.raw)
                + ". LangGraph's constructor refuses the stored fields, so "
                "LangGraph builds the value with model_construct and no "
                "validation. If the stored shape is old, add or fix "
                "@transform_fields on the class, then rerun. If the class "
                "revives raw by its own design, fix the class, or pass --accept "
                "raw-revive (accept_raw_revive=True). See 'Reshaping the fields "
                "of a value class' in docs/event-migrations.md"
            )
        if self.unjudged:
            labels = ", ".join(label for u in self.unjudged for label in u.labels)
            return (
                f"no rule can tell whether a write keeps the class names of "
                f"{labels}. Fix the class, or remove the value: see 'Removing a "
                f"damaged value on purpose' in docs/event-migrations.md"
            )
        return None

    def lines(self, thread_id: str, *, refused: bool) -> tuple[str, ...]:
        """The report lines of thread *thread_id*. A *refused* thread names
        no lost or accepted raw value, because its reason states the
        refusal. Each value that no rule judged is always named."""
        lines = [f"  {thread_id}: not verified: {loss}" for loss in self.unjudged]
        if refused:
            return tuple(lines)
        lines.extend(f"  {thread_id}: revives raw, accepted: {r}" for r in self.raw)
        if self.lost:
            lines.append(
                f"  {thread_id}: reads as raw data: {', '.join(self.lost)}. To "
                f"remove it, follow 'Removing a damaged value on purpose'."
            )
        return tuple(lines)


def judge_values(
    records: Sequence[StoredRead],
    serde: NamespaceAwareSerde,
    drop_identities: set[tuple[str, str]],
) -> ValueJudgment:
    """Judge each value record of one decoded value. A record inside an event
    of ``drop`` does not count."""
    # LangGraph's own hook of this serde, which its read calls.
    fallback = serde._unpack_ext_hook
    lost: list[str] = []
    unjudged: list[UnjudgedLoss] = []
    raw: list[RevivedRaw] = []
    index = len(records)
    while index:
        index -= 1
        read = records[index]
        if isinstance(read, ExtRead):
            found = tuple(_raw_revives(read, fallback))
            with warnings.catch_warnings():
                if found:
                    # A write of a raw value warns with its stored data.
                    warnings.filterwarnings("ignore", PYDANTIC_WARNING, UserWarning)
                loss = _lost(read.records, read.value, serde, fallback)
            if isinstance(loss, UnjudgedLoss):
                unjudged.append(loss)
            else:
                lost.extend(loss)
            raw.extend(found)
            index -= len(read.records)
        elif isinstance(read, EventRead) and read.resolved in drop_identities:
            index -= read.nested
    return ValueJudgment(tuple(lost), tuple(unjudged), tuple(raw))


def _raw_revives(
    ext: ExtRead, fallback: Callable[[int, bytes], Any]
) -> Iterator[RevivedRaw]:
    """Each pydantic value of *ext* that LangGraph builds with no validation.

    LangGraph's own revive of a record decides first: the value that the
    read returned for the outer record, and a call of *fallback* for each
    record inside it. A class that it does not build, for example an
    unbound name or a class that the allowlist blocks, gives raw data, and
    ``_lost`` judges that. So no validator of such a class runs. For a
    built class, the call ``cls(**tup[2])`` of
    ``langgraph.checkpoint.serde.jsonplus._create_msgpack_ext_hook`` gives
    the cause: on any ``Exception`` LangGraph builds the value with
    ``model_construct``."""
    for read in ext.records:
        record = read.record
        if record.code not in (EXT_PYDANTIC_V1, EXT_PYDANTIC_V2):
            continue
        revived = (
            ext.value
            if read is ext.records[-1]
            else fallback(record.code, record.pack())
        )
        if not is_pydantic_model(type(revived)):
            continue
        tup = ormsgpack.unpackb(
            record.pack(), ext_hook=fallback, option=ormsgpack.OPT_NON_STR_KEYS
        )
        cause = constructor_error(type(revived), tup[2])
        if cause is not None:
            yield RevivedRaw(Identity(*record.identity).label, cause)


def _lost(
    reads: Sequence[ValueRead],
    value: object,
    serde: NamespaceAwareSerde,
    fallback: Callable[[int, bytes], Any],
) -> tuple[str, ...] | UnjudgedLoss:
    """Each label of *reads* that is lost. *reads* are the value records of
    one ext record, and *value* is what LangGraph returned for it. A loss
    needs two facts: a write of the revived value removes the name or
    changes its stored payload, and the stored record does not revive alone.
    So a healthy enum that a model coerces to ``str`` is no loss, and neither
    is a raw enum that its model rebuilds.

    A second read proves that the allowlist admits a name the write
    changed, for example the defining module of a re-export.
    """
    labels = tuple(Identity(*read.resolved).label for read in reads)
    defined = [(_defining_name(read.resolved, value), read) for read in reads]
    stored = Counter(name for name, _read in defined)
    # The relabel of this serde's read, with no transform.
    scan = serde._value_reader.scan
    try:
        # A value that is not msgpack, such as None, holds no record.
        _kind, written = serde.dumps_typed(value)
        rewritten = scan(written)
        after = Counter(read.resolved for read in rewritten)
        kept = {(read.resolved, read.body) for read in rewritten}
        gone = stored - after
        changed = [
            (name, read)
            for name, read in defined
            if name in gone or (name, read.body) not in kept
        ]
        if not changed and after == Counter(read.resolved for read in reads):
            return ()
        second: Counter[tuple[str, str]] = Counter()
        if rewritten:
            again = ormsgpack.unpackb(
                written, ext_hook=fallback, option=ormsgpack.OPT_NON_STR_KEYS
            )
            second.update(read.resolved for read in scan(serde.dumps_typed(again)[1]))
    except (ValueError, TypeError) as error:
        return UnjudgedLoss(
            labels, f"a write of the revived value raises {type(error).__name__}"
        )
    return tuple(
        Identity(*identity).label
        for identity in (
            *(
                read.resolved
                for name, read in changed
                if not _revives_alone(read, name, fallback)
            ),
            *(after - second).elements(),
        )
    )


def _revives_alone(
    read: ValueRead, name: tuple[str, str], fallback: Callable[[int, bytes], Any]
) -> bool:
    """The stored record of *read* alone revives as the class *name*.

    A raw data type never counts, even when the stored name is bound to it,
    because LangGraph returns that same type for a record it cannot revive.
    """
    revived = type(fallback(read.record.code, read.record.pack()))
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
