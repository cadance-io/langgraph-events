"""Apply-side migration: plan the rewrite of one thread's live checkpoint.

``EventStore.plan_rewrite()`` and ``rewrite_store()`` read the latest
checkpoint of each thread the caller names. The serde's read path
already applies every rename, transform, split and fill, so a
checkpoint read through ``get_tuple()`` and written back through
``put()`` lands under live identities and live field shapes. This
module owns the pure step in between: decide whether the thread needs a
write, drop the stored events the caller named, and build the
checkpoint the graph will store. It never touches a store.
"""

from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

from langgraph_events._causes import dropped, resolve
from langgraph_events._event import Event, Resumed
from langgraph_events._identity import Identity

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from langgraph.checkpoint.base import ChannelVersions, Checkpoint, CheckpointTuple

    from langgraph_events._causes import CauseEntry
    from langgraph_events._revival import RevivedRaw, UnjudgedLoss, ValueJudgment
    from langgraph_events.serde._jsonplus import (
        DecodedValue,
        EventRead,
        NamespaceAwareSerde,
        StoredRead,
        UnrevivedIdentity,
    )
    from langgraph_events.serde._values import ValueRead

_INTERRUPT_CHANNEL = "__interrupt__"
"""The pending-write channel the rewrite writes back in place."""

_ERROR_CHANNEL = "__error__"
"""A failed task's write. The task runs again on the next invoke."""

_LOG_CHANNELS = ("events", "_pending")
"""The two channels ``drop`` filters. ``_POSITION_CHANNELS`` index ``events``."""

_POSITION_CHANNELS = ("_cursor",)
"""The channels that hold a position in ``events``."""

_POSITION_WRITES = ("causes", *_POSITION_CHANNELS)
"""The channels whose task write can hold a position in ``events``."""

RewriteStatus = Literal["rewrite", "unchanged", "refused"]


@dataclass(frozen=True)
class ThreadRewrite:
    """One thread's line in a :class:`RewriteReport`.

    ``migrated`` lists each ``(stored, live)`` identity pair the migration
    table rewrote, as ``"module:qualname"`` strings, deduped in read
    order. ``dropped`` counts the stored events ``drop`` removed, per
    identity. ``reason`` says what to do when the status is
    ``"refused"``. ``lost_values`` names each value class that a
    re-encode of its stored value removes. ``raw_revives`` holds each
    pydantic value that LangGraph builds with no validation. Such a value
    refuses its thread, unless the caller accepts it. ``unverified`` holds
    each stored value whose loss no rule can judge. A thread that history
    refuses is not judged, so the three are empty.
    """

    thread_id: str
    status: RewriteStatus
    migrated: tuple[tuple[str, str], ...] = ()
    dropped: dict[str, int] = field(default_factory=dict)
    reason: str = ""
    lost_values: tuple[str, ...] = ()
    raw_revives: tuple[RevivedRaw, ...] = ()
    unverified: tuple[UnjudgedLoss, ...] = ()

    @property
    def dropped_label(self) -> str:
        """``dropped`` as text, for example ``"2 events of module:qualname"``,
        joined by ``", "``. ``""`` when ``drop`` removes no event."""
        return ", ".join(
            f"{count} {'event' if count == 1 else 'events'} of {label}"
            for label, count in self.dropped.items()
        )

    @property
    def migrated_label(self) -> str:
        """``migrated`` as text, such as ``"m:Old to m:New"``, joined by
        ``", "``. A pair with one identity, such as a value transform,
        names it once."""
        return ", ".join(
            stored if stored == live else f"{stored} to {live}"
            for stored, live in self.migrated
        )

    @property
    def value_lines(self) -> tuple[str, ...]:
        """The report lines of the damaged values. A refused thread names
        no lost or accepted raw value, because its ``reason`` states the
        refusal. Each value that no rule judged is always named."""
        lines = [
            f"  {self.thread_id}: not verified: {loss}" for loss in self.unverified
        ]
        if self.status == "refused":
            return tuple(lines)
        lines.extend(
            f"  {self.thread_id}: revives raw, accepted: {raw}"
            for raw in self.raw_revives
        )
        if self.lost_values:
            lines.append(
                f"  {self.thread_id}: reads as raw data: "
                f"{', '.join(self.lost_values)}. To remove it, follow 'Removing "
                f"a damaged value on purpose'."
            )
        return tuple(lines)


@dataclass(frozen=True)
class RewriteReport:
    """What :meth:`EventStore.plan_rewrite` found, or what
    :meth:`EventStore.rewrite_store` did.

    ``applied`` is ``False`` from ``plan_rewrite()``. A ``"rewrite"``
    status then means the thread would be rewritten. From
    ``rewrite_store()`` it means the thread was rewritten.
    """

    applied: bool
    threads: tuple[ThreadRewrite, ...]

    @property
    def refused(self) -> tuple[ThreadRewrite, ...]:
        """Every thread the walk refused, with its reason."""
        return tuple(t for t in self.threads if t.status == "refused")

    @property
    def summary(self) -> str:
        """The count of threads, then the count of each status."""
        counts = {"rewrite": 0, "unchanged": 0, "refused": 0}
        for thread in self.threads:
            counts[thread.status] += 1
        total = len(self.threads)
        noun = "thread" if total == 1 else "threads"
        return (
            f"{total} {noun}, {counts['rewrite']} rewrite, "
            f"{counts['unchanged']} unchanged, {counts['refused']} refused"
        )

    def __str__(self) -> str:
        mode = "applied" if self.applied else "plan"
        lines = [f"{mode}: {self.summary}"]
        verb = "dropped" if self.applied else "drops"
        lines.extend(
            f"  {t.thread_id}: {verb} {t.dropped_label}"
            for t in self.threads
            if t.status == "rewrite" and t.dropped
        )
        lines.extend(f"  {t.thread_id}: refused, {t.reason}" for t in self.refused)
        lines.extend(line for t in self.threads for line in t.value_lines)
        return "\n".join(lines)


@dataclass(frozen=True)
class RewritePlan:
    """A ``"rewrite"`` outcome of :func:`plan_thread`, plus what to store."""

    result: ThreadRewrite
    checkpoint: Checkpoint
    new_versions: dict[str, Any]
    interrupt_writes: tuple[tuple[str, str, Any], ...]


def validate_drop(
    serde: NamespaceAwareSerde, drop: Iterable[type], method: str
) -> tuple[type[Event], ...]:
    """Each ``drop`` entry must be an ``Event`` class this serde revives to
    that same class. Raises ``ValueError`` naming *method* otherwise."""
    from langgraph_events.serde.migrations._core import (  # noqa: PLC0415
        resolve_identity,
    )

    classes: list[type[Event]] = []
    for cls in drop:
        if not (isinstance(cls, type) and issubclass(cls, Event)):
            raise ValueError(
                f"{method}() drop= takes Event classes, got {cls!r}. Pass the "
                f"class whose stored instances must leave the log."
            )
        try:
            live = resolve_identity(cls.__module__, cls.__qualname__, scope=serde.scope)
        except ImportError, AttributeError:
            live = None
        if live is not cls:
            raise ValueError(
                f"{method}() cannot drop {cls.__qualname__}: the checkpointer's "
                f"serde does not revive that identity to this class. Pass it "
                f"via events= or nest it inside a namespace passed via "
                f"namespaces=, so the walk can recognise its stored instances."
            )
        classes.append(cls)
    return tuple(classes)


def _records(reads: Iterable[StoredRead]) -> list[EventRead | ValueRead]:
    """Each read of a stored record. An ext record read only groups the
    value reads before it."""
    from langgraph_events.serde._values import ExtRead  # noqa: PLC0415

    return [read for read in reads if not isinstance(read, ExtRead)]


def _migrated_pairs(reads: Iterable[StoredRead]) -> tuple[tuple[str, str], ...]:
    """The touched records as ``(stored, live)`` labels, deduped in read
    order."""
    pairs: list[tuple[str, str]] = []
    for read in _records(reads):
        pair = (Identity(*read.stored).label, Identity(*read.resolved).label)
        if read.touched and pair not in pairs:
            pairs.append(pair)
    return tuple(pairs)


def _labels(lost: Iterable[tuple[str, ...]]) -> tuple[str, ...]:
    """Each label of *lost*, once, in read order."""
    return tuple(dict.fromkeys(label for labels in lost for label in labels))


def _of_decode[T](value: object, decoded: Sequence[tuple[object, T]]) -> list[T] | None:
    """What *decoded* holds for each decode that returned *value*, or
    ``None`` when the serde did not decode it. ``None`` is one object, so
    several decodes can return it."""
    found = [item for result, item in decoded if result is value]
    return found or None


def _written_loss(
    judged: Sequence[tuple[object, ValueJudgment]],
    values: dict[str, Any],
    written_channels: Iterable[str],
    interrupt_writes: Sequence[tuple[str, str, Any]],
) -> str | None:
    """Why a value that this rewrite stores loses a class name, or ``None``.

    A saver that stores the checkpoint in one blob writes every channel. A
    bare scalar can bypass the serde, and it holds no class. Any other
    written value that the serde did not decode is refused.
    """
    places = [(f"channel {c!r}", values[c]) for c in written_channels]
    for value, _judgment in judged:
        if isinstance(value, dict) and value.get("channel_values") is values:
            places = [("the stored checkpoint", value)]
    pending = [(f"the pending {w[1]} write", w[2]) for w in interrupt_writes]
    for place, value in [*places, *pending]:
        judgments = _of_decode(value, judged)
        if judgments is None:
            if isinstance(value, (str, int, float, type(None))):
                continue
            return f"get_tuple() returned {place} as a copy, so no check can run"
        labels = _labels(j.lost for j in judgments)
        if labels:
            return (
                f"{', '.join(labels)} in {place} reads back as raw data, so the "
                f"write removes the class name or changes the value. Fix the "
                f"class or add its live module to allowed_msgpack_modules, then "
                f"rerun. To remove the "
                f"value, see 'Removing a damaged value on purpose' in "
                f"docs/event-migrations.md"
            )
    return None


def _interrupt_payloads(writes: Sequence[tuple[str, str, Any]]) -> list[Any]:
    """Every payload inside the ``__interrupt__`` pending writes. A write
    holds one ``Interrupt`` or a sequence of them, a framework detail."""
    payloads: list[Any] = []
    for _task_id, channel, value in writes:
        if channel != _INTERRUPT_CHANNEL:
            continue
        entries = value if isinstance(value, (list, tuple)) else [value]
        payloads.extend(getattr(entry, "value", entry) for entry in entries)
    return payloads


def _log_entries(values: dict[str, Any], channel: str) -> list[Any] | None:
    """The entries of a log channel, or ``None`` when the channel is
    absent or not a list. One definition for every drop rule."""
    entries = values.get(channel)
    return entries if isinstance(entries, list) else None


def _count_drops(
    values: dict[str, Any], drop: tuple[type[Event], ...]
) -> dict[str, int]:
    """How many stored events of each ``drop`` class leave the log. Only
    ``events`` is counted, because each ``_pending`` entry is also in
    ``events``. A ``Resumed`` back-reference is cleared, not counted, so
    the count matches the log events an operator can see."""
    counts: dict[str, int] = {}
    for entry in _log_entries(values, "events") or ():
        if type(entry) in drop:
            label = Identity(type(entry).__module__, type(entry).__qualname__).label
            counts[label] = counts.get(label, 0) + 1
    return counts


def _clear_resumed(entry: object, drop: tuple[type[Event], ...]) -> object:
    """A ``Resumed`` keeps the interrupt it answered and the value that
    answered it. A dropped class in either slot becomes ``None``. The
    field is typed optional for exactly this: once the class is deleted
    the reference could not revive anyway."""
    if not isinstance(entry, Resumed):
        return entry
    changes = {
        name: None
        for name in ("value", "interrupted")
        if type(getattr(entry, name)) in drop
    }
    return replace(entry, **changes) if changes else entry


def plan_thread(
    *,
    thread_id: str,
    tup: CheckpointTuple,
    unresolved: Sequence[UnrevivedIdentity],
    decoded: Sequence[DecodedValue],
    serde: NamespaceAwareSerde,
    drop: tuple[type[Event], ...],
    next_version: Callable[[Any, None], Any],
    accept_raw_revive: bool,
) -> ThreadRewrite | RewritePlan:
    """Decide what to do with one thread, and build the checkpoint to
    store when the answer is ``"rewrite"``. A pydantic value that LangGraph
    builds with no validation refuses the thread, unless
    *accept_raw_revive*.

    *tup* was read inside ``serde.tolerate_unresolved()`` and
    ``serde.record_reads(decoded)``; *unresolved* and *decoded* are those
    two collectors. This function runs after both blocks closed, so its
    verification reads are strict. ``drop`` matches the stored identity
    exactly, not the class hierarchy: the rule ``validate_drop`` and the
    byte scan apply.
    """
    from langgraph_events._revival import judge_values  # noqa: PLC0415
    from langgraph_events.serde._values import ValueRead  # noqa: PLC0415

    reads = _records(record for _value, records in decoded for record in records)
    pairs = _migrated_pairs(reads)
    judgment = ThreadRewrite(thread_id, "refused")
    values: dict[str, Any] = tup.checkpoint["channel_values"]
    dropped = _count_drops(values, drop)
    drop_identities = {(cls.__module__, cls.__qualname__) for cls in drop}
    present = any(read.resolved in drop_identities for read in reads)

    def refused(reason: str) -> ThreadRewrite:
        return replace(judgment, migrated=pairs, dropped=dropped, reason=reason)

    pending = list(tup.pending_writes or ())
    reason = _history_refusal(unresolved, values, pending)
    if reason is not None:
        return refused(reason)
    judged = [
        (value, judge_values(records, serde, drop_identities))
        for value, records in decoded
    ]
    judgment = ThreadRewrite(
        thread_id,
        "refused",
        lost_values=_labels(j.lost for _v, j in judged),
        raw_revives=tuple(dict.fromkeys(r for _v, j in judged for r in j.raw)),
        unverified=tuple(dict.fromkeys(u for _v, j in judged for u in j.unjudged)),
    )
    if judgment.raw_revives and not accept_raw_revive:
        return refused(
            "; ".join(f"{raw} revives raw" for raw in judgment.raw_revives)
            + ". LangGraph's constructor refuses the stored fields, so LangGraph "
            "builds the value with model_construct and no validation. If the "
            "stored shape is old, add or fix @transform_fields on the class, "
            "then rerun. If the class revives raw by its own design, fix the "
            "class, or pass --accept raw-revive (accept_raw_revive=True). See "
            "'Reshaping the fields of a value class' in docs/event-migrations.md"
        )
    if not pairs and not dropped and not present:
        return replace(judgment, status="unchanged")

    reason = _pending_refusal(pending, values, drop, decoded)
    if reason is not None:
        return refused(reason)

    interrupt_writes = tuple(w for w in pending if w[1] == _INTERRUPT_CHANNEL)
    new_values, changed = _drop_from_log(values, drop)
    checkpoint = _copy_checkpoint(tup.checkpoint, new_values)
    built = frozenset(
        id(value)
        for read in reads
        if not isinstance(read, ValueRead)
        for value in read.built
    )
    moved = frozenset(
        id(value)
        for value, records in decoded
        if any(isinstance(r, ValueRead) and r.touched for r in records)
    )
    reason, new_versions = _verify_and_bump(
        serde,
        checkpoint,
        changed,
        interrupt_writes,
        drop_identities,
        built,
        moved,
        next_version,
    )
    reason = reason or _written_loss(judged, values, new_versions, interrupt_writes)
    if reason is not None:
        return refused(reason)
    return RewritePlan(
        replace(judgment, status="rewrite", migrated=pairs, dropped=dropped),
        checkpoint=checkpoint,
        new_versions=new_versions,
        interrupt_writes=interrupt_writes,
    )


def _history_refusal(
    unresolved: Sequence[UnrevivedIdentity],
    values: dict[str, Any],
    pending: Sequence[tuple[str, str, Any]],
) -> str | None:
    """Why the stored history stops this rewrite, or ``None``. A resume
    appends a completed write to ``events`` or ``_pending`` to the log, so
    that write counts as history."""
    from langgraph_events.serde._jsonplus import (  # noqa: PLC0415
        UnrevivedIdentity,
    )

    if unresolved:
        names = ", ".join(dict.fromkeys(u.qualname for u in unresolved))
        return (
            f"history names {names}, which the serde cannot revive. The read "
            f"raised: {UnrevivedIdentity.causes(unresolved)} Add a tombstone "
            f"for a deleted class, or fix the transform or the split that "
            f"raised for it"
        )
    return _entries_not_events(values) or _writes_not_events(pending)


def _entries_not_events(values: dict[str, Any]) -> str | None:
    """Why a log channel holds an entry that is not an event, or ``None``."""
    for channel in _LOG_CHANNELS:
        problem = _not_events(_log_entries(values, channel) or [])
        if problem is not None:
            return f"channel {channel!r} {problem}"
    return None


def _writes_not_events(pending: Sequence[tuple[str, str, Any]]) -> str | None:
    """Why a completed task write to a log channel holds an entry that is
    not an event, or ``None``. The remedy is the remedy of the entry."""
    for task_id, channel, value in pending:
        if channel not in _LOG_CHANNELS or not isinstance(value, list):
            continue
        problem = _not_events(value)
        if problem is not None:
            return (
                f"thread has a completed task write on task {task_id!r} in "
                f"channel {channel!r} that {problem}"
            )
    return None


def _not_events(log: list[Any]) -> str | None:
    """Why *log* holds an entry that is not an event, or ``None``.

    LangGraph's own serializer revives a record whose class no longer
    imports, or no longer takes the stored fields, as a ``dict`` or
    ``None``, with no error. No migration reaches such a record. A class
    that its allow-list blocks also revives as a ``dict``.
    """
    entries = [e for e in log if not isinstance(e, Event)]
    if not entries:
        return None
    kinds = " or ".join(sorted({type(e).__name__ for e in entries}))
    count = (
        "1 entry that revives"
        if len(entries) == 1
        else f"{len(entries)} entries that revive"
    )
    noun = "an event" if len(entries) == 1 else "events"
    blocked = (
        ". A dict also comes from a class that imports but that the "
        "allowed_msgpack_modules of the serde does not list, for example "
        "under LANGGRAPH_STRICT_MSGPACK=true. Then add each class to "
        "allowed_msgpack_modules, then rerun"
        if any(isinstance(e, dict) for e in entries)
        else ""
    )
    return (
        f"holds {count} as {kinds}, not as {noun}. "
        f"A serializer other than NamespaceAwareSerde wrote them, and their "
        f"class no longer imports or no longer takes the stored fields, so "
        f"no migration reaches them. Restore each class under its stored "
        f"module and name, or delete the thread with the checkpointer's "
        f"delete_thread() if nobody needs it, then rerun{blocked}"
    )


_ABANDON_UNPAUSED = (
    "abandon it with abandon(config, require_interrupt=False), then rerun"
)
"""The remedy for a root thread that a resume cannot clear. On a thread with no
pending interrupt, ``resume()`` and a plain ``abandon()`` refuse."""


def _pending_refusal(
    pending: Sequence[tuple[str, str, Any]],
    values: dict[str, Any],
    drop: tuple[type[Event], ...],
    decoded: Sequence[DecodedValue],
) -> str | None:
    """Why the pending writes stop this rewrite, or ``None``."""
    interrupt_writes = [w for w in pending if w[1] == _INTERRUPT_CHANNEL]
    for payload in _interrupt_payloads(interrupt_writes):
        if type(payload) in drop:
            return (
                f"thread is paused on {type(payload).__qualname__}, a dropped "
                "class; abandon it first"
            )
    if interrupt_writes and any(
        type(entry) in drop for entry in _log_entries(values, "_pending") or ()
    ):
        # The resumed task would find no matching event, return nothing,
        # and end the thread unpaused with the resume payload lost.
        return (
            "a dropped event is pending dispatch on a paused thread; "
            "resume or abandon the thread first"
        )
    shifts = any(type(entry) in drop for entry in _log_entries(values, "events") or ())
    remedy = (
        "resume or abandon it, then rerun" if interrupt_writes else _ABANDON_UNPAUSED
    )
    for task_id, channel, value in pending:
        if channel == _ERROR_CHANNEL:
            return (
                f"thread has a pending __error__ write from a failed task; "
                f"run it again, or {_ABANDON_UNPAUSED}"
            )
        if channel == _INTERRUPT_CHANNEL:
            continue
        where = f"thread has a completed task write on task {task_id!r} in"
        found = _of_decode(value, decoded)
        if found is None:
            return (
                f"{where} channel {channel!r} that get_tuple() of the "
                f"checkpointer returns as another object than the one that its "
                f"serde decoded, for example as a copy, so the rewrite cannot "
                f"read it; {remedy}. To let the rewrite read such a write, make "
                f"get_tuple() return the write values that the serde decoded"
            )
        records = [read for reads in found for read in reads]
        problem = _write_problem(channel, value, records, drop, shifts=shifts)
        if problem is not None:
            return f"{where} channel {channel!r} that {problem}; {remedy}"
    return None


def _write_problem(
    channel: str,
    value: object,
    records: Sequence[StoredRead],
    drop: tuple[type[Event], ...],
    *,
    shifts: bool,
) -> str | None:
    """What a completed task write holds that the rewrite would change, or
    ``None``.

    ``PostgresSaver``, ``SqliteSaver`` and ``MemorySaver`` store a completed
    task write once and never replace it, so the rewrite keeps the write as
    it is. A resume applies the write and does not run its task again. So
    *records*, which the decode of the write read, must hold no touched
    record and no class in *drop*. *shifts* is ``True`` when *drop* removes
    an ``events`` entry. A position in the write then names another event.
    """
    dropped = {(cls.__module__, cls.__qualname__) for cls in drop}
    for read in _records(records):
        if read.resolved in dropped:
            return f"holds {Identity(*read.resolved).label}, a class in drop"
        if read.touched:
            return f"holds {Identity(*read.stored).label}, which a migration rewrites"
    if shifts and channel in _POSITION_WRITES and value not in (None, []):
        return (
            "holds an index into channel 'events', and drop removes an event "
            "from that channel, so the index would point to another event"
        )
    return None


def _verify_and_bump(
    serde: NamespaceAwareSerde,
    checkpoint: Checkpoint,
    changed: set[str],
    interrupt_writes: Sequence[tuple[str, str, Any]],
    forbidden: set[tuple[str, str]],
    built: frozenset[int],
    moved: frozenset[int],
    next_version: Callable[[Any, None], Any],
) -> tuple[str | None, dict[str, Any]]:
    """Verify every value ``put`` will encode, and bump the version of
    each channel whose value changed, carries an event, or holds a value
    of *moved*. A saver stores a blob only for a bumped channel. *built*
    holds the ``id()`` of each field value a migration built. Returns the
    refusal reason, or ``None`` and the ``new_versions`` for ``put``."""
    historic = set(serde.tables.rename_table)
    versions: dict[str, Any] = checkpoint["channel_versions"]
    new_versions: dict[str, Any] = {}
    for channel, value in checkpoint["channel_values"].items():
        where = f"channel {channel!r}"
        problem, identities = _verify_value(
            serde, value, where, forbidden, historic, built
        )
        if problem is not None:
            return problem, {}
        if channel in changed or identities or id(value) in moved:
            old = versions.get(channel)
            new = next_version(old, None)
            versions[channel] = new
            new_versions[channel] = new
            _mirror_seen(checkpoint["versions_seen"], channel, old, new)
    for _task_id, channel, value in interrupt_writes:
        where = f"the pending {channel} write"
        problem, _identities = _verify_value(
            serde, value, where, forbidden, historic, built
        )
        if problem is not None:
            return problem, {}
    return None, new_versions


def _drop_from_log(
    values: dict[str, Any], drop: tuple[type[Event], ...]
) -> tuple[dict[str, Any], set[str]]:
    """Filter ``events`` and ``_pending``. Lower each position by the number
    of dropped ``events`` entries below it, so the next run still dispatches
    exactly the entries it would have dispatched. Remap ``causes``."""
    new_values = dict(values)
    changed: set[str] = set()
    if not drop:
        return new_values, changed
    for channel in _LOG_CHANNELS:
        entries = _log_entries(values, channel)
        if entries is None:
            continue
        kept = [
            _clear_resumed(entry, drop) for entry in entries if type(entry) not in drop
        ]
        if kept == entries:
            continue
        new_values[channel] = kept
        changed.add(channel)
    events = _log_entries(values, "events")
    if events is not None and "events" in changed:
        _shift_positions(values, events, drop, new_values, changed)
    return new_values, changed


def _shift_positions(
    values: dict[str, Any],
    events: list[Any],
    drop: tuple[type[Event], ...],
    new_values: dict[str, Any],
    changed: set[str],
) -> None:
    """Lower each position channel past the dropped events, and remap ``causes``."""
    for channel in _POSITION_CHANNELS:
        position = values.get(channel)
        if not isinstance(position, int):
            continue
        below = sum(1 for entry in events[:position] if type(entry) in drop)
        if below:
            new_values[channel] = position - below
            changed.add(channel)
    causes = _log_entries(values, "causes")
    if causes is None:
        return
    remapped = _remap_causes(causes, events, drop)
    if remapped != causes:
        new_values["causes"] = remapped
        changed.add("causes")


def _remap_causes(
    causes: list[Any], events: list[Any], drop: tuple[type[Event], ...]
) -> list[CauseEntry]:
    """Filter ``causes`` at the dropped positions and remap each source.

    :func:`~langgraph_events._causes.resolve` aligns the channels and makes
    each source absolute first, so this remaps absolute indices only and
    writes absolute entries back. An event below ``known_from`` keeps no
    entry, so the channels still align from the end. A cause whose source
    was dropped becomes :func:`~langgraph_events._causes.dropped`: the handler
    and the type of the deleted event stay known.
    """
    entries, known_from = resolve(events, causes)
    new_position: dict[int, int] = {}
    for old, event in enumerate(events):
        if type(event) not in drop:
            new_position[old] = len(new_position)
    remapped: list[CauseEntry] = []
    for position in range(known_from, len(events)):
        if position not in new_position:
            continue
        entry = entries[position]
        if entry is None:
            remapped.append(None)
            continue
        source = entry[0]
        if not isinstance(source, int):
            remapped.append(entry)
            continue
        via = entry[1]
        target = new_position.get(source)
        remapped.append(
            dropped(via, type(events[source]).__qualname__)
            if target is None
            else (target, via)
        )
    return remapped


def _copy_checkpoint(checkpoint: Checkpoint, values: dict[str, Any]) -> Checkpoint:
    """A shallow copy with its own version maps, so the plan can bump
    versions without touching the tuple it was read from."""
    copied: dict[str, Any] = dict(checkpoint)
    copied["channel_values"] = values
    copied["channel_versions"] = dict(checkpoint["channel_versions"])
    copied["versions_seen"] = {
        node: dict(seen) for node, seen in checkpoint["versions_seen"].items()
    }
    return copied  # type: ignore[return-value]


def _mirror_seen(
    versions_seen: dict[str, ChannelVersions],
    channel: str,
    old: object,
    new: str | int | float,
) -> None:
    """Pregel triggers a node when a channel version is greater than the
    version the node has seen. A bumped version must not read as an
    update, so every entry that equals the old version follows it."""
    for seen in versions_seen.values():
        if channel in seen and seen[channel] == old:
            seen[channel] = new


def _verify_value(
    serde: NamespaceAwareSerde,
    value: object,
    where: str,
    forbidden: set[tuple[str, str]],
    historic: set[tuple[str, str]],
    built: frozenset[int],
) -> tuple[str | None, list[tuple[str, str]]]:
    """Encode *value* the way ``put`` will, then prove the bytes name no
    dropped or historic identity and revive under the strict serde, and
    that each pydantic model a migration built in *value* validates.

    *where* names the value in a refusal, ``"channel 'events'"`` or
    ``"the pending __interrupt__ write"``. Returns ``(problem,
    identities)``. *problem* is ``None`` when the value passed.
    *identities* lists every event identity the bytes hold, so the caller
    knows that the channel needs a write.
    """
    from langgraph_events.serde._jsonplus import (  # noqa: PLC0415
        scan_identities,
    )

    try:
        data = serde.dumps_typed(value)
    except (ValueError, TypeError) as exc:
        # ``MsgpackEncodeError`` is a ``TypeError``. One unencodable
        # value refuses this thread and must not stop the walk.
        return f"cannot encode the value in {where} ({exc})", []
    if data[0] != "msgpack":
        return None, []
    identities = scan_identities(data[1])
    for identity in identities:
        if identity in forbidden:
            return (
                f"{identity[1]} remains in {where} after the drop; resume or "
                f"abandon the thread, or leave the class in place",
                identities,
            )
        if identity in historic:
            return (
                f"the re-encode still names historic identity {identity[1]} in {where}",
                [],
            )
    problem = _revival_problem(serde, data, value, where, built)
    return problem, identities


def _revival_problem(
    serde: NamespaceAwareSerde,
    data: tuple[str, bytes],
    value: object,
    where: str,
    built: frozenset[int],
) -> str | None:
    """Why the bytes *data* of *value* in *where* do not revive, or do not
    settle, or why a model a migration built in *value* is invalid, or
    ``None``.

    The bytes settle when a read of them migrates no record. Then a read
    of the store after the write migrates nothing, unless the saver did
    not store these bytes. A value that still names a moved source does
    not settle, because its read relabels it.
    """
    with serde.record_reads() as reads:
        start = len(reads)
        try:
            serde.loads_typed(data)
        except ValueError as exc:
            return f"the rewritten value in {where} does not revive ({exc})"
    met = reads[start:]
    unsettled = dict.fromkeys(live for _stored, live in _migrated_pairs(met))
    if unsettled:
        return (
            f"a migration of {', '.join(unsettled)} does not settle: a read of "
            f"the rewritten value in {where} changes it again. Make each "
            f"class-stage transform return its own output unchanged. Do not "
            f"remove a field of the live class. Set it to a value instead, "
            f"then rerun"
        )
    invalid = _invalid_model(value, "", built, inside=False)
    if invalid is None:
        return None
    return (
        f"the rewritten value in {where} holds an invalid {invalid}. Fix the "
        f"migration that builds the value so that the value validates, then "
        f"rerun"
    )


def _invalid_model(
    value: object, path: str, built: frozenset[int], *, inside: bool
) -> str | None:
    """The first pydantic model that a migration built inside an event of
    *value* and that fails the validation of its class, as
    ``<model> in <event>.<field>: <error>``.

    LangGraph's serializer revives a stored model with its constructor, and
    on a validation error with ``model_construct``, which validates nothing.
    So a rewrite must not store an invalid model: once the migration that
    built it leaves the code, every read accepts it with no warning. A model
    that the store already held is not checked here. The plan judges it
    first, with ``judge_values``. *path* is the event field that holds
    *value*.
    *inside* is ``True`` below a value whose ``id()`` is in *built*.
    """
    inside = inside or id(value) in built
    dump = getattr(value, "model_dump", None)
    if path and not isinstance(value, type) and callable(dump):
        if not inside:
            return None
        try:
            type(value)(**dump())
        except (ValueError, TypeError) as exc:
            error = " ".join(str(exc).split())
            return f"{type(value).__name__} in {path}: {error}"
        return None
    if isinstance(value, Event) and is_dataclass(value):
        children: Iterable[tuple[object, str]] = (
            (getattr(value, f.name), f"{type(value).__qualname__}.{f.name}")
            for f in fields(value)
        )
    elif isinstance(value, dict):
        children = ((item, path) for item in value.values())
    elif isinstance(value, (list, tuple, set, frozenset)):
        children = ((item, path) for item in value)
    else:
        return None
    for child, child_path in children:
        problem = _invalid_model(child, child_path, built, inside=inside)
        if problem is not None:
            return problem
    return None
