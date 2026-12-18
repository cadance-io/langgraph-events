"""The phase of a thread: what its latest checkpoint states, open questions first."""

from __future__ import annotations

import importlib.metadata
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

from langgraph.types import Interrupt

from langgraph_events._event import Halted, Interrupted, RunPaused
from langgraph_events._open_questions import read_questions
from langgraph_events._rewrite import interrupt_entries
from langgraph_events._routing import first_halt, unread_events

if TYPE_CHECKING:
    from collections.abc import Sequence

    from langchain_core.runnables import RunnableConfig
    from langgraph.checkpoint.base import BaseCheckpointSaver, CheckpointTuple
    from langgraph.graph.state import CompiledStateGraph
    from langgraph.types import StateSnapshot


class OpenInterrupt(NamedTuple):
    """One open question of a step that holds no stored error.

    `value` is the `Interrupted` event that the handler returned.
    `interrupt_id` is the LangGraph id. It is the key of
    `resume({interrupt_id: answer})`, and it is the identity of the question.
    This module derives no identity of its own. From LangGraph 1.2.20, each
    question of a thread has its own id, also the second question of one step.
    A `resume()` with the id of an answered question raises `ValueError` while
    another question is open.
    The id does not show that a resume runs now. While a resume runs, the
    checkpoint still gives the same id. A caller that takes answers from two
    callers must hold a lock.
    `node` is the node name of the handler step. After `@on(previously=...)`
    it can be an old name.
    """

    value: Interrupted
    interrupt_id: str
    node: str


@dataclass(frozen=True)
class NotStarted:
    """The thread holds no event."""


@dataclass(frozen=True)
class Settled:
    """The thread holds events. No step is left to run, and no interrupt is open.

    The last event of the log is not a `Halted` and not a `RunPaused`.
    """


@dataclass(frozen=True)
class Stopped:
    """No step is left to run, no interrupt is open, and the log ends on a stop event.

    `event` is the last event of the log: a `Halted` or a `RunPaused`. It is
    never a `MaxRoundsExceeded`, because that event gives `Blocked`. A
    deadline, a pause signal, a stop signal, a cancel of the run task,
    `abandon()`, a resume that `on_unresumable="halt"` refused and a handler
    that returns a `Halted` each end a run this way. The next event is
    dispatched.
    An event of the stopped round can have no handler call. No later call of
    core dispatches it.
    """

    event: Halted | RunPaused


@dataclass(frozen=True)
class Blocked:
    """No step is left to run, and a stop event blocks the next dispatch.

    `event` is a `Halted` at or after the cursor of the router. The next run
    reads it again, and dispatch ends that run before a handler runs. The
    router leaves its cursor on a `MaxRoundsExceeded` only, so `event` is that
    event.
    A new event is stored, and no handler takes it. That run moves the cursor
    past both events, so the phase is then `Settled`, and the event after it
    is dispatched.
    `abandon(config, require_interrupt=False)` also moves the cursor past
    `event`. The phase is then `Stopped`, and the next event is dispatched.
    """

    event: Halted


@dataclass(frozen=True)
class Waiting:
    """One or more interrupts are open, and no step holds a stored error.

    `interrupts` is never empty. The order is checkpoint task order. One
    handler step has one open question at a time, so two or more open
    questions come from two or more steps of one round.
    A step that stopped with no stored error after it read an answer keeps its
    question here, with the same id. The next answer by that id replaces the
    first.
    """

    interrupts: tuple[OpenInterrupt, ...]


@dataclass(frozen=True)
class Failed:
    """One or more steps hold a stored error.

    `nodes` names each such step. It is never empty.
    `waiting` holds each open question of a step of the same round that did not
    fail. A `resume()` that answers one of `waiting` also runs each failed step
    again.
    A question of a failed step is only in `nodes`. LangGraph still lists its
    id, and it can hold a stored answer for it. A `resume()` with that id then
    applies the stored answer and ignores its own value (issue 277). So a
    reader must not answer an id that is not in `waiting`.
    When no interrupt is open, a new event drops each failed step. The log
    keeps no record of it.
    """

    nodes: tuple[str, ...]
    waiting: tuple[OpenInterrupt, ...]


@dataclass(frozen=True)
class Unfinished:
    """A step is left to run. No step holds an error, and no interrupt is open.

    The checkpoint cannot tell two cases apart: a run is live in this process
    or in another process, or the process of the last run stopped before the
    step stored a result. The type states both. `nodes` is never empty.
    `resume(event)` runs each step that is left, and it does not store
    `event`. A new event drops each step that is left. The log keeps no record
    of it. `abandon(config, require_interrupt=False)` runs nothing, and the
    phase is then `Stopped`.
    """

    nodes: tuple[str, ...]


@dataclass(frozen=True)
class Stranded:
    """The checkpoint holds an interrupt of a step that this graph cannot schedule.

    Example: the thread paused on a handler, and this graph no longer registers
    that handler. LangGraph reports no task for it.
    `values` holds the `Interrupted` event of each such interrupt. It is never
    empty. This case wins over each other case.
    `waiting` holds each open question of a step that this graph schedules and
    that did not fail, as `Failed.waiting` does.

    When `waiting` is empty, a `resume()` with an event applies the
    `on_unresumable` policy of the graph. The default `"raise"` raises
    `UnresumableError`. `"halt"` stores `Unresumable`, and `"warn"` warns and
    stores nothing. A new event drops each stranded question with no record.
    When `waiting` is not empty, a new event raises `ThreadPausedError`. A
    `resume()` with one event raises the `RuntimeError` of LangGraph for two or
    more open interrupts. Answer by id with `resume({interrupt_id: answer})`.
    That answer drops each stranded question with no record.
    `abandon(config)` drops each open question, and the phase is then `Stopped`.
    """

    values: tuple[Interrupted, ...]
    waiting: tuple[OpenInterrupt, ...]


type ThreadPhase = (
    NotStarted | Settled | Stopped | Blocked | Waiting | Failed | Unfinished | Stranded
)

_PHASE_FLOOR = (1, 2, 20)
_RELEASE = re.compile(r"(\d+)\.(\d+)\.(\d+)")
_INSTALL = "Run: pip install 'langgraph>=1.2.20'"


def require_phase_support(method: str) -> None:
    """Raise `RuntimeError` when the installed LangGraph is older than 1.2.20.

    An older LangGraph gives the second question of a step the id of the first.
    The id then does not name one question. A pre-release or a dev suffix is
    not read, so a pre-release of 1.2.20, such as `1.2.20rc1`, counts as
    supported. A version text that does not start with three numbers also
    raises `RuntimeError`. Each message names *method*.
    """
    installed = importlib.metadata.version("langgraph")
    release = _RELEASE.match(installed)
    if release is None:
        raise RuntimeError(
            f"{method}() cannot read the langgraph version {installed!r}. "
            f"It needs langgraph>=1.2.20. {_INSTALL}"
        )
    if tuple(int(part) for part in release.groups()) < _PHASE_FLOOR:
        raise RuntimeError(
            f"{method}() needs langgraph>=1.2.20. The installed version is "
            f"{installed}. {_INSTALL}"
        )


def thread_phase(
    snapshot: StateSnapshot, pending_writes: Sequence[tuple[str, str, object]]
) -> ThreadPhase:
    """The phase that *snapshot* and its checkpoint writes state. Pure.

    *pending_writes* are the writes of the checkpoint that *snapshot* names.
    An interrupt write of a task that *snapshot* does not hold gives
    `Stranded`. The id of each open question is the id that LangGraph gives.

    Raises:
        UnreadableInterruptError: The value of a pending interrupt is not an
            `Interrupted`. Each pending interrupt is read, also one of a
            failed step and one that gives `Stranded`.
    """
    task_ids = {task.id for task in snapshot.tasks}
    stranded = read_questions(
        _langgraph_interrupts(
            interrupt_entries(w for w in pending_writes if w[0] not in task_ids)
        )
    )
    questions = [(task, read_questions(task.interrupts)) for task in snapshot.tasks]
    waiting = tuple(
        OpenInterrupt(frame.value, frame.interrupt_id, task.name)
        for task, frames in questions
        if task.error is None
        for frame in frames
    )
    if stranded:
        return Stranded(tuple(frame.value for frame in stranded), waiting)
    failed = tuple(task.name for task, _ in questions if task.error is not None)
    if failed:
        return Failed(failed, waiting)
    if waiting:
        return Waiting(waiting)
    return _phase_with_no_interrupt(snapshot)


def _phase_with_no_interrupt(
    snapshot: StateSnapshot,
) -> NotStarted | Settled | Stopped | Blocked | Unfinished:
    if snapshot.next:
        return Unfinished(tuple(snapshot.next))
    events = snapshot.values.get("events")
    if not events:
        return NotStarted()
    halt = first_halt(unread_events(snapshot.values))
    if halt is not None:
        return Blocked(halt)
    if isinstance(events[-1], (Halted, RunPaused)):
        return Stopped(events[-1])
    return Settled()


def _langgraph_interrupts(entries: list[object]) -> list[Interrupt]:
    """*entries*, each one a LangGraph `Interrupt`.

    LangGraph writes only `Interrupt` entries. Raises `ValueError` for an entry
    that another writer stored.
    """
    interrupts = [entry for entry in entries if isinstance(entry, Interrupt)]
    if len(interrupts) < len(entries):
        foreign = [
            type(entry).__name__
            for entry in entries
            if not isinstance(entry, Interrupt)
        ]
        raise ValueError(
            "The checkpoint holds an interrupt write of a step that this graph "
            "cannot schedule, with an entry that is not a LangGraph Interrupt, "
            f"of the type(s) {foreign!r}. LangGraph did not write it. To drop "
            "the question, end the pause with graph.event_store.abandon(config)."
        )
    return interrupts


def read_phase(
    compiled: CompiledStateGraph, saver: BaseCheckpointSaver, config: RunnableConfig
) -> ThreadPhase:
    """The body of `EventGraph.get_phase`.

    `get_state()` reads the checkpoint first, so an error of the serde comes
    from it. *saver* then gives the pending writes of the same checkpoint.
    """
    _require_latest_checkpoint(config, "get_phase")
    snapshot = compiled.get_state(config)
    if not _names_checkpoint(snapshot):
        return thread_phase(snapshot, ())
    stored = saver.get_tuple(snapshot.config)
    return thread_phase(snapshot, _pending_writes(stored, snapshot, "get_phase"))


async def aread_phase(
    compiled: CompiledStateGraph, saver: BaseCheckpointSaver, config: RunnableConfig
) -> ThreadPhase:
    """The body of `EventGraph.aget_phase`. See `read_phase`."""
    _require_latest_checkpoint(config, "aget_phase")
    snapshot = await compiled.aget_state(config)
    if not _names_checkpoint(snapshot):
        return thread_phase(snapshot, ())
    stored = await saver.aget_tuple(snapshot.config)
    return thread_phase(snapshot, _pending_writes(stored, snapshot, "aget_phase"))


def _require_latest_checkpoint(config: RunnableConfig, method: str) -> None:
    """Refuse an old LangGraph, and a *config* that names a `checkpoint_id`.

    With a `checkpoint_id`, LangGraph also reports each answered interrupt.
    """
    require_phase_support(method)
    if "checkpoint_id" in config.get("configurable", {}):
        raise ValueError(
            f"{method}() reads the latest checkpoint of a thread. Remove "
            "checkpoint_id from the config."
        )


def _names_checkpoint(snapshot: StateSnapshot) -> bool:
    """Whether *snapshot* names a checkpoint. A thread with no event has none."""
    return "checkpoint_id" in snapshot.config.get("configurable", {})


def _pending_writes(
    stored: CheckpointTuple | None, snapshot: StateSnapshot, method: str
) -> Sequence[tuple[str, str, object]]:
    """The pending writes of *stored*, the checkpoint that *snapshot* names.

    Raises `RuntimeError` when the checkpointer gave no checkpoint for that id.
    """
    if stored is None:
        configurable = snapshot.config["configurable"]
        raise RuntimeError(
            f"{method}() read the checkpoint '{configurable['checkpoint_id']}' "
            f"of thread '{configurable['thread_id']}', and the checkpointer "
            f"then gave no checkpoint for that id. Call {method}() again."
        )
    return stored.pending_writes or ()
