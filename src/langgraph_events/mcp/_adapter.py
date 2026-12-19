"""`MCPAdapter`: one `EventGraph` as four operations for a host model.

A host sends a call again, holds old values, and sends two calls at the same time.
Two facts guard an answer, and each fact has one owner:

- Is a turn running on this thread now? The checkpoint cannot say. The lock of
  the caller says it: `turn_lock=`.
- Is this the question that the host saw? The LangGraph interrupt id says it,
  for calls that run one after the other.
"""

from __future__ import annotations

import asyncio
import contextlib
import enum
import inspect
import logging
import re
import weakref
from collections.abc import Mapping
from typing import TYPE_CHECKING, Protocol, cast

from langgraph_events._thread_phase import (
    Failed,
    NotStarted,
    Settled,
    Stopped,
    Stranded,
    Waiting,
)
from langgraph_events.mcp._contract import (
    Answer,
    ContractError,
    InvalidArgumentsError,
    View,
)
from langgraph_events.mcp._report import (
    EVENT_LIMIT_DEFAULT,
    EVENT_LIMIT_MAX,
    AnswerRefused,
    InvalidInput,
    SendRefused,
    StaleCursor,
    StaleInterruptId,
    ThreadRead,
    ThreadRefused,
    ThreadReporter,
    TurnFailed,
    TurnRan,
)
from langgraph_events.mcp._tools import adapter_tools
from langgraph_events.serde import NamespaceAwareSerde

if TYPE_CHECKING:
    from collections.abc import (
        AsyncIterator,
        Awaitable,
        Callable,
        Coroutine,
        Iterable,
        Sequence,
    )
    from contextlib import AbstractAsyncContextManager

    from fastmcp.tools import Tool
    from langchain_core.runnables import RunnableConfig
    from langgraph.checkpoint.base import BaseCheckpointSaver

    from langgraph_events._event import Event
    from langgraph_events._event_log import EventLog
    from langgraph_events._graph import EventGraph
    from langgraph_events._thread_phase import OpenInterrupt, ThreadPhase
    from langgraph_events.mcp._contract import (
        AnswerContract,
        EntryContract,
        EventView,
        JsonObject,
        JsonValue,
    )
    from langgraph_events.mcp._report import (
        AnswerResult,
        SendResult,
        StartResult,
        StatusResult,
    )

logger = logging.getLogger(__name__)

_NAME = re.compile(r"[A-Za-z0-9_-]{1,57}")


class ThreadAction(enum.Enum):
    """What a call does with a thread. The `thread=` hook gets it."""

    START = "start"
    SEND = "send"
    ANSWER = "answer"
    READ = "read"


class ThreadRefusedError(Exception):
    """Raised by the `thread=` hook. The call ends with `ThreadRefused`.

    The text of the error is the message of the result. The result holds no
    thread data.
    """


class StoredThreadIdError(RuntimeError):
    """`new_thread_id=` returned the id of a thread that holds events. Nothing ran."""


type ThreadScope = Callable[[str, ThreadAction], Awaitable[RunnableConfig]]
"""The `thread=` hook: the thread id of a call and its action, to a config."""
type TurnLock = Callable[[RunnableConfig], AbstractAsyncContextManager[None]]
"""The `turn_lock=` hook: a lock on the thread of a config."""
type Progress = Callable[[float, float | None, str | None], Awaitable[None]]
"""A progress function: the step, the total and a message.

The adapter passes no total.
"""


class EventLoopTurnLock:
    """A `TurnLock` whose scope is one asyncio event loop.

    It keeps one `asyncio.Lock` for each thread id. A call holds a reference
    to the lock while it holds or waits for the lock. The entry of a thread id
    goes away after the last call.
    A call from a second event loop waits for ever, or raises `RuntimeError`,
    when a call of the first event loop holds the lock. A server with two or
    more worker processes, or two event loops, must pass a lock on a shared
    store.
    """

    def __init__(self) -> None:
        self._locks: weakref.WeakValueDictionary[str, asyncio.Lock] = (
            weakref.WeakValueDictionary()
        )

    def __call__(self, config: RunnableConfig) -> AbstractAsyncContextManager[None]:
        """The lock of the thread id of *config*."""
        thread_id = str(config["configurable"]["thread_id"])
        lock = self._locks.get(thread_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[thread_id] = lock
        return _held(lock)


@contextlib.asynccontextmanager
async def _held(lock: asyncio.Lock) -> AsyncIterator[None]:
    async with lock:
        yield


class TurnStreams(Protocol):
    """The two calls that run a turn. `EventGraph` has both.

    Pass another object as `turns=` to run each turn in another process.
    The adapter holds `turn_lock=` while it drains the stream of one of these
    methods, and releases it after it reads the report. It cannot see a run
    that goes on after the stream ends. So each method must not return, raise,
    or finish a cancel before the run has stopped writing to the thread. A
    runner that cannot give that must hold its own lock on the thread for the
    life of the run, inside the `turn_lock=` that it passes. The library does
    not check this.
    The adapter passes only `config`, and no deadline. The checkpoint is the
    source of each result. A stream item is the source of progress only.
    """

    def astream_events(
        self, seed: Event, *, config: RunnableConfig
    ) -> AsyncIterator[object]: ...

    def astream_resume(
        self, value: Mapping[str, Event], *, config: RunnableConfig
    ) -> AsyncIterator[object]: ...


_SEND_REFUSED = "The thread takes no new input now. Follow thread.instruction."
_ANSWER_REFUSED = (
    "This server takes no answer for this interrupt now. Nothing ran. "
    "Follow thread.instruction."
)
_STALE_INTERRUPT_ID = (
    "No open question has this interrupt_id. Nothing ran. Follow thread.instruction."
)
_INPUT_DOES_NOT_FIT = (
    "The input does not fit its schema. Fix each line of errors, then call again."
)
_ANSWER_DOES_NOT_FIT = (
    "The answer does not fit the answer_schema of the question. Fix each line of "
    "errors, then call again."
)


class MCPAdapter:
    """One `EventGraph` as four operations for a host model.

    `start`, `send` and `answer` run a turn. `status` reads a thread.
    `tools` gives the four operations as fastmcp tools. `wait_for_turns` waits
    for each turn that runs now.
    A write operation does these steps in this order: it checks what needs no
    thread, calls `thread=`, takes `turn_lock=`, reads the phase and the log,
    checks them, runs the turn, reads the report, and releases the lock.
    The steps from the lock to its release run in their own task. A cancel of
    the call does not cancel that task: the call raises `CancelledError`, and
    the turn runs to its end.
    """

    def __init__(
        self,
        graph: EventGraph,
        *,
        name: str,
        entry: EntryContract,
        answers: Sequence[AnswerContract],
        events: Sequence[EventView] = (),
        thread: ThreadScope,
        turn_lock: TurnLock,
        new_thread_id: Callable[[], Awaitable[str]] | None = None,
        state: Callable[[EventLog], JsonObject] | None = None,
        turns: TurnStreams | None = None,
    ) -> None:
        """Check the config one time.

        *name* is the tool prefix. It must match ``[A-Za-z0-9_-]{1,57}``.
        *graph* must have a checkpointer. Each class of
        `graph.topology.interrupt_types` must be the exact class of one answer.
        A graph with a `context_schema` needs *turns*, because the adapter
        passes no run context. With *turns* `None`, the graph runs each turn.
        With *new_thread_id* `None`, `tools` holds no start tool.

        Raises `ValueError` for each refusal above. Raises `ContractError` when
        *entry* is an `Answer` or a `View`, when an interrupt class or a viewed
        class is nested in a class and the serde of the checkpointer is not a
        `NamespaceAwareSerde`, when such a class is defined in a function body,
        and from the reporter. Raises `TypeError` when
        *turn_lock* is not callable, or is a class that is not an async context
        manager.
        """
        if isinstance(entry, Answer | View):
            raise ContractError(
                f"entry= takes an Entry, not {type(entry).__name__}. Pass "
                f"Entry.of(<event class>) or Entry(<model>, <build>)."
            )
        if not callable(turn_lock) or (
            isinstance(turn_lock, type)
            and not issubclass(turn_lock, contextlib.AbstractAsyncContextManager)
        ):
            raise TypeError(
                f"turn_lock= must be a function of a config that returns an async "
                f"context manager, for example EventLoopTurnLock(). It got "
                f"{turn_lock!r}."
            )
        if not _NAME.fullmatch(name):
            raise ValueError(
                f"name={name!r} does not match [A-Za-z0-9_-]{{1,57}}. The name is "
                f"the prefix of each tool name. Pass a name of 1 to 57 letters, "
                f"digits, '_' or '-'."
            )
        if graph.checkpointer is None:
            raise ValueError(
                "MCPAdapter needs a graph with a checkpointer. Build the graph with "
                "EventGraph(..., checkpointer=...)."
            )
        reporter = ThreadReporter.of(name, answers, events, state)
        for question in sorted(
            graph.topology.interrupt_types - reporter.answers.keys(),
            key=lambda cls: cls.__qualname__,
        ):
            raise ValueError(
                f"{question.__qualname__} has no answer contract. Add "
                f"Answer({question.__qualname__}, ...) to answers=. An answer for a "
                f"base class does not cover a subclass."
            )
        _refuse_unreadable_classes(
            graph.checkpointer,
            graph.topology.interrupt_types
            | reporter.answers.keys()
            | reporter.views.keys(),
        )
        if turns is None and graph.topology.context_schema is not None:
            raise ValueError(
                "The graph needs a run context. MCPAdapter passes none. Pass turns= "
                "with an object that gives the context to each run."
            )
        self._graph = graph
        self._name = name
        self._entry = entry
        self._reporter = reporter
        self._thread = thread
        self._turn_lock: TurnLock = turn_lock
        self._new_thread_id = new_thread_id
        self._turns: TurnStreams = graph if turns is None else turns
        self._running: set[asyncio.Task[object]] = set()
        self._tools = adapter_tools(
            self, name, entry.schema(), can_start=new_thread_id is not None
        )

    @property
    def tools(self) -> tuple[Tool, ...]:
        """The tools `<name>_send`, `<name>_answer` and `<name>_status`.

        `<name>_start` comes first when `new_thread_id=` is given. Add each tool
        to a fastmcp server with `server.add_tool(tool)`.
        """
        return self._tools

    async def start(
        self, input: JsonValue, *, progress: Progress | None = None
    ) -> StartResult:
        """Make a thread with `new_thread_id=`, and run its first turn.

        The events page starts at index 0. Raises `RuntimeError` when the adapter
        has no `new_thread_id=`. Raises `StoredThreadIdError` when the new id
        names a thread that holds events.
        """
        if self._new_thread_id is None:
            raise RuntimeError(
                "start() needs new_thread_id=. Pass it to MCPAdapter, or do not "
                "call start()."
            )
        try:
            event = self._entry.parse(input)
        except InvalidArgumentsError as exc:
            return InvalidInput.of(_INPUT_DOES_NOT_FIT, exc.errors)
        thread_id = cast("str", await _awaited(self._new_thread_id(), "new_thread_id"))
        try:
            config = await self._scope(thread_id, ThreadAction.START)
        except ThreadRefusedError as exc:
            return ThreadRefused(str(exc))

        async def turn() -> StartResult:
            async with self._lock(config):
                phase, _ = await self._read(config)
                if not isinstance(phase, NotStarted):
                    raise StoredThreadIdError(
                        f"new_thread_id returned {thread_id!r}, and that thread holds "
                        f"events. new_thread_id must return an id that no thread uses."
                    )
                stream = self._turns.astream_events(event, config=config)
                return await self._run(stream, config, thread_id, 0, progress)

        return await self._shielded(turn())

    async def send(
        self,
        thread_id: str,
        cursor: int,
        input: JsonValue,
        *,
        progress: Progress | None = None,
    ) -> SendResult:
        """Run a turn on the thread from the entry event of *input*.

        The thread must take a new input: not started, settled, or stopped.
        *cursor* must be the count of events in the log. The events page starts
        at *cursor*.
        """
        try:
            event = self._entry.parse(input)
        except InvalidArgumentsError as exc:
            return InvalidInput.of(_INPUT_DOES_NOT_FIT, exc.errors)
        try:
            config = await self._scope(thread_id, ThreadAction.SEND)
        except ThreadRefusedError as exc:
            return ThreadRefused(str(exc))

        async def turn() -> SendResult:
            async with self._lock(config):
                phase, log = await self._read(config)
                if not isinstance(phase, NotStarted | Settled | Stopped):
                    report = self._reporter.report(thread_id, phase, log)
                    return SendRefused(report, _SEND_REFUSED)
                if cursor != len(log):
                    report = self._reporter.report(thread_id, phase, log)
                    return StaleCursor(
                        report,
                        f"The call has cursor {cursor}, and the thread has cursor "
                        f"{len(log)}. Nothing ran. Read thread for the current state, "
                        f"and follow thread.instruction. To send, call "
                        f"{self._name}_send with cursor {len(log)}.",
                    )
                stream = self._turns.astream_events(event, config=config)
                return await self._run(stream, config, thread_id, cursor, progress)

        return await self._shielded(turn())

    async def answer(
        self,
        thread_id: str,
        interrupt_id: str,
        answer: JsonValue,
        *,
        progress: Progress | None = None,
    ) -> AnswerResult:
        """Answer the open question whose interrupt id is *interrupt_id*.

        The text of *interrupt_id* is compared for equality only. Another open
        question stays open. The events page starts at the count of events
        before the answer.
        """
        try:
            config = await self._scope(thread_id, ThreadAction.ANSWER)
        except ThreadRefusedError as exc:
            return ThreadRefused(str(exc))

        async def turn() -> AnswerResult:
            async with self._lock(config):
                phase, log = await self._read(config)
                question = _open(phase, interrupt_id)
                if question is None:
                    report = self._reporter.report(thread_id, phase, log)
                    if _closed(phase, interrupt_id):
                        return AnswerRefused(report, _ANSWER_REFUSED)
                    return StaleInterruptId(report, _STALE_INTERRUPT_ID)
                contract = self._reporter.answers.get(type(question.value))
                if contract is None:
                    report = self._reporter.report(thread_id, phase, log)
                    return AnswerRefused(report, _ANSWER_REFUSED)
                try:
                    event = contract.parse(question.value, answer)
                except InvalidArgumentsError as exc:
                    return InvalidInput.of(_ANSWER_DOES_NOT_FIT, exc.errors)
                stream = self._turns.astream_resume(
                    {question.interrupt_id: event}, config=config
                )
                return await self._run(stream, config, thread_id, len(log), progress)

        return await self._shielded(turn())

    async def status(
        self,
        thread_id: str,
        *,
        after: int | None = None,
        limit: int = EVENT_LIMIT_DEFAULT,
    ) -> StatusResult:
        """Read the thread. It takes no lock and changes nothing.

        The events page starts at *after*, or at the end of the log when *after*
        is `None`. Raises `ValueError` when *after* is below 0, or when *limit*
        is outside 1 to `EVENT_LIMIT_MAX`.
        """
        if (after is not None and after < 0) or not 1 <= limit <= EVENT_LIMIT_MAX:
            raise ValueError(
                f"status() takes after >= 0 and limit from 1 to {EVENT_LIMIT_MAX}, "
                f"not after={after} and limit={limit}. Pass values in range."
            )
        try:
            config = await self._scope(thread_id, ThreadAction.READ)
        except ThreadRefusedError as exc:
            return ThreadRefused(str(exc))
        phase, log = await self._read(config)
        report = self._reporter.report(thread_id, phase, log)
        if after is not None and after > len(log):
            return StaleCursor(
                report, f"The log has {len(log)} events. Read again with after=0."
            )
        start = len(log) if after is None else after
        return ThreadRead(report, self._reporter.page(log, start, limit))

    async def wait_for_turns(self) -> None:
        """Wait until each turn that runs now has ended.

        A turn goes on after a cancel of its call. A stop of the server process
        does not wait for it. Call this method in the shutdown of the server, so
        that each turn ends before the process stops. It waits also for a turn
        that starts while it waits. It raises no error of a turn. To limit the
        wait, call it in `asyncio.timeout`.
        """
        while self._running:
            await asyncio.wait(set(self._running))

    async def _shielded[R](self, turn: Coroutine[object, object, R]) -> R:
        """Run *turn* in a task that a cancel of the call does not cancel.

        `_running` holds each task until it ends, so the garbage collector does
        not drop it. A cancel of the event loop still cancels the task.
        """
        task = asyncio.create_task(turn)
        self._running.add(task)
        task.add_done_callback(self._running.discard)
        return await asyncio.shield(task)

    def _lock(self, config: RunnableConfig) -> AbstractAsyncContextManager[None]:
        lock: object = self._turn_lock(config)
        if not isinstance(lock, contextlib.AbstractAsyncContextManager):
            raise TypeError(
                f"turn_lock= returned {type(lock).__name__}, not an async context "
                f"manager. Return one, for example from a function with "
                f"@contextlib.asynccontextmanager."
            )
        return cast("AbstractAsyncContextManager[None]", lock)

    async def _scope(self, thread_id: str, action: ThreadAction) -> RunnableConfig:
        config = await _awaited(self._thread(thread_id, action), "thread")
        if not isinstance(config, Mapping):
            raise TypeError(
                f"thread= returned {type(config).__name__}, not a mapping. Return a "
                f"config such as {{'configurable': {{'thread_id': thread_id}}}}."
            )
        got = config.get("configurable", {}).get("thread_id")
        if got != thread_id:
            raise ValueError(
                f"thread= got the thread id {thread_id!r} and returned a config for "
                f"{got!r}. Return a config whose thread_id is the id that the hook "
                f"got."
            )
        return cast("RunnableConfig", config)

    async def _read(self, config: RunnableConfig) -> tuple[ThreadPhase, EventLog]:
        phase = await self._graph.aget_phase(config)
        log = (await self._graph.aget_state(config)).events
        return phase, log

    async def _run(
        self,
        stream: AsyncIterator[object],
        config: RunnableConfig,
        thread_id: str,
        after: int,
        progress: Progress | None,
    ) -> TurnRan | TurnFailed:
        failed = False
        step = 0
        try:
            async for item in stream:
                step += 1
                if progress is None:
                    continue
                message = (
                    type(item).__qualname__ if self._reporter.shows(item) else None
                )
                try:
                    await progress(step, None, message)
                except Exception:
                    logger.exception(
                        "The progress function raised on thread %r. The turn goes "
                        "on with no more progress.",
                        thread_id,
                    )
                    progress = None
        except Exception:
            logger.exception(
                "A turn on thread %r raised. The result is run_failed.", thread_id
            )
            failed = True
        phase, log = await self._read(config)
        report = self._reporter.report(thread_id, phase, log)
        events = self._reporter.page(log, after, EVENT_LIMIT_DEFAULT)
        return TurnFailed(report, events) if failed else TurnRan(report, events)


async def _awaited(pending: object, argument: str) -> object:
    """The value of *pending*, the result of a call of the hook *argument*."""
    if not inspect.isawaitable(pending):
        raise TypeError(
            f"{argument}= returned {type(pending).__name__}, not an awaitable. "
            f"{argument}= must be an async function."
        )
    return await pending


def _refuse_unreadable_classes(
    checkpointer: BaseCheckpointSaver[str], classes: Iterable[type[Event]]
) -> None:
    """Refuse each of *classes* that the serde cannot read back.

    LangGraph's default serde stores the module and the short name of a class.
    So it reads back no class nested in a class body. `NamespaceAwareSerde`
    stores the qualified name. A serde that wraps it, in its `serde` attribute,
    reads the class too. No serde reads back a class in a function body.
    """
    serde: object = getattr(checkpointer, "serde", None)
    while serde is not None and not isinstance(serde, NamespaceAwareSerde):
        serde = getattr(serde, "serde", None)
    for cls in sorted(classes, key=lambda c: c.__qualname__):
        if "<locals>" in cls.__qualname__:
            raise ContractError(
                f"{cls.__qualname__} is defined in a function body. No serde can "
                f"read it back from a checkpoint. Define it at module level, or in "
                f"a class body."
            )
        if "." in cls.__qualname__ and serde is None:
            raise ContractError(
                f"{cls.__qualname__} is a class nested in a class, and the serde of "
                f"the checkpointer is not a NamespaceAwareSerde. LangGraph's "
                f"default serde stores only the short name of a class, so the "
                f"adapter cannot read this class back. Build the checkpointer with "
                f"serde=NamespaceAwareSerde(), or wrap NamespaceAwareSerde() in "
                f"your serde."
            )


def _open(phase: ThreadPhase, interrupt_id: str) -> OpenInterrupt | None:
    """The open question of a waiting *phase* whose id is *interrupt_id*."""
    if isinstance(phase, Waiting):
        return _with_id(phase.interrupts, interrupt_id)
    return None


def _closed(phase: ThreadPhase, interrupt_id: str) -> bool:
    """Whether *interrupt_id* names an open interrupt of a failed or stranded thread.

    An answer to it would run the failed step again, or drop each stranded
    question with no record.
    """
    match phase:
        case Failed(waiting=waiting) | Stranded(waiting=waiting):
            return _with_id(waiting, interrupt_id) is not None
        case _:
            return False


def _with_id(
    interrupts: tuple[OpenInterrupt, ...], interrupt_id: str
) -> OpenInterrupt | None:
    return next((i for i in interrupts if i.interrupt_id == interrupt_id), None)
