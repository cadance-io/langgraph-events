"""One thread of an ``EventGraph`` in a test."""

import copy
import inspect
import uuid
from contextlib import asynccontextmanager
from functools import partial
from typing import TYPE_CHECKING, Any, Self, overload

from langgraph_events._causes import pad_causes
from langgraph_events._event import Event, Halted, Interrupted, Resumed
from langgraph_events._graph import (
    ThreadPausedError,
    UnresumableError,
    named_interrupts,
    require_checkpointer,
)
from langgraph_events._open_questions import (
    InterruptFrame,
    UnreadableInterruptError,
    read_questions,
)
from langgraph_events._reducer import StateRead
from langgraph_events._routing import make_seed_node

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence

    from langchain_core.runnables import RunnableConfig
    from langgraph.types import StateSnapshot

    from langgraph_events._event_log import EventLog
    from langgraph_events._graph import EventGraph
    from langgraph_events._types import PauseSignal, StateDict


class TestThread:
    """A new thread of a graph, for a test of its behaviour.

    Build it with ``await TestThread.start(graph)``. Each ``send()`` and
    ``answer()`` runs the graph on LangGraph, with the checkpointer of the
    graph.

    Example::

        thread = await TestThread.start(graph)
        await thread.send(OrderPlaced(total=40))
        assert thread.open_questions == (ApprovalRequested(total=40),)
        await thread.answer(Approved())
        assert thread.log.has(ReceiptSent)
    """

    __test__ = False

    _graph: EventGraph
    _config: RunnableConfig
    _context: object
    _active: bool
    _stale: bool
    _values: dict[str, Any]
    _log: EventLog
    _questions: tuple[InterruptFrame, ...]
    _refusal: Callable[[], Exception] | None

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise TypeError(
            "Build a TestThread with `await TestThread.start(graph)`. The start "
            "writes the history, and reads the thread from LangGraph."
        )

    @classmethod
    async def start(
        cls,
        graph: EventGraph,
        *,
        history: Iterable[Event] = (),
        context: object = None,
        thread_id: str | None = None,
    ) -> Self:
        """Start a new thread of *graph*, after the events of *history*.

        Args:
            graph: The handlers, the reducers and the services under test. It
                needs a checkpointer.
            history: Events that already happened. They fill the log and the
                reducers, and no handler runs for them. Only an event that no
                handler of *graph* takes can be in it.
            context: The run context of each run, for a graph with a
                ``context_schema``.
            thread_id: The ``thread_id`` in the config of each handler.
                ``None`` makes a new one.

        Raises ``TypeError`` for an item of *history* that is not an
        ``Event``, and for a context that does not fit the ``context_schema``.
        Raises ``ValueError`` for an item of *history* that is an
        ``Interrupted``, a ``Resumed`` or a ``Halted``, or that a handler of
        *graph* takes.
        Raises it for a graph with no checkpointer, and when the checkpointer
        already holds the thread. Each check runs before the start writes.
        """
        history = list(history)
        for index, event in enumerate(history):
            _require_event(
                "each item of history=",
                event,
                "Put only events of the graph in history=, in the order they happened.",
            )
            _refuse_history_event(graph, index, event)
        context = graph.topology.require_context(context)
        checkpointer = require_checkpointer(graph, "TestThread.start")
        if thread_id is None:
            thread_id = uuid.uuid4().hex
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
        if await checkpointer.aget_tuple(config) is not None:
            raise ValueError(
                f"The checkpointer already holds the thread {thread_id!r}, and a "
                f"TestThread is a new thread. Pass another thread_id=, or build the "
                f"graph with a new checkpointer."
            )
        await graph.compiled.aupdate_state(
            config, _history_update(graph, history), as_node="__seed__"
        )
        thread = object.__new__(cls)
        thread._graph = graph
        thread._config = config
        thread._context = context
        thread._active = False
        thread._stale = False
        thread._refusal = None
        await thread._read()
        return thread

    async def send(
        self,
        event: Event,
        *,
        deadline: float | None = None,
        pause_on: PauseSignal | None = None,
        stop_on: PauseSignal | None = None,
    ) -> None:
        """Send *event*, and run until the thread waits for an answer or ends.

        It runs ``EventGraph.ainvoke()``, and passes *deadline*, *pause_on*
        and *stop_on* to it unchanged. While a question is open, the graph
        raises ``ThreadPausedError``, with a note that names the open
        questions. Raises ``RuntimeError`` while a run of the thread is active.
        """
        _require_event(
            "the value of send()",
            event,
            "Build an event of the graph, and send one event at a time.",
        )

        def _paused_note() -> str:
            if len(self._questions) == 1:
                return (
                    f"Answer the open question first with thread.answer(event). "
                    f"Open questions: {self.open_questions!r}."
                )
            if len(self._questions) > 1:
                return (
                    f"Answer an open question first with thread.answer(event, to=...). "
                    f"Open questions: {self.open_questions!r}."
                )
            return "Answer the open question first with thread.answer(event)."

        async with self._run("send()", event, {ThreadPausedError: _paused_note}):
            await self._graph.ainvoke(
                event,
                config=self._config,
                context=self._context,
                deadline=deadline,
                pause_on=pause_on,
                stop_on=stop_on,
            )

    @overload
    async def answer(
        self,
        event: Event,
        *,
        to: None = None,
        where: None = None,
        deadline: float | None = None,
        pause_on: PauseSignal | None = None,
        stop_on: PauseSignal | None = None,
    ) -> None: ...

    @overload
    async def answer[Q: Interrupted](
        self,
        event: Event,
        *,
        to: type[Q],
        where: Callable[[Q], bool] | None = None,
        deadline: float | None = None,
        pause_on: PauseSignal | None = None,
        stop_on: PauseSignal | None = None,
    ) -> None: ...

    async def answer[Q: Interrupted](
        self,
        event: Event,
        *,
        to: type[Q] | None = None,
        where: Callable[[Q], bool] | None = None,
        deadline: float | None = None,
        pause_on: PauseSignal | None = None,
        stop_on: PauseSignal | None = None,
    ) -> None:
        """Answer an open question with *event*, and run until the thread
        waits again or ends.

        It runs ``EventGraph.aresume()``, and passes *deadline*, *pause_on*
        and *stop_on* to it unchanged. With no *to*, it resumes with *event*.
        Then LangGraph raises ``RuntimeError`` for two or more open questions,
        and the ``on_unresumable`` policy of the graph applies when no
        question is open. Each of these errors gets a note with the next step.
        With *to*, it matches open questions by ``isinstance(question, to)``,
        narrows by *where* when given, and answers the one matching question
        by its interrupt id. The handlers of the answers run after the last
        open question has its answer. The handler that asked runs again from
        its start.

        Raises ``TypeError`` when *event* is not an ``Event``, when *to* is
        not an ``Interrupted`` subclass, or when *where* is not a synchronous
        callable or returns an awaitable. Raises ``ValueError`` when *where*
        is given without *to*, or when zero or two or more open questions
        match, whatever the ``on_unresumable`` policy is. Raises
        ``RuntimeError`` while a run of the thread is active.
        """
        _require_event(
            "the value of answer()",
            event,
            "Build an event of the graph, and answer with one event.",
        )
        _require_selector(to, where)

        def _ambiguous_resume_note() -> str | None:
            if to is None and len(self._questions) > 1:
                return (
                    f"Pass to= with the class of one open question. "
                    f"Add where= when two questions share a class. "
                    f"Open questions: {self.open_questions!r}."
                )
            return None

        notes: dict[type[BaseException], Callable[[], str | None]] = {
            UnresumableError: lambda: (
                "No question is open. Send the event with thread.send()."
            ),
            RuntimeError: _ambiguous_resume_note,
        }
        async with self._run("answer()", event, notes):
            if to is not None and self._stale:
                await self._read()
            await self._graph.aresume(
                self._answer(event, to, where),
                config=self._config,
                context=self._context,
                deadline=deadline,
                pause_on=pause_on,
                stop_on=stop_on,
            )

    def _answer[Q: Interrupted](
        self,
        event: Event,
        to: type[Q] | None,
        where: Callable[[Q], bool] | None,
    ) -> Event | dict[str, Event]:
        """The resume value that gives *event* to the selected open question."""
        if to is None:
            return event
        if not self._questions:
            raise ValueError(
                f"answer() got to={to.__qualname__}, and no question is open. "
                f"Send the event with thread.send()."
            )
        typed = [
            (frame.interrupt_id, frame.value)
            for frame in self._questions
            if isinstance(frame.value, to)
        ]
        if not typed:
            raise ValueError(
                f"answer() got to={to.__qualname__}, and no open question matches "
                f"it. The open questions are: {self.open_questions!r}. Pass one of "
                f"their classes as to=."
            )
        if where is None:
            matches = typed
        else:
            matches = [
                (interrupt_id, value)
                for interrupt_id, value in typed
                if _matches_where(where, value)
            ]
            if not matches:
                open_typed = tuple(value for _, value in typed)
                raise ValueError(
                    f"answer() got to={to.__qualname__} with where=, and no open "
                    f"question matched where=. The open {to.__qualname__} questions "
                    f"are: {open_typed!r}. Adjust where= to match one of them."
                )
        if len(matches) > 1:
            matched_values = tuple(value for _, value in matches)
            if where is None:
                if len({type(value) for _, value in matches}) > 1:
                    raise ValueError(
                        f"answer() got to={to.__qualname__}, and {len(matches)} open "
                        f"questions match it: {matched_values!r}. Pass a more specific "
                        f"Interrupted subclass as to=, or pass where= to select one of "
                        f"them."
                    )
                raise ValueError(
                    f"answer() got to={to.__qualname__}, and {len(matches)} open "
                    f"questions match it: {matched_values!r}. Pass where= to select "
                    f"one of them."
                )
            raise ValueError(
                f"answer() got to={to.__qualname__} with where=, and "
                f"{len(matches)} open questions match it: {matched_values!r}. "
                f"Narrow where= so that it matches one question."
            )
        [(interrupt_id, _)] = matches
        return {interrupt_id: event}

    @asynccontextmanager
    async def _run(
        self,
        call: str,
        event: Event,
        notes: Mapping[type[BaseException], Callable[[], str | None]],
    ) -> AsyncIterator[None]:
        """Run the body as the one active run of the thread, then read the
        thread.

        When the body raises, its error reaches the caller. The thread reads
        first, then adds the note of *notes* for the exact type of the error.
        A refusal or an error of the read is added to it as a note too.
        """
        if self._refusal is not None:
            raise self._refusal()
        if self._active:
            raise RuntimeError(
                f"{call} got {event!r}, but an earlier send() or answer() of this "
                f"thread still runs. Await it first, or use one TestThread for "
                f"each flow."
            )
        self._active = True
        try:
            yield
        except BaseException as error:
            try:
                await self._read()
            except (UnreadableInterruptError, NotImplementedError) as refusal:
                error.add_note(str(refusal))
            except Exception as read_error:
                error.add_note(
                    f"The read of the thread after it failed: {read_error!r}"
                )
            note_for = notes.get(type(error))
            if note_for is not None:
                note = note_for()
                if note is not None:
                    error.add_note(note)
            raise
        else:
            await self._read()
        finally:
            self._active = False

    async def _read(self) -> None:
        """Read the thread from LangGraph, and refuse a question that a
        ``TestThread`` cannot answer.

        The read keeps a copy of the loaded values. A change in place never
        reaches LangGraph, and the next run reads the thread again. After a
        refusal, the thread keeps its last read, and each later ``send()`` and
        ``answer()`` raises the same refusal.
        """
        self._stale = True
        snapshot = await self._graph.compiled.aget_state(self._config)
        try:
            questions = _questions(snapshot)
        except UnreadableInterruptError as refusal:
            self._refusal = partial(UnreadableInterruptError, refusal.interrupts)
            raise
        except NotImplementedError as refusal:
            self._refusal = partial(NotImplementedError, str(refusal))
            raise
        self._values = copy.deepcopy(snapshot.values)
        self._log = StateRead(self._values).log
        self._questions = questions
        self._stale = False

    @property
    def open_questions(self) -> tuple[Interrupted, ...]:
        """Each question that the thread waits on, in the order of LangGraph.

        It is an empty tuple when no question is open. Pass a question class
        as ``answer(event, to=...)``, and ``where=`` when two open questions
        match that class.
        """
        return tuple(pending.value for pending in self._questions)

    @property
    def log(self) -> EventLog:
        """The events of the thread, with their causes.

        While a question is open, it holds the events of the handlers that
        finished. The question joins the log with its answer. Each read gives
        the same events until the next ``send()`` or ``answer()``, so an event
        of one read is in the next. A change in place of an event stays in
        each read until that run, and LangGraph does not see it.
        """
        return self._log

    @property
    def state(self) -> dict[str, Any]:
        """The value of each reducer and each ``Derived``, by name.

        Each read gives a new copy of each reducer value, so a change in place
        reaches no later read. The copy leaves out the events: an event that a
        ``Derived`` gives is an event of :attr:`log`.
        """
        selection = self._graph.topology.select_reducers(True)
        stored = {
            name: copy.deepcopy(self._values[name])
            for name in selection.channels
            if name in self._values
        }
        return selection.values({**self._values, **stored})


def _questions(snapshot: StateSnapshot) -> tuple[InterruptFrame, ...]:
    """Each open question of *snapshot*, in checkpoint task order.

    Raises :class:`UnreadableInterruptError` for a question that is not an
    ``Interrupted``. Raises ``NotImplementedError`` for two open questions
    that are equal.
    """
    questions: list[InterruptFrame] = []
    for frame in read_questions(pending for _, pending in named_interrupts(snapshot)):
        if any(
            type(seen.value) is type(frame.value) and seen.value == frame.value
            for seen in questions
        ):
            raise NotImplementedError(
                f"Two or more open questions are equal: {frame.value!r}. A "
                f"TestThread selects a question by its event, so it cannot tell "
                f"equal open questions apart. Give each question its own "
                f"Interrupted subclass or a field that sets them apart, or run "
                f"EventGraph.resume() with the answers by interrupt id."
            )
        questions.append(frame)
    return tuple(questions)


def _require_selector(to: object, where: object) -> None:
    """Refuse an invalid ``to=`` or ``where=`` selector before a run."""
    if to is None:
        if where is not None:
            raise ValueError(
                "answer() got where= without to=. Pass to= with the Interrupted "
                "class that where= checks."
            )
        return
    if isinstance(to, Interrupted):
        raise TypeError(
            f"to= must be an Interrupted subclass, got an instance: {to!r}. "
            f"Pass to={type(to).__qualname__}, and use where= to match a field."
        )
    if not (isinstance(to, type) and issubclass(to, Interrupted)):
        got = (
            to.__qualname__ if isinstance(to, type) else f"{type(to).__name__}: {to!r}"
        )
        raise TypeError(
            f"to= must be an Interrupted subclass, got {got}. Pass an "
            f"Interrupted class, for example to=ApprovalRequested."
        )
    if where is not None:
        if not callable(where):
            raise TypeError(
                f"where= must be a callable that takes the question and returns a "
                f"bool, got {type(where).__name__}: {where!r}. Pass a predicate, "
                f"for example where=lambda q: q.sku == 'a'."
            )
        if inspect.iscoroutinefunction(where) or inspect.iscoroutinefunction(
            where.__call__
        ):
            raise TypeError(
                f"where= must be a synchronous callable, got async callable "
                f"{where!r}. Pass a plain predicate function or lambda."
            )


def _matches_where[Q: Interrupted](where: Callable[[Q], bool], question: Q) -> bool:
    result = where(question)
    if inspect.isawaitable(result):
        if inspect.iscoroutine(result):
            result.close()
        raise TypeError(
            "where= returned an awaitable. Pass a synchronous predicate "
            "that returns a bool."
        )
    return bool(result)


def _refuse_history_event(graph: EventGraph, index: int, event: Event) -> None:
    """Raise ``ValueError`` when no run of *graph* can leave *event* in a log
    with no handler run for it."""
    if isinstance(event, Interrupted):
        raise ValueError(
            f"history[{index}] is {event!r}, an Interrupted. A question opens "
            f"only when a handler asks. Send the event that makes the handler "
            f"ask, so that the handler runs."
        )
    if isinstance(event, Halted):
        raise ValueError(
            f"history[{index}] is {event!r}, a Halted. history= takes no Halted. "
            f"Start history= from the events before the halt."
        )
    if isinstance(event, Resumed):
        raise ValueError(
            f"history[{index}] is {event!r}, a Resumed. A Resumed comes only "
            f"from an answer. Send the event that makes a handler ask, then "
            f"call answer()."
        )
    handlers = graph.topology.handlers_taking(event)
    if handlers:
        raise ValueError(
            f"history[{index}] is {event!r}, and the handler(s) {list(handlers)} "
            f"of the graph take it. history= holds only events that no handler "
            f"of the graph takes. Send it, so that the handler runs."
        )


def _history_update(graph: EventGraph, history: Sequence[Event]) -> StateDict:
    """The channel update after which *history* has happened.

    The seed node folds *history* into the reducers, with no handler run. The
    update leaves no event to dispatch, so LangGraph schedules no step. Each
    event gets a ``None`` cause.
    """
    seeded = make_seed_node(dict(graph.topology.reducers))({"events": history})
    return pad_causes({**seeded, "events": history, "_pending": []}, None)


def _require_event(what: str, value: object, next_step: str) -> None:
    if not isinstance(value, Event):
        raise TypeError(
            f"{what} must be an Event, got {type(value).__name__}: {value!r}. "
            f"{next_step}"
        )
