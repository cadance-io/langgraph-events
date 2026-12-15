"""One thread of an ``EventGraph`` in a test."""

import copy
import uuid
from contextlib import asynccontextmanager
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Self

from langgraph.checkpoint.base import BaseCheckpointSaver

from langgraph_events._event import Event, Halted, Interrupted, Resumed
from langgraph_events._graph import (
    ThreadPausedError,
    UnresumableError,
    named_interrupts,
)
from langgraph_events._internal import make_seed_node
from langgraph_events._reducer import StateRead

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterable, Mapping, Sequence

    from langchain_core.runnables import RunnableConfig
    from langgraph.types import Interrupt, StateSnapshot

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
        assert thread.open_questions == {
            "ask_approval": ApprovalRequested(total=40)
        }
        await thread.answer(Approved())
        assert thread.log.has(ReceiptSent)
    """

    __test__ = False

    _graph: EventGraph
    _config: RunnableConfig
    _context: object
    _active: bool
    _values: dict[str, Any]
    _log: EventLog
    _questions: MappingProxyType[str, Interrupted]
    _interrupt_ids: dict[str, str]
    _refusal: str | None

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
        checkpointer = graph.compiled.checkpointer
        if not isinstance(checkpointer, BaseCheckpointSaver):
            raise ValueError(
                "A TestThread needs a graph with a checkpointer. Build it with "
                "EventGraph(..., checkpointer=InMemorySaver())."
            )
        if thread_id is None:
            thread_id = uuid.uuid4().hex
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
        if await checkpointer.aget_tuple(config) is not None:
            raise ValueError(
                f"The checkpointer already holds the thread {thread_id!r}, and a "
                f"TestThread is a new thread. Pass another thread_id=, or build the "
                f"graph with a new checkpointer."
            )
        await graph.apre_seed(config, _history_update(graph, history))
        thread = object.__new__(cls)
        thread._graph = graph
        thread._config = config
        thread._context = context
        thread._active = False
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
        paused = (
            f"Answer an open question first: thread.answer(event, asked_by=name), "
            f"with a name of {list(self._questions)!r}."
        )
        async with self._run("send()", event, {ThreadPausedError: paused}):
            await self._graph.ainvoke(
                event,
                config=self._config,
                context=self._context,
                deadline=deadline,
                pause_on=pause_on,
                stop_on=stop_on,
            )

    async def answer(
        self,
        event: Event,
        *,
        asked_by: str | None = None,
        deadline: float | None = None,
        pause_on: PauseSignal | None = None,
        stop_on: PauseSignal | None = None,
    ) -> None:
        """Answer an open question with *event*, and run until the thread
        waits again or ends.

        It runs ``EventGraph.aresume()``, and passes *deadline*, *pause_on*
        and *stop_on* to it unchanged. With no *asked_by*, it resumes with
        *event*. Then LangGraph raises ``RuntimeError`` for two or more open
        questions, and the ``on_unresumable`` policy of the graph applies when
        no question is open. Each of these errors gets a note with the next
        step. With *asked_by*, it answers the question of that handler node,
        by its interrupt id. The handlers of the answers run after the last
        open question has its answer. The handler that asked runs again from
        its start.

        Raises ``ValueError`` when *asked_by* is not a key of
        :attr:`open_questions`. Raises ``RuntimeError`` while a run of the
        thread is active.
        """
        _require_event(
            "the value of answer()",
            event,
            "Build an event of the graph, and answer with one event.",
        )
        notes: dict[type[BaseException], str] = {
            UnresumableError: "No question is open. Send the event with thread.send()."
        }
        if asked_by is None and len(self._questions) > 1:
            notes[RuntimeError] = f"Pass asked_by=, one of: {list(self._questions)!r}."
        async with self._run("answer()", event, notes):
            await self._graph.aresume(
                self._answer(event, asked_by),
                config=self._config,
                context=self._context,
                deadline=deadline,
                pause_on=pause_on,
                stop_on=stop_on,
            )

    def _answer(self, event: Event, asked_by: str | None) -> Event | dict[str, Event]:
        """The resume value that gives *event* to the question of *asked_by*."""
        if asked_by is None:
            return event
        if asked_by not in self._interrupt_ids:
            raise ValueError(
                f"answer() got asked_by={asked_by!r}, and no question of that "
                f"handler is open. The open questions are of "
                f"{list(self._questions)!r}. Pass one of these names."
            )
        return {self._interrupt_ids[asked_by]: event}

    @asynccontextmanager
    async def _run(
        self,
        call: str,
        event: Event,
        notes: Mapping[type[BaseException], str],
    ) -> AsyncIterator[None]:
        """Run the body as the one active run of the thread, then read the
        thread.

        When the body raises, its error reaches the caller. The note of
        *notes* for the exact type of the error is added to it. A refusal or
        an error of the read is added to it as a note too.
        """
        if self._refusal is not None:
            raise NotImplementedError(self._refusal)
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
            if type(error) in notes:
                error.add_note(notes[type(error)])
            try:
                await self._read()
            except NotImplementedError as refusal:
                error.add_note(str(refusal))
            except Exception as read_error:
                error.add_note(
                    f"The read of the thread after it failed: {read_error!r}"
                )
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
        snapshot = await self._graph.compiled.aget_state(self._config)
        try:
            questions = _questions(snapshot)
        except NotImplementedError as refusal:
            self._refusal = str(refusal)
            raise
        self._values = copy.deepcopy(snapshot.values)
        self._log = StateRead(self._values).log
        self._interrupt_ids = {name: pending.id for name, pending in questions.items()}
        self._questions = MappingProxyType(
            {name: pending.value for name, pending in questions.items()}
        )

    @property
    def open_questions(self) -> Mapping[str, Interrupted]:
        """Each question that the thread waits on, by the node name of the
        handler that asked, in the order of LangGraph.

        It is a read-only mapping, empty when no question is open. Pass a key
        as ``answer(asked_by=...)``. The node name of a handler is its
        function name, or the ``node_name=`` of ``@on``. The second
        registration of one function gets ``_2``. An inline ``Command`` handler
        has the qualname of its ``Command``.
        """
        return self._questions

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


def _questions(snapshot: StateSnapshot) -> dict[str, Interrupt]:
    """Each open interrupt of *snapshot*, by the node name of its handler.

    Raises ``NotImplementedError`` for a question that is not an
    ``Interrupted``, and for two open questions of one handler node.
    """
    questions: dict[str, Interrupt] = {}
    for name, pending in named_interrupts(snapshot):
        if not isinstance(pending.value, Interrupted):
            raise NotImplementedError(
                f"A handler called langgraph.types.interrupt() with "
                f"{pending.value!r}. A TestThread supports only an Interrupted "
                f"event as a question. Return an Interrupted from the handler, "
                f"or run EventGraph.resume()."
            )
        if name in questions:
            raise NotImplementedError(
                f"The handler {name!r} has two or more open questions, for example "
                f"from two nodes of a LangGraph graph that it runs. A TestThread "
                f"names each question by its handler, so it supports one open "
                f"question for each handler. Run EventGraph.resume() with the "
                f"answers by interrupt id."
            )
        questions[name] = pending
    return questions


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
            f"history[{index}] is {event!r}, a Halted. A halt is terminal. It "
            f"ends the run that gives it, and a MaxRoundsExceeded also ends each "
            f"later run. Start history= from the events before it."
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

    It is the update of the seed node for *history*, with no event left to
    dispatch.
    """
    seeded = make_seed_node(dict(graph.topology.reducers))({"events": history})
    return {**seeded, "events": history, "_pending": []}


def _require_event(what: str, value: object, next_step: str) -> None:
    if not isinstance(value, Event):
        raise TypeError(
            f"{what} must be an Event, got {type(value).__name__}: {value!r}. "
            f"{next_step}"
        )
