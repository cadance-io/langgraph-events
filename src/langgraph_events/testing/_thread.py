"""One thread of an ``EventGraph`` in a test."""

import copy
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, Self

from langgraph.checkpoint.base import BaseCheckpointSaver

from langgraph_events._event import Event, Interrupted
from langgraph_events._internal import make_seed_node
from langgraph_events._reducer import StateRead

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterable, Sequence

    from langchain_core.runnables import RunnableConfig
    from langgraph.types import Interrupt

    from langgraph_events._event_log import EventLog
    from langgraph_events._graph import EventGraph
    from langgraph_events._types import StateDict


class TestThread:
    """A new thread of a graph, for a test of its behaviour.

    Build it with ``await TestThread.start(graph)``. Each ``send()`` and
    ``answer()`` runs the graph on LangGraph, with the checkpointer of the
    graph.

    Example::

        thread = await TestThread.start(graph)
        await thread.send(OrderPlaced(total=40))
        assert thread.open_question == ApprovalRequested(total=40)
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
    _question: Interrupted | None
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
                reducers, and no handler runs for them.
            context: The run context of each run, for a graph with a
                ``context_schema``.
            thread_id: The ``thread_id`` in the config of each handler.
                ``None`` makes a new one.

        Raises ``TypeError`` for an item of *history* that is not an
        ``Event``, and for a context that does not fit the ``context_schema``.
        Raises ``ValueError`` for a graph with no checkpointer, and when the
        checkpointer already holds the thread.
        """
        history = list(history)
        for event in history:
            _require_event(
                "each item of history=",
                event,
                "Put only events of the graph in history=, in the order they happened.",
            )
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

    async def send(self, event: Event) -> None:
        """Send *event*, and run until the thread waits for an answer or ends.

        Raises ``RuntimeError`` while a question is open, or while a run of the
        thread is active.
        """
        _require_event(
            "the value of send()",
            event,
            "Build an event of the graph, and send one event at a time.",
        )
        async with self._run("send()", event):
            if self._question is not None:
                raise RuntimeError(
                    f"send() got {event!r}, but a question is open: "
                    f"{self._question!r}. Call answer() first."
                )
            await self._graph.ainvoke(event, config=self._config, context=self._context)

    async def answer(self, event: Event) -> None:
        """Answer the open question with *event*, and run until the thread
        waits again or ends.

        The handler that asked runs again from its start. Raises
        ``RuntimeError`` when no question is open, or while a run of the thread
        is active.
        """
        _require_event(
            "the value of answer()",
            event,
            "Build an event of the graph, and answer with one event.",
        )
        async with self._run("answer()", event):
            if self._question is None:
                raise RuntimeError(
                    f"answer() got {event!r}, but no question is open. Call send() "
                    f"for a new event."
                )
            await self._graph.aresume(event, config=self._config, context=self._context)

    @asynccontextmanager
    async def _run(self, call: str, event: Event) -> AsyncIterator[None]:
        """Run the body as the one active run of the thread, then read the
        thread.

        When the body raises, its error reaches the caller. A refusal or an
        error of the read is added to it as a note.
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
            question = _one_question(snapshot.interrupts)
        except NotImplementedError as refusal:
            self._refusal = str(refusal)
            raise
        self._values = copy.deepcopy(snapshot.values)
        self._log = StateRead(self._values).log
        self._question = question

    @property
    def open_question(self) -> Interrupted | None:
        """The question that the thread waits on, or ``None``."""
        return self._question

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


def _one_question(interrupts: Sequence[Interrupt]) -> Interrupted | None:
    """The one open question of *interrupts*, or ``None``.

    Raises ``NotImplementedError`` for two or more questions, and for a
    question that is not an ``Interrupted``.
    """
    questions = [i.value for i in interrupts]
    if len(questions) > 1:
        raise NotImplementedError(
            f"{len(questions)} questions are open: {questions!r}. A TestThread "
            f"supports one open question. Build the graph with one of the "
            f"handlers that ask, or run EventGraph.resume() with a mapping of "
            f"interrupt ids to answers."
        )
    if not questions:
        return None
    (question,) = questions
    if not isinstance(question, Interrupted):
        raise NotImplementedError(
            f"A handler called langgraph.types.interrupt() with {question!r}. A "
            f"TestThread supports only an Interrupted event as a question. "
            f"Return an Interrupted from the handler, or run EventGraph.resume()."
        )
    return question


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
