"""One thread of an ``EventGraph`` in a test."""

import uuid
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, NoReturn, Self

from langgraph.checkpoint.base import BaseCheckpointSaver

from langgraph_events._event import Event, Interrupted
from langgraph_events._internal import make_seed_node
from langgraph_events._reducer import StateRead

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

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
    _question: Interrupted | None

    def __init__(self, *args: object, **kwargs: object) -> NoReturn:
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
            _require_event("each item of history=", event)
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
        if history:
            await graph.apre_seed(config, _history_update(graph, history))
        thread = object.__new__(cls)
        thread._graph = graph
        thread._config = config
        thread._context = context
        thread._active = False
        await thread._read()
        return thread

    async def send(self, event: Event) -> None:
        """Send *event*, and run until the thread waits for an answer or ends.

        Raises ``RuntimeError`` while a question is open, or while a run of the
        thread is active.
        """
        _require_event("the value of send()", event)
        with self._one_run("send()", event):
            if self._question is not None:
                raise RuntimeError(
                    f"send() got {event!r}, but a question is open: "
                    f"{self._question!r}. Call answer() first."
                )
            try:
                await self._graph.ainvoke(
                    event, config=self._config, context=self._context
                )
            finally:
                await self._read()

    async def answer(self, event: Event) -> None:
        """Answer the open question with *event*, and run until the thread
        waits again or ends.

        The handler that asked runs again from its start. Raises
        ``RuntimeError`` when no question is open, or while a run of the thread
        is active.
        """
        _require_event("the value of answer()", event)
        with self._one_run("answer()", event):
            if self._question is None:
                raise RuntimeError(
                    f"answer() got {event!r}, but no question is open. Call send() "
                    f"for a new event."
                )
            try:
                await self._graph.aresume(
                    event, config=self._config, context=self._context
                )
            finally:
                await self._read()

    @contextmanager
    def _one_run(self, call: str, event: Event) -> Iterator[None]:
        if self._active:
            raise RuntimeError(
                f"{call} got {event!r}, but an earlier send() or answer() of this "
                f"thread still runs. Await it first, or use one TestThread for "
                f"each flow."
            )
        self._active = True
        try:
            yield
        finally:
            self._active = False

    async def _read(self) -> None:
        """Read the thread from LangGraph, and refuse a question that a
        ``TestThread`` cannot answer."""
        snapshot = await self._graph.compiled.aget_state(self._config)
        self._values = snapshot.values
        self._question = _one_question(snapshot.interrupts)

    @property
    def open_question(self) -> Interrupted | None:
        """The question that the thread waits on, or ``None``."""
        return self._question

    @property
    def log(self) -> EventLog:
        """The events of the thread, with their causes.

        While a question is open, it holds the events of the handlers that
        finished. The question joins the log with its answer.
        """
        return StateRead(self._values).log

    @property
    def state(self) -> dict[str, Any]:
        """The value of each reducer and each ``Derived``, by name."""
        return self._graph.topology.select_reducers(True).values(self._values)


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


def _require_event(what: str, value: object) -> None:
    if not isinstance(value, Event):
        raise TypeError(
            f"{what} must be an Event, got {type(value).__name__}: {value!r}. Build "
            f"an event of the graph, and send one event at a time."
        )
