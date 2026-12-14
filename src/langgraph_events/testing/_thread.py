"""One thread of an ``EventGraph`` in a test."""

import uuid
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from langgraph.channels.base import BaseChannel
from langgraph.checkpoint.base import BaseCheckpointSaver

from langgraph_events._causes import pad_causes
from langgraph_events._event import Event, Interrupted
from langgraph_events._event_log import EventLog
from langgraph_events._internal import make_seed_node

if TYPE_CHECKING:
    from collections.abc import Awaitable, Iterable, Iterator, Sequence

    from langchain_core.runnables import RunnableConfig

    from langgraph_events._graph import EventGraph
    from langgraph_events._types import StateDict


class TestThread:
    """A new thread of *graph*, for a test of its behaviour.

    Each ``send()`` and ``answer()`` runs the graph on LangGraph, with the
    checkpointer of the graph.

    Example::

        thread = TestThread(graph)
        await thread.send(OrderPlaced(total=40))
        assert thread.open_question == ApprovalRequested(total=40)
        await thread.answer(Approved())
        assert thread.log.has(ReceiptSent)

    Args:
        graph: The handlers, the reducers and the services under test. It
            needs a checkpointer.
        history: Events that already happened. They fill the log and the
            reducers, and no handler runs for them.
        context: The run context of each run, for a graph with a
            ``context_schema``.
        thread_id: The ``thread_id`` in the config of each handler. ``None``
            makes a new one.
    """

    __test__ = False

    def __init__(
        self,
        graph: EventGraph,
        *,
        history: Iterable[Event] = (),
        context: object = None,
        thread_id: str | None = None,
    ) -> None:
        history = list(history)
        for event in history:
            _require_event("each item of history=", event)
        context = graph.topology.require_context(context)
        if not isinstance(graph._checkpointer, BaseCheckpointSaver):
            raise ValueError(
                "A TestThread needs a graph with a checkpointer. Build it with "
                "EventGraph(..., checkpointer=InMemorySaver())."
            )
        if thread_id is None:
            thread_id = uuid.uuid4().hex
        self._graph = graph
        self._checkpointer = graph._checkpointer
        self._config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
        self._context = context
        self._active = False
        self._is_new = True
        self._unsaved_history = _history_update(graph, history) if history else None
        serde = self._checkpointer.serde
        self._values = serde.loads_typed(
            serde.dumps_typed(_channel_values(graph, self._unsaved_history))
        )
        self._questions: Sequence[object] = ()

    async def send(self, event: Event) -> None:
        """Send *event*, and run until the thread waits for an answer or ends.

        Raises ``RuntimeError`` while a question is open, or while a run of the
        thread is active.
        """
        _require_event("the value of send()", event)
        with self._one_run("send()", event):
            if self.open_question is not None:
                raise RuntimeError(
                    f"send() got {event!r}, but a question is open: "
                    f"{self.open_question!r}. Call answer() first."
                )
            if self._is_new:
                await self._refuse_stored_thread()
                self._is_new = False
            if self._unsaved_history:
                await self._graph.apre_seed(self._config, self._unsaved_history)
                self._unsaved_history = None
            await self._finish(
                self._graph.ainvoke(event, config=self._config, context=self._context)
            )

    async def answer(self, event: Event) -> None:
        """Answer the open question with *event*, and run until the thread
        waits again or ends.

        The handler that asked runs again from its start. Raises
        ``RuntimeError`` when no question is open, or while a run of the thread
        is active.
        """
        _require_event("the value of answer()", event)
        with self._one_run("answer()", event):
            if self.open_question is None:
                raise RuntimeError(
                    f"answer() got {event!r}, but no question is open. Call send() "
                    f"for a new event."
                )
            await self._finish(
                self._graph.aresume(event, config=self._config, context=self._context)
            )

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

    async def _refuse_stored_thread(self) -> None:
        if await self._checkpointer.aget_tuple(self._config) is not None:
            thread_id = self._config["configurable"]["thread_id"]
            raise ValueError(
                f"The checkpointer already holds the thread {thread_id!r}, and a "
                f"TestThread is a new thread. Pass another thread_id=, or build the "
                f"graph with a new checkpointer."
            )

    async def _finish(self, run: Awaitable[EventLog]) -> None:
        try:
            await run
        finally:
            snapshot = await self._graph.compiled.aget_state(self._config)
            self._values = snapshot.values
            self._questions = [i.value for i in snapshot.interrupts]

    @property
    def open_question(self) -> Interrupted | None:
        """The question that the thread waits on, or ``None``.

        Raises ``NotImplementedError`` when two or more questions are open, or
        when the question is not an ``Interrupted``.
        """
        if not self._questions:
            return None
        if len(self._questions) > 1:
            raise NotImplementedError(
                f"{len(self._questions)} questions are open: "
                f"{list(self._questions)!r}. A TestThread supports one open "
                f"question. Build the graph with one of the handlers that ask, or "
                f"run EventGraph.resume() with a mapping of interrupt ids to answers."
            )
        (question,) = self._questions
        if not isinstance(question, Interrupted):
            raise NotImplementedError(
                f"A handler called langgraph.types.interrupt() with {question!r}. A "
                f"TestThread supports only an Interrupted event as a question. "
                f"Return an Interrupted from the handler, or run "
                f"EventGraph.resume()."
            )
        return question

    @property
    def log(self) -> EventLog:
        """The events of the thread, with their causes.

        While a question is open, it holds the events of the handlers that
        finished. The question joins the log with its answer.
        """
        return EventLog._from_state(
            self._values.get("events", []), self._values.get("causes")
        )

    @property
    def state(self) -> dict[str, Any]:
        """The value of each reducer and each ``Derived``, by name."""
        return self._graph.topology.select_reducers(True).values(self._values)


def _history_update(graph: EventGraph, history: Sequence[Event]) -> StateDict:
    """The channel update after which *history* has happened.

    It is the update of the seed node for *history*, with no event left to
    dispatch.
    """
    seeded = make_seed_node(dict(graph.topology.reducers))({"events": history})
    return pad_causes({**seeded, "events": history, "_pending": []}, None)


def _channel_values(graph: EventGraph, update: StateDict | None) -> StateDict:
    """The values of new state channels of *graph* after *update*."""
    # A channel of the compiled graph holds no value. LangGraph builds each
    # channel of a run from a checkpoint, which sets the initial fold state.
    channels = {
        name: c.from_checkpoint(c.checkpoint())
        for name, c in graph.compiled.channels.items()
        if isinstance(c, BaseChannel)
    }
    for name, value in (update or {}).items():
        channels[name].update([value])
    return {name: c.get() for name, c in channels.items() if c.is_available()}


def _require_event(what: str, value: object) -> None:
    if not isinstance(value, Event):
        raise TypeError(
            f"{what} must be an Event, got {type(value).__name__}: {value!r}. Build "
            f"an event of the graph, and send one event at a time."
        )
