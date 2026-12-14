"""One thread of an ``EventGraph`` in a test."""

import uuid
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Protocol

from langgraph_events._event import Event
from langgraph_events._event_log import EventLog
from langgraph_events.testing._in_process import InProcess, InProcessRun
from langgraph_events.testing._on_langgraph import OnLangGraph, OnLangGraphRun

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from langchain_core.runnables import RunnableConfig

    from langgraph_events._event import Interrupted
    from langgraph_events._graph import EventGraph
    from langgraph_events.testing._state import ThreadState


class _Run(Protocol):
    """One thread, as an engine runs it."""

    @property
    def state(self) -> ThreadState: ...

    async def send(self, event: Event) -> None: ...

    async def answer(self, event: Event) -> None: ...


_DEFAULT_ENGINE = InProcess()


class TestThread:
    """A new thread of *graph*, for a test of its behaviour.

    Example::

        thread = TestThread(graph)
        await thread.send(OrderPlaced(total=40))
        assert thread.open_question == ApprovalRequested(total=40)
        await thread.answer(Approved())
        assert thread.log.has(ReceiptSent)

    Args:
        graph: The handlers, the reducers and the services under test.
        engine: What runs the graph. ``InProcess()`` is a plain loop.
            ``OnLangGraph()`` needs a graph with a checkpointer.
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
        engine: InProcess | OnLangGraph = _DEFAULT_ENGINE,
        history: Iterable[Event] = (),
        context: object = None,
        thread_id: str | None = None,
    ) -> None:
        if not isinstance(engine, InProcess | OnLangGraph):
            raise TypeError(
                f"engine= got {engine!r}. Pass engine=InProcess() or "
                f"engine=OnLangGraph()."
            )
        history = list(history)
        for event in history:
            _require_event("each item of history=", event)
        context = graph.topology.require_context(context)
        if thread_id is None:
            thread_id = uuid.uuid4().hex
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
        self._graph = graph
        self._active = False
        self._run: _Run = (
            InProcessRun(engine, graph, config, context, history)
            if isinstance(engine, InProcess)
            else OnLangGraphRun(graph, config, context, history)
        )

    async def send(self, event: Event) -> None:
        """Send *event*, and run until the thread waits for an answer or ends.

        Raises ``RuntimeError`` while a question is open, or while a run of the
        thread is active.
        """
        _require_event("the value of send()", event)
        with self._one_run("send()", event):
            self._run.state.refuse_send(event)
            await self._run.send(event)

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
            await self._run.answer(event)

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

    @property
    def open_question(self) -> Interrupted | None:
        """The question that the thread waits on, or ``None``.

        Raises ``NotImplementedError`` when two or more questions are open, or
        when the question is not an ``Interrupted``.
        """
        return self._run.state.open_question

    @property
    def log(self) -> EventLog:
        """The events of the thread, with their causes.

        While a question is open, it holds the events of the handlers that
        finished. The question joins the log with its answer.
        """
        values = self._run.state.values
        return EventLog._from_state(values.get("events", []), values.get("causes"))

    @property
    def state(self) -> dict[str, Any]:
        """The value of each reducer and each ``Derived``, by name."""
        return self._graph.topology.select_reducers(True).values(self._run.state.values)


def _require_event(what: str, value: object) -> None:
    if not isinstance(value, Event):
        raise TypeError(
            f"{what} must be an Event, got {type(value).__name__}: {value!r}. Build "
            f"an event of the graph, and send one event at a time."
        )
