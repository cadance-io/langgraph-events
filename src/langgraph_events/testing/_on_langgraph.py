"""The engine that runs the graph as it was built."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from langgraph.checkpoint.base import BaseCheckpointSaver

from langgraph_events.testing._state import Channels, ThreadState, history_update

if TYPE_CHECKING:
    from collections.abc import Awaitable, Sequence

    from langchain_core.runnables import RunnableConfig

    from langgraph_events._event import Event
    from langgraph_events._event_log import EventLog
    from langgraph_events._graph import EventGraph


@dataclass(frozen=True)
class OnLangGraph:
    """Runs the graph as it was built, with its own checkpointer."""


class OnLangGraphRun:
    """One thread that LangGraph runs."""

    def __init__(
        self,
        graph: EventGraph,
        config: RunnableConfig,
        context: object,
        history: Sequence[Event],
    ) -> None:
        if not isinstance(graph._checkpointer, BaseCheckpointSaver):
            raise ValueError(
                "OnLangGraph() needs a graph with a checkpointer. Build it with "
                "EventGraph(..., checkpointer=InMemorySaver()), or use InProcess()."
            )
        self._graph = graph
        self._checkpointer = graph._checkpointer
        self._is_new = True
        self._config = config
        self._context = context
        self._unsaved_history = history_update(graph, history) if history else None
        start = Channels.new(graph, {})
        if self._unsaved_history:
            start.write(self._unsaved_history)
        serde = self._checkpointer.serde
        self.state = ThreadState(serde.loads_typed(serde.dumps_typed(start.values())))

    async def send(self, event: Event) -> None:
        if self._is_new:
            await self._refuse_stored_thread()
            self._is_new = False
        if self._unsaved_history:
            await self._graph.compiled.aupdate_state(
                self._config, self._unsaved_history, as_node="__seed__"
            )
            self._unsaved_history = None
        await self._finish(
            self._graph.ainvoke(event, config=self._config, context=self._context)
        )

    async def answer(self, event: Event) -> None:
        await self._finish(
            self._graph.aresume(event, config=self._config, context=self._context)
        )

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
            self.state = ThreadState(
                snapshot.values, [i.value for i in snapshot.interrupts]
            )
