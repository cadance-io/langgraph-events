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
        self._config = config
        self._context = context
        self._unsaved_history = history_update(graph, history) if history else None
        start = Channels.new(graph)
        if self._unsaved_history:
            start.write(self._unsaved_history)
        self.state = ThreadState(start.values())

    async def send(self, event: Event) -> None:
        if self._unsaved_history:
            await self._graph.apre_seed(self._config, self._unsaved_history)
            self._unsaved_history = None
        await self._finish(
            self._graph.ainvoke(event, config=self._config, context=self._context)
        )

    async def answer(self, event: Event) -> None:
        await self._finish(
            self._graph.aresume(event, config=self._config, context=self._context)
        )

    async def _finish(self, run: Awaitable[EventLog]) -> None:
        try:
            await run
        finally:
            snapshot = await self._graph.compiled.aget_state(self._config)
            self.state = ThreadState(
                snapshot.values, [i.value for i in snapshot.interrupts]
            )
