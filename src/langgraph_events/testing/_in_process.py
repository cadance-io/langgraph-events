"""The engine that runs the nodes of a graph in a plain loop."""

import asyncio
import itertools
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from langgraph._internal._constants import (
    CONFIG_KEY_RUNTIME,
    CONFIG_KEY_SCRATCHPAD,
    CONFIG_KEY_SEND,
)
from langgraph._internal._scratchpad import PregelScratchpad
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphInterrupt
from langgraph.graph import END
from langgraph.runtime import Runtime

from langgraph_events._internal import (
    make_dispatch,
    make_router_node,
    make_seed_node,
)
from langgraph_events.testing._state import Channels, ThreadState, history_update

if TYPE_CHECKING:
    from collections.abc import Sequence

    from langchain_core.runnables import RunnableConfig
    from langgraph.checkpoint.serde.base import SerializerProtocol

    from langgraph_events._event import Event
    from langgraph_events._graph import EventGraph
    from langgraph_events._types import StateDict


@dataclass(frozen=True)
class InProcess:
    """Runs the nodes of the graph in a plain loop, and stores no checkpoint.

    With *save_check*, each value that a checkpointer stores is saved and
    loaded in memory. The check uses the serde of the checkpointer of the
    graph, or ``graph.topology.serde()`` for a graph that has none.
    """

    save_check: bool = True


@dataclass
class _Pause:
    """A handler that waits: its question, and the answers it already got."""

    question: object
    answers: list[Event]


@dataclass
class _Round:
    """The handlers that one dispatch started, and how far each one is.

    A handler in neither mapping has not run, or it raised.
    """

    handlers: Sequence[str] = ()
    finished: dict[str, StateDict] = field(default_factory=dict)
    paused: dict[str, _Pause] = field(default_factory=dict)

    @property
    def unfinished(self) -> list[str]:
        return [name for name in self.handlers if name not in self.finished]

    @property
    def updates(self) -> list[StateDict]:
        """The update of each finished handler, in the order that LangGraph
        merges them."""
        return [self.finished[name] for name in sorted(self.finished)]


class InProcessRun:
    """One thread that a plain loop runs."""

    def __init__(
        self,
        engine: InProcess,
        graph: EventGraph,
        config: RunnableConfig,
        context: object,
        history: Sequence[Event],
    ) -> None:
        if graph._recursion_limit is not None:
            raise ValueError(
                "InProcess() does not count the steps of LangGraph, so it cannot "
                "apply recursion_limit=. Build the graph with no recursion_limit=, "
                "or use OnLangGraph()."
            )
        self._serde = _serde_of(graph) if engine.save_check else None
        self._nodes = graph.compiled.nodes
        self._seed = make_seed_node(dict(graph.topology.reducers))
        self._route = make_router_node(graph._max_rounds)
        self._dispatch = make_dispatch([bound.meta for bound in graph._handlers])
        self._configurable = config["configurable"]
        self._runtime: Runtime[Any] = Runtime(
            context=cast("Any", context), store=graph._base_store
        )
        self._round = _Round()
        self._channels = Channels.new(graph)
        if history:
            self._write(history_update(graph, history))
            self._channels = self._channels.map(self._saved)

    @property
    def state(self) -> ThreadState:
        channels = self._channels.copy()
        channels.write(*self._round.updates)
        questions = [pause.question for pause in self._round.paused.values()]
        return ThreadState(channels.values(), questions)

    async def send(self, event: Event) -> None:
        self._round = _Round()
        self._write({"events": [event], "causes": [None]})
        self._write(self._seed(self._channels.values()))
        self._round = self._next_round()
        await self._run_rounds()

    async def answer(self, event: Event) -> None:
        await self._run_rounds(event)

    async def _run_rounds(self, answer: Event | None = None) -> None:
        """Run until a handler waits, or until no handler matches.

        The run works on the values of the handlers, as LangGraph does. Only
        its end replaces them with the loaded copies.
        """
        try:
            while self._round.handlers:
                await self._run_handlers(answer)
                answer = None
                if self._round.paused:
                    break
                self._channels.write(*self._round.updates)
                self._round.finished.clear()
                self._write(self._route(self._channels.values(), {}))
                self._round = self._next_round()
        finally:
            self._channels = self._channels.map(self._saved)
            self._round.finished = {
                name: self._saved_update(update)
                for name, update in self._round.finished.items()
            }
        # Refuses two open questions here, at the pause.
        self.state.open_question  # noqa: B018

    def _next_round(self) -> _Round:
        target = cast("str | list[str]", self._dispatch(self._channels.values()))
        if target == END:
            return _Round()
        return _Round([target] if isinstance(target, str) else target)

    async def _run_handlers(self, answer: Event | None) -> None:
        """Run each unfinished handler of the round on one state.

        A handler that raises cancels the handlers that still run, and their
        results are dropped. A lone handler runs in the task of the caller, as
        on LangGraph, so a cancel of the run reaches it directly.
        """
        names = self._round.unfinished
        if len(names) == 1:
            await self._run_handler(names[0], answer)
            return
        tasks: dict[str, asyncio.Task[None]] = {}
        try:
            async with asyncio.TaskGroup() as group:
                for name in names:
                    tasks[name] = group.create_task(self._run_handler(name, answer))
        except BaseExceptionGroup as raised:
            failure = raised.exceptions[0]
        else:
            return
        for name, task in tasks.items():
            if task.cancelling():
                self._round.finished.pop(name, None)
        raise failure

    async def _run_handler(self, name: str, answer: Event | None) -> None:
        pause = self._round.paused.get(name)
        answers = [] if pause is None or answer is None else [*pause.answers, answer]
        try:
            update = await self._run_node(name, answers)
        except GraphInterrupt as interrupt:
            (pending,) = interrupt.args[0]
            self._round.paused[name] = _Pause(
                self._saved(pending.value), self._saved(answers)
            )
        else:
            self._saved_update(update)
            self._round.finished[name] = update
            self._round.paused.pop(name, None)

    async def _run_node(self, name: str, answers: Sequence[Event] = ()) -> StateDict:
        config: RunnableConfig = {
            "configurable": {
                **self._configurable,
                "checkpoint_ns": f"{name}:{uuid.uuid4()}",
                CONFIG_KEY_RUNTIME: self._runtime,
                CONFIG_KEY_SCRATCHPAD: _scratchpad(answers),
                CONFIG_KEY_SEND: lambda writes: None,
            }
        }
        return await self._nodes[name].bound.ainvoke(self._channels.values(), config)

    def _write(self, update: StateDict) -> None:
        self._saved_update(update)
        self._channels.write(update)

    def _saved_update(self, update: StateDict) -> StateDict:
        return {name: self._saved(value) for name, value in update.items()}

    def _saved(self, value: Any) -> Any:  # noqa: ANN401 - the value of any channel
        """*value*, saved and loaded when the engine has ``save_check``."""
        if self._serde is None:
            return value
        return self._serde.loads_typed(self._serde.dumps_typed(value))


def _serde_of(graph: EventGraph) -> SerializerProtocol:
    if isinstance(graph._checkpointer, BaseCheckpointSaver):
        return graph._checkpointer.serde
    return graph.topology.serde()


def _scratchpad(answers: Sequence[Event]) -> PregelScratchpad:
    """What ``langgraph.types.interrupt()`` reads: the answers of the earlier
    calls in this node. The call after the last answer raises."""
    return PregelScratchpad(
        step=0,
        stop=0,
        call_counter=itertools.count().__next__,
        interrupt_counter=itertools.count().__next__,
        get_null_resume=lambda consume: None,
        resume=list(answers),
        subgraph_counter=itertools.count().__next__,
    )
