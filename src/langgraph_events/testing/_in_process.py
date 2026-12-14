"""The engine that runs the nodes of a graph in a plain loop."""

import asyncio
import itertools
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from langchain_core.callbacks import AsyncCallbackManager
from langchain_core.runnables.config import set_config_context
from langgraph._internal._constants import (
    CONFIG_KEY_RUNTIME,
    CONFIG_KEY_SCRATCHPAD,
    CONFIG_KEY_SEND,
    CONFIG_KEY_TASK_ID,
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
    from collections.abc import Callable, Coroutine, Sequence

    from langchain_core.runnables import RunnableConfig
    from langgraph.checkpoint.serde.base import SerializerProtocol

    from langgraph_events._event import Event
    from langgraph_events._graph import EventGraph
    from langgraph_events._types import StateDict

    type _Node = Callable[[StateDict, RunnableConfig], Coroutine[Any, Any, StateDict]]


@dataclass(frozen=True)
class InProcess:
    """Runs the nodes of the graph in a plain loop, and stores no checkpoint.

    With *save_check*, a thread exists only as saved values between two runs, as
    with a checkpointer. Each run starts from freshly loaded values, and saves
    each value that it writes. It uses the serde of the checkpointer of the
    graph, or ``graph.topology.serde()`` for a graph that has none.

    Without it, the thread keeps the live objects. Then a value that the serde
    cannot save raises nothing, the test reads no loaded copy, and a change in
    place of a value stays in the thread.
    """

    save_check: bool = True


@dataclass
class _Step:
    """The nodes that run on one state, and what each one saved.

    A node in neither mapping has not run, or it raised.
    """

    nodes: Sequence[str] = ()
    finished: dict[str, object] = field(default_factory=dict)
    """The saved update of each node that finished."""
    paused: dict[str, object] = field(default_factory=dict)
    """The saved question of each node that waits, with its earlier answers."""


class InProcessRun:
    """One thread that a plain loop runs.

    ``_saved`` and ``_step`` hold the thread. The live channels belong to one
    run, and a step writes them only after each of its nodes finished.
    """

    def __init__(
        self,
        engine: InProcess,
        graph: EventGraph,
        config: RunnableConfig,
        context: object,
        history: Sequence[Event],
    ) -> None:
        if graph.recursion_limit is not None:
            raise ValueError(
                "InProcess() does not count the steps of LangGraph, so it cannot "
                "apply recursion_limit=. Build the graph with no recursion_limit=, "
                "or use OnLangGraph()."
            )
        self._serde = _serde_of(graph) if engine.save_check else None
        self._graph = graph
        self._handlers = {bound.meta.node_name: bound for bound in graph.handlers}
        self._nodes: dict[str, _Node] = {}
        self._seed = make_seed_node(dict(graph.topology.reducers))
        self._route = make_router_node(graph.max_rounds)
        self._dispatch = make_dispatch([bound.meta for bound in graph.handlers])
        self._configurable = config["configurable"]
        self._runtime: Runtime[Any] = Runtime(
            context=cast("Any", context), store=graph.base_store
        )
        self._saved: dict[str, object] = {}
        self._step = _Step()
        if history:
            self._commit(self._load_channels(), history_update(graph, history))
        self.state = self._read()

    async def send(self, event: Event) -> None:
        # A reducer that raised on a finished round raises again, as at the load
        # of the checkpoint.
        if self._step.finished:
            self.state = self._read()
            self.state.refuse_send(event)
        channels = self._load_channels()
        self._commit(channels, {"events": [event], "causes": [None]})
        await self._run(channels)

    async def answer(self, event: Event) -> None:
        # No event stores an answer that a direct interrupt() call receives.
        self._save(event, "answer()")
        await self._run(self._load_channels(), event)

    async def _run(self, channels: Channels, answer: Event | None = None) -> None:
        """Run until a handler waits, or until no handler matches."""
        try:
            if not self._step.nodes:
                self._advance(channels, "__seed__", self._seed(channels.values()))
            while self._step.nodes:
                updates = await self._run_handlers(channels, answer)
                if self._step.paused:
                    break
                self._commit(channels, *updates)
                routed = self._route(channels.values(), {})
                self._advance(channels, "__router__", routed)
        finally:
            self.state = self._read()
        # Refuses two open questions here, at the pause.
        self.state.open_question  # noqa: B018

    def _advance(self, channels: Channels, name: str, update: StateDict) -> None:
        """Finish the step of the library node *name*, and start the handlers
        that its *update* dispatches.

        LangGraph dispatches on a copy that holds the update, before it merges
        the update. So a reducer runs two times.
        """
        self._step.finished[name] = self._save(update, name)
        dispatched = channels.copy()
        dispatched.write(update)
        target = cast("str | list[str]", self._dispatch(dispatched.values()))
        self._commit(channels, update)
        if target != END:
            self._step = _Step([target] if isinstance(target, str) else target)

    async def _run_handlers(
        self, channels: Channels, answer: Event | None
    ) -> list[StateDict]:
        """The update of each handler of the step that finished, in the order of
        the node names. A handler that finished in an earlier run does not run.

        A handler that raises cancels the handlers that still run, and their
        results are dropped. A lone handler runs in no task group. So when it
        returns ``Cancelled`` at a cancel of the run, the run goes on, as on
        LangGraph.
        """
        finished = self._step.finished
        updates = {name: self._load(update) for name, update in finished.items()}

        async def run(name: str) -> None:
            update = await self._run_handler(name, channels, answer)
            if update is not None:
                finished[name] = self._save(update, name)
                updates[name] = update

        names = sorted(name for name in self._step.nodes if name not in finished)
        if len(names) == 1:
            await run(names[0])
        else:
            tasks: dict[str, asyncio.Task[None]] = {}
            error: BaseException | None = None
            try:
                async with asyncio.TaskGroup() as group:
                    for name in names:
                        tasks[name] = group.create_task(run(name))
            except BaseExceptionGroup as raised:
                for name, task in tasks.items():
                    if task.cancelling():
                        finished.pop(name, None)
                error = raised.exceptions[0]
            if error is not None:
                # Outside the except block, so the error keeps its own cause.
                raise error
        return [updates[name] for name in sorted(updates)]

    async def _run_handler(
        self, name: str, channels: Channels, answer: Event | None
    ) -> StateDict | None:
        """The update of the handler, or ``None`` when it waits."""
        paused = self._step.paused
        answers = [*self._load(paused[name])[1], answer] if name in paused else []
        scratchpad = _scratchpad(answers)
        config: RunnableConfig = {
            "configurable": {
                **self._configurable,
                "checkpoint_ns": f"{name}:{uuid.uuid4()}",
                CONFIG_KEY_RUNTIME: self._runtime,
                CONFIG_KEY_SCRATCHPAD: scratchpad,
                CONFIG_KEY_SEND: lambda writes: None,
                # A nested graph raises its interrupt only inside a task.
                CONFIG_KEY_TASK_ID: name,
            },
            # LangChain refuses a custom event that has no parent run.
            "callbacks": AsyncCallbackManager([], parent_run_id=uuid.uuid4()),
        }
        if name not in self._nodes:
            node = self._graph.topology.handler_node(
                self._handlers[name], self._graph.namespaces
            )
            # ``ainvoke`` gives the same result, and reads the signature of
            # the function at each call.
            self._nodes[name] = cast("_Node", node.afunc)
        try:
            with set_config_context(config) as run_context:
                update = await asyncio.create_task(
                    self._nodes[name](channels.values(), config),
                    context=run_context,
                )
        except GraphInterrupt as interrupt:
            question = interrupt.args[0][0]
            # The node itself asks after it read each earlier answer. A nested
            # graph counts its calls on a scratchpad of its own.
            if scratchpad.interrupt_counter() != len(answers) + 1:
                raise NotImplementedError(
                    f"A nested LangGraph graph in the handler {name!r} asked "
                    f"{question.value!r}. InProcess() cannot resume a nested "
                    f"graph. Use OnLangGraph() for this test."
                ) from None
            paused[name] = self._save((question, answers), name)
            return None
        paused.pop(name, None)
        return update

    def _commit(self, channels: Channels, *updates: StateDict) -> None:
        """End the step: merge *updates*, and save each channel that they write."""
        channels.write(*updates)
        values = channels.values()
        written = {name for update in updates for name in update}
        self._saved |= {name: self._save(values[name], name) for name in written}
        self._step = _Step()

    def _load_channels(self) -> Channels:
        return Channels.new(
            self._graph,
            {name: self._load(value) for name, value in self._saved.items()},
        )

    def _read(self) -> ThreadState:
        """The saved channels, with the saved update of each finished node."""
        channels = self._load_channels()
        finished = self._step.finished
        channels.write(*(self._load(finished[name]) for name in sorted(finished)))
        questions = [self._load(saved)[0] for saved in self._step.paused.values()]
        return ThreadState(channels.values(), [q.value for q in questions])

    def _save(self, value: object, source: str) -> object:
        """*value* as the serde saves it, or *value* with no ``save_check``."""
        if self._serde is None:
            return value
        try:
            return self._serde.dumps_typed(value)
        except Exception as error:
            error.add_note(f"InProcess() cannot save a value of {source!r}.")
            raise

    def _load(self, saved: Any) -> Any:  # noqa: ANN401 - the value of any channel
        return saved if self._serde is None else self._serde.loads_typed(saved)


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
