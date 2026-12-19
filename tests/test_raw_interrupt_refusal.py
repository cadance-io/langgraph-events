"""User code that calls a raw ``langgraph.types.interrupt()`` is refused.

The library runs the user code of a graph step, of a ``pause_on=`` or
``stop_on=`` signal and of a field match with a pause state that refuses each
raw call where it is made. Only an ``Interrupted`` that a handler returns can
pause the EventGraph thread.
"""

import asyncio
import warnings
from contextlib import suppress
from typing import TYPE_CHECKING, Any, TypedDict

import pytest
from conftest import Ended, Started, typed_services
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables import (
    RunnableConfig,  # noqa: TC002 - the library reads the factory hints at run time
)
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphInterrupt, NodeInterrupt
from langgraph.graph import StateGraph
from langgraph.types import Interrupt, interrupt

from langgraph_events import (
    Abandoned,
    Derived,
    EventGraph,
    FoldReducer,
    HandlerRaised,
    IntegrationEvent,
    Interrupted,
    Invariant,
    RawInterruptError,
    Reducer,
    Resumed,
    RunScoped,
    on,
)

if TYPE_CHECKING:
    from collections.abc import Callable


class RawAsk(Interrupted):
    note: str = ""


class Answered(IntegrationEvent):
    text: str = ""


class Gate(Invariant):
    pass


class _SubState(TypedDict):
    x: str


def _asking_subgraph() -> Any:
    def node(state: _SubState) -> _SubState:
        return {"x": str(interrupt("from the subgraph"))}

    graph = StateGraph(_SubState)
    graph.add_node("n", node)
    graph.set_entry_point("n")
    return graph.compile()


_SUBGRAPH = _asking_subgraph()


def _own_thread_subgraph() -> Any:
    def node(state: _SubState) -> _SubState:
        return {"x": str(interrupt("from a graph in its own thread"))}

    graph = StateGraph(_SubState)
    graph.add_node("n", node)
    graph.set_entry_point("n")
    return graph.compile(checkpointer=MemorySaver())


_OWN_THREAD_SUBGRAPH = _own_thread_subgraph()


class _AskingSignal:
    def is_set(self) -> bool:
        interrupt("from a signal")
        return False


class _AskingText(str):
    __slots__ = ()

    def __ne__(self, other: object) -> bool:
        interrupt("from a field comparison")
        return str.__ne__(self, other)


class _AskingCallback(BaseCallbackHandler):
    raise_error = True

    def on_chain_start(self, serialized: Any, inputs: Any, **kwargs: Any) -> None:
        if kwargs.get("name") == "ends":
            # The outer start event of the same name runs with no node config.
            with suppress(RuntimeError):
                interrupt("from a callback")


class _AskingToolCallback(BaseCallbackHandler):
    raise_error = True

    def on_tool_start(self, serialized: Any, input_str: str, **kwargs: Any) -> None:
        interrupt("from a tool callback")


class _LoggedToolCallback(BaseCallbackHandler):
    def on_tool_start(self, serialized: Any, input_str: str, **kwargs: Any) -> None:
        interrupt("from a tool callback")


@tool
def _quiet_tool(question: str) -> str:
    """Answer a question."""
    return "answer"


@tool
def _asking_tool(question: str) -> str:
    """Ask the user a question."""
    return str(interrupt(question))


def _ask_in_a_helper() -> object:
    return interrupt("from a helper")


def _asking_predicate(log: object) -> bool:
    interrupt("from an invariant")
    return True


def _asking_reducer_fn(event: Ended) -> list[str]:
    interrupt("from a reducer")
    return [event.result]


def _asking_seed_reducer_fn(event: Started) -> list[str]:
    interrupt("from a reducer of a seed event")
    return [event.data]


def _asking_fold(count: int, event: Ended) -> int:
    interrupt("from a fold")
    return count + 1


def _quiet_fold(count: int, event: Ended) -> int:
    return count + 1


def _asking_merge(left: list[str], right: list[str]) -> list[str]:
    if right:
        interrupt("from a merge")
    return left + right


def _asking_derived_fn(words: list[str]) -> str:
    interrupt("from a Derived")
    return "derived"


class _Model:
    pass


def _asking_factory(config: RunnableConfig) -> _Model:
    interrupt("from a service factory")
    return _Model()


@on(Started)
def in_the_body(event: Started) -> Ended:
    return Ended(result=str(interrupt("which one?")))


@on(Started)
async def in_an_async_body(event: Started) -> Ended:
    return Ended(result=str(interrupt("which one?")))


@on(Started)
def in_a_helper(event: Started) -> Ended:
    return Ended(result=str(_ask_in_a_helper()))


@on(Started)
def in_a_subgraph(event: Started) -> Ended:
    return Ended(result=_SUBGRAPH.invoke({"x": ""})["x"])


@on(Started)
def in_a_tool(event: Started) -> Ended:
    return Ended(result=_asking_tool.invoke({"question": "from a tool"}))


@on(Started)
def in_a_quiet_tool(event: Started) -> Ended:
    return Ended(result=_quiet_tool.invoke({"question": "which one?"}))


@on(Started)
def an_interrupted_value(event: Started) -> Ended:
    return Ended(result=str(interrupt(RawAsk(note="raw"))))


@on(Started)
def raises_node_interrupt(event: Started) -> Ended:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raise NodeInterrupt("which one?")


@on(Started, raises=Exception)
def behind_raises_exception(event: Started) -> Ended:
    return Ended(result=str(interrupt("which one?")))


@on(Started, raises=Exception)
def raises_node_interrupt_behind_raises(event: Started) -> Ended:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raise NodeInterrupt("which one?")


@on(Started, raises=Exception)
def raises_graph_interrupt_behind_raises(event: Started) -> Ended:
    raise GraphInterrupt((Interrupt(value="which one?"),))


@on(Started, data="a")
def on_field_a(event: Started) -> Ended:
    return Ended(result="x")


@on(Started)
def runs_a_graph_in_its_own_thread(event: Started) -> Ended:
    out = _OWN_THREAD_SUBGRAPH.invoke({"x": ""}, _config("own-thread-inner"))
    return Ended(result=",".join(sorted(out)))


@on(HandlerRaised)
def note_the_failure(event: HandlerRaised) -> None:
    return None


@on(Started, invariants={Gate: _asking_predicate})
def behind_an_asking_invariant(event: Started) -> Ended:
    return Ended(result="x")


@on(Started)
def ends(event: Started) -> Ended:
    return Ended(result="x")


@on(Started)
def reads_a_derived(event: Started, derived: str) -> Ended:
    return Ended(result=derived)


@on(Started)
def reads_a_service(event: Started, model: _Model) -> Ended:
    return Ended(result=type(model).__name__)


@on(Started, node_name="ask")
def swallows_then_asks(event: Started) -> RawAsk:
    with suppress(RawInterruptError):
        interrupt("which one?")
    return RawAsk(note="real")


@on(Started, node_name="ask")
def asks(event: Started) -> RawAsk:
    return RawAsk(note="real")


@on(Started, node_name="ask")
def calls_then_asks(event: Started) -> RawAsk:
    interrupt("which one?")
    return RawAsk(note="real")


@on(Started, node_name="ask")
def runs_a_subgraph_then_asks(event: Started, config: RunnableConfig) -> RawAsk:
    _SUBGRAPH.invoke({"x": ""}, config)
    return RawAsk(note="real")


@on(Resumed)
def finish(event: Resumed) -> Ended:
    return Ended(result=f"answered {event.value!r}")


def _graph(*handlers: Any, **kwargs: Any) -> Callable[[], EventGraph]:
    return lambda: EventGraph(list(handlers), checkpointer=MemorySaver(), **kwargs)


def _config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def _run_sync(graph: EventGraph, thread_id: str) -> None:
    graph.invoke(Started(), config=_config(thread_id))


def _run_async(graph: EventGraph, thread_id: str) -> None:
    asyncio.run(graph.ainvoke(Started(), config=_config(thread_id)))


def _run_sync_pause_on(graph: EventGraph, thread_id: str) -> None:
    graph.invoke(Started(), config=_config(thread_id), pause_on=_AskingSignal())


def _run_async_pause_on(graph: EventGraph, thread_id: str) -> None:
    asyncio.run(
        graph.ainvoke(Started(), config=_config(thread_id), pause_on=_AskingSignal())
    )


def _run_async_stop_on(graph: EventGraph, thread_id: str) -> None:
    asyncio.run(
        graph.ainvoke(Started(), config=_config(thread_id), stop_on=_AskingSignal())
    )


def _run_sync_tool_callback(graph: EventGraph, thread_id: str) -> None:
    config = {**_config(thread_id), "callbacks": [_AskingToolCallback()]}
    graph.invoke(Started(), config=config)


def _run_sync_field(graph: EventGraph, thread_id: str) -> None:
    graph.invoke(Started(data=_AskingText("a")), config=_config(thread_id))


def _run_async_field(graph: EventGraph, thread_id: str) -> None:
    asyncio.run(
        graph.ainvoke(Started(data=_AskingText("a")), config=_config(thread_id))
    )


_CALLED = "called langgraph.types.interrupt()"
_SIGNAL = "The is_set() of a pause_on= or stop_on= signal"
_FIELD = "The comparison of an event field with an @on() field matcher"

# What the message tells the user to do. The call goes away. In a handler
# step, the question moves to an Interrupted that the handler returns.
_IN_A_HANDLER = (
    "an invariant, the fn= of a reducer, a Derived, a service factory or a "
    "LangChain callback handler",
    "Remove the call. To ask a question, return an Interrupted subclass from "
    "the handler instead.",
)
_IN_THE_LIBRARY = (
    "Remove the call.",
    "To ask a question, return an Interrupted subclass from a handler.",
)

_OUTSIDE_THE_BODY = [
    (
        "invariant",
        _graph(behind_an_asking_invariant),
        f"Handler 'behind_an_asking_invariant' {_CALLED}",
    ),
    (
        "reducer",
        _graph(
            ends,
            reducers=[
                Reducer[Ended, str](
                    name="words", event_type=Ended, fn=_asking_reducer_fn
                )
            ],
        ),
        f"Handler 'ends' {_CALLED}",
    ),
    (
        "Derived",
        _graph(
            reads_a_derived,
            reducers=[
                Reducer[Ended, str](
                    name="words", event_type=Ended, fn=lambda e: [e.result]
                ),
                Derived(name="derived", fn=_asking_derived_fn),
            ],
        ),
        f"Handler 'reads_a_derived' {_CALLED}",
    ),
    (
        "service factory",
        _graph(
            reads_a_service,
            services=typed_services(
                model=(RunScoped[_Model], RunScoped(_asking_factory))
            ),
        ),
        f"Handler 'reads_a_service' {_CALLED}",
    ),
]

_IN_A_HANDLER_CASES = [
    pytest.param(
        _graph(in_the_body),
        _run_sync,
        f"Handler 'in_the_body' {_CALLED}",
        id="body, invoke",
    ),
    pytest.param(
        _graph(in_the_body),
        _run_async,
        f"Handler 'in_the_body' {_CALLED}",
        id="body, ainvoke",
    ),
    pytest.param(
        _graph(in_an_async_body),
        _run_async,
        f"Handler 'in_an_async_body' {_CALLED}",
        id="async body, ainvoke",
    ),
    pytest.param(
        _graph(in_an_async_body),
        _run_sync,
        f"Handler 'in_an_async_body' {_CALLED}",
        id="async body, invoke",
    ),
    pytest.param(
        _graph(in_a_helper),
        _run_sync,
        f"Handler 'in_a_helper' {_CALLED}",
        id="helper function",
    ),
    pytest.param(
        _graph(in_a_subgraph),
        _run_sync,
        f"Handler 'in_a_subgraph' {_CALLED}",
        id="LangGraph subgraph",
    ),
    pytest.param(
        _graph(in_a_tool),
        _run_sync,
        f"Handler 'in_a_tool' {_CALLED}",
        id="LangChain tool",
    ),
    pytest.param(
        _graph(in_a_quiet_tool),
        _run_sync_tool_callback,
        f"Handler 'in_a_quiet_tool' {_CALLED}",
        id="LangChain callback in the step",
    ),
    pytest.param(
        _graph(an_interrupted_value),
        _run_sync,
        f"Handler 'an_interrupted_value' {_CALLED}",
        id="Interrupted value",
    ),
    pytest.param(
        _graph(raises_node_interrupt),
        _run_sync,
        "Handler 'raises_node_interrupt' raised NodeInterrupt",
        id="NodeInterrupt",
    ),
    pytest.param(
        _graph(behind_raises_exception, note_the_failure),
        _run_sync,
        f"Handler 'behind_raises_exception' {_CALLED}",
        id="raises=Exception, invoke",
    ),
    pytest.param(
        _graph(behind_raises_exception, note_the_failure),
        _run_async,
        f"Handler 'behind_raises_exception' {_CALLED}",
        id="raises=Exception, ainvoke",
    ),
    *(
        pytest.param(
            _graph(raises_node_interrupt_behind_raises, note_the_failure),
            run,
            "Handler 'raises_node_interrupt_behind_raises' raised NodeInterrupt",
            id=f"NodeInterrupt behind raises, {run.__name__.removeprefix('_run_')}",
        )
        for run in (_run_sync, _run_async)
    ),
    *(
        pytest.param(
            _graph(raises_graph_interrupt_behind_raises, note_the_failure),
            run,
            "Handler 'raises_graph_interrupt_behind_raises' raised GraphInterrupt",
            id=f"GraphInterrupt behind raises, {run.__name__.removeprefix('_run_')}",
        )
        for run in (_run_sync, _run_async)
    ),
    *(
        pytest.param(
            build,
            run,
            refusal,
            id=f"{label}, {run.__name__.removeprefix('_run_')}",
        )
        for label, build, refusal in _OUTSIDE_THE_BODY
        for run in (_run_sync, _run_async)
    ),
]

_IN_THE_LIBRARY_CASES = [
    *(
        pytest.param(
            _graph(
                ends,
                reducers=[
                    Reducer[Started, str](
                        name="seen", event_type=Started, fn=_asking_seed_reducer_fn
                    )
                ],
            ),
            run,
            f"The fn= of a reducer of the seed events {_CALLED}",
            id=f"reducer of a seed event, {run.__name__.removeprefix('_run_')}",
        )
        for run in (_run_sync, _run_async)
    ),
    pytest.param(
        _graph(ends), _run_sync_pause_on, f"{_SIGNAL} {_CALLED}", id="pause_on=, sync"
    ),
    pytest.param(
        _graph(ends), _run_async_pause_on, f"{_SIGNAL} {_CALLED}", id="pause_on=, async"
    ),
    pytest.param(
        _graph(ends), _run_async_stop_on, f"{_SIGNAL} {_CALLED}", id="stop_on=, async"
    ),
    pytest.param(
        _graph(on_field_a), _run_sync_field, f"{_FIELD} {_CALLED}", id="field, sync"
    ),
    pytest.param(
        _graph(on_field_a), _run_async_field, f"{_FIELD} {_CALLED}", id="field, async"
    ),
]

_REFUSED_CASES = pytest.mark.parametrize(
    ("build", "run", "refusal", "next_step"),
    [
        *(
            pytest.param(*case.values, _IN_A_HANDLER, id=case.id)
            for case in _IN_A_HANDLER_CASES
        ),
        *(
            pytest.param(*case.values, _IN_THE_LIBRARY, id=case.id)
            for case in _IN_THE_LIBRARY_CASES
        ),
    ],
)


_ASKING_MERGES = pytest.mark.parametrize(
    "reducer",
    [
        pytest.param(
            FoldReducer[int, Ended](
                name="count",
                event_type=Ended,
                default_factory=int,
                fold=_asking_fold,
            ),
            id="fold=",
        ),
        pytest.param(
            Reducer[Ended, str](
                name="words",
                event_type=Ended,
                fn=lambda e: [e.result],
                reducer=_asking_merge,
            ),
            id="reducer=",
        ),
    ],
)


def describe_a_raw_interrupt_in_user_code():
    def when_user_code_calls_it():
        @_REFUSED_CASES
        def it_raises_raw_interrupt_error(build, run, refusal, next_step):
            with pytest.raises(RawInterruptError) as caught:
                run(build(), "refused")

            message = str(caught.value)
            assert message.startswith(refusal)
            for part in next_step:
                assert part in message

        @_REFUSED_CASES
        def it_leaves_no_open_question(build, run, refusal, next_step):
            graph = build()
            with pytest.raises(RawInterruptError):
                run(graph, "no-question")

            snapshot = graph.compiled.get_state(_config("no-question"))

            assert snapshot.interrupts == ()

        def it_raises_again_on_the_next_run():
            graph = EventGraph([in_the_body], checkpointer=MemorySaver())
            with pytest.raises(RawInterruptError):
                _run_sync(graph, "again")

            with pytest.raises(RawInterruptError):
                _run_sync(graph, "again")

    def when_the_handler_catches_the_error_itself():
        # The refused call takes no answer, so the answer goes to the
        # Interrupted that the handler returns.
        def it_gives_the_answer_to_the_returned_question():
            graph = EventGraph([swallows_then_asks, finish], checkpointer=MemorySaver())
            graph.invoke(Started(), config=_config("swallowed"))
            [pending] = graph.compiled.get_state(_config("swallowed")).interrupts

            log = graph.resume(
                {pending.id: Answered(text="yes")}, config=_config("swallowed")
            )

            assert log.latest(Ended) == Ended(result="answered Answered(text='yes')")

    def when_a_paused_handler_now_calls_it_before_its_question():
        @pytest.mark.parametrize(
            "new_code",
            [
                pytest.param(calls_then_asks, id="direct call"),
                pytest.param(
                    runs_a_subgraph_then_asks, id="subgraph given the injected config"
                ),
            ],
        )
        def it_keeps_the_question_open(new_code):
            saver = MemorySaver()
            before = EventGraph([asks, finish], checkpointer=saver)
            before.invoke(Started(), config=_config("new-code"))
            graph = EventGraph([new_code, finish], checkpointer=saver)

            with pytest.raises(RawInterruptError):
                graph.resume(Answered(text="yes"), config=_config("new-code"))

            snapshot = graph.compiled.get_state(_config("new-code"))
            assert [i.value for i in snapshot.interrupts] == [RawAsk(note="real")]

    def when_a_callback_in_the_step_keeps_the_default_raise_error():
        # LangChain catches the error of a callback handler with
        # raise_error = False, logs it, and the handler goes on.
        def it_logs_the_refusal(caplog):
            graph = EventGraph([in_a_quiet_tool], checkpointer=MemorySaver())
            config = {**_config("logged"), "callbacks": [_LoggedToolCallback()]}

            with caplog.at_level("WARNING"):
                graph.invoke(Started(), config=config)

            assert "RawInterruptError" in caplog.text

        def it_runs_the_handler_to_its_end():
            graph = EventGraph([in_a_quiet_tool], checkpointer=MemorySaver())
            config = {**_config("logged"), "callbacks": [_LoggedToolCallback()]}

            log = graph.invoke(Started(), config=config)

            assert log.latest(Ended) == Ended(result="answer")

        def it_leaves_no_open_question():
            graph = EventGraph([in_a_quiet_tool], checkpointer=MemorySaver())
            config = {**_config("logged"), "callbacks": [_LoggedToolCallback()]}

            graph.invoke(Started(), config=config)

            assert graph.compiled.get_state(_config("logged")).interrupts == ()

    def when_a_callback_at_the_node_boundary_calls_it():
        # The on_chain_start() of the handler node runs outside the handler
        # step, so the library does not refuse its call. This is a stated limit.
        def it_stores_a_raw_pause():
            graph = EventGraph([ends], checkpointer=MemorySaver())
            config = {**_config("callback"), "callbacks": [_AskingCallback()]}

            graph.invoke(Started(), config=config)

            snapshot = graph.compiled.get_state(_config("callback"))
            assert [i.value for i in snapshot.interrupts] == ["from a callback"]

    def when_a_channel_merge_calls_it():
        # A fold= or a reducer= merge runs in the channel update of LangGraph,
        # outside each node. This is a stated limit.
        @_ASKING_MERGES
        def it_raises_the_runtime_error_of_langgraph(reducer):
            graph = EventGraph([ends], checkpointer=MemorySaver(), reducers=[reducer])

            with pytest.raises(RuntimeError, match="outside of a runnable context"):
                _run_sync(graph, "merge")

        def when_the_merge_still_calls_it():
            # LangGraph stores the pending writes of the failed step. Each
            # later read of the thread runs the merge on them again.
            @pytest.mark.parametrize(
                "call",
                [
                    pytest.param(lambda g: _run_sync(g, "stuck"), id="next run"),
                    pytest.param(
                        lambda g: g.compiled.get_state(_config("stuck")),
                        id="get_state()",
                    ),
                    pytest.param(
                        lambda g: g.event_store.abandon(_config("stuck")),
                        id="event_store.abandon()",
                    ),
                ],
            )
            @_ASKING_MERGES
            def it_raises_at_each_later_call(reducer, call):
                graph = EventGraph(
                    [ends], checkpointer=MemorySaver(), reducers=[reducer]
                )
                with pytest.raises(RuntimeError):
                    _run_sync(graph, "stuck")

                with pytest.raises(RuntimeError, match="outside of a runnable context"):
                    call(graph)

        def when_the_merge_no_longer_calls_it():
            # The steps of a merge that raises on the events of a finished
            # round: correct it, read the state, abandon, then send the event.
            @pytest.mark.parametrize(
                ("asking", "corrected"),
                [
                    pytest.param(
                        FoldReducer[int, Ended](
                            name="count",
                            event_type=Ended,
                            default_factory=int,
                            fold=_asking_fold,
                        ),
                        FoldReducer[int, Ended](
                            name="count",
                            event_type=Ended,
                            default_factory=int,
                            fold=_quiet_fold,
                        ),
                        id="fold=",
                    ),
                    pytest.param(
                        Reducer[Ended, str](
                            name="words",
                            event_type=Ended,
                            fn=lambda e: [e.result],
                            reducer=_asking_merge,
                        ),
                        Reducer[Ended, str](
                            name="words", event_type=Ended, fn=lambda e: [e.result]
                        ),
                        id="reducer=",
                    ),
                ],
            )
            def it_runs_the_same_thread_again(asking, corrected):
                saver = MemorySaver()
                with pytest.raises(RuntimeError):
                    _run_sync(
                        EventGraph([ends], checkpointer=saver, reducers=[asking]),
                        "corrected",
                    )
                graph = EventGraph([ends], checkpointer=saver, reducers=[corrected])

                graph.compiled.get_state(_config("corrected"))
                graph.event_store.abandon(_config("corrected"), require_interrupt=False)
                log = graph.invoke(Started(), config=_config("corrected"))

                assert [type(event) for event in log] == [
                    Started,
                    Ended,
                    Abandoned,
                    Started,
                    Ended,
                ]

    def when_a_handler_runs_a_graph_in_its_own_thread():
        # The graph has its own checkpointer and its own thread id. It pauses
        # in its own thread, and the library does not see that pause.
        def it_returns_the_langgraph_result_to_the_handler():
            graph = EventGraph(
                [runs_a_graph_in_its_own_thread], checkpointer=MemorySaver()
            )

            log = graph.invoke(Started(), config=_config("own-thread"))

            assert log.latest(Ended) == Ended(result="__interrupt__,x")

        def it_leaves_no_open_question_in_the_event_graph_thread():
            graph = EventGraph(
                [runs_a_graph_in_its_own_thread], checkpointer=MemorySaver()
            )

            graph.invoke(Started(), config=_config("own-thread"))

            snapshot = graph.compiled.get_state(_config("own-thread"))
            assert snapshot.interrupts == ()
