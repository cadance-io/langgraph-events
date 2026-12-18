"""User code that calls a raw ``langgraph.types.interrupt()`` is refused.

The library runs the user code of a graph step with a pause state that
refuses each raw call where it is made. Only an ``Interrupted`` that a
handler returns can pause the thread.
"""

import asyncio
import warnings
from contextlib import suppress
from typing import TYPE_CHECKING, Any, TypedDict

import pytest
from conftest import Ended, Started, typed_services
from langchain_core.runnables import (
    RunnableConfig,  # noqa: TC002 - the library reads the factory hints at run time
)
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import NodeInterrupt
from langgraph.graph import StateGraph
from langgraph.types import interrupt

from langgraph_events import (
    Derived,
    EventGraph,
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


_CALLED = "called langgraph.types.interrupt()"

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
        "reducer of a seed event",
        _graph(
            ends,
            reducers=[
                Reducer[Started, str](
                    name="seen", event_type=Started, fn=_asking_seed_reducer_fn
                )
            ],
        ),
        f"A reducer of the seed events {_CALLED}",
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

_REFUSED_CASES = pytest.mark.parametrize(
    ("build", "run", "refusal"),
    [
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
                build,
                run,
                refusal,
                id=f"{label}, {run.__name__.removeprefix('_run_')}",
            )
            for label, build, refusal in _OUTSIDE_THE_BODY
            for run in (_run_sync, _run_async)
        ),
    ],
)


def describe_a_raw_interrupt_in_user_code():
    def when_user_code_calls_it():
        @_REFUSED_CASES
        def it_raises_raw_interrupt_error(build, run, refusal):
            with pytest.raises(RawInterruptError) as caught:
                run(build(), "refused")

            message = str(caught.value)
            assert message.startswith(refusal)
            assert "an invariant, a reducer, a Derived or a service factory" in message
            assert "Return an Interrupted subclass from the handler" in message

        @_REFUSED_CASES
        def it_leaves_no_open_question(build, run, refusal):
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
