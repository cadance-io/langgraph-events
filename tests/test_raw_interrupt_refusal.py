"""A handler that pauses with a raw ``langgraph.types.interrupt()`` is refused."""

import asyncio
from contextlib import suppress
from typing import Any, TypedDict

import pytest
from conftest import Ended, Started
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph
from langgraph.types import interrupt

from langgraph_events import (
    EventGraph,
    HandlerRaised,
    Interrupted,
    RawInterruptError,
    on,
)


class RawAsk(Interrupted):
    note: str = ""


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


def _ask_in_a_helper() -> object:
    return interrupt("from a helper")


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
def an_interrupted_value(event: Started) -> Ended:
    return Ended(result=str(interrupt(RawAsk(note="raw"))))


@on(Started, raises=Exception)
def behind_raises_exception(event: Started) -> Ended:
    return Ended(result=str(interrupt("which one?")))


@on(HandlerRaised)
def note_the_failure(event: HandlerRaised) -> None:
    return None


@on(Started)
def swallows_the_pause(event: Started) -> Ended:
    with suppress(Exception):
        interrupt("which one?")
    return Ended(result="went on")


def _config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def _run_sync(graph: EventGraph, thread_id: str) -> None:
    graph.invoke(Started(), config=_config(thread_id))


def _run_async(graph: EventGraph, thread_id: str) -> None:
    asyncio.run(graph.ainvoke(Started(), config=_config(thread_id)))


_REFUSED_CASES = pytest.mark.parametrize(
    ("handlers", "run"),
    [
        pytest.param((in_the_body,), _run_sync, id="body, invoke"),
        pytest.param((in_the_body,), _run_async, id="body, ainvoke"),
        pytest.param((in_an_async_body,), _run_async, id="async body, ainvoke"),
        pytest.param((in_an_async_body,), _run_sync, id="async body, invoke"),
        pytest.param((in_a_helper,), _run_sync, id="helper function"),
        pytest.param((in_a_subgraph,), _run_sync, id="LangGraph subgraph"),
        pytest.param((an_interrupted_value,), _run_sync, id="Interrupted value"),
        pytest.param(
            (behind_raises_exception, note_the_failure),
            _run_sync,
            id="raises=Exception, invoke",
        ),
        pytest.param(
            (behind_raises_exception, note_the_failure),
            _run_async,
            id="raises=Exception, ainvoke",
        ),
    ],
)


def describe_a_raw_interrupt_in_a_handler():
    def when_the_handler_pauses_on_it():
        @_REFUSED_CASES
        def it_raises_raw_interrupt_error(handlers, run):
            graph = EventGraph(list(handlers), checkpointer=MemorySaver())

            with pytest.raises(RawInterruptError) as caught:
                run(graph, "refused")

            message = str(caught.value)
            assert f"Handler {handlers[0].__name__!r} paused" in message
            assert "a function, a tool or a graph that the handler runs" in message
            assert "Return an Interrupted subclass from the handler" in message

        @_REFUSED_CASES
        def it_leaves_no_open_question(handlers, run):
            graph = EventGraph(list(handlers), checkpointer=MemorySaver())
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

    def when_the_handler_catches_the_exception_itself():
        # The refusal does not see this call. The handler goes on, and the
        # thread opens no question. docs/control-flow.md states this limit.
        def it_opens_no_question():
            graph = EventGraph([swallows_the_pause], checkpointer=MemorySaver())

            log = graph.invoke(Started(), config=_config("swallowed"))

            assert log.latest(Ended) == Ended(result="went on")
            assert graph.compiled.get_state(_config("swallowed")).interrupts == ()
