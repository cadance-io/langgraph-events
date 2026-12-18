"""A thread that waits on an interrupt whose value does not read as an ``Interrupted``.

Two kinds of stored data give such a value. A class that LangGraph's default
serde cannot rebuild reads as ``None`` or as a ``dict``. A pause that an
older release stored for a raw ``langgraph.types.interrupt()`` call holds the
raw value. Each reader refuses the thread, and the error names the next step.
"""

import asyncio
import logging
from typing import Any

import pytest
from ag_ui.core import EventType, ResumeEntry, RunAgentInput
from conftest import (
    A_DATACLASS_THAT_CANNOT_BE_REBUILT_READS_AS_A_DICT,
    ApprovalRequested,
    Ended,
    ReviewApproved,
    Started,
    store_raw_pause,
)
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt

from langgraph_events import (
    Abandoned,
    EventGraph,
    Interrupted,
    RawInterruptError,
    UnreadableInterruptError,
    message_reducer,
    on,
)
from langgraph_events.agui import AGUIAdapter


class Noted(ReviewApproved):
    """A seed of a resume."""


@on(Started, node_name="ask")
def ask(event: Started) -> ApprovalRequested:
    return ApprovalRequested(draft=event.data)


@on(Started, node_name="ask")
def ask_raw(event: Started) -> Ended:
    """The code of ``ask`` in an older release, which the library now refuses."""
    answer = interrupt("which one?")
    return Ended(result=type(answer).__name__)


@on(ReviewApproved)
def end(event: ReviewApproved) -> Ended:
    return Ended(result="approved")


def _config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def _raw_paused(thread_id: str, value: object = "which one?") -> EventGraph:
    """A graph whose thread waits on a pause that an older release stored for
    ``interrupt(value)`` in the handler ``ask``."""
    saver = MemorySaver()
    graph = EventGraph([ask, end], checkpointer=saver, reducers=[message_reducer()])
    graph.invoke(Started(data="go"), config=_config(thread_id))
    store_raw_pause(saver, _config(thread_id), value)
    return graph


def _lost_paused(thread_id: str) -> EventGraph:
    """A graph whose thread waits on an ``Interrupted`` of a class that the
    default serde cannot rebuild, because the class is local."""

    class LostRequested(Interrupted):
        note: str = ""

    @on(Started)
    def ask_lost(event: Started) -> LostRequested:
        return LostRequested(note="lost")

    graph = EventGraph(
        [ask_lost], checkpointer=MemorySaver(), reducers=[message_reducer()]
    )
    graph.invoke(Started(data="go"), config=_config(thread_id))
    return graph


_STORED_KINDS = pytest.mark.parametrize(
    "paused",
    [
        pytest.param(_raw_paused, id="stored raw pause"),
        pytest.param(_lost_paused, id="class that cannot be rebuilt"),
    ],
)


def _input(thread_id: str, **overrides: Any) -> RunAgentInput:
    fields: dict[str, Any] = {
        "thread_id": thread_id,
        "run_id": "run-1",
        "state": {},
        "messages": [],
        "tools": [],
        "context": [],
        "forwarded_props": {},
    }
    return RunAgentInput(**{**fields, **overrides})


async def _agui(adapter_call: Any) -> list[Any]:
    return [event async for event in adapter_call]


def _adapter(graph: EventGraph) -> AGUIAdapter:
    return AGUIAdapter(graph=graph, seed_factory=lambda _inp: Started(data="new"))


def describe_get_state():
    def when_the_value_does_not_read_as_an_interrupted():
        @_STORED_KINDS
        def it_raises_unreadable_interrupt_error(paused):
            graph = paused("get-state")

            with pytest.raises(UnreadableInterruptError) as caught:
                graph.get_state(_config("get-state"))

            assert "graph.event_store.abandon(config)" in str(caught.value)

        @_STORED_KINDS
        def it_raises_on_the_async_read(paused):
            graph = paused("aget-state")

            with pytest.raises(UnreadableInterruptError):
                asyncio.run(graph.aget_state(_config("aget-state")))

    def when_the_class_cannot_be_rebuilt():
        def when_langgraph_checkpoint_is_older_than_4_3_0():
            @pytest.mark.skipif(
                A_DATACLASS_THAT_CANNOT_BE_REBUILT_READS_AS_A_DICT,
                reason="langgraph-checkpoint 4.3.0 or newer returns a dict",
            )
            def it_names_none_as_the_type_of_the_value():
                graph = _lost_paused("type-old")

                with pytest.raises(UnreadableInterruptError, match=r"\['NoneType'\]"):
                    graph.get_state(_config("type-old"))

        def when_langgraph_checkpoint_is_4_3_0_or_newer():
            @pytest.mark.skipif(
                not A_DATACLASS_THAT_CANNOT_BE_REBUILT_READS_AS_A_DICT,
                reason="langgraph-checkpoint older than 4.3.0 returns None",
            )
            def it_names_dict_as_the_type_of_the_value():
                graph = _lost_paused("type-new")

                with pytest.raises(UnreadableInterruptError, match=r"\['dict'\]"):
                    graph.get_state(_config("type-new"))


def describe_resume_seeds():
    @_STORED_KINDS
    def it_raises_before_the_run(paused):
        graph = paused("seeds")

        with pytest.raises(UnreadableInterruptError):
            list(
                graph.stream_resume(
                    ReviewApproved(), seeds=[Noted()], config=_config("seeds")
                )
            )

        assert graph.compiled.get_state(_config("seeds")).interrupts != ()


def describe_agui_adapter():
    def describe_connect():
        @_STORED_KINDS
        async def it_sends_run_error(paused):
            graph = paused("connect")

            events = await _agui(_adapter(graph).connect(_input("connect")))

            assert events[-1].type == EventType.RUN_ERROR
            assert events[-1].code == "unreadable_interrupt"

        async def it_sends_no_detail_of_the_thread_to_the_client():
            graph = _raw_paused("client")

            events = await _agui(_adapter(graph).connect(_input("client")))

            assert events[-1].message == (
                "The thread waits on a question that the server cannot read. "
                "The server log names the next step."
            )

        async def it_logs_the_detail_for_the_server(caplog):
            graph = _raw_paused("logged")
            [pending] = graph.compiled.get_state(_config("logged")).interrupts

            with caplog.at_level(logging.WARNING, logger="langgraph_events.agui"):
                await _agui(_adapter(graph).connect(_input("logged")))

            assert "'logged'" in caplog.text
            assert pending.id in caplog.text
            assert "graph.event_store.abandon(config)" in caplog.text

    def describe_stream():
        def when_the_run_sends_a_new_event():
            @_STORED_KINDS
            async def it_sends_run_error(paused):
                graph = paused("new-event")

                events = await _agui(_adapter(graph).stream(_input("new-event")))

                assert events[-1].code == "unreadable_interrupt"

            async def it_refuses_a_pause_on_none():
                graph = _raw_paused("none", value=None)

                events = await _agui(_adapter(graph).stream(_input("none")))

                assert events[-1].code == "unreadable_interrupt"

        def when_the_run_answers_by_interrupt_id():
            @_STORED_KINDS
            async def it_sends_run_error(paused):
                graph = paused("answer")
                [pending] = graph.compiled.get_state(_config("answer")).interrupts
                entry = ResumeEntry(interrupt_id=pending.id, status="cancelled")

                events = await _agui(
                    _adapter(graph).stream(_input("answer", resume=[entry]))
                )

                assert events[-1].code == "unreadable_interrupt"
                assert graph.compiled.get_state(_config("answer")).interrupts != ()


def describe_a_stored_raw_pause():
    def it_is_found_by_discovery():
        graph = _raw_paused("found")

        found = graph.event_store.threads_paused_on(None, thread_ids=["found"])

        assert [c["configurable"]["thread_id"] for c in found] == ["found"]

    def describe_a_resume_by_interrupt_id():
        def when_the_handler_now_returns_an_interrupted():
            def it_gives_the_answer_to_the_returned_question():
                graph = _raw_paused("fixed")
                [pending] = graph.compiled.get_state(_config("fixed")).interrupts

                graph.resume({pending.id: ReviewApproved()}, config=_config("fixed"))

                events = list(graph.get_state(_config("fixed")).events)
                assert events[1:] == [
                    ApprovalRequested(draft="go"),
                    ReviewApproved(),
                    events[3],
                    Ended(result="approved"),
                ]

        def when_the_handler_still_calls_the_raw_interrupt():
            def it_keeps_the_question_open():
                saver = MemorySaver()
                before = EventGraph([ask, end], checkpointer=saver)
                before.invoke(Started(data="go"), config=_config("raw"))
                store_raw_pause(saver, _config("raw"), "which one?")
                graph = EventGraph([ask_raw, end], checkpointer=saver)
                [pending] = graph.compiled.get_state(_config("raw")).interrupts

                with pytest.raises(RawInterruptError):
                    graph.resume({pending.id: ReviewApproved()}, config=_config("raw"))

                snapshot = graph.compiled.get_state(_config("raw"))
                assert [i.value for i in snapshot.interrupts] == ["which one?"]


def describe_the_calls_that_accept_the_thread():
    def describe_abandon():
        @_STORED_KINDS
        def it_frees_the_thread(paused):
            graph = paused("abandon")

            graph.event_store.abandon(_config("abandon"))

            state = graph.get_state(_config("abandon"))
            assert (state.is_interrupted, state.events.latest(Abandoned).discarded) == (
                False,
                "",
            )

    def describe_a_resume_by_interrupt_id():
        def when_the_class_cannot_be_rebuilt():
            def it_answers_the_question():
                graph = _lost_paused("resume")
                [pending] = graph.compiled.get_state(_config("resume")).interrupts

                graph.resume({pending.id: ReviewApproved()}, config=_config("resume"))

                assert graph.compiled.get_state(_config("resume")).interrupts == ()
