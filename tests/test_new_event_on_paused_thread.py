"""A new event on a thread that waits for an answer to an ``Interrupted``."""

import asyncio
import time
import typing

import pytest
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt as lg_interrupt

from langgraph_events import (
    Dismissed,
    EventGraph,
    IntegrationEvent,
    Interrupted,
    Reducer,
    RunPaused,
    ThreadPausedError,
    UnresumableError,
    on,
)
from langgraph_events.testing import apre_seed, pre_seed


class OrderPlaced(IntegrationEvent):
    order_id: str


class StockReserved(IntegrationEvent):
    order_id: str


class AddressRequested(Interrupted):
    order_id: str


class GiftNoteRequested(Interrupted):
    order_id: str


class AddressGiven(IntegrationEvent):
    street: str


class NoteAdded(IntegrationEvent):
    text: str


class NoteStored(IntegrationEvent):
    text: str


@on(OrderPlaced)
def ask_address(event: OrderPlaced) -> AddressRequested:
    return AddressRequested(order_id=event.order_id)


@on(OrderPlaced)
def ask_gift_note(event: OrderPlaced) -> GiftNoteRequested:
    return GiftNoteRequested(order_id=event.order_id)


@on(OrderPlaced)
def ask_raw(event: OrderPlaced) -> None:
    lg_interrupt("which address?")


@on(OrderPlaced)
def reserve_stock(event: OrderPlaced) -> StockReserved:
    return StockReserved(order_id=event.order_id)


@on(OrderPlaced)
def reserve_stock_fails(event: OrderPlaced) -> StockReserved:
    raise RuntimeError("no stock service")


@on(OrderPlaced)
async def reserve_stock_waits(event: OrderPlaced) -> StockReserved:
    await asyncio.sleep(60)
    return StockReserved(order_id=event.order_id)


@on(NoteAdded)
def store_note(event: NoteAdded) -> NoteStored:
    return NoteStored(text=event.text)


_CONFIG: typing.Any = {"configurable": {"thread_id": "order-1"}}
_PLACED = OrderPlaced(order_id="A1")
_NOTE = NoteAdded(text="ring twice")


async def _drain(stream: typing.AsyncIterator[typing.Any]) -> None:
    async for _ in stream:
        pass


_RUN_A_NEW_EVENT = pytest.mark.parametrize(
    "run",
    [
        lambda graph: graph.invoke(_NOTE, config=_CONFIG),
        lambda graph: asyncio.run(graph.ainvoke(_NOTE, config=_CONFIG)),
        lambda graph: list(graph.stream_events(_NOTE, config=_CONFIG)),
        lambda graph: asyncio.run(_drain(graph.astream_events(_NOTE, config=_CONFIG))),
        lambda graph: asyncio.run(
            _drain(
                graph.astream_events(
                    _NOTE,
                    config=_CONFIG,
                    include_reducers=True,
                    include_llm_tokens=True,
                )
            )
        ),
    ],
    ids=["invoke", "ainvoke", "stream_events", "astream_events", "astream_events_v2"],
)


def _graph(*handlers: typing.Any) -> EventGraph:
    return EventGraph([*handlers, store_note], checkpointer=InMemorySaver())


def _paused(*handlers: typing.Any) -> EventGraph:
    graph = _graph(*handlers)
    graph.invoke(_PLACED, config=_CONFIG)
    return graph


def _names(graph: EventGraph) -> list[str]:
    return [type(event).__name__ for event in graph.get_state(_CONFIG).events]


def describe_new_event():
    def when_the_config_names_no_thread():
        @pytest.mark.parametrize("configurable", [{}, None])
        def it_keeps_the_error_of_langgraph(configurable):
            config: typing.Any = {"configurable": configurable}
            with pytest.raises(ValueError, match="Checkpointer requires"):
                _graph().invoke(_NOTE, config=config)

    def when_the_graph_stores_no_thread():
        @pytest.mark.parametrize("checkpointer", [None, False])
        def it_runs_the_event(checkpointer):
            graph = EventGraph([store_note], checkpointer=checkpointer)
            log = graph.invoke(_NOTE, config=_CONFIG)
            assert log.latest(NoteStored) == NoteStored(text="ring twice")

    def when_the_thread_waits_for_an_answer():
        @_RUN_A_NEW_EVENT
        def it_refuses_and_keeps_the_question_and_the_finished_result(run):
            graph = _paused(ask_address, reserve_stock)
            with pytest.raises(ThreadPausedError):
                run(graph)
            state = graph.get_state(_CONFIG)
            assert _names(graph) == ["OrderPlaced", "StockReserved"]
            assert state.interrupted == AddressRequested(order_id="A1")

        @pytest.mark.parametrize(
            "handlers",
            [[ask_address], [ask_address, ask_gift_note]],
            ids=["one", "two"],
        )
        def it_names_the_thread_and_the_id_of_each_open_question(handlers):
            graph = _paused(*handlers)
            with pytest.raises(ThreadPausedError) as excinfo:
                graph.invoke(_NOTE, config=_CONFIG)
            message = str(excinfo.value)
            assert "'order-1'" in message
            assert "resume({id: answer})" in message
            interrupts = graph.compiled.get_state(_CONFIG).interrupts
            assert len(interrupts) == len(handlers)
            for pending in interrupts:
                assert f"{type(pending.value).__name__} (id {pending.id!r})" in message

        def it_refuses_on_a_raw_interrupt_call():
            graph = _paused(ask_raw)
            with pytest.raises(ThreadPausedError):
                graph.invoke(_NOTE, config=_CONFIG)

        def when_the_call_inherits_the_thread_from_a_surrounding_run():
            @pytest.mark.parametrize(
                "config",
                [None, {"configurable": {}}, {"configurable": {"other": 1}}],
                ids=["no_config", "empty_configurable", "other_key"],
            )
            def it_refuses(config):
                graph = _paused(ask_address)
                surrounding = RunnableLambda(
                    lambda _: graph.invoke(_NOTE, config=config)
                )
                with pytest.raises(ThreadPausedError):
                    surrounding.invoke(None, config=_CONFIG)

        def when_a_surrounding_run_names_a_checkpoint_of_another_thread():
            @pytest.mark.parametrize("key", ["checkpoint_id", "checkpoint_ns"])
            def it_refuses(key):
                graph = _paused(ask_address)
                surrounding = RunnableLambda(
                    lambda _: graph.invoke(_NOTE, config=_CONFIG)
                )
                other: typing.Any = {"configurable": {"thread_id": "order-2", key: "x"}}
                with pytest.raises(ThreadPausedError):
                    surrounding.invoke(None, config=other)

        def when_the_run_call_is_bad():
            def it_reports_the_bad_call():
                graph = _paused(ask_address)
                with pytest.raises(TypeError, match="contxt"):
                    graph.invoke(_NOTE, config=_CONFIG, contxt=1)

        def when_the_question_is_then_closed():
            @pytest.mark.parametrize(
                "settle",
                [
                    lambda graph: graph.resume(
                        AddressGiven(street="Elm"), config=_CONFIG
                    ),
                    lambda graph: graph.resume(
                        Dismissed(interrupted=graph.get_state(_CONFIG).interrupted),
                        config=_CONFIG,
                    ),
                    lambda graph: graph.event_store.abandon(_CONFIG),
                ],
                ids=["answered", "dismissed", "abandoned"],
            )
            def it_runs_the_event_and_keeps_the_finished_result(settle):
                graph = _paused(ask_address, reserve_stock)
                settle(graph)
                graph.invoke(_NOTE, config=_CONFIG)
                names = _names(graph)
                assert "StockReserved" in names
                assert names[-2:] == ["NoteAdded", "NoteStored"]

    def when_the_config_names_a_checkpoint():
        def it_starts_from_that_checkpoint_also_after_the_answer():
            graph = _paused(ask_address)
            paused: typing.Any = graph.compiled.get_state(_CONFIG).config
            graph.resume(AddressGiven(street="Elm"), config=_CONFIG)
            graph.invoke(_NOTE, config=paused)
            assert _names(graph) == ["OrderPlaced", "NoteAdded", "NoteStored"]

    def when_the_last_run_left_no_question():
        def it_runs_after_a_failed_handler():
            graph = _graph(reserve_stock_fails)
            with pytest.raises(RuntimeError, match="no stock service"):
                graph.invoke(_PLACED, config=_CONFIG)
            graph.invoke(_NOTE, config=_CONFIG)
            assert _names(graph)[-1] == "NoteStored"

        async def it_runs_after_a_cancel():
            graph = _graph(reserve_stock_waits)
            run = asyncio.create_task(graph.ainvoke(_PLACED, config=_CONFIG))
            await asyncio.sleep(0.05)
            run.cancel()
            await asyncio.wait({run})
            await graph.ainvoke(_NOTE, config=_CONFIG)
            assert _names(graph)[-1] == "NoteStored"

        def it_runs_after_a_deadline():
            graph = _graph(reserve_stock)
            log = graph.invoke(_PLACED, config=_CONFIG, deadline=time.monotonic())
            assert log.latest(RunPaused) is not None
            graph.invoke(_NOTE, config=_CONFIG)
            assert _names(graph)[-1] == "NoteStored"

    def when_a_reducer_raised_on_the_events_of_the_last_round():
        def it_raises_again_and_keeps_the_events_for_a_corrected_reducer():
            saver = InMemorySaver()

            def graph_with(merge: typing.Any) -> EventGraph:
                names = Reducer[StockReserved, str](
                    name="names",
                    event_type=StockReserved,
                    fn=lambda event: [event.order_id],
                    reducer=merge,
                )
                return EventGraph(
                    [reserve_stock, store_note], reducers=[names], checkpointer=saver
                )

            def refuse(left: list[str], right: list[str]) -> list[str]:
                if right:
                    raise ValueError("no merge")
                return left

            graph = graph_with(refuse)
            for event in (_PLACED, _NOTE):
                with pytest.raises(ValueError, match="no merge"):
                    graph.invoke(event, config=_CONFIG)

            graph = graph_with(lambda left, right: left + right)
            graph.event_store.abandon(_CONFIG, require_interrupt=False)
            graph.invoke(_NOTE, config=_CONFIG)
            assert _names(graph)[:2] == ["OrderPlaced", "StockReserved"]
            assert _names(graph)[-2:] == ["NoteAdded", "NoteStored"]

    def when_the_graph_no_longer_has_the_paused_handler():
        def it_runs_the_event():
            saver = InMemorySaver()
            EventGraph([ask_address], checkpointer=saver).invoke(
                _PLACED, config=_CONFIG
            )
            graph = EventGraph([store_note], checkpointer=saver)
            graph.invoke(_NOTE, config=_CONFIG)
            assert _names(graph) == ["OrderPlaced", "NoteAdded", "NoteStored"]


def describe_stream_resume():
    def with_seeds():
        def when_the_config_names_no_root_thread():
            @pytest.mark.parametrize(
                "resume",
                [
                    lambda graph, config: list(
                        graph.stream_resume(
                            AddressGiven(street="Elm"), seeds=[_NOTE], config=config
                        )
                    ),
                    lambda graph, config: asyncio.run(
                        _drain(
                            graph.astream_resume(
                                AddressGiven(street="Elm"), seeds=[_NOTE], config=config
                            )
                        )
                    ),
                ],
                ids=["stream_resume", "astream_resume"],
            )
            @pytest.mark.parametrize(
                ("configurable", "error", "match"),
                [
                    ({}, KeyError, "thread_id"),
                    (
                        {"thread_id": "order-1", "checkpoint_ns": "sub"},
                        # LangGraph before 1.3 raises ValueError. A later one
                        # reads a namespace with no stored run.
                        (ValueError, UnresumableError),
                        "Subgraph sub not found|not awaiting input",
                    ),
                ],
                ids=["no_thread_id", "checkpoint_ns"],
            )
            def it_refuses_the_resume(resume, configurable, error, match):
                with pytest.raises(error, match=match):
                    resume(_paused(ask_address), {"configurable": configurable})


def describe_pre_seed():
    def when_the_thread_waits_for_an_answer():
        @pytest.mark.parametrize(
            "pre_seed",
            [
                lambda graph: pre_seed(graph, _CONFIG, {"events": [_NOTE]}),
                lambda graph: asyncio.run(
                    apre_seed(graph, _CONFIG, {"events": [_NOTE]})
                ),
            ],
            ids=["pre_seed", "apre_seed"],
        )
        def it_refuses_and_keeps_the_question_and_the_finished_result(pre_seed):
            graph = _paused(ask_address, reserve_stock)
            with pytest.raises(ThreadPausedError):
                pre_seed(graph)
            state = graph.get_state(_CONFIG)
            assert _names(graph) == ["OrderPlaced", "StockReserved"]
            assert state.interrupted == AddressRequested(order_id="A1")

    def when_the_question_was_answered():
        def it_writes_the_events():
            graph = _paused(ask_address, reserve_stock)
            graph.resume(AddressGiven(street="Elm"), config=_CONFIG)
            pre_seed(graph, _CONFIG, {"events": [_NOTE]})
            assert _names(graph)[-1] == "NoteAdded"
            assert "StockReserved" in _names(graph)
