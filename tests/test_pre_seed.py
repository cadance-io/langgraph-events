"""Tests for ``pre_seed()`` and ``apre_seed()`` of ``langgraph_events.testing``."""

import asyncio
from typing import Any

import pytest
from _testing_fixtures import (
    CardDeclinedError,
    ask_approval,
    graph_of,
    reserve_stock,
    send_receipt,
)
from conftest import (
    ApprovalRequested,
    OrderPlaced,
    PaymentTaken,
    ReceiptSent,
    StockReserved,
)
from langchain_core.runnables import RunnableLambda

from langgraph_events import Derived, EventGraph, Reducer, ThreadPausedError, on
from langgraph_events.testing import apre_seed, pre_seed

_CONFIG: Any = {"configurable": {"thread_id": "order-1"}}


def _sync(graph: EventGraph, values: dict[str, Any], config: Any = _CONFIG) -> None:
    pre_seed(graph, config, values)


def _async(graph: EventGraph, values: dict[str, Any], config: Any = _CONFIG) -> None:
    asyncio.run(apre_seed(graph, config, values))


def _references() -> Reducer[PaymentTaken, str]:
    return Reducer[PaymentTaken, str](
        name="references", event_type=PaymentTaken, fn=lambda e: [e.reference]
    )


def _references_of(graph: EventGraph) -> list[str]:
    return graph.compiled.get_state(_CONFIG).values["references"]


def _failed_graph() -> EventGraph:
    """A graph whose thread a failed run left with a step to run."""
    reserved = asyncio.Event()

    @on(OrderPlaced)
    async def reserve(event: OrderPlaced) -> StockReserved:
        reserved.set()
        return StockReserved()

    @on(OrderPlaced)
    async def charge(event: OrderPlaced) -> PaymentTaken:
        await reserved.wait()
        raise CardDeclinedError

    graph = graph_of(reserve, charge, reducers=[_references()])
    with pytest.raises(CardDeclinedError):
        asyncio.run(graph.ainvoke(OrderPlaced(), config=_CONFIG))
    return graph


@pytest.mark.parametrize(
    ("seed", "call"),
    [(_sync, "pre_seed()"), (_async, "apre_seed()")],
    ids=["pre_seed", "apre_seed"],
)
def describe_pre_seed():
    def when_a_name_is_no_stored_reducer():
        @pytest.mark.parametrize("name", ["referencs", "causes", "_cursor"])
        def it_refuses_the_call_and_names_the_valid_names(seed, call, name):
            graph = graph_of(send_receipt, reducers=[_references()])

            with pytest.raises(ValueError, match=name) as excinfo:
                seed(graph, {"references": ["pay-0"], name: []})

            assert str(excinfo.value).startswith(call)
            assert "['events', 'references']" in str(excinfo.value)
            assert "Derived" not in str(excinfo.value)
            assert not graph.compiled.get_state(_CONFIG).values

    def when_the_graph_has_no_checkpointer():
        def it_refuses_the_call(seed, call):
            graph = EventGraph([send_receipt])

            with pytest.raises(ValueError, match="checkpointer") as excinfo:
                seed(graph, {"events": [PaymentTaken()]})

            assert str(excinfo.value).startswith(call)

    def when_a_name_is_a_Derived():
        def it_refuses_the_call_and_says_the_checkpoint_stores_no_Derived(seed, call):
            def count_of(references: list[str]) -> int:
                return len(references)

            count = Derived(name="count", fn=count_of)
            graph = graph_of(send_receipt, reducers=[_references(), count])

            with pytest.raises(ValueError, match=r"cannot write \['count'\]") as e:
                seed(graph, {"count": 2})

            assert "does not store a Derived" in str(e.value)

    def when_the_config_names_no_thread():
        @pytest.mark.parametrize(
            "config",
            [
                {},
                {"configurable": {}},
                {"configurable": {"thread_id": "order-1", "checkpoint_ns": "a"}},
            ],
        )
        def it_refuses_the_call_and_names_the_thread_id(seed, call, config):
            graph = graph_of(send_receipt)

            with pytest.raises(ValueError, match="thread_id") as excinfo:
                seed(graph, {"events": []}, config)

            assert str(excinfo.value).startswith(call)
            assert "checkpoint_ns" in str(excinfo.value)

        def when_a_surrounding_run_names_the_thread():
            def it_writes_the_thread_of_that_run(seed, call):
                graph = graph_of(send_receipt, reducers=[_references()])
                write = RunnableLambda(
                    lambda _: seed(graph, {"references": ["pay-0"]}, {})
                )

                write.invoke(None, _CONFIG)

                assert _references_of(graph) == ["pay-0"]

    def when_the_thread_waits_for_an_answer():
        def it_refuses_and_keeps_the_question_and_the_finished_result(seed, call):
            graph = graph_of(ask_approval, reserve_stock)
            graph.invoke(OrderPlaced(total=40), config=_CONFIG)

            with pytest.raises(ThreadPausedError):
                seed(graph, {"events": [StockReserved()]})

            state = graph.get_state(_CONFIG)
            assert [type(e).__name__ for e in state.events] == [
                "OrderPlaced",
                "StockReserved",
            ]
            assert state.interrupted == ApprovalRequested(total=40)

    def when_the_thread_has_a_checkpoint():
        def it_refuses_events_and_names_a_new_thread_id(seed, call):
            graph = graph_of(send_receipt, reducers=[_references()])
            graph.invoke(PaymentTaken(reference="pay-1"), config=_CONFIG)

            with pytest.raises(ValueError, match="new thread_id") as excinfo:
                seed(graph, {"events": [PaymentTaken(reference="pay-2")]})

            assert str(excinfo.value).startswith(call)
            assert "send the events through a run" in str(excinfo.value)
            assert _references_of(graph) == ["pay-1"]

        def it_writes_a_reducer_value(seed, call):
            graph = graph_of(send_receipt, reducers=[_references()])
            graph.invoke(PaymentTaken(reference="pay-1"), config=_CONFIG)

            seed(graph, {"references": ["pay-9"]})

            assert _references_of(graph) == ["pay-1", "pay-9"]

    def when_the_config_names_a_checkpoint_id():
        @pytest.mark.parametrize("known", [True, False], ids=["known", "unknown"])
        def it_refuses_the_call_and_says_to_drop_it(seed, call, known):
            graph = graph_of(send_receipt, reducers=[_references()])
            graph.invoke(PaymentTaken(reference="pay-1"), config=_CONFIG)
            head = graph.compiled.get_state(_CONFIG).config
            checkpoint_id = (
                head["configurable"]["checkpoint_id"]
                if known
                else "1ef00000-0000-6000-8000-000000000000"
            )
            config = {
                "configurable": {"thread_id": "order-1", "checkpoint_id": checkpoint_id}
            }

            with pytest.raises(ValueError, match="Drop checkpoint_id") as excinfo:
                seed(graph, {"events": [PaymentTaken(reference="pay-2")]}, config)

            assert str(excinfo.value).startswith(call)
            assert graph.compiled.get_state(_CONFIG).config == head

    def when_a_failed_run_left_a_step_to_run():
        def it_refuses_events_and_names_abandon(seed, call):
            graph = _failed_graph()

            with pytest.raises(ValueError, match="step to run") as excinfo:
                seed(graph, {"events": [PaymentTaken(reference="pay-9")]})

            assert str(excinfo.value).startswith(call)
            assert "abandon(config, require_interrupt=False)" in str(excinfo.value)

        def it_refuses_the_call_until_the_thread_is_abandoned(seed, call):
            graph = _failed_graph()

            with pytest.raises(ValueError, match="step to run") as excinfo:
                seed(graph, {"references": ["pay-9"]})

            assert str(excinfo.value).startswith(call)
            assert "abandon(config, require_interrupt=False)" in str(excinfo.value)
            assert graph.compiled.get_state(_CONFIG).next
            graph.event_store.abandon(_CONFIG, require_interrupt=False)
            seed(graph, {"references": ["pay-9"]})
            assert _references_of(graph) == ["pay-9"]
            assert graph.get_state(_CONFIG).events.latest(StockReserved)

    def when_values_hold_events():
        def it_folds_them_into_the_reducers(seed, call):
            graph = graph_of(send_receipt, reducers=[_references()])

            seed(graph, {"events": [PaymentTaken(reference="pay-0")]})

            assert _references_of(graph) == ["pay-0"]

        def it_runs_no_handler_and_leaves_nothing_to_dispatch(seed, call):
            graph = graph_of(send_receipt, reducers=[_references()])

            seed(graph, {"events": [PaymentTaken(reference="pay-0")]})
            log = graph.invoke(StockReserved(), config=_CONFIG)

            assert not log.has(ReceiptSent)
            assert _references_of(graph) == ["pay-0"]

        def it_gives_each_event_no_cause(seed, call):
            graph = graph_of(send_receipt)

            seed(graph, {"events": [PaymentTaken(), StockReserved()]})

            assert graph.get_state(_CONFIG).events.causes == (None, None)

        def when_values_also_name_the_reducer():
            def it_writes_the_value_of_the_reducer_name(seed, call):
                graph = graph_of(send_receipt, reducers=[_references()])

                seed(
                    graph,
                    {
                        "events": [PaymentTaken(reference="pay-0")],
                        "references": ["pay-9"],
                    },
                )

                assert _references_of(graph) == ["pay-9"]
