"""Tests for what a ``TestThread`` gives: the inputs of a handler, the log and the
state.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest
from _testing_fixtures import (
    ENGINES,
    ApprovalRequested,
    Approved,
    CardDeclinedError,
    Engine,
    NoteAdded,
    OrderPlaced,
    Payments,
    PaymentTaken,
    ReceiptSent,
    StockReserved,
    ask_approval,
    graph_of,
    names,
    on_each_engine,
    reserve_stock,
    send_receipt,
    sending,
    sending_new,
    shop,
    take_payment,
)
from conftest import Order
from langchain_core.runnables import (
    RunnableConfig,  # noqa: TC002 - the handler annotation resolves at graph build
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.base import (
    BaseStore,  # noqa: TC002 - the handler annotation resolves at graph build
)
from langgraph.store.memory import InMemoryStore

from langgraph_events import (
    Derived,
    Event,
    EventGraph,
    EventLog,
    FoldReducer,
    Reducer,
    RunScoped,
    ScalarReducer,
    on,
)
from langgraph_events.testing import OnLangGraph, TestThread

if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass
class Owner:
    name: str


def _totals() -> Reducer[OrderPlaced, float]:
    return Reducer[OrderPlaced, float](
        name="totals", event_type=OrderPlaced, fn=lambda e: [e.total]
    )


def describe_TestThread():
    def describe_the_inputs_of_a_handler():
        async def it_injects_a_service_and_a_RunScoped_per_node_call():
            built: list[str] = []

            def client_for(log: EventLog) -> Payments:
                built.append("client")
                return Payments()

            @dataclass
            class Scoped:
                payments: RunScoped[Payments]

            async def flow(thread: TestThread) -> None:
                built.clear()
                await thread.send(OrderPlaced(total=9))
                await thread.send(Approved())
                await thread.send(Approved())
                assert built == ["client", "client"]

            thread = await on_each_engine(
                lambda: graph_of(take_payment, services=Scoped(RunScoped(client_for))),
                flow,
            )

            assert [e.reference for e in thread.log.filter(PaymentTaken)] == [
                "pay-1",
                "pay-1",
            ]

        async def it_injects_the_context():
            @on(OrderPlaced, Approved)
            def name_owner(event: OrderPlaced | Approved, owner: Owner) -> ReceiptSent:
                return ReceiptSent(text=owner.name)

            thread = await on_each_engine(
                lambda: graph_of(name_owner, context_schema=Owner),
                sending(OrderPlaced(), Approved()),
                context=Owner("ann"),
            )

            assert [e.text for e in thread.log.filter(ReceiptSent)] == ["ann", "ann"]

        @pytest.mark.parametrize("engine", ENGINES, ids=repr)
        def it_refuses_a_context_that_does_not_fit_the_schema(engine: Engine):
            @on(OrderPlaced)
            def name_owner(event: OrderPlaced, owner: Owner) -> ReceiptSent:
                return ReceiptSent(text=owner.name)

            with pytest.raises(TypeError, match="requires a run context"):
                TestThread(graph_of(name_owner, context_schema=Owner), engine=engine)

        async def it_injects_the_store():
            @on(OrderPlaced)
            async def save(event: OrderPlaced, store: BaseStore) -> ReceiptSent:
                await store.aput(("orders",), "last", {"total": event.total})
                item = await store.aget(("orders",), "last")
                assert item is not None
                return ReceiptSent(text=str(item.value["total"]))

            thread = await on_each_engine(
                lambda: graph_of(save, store=InMemoryStore()),
                sending(OrderPlaced(total=4)),
            )

            assert thread.log.latest(ReceiptSent) == ReceiptSent(text="4")

        @pytest.mark.parametrize("engine", ENGINES, ids=repr)
        async def it_injects_a_config_that_names_the_thread(engine: Engine):
            seen: list[str] = []

            @on(OrderPlaced)
            def read(event: OrderPlaced, config: RunnableConfig) -> None:
                seen.append(config["configurable"]["thread_id"])

            graph = graph_of(read)
            first, second = (TestThread(graph, engine=engine) for _ in range(2))
            await first.send(OrderPlaced())
            await first.send(OrderPlaced())
            await second.send(OrderPlaced())

            assert seen[0] == seen[1] != seen[2]

    def describe_thread_id():
        @on(OrderPlaced)
        def _name_thread(event: OrderPlaced, config: RunnableConfig) -> ReceiptSent:
            return ReceiptSent(text=config["configurable"]["thread_id"])

        def when_the_test_gives_one():
            async def it_reaches_the_config_of_a_handler():
                thread = await on_each_engine(
                    lambda: graph_of(_name_thread),
                    sending(OrderPlaced(), OrderPlaced()),
                    history=[StockReserved()],
                    thread_id="order-7",
                )

                receipts = thread.log.filter(ReceiptSent)
                assert [e.text for e in receipts] == ["order-7", "order-7"]

        def when_the_checkpointer_holds_the_thread():
            async def it_refuses_the_first_event_on_langgraph():
                graph = graph_of(_name_thread)
                engine = OnLangGraph()
                await TestThread(graph, engine=engine, thread_id="a").send(
                    OrderPlaced()
                )
                thread = TestThread(graph, engine=engine, thread_id="a")

                with pytest.raises(ValueError, match="already holds the thread 'a'"):
                    await thread.send(OrderPlaced())

            async def it_starts_empty_in_process():
                graph = graph_of(_name_thread)
                await TestThread(graph, engine=OnLangGraph(), thread_id="a").send(
                    OrderPlaced()
                )
                thread = TestThread(graph, thread_id="a")

                await thread.send(OrderPlaced())

                assert names(thread) == ["OrderPlaced", "ReceiptSent"]

    def describe_state():
        async def it_gives_each_reducer_and_Derived_by_name():
            def stage_of(total: float | None, log: EventLog) -> str:
                return f"{total} after {len(log)}"

            reducers = [
                Reducer[OrderPlaced, float](
                    name="totals", event_type=OrderPlaced, fn=lambda e: [e.total]
                ),
                ScalarReducer[OrderPlaced, float](
                    name="total", event_type=OrderPlaced, fn=lambda e: e.total
                ),
                FoldReducer[float, OrderPlaced](
                    name="sum",
                    event_type=OrderPlaced,
                    default_factory=lambda: 100,
                    fold=lambda state, event: state + event.total,
                ),
                Derived(name="stage", fn=stage_of),
            ]

            async def flow(thread: TestThread) -> None:
                assert thread.state == {
                    "totals": [],
                    "total": None,
                    "sum": 100,
                    "stage": "None after 0",
                }
                await thread.send(OrderPlaced(total=1))
                await thread.send(OrderPlaced(total=2))

            thread = await on_each_engine(
                lambda: graph_of(reserve_stock, reducers=reducers), flow
            )

            assert thread.state == {
                "totals": [1, 2],
                "total": 2,
                "sum": 103,
                "stage": "2 after 4",
            }

        async def it_gives_the_reducer_of_a_namespace_and_its_command():
            async def flow(thread: TestThread) -> None:
                await thread.send(Order.Place(customer_id="banned"))
                assert thread.state == {"current_status": "rejected"}
                await thread.send(Order.Place(customer_id="ann"))

            thread = await on_each_engine(
                lambda: EventGraph.from_namespaces(Order, checkpointer=InMemorySaver()),
                flow,
            )

            assert thread.log.latest(Order.Place.Placed) == Order.Place.Placed(
                order_id="o1"
            )
            assert thread.state == {"current_status": "placed"}

    def describe_a_value_of_the_state():
        def when_a_test_changes_the_value_in_place():
            async def it_changes_no_value_of_the_thread():
                async def flow(thread: TestThread) -> None:
                    await thread.send(OrderPlaced(total=1))
                    thread.state["totals"].append(99)
                    thread.log[0].items.append("pen")
                    await thread.send(OrderPlaced(total=2))

                thread = await on_each_engine(
                    lambda: graph_of(send_receipt, reducers=[_totals()]), flow
                )

                assert thread.state == {"totals": [1, 2]}
                assert thread.log.latest(OrderPlaced) == OrderPlaced(total=2)
                assert [e.items for e in thread.log.filter(OrderPlaced)] == [[], []]

        def when_a_fold_changes_its_state_in_place():
            async def it_gives_the_same_value_at_each_read():
                def append(state: list[str], event: Event) -> list[str]:
                    state.append(type(event).__name__)
                    return state

                seen = FoldReducer[list[str], OrderPlaced | StockReserved](
                    name="seen",
                    event_type=OrderPlaced | StockReserved,
                    default_factory=list,
                    fold=append,
                )

                async def flow(thread: TestThread) -> None:
                    await thread.send(OrderPlaced())
                    assert thread.state == thread.state
                    await thread.answer(Approved())
                    await thread.send(StockReserved())

                thread = await on_each_engine(
                    lambda: graph_of(ask_approval, reserve_stock, reducers=[seen]),
                    flow,
                )

                # LangGraph folds the sent event a second time to route it.
                assert thread.state["seen"].count("OrderPlaced") == 2

        def when_a_reducer_raises():
            def _reducing(refused: type[Event]) -> Callable[[], EventGraph]:
                def merge(left: list[str], right: list[str]) -> list[str]:
                    if refused.__name__ in right:
                        raise CardDeclinedError("no merge")
                    return left + right

                seen = Reducer[PaymentTaken | ReceiptSent, str](
                    name="seen",
                    event_type=PaymentTaken | ReceiptSent,
                    fn=lambda e: [type(e).__name__],
                    reducer=merge,
                )
                return lambda: graph_of(send_receipt, reducers=[seen])

            async def it_shows_the_thread_as_before_the_send():
                async def flow(thread: TestThread) -> None:
                    await thread.send(OrderPlaced())
                    with pytest.raises(CardDeclinedError, match="no merge"):
                        await thread.send(PaymentTaken())

                thread = await on_each_engine(_reducing(PaymentTaken), flow)

                assert names(thread) == ["OrderPlaced"]
                assert thread.state == {"seen": []}

            def when_the_handlers_finished():
                async def it_shows_the_thread_as_before_the_send():
                    """No value shows the round, because its merge raises."""

                    async def flow(thread: TestThread) -> None:
                        await thread.send(OrderPlaced())
                        with pytest.raises(CardDeclinedError, match="no merge"):
                            await thread.send(PaymentTaken())
                        assert names(thread) == ["OrderPlaced"]

                    await on_each_engine(_reducing(ReceiptSent), flow)

                async def it_raises_again_at_the_next_send():
                    async def flow(thread: TestThread) -> None:
                        for event in (PaymentTaken(), OrderPlaced()):
                            with pytest.raises(CardDeclinedError, match="no merge"):
                                await thread.send(event)

                    await on_each_engine(_reducing(ReceiptSent), flow)

            def when_the_reducer_is_corrected():
                def when_the_round_left_a_question():
                    async def it_refuses_the_next_send_and_shows_the_question():
                        broken = True

                        def merge(left: list[str], right: list[str]) -> list[str]:
                            if broken and right:
                                raise CardDeclinedError("no merge")
                            return left + right

                        reserved = Reducer[StockReserved, str](
                            name="reserved",
                            event_type=StockReserved,
                            fn=lambda e: ["yes"],
                            reducer=merge,
                        )

                        async def flow(thread: TestThread) -> None:
                            nonlocal broken
                            broken = True
                            with pytest.raises(CardDeclinedError, match="no merge"):
                                await thread.send(OrderPlaced())
                            broken = False
                            with pytest.raises(RuntimeError):
                                await thread.send(ReceiptSent())
                            assert thread.open_question == ApprovalRequested()
                            await thread.answer(Approved())

                        thread = await on_each_engine(
                            lambda: graph_of(
                                ask_approval, reserve_stock, reducers=[reserved]
                            ),
                            flow,
                        )

                        assert "ReceiptSent" not in names(thread)
                        assert thread.state == {"reserved": ["yes"]}

    def describe_a_handler_that_changes_an_injected_value_in_place():
        async def it_changes_the_value_of_no_later_run():
            received: list[list[float]] = []

            @on(OrderPlaced)
            def ship(event: OrderPlaced, totals: list[float]) -> StockReserved:
                received.append(list(totals))
                totals.append(99)
                return StockReserved()

            thread = await on_each_engine(
                lambda: graph_of(ship, reducers=[_totals()]),
                sending(OrderPlaced(total=1), OrderPlaced(total=2)),
            )

            assert received == [[1], [1, 2]] * 2
            assert thread.state == {"totals": [1, 2]}

        async def it_keeps_a_change_of_the_event():
            """The end of each round saves the whole log again."""

            @on(OrderPlaced)
            def pack(event: OrderPlaced) -> None:
                event.items.append("pen")

            thread = await on_each_engine(
                lambda: graph_of(pack), sending_new(OrderPlaced)
            )

            assert list(thread.log) == [OrderPlaced(items=["pen"])]

    def describe_two_threads_of_one_graph():
        @pytest.mark.parametrize("engine", ENGINES, ids=repr)
        async def it_shares_no_state(engine: Engine):
            graph = graph_of(
                ask_approval,
                reserve_stock,
                reducers=[
                    Reducer[OrderPlaced | StockReserved, str](
                        name="seen",
                        event_type=OrderPlaced | StockReserved,
                        fn=lambda e: [type(e).__name__],
                    )
                ],
            )
            first, second = (TestThread(graph, engine=engine) for _ in range(2))

            await first.send(OrderPlaced(total=1))
            await second.send(OrderPlaced(total=2))
            assert first.state == {"seen": ["OrderPlaced", "StockReserved"]}
            await first.answer(Approved())

            assert first.state == {"seen": ["OrderPlaced", "StockReserved"]}
            assert second.state == {"seen": ["OrderPlaced", "StockReserved"]}
            assert first.open_question is None
            assert second.open_question == ApprovalRequested(total=2)

    def describe_history():
        totals = Reducer[OrderPlaced, float](
            name="totals", event_type=OrderPlaced, fn=lambda e: [e.total]
        )
        total_sum = FoldReducer[float, OrderPlaced](
            name="sum",
            event_type=OrderPlaced,
            default_factory=lambda: 100,
            fold=lambda state, event: state + event.total,
        )

        async def it_fills_the_log_and_the_reducers_before_the_first_event():
            async def flow(thread: TestThread) -> None:
                assert list(thread.log) == [OrderPlaced(total=40)]
                assert thread.state == {"totals": [40], "sum": 140}
                assert thread.open_question is None

            await on_each_engine(
                lambda: shop(reducers=[totals, total_sum]),
                flow,
                history=[OrderPlaced(total=40)],
            )

        async def it_starts_in_the_middle_and_runs_no_handler_for_it():
            thread = await on_each_engine(
                lambda: shop(reducers=[totals, total_sum]),
                sending(Approved()),
                history=[OrderPlaced(total=40)],
            )

            assert names(thread) == [
                "OrderPlaced",
                "Approved",
                "PaymentTaken",
                "ReceiptSent",
            ]
            assert thread.log.causes is not None
            assert thread.log.causes[:2] == (None, None)
            assert thread.state == {"totals": [40], "sum": 140}

        async def it_adds_the_next_events_to_the_reducers():
            thread = await on_each_engine(
                lambda: graph_of(reserve_stock, reducers=[totals, total_sum]),
                sending(OrderPlaced(total=2)),
                history=[OrderPlaced(total=40)],
            )

            assert thread.state == {"totals": [40, 2], "sum": 142}
            assert thread.log.count(StockReserved) == 1

        @pytest.mark.parametrize("engine", ENGINES, ids=repr)
        def it_takes_a_generator(engine: Engine):
            history = (OrderPlaced(total=n) for n in (1, 2))

            thread = TestThread(
                graph_of(send_receipt),
                engine=engine,
                history=history,
            )

            assert [e.total for e in thread.log.filter(OrderPlaced)] == [1, 2]

        async def it_shows_loaded_copies_before_the_first_event():
            async def flow(thread: TestThread) -> None:
                assert thread.log[0] == NoteAdded(payload=["a", "b"])

            await on_each_engine(
                lambda: graph_of(send_receipt),
                flow,
                history=[NoteAdded(payload=("a", "b"))],
            )

        @pytest.mark.parametrize("engine", ENGINES, ids=repr)
        def it_refuses_a_value_that_is_no_event(engine: Engine):
            with pytest.raises(TypeError, match="history="):
                TestThread(
                    shop(),
                    engine=engine,
                    history=[OrderPlaced(), "paid"],  # type: ignore[list-item]
                )
