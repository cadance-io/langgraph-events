"""Tests for what a ``TestThread`` gives: the inputs of a handler, the log and the
state.
"""

from dataclasses import dataclass

import pytest
from _testing_fixtures import (
    CardDeclinedError,
    Payments,
    Services,
    ask_approval,
    echo_note,
    graph_of,
    names,
    reserve_stock,
    send_receipt,
    shop,
    take_payment,
)
from conftest import (
    ApprovalRequested,
    Approved,
    NoteAdded,
    Order,
    OrderPlaced,
    PaymentTaken,
    ReceiptSent,
    StockReserved,
)
from langchain_core.runnables import (
    RunnableConfig,  # noqa: TC002 - the handler annotation resolves at graph build
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.base import (
    BaseStore,  # noqa: TC002 - the handler annotation resolves at graph build
)
from langgraph.store.memory import InMemoryStore

from langgraph_events import (
    Cancelled,
    Derived,
    Event,
    EventGraph,
    EventLog,
    FoldReducer,
    Halted,
    MaxRoundsExceeded,
    Reducer,
    Resumed,
    RunScoped,
    ScalarReducer,
    ThreadPausedError,
    on,
)
from langgraph_events.testing import TestThread


@dataclass
class Owner:
    name: str


class _Blocked(Halted):
    pass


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

            graph = graph_of(take_payment, services=Scoped(RunScoped(client_for)))
            thread = await TestThread.start(graph)

            await thread.send(OrderPlaced(total=9))
            await thread.send(Approved())
            await thread.send(Approved())

            assert built == ["client", "client"]
            assert [e.reference for e in thread.log.filter(PaymentTaken)] == [
                "pay-1",
                "pay-1",
            ]

        async def it_injects_the_context():
            @on(OrderPlaced, Approved)
            def name_owner(event: OrderPlaced | Approved, owner: Owner) -> ReceiptSent:
                return ReceiptSent(text=owner.name)

            graph = graph_of(name_owner, context_schema=Owner)
            thread = await TestThread.start(graph, context=Owner("ann"))

            await thread.send(OrderPlaced())
            await thread.send(Approved())

            assert [e.text for e in thread.log.filter(ReceiptSent)] == ["ann", "ann"]

        async def it_refuses_a_context_that_does_not_fit_the_schema():
            @on(OrderPlaced)
            def name_owner(event: OrderPlaced, owner: Owner) -> ReceiptSent:
                return ReceiptSent(text=owner.name)

            with pytest.raises(TypeError, match="requires a run context"):
                await TestThread.start(graph_of(name_owner, context_schema=Owner))

        async def it_injects_the_store():
            @on(OrderPlaced)
            async def save(event: OrderPlaced, store: BaseStore) -> ReceiptSent:
                await store.aput(("orders",), "last", {"total": event.total})
                item = await store.aget(("orders",), "last")
                assert item is not None
                return ReceiptSent(text=str(item.value["total"]))

            thread = await TestThread.start(graph_of(save, store=InMemoryStore()))

            await thread.send(OrderPlaced(total=4))

            assert thread.log.latest(ReceiptSent) == ReceiptSent(text="4")

        async def it_injects_a_config_that_names_the_thread():
            seen: list[str] = []

            @on(OrderPlaced)
            def read(event: OrderPlaced, config: RunnableConfig) -> None:
                seen.append(config["configurable"]["thread_id"])

            graph = graph_of(read)
            first = await TestThread.start(graph)
            second = await TestThread.start(graph)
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
                thread = await TestThread.start(
                    graph_of(_name_thread),
                    history=[StockReserved()],
                    thread_id="order-7",
                )

                await thread.send(OrderPlaced())
                await thread.send(OrderPlaced())

                receipts = thread.log.filter(ReceiptSent)
                assert [e.text for e in receipts] == ["order-7", "order-7"]

        def when_the_checkpointer_holds_the_thread():
            async def it_refuses_the_start():
                graph = graph_of(_name_thread)
                await TestThread.start(graph, history=[StockReserved()], thread_id="a")

                with pytest.raises(ValueError, match="already holds the thread 'a'"):
                    await TestThread.start(graph, thread_id="a")

            def when_the_first_start_had_no_history():
                async def it_refuses_the_start():
                    graph = graph_of(_name_thread)
                    await TestThread.start(graph, thread_id="a")

                    with pytest.raises(ValueError, match="already holds the thread"):
                        await TestThread.start(graph, thread_id="a")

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

            thread = await TestThread.start(graph_of(reserve_stock, reducers=reducers))
            assert thread.state == {
                "totals": [],
                "total": None,
                "sum": 100,
                "stage": "None after 0",
            }

            await thread.send(OrderPlaced(total=1))
            await thread.send(OrderPlaced(total=2))

            assert thread.state == {
                "totals": [1, 2],
                "total": 2,
                "sum": 103,
                "stage": "2 after 4",
            }

        async def it_gives_the_reducer_of_a_namespace_and_its_command():
            graph = EventGraph.from_namespaces(Order, checkpointer=InMemorySaver())
            thread = await TestThread.start(graph)

            await thread.send(Order.Place(customer_id="banned"))
            assert thread.state == {"current_status": "rejected"}
            await thread.send(Order.Place(customer_id="ann"))

            assert thread.log.latest(Order.Place.Placed) == Order.Place.Placed(
                order_id="o1"
            )
            assert thread.state == {"current_status": "placed"}

    def describe_a_value_of_the_state():
        def when_a_test_changes_the_value_in_place():
            async def it_changes_no_value_of_the_thread():
                graph = graph_of(send_receipt, reducers=[_totals()])
                thread = await TestThread.start(graph)

                await thread.send(OrderPlaced(total=1))
                thread.state["totals"].append(99)
                thread.log[0].items.append("pen")
                await thread.send(OrderPlaced(total=2))

                assert thread.state == {"totals": [1, 2]}
                assert thread.log.latest(OrderPlaced) == OrderPlaced(total=2)
                assert [e.items for e in thread.log.filter(OrderPlaced)] == [[], []]

            async def it_gives_a_new_state_and_the_same_log_until_the_next_run():
                graph = graph_of(send_receipt, reducers=[_totals()])
                thread = await TestThread.start(graph)
                await thread.send(OrderPlaced(total=1))

                thread.state["totals"].append(99)
                thread.log[0].items.append("pen")

                assert thread.state == {"totals": [1]}
                assert thread.log[0] == OrderPlaced(total=1, items=["pen"])

    def describe_the_log():
        def when_it_holds_two_equal_events():
            async def it_finds_the_cause_of_an_event_of_an_earlier_read():
                thread = await TestThread.start(graph_of(echo_note))
                await thread.send(NoteAdded(payload="a"))
                await thread.send(NoteAdded(payload="b"))

                second = thread.log.filter(ReceiptSent)[1]

                assert thread.log.cause(second).source == NoteAdded(payload="b")

            async def it_finds_the_cause_of_an_event_that_a_Derived_gives():
                def last(log: EventLog) -> Event | None:
                    return log.latest(ReceiptSent)

                graph = graph_of(echo_note, reducers=[Derived(name="last", fn=last)])
                thread = await TestThread.start(graph)
                await thread.send(NoteAdded(payload="a"))
                await thread.send(NoteAdded(payload="b"))

                cause = thread.log.cause(thread.state["last"])

                assert cause.source == NoteAdded(payload="b")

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

                graph = graph_of(ask_approval, reserve_stock, reducers=[seen])
                thread = await TestThread.start(graph)

                await thread.send(OrderPlaced())
                assert thread.state == thread.state
                await thread.answer(Approved())
                await thread.send(StockReserved())

                # LangGraph folds the sent event a second time to route it.
                assert thread.state["seen"].count("OrderPlaced") == 2

        def when_a_reducer_raises():
            def _reducing(refused: type[Event]) -> EventGraph:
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
                return graph_of(send_receipt, reducers=[seen])

            async def it_shows_the_thread_as_before_the_send():
                thread = await TestThread.start(_reducing(PaymentTaken))

                await thread.send(OrderPlaced())
                with pytest.raises(CardDeclinedError, match="no merge"):
                    await thread.send(PaymentTaken())

                assert names(thread) == ["OrderPlaced"]
                assert thread.state == {"seen": []}

            def when_the_handlers_finished():
                async def it_shows_the_thread_as_before_the_send():
                    """No value shows the round, because its merge raises."""

                    thread = await TestThread.start(_reducing(ReceiptSent))

                    await thread.send(OrderPlaced())
                    with pytest.raises(CardDeclinedError, match="no merge"):
                        await thread.send(PaymentTaken())

                    assert names(thread) == ["OrderPlaced"]

                async def it_raises_again_at_the_next_send():
                    thread = await TestThread.start(_reducing(ReceiptSent))

                    for event in (PaymentTaken(), OrderPlaced()):
                        with pytest.raises(CardDeclinedError, match="no merge"):
                            await thread.send(event)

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

                        graph = graph_of(
                            ask_approval, reserve_stock, reducers=[reserved]
                        )
                        thread = await TestThread.start(graph)

                        with pytest.raises(CardDeclinedError, match="no merge"):
                            await thread.send(OrderPlaced())
                        broken = False
                        with pytest.raises(ThreadPausedError) as raised:
                            await thread.send(ReceiptSent())
                        assert raised.value.__notes__ == [
                            "Answer the open question first with "
                            "thread.answer(event). Open questions: "
                            "(ApprovalRequested(draft='', total=0),)."
                        ]
                        assert thread.open_questions == (ApprovalRequested(),)
                        await thread.answer(Approved())

                        assert "ReceiptSent" not in names(thread)
                        assert thread.state == {"reserved": ["yes"]}

                    async def it_answers_by_type_directly():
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

                        graph = graph_of(
                            ask_approval, reserve_stock, reducers=[reserved]
                        )
                        thread = await TestThread.start(graph)

                        with pytest.raises(CardDeclinedError, match="no merge"):
                            await thread.send(OrderPlaced())
                        assert thread.open_questions == ()

                        broken = False
                        await thread.answer(Approved(), to=ApprovalRequested)

                        assert thread.open_questions == ()
                        assert thread.state == {"reserved": ["yes"]}

    def describe_a_handler_that_changes_an_injected_value_in_place():
        async def it_changes_the_value_of_no_later_run():
            received: list[list[float]] = []

            @on(OrderPlaced)
            def ship(event: OrderPlaced, totals: list[float]) -> StockReserved:
                received.append(list(totals))
                totals.append(99)
                return StockReserved()

            thread = await TestThread.start(graph_of(ship, reducers=[_totals()]))

            await thread.send(OrderPlaced(total=1))
            await thread.send(OrderPlaced(total=2))

            assert received == [[1], [1, 2]]
            assert thread.state == {"totals": [1, 2]}

        async def it_keeps_a_change_of_the_event():
            """The end of each round saves the whole log again."""

            @on(OrderPlaced)
            def pack(event: OrderPlaced) -> None:
                event.items.append("pen")

            thread = await TestThread.start(graph_of(pack))

            await thread.send(OrderPlaced())

            assert list(thread.log) == [OrderPlaced(items=["pen"])]

    def describe_two_threads_of_one_graph():
        async def it_shares_no_state():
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
            first = await TestThread.start(graph)
            second = await TestThread.start(graph)

            await first.send(OrderPlaced(total=1))
            await second.send(OrderPlaced(total=2))
            assert first.state == {"seen": ["OrderPlaced", "StockReserved"]}
            await first.answer(Approved())

            assert first.state == {"seen": ["OrderPlaced", "StockReserved"]}
            assert second.state == {"seen": ["OrderPlaced", "StockReserved"]}
            assert first.open_questions == ()
            assert second.open_questions == (ApprovalRequested(total=2),)

        async def it_shares_no_history_through_a_merge_that_changes_its_left_list():
            """LangGraph merges the seed a second time to route it."""

            def extend(left: list[str], right: list[str]) -> list[str]:
                left.extend(right)
                return left

            notes = Reducer[NoteAdded, str](
                name="notes",
                event_type=NoteAdded,
                fn=lambda e: [e.payload],
                reducer=extend,
            )
            graph = graph_of(send_receipt, reducers=[notes])

            states = [
                (await TestThread.start(graph, history=[NoteAdded(payload="h")])).state
                for _ in range(3)
            ]

            assert states == [{"notes": ["h", "h"]}] * 3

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

        def _after_the_order() -> EventGraph:
            return graph_of(
                take_payment,
                send_receipt,
                services=Services(Payments()),
                reducers=[totals, total_sum],
            )

        def when_no_handler_of_the_graph_takes_an_event():
            async def it_fills_the_log_and_the_reducers_before_the_first_event():
                thread = await TestThread.start(
                    _after_the_order(), history=[OrderPlaced(total=40)]
                )

                assert list(thread.log) == [OrderPlaced(total=40)]
                assert thread.state == {"totals": [40], "sum": 140}
                assert thread.open_questions == ()

            async def it_gives_the_next_event_no_cause_from_it():
                thread = await TestThread.start(
                    _after_the_order(), history=[OrderPlaced(total=40)]
                )

                await thread.send(Approved())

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
                thread = await TestThread.start(
                    _after_the_order(), history=[OrderPlaced(total=40)]
                )

                await thread.send(OrderPlaced(total=2))

                assert thread.state == {"totals": [40, 2], "sum": 142}

            async def it_takes_a_generator():
                history = (OrderPlaced(total=n) for n in (1, 2))

                thread = await TestThread.start(graph_of(send_receipt), history=history)

                assert [e.total for e in thread.log.filter(OrderPlaced)] == [1, 2]

            async def it_shows_loaded_copies_before_the_first_event():
                thread = await TestThread.start(
                    graph_of(send_receipt), history=[NoteAdded(payload=("a", "b"))]
                )

                assert thread.log[0] == NoteAdded(payload=["a", "b"])

        def when_an_item_is_no_event():
            async def it_refuses():
                with pytest.raises(
                    TypeError, match="Put only events of the graph in history="
                ):
                    await TestThread.start(
                        shop(),
                        history=[StockReserved(), "paid"],  # type: ignore[list-item]
                    )

        def when_a_handler_of_the_graph_takes_an_event():
            async def it_refuses_and_names_the_index_and_the_handler():
                with pytest.raises(ValueError) as raised:
                    await TestThread.start(
                        shop(), history=[StockReserved(), OrderPlaced(total=40)]
                    )

                assert str(raised.value) == (
                    "history[1] is OrderPlaced(total=40, items=[]), and the "
                    "handler(s) ['ask_approval'] of the graph take it. history= "
                    "holds only events that no handler of the graph takes. Send "
                    "it, so that the handler runs."
                )

            async def it_writes_nothing():
                graph = shop()
                with pytest.raises(ValueError, match="Send it"):
                    await TestThread.start(
                        graph, history=[OrderPlaced()], thread_id="a"
                    )

                thread = await TestThread.start(graph, thread_id="a")

                assert list(thread.log) == []

            def when_a_field_matcher_of_the_handler_refuses_the_event():
                async def it_takes_the_event():
                    @on(NoteAdded, payload="urgent")
                    def escalate(event: NoteAdded) -> ReceiptSent:
                        return ReceiptSent(text="escalated")

                    thread = await TestThread.start(
                        graph_of(escalate), history=[NoteAdded(payload="later")]
                    )

                    assert list(thread.log) == [NoteAdded(payload="later")]

                    with pytest.raises(ValueError, match=r"\['escalate'\]"):
                        await TestThread.start(
                            graph_of(escalate), history=[NoteAdded(payload="urgent")]
                        )

        def when_an_event_is_a_question():
            async def it_refuses_and_names_the_next_step():
                with pytest.raises(
                    ValueError,
                    match=r"history\[0\] is ApprovalRequested.*an Interrupted.*"
                    r"Send the event that makes the handler ask",
                ):
                    await TestThread.start(
                        graph_of(send_receipt), history=[ApprovalRequested()]
                    )

        def when_an_event_is_a_halt():
            @pytest.mark.parametrize(
                "halt", [MaxRoundsExceeded(rounds=3), Cancelled(), _Blocked()]
            )
            async def it_refuses_and_names_the_next_step(halt: Halted):
                with pytest.raises(ValueError) as raised:
                    await TestThread.start(
                        graph_of(send_receipt), history=[StockReserved(), halt]
                    )

                assert str(raised.value) == (
                    f"history[1] is {halt!r}, a Halted. history= takes no Halted. "
                    f"Start history= from the events before the halt."
                )

            async def it_refuses_before_a_fold_reads_it():
                def fold(state: int, event: MaxRoundsExceeded) -> int:
                    raise AssertionError(event)

                halts = FoldReducer[int, MaxRoundsExceeded](
                    name="halts",
                    event_type=MaxRoundsExceeded,
                    default_factory=int,
                    fold=fold,
                )

                with pytest.raises(ValueError, match="a Halted"):
                    await TestThread.start(
                        graph_of(send_receipt, reducers=[halts]),
                        history=[MaxRoundsExceeded(rounds=3)],
                    )

        def when_an_event_is_a_Resumed():
            async def it_refuses_and_names_the_next_step():
                resumed = Resumed(value=Approved(), interrupted=ApprovalRequested())

                with pytest.raises(
                    ValueError,
                    match=r"history\[0\] is Resumed.*a Resumed.*call answer\(\)",
                ):
                    await TestThread.start(graph_of(send_receipt), history=[resumed])
