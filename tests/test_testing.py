"""Tests for the runs of a ``TestThread``: what each call starts, and how it ends."""

import asyncio
from contextlib import suppress
from typing import Any

import pytest
from _testing_fixtures import (
    ENGINES,
    AddressGiven,
    AddressRequested,
    ApprovalRequested,
    Approved,
    CardDeclinedError,
    Counter,
    Counters,
    CountGiven,
    CountRequested,
    Engine,
    InvoiceDrafted,
    ItemAdded,
    ItemCounted,
    NestedState,
    OrderPlaced,
    PaymentTaken,
    ReceiptSent,
    ShopClosed,
    StockReserved,
    Unreserved,
    ask_approval,
    draft_invoice,
    graph_of,
    names,
    on_each_engine,
    reserve_stock,
    send_receipt,
    sending,
    shop,
)
from langgraph.graph import START, StateGraph
from langgraph.types import interrupt

from langgraph_events import (
    Cause,
    EventGraph,
    EventLog,
    HandlerRaised,
    HandlerRetried,
    InvariantViolated,
    MaxRoundsExceeded,
    Reducer,
    Resumed,
    RetryPolicy,
    Scatter,
    aemit_custom,
    emit_custom,
    on,
)
from langgraph_events.testing import InProcess, OnLangGraph, TestThread


def describe_TestThread():
    def describe_send():
        def when_one_handler_matches():
            async def it_runs_the_handler_and_records_the_cause():
                thread = await on_each_engine(
                    lambda: graph_of(send_receipt),
                    sending(PaymentTaken(reference="r1")),
                )

                paid = PaymentTaken(reference="r1")
                assert list(thread.log) == [paid, ReceiptSent(text="Paid: r1")]
                assert thread.log.causes == (None, Cause(paid, "send_receipt"))
                assert thread.open_question is None

        def when_no_handler_matches():
            async def it_keeps_the_event():
                thread = await on_each_engine(
                    lambda: graph_of(send_receipt), sending(StockReserved())
                )

                assert list(thread.log) == [StockReserved()]

        def when_two_handlers_match():
            async def it_merges_their_events_in_the_order_of_the_node_names():
                thread = await on_each_engine(
                    lambda: graph_of(reserve_stock, draft_invoice),
                    sending(OrderPlaced()),
                )

                assert names(thread) == [
                    "OrderPlaced",
                    "InvoiceDrafted",
                    "StockReserved",
                ]

            async def it_starts_them_in_the_order_of_the_node_names():
                @on(OrderPlaced)
                def second(event: OrderPlaced, payments: Counter) -> CountGiven:
                    return CountGiven(count=payments.next())

                @on(OrderPlaced)
                def first(event: OrderPlaced, payments: Counter) -> ItemCounted:
                    return ItemCounted(sku="a", count=payments.next())

                thread = await on_each_engine(
                    lambda: graph_of(second, first, services=Counters(Counter())),
                    sending(OrderPlaced()),
                )

                assert list(thread.log)[1:] == [
                    ItemCounted(sku="a", count=1),
                    CountGiven(count=2),
                ]

        def when_the_thread_has_run_before():
            async def it_continues_the_same_log():
                thread = await on_each_engine(
                    lambda: graph_of(send_receipt),
                    sending(PaymentTaken(reference="1"), PaymentTaken(reference="2")),
                )

                assert [e.text for e in thread.log.filter(ReceiptSent)] == [
                    "Paid: 1",
                    "Paid: 2",
                ]

        def when_a_handler_returns_a_Scatter():
            async def it_handles_each_event():
                @on(OrderPlaced)
                def split(event: OrderPlaced) -> Scatter[ItemAdded]:
                    return Scatter([ItemAdded(sku="a"), ItemAdded(sku="b")])

                @on(ItemAdded)
                def count(event: ItemAdded) -> ItemCounted:
                    return ItemCounted(sku=event.sku, count=1)

                thread = await on_each_engine(
                    lambda: graph_of(split, count), sending(OrderPlaced())
                )

                assert list(thread.log)[-2:] == [
                    ItemCounted(sku="a", count=1),
                    ItemCounted(sku="b", count=1),
                ]

        def when_a_handler_halts():
            async def it_ends_the_run_and_takes_the_next_event():
                @on(OrderPlaced)
                def close(event: OrderPlaced) -> ShopClosed:
                    return ShopClosed()

                thread = await on_each_engine(
                    lambda: graph_of(close, send_receipt),
                    sending(OrderPlaced(), PaymentTaken()),
                )

                assert names(thread) == [
                    "OrderPlaced",
                    "ShopClosed",
                    "PaymentTaken",
                    "ReceiptSent",
                ]

        def when_the_rounds_pass_max_rounds():
            async def it_halts():
                @on(CountGiven)
                def again(event: CountGiven) -> CountGiven:
                    return CountGiven(count=event.count + 1)

                thread = await on_each_engine(
                    lambda: graph_of(again, max_rounds=3),
                    sending(CountGiven(count=0)),
                )

                assert thread.log.latest(MaxRoundsExceeded) == MaxRoundsExceeded(
                    rounds=3
                )
                assert thread.log.count(CountGiven) == 5

        def when_an_invariant_fails():
            async def it_stores_the_violation():
                @on(
                    OrderPlaced,
                    invariants={Unreserved: lambda log: not log.has(StockReserved)},
                )
                def reserve(event: OrderPlaced) -> StockReserved:
                    return StockReserved()

                @on(InvariantViolated)
                def note(event: InvariantViolated) -> None:
                    return None

                thread = await on_each_engine(
                    lambda: graph_of(reserve, note), sending(OrderPlaced())
                )

                violated = thread.log.latest(InvariantViolated)
                assert violated is not None
                assert list(violated.would_emit) == [StockReserved()]

        def when_a_handler_emits_a_custom_event():
            async def it_runs_the_handler():
                @on(OrderPlaced)
                async def emit(event: OrderPlaced) -> StockReserved:
                    emit_custom("progress", {"done": 1})
                    await aemit_custom("progress", {"done": 2})
                    return StockReserved()

                thread = await on_each_engine(
                    lambda: graph_of(emit), sending(OrderPlaced())
                )

                assert names(thread) == ["OrderPlaced", "StockReserved"]

        def when_the_value_is_no_event():
            @pytest.mark.parametrize("engine", ENGINES, ids=repr)
            async def it_refuses(engine: Engine):
                thread = TestThread(shop(), engine=engine)

                with pytest.raises(TypeError, match="send one event at a time"):
                    await thread.send([OrderPlaced()])  # type: ignore[arg-type]

        def when_a_question_is_open():
            @pytest.mark.parametrize("engine", ENGINES, ids=repr)
            async def it_refuses_and_keeps_the_question(engine: Engine):
                thread = TestThread(shop(), engine=engine)
                await thread.send(OrderPlaced(total=40))

                with pytest.raises(RuntimeError, match=r"answer\(\)"):
                    await thread.send(OrderPlaced(total=50))

                assert thread.open_question == ApprovalRequested(total=40)
                assert names(thread) == ["OrderPlaced"]

    def describe_answer():
        def when_a_handler_waits():
            async def it_finishes_the_flow():
                async def flow(thread: TestThread) -> None:
                    await thread.send(OrderPlaced(total=40))
                    assert thread.open_question == ApprovalRequested(total=40)
                    await thread.answer(Approved(by="ann"))

                thread = await on_each_engine(shop, flow)

                asked = ApprovalRequested(total=40)
                approved = Approved(by="ann")
                assert list(thread.log) == [
                    OrderPlaced(total=40),
                    asked,
                    approved,
                    Resumed(value=approved, interrupted=asked),
                    PaymentTaken(reference="pay-1"),
                    ReceiptSent(text="Paid: pay-1"),
                ]

        def when_a_sibling_handler_finished():
            async def it_shows_the_result_of_the_sibling_before_the_answer():
                runs: list[str] = []

                @on(OrderPlaced)
                def reserve(event: OrderPlaced) -> StockReserved:
                    runs.append("reserve")
                    return StockReserved()

                async def flow(thread: TestThread) -> None:
                    runs.clear()
                    await thread.send(OrderPlaced())
                    assert names(thread) == ["OrderPlaced", "StockReserved"]
                    assert thread.state["reserved"] == [True]
                    await thread.answer(Approved())
                    assert runs == ["reserve"]

                reserved = Reducer[StockReserved, bool](
                    name="reserved", event_type=StockReserved, fn=lambda e: [True]
                )
                thread = await on_each_engine(
                    lambda: graph_of(ask_approval, reserve, reducers=[reserved]), flow
                )

                assert names(thread) == [
                    "OrderPlaced",
                    "ApprovalRequested",
                    "Approved",
                    "Resumed",
                    "StockReserved",
                ]
                assert thread.state["reserved"] == [True]

        def when_one_handler_waits_two_times():
            async def it_runs_the_handler_again_from_its_start():
                asked: list[str] = []

                @on(OrderPlaced)
                def split(event: OrderPlaced) -> Scatter[ItemAdded]:
                    return Scatter([ItemAdded(sku="a"), ItemAdded(sku="b")])

                @on(ItemAdded)
                def ask(event: ItemAdded) -> CountRequested:
                    asked.append(event.sku)
                    return CountRequested(sku=event.sku)

                async def flow(thread: TestThread) -> None:
                    asked.clear()
                    await thread.send(OrderPlaced())
                    assert thread.open_question == CountRequested(sku="a")
                    await thread.answer(CountGiven(count=1))
                    assert thread.open_question == CountRequested(sku="b")
                    await thread.answer(CountGiven(count=2))
                    assert thread.open_question is None
                    assert asked == ["a", "a", "b", "a", "b"]

                thread = await on_each_engine(lambda: graph_of(split, ask), flow)

                assert [e.count for e in thread.log.filter(CountGiven)] == [1, 2]

        def when_the_log_holds_two_equal_events():
            async def it_gives_the_handler_a_loaded_copy_of_its_event():
                """The copy has no identity, so its cause is ambiguous."""
                refused: list[bool] = []

                @on(OrderPlaced)
                def ask(event: OrderPlaced, log: EventLog) -> ApprovalRequested:
                    try:
                        log.cause(event)
                    except ValueError:
                        refused.append(True)
                    else:
                        refused.append(False)
                    return ApprovalRequested()

                async def flow(thread: TestThread) -> None:
                    refused.clear()
                    for _ in range(2):
                        await thread.send(OrderPlaced())
                        await thread.answer(Approved())
                    assert refused == [False, False, False, True]

                await on_each_engine(lambda: graph_of(ask), flow)

        def when_the_answer_leads_to_a_second_question():
            async def it_opens_the_second_question():
                @on(Approved)
                def ask_address(event: Approved) -> AddressRequested:
                    return AddressRequested()

                async def flow(thread: TestThread) -> None:
                    await thread.send(OrderPlaced(total=3))
                    await thread.answer(Approved())
                    assert thread.open_question == AddressRequested()
                    await thread.answer(AddressGiven(street="Main"))
                    assert thread.open_question is None

                thread = await on_each_engine(
                    lambda: graph_of(ask_approval, ask_address), flow
                )

                assert thread.log.count(Resumed) == 2

        def when_no_question_is_open():
            @pytest.mark.parametrize("engine", ENGINES, ids=repr)
            async def it_refuses(engine: Engine):
                thread = TestThread(shop(), engine=engine)

                with pytest.raises(RuntimeError, match=r"send\(\)"):
                    await thread.answer(Approved())

        def when_the_value_is_no_event():
            @pytest.mark.parametrize("engine", ENGINES, ids=repr)
            async def it_refuses(engine: Engine):
                thread = TestThread(shop(), engine=engine)
                await thread.send(OrderPlaced())

                with pytest.raises(TypeError, match="must be an Event"):
                    await thread.answer("yes")  # type: ignore[arg-type]

                assert thread.open_question == ApprovalRequested()

    def describe_engine():
        @pytest.mark.parametrize(
            "engine", [InProcess, OnLangGraph, None, "x"], ids=repr
        )
        def it_refuses_a_value_that_is_no_engine(engine: Any):
            with pytest.raises(TypeError, match=r"engine=InProcess\(\)"):
                TestThread(shop(), engine=engine)

    def describe_a_run_that_is_active():
        @pytest.mark.parametrize("engine", ENGINES, ids=repr)
        async def it_refuses_a_second_send_or_answer(engine: Engine):
            started, finish = asyncio.Event(), asyncio.Event()

            @on(OrderPlaced)
            async def reserve(event: OrderPlaced) -> StockReserved:
                started.set()
                await asyncio.wait_for(finish.wait(), 1)
                return StockReserved()

            thread = TestThread(graph_of(reserve, send_receipt), engine=engine)
            active = asyncio.create_task(thread.send(OrderPlaced()))
            await started.wait()

            with pytest.raises(RuntimeError, match="still runs"):
                await thread.send(OrderPlaced())
            with pytest.raises(RuntimeError, match="still runs"):
                await thread.answer(Approved())

            finish.set()
            await active
            await thread.send(PaymentTaken())
            assert names(thread) == [
                "OrderPlaced",
                "StockReserved",
                "PaymentTaken",
                "ReceiptSent",
            ]

    def describe_open_question():
        def when_two_handlers_ask_in_one_round():
            def _two_questions() -> EventGraph:
                @on(OrderPlaced)
                def ask_address(event: OrderPlaced) -> AddressRequested:
                    return AddressRequested()

                return graph_of(ask_approval, ask_address)

            async def it_refuses_at_the_pause_in_process():
                thread = TestThread(_two_questions())

                with pytest.raises(NotImplementedError, match="2 questions are open"):
                    await thread.send(OrderPlaced())

            async def it_refuses_each_use_on_langgraph():
                thread = TestThread(_two_questions(), engine=OnLangGraph())
                await thread.send(OrderPlaced())

                with pytest.raises(NotImplementedError, match="2 questions are open"):
                    thread.open_question  # noqa: B018
                for run in (thread.answer, thread.send):
                    with pytest.raises(
                        NotImplementedError, match="2 questions are open"
                    ):
                        await run(Approved())

        def when_a_handler_calls_the_interrupt_of_langgraph():
            @pytest.mark.parametrize("engine", ENGINES, ids=repr)
            async def it_refuses_a_payload_that_is_no_Interrupted(engine: Engine):
                @on(OrderPlaced)
                def ask(event: OrderPlaced) -> Approved:
                    return Approved(by=interrupt("who?"))

                thread = TestThread(graph_of(ask), engine=engine)

                with pytest.raises(NotImplementedError, match="Return an Interrupted"):
                    await thread.send(OrderPlaced())
                    thread.open_question  # noqa: B018

            async def it_gives_each_answer_to_its_call():
                @on(OrderPlaced)
                def ask(event: OrderPlaced) -> CountGiven:
                    first = interrupt(CountRequested(sku="a"))
                    second = interrupt(CountRequested(sku="b"))
                    return CountGiven(count=first.count - second.count)

                async def flow(thread: TestThread) -> None:
                    await thread.send(OrderPlaced())
                    await thread.answer(CountGiven(count=5))
                    assert thread.open_question == CountRequested(sku="b")
                    await thread.answer(CountGiven(count=2))

                thread = await on_each_engine(lambda: graph_of(ask), flow)

                assert list(thread.log)[1:] == [CountGiven(count=3)]

            def when_the_handler_catches_the_first():
                async def it_takes_the_next_question():
                    @on(OrderPlaced)
                    def ask(event: OrderPlaced) -> CountRequested:
                        with suppress(Exception):
                            interrupt(CountRequested(sku="a"))
                        return CountRequested(sku="b")

                    async def flow(thread: TestThread) -> None:
                        await thread.send(OrderPlaced())
                        assert thread.open_question == CountRequested(sku="b")

                    await on_each_engine(lambda: graph_of(ask), flow)

        def when_a_nested_langgraph_graph_asks():
            def _nested(*nodes: str, asks_first: bool = False) -> EventGraph:
                def node(state: NestedState) -> NestedState:
                    return {"by": interrupt(ApprovalRequested()).by}

                inner = StateGraph(NestedState)
                for name in nodes:
                    inner.add_node(name, node)
                    inner.add_edge(START, name)
                nested = inner.compile()

                @on(OrderPlaced)
                async def ask(event: OrderPlaced) -> Approved:
                    if asks_first:
                        interrupt(AddressRequested())
                    return Approved(by=(await nested.ainvoke({"by": ""}))["by"])

                return graph_of(ask)

            @pytest.mark.parametrize("nodes", [["a"], ["a", "b"]], ids=repr)
            async def it_refuses_in_process(nodes: list[str]):
                thread = TestThread(_nested(*nodes))

                with pytest.raises(NotImplementedError, match="nested"):
                    await thread.send(OrderPlaced())

                assert names(thread) == ["OrderPlaced"]

            def when_the_handler_asked_first():
                async def it_refuses_in_process_after_the_answer():
                    thread = TestThread(_nested("a", asks_first=True))
                    await thread.send(OrderPlaced())

                    with pytest.raises(NotImplementedError, match="nested"):
                        await thread.answer(AddressGiven(street="Elm"))

            async def it_waits_for_the_answer_on_langgraph():
                thread = TestThread(_nested("a"), engine=OnLangGraph())

                await thread.send(OrderPlaced())
                await thread.answer(Approved(by="ann"))

                assert thread.log.latest(Approved) == Approved(by="ann")

    def describe_a_handler_that_raises():
        def when_raises_declares_the_exception():
            async def it_dispatches_HandlerRaised():
                @on(OrderPlaced, raises=CardDeclinedError)
                def charge(event: OrderPlaced) -> PaymentTaken:
                    raise CardDeclinedError("no funds")

                @on(HandlerRaised, exception=CardDeclinedError)
                def apologize(
                    event: HandlerRaised, exception: CardDeclinedError
                ) -> ReceiptSent:
                    return ReceiptSent(text=str(exception))

                thread = await on_each_engine(
                    lambda: graph_of(charge, apologize), sending(OrderPlaced())
                )

                assert thread.log.latest(ReceiptSent) == ReceiptSent(text="no funds")

            def when_a_retry_policy_applies():
                async def it_calls_the_handler_again():
                    calls: list[int] = []

                    @on(
                        OrderPlaced,
                        raises=CardDeclinedError,
                        retry=RetryPolicy(base_delay=0, jitter=False),
                    )
                    def charge(event: OrderPlaced) -> PaymentTaken:
                        calls.append(1)
                        if len(calls) % 2:
                            raise CardDeclinedError("try again")
                        return PaymentTaken(reference="ok")

                    @on(HandlerRaised, exception=CardDeclinedError)
                    def give_up(event: HandlerRaised) -> None:
                        return None

                    thread = await on_each_engine(
                        lambda: graph_of(charge, give_up), sending(OrderPlaced())
                    )

                    assert thread.log.count(HandlerRetried) == 1
                    assert thread.log.latest(PaymentTaken) == PaymentTaken(
                        reference="ok"
                    )

        def when_no_raises_declares_the_exception():
            async def it_keeps_the_cause_of_the_exception_beside_a_sibling():
                @on(OrderPlaced)
                def take_payment(event: OrderPlaced) -> PaymentTaken:
                    raise CardDeclinedError("declined") from KeyError("card")

                async def flow(thread: TestThread) -> None:
                    with pytest.raises(CardDeclinedError) as raised:
                        await thread.send(OrderPlaced())
                    assert isinstance(raised.value.__cause__, KeyError)

                await on_each_engine(
                    lambda: graph_of(take_payment, reserve_stock), flow
                )

            async def it_raises_and_keeps_the_result_of_a_finished_sibling():
                finished: list[str] = []

                @on(OrderPlaced)
                def charge(event: OrderPlaced) -> PaymentTaken:
                    raise CardDeclinedError("no funds")

                @on(OrderPlaced)
                async def wait(event: OrderPlaced) -> InvoiceDrafted:
                    await asyncio.sleep(0.01)
                    finished.append("wait")
                    return InvoiceDrafted()

                async def flow(thread: TestThread) -> None:
                    with pytest.raises(CardDeclinedError, match="no funds"):
                        await thread.send(OrderPlaced())

                thread = await on_each_engine(
                    lambda: graph_of(reserve_stock, charge, wait), flow
                )

                assert names(thread) == ["OrderPlaced", "StockReserved"]
                assert finished == []

            async def it_takes_the_next_event():
                @on(OrderPlaced)
                def charge(event: OrderPlaced) -> PaymentTaken:
                    raise CardDeclinedError("no funds")

                async def flow(thread: TestThread) -> None:
                    with pytest.raises(CardDeclinedError):
                        await thread.send(OrderPlaced())
                    await thread.send(PaymentTaken(reference="cash"))

                thread = await on_each_engine(
                    lambda: graph_of(charge, send_receipt), flow
                )

                assert names(thread) == ["OrderPlaced", "PaymentTaken", "ReceiptSent"]

            def when_a_sibling_waits():
                async def it_runs_the_failed_handler_again_at_the_answer():
                    broken: list[bool] = []

                    @on(OrderPlaced)
                    def charge(event: OrderPlaced) -> PaymentTaken:
                        if broken:
                            broken.clear()
                            raise CardDeclinedError("no funds")
                        return PaymentTaken(reference="second try")

                    async def flow(thread: TestThread) -> None:
                        broken.append(True)
                        with pytest.raises(CardDeclinedError):
                            await thread.send(OrderPlaced())
                        assert thread.open_question == ApprovalRequested()
                        await thread.answer(Approved())

                    thread = await on_each_engine(
                        lambda: graph_of(ask_approval, charge), flow
                    )

                    assert names(thread) == [
                        "OrderPlaced",
                        "ApprovalRequested",
                        "Approved",
                        "Resumed",
                        "PaymentTaken",
                    ]

                async def it_starts_both_in_the_order_of_the_node_names():
                    started: list[str] = []

                    @on(OrderPlaced)
                    def wait(event: OrderPlaced) -> ApprovalRequested:
                        started.append("wait")
                        return ApprovalRequested()

                    @on(OrderPlaced)
                    def charge(event: OrderPlaced) -> PaymentTaken:
                        started.append("charge")
                        if started.count("charge") == 1:
                            raise CardDeclinedError("no funds")
                        return PaymentTaken()

                    async def flow(thread: TestThread) -> None:
                        started.clear()
                        with pytest.raises(CardDeclinedError):
                            await thread.send(OrderPlaced())
                        await thread.answer(Approved())
                        assert started == ["charge", "wait", "charge", "wait"]

                    await on_each_engine(lambda: graph_of(wait, charge), flow)

            def when_an_earlier_round_finished():
                async def it_keeps_the_earlier_round():
                    @on(PaymentTaken)
                    def ship(event: PaymentTaken) -> ReceiptSent:
                        raise CardDeclinedError("no funds")

                    @on(OrderPlaced)
                    def charge(event: OrderPlaced) -> PaymentTaken:
                        return PaymentTaken(reference="r1")

                    async def flow(thread: TestThread) -> None:
                        with pytest.raises(CardDeclinedError):
                            await thread.send(OrderPlaced())

                    thread = await on_each_engine(lambda: graph_of(charge, ship), flow)

                    assert names(thread) == ["OrderPlaced", "PaymentTaken"]

            def when_the_answer_made_it_fail():
                async def it_keeps_the_question_open():
                    broken: list[bool] = []

                    @on(OrderPlaced)
                    def charge(event: OrderPlaced) -> ApprovalRequested:
                        if len(broken) == 1:
                            broken.append(True)
                            raise CardDeclinedError("no funds")
                        broken.append(True)
                        return ApprovalRequested()

                    async def flow(thread: TestThread) -> None:
                        broken.clear()
                        await thread.send(OrderPlaced())
                        with pytest.raises(CardDeclinedError):
                            await thread.answer(Approved(by="ann"))
                        assert thread.open_question == ApprovalRequested()
                        await thread.answer(Approved(by="bob"))

                    thread = await on_each_engine(lambda: graph_of(charge), flow)

                    assert [e.by for e in thread.log.filter(Approved)] == ["bob"]

    def describe_a_cancelled_send():
        @on(OrderPlaced)
        async def _wait(event: OrderPlaced) -> InvoiceDrafted:
            await asyncio.sleep(5)
            return InvoiceDrafted()

        def when_one_handler_runs():
            async def it_ends_the_run_on_Cancelled():
                async def flow(thread: TestThread) -> None:
                    await asyncio.wait_for(thread.send(OrderPlaced()), 0.5)

                thread = await on_each_engine(lambda: graph_of(_wait), flow)

                assert names(thread) == ["OrderPlaced", "Cancelled"]

        def when_two_handlers_run():
            async def it_raises_and_keeps_the_result_of_each_handler_in_process():
                thread = TestThread(graph_of(_wait, reserve_stock))

                with pytest.raises(TimeoutError):
                    await asyncio.wait_for(thread.send(OrderPlaced()), 0.5)

                assert names(thread) == ["OrderPlaced", "Cancelled", "StockReserved"]
