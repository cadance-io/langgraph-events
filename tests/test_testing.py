"""Tests for the runs of a ``TestThread``: what each call starts, and how it ends."""

import asyncio
import gc
import time
import warnings
from contextlib import suppress
from typing import TypedDict

import pytest
from _testing_fixtures import (
    CardDeclinedError,
    Counter,
    Counters,
    NestedState,
    ask_approval,
    draft_invoice,
    graph_of,
    names,
    reserve_stock,
    send_receipt,
    shop,
)
from conftest import (
    AddressGiven,
    AddressRequested,
    ApprovalRequested,
    Approved,
    InvoiceDrafted,
    OrderPlaced,
    PaymentTaken,
    ReceiptSent,
    StockReserved,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.types import interrupt

from langgraph_events import (
    CancelledOnSignal,
    Cause,
    Command,
    Event,
    EventGraph,
    EventLog,
    IntegrationEvent,
    Interrupted,
    Namespace,
    Reducer,
    Resumed,
    ResumeStoppedError,
    RunPausedOnDeadline,
    RunPausedOnSignal,
    Scatter,
    ThreadPausedError,
    Unresumable,
    UnresumableError,
    on,
)
from langgraph_events.testing import TestThread


class ItemAdded(IntegrationEvent):
    sku: str


class ItemCounted(IntegrationEvent):
    sku: str
    count: int


class CountGiven(IntegrationEvent):
    count: int


class CountRequested(Interrupted):
    sku: str


class UrgentApprovalRequested(ApprovalRequested):
    reason: str = ""


class TagsRequested(Interrupted):
    tags: list[str]


class Desk(Namespace):
    class Ask(Command):
        class Requested(Interrupted):
            pass

        def handle(self) -> Desk.Ask.Requested:
            return Desk.Ask.Requested()


def describe_TestThread():
    def describe_send():
        def when_one_handler_matches():
            async def it_runs_the_handler_and_records_the_cause():
                thread = await TestThread.start(graph_of(send_receipt))

                await thread.send(PaymentTaken(reference="r1"))

                paid = PaymentTaken(reference="r1")
                assert list(thread.log) == [paid, ReceiptSent(text="Paid: r1")]
                assert thread.log.causes == (None, Cause(paid, "send_receipt"))
                assert thread.open_questions == ()

        def when_no_handler_matches():
            async def it_keeps_the_event():
                thread = await TestThread.start(graph_of(send_receipt))

                await thread.send(StockReserved())

                assert list(thread.log) == [StockReserved()]

        def when_two_handlers_match():
            async def it_merges_their_events_in_the_order_of_the_node_names():
                thread = await TestThread.start(graph_of(reserve_stock, draft_invoice))

                await thread.send(OrderPlaced())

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

                graph = graph_of(second, first, services=Counters(Counter()))
                thread = await TestThread.start(graph)

                await thread.send(OrderPlaced())

                assert list(thread.log)[1:] == [
                    ItemCounted(sku="a", count=1),
                    CountGiven(count=2),
                ]

        def when_the_thread_has_run_before():
            async def it_continues_the_same_log():
                thread = await TestThread.start(graph_of(send_receipt))

                await thread.send(PaymentTaken(reference="1"))
                await thread.send(PaymentTaken(reference="2"))

                assert [e.text for e in thread.log.filter(ReceiptSent)] == [
                    "Paid: 1",
                    "Paid: 2",
                ]

        def when_the_value_is_no_event():
            async def it_refuses():
                thread = await TestThread.start(shop())

                with pytest.raises(TypeError, match="send one event at a time"):
                    await thread.send([OrderPlaced()])  # type: ignore[arg-type]

        def when_a_question_is_open():
            async def it_raises_the_error_of_the_graph_and_keeps_the_question():
                thread = await TestThread.start(shop())
                await thread.send(OrderPlaced(total=40))

                with pytest.raises(ThreadPausedError) as raised:
                    await thread.send(OrderPlaced(total=50))

                assert raised.value.__notes__ == [
                    "Answer the open question first with thread.answer(event). "
                    "Open questions: (ApprovalRequested(draft='', total=40),)."
                ]
                assert thread.open_questions == (ApprovalRequested(total=40),)
                assert names(thread) == ["OrderPlaced"]

            async def it_names_to_in_the_note_for_multiple_open_questions():
                @on(OrderPlaced)
                def ask_address(event: OrderPlaced) -> AddressRequested:
                    return AddressRequested()

                thread = await TestThread.start(graph_of(ask_approval, ask_address))
                await thread.send(OrderPlaced(total=40))

                with pytest.raises(ThreadPausedError) as raised:
                    await thread.send(OrderPlaced(total=50))

                assert raised.value.__notes__ == [
                    "Answer an open question first with thread.answer(event, to=...). "
                    "Open questions: "
                    "(ApprovalRequested(draft='', total=40), AddressRequested())."
                ]

            async def it_gives_a_fallback_note_if_the_read_also_fails(monkeypatch):
                graph = shop()
                thread = await TestThread.start(graph)
                real_aget_state = graph.compiled.aget_state
                calls = 0

                async def flaky_aget_state(*args: object, **kwargs: object):
                    nonlocal calls
                    snapshot = await real_aget_state(*args, **kwargs)
                    if snapshot.interrupts:
                        calls += 1
                        if calls in {1, 3}:
                            raise ConnectionError("store down")
                    return snapshot

                monkeypatch.setattr(graph.compiled, "aget_state", flaky_aget_state)

                with pytest.raises(ConnectionError, match="store down"):
                    await thread.send(OrderPlaced(total=40))
                assert thread.open_questions == ()

                with pytest.raises(ThreadPausedError) as raised:
                    await thread.send(OrderPlaced(total=50))

                assert (
                    "Answer the open question first with thread.answer(event)."
                    in raised.value.__notes__
                )
                assert any("store down" in n for n in raised.value.__notes__)

    def describe_answer():
        def when_a_handler_waits():
            async def it_finishes_the_flow():
                thread = await TestThread.start(shop())

                await thread.send(OrderPlaced(total=40))
                assert thread.open_questions == (ApprovalRequested(total=40),)
                await thread.answer(Approved(by="ann"))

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

                reserved = Reducer[StockReserved, bool](
                    name="reserved", event_type=StockReserved, fn=lambda e: [True]
                )
                graph = graph_of(ask_approval, reserve, reducers=[reserved])
                thread = await TestThread.start(graph)

                await thread.send(OrderPlaced())
                assert names(thread) == ["OrderPlaced", "StockReserved"]
                assert thread.state["reserved"] == [True]
                await thread.answer(Approved())
                assert runs == ["reserve"]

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

                thread = await TestThread.start(graph_of(split, ask))

                await thread.send(OrderPlaced())
                assert thread.open_questions == (CountRequested(sku="a"),)
                await thread.answer(CountGiven(count=1))
                assert thread.open_questions == (CountRequested(sku="b"),)
                await thread.answer(CountGiven(count=2))
                assert thread.open_questions == ()
                assert asked == ["a", "a", "b", "a", "b"]

                assert [e.count for e in thread.log.filter(CountGiven)] == [1, 2]

            async def it_logs_no_question_before_the_last_answer():
                @on(OrderPlaced)
                def split(event: OrderPlaced) -> Scatter[ItemAdded]:
                    return Scatter([ItemAdded(sku="a"), ItemAdded(sku="b")])

                @on(ItemAdded)
                def ask(event: ItemAdded) -> CountRequested:
                    return CountRequested(sku=event.sku)

                thread = await TestThread.start(graph_of(split, ask))
                await thread.send(OrderPlaced())

                await thread.answer(CountGiven(count=1))
                assert names(thread) == ["OrderPlaced", "ItemAdded", "ItemAdded"]
                await thread.answer(CountGiven(count=2))

                assert names(thread)[3:] == [
                    "CountRequested",
                    "CountGiven",
                    "Resumed",
                    "CountRequested",
                    "CountGiven",
                    "Resumed",
                ]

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

                thread = await TestThread.start(graph_of(ask))

                for _ in range(2):
                    await thread.send(OrderPlaced())
                    await thread.answer(Approved())

                assert refused == [False, False, False, True]

        def when_the_answer_leads_to_a_second_question():
            async def it_opens_the_second_question():
                @on(Approved)
                def ask_address(event: Approved) -> AddressRequested:
                    return AddressRequested()

                thread = await TestThread.start(graph_of(ask_approval, ask_address))

                await thread.send(OrderPlaced(total=3))
                await thread.answer(Approved())
                assert thread.open_questions == (AddressRequested(),)
                await thread.answer(AddressGiven(street="Main"))
                assert thread.open_questions == ()

                assert thread.log.count(Resumed) == 2

        def when_no_question_is_open():
            async def it_raises_the_error_of_the_graph():
                thread = await TestThread.start(shop())

                with pytest.raises(UnresumableError) as raised:
                    await thread.answer(Approved())

                assert raised.value.__notes__ == [
                    "No question is open. Send the event with thread.send()."
                ]

            def when_to_is_passed():
                async def it_refuses_and_suggests_send():
                    thread = await TestThread.start(shop())

                    with pytest.raises(
                        ValueError,
                        match=r"ApprovalRequested.*no question is open.*send",
                    ):
                        await thread.answer(Approved(), to=ApprovalRequested)

            def when_the_graph_halts_on_an_unresumable_answer():
                async def it_stores_Unresumable_in_the_log():
                    thread = await TestThread.start(shop(on_unresumable="halt"))

                    await thread.answer(Approved())

                    assert thread.log.latest(Unresumable) == Unresumable(
                        resume_value="Approved"
                    )

        def when_the_value_is_no_event():
            async def it_refuses():
                thread = await TestThread.start(shop())
                await thread.send(OrderPlaced())

                with pytest.raises(TypeError, match="must be an Event"):
                    await thread.answer("yes")  # type: ignore[arg-type]

                assert thread.open_questions == (ApprovalRequested(),)

        def when_the_selector_is_invalid():
            async def it_refuses_where_given_alone():
                thread = await TestThread.start(shop())
                await thread.send(OrderPlaced())

                with pytest.raises(ValueError, match=r"where=.*to="):
                    await thread.answer(Approved(), where=lambda q: True)  # type: ignore[call-overload]

                assert thread.open_questions == (ApprovalRequested(),)

            async def it_refuses_a_non_class_as_to():
                thread = await TestThread.start(shop())
                await thread.send(OrderPlaced())

                with pytest.raises(TypeError, match=r"to=.*Interrupted"):
                    await thread.answer(Approved(), to="ask_approval")  # type: ignore[call-overload]

                with pytest.raises(TypeError, match=r"to=.*ApprovalRequested.*where="):
                    await thread.answer(
                        Approved(),
                        to=ApprovalRequested(),  # type: ignore[call-overload]
                    )

            async def it_names_the_qualname_of_a_nested_Interrupted_instance():
                graph = EventGraph.from_namespaces(Desk, checkpointer=InMemorySaver())
                thread = await TestThread.start(graph)
                await thread.send(Desk.Ask())

                with pytest.raises(TypeError, match=r"Pass to=Desk\.Ask\.Requested"):
                    await thread.answer(
                        Approved(),
                        to=Desk.Ask.Requested(),  # type: ignore[call-overload]
                    )

            async def it_refuses_a_non_Interrupted_class_as_to():
                thread = await TestThread.start(shop())
                await thread.send(OrderPlaced())

                with pytest.raises(TypeError, match=r"to=.*OrderPlaced"):
                    await thread.answer(Approved(), to=OrderPlaced)  # type: ignore[type-var]

            async def it_refuses_a_non_callable_as_where():
                thread = await TestThread.start(shop())
                await thread.send(OrderPlaced())

                with pytest.raises(TypeError, match=r"where=.*callable"):
                    await thread.answer(
                        Approved(),
                        to=ApprovalRequested,
                        where="total",  # type: ignore[arg-type]
                    )

            async def it_refuses_an_async_function_as_where():
                async def predicate(q: ApprovalRequested) -> bool:
                    return q.total > 0

                thread = await TestThread.start(shop())
                await thread.send(OrderPlaced())

                with pytest.raises(TypeError, match=r"where=.*synchronous callable"):
                    await thread.answer(
                        Approved(),
                        to=ApprovalRequested,
                        where=predicate,  # type: ignore[arg-type]
                    )

                assert thread.open_questions == (ApprovalRequested(),)

            async def it_refuses_an_async_callable_object_as_where():
                class AsyncPredicate:
                    async def __call__(self, q: ApprovalRequested) -> bool:
                        return q.total > 0

                thread = await TestThread.start(shop())
                await thread.send(OrderPlaced())

                with pytest.raises(TypeError, match=r"where=.*synchronous callable"):
                    await thread.answer(
                        Approved(),
                        to=ApprovalRequested,
                        where=AsyncPredicate(),  # type: ignore[arg-type]
                    )

                assert thread.open_questions == (ApprovalRequested(),)

            async def it_refuses_a_where_returning_a_coroutine():
                async def check(total: float) -> bool:
                    return total > 0

                thread = await TestThread.start(shop())
                await thread.send(OrderPlaced())

                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", RuntimeWarning)
                    with pytest.raises(
                        TypeError, match=r"where= returned an awaitable"
                    ):
                        await thread.answer(
                            Approved(),
                            to=ApprovalRequested,
                            where=lambda q: check(q.total),  # type: ignore[arg-type, return-value]
                        )
                    gc.collect()

                assert not [
                    w
                    for w in caught
                    if issubclass(w.category, RuntimeWarning)
                    and "never awaited" in str(w.message)
                ]
                assert thread.open_questions == (ApprovalRequested(),)

            async def it_refuses_a_where_returning_a_non_coroutine_awaitable():
                class AwaitableFlag:
                    def __await__(self):
                        if False:
                            yield
                        return True

                thread = await TestThread.start(shop())
                await thread.send(OrderPlaced())

                with pytest.raises(TypeError, match=r"where= returned an awaitable"):
                    await thread.answer(
                        Approved(),
                        to=ApprovalRequested,
                        where=lambda q: AwaitableFlag(),  # type: ignore[arg-type, return-value]
                    )

                assert thread.open_questions == (ApprovalRequested(),)

    def describe_the_signals_of_a_run():
        def _value(keyword: str) -> object:
            if keyword == "deadline":
                return time.monotonic() - 1
            signal = asyncio.Event()
            signal.set()
            return signal

        @pytest.mark.parametrize(
            ("keyword", "ending"),
            [
                ("deadline", RunPausedOnDeadline),
                ("pause_on", RunPausedOnSignal),
                ("stop_on", CancelledOnSignal),
            ],
        )
        async def it_passes_each_keyword_of_send(keyword: str, ending: type[Event]):
            thread = await TestThread.start(shop())

            await thread.send(PaymentTaken(), **{keyword: _value(keyword)})

            assert thread.log.latest(ending) is not None

        @pytest.mark.parametrize(
            ("keyword", "ending"),
            [("deadline", RunPausedOnDeadline), ("pause_on", RunPausedOnSignal)],
        )
        async def it_passes_each_keyword_of_answer(keyword: str, ending: type[Event]):
            thread = await TestThread.start(shop())
            await thread.send(OrderPlaced(total=40))

            await thread.answer(Approved(), **{keyword: _value(keyword)})

            assert thread.log.latest(ending) is not None

        async def it_passes_stop_on_of_answer():
            thread = await TestThread.start(shop())
            await thread.send(OrderPlaced(total=40))

            with pytest.raises(ResumeStoppedError):
                await thread.answer(Approved(), stop_on=_value("stop_on"))

    def describe_a_run_that_is_active():
        async def it_refuses_a_second_send_or_answer():
            started, finish = asyncio.Event(), asyncio.Event()

            @on(OrderPlaced)
            async def reserve(event: OrderPlaced) -> StockReserved:
                started.set()
                await asyncio.wait_for(finish.wait(), 1)
                return StockReserved()

            thread = await TestThread.start(graph_of(reserve, send_receipt))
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

    def describe_open_questions():
        def when_two_handlers_ask_in_one_round():
            def _two_questions() -> EventGraph:
                @on(OrderPlaced)
                def ask_address(event: OrderPlaced) -> AddressRequested:
                    return AddressRequested()

                @on(Approved)
                def ship(event: Approved) -> StockReserved:
                    return StockReserved()

                @on(AddressGiven)
                def note(event: AddressGiven) -> InvoiceDrafted:
                    return InvoiceDrafted()

                return graph_of(ask_approval, ask_address, ship, note)

            async def it_holds_each_question_as_a_tuple_in_registration_order():
                thread = await TestThread.start(_two_questions())

                await thread.send(OrderPlaced())

                assert isinstance(thread.open_questions, tuple)
                assert thread.open_questions == (
                    ApprovalRequested(),
                    AddressRequested(),
                )

            def when_the_answer_gives_no_selector():
                async def it_adds_to_and_open_questions_to_the_error_of_langgraph():
                    thread = await TestThread.start(_two_questions())
                    await thread.send(OrderPlaced())

                    with pytest.raises(
                        RuntimeError, match="multiple pending"
                    ) as raised:
                        await thread.answer(Approved())

                    assert raised.value.__notes__ == [
                        "Pass to= with the class of one open question. "
                        "Add where= when two questions share a class. "
                        "Open questions: "
                        "(ApprovalRequested(draft='', total=0), AddressRequested())."
                    ]

                async def it_names_both_open_questions_after_a_failed_read(
                    monkeypatch,
                ):
                    graph = _two_questions()
                    thread = await TestThread.start(graph)
                    real_aget_state = graph.compiled.aget_state
                    failed = False

                    async def flaky_aget_state(*args: object, **kwargs: object):
                        nonlocal failed
                        snapshot = await real_aget_state(*args, **kwargs)
                        if snapshot.interrupts and not failed:
                            failed = True
                            raise ConnectionError("store down")
                        return snapshot

                    monkeypatch.setattr(graph.compiled, "aget_state", flaky_aget_state)

                    with pytest.raises(ConnectionError, match="store down"):
                        await thread.send(OrderPlaced())
                    assert thread.open_questions == ()

                    with pytest.raises(
                        RuntimeError, match="multiple pending"
                    ) as raised:
                        await thread.answer(Approved())

                    assert raised.value.__notes__ == [
                        "Pass to= with the class of one open question. "
                        "Add where= when two questions share a class. "
                        "Open questions: "
                        "(ApprovalRequested(draft='', total=0), AddressRequested())."
                    ]

            def when_each_answer_selects_by_type():
                async def it_runs_the_handlers_after_the_last_answer():
                    thread = await TestThread.start(_two_questions())
                    await thread.send(OrderPlaced())

                    await thread.answer(Approved(), to=ApprovalRequested)
                    assert thread.open_questions == (AddressRequested(),)
                    assert not thread.log.has(StockReserved)
                    await thread.answer(
                        AddressGiven(street="Main"), to=AddressRequested
                    )

                    assert thread.open_questions == ()
                    assert thread.log.has(StockReserved)
                    assert thread.log.has(InvoiceDrafted)
                    assert thread.log.count(Resumed) == 2

                @pytest.mark.parametrize(
                    "order",
                    [
                        (ApprovalRequested, AddressRequested),
                        (AddressRequested, ApprovalRequested),
                    ],
                )
                async def it_gives_one_final_log_for_each_order_of_the_answers(
                    order: tuple[type[Interrupted], type[Interrupted]],
                ):
                    answers: dict[type[Interrupted], Event] = {
                        ApprovalRequested: Approved(),
                        AddressRequested: AddressGiven(street="Main"),
                    }
                    thread = await TestThread.start(_two_questions())
                    await thread.send(OrderPlaced())

                    for question_type in order:
                        await thread.answer(answers[question_type], to=question_type)

                    assert names(thread) == [
                        "OrderPlaced",
                        "AddressRequested",
                        "AddressGiven",
                        "Resumed",
                        "ApprovalRequested",
                        "Approved",
                        "Resumed",
                        "InvoiceDrafted",
                        "StockReserved",
                    ]

            def when_no_open_question_matches_to():
                async def it_refuses_and_names_the_open_questions():
                    thread = await TestThread.start(_two_questions())
                    await thread.send(OrderPlaced())

                    with pytest.raises(
                        ValueError,
                        match=r"to=CountRequested.*ApprovalRequested.*AddressRequested",
                    ):
                        await thread.answer(CountGiven(count=1), to=CountRequested)

                    assert len(thread.open_questions) == 2

                def when_its_question_has_its_answer():
                    async def it_refuses():
                        thread = await TestThread.start(_two_questions())
                        await thread.send(OrderPlaced())
                        await thread.answer(Approved(), to=ApprovalRequested)

                        with pytest.raises(
                            ValueError,
                            match=r"to=ApprovalRequested.*AddressRequested",
                        ):
                            await thread.answer(Approved(), to=ApprovalRequested)

        def when_two_handlers_ask_one_question_type_for_different_values():
            def _same_type_questions() -> EventGraph:
                @on(OrderPlaced)
                def ask_a(event: OrderPlaced) -> CountRequested:
                    return CountRequested(sku="a")

                @on(OrderPlaced)
                def ask_b(event: OrderPlaced) -> CountRequested:
                    return CountRequested(sku="b")

                @on(OrderPlaced)
                def ask_address(event: OrderPlaced) -> AddressRequested:
                    return AddressRequested()

                return graph_of(ask_a, ask_b, ask_address)

            async def it_answers_each_question_by_where():
                thread = await TestThread.start(_same_type_questions())
                await thread.send(OrderPlaced())

                await thread.answer(
                    CountGiven(count=1),
                    to=CountRequested,
                    where=lambda q: q.sku == "a",
                )
                assert thread.open_questions == (
                    CountRequested(sku="b"),
                    AddressRequested(),
                )
                await thread.answer(
                    CountGiven(count=2),
                    to=Interrupted,
                    where=lambda q: q == CountRequested(sku="b"),
                )
                assert thread.open_questions == (AddressRequested(),)
                await thread.answer(AddressGiven(street="Main"), to=AddressRequested)

                assert thread.open_questions == ()
                assert sorted(e.count for e in thread.log.filter(CountGiven)) == [1, 2]

            async def it_refuses_to_given_alone_and_asks_for_where():
                thread = await TestThread.start(_same_type_questions())
                await thread.send(OrderPlaced())

                with pytest.raises(
                    ValueError,
                    match=(
                        r"to=CountRequested.*2 open questions"
                        r".*sku='a'.*sku='b'.*where="
                    ),
                ):
                    await thread.answer(CountGiven(count=1), to=CountRequested)

            async def it_refuses_where_matching_two_questions():
                thread = await TestThread.start(_same_type_questions())
                await thread.send(OrderPlaced())

                with pytest.raises(
                    ValueError,
                    match=r"to=CountRequested.*where=.*2 open questions.*Narrow where=",
                ):
                    await thread.answer(
                        CountGiven(count=1),
                        to=CountRequested,
                        where=lambda q: q.sku in {"a", "b"},
                    )

            async def it_refuses_where_matching_no_question():
                thread = await TestThread.start(_same_type_questions())
                await thread.send(OrderPlaced())

                with pytest.raises(
                    ValueError,
                    match=r"to=CountRequested.*where=.*sku='a'.*sku='b'.*Adjust where=",
                ):
                    await thread.answer(
                        CountGiven(count=1),
                        to=CountRequested,
                        where=lambda q: q.sku == "z",
                    )

        def when_a_question_is_a_subclass():
            async def it_matches_by_parent_class():
                @on(OrderPlaced)
                def ask_urgent(event: OrderPlaced) -> UrgentApprovalRequested:
                    return UrgentApprovalRequested(total=500, reason="sla")

                @on(OrderPlaced)
                def ask_address(event: OrderPlaced) -> AddressRequested:
                    return AddressRequested()

                thread = await TestThread.start(graph_of(ask_urgent, ask_address))
                await thread.send(OrderPlaced())

                await thread.answer(Approved(), to=ApprovalRequested)

                assert thread.open_questions == (AddressRequested(),)

            async def it_refuses_ambiguous_parent_and_allows_narrowing():
                @on(OrderPlaced)
                def ask_urgent(event: OrderPlaced) -> UrgentApprovalRequested:
                    return UrgentApprovalRequested(total=500, reason="sla")

                thread = await TestThread.start(graph_of(ask_approval, ask_urgent))
                await thread.send(OrderPlaced(total=40))

                with pytest.raises(
                    ValueError,
                    match=(
                        r"2 open questions.*more specific Interrupted subclass"
                        r" as to=, or pass where="
                    ),
                ):
                    await thread.answer(Approved(), to=ApprovalRequested)

                await thread.answer(Approved(), to=UrgentApprovalRequested)
                assert thread.open_questions == (ApprovalRequested(total=40),)
                await thread.answer(
                    Approved(),
                    to=ApprovalRequested,
                    where=lambda q: type(q) is ApprovalRequested,
                )
                assert thread.open_questions == ()

        def when_a_Scatter_gives_two_events_to_each_of_two_asking_handlers():
            async def it_answers_each_question_by_type():
                @on(OrderPlaced)
                def split(event: OrderPlaced) -> Scatter[ItemAdded]:
                    return Scatter([ItemAdded(sku="a"), ItemAdded(sku="b")])

                @on(ItemAdded)
                def ask_count(event: ItemAdded) -> CountRequested:
                    return CountRequested(sku=event.sku)

                @on(ItemAdded)
                def ask_address(event: ItemAdded) -> AddressRequested:
                    return AddressRequested()

                thread = await TestThread.start(graph_of(split, ask_count, ask_address))
                await thread.send(OrderPlaced())
                assert thread.open_questions == (
                    CountRequested(sku="a"),
                    AddressRequested(),
                )

                await thread.answer(CountGiven(count=1), to=CountRequested)

                assert thread.open_questions == (
                    CountRequested(sku="b"),
                    AddressRequested(),
                )

                await thread.answer(CountGiven(count=2), to=CountRequested)
                assert thread.open_questions == (AddressRequested(),)
                await thread.answer(AddressGiven(street="a"), to=AddressRequested)
                assert thread.open_questions == (AddressRequested(),)
                await thread.answer(AddressGiven(street="b"), to=AddressRequested)

                assert thread.open_questions == ()
                assert list(thread.log.filter(CountGiven)) == [
                    CountGiven(count=1),
                    CountGiven(count=2),
                ]
                assert list(thread.log.filter(AddressGiven)) == [
                    AddressGiven(street="a"),
                    AddressGiven(street="b"),
                ]

        def when_a_namespace_Command_asks():
            async def it_holds_the_question_event():
                graph = EventGraph.from_namespaces(Desk, checkpointer=InMemorySaver())
                thread = await TestThread.start(graph)

                await thread.send(Desk.Ask())

                assert thread.open_questions == (Desk.Ask.Requested(),)

        def when_the_handler_has_a_node_name():
            async def it_ignores_the_node_name_in_open_questions():
                @on(OrderPlaced, node_name="approval_v1")
                def ask(event: OrderPlaced) -> ApprovalRequested:
                    return ApprovalRequested(total=event.total)

                thread = await TestThread.start(graph_of(ask))

                await thread.send(OrderPlaced(total=1))

                assert thread.open_questions == (ApprovalRequested(total=1),)

        def when_two_open_questions_are_equal():
            async def it_refuses_duplicate_registrations_of_one_handler():
                thread = await TestThread.start(graph_of(ask_approval, ask_approval))

                with pytest.raises(
                    NotImplementedError,
                    match=(
                        r"equal.*ApprovalRequested\(draft='', total=1\)"
                        r".*Interrupted subclass.*EventGraph\.resume"
                    ),
                ):
                    await thread.send(OrderPlaced(total=1))

                assert thread.open_questions == ()

            async def it_refuses_equal_questions_holding_unhashable_fields():
                @on(OrderPlaced)
                def first(event: OrderPlaced) -> TagsRequested:
                    return TagsRequested(tags=["a"])

                @on(OrderPlaced)
                def second(event: OrderPlaced) -> TagsRequested:
                    return TagsRequested(tags=["a"])

                thread = await TestThread.start(graph_of(first, second))

                with pytest.raises(
                    NotImplementedError,
                    match=r"equal.*TagsRequested\(tags=\['a'\]\)",
                ):
                    await thread.send(OrderPlaced())

                assert thread.open_questions == ()

        def when_a_handler_raises_in_the_round_of_a_refused_question():
            async def it_adds_the_refusal_to_the_error_of_the_handler():
                @on(OrderPlaced)
                def ask(event: OrderPlaced) -> Approved:
                    return Approved(by=interrupt("who?"))

                @on(OrderPlaced)
                def charge(event: OrderPlaced) -> PaymentTaken:
                    raise CardDeclinedError("no funds")

                thread = await TestThread.start(graph_of(ask, charge))

                with pytest.raises(CardDeclinedError, match="no funds") as raised:
                    await thread.send(OrderPlaced())

                assert any("Return an Interrupted" in n for n in raised.value.__notes__)

        def when_the_read_after_an_error_fails():
            async def it_raises_the_error_of_the_handler(monkeypatch):
                async def lost(*args: object) -> None:
                    raise ConnectionError("store down")

                @on(OrderPlaced)
                def charge(event: OrderPlaced) -> PaymentTaken:
                    monkeypatch.setattr(graph.compiled, "aget_state", lost)
                    raise CardDeclinedError("no funds")

                graph = graph_of(charge)
                thread = await TestThread.start(graph)

                with pytest.raises(CardDeclinedError, match="no funds") as raised:
                    await thread.send(OrderPlaced())

                assert any("store down" in n for n in raised.value.__notes__)

        def when_an_answer_opens_a_refused_question():
            async def _answered() -> TestThread:
                @on(Approved)
                def ask_who(event: Approved) -> PaymentTaken:
                    return PaymentTaken(reference=interrupt("who?"))

                thread = await TestThread.start(graph_of(ask_approval, ask_who))
                await thread.send(OrderPlaced(total=5))
                with pytest.raises(NotImplementedError, match="Return an Interrupted"):
                    await thread.answer(Approved())
                return thread

            async def it_keeps_the_question_and_the_log_of_one_moment():
                thread = await _answered()

                assert thread.open_questions == (ApprovalRequested(total=5),)
                assert names(thread) == ["OrderPlaced"]

            async def it_refuses_a_later_answer_before_it_runs():
                thread = await _answered()

                with pytest.raises(
                    NotImplementedError, match="Return an Interrupted"
                ) as raised:
                    await thread.answer(Approved())

                assert raised.value.__context__ is None

        def when_a_handler_calls_the_interrupt_of_langgraph():
            async def it_refuses_a_payload_that_is_no_Interrupted():
                @on(OrderPlaced)
                def ask(event: OrderPlaced) -> Approved:
                    return Approved(by=interrupt("who?"))

                thread = await TestThread.start(graph_of(ask))

                with pytest.raises(NotImplementedError, match="Return an Interrupted"):
                    await thread.send(OrderPlaced())

            async def it_refuses_a_later_send_before_it_runs():
                @on(OrderPlaced)
                def ask(event: OrderPlaced) -> Approved:
                    return Approved(by=interrupt("who?"))

                thread = await TestThread.start(graph_of(ask, send_receipt))
                with suppress(NotImplementedError):
                    await thread.send(OrderPlaced())

                with pytest.raises(
                    NotImplementedError, match="Return an Interrupted"
                ) as raised:
                    await thread.send(PaymentTaken())

                assert raised.value.__context__ is None

            async def it_gives_each_answer_to_its_call():
                @on(OrderPlaced)
                def ask(event: OrderPlaced) -> CountGiven:
                    first = interrupt(CountRequested(sku="a"))
                    second = interrupt(CountRequested(sku="b"))
                    return CountGiven(count=first.count - second.count)

                thread = await TestThread.start(graph_of(ask))

                await thread.send(OrderPlaced())
                assert thread.open_questions == (CountRequested(sku="a"),)
                await thread.answer(CountGiven(count=5))
                assert thread.open_questions == (CountRequested(sku="b"),)
                await thread.answer(CountGiven(count=2))

                assert list(thread.log)[1:] == [CountGiven(count=3)]

            def when_the_handler_catches_the_first():
                async def it_takes_the_next_question():
                    @on(OrderPlaced)
                    def ask(event: OrderPlaced) -> CountRequested:
                        with suppress(Exception):
                            interrupt(CountRequested(sku="a"))
                        return CountRequested(sku="b")

                    thread = await TestThread.start(graph_of(ask))

                    await thread.send(OrderPlaced())

                    assert thread.open_questions == (CountRequested(sku="b"),)

        def when_a_nested_langgraph_graph_asks():
            def _nested(*nodes: str) -> EventGraph:
                def node(state: NestedState) -> NestedState:
                    return {"by": interrupt(ApprovalRequested()).by}

                inner = StateGraph(NestedState)
                for name in nodes:
                    inner.add_node(name, node)
                    inner.add_edge(START, name)
                nested = inner.compile()

                @on(OrderPlaced)
                async def ask(event: OrderPlaced) -> Approved:
                    return Approved(by=(await nested.ainvoke({"by": ""}))["by"])

                return graph_of(ask)

            async def it_waits_for_the_answer():
                thread = await TestThread.start(_nested("a"))

                await thread.send(OrderPlaced())
                await thread.answer(Approved(by="ann"))

                assert thread.log.latest(Approved) == Approved(by="ann")

            def when_two_nodes_of_the_nested_graph_ask():
                async def it_refuses_two_equal_questions():
                    thread = await TestThread.start(_nested("a", "b"))

                    with pytest.raises(
                        NotImplementedError, match=r"equal.*ApprovalRequested"
                    ):
                        await thread.send(OrderPlaced())

                    assert thread.open_questions == ()

                async def it_answers_two_distinct_questions():
                    class PairState(TypedDict):
                        a: int
                        b: int

                    def make_node(sku: str):
                        def node(state: PairState) -> dict[str, int]:
                            return {sku: interrupt(CountRequested(sku=sku)).count}

                        return node

                    inner = StateGraph(PairState)
                    inner.add_node("a", make_node("a"))
                    inner.add_node("b", make_node("b"))
                    inner.add_edge(START, "a")
                    inner.add_edge(START, "b")
                    nested = inner.compile()

                    @on(OrderPlaced)
                    async def ask(event: OrderPlaced) -> CountGiven:
                        res = await nested.ainvoke({"a": 0, "b": 0})
                        return CountGiven(count=res["a"] + res["b"])

                    thread = await TestThread.start(graph_of(ask))
                    await thread.send(OrderPlaced())
                    assert set(thread.open_questions) == {
                        CountRequested(sku="a"),
                        CountRequested(sku="b"),
                    }

                    await thread.answer(
                        CountGiven(count=1),
                        to=CountRequested,
                        where=lambda q: q.sku == "a",
                    )
                    assert thread.open_questions == (CountRequested(sku="b"),)
                    await thread.answer(
                        CountGiven(count=2),
                        to=CountRequested,
                        where=lambda q: q.sku == "b",
                    )
                    assert thread.open_questions == ()
                    assert thread.log.latest(CountGiven) == CountGiven(count=3)

    def describe_a_handler_that_raises():
        def when_no_raises_declares_the_exception():
            async def it_keeps_the_cause_of_the_exception_beside_a_sibling():
                @on(OrderPlaced)
                def take_payment(event: OrderPlaced) -> PaymentTaken:
                    raise CardDeclinedError("declined") from KeyError("card")

                thread = await TestThread.start(graph_of(take_payment, reserve_stock))

                with pytest.raises(CardDeclinedError) as raised:
                    await thread.send(OrderPlaced())

                assert isinstance(raised.value.__cause__, KeyError)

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

                thread = await TestThread.start(graph_of(reserve_stock, charge, wait))

                with pytest.raises(CardDeclinedError, match="no funds"):
                    await thread.send(OrderPlaced())

                assert names(thread) == ["OrderPlaced", "StockReserved"]
                assert finished == []

            async def it_takes_the_next_event():
                @on(OrderPlaced)
                def charge(event: OrderPlaced) -> PaymentTaken:
                    raise CardDeclinedError("no funds")

                thread = await TestThread.start(graph_of(charge, send_receipt))

                with pytest.raises(CardDeclinedError):
                    await thread.send(OrderPlaced())
                await thread.send(PaymentTaken(reference="cash"))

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

                    thread = await TestThread.start(graph_of(ask_approval, charge))
                    broken.append(True)

                    with pytest.raises(CardDeclinedError):
                        await thread.send(OrderPlaced())
                    assert thread.open_questions == (ApprovalRequested(),)
                    await thread.answer(Approved())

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

                    thread = await TestThread.start(graph_of(wait, charge))

                    with pytest.raises(CardDeclinedError):
                        await thread.send(OrderPlaced())
                    await thread.answer(Approved())

                    assert started == ["charge", "wait", "charge", "wait"]

            def when_an_earlier_round_finished():
                async def it_keeps_the_earlier_round():
                    @on(PaymentTaken)
                    def ship(event: PaymentTaken) -> ReceiptSent:
                        raise CardDeclinedError("no funds")

                    @on(OrderPlaced)
                    def charge(event: OrderPlaced) -> PaymentTaken:
                        return PaymentTaken(reference="r1")

                    thread = await TestThread.start(graph_of(charge, ship))

                    with pytest.raises(CardDeclinedError):
                        await thread.send(OrderPlaced())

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

                    thread = await TestThread.start(graph_of(charge))

                    await thread.send(OrderPlaced())
                    with pytest.raises(CardDeclinedError):
                        await thread.answer(Approved(by="ann"))
                    assert thread.open_questions == (ApprovalRequested(),)
                    await thread.answer(Approved(by="bob"))

                    assert [e.by for e in thread.log.filter(Approved)] == ["bob"]

                async def it_adds_no_selector_note_to_a_handler_RuntimeError():
                    @on(Approved)
                    def fail(event: Approved) -> PaymentTaken:
                        raise RuntimeError("boom")

                    thread = await TestThread.start(graph_of(ask_approval, fail))
                    await thread.send(OrderPlaced())

                    with pytest.raises(RuntimeError, match="boom") as raised:
                        await thread.answer(Approved())

                    assert not any(
                        "to=" in n for n in getattr(raised.value, "__notes__", [])
                    )

    def describe_a_cancelled_send():
        @on(OrderPlaced)
        async def _wait(event: OrderPlaced) -> InvoiceDrafted:
            await asyncio.sleep(5)
            return InvoiceDrafted()

        def when_two_handlers_run():
            async def it_raises_and_keeps_the_result_of_each_handler():
                thread = await TestThread.start(graph_of(_wait, reserve_stock))

                with pytest.raises(TimeoutError):
                    await asyncio.wait_for(thread.send(OrderPlaced()), 0.5)

                assert names(thread) == ["OrderPlaced", "Cancelled", "StockReserved"]
