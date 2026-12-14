"""Tests for ``langgraph_events.testing``.

Each behaviour runs on both engines. :func:`on_each_engine` fails when the events,
the causes, the state or the open question differ.
"""

import asyncio
import re
import subprocess
import sys
from dataclasses import dataclass, field
from inspect import signature
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, TypedDict

import pytest
from conftest import Order
from langchain_core.runnables import (
    RunnableConfig,  # noqa: TC002 - the handler annotation resolves at graph build
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import START, StateGraph
from langgraph.store.base import (
    BaseStore,  # noqa: TC002 - the handler annotation resolves at graph build
)
from langgraph.store.memory import InMemoryStore
from langgraph.types import interrupt

from langgraph_events import (
    Cause,
    Derived,
    Event,
    EventGraph,
    EventLog,
    FoldReducer,
    Halted,
    HandlerRaised,
    HandlerRetried,
    IntegrationEvent,
    Interrupted,
    Invariant,
    InvariantViolated,
    MaxRoundsExceeded,
    Reducer,
    Resumed,
    RetryPolicy,
    RunScoped,
    ScalarReducer,
    Scatter,
    aemit_custom,
    emit_custom,
    on,
)
from langgraph_events.testing import InProcess, OnLangGraph, TestThread

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

type Engine = InProcess | OnLangGraph

ENGINES: list[Engine] = [InProcess(), InProcess(save_check=False), OnLangGraph()]
COMPARED: list[Engine] = [InProcess(), OnLangGraph()]
"""Without the save check, the log keeps each live value, such as an exception.
LangGraph shows the loaded one."""


class OrderPlaced(IntegrationEvent):
    total: float = 0
    items: list[str] = field(default_factory=list)


class StockReserved(IntegrationEvent):
    pass


class InvoiceDrafted(IntegrationEvent):
    pass


class Approved(IntegrationEvent):
    by: str = ""


class PaymentTaken(IntegrationEvent):
    reference: str = ""


class ReceiptSent(IntegrationEvent):
    text: str = ""


class ItemAdded(IntegrationEvent):
    sku: str


class ItemCounted(IntegrationEvent):
    sku: str
    count: int


class CountGiven(IntegrationEvent):
    count: int


class AddressGiven(IntegrationEvent):
    street: str


class NoteAdded(IntegrationEvent):
    payload: Any = None


class ItemNoted(IntegrationEvent):
    payload: Any = None


class ShopClosed(Halted):
    pass


class ApprovalRequested(Interrupted):
    total: float = 0


class AddressRequested(Interrupted):
    pass


class CountRequested(Interrupted):
    sku: str


class NoteRequested(Interrupted):
    payload: Any = None


class CardDeclinedError(Exception):
    pass


class NestedState(TypedDict):
    by: str


@dataclass(frozen=True)
class Unreserved(Invariant):
    pass


class Plain:
    """A value that the serde of the library refuses, and pickle stores."""

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Plain)

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return "Plain()"


class Payments:
    def __init__(self) -> None:
        self.charged: list[float] = []

    async def charge(self, total: float) -> str:
        self.charged.append(total)
        return f"pay-{len(self.charged)}"


@dataclass
class Services:
    payments: Payments


class Counter:
    """A service that the handlers of one round share."""

    def __init__(self) -> None:
        self.calls = 0

    def next(self) -> int:
        self.calls += 1
        return self.calls


@dataclass
class Counters:
    payments: Counter


@on(OrderPlaced)
def ask_approval(event: OrderPlaced) -> ApprovalRequested:
    return ApprovalRequested(total=event.total)


@on(OrderPlaced)
def reserve_stock(event: OrderPlaced) -> StockReserved:
    return StockReserved()


@on(OrderPlaced)
async def draft_invoice(event: OrderPlaced) -> InvoiceDrafted:
    await asyncio.sleep(0.001)
    return InvoiceDrafted()


@on(Approved)
async def take_payment(
    event: Approved, log: EventLog, payments: Payments
) -> PaymentTaken:
    order = log.latest(OrderPlaced)
    assert order is not None
    return PaymentTaken(reference=await payments.charge(order.total))


@on(PaymentTaken)
def send_receipt(event: PaymentTaken) -> ReceiptSent:
    return ReceiptSent(text=f"Paid: {event.reference}")


@on(ItemAdded)
def ask_count(event: ItemAdded) -> CountRequested:
    return CountRequested(sku=event.sku)


@on(NoteAdded)
def echo_note(event: NoteAdded) -> ReceiptSent:
    return ReceiptSent(text="noted")


def shop(**options: Any) -> EventGraph:
    """The whole flow: order, approval, payment, receipt."""
    return EventGraph(
        [ask_approval, take_payment, send_receipt],
        services=Services(Payments()),
        checkpointer=InMemorySaver(),
        **options,
    )


def graph_of(*handlers: Any, **options: Any) -> EventGraph:
    return EventGraph(list(handlers), **{"checkpointer": InMemorySaver(), **options})


def names(thread: TestThread) -> list[str]:
    return [type(event).__name__ for event in thread.log]


async def on_each_engine(
    build: Callable[[], EventGraph],
    flow: Callable[[TestThread], Awaitable[None]],
    **options: Any,
) -> TestThread:
    """Run *flow* on a new thread of a new graph per engine, and compare.

    The log is compared by its text, because an exception equals only itself.
    """
    in_process, on_langgraph = [
        TestThread(build(), engine=engine, **options) for engine in COMPARED
    ]
    await flow(in_process)
    await flow(on_langgraph)
    assert repr(list(in_process.log)) == repr(list(on_langgraph.log))
    assert repr(in_process.log.causes) == repr(on_langgraph.log.causes)
    assert in_process.state == on_langgraph.state
    assert in_process.open_question == on_langgraph.open_question
    return in_process


def sending(*events: Event) -> Callable[[TestThread], Awaitable[None]]:
    async def flow(thread: TestThread) -> None:
        for event in events:
            await thread.send(event)

    return flow


def sending_new(event_type: type[Event]) -> Callable[[TestThread], Awaitable[None]]:
    """Send an event that no other thread holds."""

    async def flow(thread: TestThread) -> None:
        await thread.send(event_type())

    return flow


def _totals() -> Reducer[OrderPlaced, float]:
    return Reducer[OrderPlaced, float](
        name="totals", event_type=OrderPlaced, fn=lambda e: [e.total]
    )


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
                    await asyncio.wait_for(thread.send(OrderPlaced()), 0.05)

                thread = await on_each_engine(lambda: graph_of(_wait), flow)

                assert names(thread) == ["OrderPlaced", "Cancelled"]

        def when_two_handlers_run():
            async def it_raises_and_keeps_the_result_of_each_handler_in_process():
                thread = TestThread(graph_of(_wait, reserve_stock))

                with pytest.raises(TimeoutError):
                    await asyncio.wait_for(thread.send(OrderPlaced()), 0.05)

                assert names(thread) == ["OrderPlaced", "Cancelled", "StockReserved"]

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


@dataclass
class Owner:
    name: str


def describe_InProcess():
    def describe_save_check():
        def _unsaved() -> Any:
            return lambda: None

        async def _returned(engine: Engine) -> None:
            @on(OrderPlaced)
            def note(event: OrderPlaced) -> NoteAdded:
                return NoteAdded(payload=_unsaved())

            await TestThread(graph_of(note), engine=engine).send(OrderPlaced())

        async def _sent(engine: Engine) -> None:
            thread = TestThread(graph_of(echo_note), engine=engine)
            await thread.send(NoteAdded(payload=_unsaved()))

        async def _asked(engine: Engine) -> None:
            @on(OrderPlaced)
            def ask(event: OrderPlaced) -> NoteRequested:
                return NoteRequested(payload=_unsaved())

            await TestThread(graph_of(ask), engine=engine).send(OrderPlaced())

        async def _answered(engine: Engine) -> None:
            thread = TestThread(graph_of(ask_approval), engine=engine)
            await thread.send(OrderPlaced())
            await thread.answer(NoteAdded(payload=_unsaved()))

        async def _in_history(engine: Engine) -> None:
            history = [NoteAdded(payload=_unsaved())]
            TestThread(graph_of(echo_note), engine=engine, history=history)

        async def _returned_by_a_finished_sibling(engine: Engine) -> None:
            @on(OrderPlaced)
            def note(event: OrderPlaced) -> NoteAdded:
                return NoteAdded(payload=_unsaved())

            graph = graph_of(ask_approval, note)
            await TestThread(graph, engine=engine).send(OrderPlaced())

        async def _answered_a_direct_interrupt(engine: Engine) -> None:
            @on(OrderPlaced)
            def ask(event: OrderPlaced) -> StockReserved:
                interrupt(ApprovalRequested())
                return StockReserved()

            thread = TestThread(graph_of(ask), engine=engine)
            await thread.send(OrderPlaced())
            await thread.answer(NoteAdded(payload=_unsaved()))

        flows = [
            _returned,
            _sent,
            _asked,
            _answered,
            _answered_a_direct_interrupt,
            _in_history,
            _returned_by_a_finished_sibling,
        ]

        @pytest.mark.parametrize("flow", flows)
        @pytest.mark.parametrize("engine", COMPARED, ids=repr)
        async def it_refuses_an_event_that_the_serde_cannot_save(
            flow: Callable[[Engine], Awaitable[None]], engine: Engine
        ):
            with pytest.raises(TypeError, match="serializable"):
                await flow(engine)

        @pytest.mark.parametrize("engine", COMPARED, ids=repr)
        async def it_refuses_the_event_before_the_next_handler_runs(engine: Engine):
            received: list[Event] = []

            @on(OrderPlaced)
            def note(event: OrderPlaced) -> NoteAdded:
                return NoteAdded(payload=_unsaved())

            @on(NoteAdded)
            def receive(event: NoteAdded) -> None:
                received.append(event)

            thread = TestThread(graph_of(note, receive), engine=engine)

            with pytest.raises(TypeError, match="serializable"):
                await thread.send(OrderPlaced())
            assert received == []
            assert names(thread) == ["OrderPlaced"]

        async def it_names_the_handler_that_gave_the_value():
            with pytest.raises(TypeError) as refused:
                await _returned(InProcess())

            assert "'note'" in "".join(refused.value.__notes__)

        def describe_a_reducer():
            def _reducing(reducer: Any) -> Callable[[], EventGraph]:
                return lambda: graph_of(send_receipt, reducers=[reducer])

            replaced = ScalarReducer[PaymentTaken | ReceiptSent, Any](
                name="last",
                event_type=PaymentTaken | ReceiptSent,
                fn=lambda e: _unsaved() if isinstance(e, PaymentTaken) else "paid",
            )
            folded = FoldReducer[Any, ReceiptSent](
                name="fold",
                event_type=ReceiptSent,
                default_factory=lambda: None,
                fold=lambda state, event: _unsaved(),
            )

            @pytest.mark.parametrize(
                "reducer", [replaced, folded], ids=["last", "fold"]
            )
            @pytest.mark.parametrize("engine", COMPARED, ids=repr)
            async def it_refuses_a_value_that_the_serde_cannot_save(
                reducer: Any, engine: Engine
            ):
                thread = TestThread(_reducing(reducer)(), engine=engine)

                with pytest.raises(TypeError, match="serializable"):
                    await thread.send(PaymentTaken())

            async def it_shows_what_the_seed_merged_after_the_refusal():
                """The seed finished, and the save of the merge failed."""
                shown: list[bool] = []

                async def flow(thread: TestThread) -> None:
                    with pytest.raises(TypeError, match="serializable"):
                        await thread.send(ReceiptSent())
                    shown.append(callable(thread.state["fold"]))

                for engine in COMPARED:
                    await flow(TestThread(_reducing(folded)(), engine=engine))

                assert shown == [True, True]

        async def it_shows_loaded_copies_to_the_test_and_to_a_resumed_handler():
            """The default serde loads an exception as its text."""
            seen: list[Any] = []

            @on(NoteAdded)
            def ask(event: NoteAdded) -> NoteRequested:
                seen.append(type(event.payload))
                return NoteRequested(payload=ValueError("asked"))

            @on(NoteAdded)
            def reply(event: NoteAdded) -> ItemNoted:
                return ItemNoted(payload=ValueError("replied"))

            notes = Reducer[ItemNoted, Any](
                name="notes", event_type=ItemNoted, fn=lambda e: [e.payload]
            )

            async def flow(thread: TestThread) -> None:
                seen.clear()
                await thread.send(NoteAdded(payload=ValueError("sent")))
                assert thread.open_question == NoteRequested(
                    payload="ValueError('asked')"
                )
                assert thread.state == {"notes": ["ValueError('replied')"]}
                await thread.answer(ItemNoted(payload=ValueError("answered")))
                assert seen == [ValueError, str]

            thread = await on_each_engine(
                lambda: graph_of(ask, reply, reducers=[notes]), flow
            )

            assert thread.log.first(NoteAdded) == NoteAdded(
                payload="ValueError('sent')"
            )
            assert [e.payload for e in thread.log.filter(ItemNoted)] == [
                "ValueError('answered')",
                "ValueError('replied')",
            ]
            assert thread.state == {
                "notes": ["ValueError('answered')", "ValueError('replied')"]
            }

        @pytest.mark.parametrize("flow", flows)
        async def it_takes_such_an_event_after_an_opt_out(
            flow: Callable[[Engine], Awaitable[None]],
        ):
            await flow(InProcess(save_check=False))

        async def it_uses_the_serde_of_the_checkpointer():
            def pickling() -> EventGraph:
                serde = JsonPlusSerializer(pickle_fallback=True)
                return graph_of(echo_note, checkpointer=InMemorySaver(serde=serde))

            thread = await on_each_engine(pickling, sending(NoteAdded(payload=Plain())))

            assert thread.log.latest(NoteAdded) == NoteAdded(payload=Plain())

        async def it_falls_back_to_the_serde_of_the_topology():
            thread = TestThread(EventGraph([echo_note]))

            await thread.send(NoteAdded(payload="text"))
            assert thread.log.latest(ReceiptSent) == ReceiptSent(text="noted")

            with pytest.raises(TypeError, match="serializable"):
                await thread.send(NoteAdded(payload=Plain()))

    def describe_recursion_limit():
        async def it_refuses_a_graph_that_sets_one():
            with pytest.raises(ValueError, match="OnLangGraph"):
                TestThread(shop(recursion_limit=9))


def describe_OnLangGraph():
    def when_the_graph_has_no_checkpointer():
        def it_refuses_at_construction():
            with pytest.raises(ValueError, match="InMemorySaver"):
                TestThread(EventGraph([send_receipt]), engine=OnLangGraph())


def describe_the_docs_page():
    async def it_holds_tests_that_pass(monkeypatch: pytest.MonkeyPatch):
        page = Path(__file__).parents[1] / "docs" / "testing.md"
        fences = re.findall(r"```python\n(.*?)```", page.read_text(), re.DOTALL)
        module = ModuleType("docs_testing_page")
        monkeypatch.setitem(sys.modules, module.__name__, module)

        exec("\n".join(fences), module.__dict__)  # noqa: S102 - the code of the page

        tests = [v for k, v in vars(module).items() if k.startswith("test_")]
        assert len(tests) >= 4
        for test in tests:
            for engine in [InProcess(), OnLangGraph()]:
                await (test(engine) if signature(test).parameters else test())


def describe_the_package():
    @pytest.mark.parametrize(
        ("imported", "absent"),
        [
            ("langgraph_events", "langgraph_events.testing"),
            ("langgraph_events.testing", "pytest"),
        ],
    )
    def it_is_imported_by_no_other_part_and_imports_no_pytest(
        imported: str, absent: str
    ):
        code = f"import sys, {imported}; sys.exit({absent!r} in sys.modules)"

        result = subprocess.run([sys.executable, "-c", code], check=False)  # noqa: S603

        assert result.returncode == 0

    def it_gives_pytest_no_class_to_collect():
        assert TestThread.__test__ is False
