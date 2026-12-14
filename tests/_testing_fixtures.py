"""The events, the handlers and the graphs that the ``test_testing*`` modules share."""

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver

from langgraph_events import (
    Event,
    EventGraph,
    EventLog,
    Halted,
    IntegrationEvent,
    Interrupted,
    Invariant,
    on,
)
from langgraph_events.testing import TestThread

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable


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


async def run_flow(
    build: Callable[[], EventGraph],
    flow: Callable[[TestThread], Awaitable[None]],
    **options: Any,
) -> TestThread:
    """Run *flow* on a new thread of a new graph."""
    thread = TestThread(build(), **options)
    await flow(thread)
    return thread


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
