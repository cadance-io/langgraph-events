# Testing

`langgraph_events.testing` runs one behaviour of a graph in a test. A behaviour starts at an event. It ends when the thread waits for an answer, or when no handler matches.

Import it only in tests. The package has no dependency on pytest. Its methods are `async`, so a pytest suite needs a plugin such as `pytest-asyncio`.

## The example

```python
from dataclasses import dataclass

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from langgraph_events import EventGraph, EventLog, IntegrationEvent, Interrupted, on
from langgraph_events.testing import InProcess, OnLangGraph, TestThread


class OrderPlaced(IntegrationEvent):
    total: float


class ApprovalRequested(Interrupted):
    total: float


class Approved(IntegrationEvent):
    pass


class PaymentTaken(IntegrationEvent):
    reference: str


class ReceiptSent(IntegrationEvent):
    text: str


class Payments:
    def __init__(self) -> None:
        self.charged: list[float] = []

    async def charge(self, total: float) -> str:
        self.charged.append(total)
        return f"pay-{len(self.charged)}"


@dataclass
class Services:
    payments: Payments


@on(OrderPlaced)
def ask_approval(event: OrderPlaced) -> ApprovalRequested:
    return ApprovalRequested(total=event.total)


@on(Approved)
async def take_payment(
    event: Approved, log: EventLog, payments: Payments
) -> PaymentTaken:
    order = log.latest(OrderPlaced)
    return PaymentTaken(reference=await payments.charge(order.total))


@on(PaymentTaken)
def send_receipt(event: PaymentTaken) -> ReceiptSent:
    return ReceiptSent(text=f"Paid: {event.reference}")


async def test_an_approved_order_is_paid():
    payments = Payments()
    graph = EventGraph(
        [ask_approval, take_payment, send_receipt], services=Services(payments)
    )
    thread = TestThread(graph)

    await thread.send(OrderPlaced(total=40))
    assert thread.open_question == ApprovalRequested(total=40)

    await thread.answer(Approved())
    assert payments.charged == [40]
    assert thread.log.latest(ReceiptSent) == ReceiptSent(text="Paid: pay-1")
```

| Member | Gives |
|---|---|
| `await thread.send(event)` | Runs until the thread waits or ends. It raises while a question is open |
| `await thread.answer(event)` | Answers the open question, and runs until the thread waits or ends. It raises when no question is open |
| `thread.open_question` | The `Interrupted` that the thread waits on, or `None` |
| `thread.log` | The `EventLog`, with the causes |
| `thread.state` | The value of each reducer and each `Derived`, by name |

Each `TestThread` is a new thread. Two threads of one graph share no state. They share the services of the graph.

`thread_id=` sets the `thread_id` in the config of each handler. Without it, each thread gets a new id. When the checkpointer already holds the thread, the first `send()` on `OnLangGraph()` raises. `InProcess()` does not read the checkpointer, so it starts an empty thread.

## The three choices

A test chooses how much of the application is real.

| Choice | Where | Example |
|---|---|---|
| The handlers | The first argument of `EventGraph` | `[take_payment]` for one handler, or each handler of the flow |
| The services | `services=` of `EventGraph` | A fake `Payments`, or the real one |
| What runs them | `engine=` of `TestThread` | `InProcess()` or `OnLangGraph()` |

The test body does not change when the engine changes:

```python
@pytest.mark.parametrize("engine", [InProcess(), OnLangGraph()], ids=repr)
async def test_a_payment_gives_a_receipt(engine):
    graph = EventGraph([send_receipt], checkpointer=InMemorySaver())
    thread = TestThread(graph, engine=engine)

    await thread.send(PaymentTaken(reference="pay-1"))

    assert thread.log.latest(ReceiptSent) == ReceiptSent(text="Paid: pay-1")
```

| Engine | What it does |
|---|---|
| `InProcess()` | The default. A plain loop runs the handlers, the reducers, the invariants and the retries of the library. It stores no checkpoint |
| `OnLangGraph()` | Runs the graph as it was built, with its own checkpointer |

`InMemorySaver` goes into `EventGraph(checkpointer=...)`. `OnLangGraph()` refuses a graph with no checkpointer. `InProcess()` needs none. When the graph has one, `InProcess()` uses only its serde.

## Start in the middle

`history=` gives events that already happened. They fill the log and the reducers. No handler runs for them, and each one has no cause.

```python
async def test_an_approval_charges_the_total_of_the_order():
    payments = Payments()
    graph = EventGraph([take_payment], services=Services(payments))
    thread = TestThread(graph, history=[OrderPlaced(total=40)])

    await thread.send(Approved())

    assert payments.charged == [40]
```

WARNING: `history` can hold a log that no run of the graph gives. The test then passes on a state that the application never reaches. Copy the events from a real log, or cover the path from the first event with one other test.

A value in `history` that the serde cannot save raises. `InProcess()` raises when the test builds the `TestThread`. `OnLangGraph()` raises at the first `send()`.

`history` opens no question. A thread waits only after a handler asked.

## What the save check covers

A checkpointer saves each event. An event that it cannot save fails in production only. So `InProcess()` saves and loads in memory what a test or a handler gives to the checkpointer:

| Value | Saved |
|---|---|
| An event, a question or an answer | Before the next handler runs |
| What one handler adds to a reducer | Before the next handler runs |
| The merged value of a reducer | At the end of the `send()` or the `answer()` |

The test then reads the loaded copies. The check uses the serde of the checkpointer of the graph. For a graph with no checkpointer, it uses `graph.topology.serde()`.

```python
class PhotoAdded(IntegrationEvent):
    read: object


async def test_a_function_is_no_event_value():
    thread = TestThread(EventGraph([send_receipt]))

    with pytest.raises(TypeError, match="not msgpack serializable"):
        await thread.send(PhotoAdded(read=lambda: b""))
```

`InProcess(save_check=False)` turns the check off. The log then holds the objects that the handlers returned, not their loaded copies.

## What the plain loop does not check

Keep some tests on `OnLangGraph()` or on the production checkpointer for these points:

- The database of the checkpointer, and a checkpoint that an older release stored.
- The stream: `astream_events()`, its frames and the AG-UI adapter. A custom event goes nowhere.
- `deadline=`, `pause_on=` and `stop_on=`. `TestThread` has no argument for them on either engine.
- The LangGraph entries in the config of a handler, such as `metadata["langgraph_step"]`. The config holds the `thread_id`.
- A reducer that changes its stored value in place. LangGraph can then count an event two times.
- `recursion_limit=`. `InProcess()` refuses a graph that sets it.

## What a TestThread refuses

Both engines refuse these cases with an error that names the next step:

- `send()` while a question is open, and `answer()` with no open question.
- Two questions open at the same time. `InProcess()` raises when the handlers ask. `OnLangGraph()` raises when the test reads `open_question` or calls `answer()`.
- A question that is not an `Interrupted`, from a call of `langgraph.types.interrupt()`. The two engines raise at the same points as for two questions.
- A value that is not an `Event`.
