# Testing

`langgraph_events.testing` runs one behaviour of a graph in a test. A behaviour starts at an event. It ends when the thread waits for an answer, or when no handler matches.

Import it only in tests. The package has no dependency on pytest. Its methods are `async`, so a pytest suite needs a plugin. The tests on this page need `pytest-asyncio` and this setting in `pyproject.toml`:

```toml
[tool.pytest.ini_options]
asyncio_mode = "auto"
```

Without the setting, put `@pytest.mark.asyncio` on each `async` test.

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

One `send()` or `answer()` of a thread runs at a time. A second one raises `RuntimeError` while the first still runs.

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

A value in `history` that the serde cannot save raises when the test builds the `TestThread`.

`history` opens no question. A thread waits only after a handler asked.

## A state that no event gives

`pre_seed(graph, config, values)` writes reducer values into the stored thread of `config`, with no event. `apre_seed()` is the async version. Both need a graph with a checkpointer:

```python
from langgraph_events import Reducer
from langgraph_events.testing import apre_seed

references = Reducer[PaymentTaken, str](
    name="references", event_type=PaymentTaken, fn=lambda event: [event.reference]
)


async def test_a_payment_keeps_the_stored_references():
    graph = EventGraph(
        [send_receipt], reducers=[references], checkpointer=InMemorySaver()
    )
    config = {"configurable": {"thread_id": "order-1"}}
    await apre_seed(graph, config, {"references": ["pay-0"]})

    await graph.ainvoke(PaymentTaken(reference="pay-1"), config=config)

    stored = (await graph.compiled.aget_state(config)).values
    assert stored["references"] == ["pay-0", "pay-1"]
```

Prefer `history=`. A `TestThread` is a new thread, so it does not start from a pre-seeded one. A pre-seeded value bypasses the event log, so `log.filter()` does not reflect it.

- Each event in `values["events"]` gets a `None` cause.
- A name that is neither `events` nor a stored reducer raises `ValueError`. This includes a `Derived`, because the checkpoint does not store it.
- A thread with an open interrupt raises `ThreadPausedError`. See [A new event on a paused thread](control-flow.md#a-new-event-on-a-paused-thread).

## What the save check covers

With a checkpointer, a thread exists only as saved values between two runs. `InProcess()` keeps this rule in memory:

- Each `send()` and each `answer()` starts from freshly loaded values.
- After each round, the loop saves each channel that the round wrote. A channel holds the log or the value of one reducer.
- What one handler returns is saved as soon as the handler finishes. An answer is saved before the handler runs again.

So a value that the serde cannot save raises before the next round. A note on the error names what gave it: the handler, `answer()`, `events` for a sent event or `history=`, or `__seed__` for a reducer value of a sent event. The test reads loaded copies.

A change in place has the same effect as on LangGraph. When a handler appends to an injected reducer value, no later run sees the change, unless the same run writes that reducer later. A handler that changes a field of its event changes the log, because the end of the round saves the whole log again.

The check uses the serde of the checkpointer of the graph. For a graph with no checkpointer, it uses `graph.topology.serde()`.

```python
class PhotoAdded(IntegrationEvent):
    read: object


async def test_a_function_is_no_event_value():
    thread = TestThread(EventGraph([send_receipt]))

    with pytest.raises(TypeError, match="not msgpack serializable"):
        await thread.send(PhotoAdded(read=lambda: b""))
```

The check saves the whole log after each round, so its time grows with the length of the log.

`InProcess(save_check=False)` gives up this rule. The thread then keeps the live objects, and a test loses three checks:

- A value that the serde cannot save raises nothing.
- The test and a resumed handler read the objects that the handlers returned. They see a tuple where a checkpointer gives a list.
- A change in place stays in the thread. This includes a change to an injected value, and a change that the test makes to `thread.state`.

## What the plain loop does not check

Keep some tests on `OnLangGraph()` or on the production checkpointer for these points:

- The database of the checkpointer, and a checkpoint that an older release stored.
- The stream: `astream_events()`, its frames and the AG-UI adapter. A custom event goes nowhere.
- `deadline=`, `pause_on=` and `stop_on=`. `TestThread` has no argument for them on either engine.
- The LangGraph entries in the config of a handler, such as `metadata["langgraph_step"]`. The config holds the `thread_id`.
- A nested LangGraph graph that calls `interrupt()` inside a handler. `InProcess()` refuses it at the question. When the handler caught an interrupt of its own before, it refuses the answer.
- The end of a failed round. When a handler raises, both engines cancel its siblings. `InProcess()` waits until each sibling ends. LangGraph does not wait for a sibling that awaits in its `finally`, and the log can then hold a `Cancelled`.
- The log after a cancel of a round that runs two or more handlers. `InProcess()` keeps the result of each handler that ends, also a `Cancelled`. LangGraph does not wait until the checkpointer stored that `Cancelled`, so the log can miss it.
- Which error a round raises when two handlers raise. LangGraph can raise either one.
- When the error of an unsavable value comes. `InProcess()` raises at once. LangGraph can run more handlers first, for example after an answer to a direct call of `langgraph.types.interrupt()`.
- A reducer whose merge function changes its left value in place, with `history=`. The two engines can give different values. Return a new value from the merge function.
- `recursion_limit=`. `InProcess()` refuses a graph that sets it.

## What a TestThread refuses

Both engines refuse these cases with an error that names the next step:

- `send()` while a question is open, and `answer()` with no open question.
- Two questions open at the same time. `InProcess()` raises when the handlers ask. `OnLangGraph()` raises when the test reads `open_question` or calls `answer()`.
- A question that is not an `Interrupted`, from a call of `langgraph.types.interrupt()`. The two engines raise at the same points as for two questions.
- A value that is not an `Event`.

When a reducer raises while it merges, `log` and `state` can stay as they were before the `send()` or the `answer()`. No value can show the round that did not merge.
