# Testing

`langgraph_events.testing` runs one behaviour of a graph in a test. A behaviour starts at an event. It ends when the thread waits for an answer, or when no handler matches.

Import it only in tests. The package has no dependency on pytest. Its methods are `async`, so a pytest suite needs a plugin. The tests on this page need `pytest-asyncio` and this setting in `pyproject.toml`:

```toml
[tool.pytest.ini_options]
asyncio_mode = "auto"
```

The setting works only when pytest takes that `pyproject.toml` as its configuration file. A `pytest.ini` file, or the `-c` option of pytest, replaces it.

Without the setting, mark each `async` test with `@pytest.mark.asyncio`. `send_receipt` comes from [The example](#the-example).

```python
import pytest
from langgraph.checkpoint.memory import InMemorySaver

from langgraph_events import EventGraph
from langgraph_events.testing import TestThread


@pytest.mark.asyncio
async def test_a_new_thread_waits_on_no_question():
    graph = EventGraph([send_receipt], checkpointer=InMemorySaver())
    thread = await TestThread.start(graph)

    assert thread.open_questions == ()
```

## The example

```python
from dataclasses import dataclass

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from langgraph_events import (
    Cause,
    EventGraph,
    EventLog,
    IntegrationEvent,
    Interrupted,
    Reducer,
    Resumed,
    on,
)
from langgraph_events.testing import TestThread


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
        [ask_approval, take_payment, send_receipt],
        services=Services(payments),
        checkpointer=InMemorySaver(),
    )
    thread = await TestThread.start(graph)

    await thread.send(OrderPlaced(total=40))
    assert thread.open_questions == (ApprovalRequested(total=40),)

    await thread.answer(Approved())
    assert payments.charged == [40]
    assert thread.log.latest(ReceiptSent) == ReceiptSent(text="Paid: pay-1")
    assert thread.log.latest(Resumed) == Resumed(
        value=Approved(), interrupted=ApprovalRequested(total=40)
    )
```

| Member | Gives |
|---|---|
| `await TestThread.start(graph)` | A new thread of the graph. It is the only way to make a `TestThread` |
| `await thread.send(event, *, deadline=None, pause_on=None, stop_on=None)` | Runs `EventGraph.ainvoke()` until the thread waits or ends |
| `await thread.answer(event, *, question=None, deadline=None, pause_on=None, stop_on=None)` | Runs `EventGraph.aresume()` with the answer, until the thread waits or ends. `question=` names one open question |
| `thread.open_questions` | Each `Interrupted` that the thread waits on. It is empty when no question is open |
| `thread.log` | The `EventLog`, with the causes |
| `thread.state` | The value of each reducer and each `Derived`, by name |

A `TestThread` adds no check where the library has a rule, so the error of the library reaches the test:

- `send()` while a question is open raises `ThreadPausedError`.
- `answer()` with no open question applies the `on_unresumable` policy of the graph. The default policy raises `UnresumableError`. With `on_unresumable="halt"`, the log gets an `Unresumable`.

`deadline=`, `pause_on=` and `stop_on=` go to `ainvoke()` or `aresume()` unchanged. A `deadline` in the past ends the run on `RunPausedOnDeadline`. See [Soft-timeout](control-flow.md#soft-timeout-runpaused).

One `send()` or `answer()` of a thread runs at a time. A second one raises `RuntimeError` while the first still runs.

Each `TestThread` is a new thread. Two threads of one graph share no state. They share the services of the graph.

`thread_id=` sets the `thread_id` in the config of each handler. Without it, each thread gets a new id. When the checkpointer already holds the thread, `start()` raises `ValueError`.

### The log after an answer

When a handler returns the question as an `Interrupted`, the log after `answer()` holds the question, the answer event and a `Resumed`, in this order. The cause of the answer event and of the `Resumed` is the question, from the handler that asked.

The events of the handlers that ran after the answer come next. The events of a sibling handler also come after the `Resumed`. A sibling handler is a handler that finished in the round of the question.

When a handler calls `langgraph.types.interrupt()` directly, the call returns the answer to the handler. The log then holds none of these three events.

### Two open questions

When two handlers ask in one round, `open_questions` holds both. `answer(event)` with no `question=` then raises the `RuntimeError` of LangGraph. Pass `question=` with one object of `open_questions`. The answer then goes to that question by its interrupt id. See [Answers by interrupt id](control-flow.md#answers-by-interrupt-id).

The handlers of the answers run only after the last open question has its answer:

```python
class AddressRequested(Interrupted):
    pass


class AddressGiven(IntegrationEvent):
    street: str


@on(OrderPlaced)
def ask_address(event: OrderPlaced) -> AddressRequested:
    return AddressRequested()


async def test_the_payment_waits_for_each_answer():
    payments = Payments()
    graph = EventGraph(
        [ask_approval, ask_address, take_payment, send_receipt],
        services=Services(payments),
        checkpointer=InMemorySaver(),
    )
    thread = await TestThread.start(graph)
    await thread.send(OrderPlaced(total=40))
    approval = next(
        q for q in thread.open_questions if isinstance(q, ApprovalRequested)
    )

    await thread.answer(Approved(), question=approval)
    assert payments.charged == []

    (address,) = thread.open_questions
    await thread.answer(AddressGiven(street="Main"), question=address)
    assert payments.charged == [40]
```

`question=` must be one of the objects of the current `open_questions`. An equal object is not enough. Each run reads the questions again, so take the object after the last run. Another value raises `ValueError`, and the message names the open questions.

## Read the state

`thread.state` gives the value of each reducer by name:

```python
totals = Reducer[OrderPlaced, float](
    name="totals", event_type=OrderPlaced, fn=lambda e: [e.total]
)


async def test_the_totals_hold_each_order():
    graph = EventGraph([ask_approval], reducers=[totals], checkpointer=InMemorySaver())
    thread = await TestThread.start(graph)

    await thread.send(OrderPlaced(total=40))

    assert thread.state["totals"] == [40]
```

## What runs a test

A `TestThread` runs the graph on LangGraph, with the checkpointer of the graph. The graph needs one, for example `EventGraph(checkpointer=InMemorySaver())`.

An `EventGraph` compiles its LangGraph graph once, at its first use, and keeps it. `TestThread.start()` is such a use, so the first thread of a graph compiles it. Each later thread of the same graph uses the same compiled graph. A test that builds its own graph thus compiles one graph.

`start()` writes the new thread and its `history` through `apre_seed()`, also with no `history`. It then reads the thread from LangGraph. Each `send()` and each `answer()` is one run of the graph, and the checkpointer saves each step of the run. After each run, the thread reads its state from LangGraph again, and keeps one copy of it. `state`, `log` and `open_questions` show only what LangGraph returned. `log` also shows a change in place that the test made after the read. `state` does not, because each read of `state` gives a new copy.

A test chooses how much of the application is real:

| Choice | Where | Example |
|---|---|---|
| The handlers | The first argument of `EventGraph` | `[take_payment]` for one handler, or each handler of the flow |
| The services | `services=` of `EventGraph` | A fake `Payments`, or the real one |

### A graph with part of the handlers

A graph with part of the handlers can return an event that no handler of that graph takes. `EventGraph` then issues an `OrphanedEventWarning` when the test builds the graph. A test can ignore this warning for the event that ends the behaviour. The event still joins the log, and the test can assert on it. To ignore the warning in the tests only, add this filter to the pytest configuration:

```toml
[tool.pytest.ini_options]
filterwarnings = ["ignore::langgraph_events.OrphanedEventWarning"]
```

Keep the warning for the graph of the application. There it finds an event that no handler takes.

When the merge function of a reducer raises, `log` and `state` can stay as they were before the run. That is a fact of LangGraph, not of a `TestThread`. See [A new event on a paused thread](control-flow.md#a-new-event-on-a-paused-thread).

## Start in the middle

`history=` gives events that already happened. They fill the log and the reducers. No handler runs for them.

```python
async def test_an_approval_charges_the_total_of_the_order():
    payments = Payments()
    graph = EventGraph(
        [take_payment], services=Services(payments), checkpointer=InMemorySaver()
    )
    thread = await TestThread.start(graph, history=[OrderPlaced(total=40)])

    await thread.send(Approved())

    assert payments.charged == [40]
    assert list(thread.log)[:2] == [OrderPlaced(total=40), Approved()]
    assert thread.log.causes[:2] == (None, None)
    assert thread.log.cause(thread.log.latest(PaymentTaken)) == Cause(
        Approved(), "take_payment"
    )
```

The `history` events come first in `thread.log`, in their order. Each one has the cause `None`, as a sent event has. `thread.log.cause(event)` gives the cause of one event. `thread.log.causes` gives the cause of each event, in the order of the log.

`history` holds only events that no handler of the test graph takes. `start()` raises `ValueError` before it writes anything when `history` holds one of these:

- An `Interrupted`. A question opens only when a handler asks.
- A `Resumed`. It comes only from an answer.
- An event that a handler of the test graph takes. The check matches as dispatch does, field matchers included.

The message names the index, the event, the handler when there is one, and the next step. For an event that a handler takes, the next step is to send it, so that the handler runs.

WARNING: The check cannot see a wrong field value, or an event that only a handler outside the test graph takes. The test then passes on a state that the application never reaches. Copy the events from a real log.

A value in `history` that the serde cannot save makes `start()` raise.

`history` opens no question. A thread waits only after a handler asked.

## A state that no event gives

`pre_seed(graph, config, values)` writes values into the stored thread of `config`. `apre_seed()` is the async version. Both need a graph with a checkpointer, and a config with a `thread_id`. Inside another LangChain run, a config with no `thread_id` writes the thread of that run. Inside a LangGraph node, the inherited config has a `checkpoint_ns`, so the call is refused.

`values["events"]` holds events that already happened, as `history=` does. They join the log of a new thread, and the reducers fold them. No handler runs for them, and the next run does not dispatch them. A reducer name writes its value with no event:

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
- When `values` holds both `events` and a reducer name, the value of the reducer name is written. The fold of the events does not reach that reducer.
- A name that is neither `events` nor a stored reducer raises `ValueError`. This includes a `Derived`, because the checkpoint does not store it.
- A config that names no thread raises `ValueError`: no `thread_id` and no surrounding run, or a `checkpoint_ns`.
- A config that names a `checkpoint_id` raises `ValueError`. Drop `checkpoint_id` from the config.
- `events` go only into a new thread. When the checkpointer holds a checkpoint of the thread, `events` raise `ValueError`. Pass a new `thread_id`, or send the events through a run, so that the handlers see them.
- Each call raises `ValueError` when LangGraph still has a step to run on the thread, as after a failed run. Call `graph.event_store.abandon(config, require_interrupt=False)` first. The log keeps the events of the failed run.
- A thread with an open interrupt raises `ThreadPausedError`. This check comes before the check of a step to run and of `events`. See [A new event on a paused thread](control-flow.md#a-new-event-on-a-paused-thread).

## The scope of a TestThread

A `TestThread` is one kind of test among others:

| Test kind | What it covers | Where |
|---|---|---|
| A unit test of a pure function | One function, with no graph | Plain pytest |
| A `TestThread` | One behaviour of the graph: real LangGraph, the real checkpointer, the serde of the graph, a save and a load in one release | This page |
| A migration test | Old stored bytes into the new classes | [Testing your migrations](event-migrations.md#testing-your-migrations) |
| A stream or AG-UI adapter test | The frames, the custom events and the mapping of the adapter | [AG-UI Adapter](agui.md) |
| An end-to-end test | The application around the graph, for example its routes and its process | The test suite of the application |

Build the test graph with the builder that production uses. Inject only what differs: the services, and the storage of the checkpointer.

The checkpointer must hold the serde of production. It is the `NamespaceAwareSerde` that `EventGraph.from_namespaces(..., checkpointer=...)` or `topology.serde()` gives.

WARNING: With the default serde of LangGraph, an unknown class loads as `None`, with no error. The test then passes on a value that production does not load. Set `saver.serde = topology.serde()` on the checkpointer of the test.

## What the checkpointer covers

A thread exists only as saved values between two runs. So a value that the serde of the checkpointer cannot save raises, and the test reads loaded copies.

A change in place does not reach a later run. When a handler appends to an injected reducer value, no later run sees the change, unless the same run writes that reducer later. A handler that changes a field of its event changes the log, because the end of the round saves the whole log again.

```python
class PhotoAdded(IntegrationEvent):
    read: object


async def test_a_function_is_no_event_value():
    thread = await TestThread.start(
        EventGraph([send_receipt], checkpointer=InMemorySaver())
    )

    with pytest.raises(TypeError, match="not msgpack serializable"):
        await thread.send(PhotoAdded(read=lambda: b""))
```

A test that changes a value in place sees this:

- `thread.state` gives a new copy of each reducer value at each read. A change in place shows in no later read.
- `thread.log` gives the same events at each read, until the next `send()` or `answer()`. A change in place of an event shows in each read until that run. LangGraph does not see the change, and the run reads the thread again.
- An event of one read of `thread.log` is thus in the next read, so `thread.log.cause()` finds it. An event that a `Derived` gives in `thread.state` is an event of `thread.log` too.
- An event that a stored reducer value holds is a copy in `thread.state`. `thread.log.cause()` finds a copy through its one equal event, and refuses a copy that equals two or more events of the log. Pass the event from `thread.log`.

A merge function (`reducer=`) that changes its left value in place gets each write two times on LangGraph. Return a new value from it.

## What a TestThread does not cover

Keep other tests for these points:

- A checkpoint that an older release stored. A `TestThread` runs on the checkpointer of the graph, with any saver, but it starts a new thread. See [Testing your migrations](event-migrations.md#testing-your-migrations).
- The stream: `astream_events()`, its frames and the AG-UI adapter. A custom event goes nowhere. See [AG-UI Adapter](agui.md).
- A timeout. `send()` runs `ainvoke()`, which logs `Cancelled` and, with one running handler, raises no `TimeoutError`.

A run on LangGraph is not fully deterministic in some points, also in a `TestThread`. See [Handler Exceptions](control-flow.md#handler-exceptions).

## What a TestThread refuses

A `TestThread` refuses these cases with an error that names the next step:

- A direct call of `TestThread(...)`. It raises `TypeError`, and names `await TestThread.start(graph)`.
- A graph with no checkpointer, and a `thread_id` that the checkpointer already holds.
- An item of `history` that is an `Interrupted` or a `Resumed`, or that a handler of the test graph takes. See [Start in the middle](#start-in-the-middle).
- `answer(question=...)` with a value that is not one of the current `open_questions`. It raises `ValueError`.
- A question that is not an `Interrupted`, from a call of `langgraph.types.interrupt()`. The run that opens it raises `NotImplementedError`.
- A value that is not an `Event`.

After a `NotImplementedError`, `log` and `open_questions` keep the values before that run. Each later `send()` and `answer()` of the thread raises the same error before it runs.

When a handler raises in the run that opens such a question, the error of the handler reaches the test. The refusal is a note of that error.
