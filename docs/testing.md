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

A graph with part of the handlers can return an event that no handler of that graph takes. `EventGraph` then issues an `OrphanedEventWarning` when the test builds the graph. A terminal `IntegrationEvent` that no handler takes issues this warning in any graph, the full graph of the application included. A `Halted`, an `Interrupted` and the outcome of a command never issue it. A test can ignore this warning for the event that ends the behaviour. The event still joins the log, and the test can assert on it. To ignore the warning in the tests only, add this filter to the pytest configuration:

```toml
[tool.pytest.ini_options]
filterwarnings = ["ignore::langgraph_events.OrphanedEventWarning"]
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

### The members of a TestThread

On this page, a question is the `Interrupted` that LangGraph calls an interrupt. A thread with an open question is paused.

| Member | Gives |
|---|---|
| `await TestThread.start(graph)` | A new thread of the graph. It is the only way to make a `TestThread` |
| `await thread.send(event, *, deadline=None, pause_on=None, stop_on=None)` | Runs `EventGraph.ainvoke()` until the thread waits or ends. Returns `None` |
| `await thread.answer(event, *, to=None, where=None, deadline=None, pause_on=None, stop_on=None)` | Runs `EventGraph.aresume()` with the answer, until the thread waits or ends. `to=` selects an open question by its `Interrupted` class (`isinstance`). `where=` narrows the match with a predicate on that question. Returns `None` |
| `thread.open_questions` | A tuple of each open question, in the order of LangGraph. It is empty when no question is open |
| `thread.log` | The `EventLog`, with the causes |
| `thread.state` | The value of each reducer and each `Derived`, by name |

## Two open questions

When two handlers ask in one round, `open_questions` holds both. `answer(event)` with no `to=` then raises the `RuntimeError` of LangGraph. Pass `to=` with the `Interrupted` class of the question. `to=` matches subclasses with `isinstance`, as `EventLog` queries do. The answer goes to that one open question by its interrupt id. See [Answers by interrupt id](control-flow.md#answers-by-interrupt-id).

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
    assert thread.open_questions == (ApprovalRequested(total=40), AddressRequested())

    await thread.answer(Approved(), to=ApprovalRequested)
    assert payments.charged == []

    await thread.answer(AddressGiven(street="Main"), to=AddressRequested)
    assert payments.charged == [40]
```

When two open questions match `to=`, pass `where=` with a predicate on the question. `where=` runs only on the open questions that match `to=`:

```python
class CountRequested(Interrupted):
    sku: str


class CountGiven(IntegrationEvent):
    count: int


@on(OrderPlaced)
def ask_first_count(event: OrderPlaced) -> CountRequested:
    return CountRequested(sku="a")


@on(OrderPlaced)
def ask_second_count(event: OrderPlaced) -> CountRequested:
    return CountRequested(sku="b")


async def test_where_selects_between_questions_of_one_class():
    graph = EventGraph(
        [ask_first_count, ask_second_count],
        checkpointer=InMemorySaver(),
    )
    thread = await TestThread.start(graph)
    await thread.send(OrderPlaced(total=40))

    await thread.answer(
        CountGiven(count=1), to=CountRequested, where=lambda q: q.sku == "a"
    )
    assert thread.open_questions == (CountRequested(sku="b"),)

    await thread.answer(
        CountGiven(count=2), to=CountRequested, where=lambda q: q.sku == "b"
    )
    assert thread.open_questions == ()
```

A handler node has one open question at a time, because its first question stops it. So a `Scatter` that gives two events to one handler opens their questions one after the other.

Two equal open questions are refused, because a `TestThread` selects a question by its event. Give each question its own `Interrupted` subclass or a field that sets them apart, or run `EventGraph.resume()` by interrupt id. See [What a TestThread refuses](#what-a-testthread-refuses).

### The log after an answer

When a handler returns the question as an `Interrupted`, the log holds the question, the answer event and a `Resumed`, in this order. They join the log only when the node of the handler that asked finishes. The cause of the answer event and of the `Resumed` is the question, from the handler that asked.

A handler can ask again in the same run, for example when a `Scatter` gives it two events. The log then holds none of these events until its last answer.

The events of the handlers that ran after the answer come next. The events of a sibling handler also come after the `Resumed`. A sibling handler is a handler that finished in the round of the question.

While a question stays open, the log is provisional. The events of an earlier answer can move when a later answer finishes. The final order is the sorted order of the node names of the handlers that asked, not the order of the answers. The events of the handlers that take the answers also come in the sorted order of their node names. Assert the position of an event in the log only after the last answer.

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
- A `Halted`, for example `MaxRoundsExceeded`, `Cancelled` or a subclass of your own. `history` takes no `Halted`. Start `history` from the events before the halt.
- An event that a handler of the test graph takes. The check calls `EventTopology.handlers_taking()`, so it matches as a router round does, field matchers included.

The message names the index, the event, the handler when there is one, and the next step. For an event that a handler takes, the next step is to send it, so that the handler runs.

WARNING: The check cannot see a wrong field value, or an event that only a handler outside the test graph takes. The test then passes on a state that the application never reaches. Copy the events from a real log.

A value in `history` that the serde cannot save makes `start()` raise.

`history` opens no question. A thread waits only after a handler asked.

## A state that no event gives

A `TestThread` cannot start from a state that no event gives. Put an event that the reducer folds in `history=`. Or write the reducer values with `pre_seed()` into a raw graph thread, for example the thread of a test server.

`pre_seed(graph, config, values)` writes reducer values into the stored thread of `config`, with no event. `apre_seed()` is the async version. Both need a graph with a checkpointer, and a config with a `thread_id`. Inside another LangChain run, a config with no `thread_id` writes the thread of that run. Inside a LangGraph node, the inherited config has a `checkpoint_ns`, so the call is refused.

Each name of `values` is a stored reducer:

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

- `events` in `values` raises `ValueError`. To start a test after events that already happened, pass them to `TestThread.start(graph, history=[...])`. A test that wrote `events` into a raw graph thread now writes, with `pre_seed()`, the reducer values that those events give.
- `None` for a `ScalarReducer` whose default is not `None` raises `ValueError`, because the next run reads the default in place of `None`.
- A name that is not a stored reducer raises `ValueError`. This includes a `Derived`, because the checkpoint does not store it.
- A config that names no thread raises `ValueError`: no `thread_id` and no surrounding run, or a `checkpoint_ns`.
- A config that names a `checkpoint_id` raises `ValueError`. Drop `checkpoint_id` from the config.
- Each call raises `ValueError` when LangGraph still has a step to run on the thread, as after a failed run. Call `graph.event_store.abandon(config, require_interrupt=False)` first. The log keeps the events of the failed run.
- A thread with an open interrupt raises `ThreadPausedError`. This check comes before the check of a step to run. See [A new event on a paused thread](control-flow.md#a-new-event-on-a-paused-thread).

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

### What runs a test

A `TestThread` runs the graph on LangGraph, with the checkpointer of the graph. The graph needs one, for example `EventGraph(checkpointer=InMemorySaver())`.

An `EventGraph` compiles its LangGraph graph once, at its first use, and keeps it. `TestThread.start()` is such a use, so the first thread of a graph compiles it. Each later thread of the same graph uses the same compiled graph. A test that builds its own graph thus compiles one graph.

`start()` writes the new thread and its `history`, also with no `history`. It then reads the thread from LangGraph. Each `send()` and each `answer()` is one run of the graph, and the checkpointer saves each step of the run. After each run, the thread reads its state from LangGraph again, and keeps one copy of it. `state`, `log` and `open_questions` show only what LangGraph returned. `log` also shows a change in place that the test made after the read. `state` does not, because each read of `state` gives a new copy.

A test chooses how much of the application is real:

| Choice | Where | Example |
|---|---|---|
| The handlers | The first argument of `EventGraph` | `[take_payment]` for one handler, or each handler of the flow |
| The services | `services=` of `EventGraph` | A fake `Payments`, or the real one |

When the merge function of a reducer raises, `log` and `state` can stay as they were before the run. That is a fact of LangGraph, not of a `TestThread`. See [A new event on a paused thread](control-flow.md#a-new-event-on-a-paused-thread).

### What a TestThread does not cover

Keep other tests for these points:

- A checkpoint that an older release stored. A `TestThread` runs on the checkpointer of the graph, with any saver, but it starts a new thread. See [Testing your migrations](event-migrations.md#testing-your-migrations).
- The stream: `astream_events()`, its frames and the AG-UI adapter. A custom event goes nowhere. See [AG-UI Adapter](agui.md).
- A timeout. When `asyncio.timeout(...)` wraps `send()`, `ainvoke()` logs `Cancelled`. With one running handler, it raises no `TimeoutError`.

A run on LangGraph is not fully deterministic in some points, also in a `TestThread`. See [Handler Exceptions](control-flow.md#handler-exceptions).

## Reference

### What a TestThread refuses

A `TestThread` refuses these cases with an error that names the next step:

- A direct call of `TestThread(...)`. It raises `TypeError`, and names `await TestThread.start(graph)`.
- A graph with no checkpointer. It raises `ValueError`.
- A `thread_id` that the checkpointer already holds. It raises `ValueError`.
- An item of `history` that is an `Interrupted`, a `Resumed` or a `Halted`, or that a handler of the test graph takes. See [Start in the middle](#start-in-the-middle).
- `answer(where=...)` without `to=`. It raises `ValueError`.
- `answer(to=...)` when `to=` is not an `Interrupted` subclass, or when `where=` is not a synchronous callable or returns an awaitable. It raises `TypeError`.
- `answer(to=...)` when zero or two or more open questions match. It raises `ValueError`, and the message names the open questions and the next step. When no question is open, `answer(to=...)` raises `ValueError`, whatever the `on_unresumable` policy is.
- A question that is not an `Interrupted`, for example of a class that the serde cannot rebuild. The run that opens it raises `UnreadableInterruptError`. See [A pending interrupt that is not an `Interrupted`](control-flow.md#a-pending-interrupt-that-is-not-an-interrupted).
- Two or more equal open questions. The run that opens them raises `NotImplementedError`, and tells the test to give each question its own `Interrupted` subclass or a field that sets them apart, or to run `EventGraph.resume()` by interrupt id.
- A value that is not an `Event`.

After an `UnreadableInterruptError`, or a `NotImplementedError` for two equal open questions, `log` and `open_questions` keep the values before that run. Each later `send()` and `answer()` of the thread raises the same error before it runs.

When a handler raises in the run that opens such a question, the error of the handler reaches the test. The refusal is a note of that error.

### Library errors and notes

A `TestThread` adds no check where the library has a rule, so the error of the library reaches the test. The error gets a note with the next step of a `TestThread`:

- `send()` while a question is open raises `ThreadPausedError`. The note names the open questions and tells the test to answer first: `thread.answer(event)` for one open question, or `thread.answer(event, to=...)` for more than one.
- `answer()` with no `to=` and no open question applies the `on_unresumable` policy of the graph. The default policy raises `UnresumableError`. The note says that no question is open, so send the event with `thread.send()`. With `on_unresumable="halt"`, the log gets an `Unresumable`.
- `answer()` with no `to=` while two or more questions are open raises the `RuntimeError` of LangGraph. The note names the open questions and tells the test to pass `to=`, and `where=` when two questions share a class.

### The signals of a run

`deadline=`, `pause_on=` and `stop_on=` go to `ainvoke()` or `aresume()` unchanged. See [Soft-timeout](control-flow.md#soft-timeout-runpaused).

`deadline` is an instant of `time.monotonic()`. The first round of a run always dispatches. So a `deadline` in the past ends the run after its first round, on `RunPausedOnDeadline`:

```python
import time

from langgraph_events import RunPausedOnDeadline


async def test_a_past_deadline_ends_the_run_after_its_first_round():
    thread = await TestThread.start(
        EventGraph([send_receipt], checkpointer=InMemorySaver())
    )

    await thread.send(PaymentTaken(reference="pay-1"), deadline=time.monotonic() - 1)

    assert [type(event) for event in thread.log] == [
        PaymentTaken,
        ReceiptSent,
        RunPausedOnDeadline,
    ]
```

### Concurrent runs

One `send()` or `answer()` of a thread runs at a time. A second one raises `RuntimeError` while the first still runs.

Each `TestThread` is a new thread. Two threads of one graph share no state. They share the services of the graph.

`thread_id=` sets the `thread_id` in the config of each handler. Without it, each thread gets a new id. When the checkpointer already holds the thread, `start()` raises `ValueError`.

### What the checkpointer covers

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

### The serde of the checkpointer

The serde of the checkpointer depends on the builder:

| Builder | Serde of the checkpointer |
|---|---|
| `EventGraph(handlers, checkpointer=saver)` | The default serde of LangGraph. The builder keeps it |
| `EventGraph.from_namespaces(..., checkpointer=saver)` | The `NamespaceAwareSerde` of the topology. The builder sets it |

With a plain `EventGraph`, set the serde of the topology before the first run:

```python
async def test_the_receipt_loads_with_the_serde_of_the_topology():
    saver = InMemorySaver()
    graph = EventGraph([send_receipt], checkpointer=saver)
    saver.serde = graph.topology.serde()
    thread = await TestThread.start(graph)

    await thread.send(PaymentTaken(reference="pay-1"))

    assert thread.log.latest(ReceiptSent) == ReceiptSent(text="Paid: pay-1")
```

The other examples on this page use a plain `InMemorySaver()`. Each one saves and loads in one release, and reads no data that an older release stored.

WARNING: With the default serde of LangGraph, an unknown class loads with no error, as `None` or as a `dict` of its stored fields, by the version of `langgraph-checkpoint`. See [A class that LangGraph cannot rebuild](event-migrations.md#a-class-that-langgraph-cannot-rebuild). The test then passes on a value that production does not load. An application test must use the builder and the serde of production.
