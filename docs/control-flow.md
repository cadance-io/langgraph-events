# Control Flow

## `Scatter`

Return `Scatter([event1, event2, ...])` to fan out into multiple events. Each dispatches separately in the next round. Annotate the return as `Scatter[WorkItem]`, or `Scatter[A | B]` for heterogeneous targets. It renders as a dashed edge in `graph.namespaces().mermaid()`. Bare `Scatter`, `Scatter[Any]`, `Scatter[Event]` and `Scatter[T]` (TypeVar) are rejected at graph construction with `TypeError`.

```python
from langgraph_events import EventLog, IntegrationEvent, Scatter, on


class Batch(IntegrationEvent):
    items: tuple[str, ...]


class WorkItem(IntegrationEvent):
    item: str


class WorkDone(IntegrationEvent):
    result: str


class BatchResult(IntegrationEvent):
    results: tuple[str, ...]


@on(Batch)
def split(event: Batch) -> Scatter[WorkItem]:
    return Scatter([WorkItem(item=i) for i in event.items])


@on(WorkItem)
def process(event: WorkItem) -> WorkDone:
    return WorkDone(result=f"done:{event.item}")


@on(WorkDone)
def gather(event: WorkDone, log: EventLog) -> BatchResult | None:
    all_done = log.filter(WorkDone)
    batch = log.latest(Batch)
    if len(all_done) >= len(batch.items):
        return BatchResult(results=tuple(e.result for e in all_done))
    return None
```

See the [Map-Reduce pattern](patterns.md#scatter-fan-out).

## Invariants

Declare `invariants={InvariantClass: predicate, ...}` as a class-level attribute on a `Command`, or via `invariants=` on `@on()` for an external handler. Each predicate runs twice per matching event:

| Phase | Timing | Log scope | On failure |
|---|---|---|---|
| **Pre-check** | Before handler body | Committed events | Skip handler, emit `InvariantViolated` (`would_emit` empty) |
| **Post-check** | After handler returns | Committed + buffered by the current node call | Drop emissions, emit `InvariantViolated` (`would_emit` = handler's events) |

```python
from __future__ import annotations

from langgraph_events import Command, DomainEvent, IntegrationEvent, Invariant
from langgraph_events import InvariantViolated, Namespace, on


class CustomerBanned(IntegrationEvent):
    customer_id: str = ""


class CustomerNotBanned(Invariant):
    """Customer must not be on the banned list."""  # pre-check catches


class OrderTotalWithinLimit(Invariant):
    """Cumulative placed amount must stay under a daily limit."""  # post-check catches


class Order(Namespace):
    class Place(Command):
        customer_id: str = ""
        amount: int = 0

        invariants = {
            CustomerNotBanned: lambda log: not log.has(CustomerBanned),
            OrderTotalWithinLimit: lambda log: (
                sum(e.amount for e in log.filter(Order.Place.Placed)) < 100
            ),
        }

        class Placed(DomainEvent):
            order_id: str = ""
            amount: int = 0

        def handle(self) -> Order.Place.Placed:
            return Order.Place.Placed(
                order_id=f"o-{self.customer_id}", amount=self.amount
            )

    class Rejected(DomainEvent):
        """Sibling to ``Place``, emitted by a recovery handler."""

        reason: str = ""


@on(InvariantViolated, invariant=OrderTotalWithinLimit)
def rolled_back(event: InvariantViolated) -> Order.Rejected:
    rolled = event.would_emit[0]  # the Placed the handler would have emitted
    return Order.Rejected(reason=f"over limit (would emit {rolled.amount})")
```

- Subclass `Invariant` once per rule. Reference the class on the declaration side and on the handler side. `Invariant` subclasses must be zero-arg instantiable. The library calls `Cls()` at emission time for `isinstance` matching.
- Catch all: `@on(InvariantViolated)`. Pin to a class: `@on(InvariantViolated, invariant=SomeInvariant)`. A pinned class that no declaration names raises `TypeError` at graph construction ("would never fire"). A pinned handler fires for both pre-check and post-check failures. Inspect `event.would_emit` to tell them apart.
- A recovery handler emits a **namespace-level** event. Command-private outcomes are reserved for the inline command handler.
- A predicate receives `EventLog`. It must be **sync** and a **pure function of `log`**. An async predicate raises `TypeError` at `@on` decoration, or at graph construction for a `Command` attribute. Predicate exceptions propagate. They are not converted to violations.
- Multiple invariants short-circuit. One `InvariantViolated` per phase.
- Invariants run around `raises=`. The pre-check gates the body entirely. The post-check is skipped on a caught exception, which emits `HandlerRaised` instead. Post-check is a no-op when the handler returned `None` or declares no invariants.

### Modeling errors

| Situation | Vehicle |
|---|---|
| Expected domain outcome (including failure) | `DomainEvent` (`Order.Place.Rejected`) |
| Consistency rule gating a command (pre and/or post) | `invariants=` → `InvariantViolated` |
| Infrastructure failure (rate limit, timeout, parse error) | `Exception` + `raises=` → `HandlerRaised` |

## Warnings from `graph.namespaces()`

The first `graph.namespaces()` call emits two warnings that flag structural smells. `graph.reflect()` and a `Reflection` injected into a handler build the same model, so they emit them too. When the structure is intentional, filter with `warnings.filterwarnings("ignore", category=...)`.

- **`CommandChainWarning`**: a `chain`-causation edge, an inline command handler that returns another `Command`. Prefer to emit a fact and react to it.
- **`DomainPatternWarning`**: two or more events in the same namespace fan out to identical target sets. A shared base or a common handler is missing.

## `Interrupted` / `Resumed`

Subclass `Interrupted` with typed fields to pause for human input. Resume with `graph.resume(event)`, which requires a checkpointer. A `Resumed` event emits alongside the dispatched event.

```python
from langgraph.checkpoint.memory import MemorySaver

from langgraph_events import EventGraph, EventLog, IntegrationEvent, Interrupted, on


class OrderPlaced(IntegrationEvent):
    order_id: str
    total: float


class OrderConfirmed(IntegrationEvent):
    order_id: str


class OrderCancelled(IntegrationEvent):
    reason: str


class OrderConfirmationRequested(Interrupted):
    order_id: str
    total: float


class ApprovalSubmitted(IntegrationEvent):
    approved: bool


@on(OrderPlaced)
def confirm(event: OrderPlaced) -> OrderConfirmationRequested:
    return OrderConfirmationRequested(order_id=event.order_id, total=event.total)


@on(ApprovalSubmitted)
def handle_approval(event: ApprovalSubmitted, log: EventLog) -> OrderConfirmed | OrderCancelled:
    request = log.latest(OrderConfirmationRequested)
    if event.approved:
        return OrderConfirmed(order_id=request.order_id)
    return OrderCancelled(reason="User declined")


graph = EventGraph([confirm, handle_approval], checkpointer=MemorySaver())
config = {"configurable": {"thread_id": "order-1"}}

graph.invoke(OrderPlaced(order_id="A1", total=99.99), config=config)

state = graph.get_state(config)
if state.is_interrupted:
    print(f"Approve {state.interrupted.order_id} for ${state.interrupted.total}?")
log = graph.resume(ApprovalSubmitted(approved=True), config=config)
```

The resume value must be an `Event`. Another value raises `TypeError` before the graph runs, so the thread stays paused and a later `resume()` can answer it. A handler that takes two events in one step, and returns an `Interrupted` for each, pauses two times in that step. It is resumed two times. After the first resume, the thread is paused again and `get_state(config).is_interrupted` is `True`. Under the default `on_unresumable="raise"`, `resume()` raises [`UnresumableError`](api.md#warnings) only when no registered handler waits for an answer.

### A raw `interrupt()` in a handler

A handler pauses only by returning an `Interrupted`. A call of `langgraph.types.interrupt()` in user code that the library runs raises [`RawInterruptError`](api.md#errors), a `TypeError`, where the call is made. This user code is the handler body, its invariants, the `fn=` of each reducer, a `Derived` and a service factory. A LangChain callback handler that fires in a handler step is user code too, for example `on_tool_start()` of a tool that the handler runs. Each function, tool or LangGraph graph that one of them runs in the `EventGraph` thread is user code too. The `is_set()` of a `pause_on=` or `stop_on=` signal, and a field value that an `@on()` field matcher compares, are user code too. Only an `Interrupted` puts a question and its answer into the event log, so the library refuses a raw call.

- The call takes no answer, and the thread opens no question. The run raises the error.
- A LangChain callback handler with the default `raise_error = False` does not make the run raise. LangChain catches the error, logs it at `WARNING`, and the handler goes on. The run stores no pause, and LangGraph keeps no failed step.
- `raises=Exception` on the handler does not catch it.
- A handler, or code that it runs, can catch the error and go on. For example, `ToolNode(..., handle_tool_errors=True)` turns the error into a tool message, and nobody is asked. The refused call took no answer, so an `Interrupted` that the handler then returns gets the answer of the next resume.
- LangGraph keeps the failed step. Each new run on the thread raises the error again until you fix the code.
- A `GraphInterrupt` that user code raises itself, such as the deprecated `NodeInterrupt`, gets the same error.
- The message names the place of the call and the next step.
- To fix a handler step, remove the call. To ask a question, return an `Interrupted` subclass from the handler. Its answer comes back as an event, which another handler takes.
- To fix the `fn=` of a reducer of the seed events, a signal or a field value, remove the call.

For two questions, return one `Interrupted` from each of two handler calls. The answer to the first question starts the second handler call:

```python
class CityRequested(Interrupted):
    traveller: str


class CityGiven(IntegrationEvent):
    city: str


class DateRequested(Interrupted):
    city: str


class DateGiven(IntegrationEvent):
    date: str


@on(TripPlanned)
def ask_city(event: TripPlanned) -> CityRequested:
    return CityRequested(traveller=event.traveller)


@on(CityGiven)
def ask_date(event: CityGiven) -> DateRequested:
    return DateRequested(city=event.city)


@on(DateGiven)
def book(event: DateGiven, log: EventLog) -> TripBooked:
    return TripBooked(city=log.latest(DateRequested).city, date=event.date)
```

These uses of `interrupt()` have no replacement:

- A LangGraph subgraph, a prebuilt agent or a tool that pauses in the `EventGraph` thread.
- A question that is not an event, for example a `str` or a `dict`.
- `interrupt(..., response_schema=)`.

The refusal protects the `EventGraph` thread. It has three limits:

- A LangChain callback handler at the boundary of a node, for example `on_chain_start()` of the handler node, runs outside the handler step. The library does not refuse a call of `interrupt()` in it. LangChain calls `on_chain_start()` two times for a handler node. A call of `interrupt()` in the first call raises the `RuntimeError` of LangGraph, and stores no pause. With `raise_error = True` on the callback handler, a call in the second call stores a raw pause in the thread. Each reader of the open questions then raises `UnreadableInterruptError`. With `raise_error = False`, LangChain logs the error of each call, and the run goes on. When the handler returns an `Interrupted`, the call in the second `on_chain_start()` takes the answer of the next resume, and the thread asks the same question again. Do not call `interrupt()` in a callback handler.
- A call of `interrupt()` in the `fold=` of a `FoldReducer` or in the `reducer=` merge of a reducer raises `RuntimeError: Called get_config outside of a runnable context` of LangGraph, and stores no pause. LangGraph stores the pending writes of the failed step, and each later read of the thread runs the merge on them again. Each later run, each `get_state()` and `graph.event_store.abandon(config)` then raise the same error. To recover, remove the call from the merge. Then follow the steps for a merge function that raises in [A new event on a paused thread](#a-new-event-on-a-paused-thread). The same thread then reads and runs again. A `Derived` that the library computes outside a handler step raises this `RuntimeError` too, for example for a frame of `stream_events(include_reducers=True)`.
- A handler can run a graph with its own checkpointer and its own thread id. That graph pauses in its own thread, and returns LangGraph's result to the handler. The library does not see that pause, does not show it as a question, and does not support it.

### A pending interrupt that is not an `Interrupted`

Stored data can hold such a pending interrupt. In this release, one more case can make it:

- An `Interrupted` whose class the serde cannot rebuild. When LangGraph's default serde wrote it, it reads as a `dict`. This also holds when the graph now has a `NamespaceAwareSerde`. See [A class that LangGraph cannot rebuild](event-migrations.md#a-class-that-langgraph-cannot-rebuild).
- A stored `Interrupted` that a migration maps onto a class that is not an `Interrupted`. See [Retiring an Interrupted subclass](retiring-interrupted.md).
- A pause that an older release stored for a raw `interrupt()` call.
- A raw `interrupt()` call in a LangChain callback handler at the boundary of a node. See [A raw `interrupt()` in a handler](#a-raw-interrupt-in-a-handler).

Each reader of the open questions refuses such a thread with [`UnreadableInterruptError`](api.md#errors), a `ValueError`. The message names the type and the id of each such interrupt. These readers refuse it:

| Reader | Result |
|---|---|
| `get_state()`, `aget_state()` | Raise the error |
| The `InterruptFrame` of a stream | The stream raises the error after a run that leaves two or more interrupts pending, because it then reads their values from the checkpoint. With one pending interrupt, the frame holds the value of the run, so the stream does not raise for a class that the serde cannot rebuild. It raises after a run in which a callback handler made a raw pause |
| `stream_resume()` and `astream_resume()`, with `seeds=` | Raise the error before the run |
| `AGUIAdapter.stream()` and `connect()` | `RUN_ERROR` with code `unreadable_interrupt`. See [Run outcomes](agui.md#run-outcomes) |
| `TestThread` | Raises the error. See [What a TestThread refuses](testing.md#what-a-testthread-refuses) |

`abandon()`, `threads_paused_on()` and a `resume()` by interrupt id with no `seeds=` accept such a thread.

It is recommended to answer each thread that is paused on a raw call on the older release, before you deploy this release. After the deploy, do these steps:

1. Find the paused threads with `graph.event_store.threads_paused_on(None, thread_ids=...)`. A thread for which `get_state(config)` raises `UnreadableInterruptError` is such a thread. A raw call that passed an `Interrupted` reads as a normal question, so this check does not find it. Search the code of the older release for `interrupt(`.
2. To answer the call, read its id from `graph.compiled.get_state(config).interrupts`, then call `graph.resume({id: answer}, config=config)`. The paused handler runs again from its start. The result depends on the place of the stored call and on the handler code of this release:

    | The stored call was in | The handler now | Result |
    |---|---|---|
    | The handler body, or a function that it calls, as the first raw call of the step | Returns an `Interrupted` | The `Interrupted` gets the answer, and the run goes on |
    | The handler body, or a function that it calls, after an earlier raw call that has its answer | Returns an `Interrupted` | The `Interrupted` gets the answer of that earlier call. The new answer is lost, with no error. Answer such a thread on the older release, or call `abandon()` |
    | The handler body, or a function that it calls | Still calls `interrupt()` | `RawInterruptError`. The thread stays paused on the stored call |
    | A LangGraph graph that the handler runs | Returns an `Interrupted` | The answer is lost. The thread pauses on the `Interrupted`, with a new id |
    | A LangGraph graph that the handler runs | Still runs that graph | The call in that graph gets the answer, and the run goes on |
    | Any place | Has no call, and returns no `Interrupted` | The answer is lost, with no error. The run goes on |

3. To drop the question instead, call `graph.event_store.abandon(config)`. It records `Abandoned(discarded="")`.

For a class that the serde cannot rebuild, make the class importable again before the thread runs again, or call `abandon()`. For a migration, make its target class an `Interrupted`, or call `abandon()`.

### Reading the open question

`get_state(config).interrupted` is the question that the thread waits on.

| The thread | `is_interrupted` | `interrupted` |
|---|---|---|
| Is not paused | `False` | `None` |
| Waits on one `Interrupted` | `True` | That question |
| Waits on two or more `Interrupted` | `True` | The first in checkpoint task order. Read every open question and its id from `graph.compiled.get_state(config).interrupts` |
| Waits on a value that is not an `Interrupted` | `get_state()` raises `UnreadableInterruptError` | See [A pending interrupt that is not an `Interrupted`](#a-pending-interrupt-that-is-not-an-interrupted) |
| Waits only on handlers that this graph does not register | `False` | `None`. `get_phase()` gives `Stranded` |
| Waits on a registered handler and on a handler that this graph does not register | `True` | The question of the registered handler. `get_phase()` gives `Stranded`, with that question in `waiting` |
| Waits on a handler that this graph does not register, and a registered step failed after it asked a question | `True` | The question of the failed step. `get_phase()` gives `Stranded`, with that step in `failed` |

`interrupted` can be an answered question in two cases:

- With a `checkpoint_id` in the config, LangGraph reports each question of that checkpoint, also after its answer.
- A resume failed after LangGraph stored the answer. A later `resume()` applies the stored answer and ignores its own value, a `Dismissed` too. To discard the stored answer, call `abandon()`. See [issue 277](https://github.com/cadance-io/langgraph-events/issues/277).

`get_phase()` refuses the first two cases, and it keeps the answered question of the third case out of its result. See [The phase of a thread](#the-phase-of-a-thread).

### The phase of a thread

`graph.get_phase(config)` and `await graph.aget_phase(config)` read the latest checkpoint of a thread. Call `get_phase()` to decide the next call on a thread. Call `get_state()` to read the event log and the reducer values. The result is one of seven cases:

| Phase | The thread | What the phase holds |
|---|---|---|
| `NotStarted` | Holds no event | Nothing |
| `Settled` | The run ended, and the log does not end with a stop event. A handler can return a `Halted` while a parallel step of the same round stores an event after it. The phase is then `Settled` | Nothing |
| `Stopped` | The last event of the log is a `Halted` or a `RunPaused`. A deadline, a pause signal, a stop signal, a cancel, `MaxRoundsExceeded`, `abandon()`, a refused resume and a returned `Halted` give such an event. The next event is dispatched | `event`, the last event of the log |
| `Waiting` | Waits on one question | One `OpenInterrupt` |
| `Waiting` | Waits on two parallel questions | Two interrupts with two ids. After an answer to one by its id, the other stays |
| `Waiting` | Waits on the second question of one step. A handler that takes two events in one step asks one question for each | One `OpenInterrupt` with a new id. When LangGraph older than 1.2.20 stored the second question, it keeps the id of the first question |
| `Waiting` | A step stopped with no stored error after it read the answer | The same question with the same id. The next answer by that id replaces the first |
| `Failed` | The step of the question failed after its answer | `nodes` names the step. `waiting` is empty |
| `Failed` | A step failed next to a parallel step that waits | `nodes` names the failed step. `waiting` holds the open interrupt of the other step |
| `Failed` | A step failed in the same superstep in which a parallel step asks its question | `nodes` names the failed step. `waiting` holds the question only when LangGraph stored it before the failure. Else `waiting` is empty, and `nodes` can also name the step that asks |
| `Unfinished` | A step stopped with no stored error and no interrupt, or a run is live in this process or in another process | `nodes` names each step that is left |
| `Stranded` | Waits only on handlers that this graph does not register | `values`, the `Interrupted` event of each such interrupt. `failed` and `waiting` are empty |
| `Stranded` | Waits on a registered handler and on a handler that this graph does not register | `values` as above. `waiting` holds the open interrupt of the registered handler |
| `Stranded` | A registered step failed, and the thread also waits on a handler that this graph does not register | `values` as above. `failed` names the failed step, as `Failed.nodes` does. `waiting` holds the open interrupt of each registered step that did not fail |

`Stranded` wins over each other case. A client can match each case:

```python
from typing import assert_never

from langgraph_events import (
    Failed,
    NotStarted,
    Settled,
    Stopped,
    Stranded,
    Unfinished,
    Waiting,
)

match await graph.aget_phase(config):
    case NotStarted() | Settled():
        print("Send an event")
    case Stopped(event=event):
        print(f"The run stopped on {type(event).__name__}. Send an event")
    case Waiting(interrupts=open_interrupts):
        for open_interrupt in open_interrupts:
            print(open_interrupt.interrupt_id, open_interrupt.value)
    case Failed(nodes=nodes, waiting=open_interrupts):
        print(f"These steps failed: {nodes}. Open: {open_interrupts}")
    case Unfinished(nodes=nodes):
        print(f"These steps are left: {nodes}")
    case Stranded(values=values, failed=nodes, waiting=open_interrupts):
        print(f"No registered handler waits for {values}. Failed: {nodes}")
        print(f"Open: {open_interrupts}")
    case unknown:
        assert_never(unknown)
```

`OpenInterrupt.value` is the `Interrupted` event that the handler returned. `OpenInterrupt.interrupt_id` is the LangGraph interrupt id and the key of `resume({interrupt_id: answer})`. `OpenInterrupt.node` is the node name of the handler step. Each question that LangGraph 1.2.20 or newer stores has its own id. A second question of a handler step that LangGraph older than 1.2.20 stored keeps the id of the first question after the upgrade. A repeated first answer then answers it. A `resume()` with the id of an answered question raises `ValueError` while another question is open. The id does not show that a resume runs now. While a resume runs, the checkpoint gives the same id, so a client that takes answers from two callers must hold a lock.

`get_phase()` does not change `GraphState`. `get_state(config).is_interrupted` stays `True` on a thread whose step failed after its answer, where the phase is `Failed`. An interrupt of a failed step is not in `Failed.waiting`, so a client that answers only the ids of `waiting` does not send an answer that LangGraph ignores.

**Recover a failed thread.**

- An answer to an id of `Failed.waiting` runs the answer, and it also runs each failed step again.
- On a thread with a failed later step, `graph.resume(event, config=config)` runs each failed step again. It does not dispatch `event`, and the log does not hold it.
- On a thread whose question step failed after its answer, `resume()` applies the stored answer, not the new one. See [issue 277](https://github.com/cadance-io/langgraph-events/issues/277).
- When `waiting` is empty and no interrupt is open, a new event drops each failed step. The log keeps no record of it.
- `graph.event_store.abandon(config, require_interrupt=False)` runs nothing and stores `Abandoned`. The phase is then `Stopped`, and the next event is dispatched.

**Recover an unfinished thread.** First make sure that no run is live in another process. The checkpoint shows the same phase for a live run.

- `graph.resume(event, config=config)` runs each step that is left. It does not store `event`.
- A new event drops each step that is left. The log keeps no record of it.
- `graph.event_store.abandon(config, require_interrupt=False)` runs nothing and stores `Abandoned`. The phase is then `Stopped`.

**Recover a stranded thread.** LangGraph does not list a stranded question as open. It lists each question of `Stranded.waiting` and the question of each failed step that asked one. `get_state(config).is_interrupted` is `True` when LangGraph lists one. The next call depends on these facts:

| `Stranded.failed` | LangGraph lists an open question | Recovery |
|---|---|---|
| Empty | No | See *No open question and no failed step* |
| Not empty | No | See *No open question and a failed step* |
| Empty or not empty | Yes | See *An open question* |

*No open question and no failed step.*

- `resume(event)` applies the `on_unresumable` policy of the graph. The default `"raise"` raises [`UnresumableError`](api.md#warnings). `"halt"` stores `Unresumable`, and the phase is then `Stopped`. `"warn"` warns and stores nothing.
- A new event drops each stranded question. The log keeps no record of it.
- `graph.event_store.abandon(config)` drops each question and stores `Abandoned`. The phase is then `Stopped`.

*No open question and a failed step.* Each failed step asked no question.

- `resume(event)` runs each failed step again. It does not store `event`. It drops each stranded question, and the log keeps no record of it.
- A new event drops each failed step and each stranded question. The log keeps no record of them.
- `graph.event_store.abandon(config)` drops each question and stores `Abandoned`. The phase is then `Stopped`.

*An open question.* `Stranded.waiting` is not empty, or a failed step asked a question.

- `resume({interrupt_id: answer})` with an id of `Stranded.waiting` runs the answer. It also runs each failed step again. It drops each stranded question, and the log keeps no record of it.
- Do not answer an id that is not in `Stranded.waiting`. A failed step can hold a stored answer for its question. A `resume()` with that id applies the stored answer and ignores its own value. See [issue 277](https://github.com/cadance-io/langgraph-events/issues/277).
- `resume(event)` with one event raises the `RuntimeError` of LangGraph for two or more open interrupts. Answer by id.
- A new event raises [`ThreadPausedError`](api.md#warnings).
- `graph.event_store.abandon(config)` drops each open question, also each stranded question and the question of each failed step. It stores `Abandoned`. The phase is then `Stopped`, and the next event is dispatched. `abandon(config, require_interrupt=False)` does the same.

`get_phase()` refuses these cases:

| Case | Error |
|---|---|
| The graph has no checkpointer | `ValueError` |
| The config names a `checkpoint_id`. With a `checkpoint_id`, LangGraph also reports each answered interrupt | `ValueError` |
| The value of a pending interrupt is not an `Interrupted` | [`UnreadableInterruptError`](#a-pending-interrupt-that-is-not-an-interrupted), as `get_state()` raises |
| The interrupt write of a step that this graph cannot schedule holds an entry that is not a LangGraph `Interrupt` | `ValueError` that names `abandon()` |

### A new event on a paused thread

A thread with an open interrupt takes no new event. `invoke()`, `ainvoke()`, `stream_events()`, `astream_events()`, [`pre_seed()`](testing.md#a-state-that-no-event-gives) and `apre_seed()` raise [`ThreadPausedError`](api.md#warnings) before they write anything. Without this refusal, the call would drop the open question, and the events of each handler that finished in the paused round.

Close each open question first, then make the call.

To close an open question, use one of these calls:

- `resume({id: answer})` answers a question by its interrupt id. The message of the error gives each id. See [Answers by interrupt id](#answers-by-interrupt-id).
- `resume({id: Dismissed(interrupted=...)})` closes a question without an answer, and the run goes on.
- `abandon()` ends the pause without an answer. See [Ending a pause without answering it](#ending-a-pause-without-answering-it-abandon).

`invoke()`, `ainvoke()`, `stream_events()` and `astream_events()` are not refused in these cases:

- The last run stopped on a failure, a cancel, a deadline or a signal, and no interrupt is open.
- The graph no longer registers the paused handler.
- The config names a `checkpoint_id`. The call then starts from that checkpoint.

`pre_seed()` and `apre_seed()` raise `ValueError` for a config that names a `checkpoint_id`, and for a thread with a step left to run, as after a failure.

WARNING: After a failure, also in a resume, or with a removed paused handler, the run can still drop the events of a handler that finished in the last round. To keep them, call `abandon()` before you send the event. After a failure, pass `require_interrupt=False`.

When the merge function (`reducer=`) of a reducer raises on the events of a finished round, it raises again at each new event, and at `get_state()` and `abandon()`. The thread keeps those events. Correct the reducer, then read `get_state(config)`:

- If a question is open, answer it. `abandon()` drops that question, also with `require_interrupt=False`.
- If no question is open, call `abandon(config, require_interrupt=False)` before you send the event.

This does not hold in two cases. A run with `durability="exit"` can store a new event while the merge function still raises. When `fn=` raises, the handler fails and its result is lost, as after any failed handler.

### Answers by interrupt id

When two handlers pause in parallel, one resume can answer both. Pass a mapping of LangGraph interrupt ids to answers to `resume()`, `aresume()`, `stream_resume()` or `astream_resume()`. Read the ids from `graph.compiled.get_state(config).interrupts`:

```python
...
snapshot = graph.compiled.get_state(config)
ids = {type(i.value): i.id for i in snapshot.interrupts}
graph.resume(
    {
        ids[OrderConfirmationRequested]: ApprovalSubmitted(approved=True),
        ids[AddressRequested]: Dismissed(interrupted=snapshot.interrupts[1].value),
    },
    config=config,
)
```

- An open interrupt that the mapping does not name stays open. The run stores the answers that it got, and the thread stays paused. The handlers of those answers run when a resume answers the last open interrupt of the round.
- A key that names no open interrupt raises `ValueError` before the graph runs. The thread keeps every question.
- Each question gets its own id, also when one handler step asks a second question. So a repeated answer, for example a double submit, raises `ValueError` while another question is open. When the thread is not paused, the `on_unresumable` policy applies. By default, `resume()` raises `UnresumableError`.
- A second question of a handler step that LangGraph older than 1.2.20 stored keeps the id of the first question after the upgrade. So a repeated first answer answers it.
- An empty mapping, or a value that is not an `Event`, raises `TypeError`.
- A single `Event` still answers a thread with one open interrupt. With more than one open interrupt, LangGraph refuses it with `RuntimeError`.
- A single `Event` names no question. So a repeated `resume(event)`, for example a double submit, answers the next open question.

`Dismissed(interrupted=...)` is the answer to a question that a person dismissed without an answer. The run dispatches it like any answer. Subscribe with `@on(Dismissed, interrupted=AddressRequested)` to react to one question. Unlike `abandon()`, it closes one question and the thread goes on.

For an interrupt whose frontend needs an action-discriminated dict, subclass `langgraph_events.agui.InterruptedWithPayload[PayloadT]`. See [Typed Interrupt Payloads](agui.md#typed-interrupt-payloads).

See the [approval pattern](patterns.md#expense-hitl) and [What changes safely](event-migrations.md#what-changes-safely).

### Ending a pause without answering it — `abandon()`

`graph.event_store.abandon(config, reason=...)` or `aabandon()` ends the pause without answering it. `graph.event_store` requires a checkpointer. `abandon()` settles one thread per call. Find the paused threads with `graph.event_store.threads_paused_on(EventClass, thread_ids=...)` or `athreads_paused_on()`:

```python
...
# candidates: thread ids from a server-side query.
paused = graph.event_store.threads_paused_on(OrderConfirmationRequested, thread_ids=candidates)
for config in paused:
    graph.event_store.abandon(config, reason="retiring OrderConfirmationRequested")
```

`thread_ids=` is required. The library does not read the whole store. See [Finding candidates server-side](retiring-interrupted.md#finding-candidates-server-side). Omit the class to get every listed thread that is paused. To check one thread, pass `thread_ids=[tid]`.

`abandon()` never dispatches the interrupt, and the interrupt never joins the event log. That is why it retires an `Interrupted` subclass: resuming every paused thread first would append the identity you are deleting. It appends a terminal [`Abandoned`](api.md#system-events) event, a [`Halted`](concepts.md#system-events) subtype. It leaves nothing scheduled. It preserves the writes of any completed sibling handler from the same fanned-out superstep. `Abandoned` is recorded, not dispatched. `.discarded` holds the qualnames of the discarded interrupts, joined with `", "`. It settles the latest checkpoint only. A historic checkpoint of the thread keeps its own `__interrupt__` write, so a replay against it still sees the pause. For a class that is already deleted, and for the threads that already answered the interrupt, see [Retiring an Interrupted subclass](retiring-interrupted.md).

WARNING: A release older than 0.29.0 cannot read an `Abandoned` event. A deployment rolled back below 0.29.0 raises `Cannot revive` on every read of an abandoned thread. Before you call `abandon()` in production, confirm that the previous production image also runs 0.29.0 or later.

WARNING: A run that is running on the thread overwrites what `abandon()` did, or the reverse, depending on ordering. Call `abandon()` only on a thread that no run uses.

`abandon()` raises `ValueError` that names the thread in two cases:

- The thread has no events to settle: it never ran, or it was only pre-seeded with reducer values. `require_interrupt=False` does not change this.
- The thread has no pending interrupt. Pass `require_interrupt=False` to settle such a thread anyway. It records `Abandoned(discarded="")`.

`abandon()` does not consult [`on_unresumable`](api.md#graph-execution). That setting governs an accidental no-op `resume()`, not a deliberate abandonment. A later `resume()` on an abandoned thread still raises [`UnresumableError`](api.md#warnings) under the default setting, naming the abandonment.

## Soft-timeout — `RunPaused`

Pass `deadline=time.monotonic() + budget` to any graph entry point (`invoke`, `ainvoke`, `astream_events`, `stream_events`, `resume`, `aresume`, `astream_resume`, `stream_resume`, or `AGUIAdapter.stream`). When the router observes a wall-clock time past the deadline between dispatch rounds, it emits a `RunPausedOnDeadline(elapsed_seconds=…)` and the run terminates cleanly.

`RunPaused` is the base class of every pause. It names no cause, so `RunPaused(...)` raises `TypeError`. `RunPausedOnDeadline` is the deadline pause. `RunPausedOnSignal` is the [signal pause](#pause-on-a-signal-runpausedonsignal). Match `RunPaused` to see every pause, or match a subclass to see one cause.

```python
...
from time import monotonic

log = graph.invoke(Started(data="job-42"), deadline=monotonic() + 25.0)

if log.latest(RunPaused):
    # Paused. The next `invoke()` or stream call on the same `thread_id`
    # continues from the LangGraph checkpoint, the same mechanism as a
    # normal follow-up turn. No Command(resume=...) is needed.
    ...
```

The router advances the cursor past `RunPaused`, so the next call excludes the old `RunPaused` from `new_events`. After a `Halted` event, `MaxRoundsExceeded` included, the next call dispatches its own seeds. It does not give the stored halt to a reducer. Unlike a `Halted` event, a `RunPaused` can reach a handler. Unlike `Interrupted`, which writes a pending interrupt task that `resume()` answers with `Command(resume=value)`, `RunPaused` writes **no** checkpoint task. The caller makes the next call with the same `thread_id` and a fresh deadline, and LangGraph replays from the last completed node.

Rules, shared with the signal pause:

- Set `deadline` strictly tighter than any hard cancellation the caller already has, such as `asyncio.wait_for` or LangGraph's `timeout=`, so that the pause fires first.
- Events emitted in the paused round are persisted in the event log but not dispatched, the same drop-on-pause semantic as `MaxRoundsExceeded`. Write handlers so that a stop at a round boundary leaves recoverable state.
- The first round of a run always dispatches, also with `deadline=0.0`. The resume round always dispatches: the router dispatches the resume value before it checks the deadline or the signal, so a pause does not lose the answer.
- `RunPaused` is emitted **at most once per run**, even when many parallel handlers are running when the deadline fires. A downstream projection can rely on one entry per pause.
- The check happens **only between rounds**, never inside a handler, so a handler that blocks cannot be preempted. The one exception is a [`RetryPolicy`](#retries) backoff, which reads the deadline and the signal before every wait and gives up instead of sleeping past them.

`RunPaused` has no default AG-UI wire mapping. See [Deadline and signal pauses](agui.md#deadline-and-signal-pauses).

### Pause on a signal — `RunPausedOnSignal`

A deadline is fixed when the run starts. To stop a live run early, pass `pause_on=` to the same entry points. The value is an object with an `is_set()` method, for example an `asyncio.Event` or a `threading.Event`. The `PauseSignal` protocol states this contract. The router calls `is_set()` between dispatch rounds. When it returns `True`, the router emits `RunPausedOnSignal(elapsed_seconds=…)` and the run ends cleanly.

```python
...
import asyncio

stopping = asyncio.Event()
log = await graph.ainvoke(seed, config=config, pause_on=stopping)

# At shutdown, the process sets the event. Each live run stops at its next round boundary.
stopping.set()
```

- `RunPausedOnSignal` is a subclass of `RunPaused`. Code that matches `RunPaused` also matches a signal pause. Match `RunPausedOnSignal` to tell the two causes apart.
- When the deadline has also expired, the router emits `RunPausedOnSignal`, not `RunPausedOnDeadline`.
- `elapsed_seconds` counts from the start of the run, also when the run has no deadline.
- The handler calls of the current round finish first. Give the run an outer grace period that is longer than one round.
- The value must be an instance with a callable `is_set`. Otherwise the entry point raises `TypeError` before any round runs. The common mistakes are `pause_on=stopping.is_set` and `pause_on=asyncio.Event`, the class. Pass the event itself. A type checker also rejects these values, because each entry point declares `pause_on: PauseSignal | None`.
- A `RetryPolicy` backoff reads the signal before every wait and gives up with a `HandlerAbandonedOnSignal`, which reaches no handler. See [Retries](#retries). Three rules apply to that give-up:
    - The router pauses over it instead of dispatching it. Two cases end the run without a `RunPausedOnSignal`, and the router still does not dispatch the give-up. A sibling handler interrupts in the same round: the run ends at the interrupt, the resume round dispatches the resume value and skips the give-up, and the resumed run reads its own `pause_on=`. The give-up lands in the last round that `max_rounds` allows: the run halts with `MaxRoundsExceeded`.
    - The first set read commits the run to a pause, also when the caller clears the signal between the two reads.
    - A backoff wait that is already in progress when the signal is set runs to its end, and `max_delay` bounds it. The policy gives up before the next wait.

### Stop on a signal — `CancelledOnSignal`

A pause waits for the current round to finish. A stop is immediate. To end a run at once, for example when a user stops it, pass `stop_on=` to `ainvoke()`, `aresume()`, `astream_events()`, `astream_resume()` or `AGUIAdapter.stream()`. The value follows the same `PauseSignal` contract as `pause_on=`. When `is_set()` returns `True`, the library cancels each running async handler, and the run ends on `CancelledOnSignal`.

```python
stopping = asyncio.Event()
log = await graph.ainvoke(seed, config=config, stop_on=stopping)

# When the user stops the run, the request handler sets the event.
stopping.set()
```

- The cancel goes to the handler step only, never to the run task. The checkpoint write is never cancelled.
- After the first cancel, the handler has a grace period of 1 second to clean up. After the grace period, the cancel repeats every 0.05 seconds until the handler ends.
- WARNING: a cleanup that takes longer than 1 second is cancelled again. To keep a longer cleanup, run it under `asyncio.shield()`.
- With `stop_on=` given, a cancel of the run task also gets the grace period and the repeated cancels. The run then stores a plain `Cancelled`.
- When the `is_set()` of the signal raises, the running async handler also gets the grace period and the repeated cancels. The run then raises the error of `is_set()`.
- The step of a stopped handler discards all the events of that handler. A sync handler is not interrupted, but its step also discards its events.
- `CancelledOnSignal.discarded` names each handler whose step the stop cut, joined with `", "`. It is `""` when the signal was set after the last handler step.
- When a sibling handler interrupts in the same round, the interrupt wins. The thread stores the question and no `CancelledOnSignal`. The resume stores one `HandlerCutOnSignal` for each cut handler, then dispatches the answer. No handler runs on `HandlerCutOnSignal`, and no later `CancelledOnSignal.discarded` names its handler.
- A stream (`astream_resume()`, `stream_resume()`, `AGUIAdapter.stream()`) does not yield `HandlerCutOnSignal`, because the resume command writes it. Only the stored log shows it.
- A stop can come before a resume applies its answers. `aresume()` and `astream_resume()` then raise `ResumeStoppedError`. The two cases are:
    - The signal is already set at the call. The resume runs nothing.
    - The signal is set while the resume replays a paused handler. The replay is cut, and its step fails, so LangGraph commits no checkpoint for it.
- After `ResumeStoppedError`, each cut question stays open with the same interrupt id, and its answer is not stored. Resume again to answer it. This holds for the durability `"sync"` (the default), `"async"` and `"exit"`.
- Each question is applied whole or not at all. When a resume answers several questions, a replay that ended before the stop keeps its answer. Only the cut questions stay open.
- The `seeds=` of `astream_resume()` and `stream_resume()` ride in the answer. The paused handler stores them, before the answer, when it applies the answer. So a resume that `ResumeStoppedError` stops stores no seed, also after several stopped resumes in a row. A handler that pauses again in the resume stores the seeds of each resume when it finishes.
- The seeds ride in the answer of the first answered interrupt, in checkpoint task order. A resume with `seeds=` raises `UnreadableInterruptError` before the run when the value of an answered interrupt is not an `Interrupted`. See [A pending interrupt that is not an `Interrupted`](#a-pending-interrupt-that-is-not-an-interrupted).
- A resume with `seeds=` and no `config` raises `ValueError` before the run.
- A resume with `seeds=` that answers no open interrupt raises `ValueError` before the run. A thread that is not paused gets the `on_unresumable` policy first.
- The `HandlerCutOnSignal` records stay after `ResumeStoppedError`. Each one states a fact of the paused round, no handler runs on it, and a later resume does not store it again.
- The resume of `AGUIAdapter.stream()` does not raise. It ends on `RUN_FINISHED` with `RunFinishedCancelledOutcome`, and the thread stays paused. See [Run outcomes](agui.md#run-outcomes).
- A stop set after the replay commits ends the run as any stop does, with `CancelledOnSignal`.
- `abandon()` on a thread paused after a cut stores no `HandlerCutOnSignal`. The next run clears the name of the cut handler.
- The cursor moves past `CancelledOnSignal`, so a new run on the same `thread_id` continues.

The router reads the signal between rounds, before it checks `max_rounds`:

- When the signal is set, the router stores `CancelledOnSignal`, also when no step discarded events. The events already stored stay, and no handler gets them.
- When the round already stores a `Halted`, for example the `Cancelled` of a cancelled run task, the router stores no `CancelledOnSignal`.
- When the signal is set after the last read of the router, the run ends normally.
- The first set read commits the run to the stop, also when the caller clears the signal later.

### Surfacing the pause inline

To turn a `RunPaused` into a user-visible system message in the same channel as the chat history, register a custom reducer that handles both `MessageEvent` and `RunPaused`:

```python
from langchain_core.messages import BaseMessage, SystemMessage
from langgraph.graph.message import add_messages
from langgraph_events import Event, MessageEvent, Reducer, RunPaused

def project(event: Event) -> list[BaseMessage]:
    if isinstance(event, MessageEvent):
        return event.as_messages()
    if isinstance(event, RunPaused):
        return [SystemMessage(
            id=f"sys-paused-{event.elapsed_seconds:.6f}",
            content=f"Paused after {round(event.elapsed_seconds)}s. "
                    f"Send a follow-up to continue.",
        )]
    return []

messages = Reducer[MessageEvent | RunPaused, BaseMessage](
    name="messages",
    event_type=(MessageEvent, RunPaused),
    fn=project,
    reducer=add_messages,
)
```

## Field Matchers

`@on(Event, field=Type)` dispatches only when `event.field` is a `Type` instance. When the handler signature includes a parameter named `field`, the value is injected:

```python
...
@on(Resumed, interrupted=OrderConfirmationRequested)
def handle(event: Resumed, interrupted: OrderConfirmationRequested) -> OrderConfirmed:
    # `interrupted` is guaranteed to be OrderConfirmationRequested.
    ...
```

- A matcher value is an `Event`, `Exception` or `Invariant` subclass, matched by `isinstance`, or a `str`, matched by equality.
- Field names are validated at graph construction. A typo raises `TypeError`.
- Omit the parameter to filter dispatch without injection.

## Handler Exceptions

Declare `raises=(ExceptionClass, ...)` on a `Command`, or via `raises=` on `@on(...)`. A caught exception emits `HandlerRaised` with the exception, the handler name and `source_event`. Subscribe with `@on(HandlerRaised, exception=…)` to react.

```python
...
class RateLimitError(Exception):
    def __init__(self, retry_after: float) -> None:
        super().__init__(f"retry after {retry_after}s")
        self.retry_after = retry_after


class Question(Namespace):
    class Ask(Command):
        question: str = ""
        raises = (RateLimitError,)

        class Answered(DomainEvent):
            answer: str = ""

        def handle(self) -> Question.Ask.Answered:
            if upstream_rate_limited():
                # Honored only under respect_retry_after=True; decorative here.
                raise RateLimitError(retry_after=0.2)
            return Question.Ask.Answered(answer=...)

    class RetriesExhausted(Halted):
        reason: str = ""


@on(HandlerRaised, exception=RateLimitError)
def backoff(event: HandlerRaised, exception: RateLimitError) -> Question.Ask:
    return Question.Ask(question=event.source_event.question)  # retry
```

- Every type in `raises=` must be covered by at least one handler, or graph construction fails with `TypeError`. A handler covers `X` when it has no field matchers, or only `exception=X` or a superclass. A non-`exception` matcher does not count. A handler counts only when it subscribes to `HandlerRaised` itself, not to a subtype such as `HandlerAbandonedOnSignal`.
- Only `Exception` subclasses are allowed. `BaseException`, `KeyboardInterrupt`, `SystemExit`, `GeneratorExit` and `asyncio.CancelledError` are rejected. `CancelledError` surfaces as `Cancelled`, a `Halted` subtype.
- An unhandled raise propagates and crashes the run. A handler of `HandlerRaised` can itself declare `raises=` to escalate.
- Use `HandlerRaised.source_event`, not `event`, for the triggering event. This avoids a kwarg collision.

A run on LangGraph is not fully deterministic in these points:

- The end of a failed round. When a handler raises, LangGraph cancels its siblings. It does not wait for a sibling that awaits in its `finally`, and the log can then hold a `Cancelled`.
- The log after a cancel of a round that runs two or more handlers. LangGraph does not wait until the checkpointer stored a `Cancelled`, so the log can miss it.
- Which error a round raises when two handlers raise. LangGraph can raise either one.
- When the error of an unsavable value comes. LangGraph can run more handlers first.

## Retries

Declare `retry=RetryPolicy(...)` alongside `raises=`, as a class attribute on a `Command` or via `retry=` on `@on(...)`. The library calls the handler again in place with exponential backoff. `HandlerRaised` fires only when the budget is spent, or when the run's `deadline=` or `pause_on=` cuts the backoff short. So a handler of `HandlerRaised` is an escalation handler.

```python
...
from langgraph_events import RetryPolicy


class Question(Namespace):
    class Ask(Command):
        ...  # the fields, `raises` and the handler, as above
        retry = RetryPolicy(max_attempts=3, base_delay=0.1, max_delay=10.0)


@on(HandlerRaised, exception=RateLimitError)
def give_up(event: HandlerRaised) -> Question.RetriesExhausted:
    return Question.RetriesExhausted(reason=str(event.exception))  # budget spent, or out of time
```

- `max_attempts` counts the **initial call**: `3` means one call plus two retries.
- Delay before retry *n* is `base_delay * 2 ** (n - 1)`, capped at `max_delay`. `strategy="constant"` uses `base_delay` as that ceiling on every retry.
- `jitter=True` (the default) samples the wait uniformly from `[0, ceiling]`, whatever the strategy. So `strategy="constant", jitter=True` still varies per retry, averaging `base_delay / 2`. Pass `jitter=False` for a flat wait.
- `on=(...)` narrows which exceptions retry. Each entry must **overlap** `raises=`: a subclass of a declared raise (`raises=(OSError,)`, `on=(ConnectionResetError,)`) or a superclass of one (`raises=(ConnectionResetError,)`, `on=(OSError,)`). Scope is decided at runtime by `isinstance(exc, on)`. Anything declared in `raises=` but outside `on=` surfaces on its first raise.
- `respect_retry_after=True` prefers a server-supplied `exception.retry_after` over the computed curve, clamped to `[0, max_delay]` and never jittered. A non-numeric or `bool` hint is ignored.
- Each wait emits a `HandlerRetried` (handler, `source_event`, exception, `attempt`, `delay_seconds`). `observe="log"` records a `WARNING` with the exception's type and message instead, and `observe="silent"` records neither. Only `observe="emit"` (the default) writes the event to the log, so only it contributes the `retry` edge to `HandlerRetried` in [`graph.namespaces()`](concepts.md#namespace-introspection-visualization). The `retry xN` annotation on the command shows under every setting.
- Declaring `retry=` without `raises=`, or an `on=` entry **disjoint from** every type in `raises=`, fails at graph construction with `TypeError`.
- Retries happen inside the handler node. They consume no `max_rounds` budget and write no checkpoint between attempts.
- A sleep is never *started* when it would land on or past the run's `deadline=`. The policy gives up at that point, even with attempts left. Nothing is clamped. An attempt that cannot finish before the deadline only delays the pause. A set `pause_on=` signal gives up the same way. See [Pause on a signal](#pause-on-a-signal-runpausedonsignal).
- A deadline give-up is a `HandlerAbandonedOnDeadline`. It is a `HandlerAbandoned`, which is a `HandlerRaised`, so an `@on(HandlerRaised, exception=X)` handler runs for it. An exhausted attempt budget, an out-of-`on=` exception and a handler with no policy each emit a plain `HandlerRaised`. Use `isinstance(event, HandlerAbandonedOnDeadline)` to tell "ran out of time" from "ran out of tries". `HandlerAbandoned` names no cause, so `HandlerAbandoned(...)` raises `TypeError`. The abandoned attempt emits no `HandlerRetried`, because no wait happened.
- **Handlers must be idempotent.** A retried handler re-runs from the top, including any `emit_custom` it fired before raising.
- **`HandlerRetried` carries the exception without its traceback.** Matchers and field injection work on the live instance, but `__traceback__` is detached. The terminal `HandlerRaised` keeps its own. For a *per-attempt* stack, capture it inside the handler while the frames are still live.
- Not to be confused with `langgraph.types.RetryPolicy`, which re-runs an entire LangGraph node. Import this one from `langgraph_events`.

See the [Error Recovery pattern](patterns.md#error-recovery).
