# MCP Adapter and Wire Contracts

`langgraph_events.mcp` serves an `EventGraph` as the tools of a [Model Context Protocol](https://modelcontextprotocol.io) server. It holds the adapter, the wire contracts, and the result types that a host reads. A contract turns the JSON arguments of a tool call into an event, or an event into JSON. `MCPAdapter` serves the contracts as four tools. See [The adapter](#the-adapter).

In this page, the host is the program that calls the tools of your server, for example an AI assistant. The wire model is the class whose fields are the keys of the JSON. An exact class is one class, and not one of its subclasses.

The main problem that a contract solves: a host sends a key with a wrong name. pydantic alone ignores that key, so the host never learns of the mistake. `parse()` refuses the key, and the error names its path.

## Install

```bash
pip install "langgraph-events[mcp]"
```

The extra installs `pydantic`, `jsonschema` and `fastmcp` (3.4.10 or later, before 5). An import of `langgraph_events.mcp` without the extra raises `ModuleNotFoundError` that names this command.

## Contracts

| Contract | Direction | What it holds |
|---|---|---|
| `Entry(model, build)` | JSON to an event | The wire model, and `build(model) -> Event` |
| `Answer(question_type, model, build)` | JSON to the answer of one `Interrupted` class | The interrupt class, the wire model, and `build(question, model) -> Event` |
| `View(event_type, model, render)` | One event class to JSON | The event class, the wire model, and `render(event) -> model` |

`Entry.of(EventClass)`, `Answer.of(InterruptClass, EventClass)` and `View.of(EventClass)` use the event dataclass as the wire model. With an explicit model, `build` gets the value that pydantic validates. For a dataclass or a pydantic model, this value is an instance of the model. For a `TypedDict` model, it is a `dict`. Use an explicit model to keep a field off the wire.

`Entry` and `Answer` have `schema()`. It returns a copy of the input schema, the JSON Schema to publish for the tool. `View` has no `schema()`. `Answer` and `View` are each for one exact class. `exact_class` gives that class with no type parameter.

### Entry

```python
from typing import Literal

from langgraph_events import IntegrationEvent
from langgraph_events.mcp import Entry


class StartReview(IntegrationEvent):
    title: str
    priority: Literal["low", "high"] = "low"


entry = Entry.of(StartReview)
entry.schema()
# {
#     "properties": {
#         "title": {"title": "Title", "type": "string"},
#         "priority": {
#             "default": "low",
#             "enum": ["low", "high"],
#             "title": "Priority",
#             "type": "string",
#         },
#     },
#     "required": ["title"],
#     "title": "StartReview",
#     "type": "object",
#     "additionalProperties": False,
# }
entry.parse({"title": "Q3 plan"})  # StartReview(title="Q3 plan", priority="low")
```

`parse()` raises `TypeError` when `build` returns a value that is not an `Event`. `parse()` does not catch an exception from `build`.

To refuse arguments that fit the schema, `build` can raise `InvalidArgumentsError` with a list of lines. `parse()` raises it as is.

```python
from pydantic import BaseModel

from langgraph_events import IntegrationEvent
from langgraph_events.mcp import Entry, InvalidArgumentsError


class SeatsBooked(IntegrationEvent):
    n: int


class Booking(BaseModel):
    n: int


def book(m: Booking) -> SeatsBooked:
    if m.n > 4:
        raise InvalidArgumentsError([f"$.n: {m.n} seats are not free"])
    return SeatsBooked(n=m.n)


try:
    Entry(Booking, book).parse({"n": 9})
except InvalidArgumentsError as exc:
    exc.errors  # ("$.n: 9 seats are not free",)
```

`InvalidArgumentsError` refuses one string with `TypeError`. `errors` is always a tuple.

### Answer

```python
from typing import Literal

from pydantic import BaseModel

from langgraph_events import IntegrationEvent, Interrupted
from langgraph_events.mcp import Answer, HostAdvice


class ApprovalRequested(Interrupted):
    draft: str = ""


class ApprovalSubmitted(IntegrationEvent):
    approved: bool


class Verdict(BaseModel):
    verdict: Literal["accept", "reject"]


verdict = Answer(
    ApprovalRequested,
    Verdict,
    lambda q, m: ApprovalSubmitted(approved=m.verdict == "accept"),
    host_advice=HostAdvice.HOST_CAN_DECIDE,
)
verdict.parse(ApprovalRequested(draft="Q3"), {"verdict": "accept"})
# ApprovalSubmitted(approved=True)
```

`build` gets the open question and the validated model. `Answer.parse(question, arguments)` raises `TypeError` when the question is not of the exact class `question_type`.

`host_advice` is the advice of the contract on who answers. `HostAdvice.ASK_PERSON` is the default: a person answers. `HostAdvice.HOST_CAN_DECIDE` means that the host can answer with no person. The library cannot check who decided an answer.

### View

```python
from dataclasses import dataclass

from langgraph_events import IntegrationEvent
from langgraph_events.mcp import View


class DraftWritten(IntegrationEvent):
    title: str


@dataclass(frozen=True)
class DraftCard:
    summary: str


view = View(DraftWritten, DraftCard, lambda e: DraftCard(summary=e.title))
view.dump(DraftWritten(title="Q3 plan"))  # {"summary": "Q3 plan"}
```

`dump()` writes each key by its alias, as the schema of the model names it. So a field with `alias=` has the same key in `dump()` and in the schema of an `Entry`. `dump()` raises `TypeError` when the event is not of the exact class `event_type`, or when `render` returns no instance of `model`. `dump()` raises pydantic's `PydanticSerializationError` when the value of an `Any` field has no JSON form.

### Refusals when a contract is built

A contract raises `ContractError` in these cases:

- `Entry.of`, `Answer.of` or `View` gets a class that is not an `Event`.
- A contract gets a parameterized class, for example `Box[int]` in place of `Box`.
- An event class is abstract, for example `RunPaused`.
- The question type of an `Answer` is not a subclass of `Interrupted`, or is `Interrupted` itself.
- `build` or `render` is not callable.
- pydantic has no JSON Schema for the model, for example for a callable field. The message names the field.
- The schema of the model is not an object, for example for `int`. For a view, this is the schema of the dump.
- The model of a view has no `isinstance` check, for example a `TypedDict`.

## What `parse()` checks

The input schema is the schema that pydantic gives for the model, in validation mode, with each class closed. A closed class node has `additionalProperties: false`. A class with `extra="allow"`, for example `HumanMessage` of LangChain, stays open as pydantic writes it. When the schema of the model is a `$ref` at the top level, for example for a recursive model, the input schema has the referenced node at the top level.

1. `parse()` checks the arguments against the input schema with `jsonschema` (Draft 2020-12). One `InvalidArgumentsError` holds each problem that the schema finds, one line per problem.
2. When the schema finds no problem, pydantic validates the arguments as strict JSON. The string `"yes"` is not a `bool`, and `3.0` is not an `int`. A list is accepted for a `tuple`. A pydantic error comes in its own `InvalidArgumentsError`.

Arguments that nest too deep for the schema check give one line: `$: the arguments nest too deep`. Over a JSON transport, the JSON parser of the transport can refuse deep arguments first. See [Argument errors](#argument-errors). A `ValueError` from a validator or from `__post_init__` becomes a line of `InvalidArgumentsError`. A `TypeError` from the constructor is raised as is. The schema does not check `format`, so pydantic refuses a string that is not a UUID or a date.

## Error lines

`InvalidArgumentsError.errors` holds one line per problem: the path, then the reason. A schema line names no value of the input. The path can hold a key of the input, with each control character escaped.

| Problem | Example line |
|---|---|
| Unknown key | `$.owner: the schema names no such key` |
| Missing key | `$.title: the schema requires this key` |
| Wrong type | `$.title: the schema expects a string` |
| Wrong type in a nullable field | `$.count: the schema expects an integer or null` |
| Value not in an `enum` | `$.priority: the schema expects one of 'low', 'high'` |
| Dict key that does not fit the key type | `$.counts.c: the schema expects a key name that is one of 'a', 'b'` |
| Value out of a numeric bound | ``$.seats: the value does not fit `maximum` 10 of the schema`` |
| Each other rule | ``$.seats: the value does not fit `uniqueItems` of the schema`` |

In a discriminated union, a problem in the member that the tag names gets its own line, for example `$.v.z: the schema names no such key`. A missing or unknown tag gives a line at the tag, for example `$.v.kind: the schema expects one of 'ask', 'tell'`. A union of two classes with no discriminator gives one line for the union, for example ``$.v: the value does not fit `anyOf` of the schema``. To get the path in a member, give the union a discriminator. A pydantic line has the location of pydantic as its path, and the `msg` of pydantic as its reason.

## Limits

A contract does not prove at build time that each key that the schema accepts reaches the model. You own the model, as you own `build`. An open shape behaves as in pydantic. A shape where the schema of pydantic and the parse of pydantic do not agree also behaves as in pydantic. In both cases, a key can be lost with no error. Examples:

- A union that holds a dict, for example `Model | dict[str, int]`. pydantic can build `Model` and ignore a key.
- `Json[Model]`. The schema accepts any string, and pydantic ignores an unknown key in the decoded value.
- A schema that you write by hand, for example `WithJsonSchema({"type": "object"})` on a model field. The contract does not close it.
- A dict key type that parses two keys to one, for example `dict[UUID, int]` with a lower-case and an upper-case spelling of one UUID.
- A dataclass field with `init=False`, also on an event class. The schema names the key, and pydantic ignores its value.
- A model with `validate_by_alias=False` and `validate_by_name=True`. The schema names the alias, and pydantic reads only the field name. So a key that the schema accepts is lost, and the field name is refused as an unknown key.

To keep each key, use a closed class or `dict[str, X]` in place of the first four shapes. Do not use `init=False` on a field of a wire model. Keep `validate_by_alias` on for a wire model.

## What a host reads

A host reads a thread as one `ThreadReport`, which holds no event. An open question is not in the log, so the events page does not show it. The question joins the log when the step that asked it finishes, after its last answer. Then the events page shows it when the server has a `View` for its exact class. A result that ran or read a thread also holds an `EventsPage`.

### The thread report

```json
{
  "thread": {
    "thread_id": "thread-7",
    "cursor": 2,
    "phase": {
      "questions": [
        {
          "interrupt_id": "8f1c",
          "type": "ApprovalRequested",
          "data": {"draft": "Q3 plan"},
          "answer_schema": {
            "additionalProperties": false,
            "properties": {"approved": {"title": "Approved", "type": "boolean"}},
            "required": ["approved"],
            "title": "ApprovalSubmitted",
            "type": "object"
          },
          "host_advice": "ask_person"
        }
      ],
      "unanswerable": [],
      "status": "waiting"
    },
    "state": null,
    "instruction": "Stop. Show each question to the person. Call review_answer only with the answer of the person."
  },
  "events": {
    "events": [{"index": 1, "type": "DraftWritten", "data": {"title": "Q3 plan"}}],
    "next": 2,
    "omitted": 0
  },
  "outcome": "read"
}
```

| Field | What it holds |
|---|---|
| `thread_id` | The id of the thread |
| `cursor` | The count of events in the log |
| `phase` | The phase of the thread, tagged by `status`. See the table below |
| `state` | The object that the state function of the server returns, or `null` with no state function. The function must return a `dict`. Else the report raises `TypeError` |
| `instruction` | The next step for the host. It follows from `phase` only |

### Phases

Each phase of [The phase of a thread](control-flow.md#the-phase-of-a-thread) has one reported form. `<p>` is the tool prefix of the server.

| `status` | Fields | `instruction` |
|---|---|---|
| `waiting`, a question with `ask_person` | `questions`, `unanswerable` | Stop. Show each question to the person. Call `<p>_answer` only with the answer of the person. |
| `waiting`, each question `host_can_decide` | `questions`, `unanswerable` | Answer each question with `<p>_answer`. Each answer must fit its answer_schema. |
| `waiting`, a question and an entry in `unanswerable` | `questions`, `unanswerable` | One of the two texts above, then: The thread also waits on an interrupt that no tool can answer. Tell the person. |
| `waiting`, no question | `questions`, `unanswerable` | This thread waits on a question that this server cannot take. Tell the person. |
| `failed` | `nodes` | Do not send or answer. A step of the thread failed. Tell the person that the server owner must recover the thread. |
| `unfinished` | `nodes` | Do not send or answer. A turn can be live. Read `<p>_status` later. If the status stays, tell the person. |
| `stranded` | `types` | Do not send or answer. The thread waits on a question of a step that this server no longer runs. Tell the person that the server owner must recover the thread. |
| `stopped`, reason `max_rounds` | `reason` | The last turn passed the round limit of the server. Tell the person that the last turn stopped, and give the reason that the phase states. `<p>_send` starts a new turn. |
| `stopped`, reason `deadline`, `pause_signal`, `paused`, `stop_signal` or `cancelled` | `reason` | The last turn stopped before it ended. The server does not continue it. Tell the person that the last turn stopped, and give the reason that the phase states. `<p>_send` starts a new turn. |
| `stopped`, reason `abandoned`, `unresumable` or `halted` | `reason` | The last turn ended on a stop of the graph. Tell the person that the last turn stopped, and give the reason that the phase states. `<p>_send` starts a new turn. |
| `settled` | none | The turn is finished. Show the result to the person. Call `<p>_send` only with an input that the person gives. |
| `not_started` | none | This thread holds no event. Call `<p>_send` only with an input that the person gives. |

A `waiting` phase lists each open interrupt one time. An interrupt whose exact class has an `Answer` contract is a question. Its data comes from the `View` of that exact class, or from `View.of(<class>)`. An interrupt with no contract is in `unanswerable`, with its type name, its node name and no id. A type name is the qualified name of the class, for example `Billing.Approval` for a class `Approval` inside a namespace `Billing`. So two classes with one name in two namespaces have two type names.

A `failed` phase holds only node names. A `stranded` phase holds only type names. The stored error text, each stored answer, the data of a stranded question and each open question of another step stay on the server.

`reason` of a `stopped` phase names the class of the last event, the most specific class first: `deadline` (`RunPausedOnDeadline`), `pause_signal` (`RunPausedOnSignal`), `paused` (another `RunPaused`), `stop_signal` (`CancelledOnSignal`), `cancelled` (`Cancelled`), `max_rounds` (`MaxRoundsExceeded`), `abandoned` (`Abandoned`), `unresumable` (`Unresumable`) and `halted` (`Halted` or another subclass).

### Outcomes

Each tool call gives one result. `outcome` tags it.

| `outcome` | Type | Fields | Tools |
|---|---|---|---|
| `ran` | `TurnRan` | `thread`, `events` | start, send, answer |
| `run_failed` | `TurnFailed` | `thread`, `events` | start, send, answer |
| `read` | `ThreadRead` | `thread`, `events` | status |
| `stale_cursor` | `StaleCursor` | `thread`, `message` | send, status |
| `send_refused` | `SendRefused` | `thread`, `message` | send |
| `stale_interrupt_id` | `StaleInterruptId` | `thread`, `message` | answer |
| `answer_refused` | `AnswerRefused` | `thread`, `message` | answer |
| `invalid_input` | `InvalidInput` | `message`, `errors` | each tool |
| `thread_refused` | `ThreadRefused` | `message` | each tool |

A refusal holds no events. `stale_cursor`, `send_refused`, `stale_interrupt_id` and `answer_refused` hold the report. `invalid_input` and `thread_refused` hold no report. `to_wire(result)` gives the JSON object of a result. `StartResult`, `SendResult`, `AnswerResult` and `StatusResult` hold the results of one tool.

### The events page

An `EventsPage` holds the shown events of the log from one index, in log order, up to a limit. An event is shown only when the server has a `View` for its exact class. A subclass of a viewed class is not shown.

| Field | What it holds |
|---|---|
| `events` | Each shown event: its `index` in the log, its qualified type name and its `data` from the view |
| `next` | The index from which the next read starts. When `omitted` is 0, it is the count of events in the log |
| `omitted` | The count of shown events from `next` that the page does not hold |

To read the rest, read again from `next`. Each shown event is then in one page only.

## The adapter

`MCPAdapter` serves one `EventGraph` as four tools for a host. A write tool returns after its turn ends. The turn runs in its own task, so a cancel of the call does not stop it. See [Limits of the adapter](#limits-of-the-adapter). The adapter passes no deadline to a run.

```python
import asyncio
import uuid

from fastmcp import Client, FastMCP
from langgraph.checkpoint.memory import InMemorySaver

from langgraph_events import EventGraph, IntegrationEvent, Interrupted, on
from langgraph_events.mcp import (
    Answer,
    Entry,
    EventLoopTurnLock,
    MCPAdapter,
    ThreadAction,
    View,
)
from langgraph_events.serde import NamespaceAwareSerde


class StartReview(IntegrationEvent):
    title: str


class DraftWritten(IntegrationEvent):
    title: str


class ApprovalRequested(Interrupted):
    draft: str = ""


class ApprovalSubmitted(IntegrationEvent):
    approved: bool


@on(StartReview)
def write(event: StartReview) -> DraftWritten:
    return DraftWritten(title=event.title)


@on(DraftWritten)
def ask(event: DraftWritten) -> ApprovalRequested:
    return ApprovalRequested(draft=event.title)


async def scope_thread(thread_id: str, action: ThreadAction) -> dict:
    # Check here that the caller can do `action` on `thread_id`.
    return {"configurable": {"thread_id": thread_id}}


async def new_thread_id() -> str:
    return str(uuid.uuid4())


graph = EventGraph(
    [write, ask], checkpointer=InMemorySaver(serde=NamespaceAwareSerde())
)
adapter = MCPAdapter(
    graph,
    name="review",
    entry=Entry.of(StartReview),
    answers=[Answer.of(ApprovalRequested, ApprovalSubmitted)],
    events=[View.of(DraftWritten)],
    thread=scope_thread,
    turn_lock=EventLoopTurnLock(),
    new_thread_id=new_thread_id,
)

server = FastMCP("reviews", tools=adapter.tools, on_duplicate="error")

async def main() -> None:
    async with Client(server) as client:
        started = await client.call_tool(
            "review_start", {"input": {"title": "Q3 plan"}}
        )
        thread = started.structured_content["thread"]
        answered = await client.call_tool(
            "review_answer",
            {
                "thread_id": thread["thread_id"],
                "interrupt_id": thread["phase"]["questions"][0]["interrupt_id"],
                "answer": {"approved": True},
            },
        )
        print(answered.structured_content["outcome"])  # ran


asyncio.run(main())
```

The example uses `NamespaceAwareSerde`, and this is recommended for each adapter. LangGraph's default serde stores the module and the short name of a class. So it cannot read back a class nested in a class, for example `Billing.Approval`. The adapter refuses such a class at build. See the refusals below.

`adapter.tools` holds `<name>_send`, `<name>_answer` and `<name>_status`. It also holds `<name>_start`, first, when you pass `new_thread_id=`. `<name>` is the `name=` of the adapter. It must match `[A-Za-z0-9_-]{1,57}`.

Pass `tools=adapter.tools` to `FastMCP`, or add each tool to a server with `server.add_tool(tool)`. The adapter has no `mount()` method. The tools are the only part of the adapter that a server holds.

`on_duplicate="error"` is recommended. With it, fastmcp raises `ValueError` when a tool name is already on the server. With the default of fastmcp, the new tool replaces the old tool, and fastmcp logs only a warning.

The adapter refuses its configuration with `ValueError` in these cases:

- The name does not match `[A-Za-z0-9_-]{1,57}`.
- The graph has no checkpointer.
- An `Interrupted` class that a handler return annotation names has no `Answer` for its exact class. An answer for a base class does not cover a subclass.
- The graph has a `context_schema`, and `turns=` is not given. The adapter passes no run context.

The check of the `Answer` contracts reads the return annotations of the handlers only. A handler with no return annotation can return an `Interrupted` with no `Answer`. Then the thread waits on an interrupt that the host cannot answer, and only the server owner can recover it. See [Limits of the adapter](#limits-of-the-adapter).

The adapter refuses its configuration with `ContractError` in these cases:

- `entry=` is an `Answer` or a `View`. Pass an `Entry`.
- An interrupt class of the graph, the question class of an `Answer`, or the class of a `View` is nested in a class, and the serde of the checkpointer is not a `NamespaceAwareSerde`. A serde that holds a `NamespaceAwareSerde` in its `serde` attribute, for example `EncryptedSerializer(cipher, NamespaceAwareSerde())`, is accepted.
- One of these classes is defined in a function body. No serde can read such a class back from a checkpoint. Define it at module level, or in a class body.

The adapter refuses `turn_lock=` with `TypeError` when it is not callable, or when it is a class that is not an async context manager. For example, `EventLoopTurnLock` is refused, and `EventLoopTurnLock()` is accepted.

`thread=` and `turn_lock=` are required. The adapter has no default for them.

`state=` takes a function. The function gets the `EventLog` of the thread and returns a `dict` of JSON values. Each report holds that `dict` as `state`. With no `state=`, `state` is `null`. The function runs for each report, also for a refusal that holds a report. A return value that is not a `dict` raises `TypeError`. The values of the `dict` are not checked.

The four operations are also methods: `start(input)`, `send(thread_id, cursor, input)`, `answer(thread_id, interrupt_id, answer)` and `status(thread_id, *, after=None, limit=50)`. `after` and `limit` are keyword-only. Each method returns the result type of its tool. Use them when you write your own tool functions:

```python
from fastmcp import Context

from langgraph_events.mcp import to_wire


@server.tool
async def approve(thread_id: str, interrupt_id: str, ctx: Context) -> dict:
    result = await adapter.answer(
        thread_id,
        interrupt_id,
        {"approved": True},
        progress=ctx.report_progress,
    )
    return to_wire(result)
```

A method trusts its arguments more than a tool does. `status()` raises `ValueError` for an `after` below 0 or a `limit` out of range. `start()` raises `RuntimeError` when the adapter has no `new_thread_id=`.

## Threads and access

The library holds no access model, and it makes no thread id. Two hooks of your code own both.

`thread=` is an async function. It takes the thread id of a call and a `ThreadAction`: `START`, `SEND`, `ANSWER` or `READ`. It returns the `RunnableConfig` of the thread. Each tool calls it before it reads the thread. To refuse the call, raise `ThreadRefusedError` with a message. The result is then `thread_refused` with that message, and it holds no thread data. So a thread that does not exist and a thread that the caller cannot use can give the same result.

The config that `thread=` returns must name the thread id that the hook got. Else the call raises `ValueError` with both ids, and nothing is read. The library never replaces a thread id. A `thread=` that is not an async function raises `TypeError` at the first call. A result that is not a mapping also raises `TypeError`.

`new_thread_id=` is an async function that makes the id of a new thread for `<name>_start`. When it returns the id of a thread that holds events, `start` raises `StoredThreadIdError`, and nothing runs. Without `new_thread_id=`, the adapter has no `<name>_start` tool.

WARNING: A host can send to a thread id that it guesses. When `new_thread_id=` returns an id that a host can guess, one host can make the `start` of another host fail with `StoredThreadIdError`. Return an id that a host cannot guess, for example `str(uuid.uuid4())`.

`<name>_start` calls the hooks in this order: `new_thread_id()`, then `thread=` with `ThreadAction.START`. Each call that passes the input check uses one new id, also a call that `thread=` refuses.

`<name>_send` takes a thread id from the host. On a thread with no event it runs the first turn, so a host can start a thread with an id that `thread=` accepts. That send calls `thread=` with `ThreadAction.SEND`, as each send does. So `thread=` cannot tell a send that makes a thread from a send to a thread that exists, unless it reads the thread itself. `<name>_start` takes no id: it makes one.

## One turn at a time

A host sends a call again, holds old values, and sends two calls at the same time. Two facts guard an answer, and each fact has one owner.

| Fact | Owner | Mechanism |
|---|---|---|
| Does a turn run on this thread now? | Your code | `turn_lock=` |
| Is this the question that the host saw? | LangGraph | The `interrupt_id` of the question |

The checkpoint does not show a turn that runs now. While the step of a question runs with its answer, the phase still shows that question. `start`, `send` and `answer` hold `turn_lock=` from before they read the phase until after they read the report. A second call on the thread waits for the lock. Then it reads the new phase. A second answer gets `stale_interrupt_id`. A second send gets `stale_cursor`, or `send_refused` when the first turn ended in a phase that takes no input, for example `waiting`. `status` takes no lock.

The steps from the lock to its release run in their own task. When the host cancels a call, or the call times out, the call raises `CancelledError` to fastmcp, and the host gets no result. The turn runs to its end, and then the lock is released. So an answer runs one time, and a later `<name>_status` shows the phase after the turn. A call that is cancelled while it waits for the lock still runs its turn when it gets the lock.

`turn_lock=` is a function of a config that returns an async context manager. A result that is not an async context manager raises `TypeError` at the first call.

`EventLoopTurnLock` keeps one `asyncio.Lock` for each thread id. Its scope is one event loop. A call from a second event loop waits for ever, or raises `RuntimeError`, when a call of the first event loop holds the lock. A server with two or more worker processes, or two event loops, must pass a lock on a shared store:

```python
import contextlib


@contextlib.asynccontextmanager
async def shared_lock(config):
    async with store.lock(f"turn:{config['configurable']['thread_id']}"):
        yield
```

WARNING: With no shared lock, the window is the whole time of the step. Two answers to one question can then both run. Pass a lock that each process of the server shares.

`turns=` takes an object with `astream_events(seed, *, config)` and `astream_resume(value, *, config)`. `EventGraph` has both, and it runs each turn when `turns=` is not given. Pass another object to run each turn in another process. Each check, the lock and each report stay in use. The adapter holds `turn_lock=` only while a method of that object runs. So each method must not return, raise, or finish a cancel before the run has stopped writing to the thread. A runner that cannot give that must hold its own lock on the thread for the life of the run, inside `turn_lock=`. The library does not check this.

## Serve over HTTP

Serve the tools over streamable HTTP with `server.http_app()`. Mount the app under a parent app as this example shows. Build the adapter of the first example with `thread=scope_thread` of this example:

```python
import contextlib

from fastmcp.server.auth import StaticTokenVerifier
from fastmcp.server.dependencies import get_access_token
from starlette.applications import Starlette
from starlette.routing import Mount

owners: dict[str, str] = {}  # Keep this map in your database.


async def scope_thread(thread_id: str, action: ThreadAction) -> dict:
    token = get_access_token()
    if token is None:
        raise ThreadRefusedError("The call has no access token.")
    if action is ThreadAction.START:
        owners[thread_id] = token.client_id
    elif owners.get(thread_id) != token.client_id:
        raise ThreadRefusedError("No thread with this id.")
    return {"configurable": {"thread_id": thread_id}}


adapter = MCPAdapter(
    graph,
    name="review",
    entry=Entry.of(StartReview),
    answers=[Answer.of(ApprovalRequested, ApprovalSubmitted)],
    events=[View.of(DraftWritten)],
    thread=scope_thread,
    turn_lock=EventLoopTurnLock(),
    new_thread_id=new_thread_id,
)
server = FastMCP(
    "reviews",
    auth=StaticTokenVerifier({"token-a": {"client_id": "a", "scopes": []}}),
    tools=adapter.tools,
    on_duplicate="error",
)
mcp_app = server.http_app(path="/", stateless_http=True)


@contextlib.asynccontextmanager
async def lifespan(app: Starlette):
    async with mcp_app.lifespan(app):
        yield
    await adapter.wait_for_turns()


app = Starlette(routes=[Mount("/mcp", app=mcp_app)], lifespan=lifespan)
```

Serve `app` with an ASGI server, for example `uvicorn`. The tools are then at `/mcp/`. `StaticTokenVerifier` is for a test. Use the auth provider of fastmcp that fits your identity service.

- Pass `path="/"` to `http_app()`. Without it, the route of the tools is `/mcp/mcp`.
- Enter the lifespan of `mcp_app` in the lifespan of the parent app. Without it, the session manager of fastmcp does not run, and each call fails.
- `stateless_http=True` makes fastmcp keep no session between two requests. The adapter needs no session: each call names its thread. With `stateless_http=False`, the tools give the same results.

`thread=` is the one gate for a thread id. The thread id is an argument of the host, so it is not trusted. Read the caller identity in the hook from the request, for example with `get_access_token()` of fastmcp. When the call has no identity, raise `ThreadRefusedError`. Do not use a default identity. `get_access_token()` gives `None` for a call that did not come over an HTTP request with a token, for example a call of the in-process client `Client(server)`.

The hook of the example records the owner of a thread at `START`. It refuses each other action of another caller, and each action on a thread with no owner. So a host cannot make a thread with `<name>_send`.

### Turns after a cancel

A host can stop its wait for a result, for example after a timeout. The turn of that call runs to its end on the event loop of the server, in both modes of `http_app()`. A later `<name>_status` shows the phase after the turn. A second answer to the same question waits for the lock and gets `stale_interrupt_id`.

`await adapter.wait_for_turns()` returns when each turn that runs now has ended. The example calls it in the shutdown of the parent app. WARNING: Without it, a stop of the server process does not wait for a turn of a cancelled call. In a measure with `uvicorn` and `SIGTERM`, the process ended during the turn, and the thread then read `unfinished`. Only the server owner can recover such a thread. To limit the wait, call `wait_for_turns()` in `asyncio.timeout(...)`.

## Tools

| Tool | Arguments | Results |
|---|---|---|
| `<name>_start` | `input`: an object that fits the `Entry` schema | `ran`, `run_failed`, `invalid_input`, `thread_refused` |
| `<name>_send` | `thread_id`, `cursor`: an integer of 0 or more, `input` | `ran`, `run_failed`, `stale_cursor`, `send_refused`, `invalid_input`, `thread_refused` |
| `<name>_answer` | `thread_id`, `interrupt_id`, `answer`: an object | `ran`, `run_failed`, `stale_interrupt_id`, `answer_refused`, `invalid_input`, `thread_refused` |
| `<name>_status` | `thread_id`, `after`: an integer of 0 or more, `limit`: an integer from 1 to 200. `after` and `limit` are optional | `read`, `stale_cursor`, `invalid_input`, `thread_refused` |

The `parameters` schema of each tool is closed: an unknown key gives `invalid_input`. The `Entry` schema is the schema of `input`. Each tool checks its arguments before it calls `thread=`. `<name>_answer` checks `answer` after it calls `thread=` and reads the thread, because the open question selects the schema. `<name>_status` is marked read-only.

### Cursor, pages and answers

- `cursor` is the count of events in the log. `<name>_send` takes the `cursor` of the last report of the thread. Another value gives `stale_cursor`, and nothing runs. So the cursor shows that the host saw the last state of the thread.
- After `stale_cursor` of `<name>_send`, read the `thread` report of the result. It holds the current cursor and phase. Follow `thread.instruction`. To send, call `<name>_send` again with the new `cursor`.
- `stale_cursor` of `<name>_status` means that `after` is past the end of the log. Read again with `after=0`.
- The events page of `ran` and `run_failed` holds the events of the turn. For `<name>_start` it starts at index 0. For `<name>_send` it starts at the `cursor` of the call. For `<name>_answer` it starts at the count of events before the answer.
- The page of a turn holds `EVENT_LIMIT_DEFAULT` (50) shown events at most. `<name>_status` takes `limit` from 1 to `EVENT_LIMIT_MAX` (200). Another value gives `invalid_input`.
- To read the rest of a page, pass its `next` as `after` of `<name>_status`. With no `after`, `<name>_status` starts the page at the end of the log, so the page holds no event. Pass `after=0` to read the events from the start.
- Call `<name>_answer` one time for each question, with its `interrupt_id`. Another open question stays open. Read the report of each result before the next answer.
- `answer_refused` means that the id names an open interrupt, and the server takes no answer for it. This is the case for an interrupt class with no `Answer`, for an open question of a thread with a failed step, and for an open question of a stranded thread. An answer there would run the failed step again, or drop each stranded question with no record.
- An id that no open question has gives `stale_interrupt_id`. The id of a question of a failed step is such an id. The text of `interrupt_id` is compared for equality only.

### Argument errors

`invalid_input` holds one line for each problem, as [Error lines](#error-lines) states. A line of the tool arguments has the location of pydantic as its path and the `msg` of pydantic as its reason, for example `$.cursor: Input should be greater than or equal to 0`.

Two kinds of arguments reach the tool only from an in-process client, for example `fastmcp.Client(server)`. Over a JSON transport, for example streamable HTTP, the JSON parser of the transport refuses them first with a JSON-RPC parse error, and the tool does not run:

- A string or a key with a lone surrogate, for example `"ok\ud800"`, has no JSON form. In process, it gives the line `$.input.title: the string holds a lone surrogate`, or `the key holds a lone surrogate` for a key.
- Arguments that nest too deep. In process, they give the line `$: the arguments nest too deep`.

`errors` holds 20 lines at most. When lines are left out, a last line gives their count, for example `10 more lines are not shown.` A line longer than 200 characters is cut, and it ends with `(cut)`.

### Text content

The text part of each tool result is the JSON of the structured result. A host that reads only the text gets each field: the ids, the cursor, the questions with their schemas, and the error lines.

### Progress

A write tool sends one progress notification for each item of the stream of the turn. The message names the event class only when the class has a `View`. When the progress function of a method raises, the error is logged, and the turn goes on with no more progress.

### Errors that end a call

An exception that is not a result goes to fastmcp as it is, and the host gets a tool error. An error of the turn itself gives `run_failed`. The error text stays in the log of the server, and the result holds no error text.

WARNING: The text of each of these exceptions reaches the host in the tool error. Do not put a secret in it. To hide the text, build the server with `FastMCP(..., mask_error_details=True)`.

- An exception from `thread=`, other than `ThreadRefusedError`.
- An exception from `new_thread_id=`, and `StoredThreadIdError`, which names the new id.
- The `ValueError` of a `thread=` hook that returns another thread id. It names both ids.
- An exception from the `build` of an `Entry` or an `Answer`, other than `InvalidArgumentsError`.
- An exception from `turn_lock=` or from the lock.
- An exception from the `state=` function or from a `render` of a `View`.

## Limits of the adapter

A host can send to a thread only in some phases. The send rule:

| Phase before the send | `<name>_send` |
|---|---|
| `not_started`, `settled` | Runs |
| `stopped`, each reason | Runs. After a stop on `max_rounds`, the next event is dispatched |
| `waiting` | `send_refused` |
| `failed`, `unfinished` | `send_refused` |
| `stranded` | `send_refused` |

`send_refused` has one fixed message: "The thread takes no new input now. Follow thread.instruction." `thread.instruction` gives the next step.

A `failed`, an `unfinished` and a `stranded` thread need the server owner. `unfinished` can also show a turn that runs now: a `status` read while a turn of the server runs gives it. The library cannot tell a live turn from a turn whose process stopped. So it gives the host no interval for "Read `<name>_status` later". You decide how long a turn of your graph can run.

The recovery for the server owner, measured on this release. `event` is any event. `abandon` is `graph.event_store.abandon(config, require_interrupt=False)`.

| Phase | `graph.resume(event, config=config)` | `abandon` |
|---|---|---|
| `failed`, a later step failed | Runs the step that was left. It does not dispatch `event`, and the log does not hold it | Runs nothing, stores `Abandoned`. The thread reads `stopped`, and a send runs |
| `failed`, the step of the question failed after its answer (issue 277) | Runs that step again and applies the stored answer, not `event` | Same |
| `unfinished` | Runs the step that was left. It does not dispatch `event` | Same |
| `stranded` | Raises `UnresumableError`. Nothing changes | Same. Only this call settles the thread |
| `waiting`, each interrupt in `unanswerable` | Takes `event` as the answer of the interrupt and runs the turn | Same |

Other limits:

- `status` takes no lock. So it can show a question whose answer runs now.
- `status` reads the phase and the log in two reads. A turn that ends between the two reads gives a report whose phase is from before the turn, and whose cursor and events are from after it. Read `<name>_status` again. The core gives no one read of both.
- A cancel of a call does not stop its turn. A stop of the server process does not wait for the turn. Call `wait_for_turns()` in the shutdown of the server. See [Serve over HTTP](#serve-over-http).
- The adapter registers no MCP resources. `<name>_status` gives the report and each page of the log.
- The library ships no lock on a shared store. `EventLoopTurnLock` is for one event loop only.
- The adapter has no tool that recovers a `failed`, an `unfinished` or a `stranded` thread. The server owner recovers it, as the table above states.
- The adapter does not use MCP elicitation. A question reaches the person only through the host.
- An exception of a turn task after its call was cancelled reaches no caller. asyncio logs it.
- With `LANGGRAPH_STRICT_MSGPACK=true`, LangGraph's default serde refuses each class that you do not register, also a class at module level. The adapter does not check this case. In a measure on this release, `NamespaceAwareSerde` read the classes of a graph in this case.
- A second `<name>_start` after a lost reply makes a second thread.
- `host_advice` and each `instruction` are advice to the host. The server cannot check what the host does.
