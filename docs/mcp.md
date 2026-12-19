# MCP Wire Contracts

`langgraph_events.mcp` holds the wire contracts for a [Model Context Protocol](https://modelcontextprotocol.io) server, and the result types that a host reads. A contract turns the JSON arguments of a tool call into an event, or an event into JSON. The adapter that serves these contracts as MCP tools is not part of this release yet. Today, your own server code can use a contract with no adapter.

In this page, the host is the program that calls the tools of your server, for example an AI assistant. The wire model is the class whose fields are the keys of the JSON. An exact class is one class, and not one of its subclasses.

The main problem that a contract solves: a host sends a key with a wrong name. pydantic alone ignores that key, so the host never learns of the mistake. `parse()` refuses the key, and the error names its path.

## Install

```bash
pip install "langgraph-events[mcp]"
```

The extra installs `pydantic` and `jsonschema`. An import of `langgraph_events.mcp` without the extra raises `ModuleNotFoundError` that names this command.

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

Arguments that nest too deep for the schema check give one line: `$: the arguments nest too deep`. A `ValueError` from a validator or from `__post_init__` becomes a line of `InvalidArgumentsError`. A `TypeError` from the constructor is raised as is. The schema does not check `format`, so pydantic refuses a string that is not a UUID or a date.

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

A host reads a thread as one `ThreadReport`, which holds no event. An open question is not in the log, so the events page does not show it. The question joins the log when the step that asked it finishes, after its last answer. Then the events page shows it when the server has a `View` for its exact class. A result that ran or read a thread also holds an `EventsPage`. The adapter that makes these results is not part of this release yet.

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
