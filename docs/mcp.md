# MCP Wire Contracts

`langgraph_events.mcp` holds the wire contracts for a [Model Context Protocol](https://modelcontextprotocol.io) server, and the result types that a host reads. A contract turns JSON tool arguments into an event, or an event into JSON. The adapter that serves these contracts as MCP tools is not part of this release yet.

## Install

```bash
pip install "langgraph-events[mcp]"
```

The extra installs `pydantic` and `jsonschema`. An import of `langgraph_events.mcp` without the extra raises `ModuleNotFoundError` that names this command.

## Contracts

A contract states how one exact class goes on the wire. `pydantic` derives the JSON Schema of each contract, validates each argument and dumps each event.

| Contract | Direction | What it holds |
|---|---|---|
| `Entry(model, build)` | JSON to an event | The wire model, and `build(model) -> Event` |
| `Answer(question_type, model, build)` | JSON to the answer of one `Interrupted` class | The interrupt class, the wire model, and `build(question, model) -> Event` |
| `View(event_type, model, render)` | One event class to JSON | The event class, the wire model, and `render(event) -> model` |

`Entry` and `Answer` have `schema()`. It returns a copy of the JSON Schema of the argument. `View` has no `schema()`.

`Answer` and `View` are each for one exact class. They do not cover a subclass. `exact_class` gives that class with no type parameter: `question_type` of an `Answer`, `event_type` of a `View`.

### Entry

`Entry.of(EventClass)` uses the event dataclass as the wire model:

```python
from typing import Literal

from langgraph_events import IntegrationEvent
from langgraph_events.mcp import Entry


class StartReview(IntegrationEvent):
    title: str
    priority: Literal["low", "high"] = "low"


entry = Entry.of(StartReview)
entry.schema()  # {"type": "object", "properties": {...}, "additionalProperties": False, ...}
entry.parse({"title": "Q3 plan"})  # StartReview(title="Q3 plan", priority="low")
```

To keep a field off the wire, pass a model and a `build` function. `build` gets the validated model, never a dict:

```python
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from langgraph_events import IntegrationEvent
from langgraph_events.mcp import Entry


class NoteAdded(IntegrationEvent):
    note: HumanMessage


class ReviewRequest(BaseModel):
    text: str


entry = Entry(ReviewRequest, lambda m: NoteAdded(note=HumanMessage(m.text)))
```

`parse()` raises `TypeError` when `build` returns a value that is not an `Event`. The message names the contract.

### Answer

`Answer.of(InterruptClass, EventClass)` uses the answer event as the wire model. `build` returns the answer and ignores the question. With an explicit model, `build` gets the open question and the validated model:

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


approval = Answer.of(ApprovalRequested, ApprovalSubmitted)
verdict = Answer(
    ApprovalRequested,
    Verdict,
    lambda q, m: ApprovalSubmitted(approved=m.verdict == "accept"),
    host_advice=HostAdvice.HOST_CAN_DECIDE,
)
```

`Answer.parse(question, arguments)` raises `TypeError` when the question is not of the exact class `question_type`.

`host_advice` holds the advice of the contract on who answers the question. `HostAdvice.ASK_PERSON` is the default: a person answers. `HostAdvice.HOST_CAN_DECIDE` means that the host can answer with no person. The library cannot check who decided an answer.

### View

`View.of(EventClass)` dumps the event dataclass. With an explicit model, `render` makes the wire model from the event:

```python
from dataclasses import dataclass

from langgraph_events import IntegrationEvent
from langgraph_events.mcp import View


class DraftWritten(IntegrationEvent):
    title: str
    reviewers: tuple[str, ...] = ()


@dataclass(frozen=True)
class DraftCard:
    summary: str


View.of(DraftWritten).dump(DraftWritten(title="Q3 plan", reviewers=("ana",)))
# {"title": "Q3 plan", "reviewers": ["ana"]}
View(DraftWritten, DraftCard, lambda e: DraftCard(summary=e.title))
```

`View.dump(event)` raises `TypeError` when the event is not of the exact class `event_type`. The dump of a subclass through the model of its base drops the fields of the subclass. `View.dump(event)` also raises `TypeError` when `render` returns a value that is not an instance of `model`.

A view only dumps, so it checks the serialization schema of its model. A custom serializer is accepted when it has a return type. A field of type `Any` is accepted. `View.dump(event)` raises pydantic's `PydanticSerializationError` when the value of such a field has no JSON form, for example an instance of an arbitrary class.

### Classes that a contract refuses

A contract raises `ContractError` when it is built in these cases:

- `Entry.of`, `Answer.of` or `View` gets a class that is not an `Event`.
- An event class is abstract, for example `RunPaused`. No event of that exact class can exist.
- The question type of an `Answer` is not a subclass of `Interrupted`, or is `Interrupted` itself.

A contract accepts each concrete event class that `invoke()` and `resume()` accept. For example, the event of an `Entry` can be an `Interrupted` subclass.

### Field types

A contract raises `ContractError` when it is built in these cases:

- pydantic has no JSON Schema for a field type, for example for a callable or for a field of an arbitrary class. The message names the field.
- A field type holds a name that is not defined.
- The schema of the model is not an object, for example for `int`. For a view, this is the schema of the dump.
- A custom serializer of a view model has no return type.
- The model of a view has no `isinstance` check, for example a `TypedDict` or `list[int]`. `dump()` cannot check that `render` returns an instance of it.
- The schema of an `Entry` or an `Answer` breaks a rule of [Input schema rules](#input-schema-rules).

These field types are accepted: scalars, enums, `Literal`, `UUID`, `datetime`, lists, tuples, sets, `dict[str, X]`, nested models, dataclasses, `TypedDict`, `Model | None`, `int | str`, `list[int] | Model`, discriminated unions, recursive models, `Any` and a message class such as `HumanMessage`.

### Strict validation

`parse()` first validates the arguments against the JSON Schema that `schema()` returns, with `jsonschema`. When the schema finds a problem, `parse()` raises `InvalidArgumentsError` and does not run pydantic. Else pydantic validates the arguments as strict JSON. The string `"yes"` is not a `bool`, and `"3"` is not an `int`. A list is accepted for a `tuple`. A string is accepted for a `Literal`, a `datetime`, and an enum whose values are strings.

`InvalidArgumentsError.errors` holds one line per problem: the path and the reason. One error holds each problem that the schema finds: unknown keys, missing keys and wrong types together. A rule of the schema that pydantic does not check also gives a line, for example the unique items of a `frozenset`. A line of the schema has a path such as `$.sections[0].heading` and a fixed reason, for example "the value does not fit \`type\` of the schema".

A value that the schema accepts and pydantic refuses comes in its own `InvalidArgumentsError`, with the lines of pydantic. These cases are known:

- The schema does not check `format`. pydantic refuses a string that is not a UUID, a date or a datetime.
- JSON Schema counts `3.0` as an integer. pydantic refuses `3.0` for an `int`.
- A validator or a constructor refuses the value.

A line of pydantic has the location of pydantic as its path. It can hold the tag of a union member, for example `$.when.datetime` for a field `datetime | int`.

A `ValueError` from a validator or from `__post_init__` becomes a line of `InvalidArgumentsError`. A `TypeError` from the constructor is raised as is, because `parse()` cannot tell it apart from a bug in the constructor. To refuse a value in a constructor, raise `ValueError`.

### Unknown keys

`parse()` refuses a key that the schema does not name. Each object schema of a class gets `additionalProperties: false`. A class that keeps extra keys with `extra="allow"`, for example a message class, has `additionalProperties: true` and accepts them.

The schema is the only rule for keys. So a field with a validation alias takes the alias as its key, and a `computed_field` key that a host sends is refused.

The schema does not state the other rules of a model. A field validator, a `"before"` validator or a custom `__init__` is code of the model. It can refuse a value that the schema allows, or remove a key. The contract does not check this code.

### Input schema rules

`parse()` checks the arguments against the schema, then pydantic builds the model. A key that the schema accepts and the model does not read is lost with no error. So when a contract for an `Entry` or an `Answer` is built, it checks three rules on each node of the schema: the root, each definition and each nested position. A node that breaks a rule raises `ContractError`. The message names the field or the class, the problem and the fix.

1. **Each keyword of the node is on a closed list.** The list holds what pydantic 2.12 to 2.14 writes for the field types above. The check refuses each other keyword.

   | Class | Keywords |
   |---|---|
   | Annotation, which changes no result | `title`, `description`, `default`, `examples`, `deprecated`, `readOnly`, `writeOnly`, `format`, `discriminator` |
   | Value rule, which `jsonschema` checks | `type`, `enum`, `const`, `required`, `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `multipleOf`, `minLength`, `maxLength`, `pattern`, `minItems`, `maxItems`, `uniqueItems`, `minProperties`, `maxProperties` |
   | Applicator, which the check goes into | `properties`, `items`, `prefixItems`, `additionalProperties`, `propertyNames`, `anyOf`, `oneOf`, `$ref`, `$defs` |

   `jsonschema` checks no `format`. pydantic checks it, see [Strict validation](#strict-validation).

2. **Each node that can hold an object states its keys.** pydantic must make the node from a class, a dict type or `Any`:
   - A class node has `additionalProperties: false`. It has `additionalProperties: true`, or a schema, only when the class keeps extra keys with `extra="allow"`. The class reads each key of `properties`.
   - A dict node has `additionalProperties` as the schema of its values. Its key type keeps each input key apart: `str`, a `Literal` of strings, or an enum of strings that does not define `_missing_`.
   - An `Any` node accepts each value, and pydantic keeps the value as it is. This rule is the same at each position, so `Any`, `list[Any]` and `dict[str, Any]` are accepted.
   - A change of the node after pydantic made it is refused when it changes `properties` or `additionalProperties`.

3. **A union with two or more members that can hold an object has a discriminator.** See [Unions](#unions).

The contract refuses these forms when it is built:

| Form | Rule | Reason |
|---|---|---|
| `Json[Model]` | 1: `contentMediaType`, `contentSchema` | `jsonschema` does not check the content of a JSON string |
| A dict key type with a pattern | 1: `patternProperties` | The check does not judge a key pattern |
| A keyword that is not on the list, for example `not` from a hand-written schema | 1 | The check cannot judge it |
| `WithJsonSchema(...)` on a field that can hold an object | 2 | No class, dict type or `Any` made the node |
| `json_schema_extra` or `__get_pydantic_json_schema__` that changes `properties` or `additionalProperties` | 2 | The class does not read the key, or ignores extra keys |
| `AliasPath` or `AliasChoices` as a validation alias | 2 | The schema can name one plain key only |
| A dataclass field with `init=False` | 2 | The class does not read the key |
| `validate_by_alias=False` with an alias, in pydantic 2.12 | 2 | The schema names the alias, and the class reads the name. pydantic 2.14 names the name, and the contract is accepted |
| A dict key of the type `UUID`, `int`, `float`, `Decimal` or `date` | 2 | pydantic can parse two input keys to one key, for example `"1"` and `"01"` |
| A dict key of the type `str` with `to_lower`, `to_upper` or `strip_whitespace` | 2 | Two input keys can become one key |
| A dict with `str` keys, when a class of the model sets `str_to_lower`, `str_to_upper` or `str_strip_whitespace` in its config | 2 | Two input keys can become one key |
| Two members that can hold an object, with no discriminator or with a discriminator function | 3 | pydantic can build a member that ignores a key |

To fix a refused form, use a form that the rules accept, or pass a model that holds only wire fields and convert the value in `build`.

### Unions

A contract for an `Entry` or an `Answer` refuses, when it is built, a union in which two or more members can be an object and no discriminator selects one member. Examples are `ModelA | ModelB`, `Model | dict[str, int]` and `dict[str, int] | dict[str, str]`. The rule applies at each position: a field, a list item, a dict value and a field of a nested model. The rule also applies to members that have a `Literal` tag but no discriminator.

Reason: the schema accepts an object that one member names in full. pydantic can build another member that ignores a key of the object, so the key is lost with no error. To fix the union, give it a discriminator with `Field(discriminator="<tag field>")`, or use one object shape.

These unions are accepted: a union with a discriminator on a field, `Model | None`, `int | str` and `list[int] | Model`. A discriminator function, for example `Discriminator(<function>)`, is refused, because it can pick another member than the tag that `jsonschema` reads.

For a discriminated union, a problem in the member that the tag names gets its own line, for example `$.v.z: the schema names no such key`. This holds when the tag is a string and the union is not nested in another discriminated union. Else the line names the union, for example ``$.v: the value does not fit `oneOf` of the schema``.

A view does not check this rule, because `dump()` reads no input.

## What a host reads

A host reads a thread as one `ThreadReport`. The report holds no event. A result that ran or read a thread also holds an `EventsPage`. The adapter that makes these results is not part of this release yet. This section states the types and the rules that it will use.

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
| `waiting`, no question | `questions`, `unanswerable` | This thread waits on a question that this server cannot take. Tell the person. |
| `failed` | `nodes` | Do not send or answer. A step of the thread failed. Tell the person that the server owner must recover the thread. |
| `unfinished` | `nodes` | Do not send or answer. A turn can be live. Read `<p>_status` later. If the status stays, tell the person. |
| `stranded` | `types` | Do not send or answer. The thread waits on a question of a step that this server no longer runs. Tell the person. |
| `stopped`, reason `max_rounds` | `reason` | The last turn passed the round limit of the server. Tell the person. `<p>_send` starts a new turn. |
| `stopped`, reason `deadline`, `pause_signal`, `paused`, `stop_signal` or `cancelled` | `reason` | The last turn stopped before it ended. The server does not continue it. Tell the person. `<p>_send` starts a new turn. |
| `stopped`, reason `abandoned`, `unresumable` or `halted` | `reason` | The last turn ended on a stop of the graph. `<p>_send` starts a new turn. |
| `settled`, `not_started` | none | Send the next input with `<p>_send`. |

The text of an instruction has no backticks. The table uses them to mark a tool name.

A `waiting` phase lists each open interrupt one time. An interrupt whose exact class has an `Answer` contract is a question: its `interrupt_id`, its type name, its data, the `answer_schema` of the contract and its `host_advice`. The data comes from the `View` of that exact class, or from `View.of(<class>)` when the server has no view for it. An interrupt with no contract is in `unanswerable`, with its type name and its node name, and with no id.

A `failed` phase holds only node names. A `stranded` phase holds only type names. The stored error text, each stored answer, the data of a stranded question and each open question of another step stay on the server.

`reason` of a `stopped` phase names the class of the last event, the most specific class first:

| `reason` | Event class |
|---|---|
| `deadline` | `RunPausedOnDeadline` |
| `pause_signal` | `RunPausedOnSignal` |
| `paused` | Another subclass of `RunPaused` |
| `stop_signal` | `CancelledOnSignal` |
| `cancelled` | `Cancelled` |
| `max_rounds` | `MaxRoundsExceeded` |
| `abandoned` | `Abandoned` |
| `unresumable` | `Unresumable` |
| `halted` | Another subclass of `Halted`, or `Halted` |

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

A refusal holds the report and no events. `InvalidInput` and `ThreadRefused` hold no thread data. `to_wire(result)` gives the JSON object of a result. The aliases `StartResult`, `SendResult`, `AnswerResult` and `StatusResult` hold the results of each tool, tagged by `outcome`.

### The events page

An `EventsPage` holds the shown events of the log from one index, in log order, up to a limit. An event is shown only when the server has a `View` for its exact class. A subclass of a viewed class is not shown.

| Field | What it holds |
|---|---|
| `events` | Each shown event: its `index` in the log, its type name and its `data` from the view |
| `next` | The index from which the next read starts. When `omitted` is 0, it is the count of events in the log |
| `omitted` | The count of shown events from `next` that the page does not hold |

To read the rest, read again from `next`. Each shown event is then in one page only.
