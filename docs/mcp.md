# MCP Wire Contracts

`langgraph_events.mcp` holds the wire contracts for a [Model Context Protocol](https://modelcontextprotocol.io) server. A contract turns JSON tool arguments into an event, or an event into JSON. The adapter that serves these contracts as MCP tools is not part of this release yet.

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

A view only dumps, so it checks the serialization schema of its model. A custom serializer is accepted when it has a return type.

### Classes that a contract refuses

A contract raises `ContractError` when it is built in these cases:

- `Entry.of`, `Answer.of` or `View` gets a class that is not an `Event`.
- An event class is abstract, for example `RunPaused`. No event of that exact class can exist.
- The question type of an `Answer` is not a subclass of `Interrupted`, or is `Interrupted` itself.

A contract accepts each concrete event class that `invoke()` and `resume()` accept. For example, the event of an `Entry` can be an `Interrupted` subclass.

### Field types

A field type that pydantic can read is accepted, a message class too. A contract raises `ContractError` when it is built in these cases:

- pydantic has no JSON Schema for a field type, for example for a callable or for a field of an arbitrary class. The message names the field.
- A field type holds a name that is not defined.
- The schema of the model is not an object, for example for `int`. For a view, this is the schema of the dump.
- A field has an empty schema, as for `Any` or `object`.
- A custom serializer of a view model has no return type.
- The model of a view is not a class, for example a `TypedDict`. `dump()` cannot check that `render` returns an instance of it.
- A union in the model of an `Entry` or an `Answer` has two or more members that can be an object, and no discriminator. See [Unions](#unions).

### Strict validation

`parse()` first validates the arguments against the JSON Schema that `schema()` returns, with `jsonschema`. When the schema finds a problem, `parse()` raises `InvalidArgumentsError` and does not run pydantic. Else pydantic validates the arguments as strict JSON. The string `"yes"` is not a `bool`, and `"3"` is not an `int`. A list is accepted for a `tuple`. A string is accepted for a `Literal`, a `datetime`, and an enum whose values are strings.

`InvalidArgumentsError.errors` holds one line per problem: the path and the reason. One error holds each problem that the schema finds: unknown keys, missing keys and wrong types together. A rule of the schema that pydantic does not check also gives a line, for example the unique items of a `frozenset`. A line of the schema has a path such as `$.sections[0].heading` and a fixed reason, for example "the value does not fit \`type\` of the schema".

A value that the schema accepts and pydantic refuses comes in its own `InvalidArgumentsError`, with the lines of pydantic. These cases are known:

- The schema does not check `format`. pydantic refuses a string that is not a UUID, a date or a datetime.
- JSON Schema counts `3.0` as an integer. pydantic refuses `3.0` for an `int`.
- pydantic refuses a dict key that does not parse to the key type, for example `"x"` for `dict[int, int]`.
- A validator or a constructor refuses the value.

A line of pydantic has the location of pydantic as its path. It can hold the tag of a union member, for example `$.when.datetime` for a field `datetime | int`. It holds `[key]` after the key of a dict when the key is wrong, for example `$.by_id.x.[key]`.

A `ValueError` from a validator or from `__post_init__` becomes a line of `InvalidArgumentsError`. A `TypeError` from the constructor is raised as is, because `parse()` cannot tell it apart from a bug in the constructor. To refuse a value in a constructor, raise `ValueError`.

### Unknown keys

`parse()` refuses a key that the schema does not name. The schema states this rule: each object schema with properties gets `additionalProperties: false`. A class that allows extra keys, for example a message class, keeps `additionalProperties: true` in its schema and accepts them.

The schema is the only rule for keys. So a field with a validation alias takes the alias as its key, and a `computed_field` key that a host sends is refused.

The schema does not state the other rules of a model. A field validator, a `"before"` validator or a custom `__init__` can refuse a value that the schema allows.

A class that ignores extra keys can get a schema that allows them, through `json_schema_extra={"additionalProperties": True}`. Its schema then accepts an unknown key, and pydantic drops it with no error. Do not set `additionalProperties` in `json_schema_extra`. To keep extra keys, set `extra="allow"`.

### Unions

A contract for an `Entry` or an `Answer` refuses, when it is built, a union in which two or more members can be an object and no discriminator selects one member. Examples are `ModelA | ModelB`, `Model | dict[str, int]` and `dict[str, int] | dict[str, str]`. The rule applies at each position: a field, a list item, a dict value and a field of a nested model. The rule also applies to members that have a `Literal` tag but no discriminator.

Reason: the schema accepts an object that one member names in full. pydantic can build another member that ignores a key of the object, so the key is lost with no error. To fix the union, give it a discriminator with `Field(discriminator="<tag field>")`, or use one object shape.

These unions are accepted: a discriminated union, `Model | None`, `int | str` and `list[int] | Model`. For a discriminated union, a problem in the member that the tag names gets its own line, for example `$.v.z: the schema names no such key`.

A view does not check this rule, because `dump()` reads no input.
