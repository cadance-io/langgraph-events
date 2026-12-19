# MCP Wire Contracts

`langgraph_events.mcp` holds the wire contracts for a [Model Context Protocol](https://modelcontextprotocol.io) server. A contract turns JSON tool arguments into an event, or an event into JSON. The adapter that serves these contracts as MCP tools is not part of this release yet.

Today, your own server code can use a contract with no adapter. `schema()` gives the JSON Schema to publish for a tool. `parse()` turns the arguments of a tool call into an event. `dump()` turns an event into JSON.

In this page, the host is the program that calls the tools of your server, for example an AI assistant. The wire model is the class whose fields are the keys of the JSON. An exact class is one class, and not one of its subclasses.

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

To keep a field off the wire, or to accept a key in another form, pass a separate wire model and a `build` function. Many refusals below name this step.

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

`parse()` does not catch an exception from `build`. A `ValueError` from `build` comes out as is, with no path. To refuse a value with a path, raise `ValueError` in a validator of the wire model. See [Convert a key in a validator](#convert-a-key-in-a-validator).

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

The list below gives examples of accepted field types. It is not complete. The check of [Input schema rules](#input-schema-rules) decides when the contract is built.

Examples of accepted field types: scalars, enums, `Literal`, `UUID`, `datetime`, lists, tuples, sets, `dict[str, X]`, nested models, dataclasses, `TypedDict`, `Model | None`, `Model | str`, `int | str`, `list[Model] | None`, discriminated unions, recursive models, `Any` and a message class such as `HumanMessage`.

A set keeps one item for two items that are equal after the parse, for example two spellings of one UUID in a `set[UUID]`. This is what a set means, so the contract accepts it.

A `bytes` field takes the JSON string as is, as UTF-8 text. pydantic does not decode base64.

### Strict validation

`parse()` first validates the arguments against the JSON Schema that `schema()` returns, with `jsonschema`. When the schema finds a problem, `parse()` raises `InvalidArgumentsError` and does not run pydantic. Else pydantic validates the arguments as strict JSON. The string `"yes"` is not a `bool`, and `"3"` is not an `int`. A list is accepted for a `tuple`. A string is accepted for a `Literal`, a `datetime`, and an enum whose values are strings.

`InvalidArgumentsError.errors` holds one line per problem: the path and the reason. One error holds each problem that the schema finds: unknown keys, missing keys and wrong types together. A rule of the schema that pydantic does not check also gives a line, for example the unique items of a `frozenset`.

A line of the schema has a path such as `$.sections[0].heading` and a reason that comes from the schema only. The reason holds no value of the input. The path can hold a key of the input:

| Problem | Example line |
|---|---|
| Wrong type | `$.title: the schema expects a string` |
| Value not in an `enum` | `$.priority: the schema expects one of 'low', 'high'` |
| Value not equal to a `const` | `$.kind: the schema expects 'ask'` |
| Unknown key | `$.owner: the schema names no such key` |
| Missing key | `$.title: the schema requires this key` |
| Dict key that does not fit the key type | `$.counts.c: the schema expects a key name that is one of 'a', 'b'` |
| Each other rule | ``$.seats: the value does not fit `uniqueItems` of the schema`` |

An `enum` line names eight values at most, and then the number of the other values. The path of an unknown key, and of a dict key that does not fit, ends with that key.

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

`parse()` checks the arguments against the schema, then pydantic builds the model. A key that the schema accepts and the model does not read is lost with no error. So when a contract for an `Entry` or an `Answer` is built, it checks three rules on each node of the schema: the root, each definition and each nested position. A node that breaks a rule raises `ContractError`. The message names the field or the class, the problem and a step that fixes it.

1. **Each keyword of the node is on a closed list.** See [Keywords](#keywords).
2. **Each node that can hold an object states its keys.** pydantic must make the node from a class, a dict type or `Any`:
   - A class node has `additionalProperties: false`. It has `additionalProperties: true`, or a schema, only when the class keeps extra keys with `extra="allow"`. The class reads each key of `properties`.
   - A dict node has `additionalProperties` as the schema of its values. Its key type keeps each input key apart: `str` with no transform, a `Literal` or an enum. The schema accepts a key of a `Literal` or an enum only when it is equal to a value, so a `_missing_` method of the enum never runs.
   - An `Any` node accepts each value, and pydantic keeps the value as it is. This rule is the same at each position, so `Any`, `list[Any]` and `dict[str, Any]` are accepted.
   - A change of the node after pydantic made it is refused when it changes `properties` or `additionalProperties`.
3. **A union with two or more members that are not scalars has a discriminator on a field.** See [Unions](#unions).

The contract refuses these forms when it is built:

| Form | Rule | Reason | Step in the message |
|---|---|---|---|
| `Json` or `Json[X]` | 1: `contentMediaType`, `contentSchema` | `jsonschema` does not check the decoded value | Use `X`, or `Any` for `Json`, as the field type |
| A dict key type with a pattern | 1: `patternProperties` | The check does not judge a key pattern | Use `dict[str, X]`, and check the pattern of each key in a validator |
| A keyword that is not on the list, for example `not` from a hand-written schema | 1 | The check cannot judge it | Remove the custom schema |
| `WithJsonSchema(...)` on a field that can hold an object | 2 | No class, dict type or `Any` made the node | Remove the custom schema |
| `json_schema_extra` or `__get_pydantic_json_schema__` that changes `properties` or `additionalProperties` | 2 | The class does not read the key, or ignores extra keys | Remove the change |
| `AliasPath` or `AliasChoices` as a validation alias | 2 | The schema can name one plain key only | Give the field a string alias |
| A dataclass field with `init=False` | 2 | The class does not read the key | Use a wire model without the field |
| A dataclass field that is init-only (`InitVar`) | 2 | The class keeps no value of the key, and the contract cannot check that `__post_init__` reads it | Use a wire model with a plain field, and pass the value in `build` |
| `validate_by_alias=False` with an alias, in pydantic 2.12 | 2 | The schema names the alias, and the class reads the name. pydantic 2.14 names the name, and the contract is accepted | Remove `validate_by_alias=False` |
| A dict key of the type `int`, `float`, `Decimal`, `UUID`, `date`, `datetime`, `time`, `timedelta` or `bool` | 2 | pydantic parses two input keys to one key. Examples: `"1"` and `"01"` for `int`, `"2020-01-01"` and `"1577836800"` for `date` | Use a `str` key, or [convert the key in a validator](#convert-a-key-in-a-validator) |
| A dict key of another type, for example `bytes` or `Path` | 2 | The contract cannot judge that pydantic keeps two keys apart | Use a `str` key, or [convert the key in a validator](#convert-a-key-in-a-validator) |
| A dict key of the type `str` with `to_lower`, `to_upper` or `strip_whitespace` | 2 | Two input keys can become one key | Remove the transform from the key type |
| A dict with `str` keys, when a class of the model sets `str_to_lower`, `str_to_upper` or `str_strip_whitespace` in its config | 2 | Two input keys can become one key | Remove the setting from the config of the class that the message names, and set `StringConstraints` on each `str` field that needs it |
| Two members that are not scalars, with no discriminator or with a discriminator function | 3 | pydantic can build a member that ignores a key | Give the union a discriminator on a field, or use one shape |

Each message also names the general step: pass a separate wire model that holds only wire fields, with a `build` function.

#### Convert a key in a validator

To keep a key type that the contract refuses, give the wire model `str` keys and a validator. The validator must accept one spelling of each key, else two spellings become one key in `build`. A `ValueError` from the validator comes in `InvalidArgumentsError`, with the path of the field:

```python
import uuid

from pydantic import BaseModel, field_validator

from langgraph_events import IntegrationEvent
from langgraph_events.mcp import Entry


class Scores(IntegrationEvent):
    by_user: dict[uuid.UUID, int]


class ScoresOnWire(BaseModel):
    by_user: dict[str, int]

    @field_validator("by_user")
    @classmethod
    def one_spelling_per_key(cls, value: dict[str, int]) -> dict[str, int]:
        for key in value:
            if str(uuid.UUID(key)) != key:
                raise ValueError("each key must be a UUID in lower case")
        return value


entry = Entry(
    ScoresOnWire,
    lambda m: Scores(by_user={uuid.UUID(k): v for k, v in m.by_user.items()}),
)
# entry.parse({"by_user": {"6F1C...": 3}}) raises InvalidArgumentsError:
# ("$.by_user: Value error, each key must be a UUID in lower case",)
```

#### Keywords

The list holds each keyword that pydantic writes for the field types of this page. The `mcp` extra requires `pydantic>=2.12`, and the tests run on the version of the lock file. When a later pydantic writes another keyword, the contract refuses it.

| Kind | Keywords |
|---|---|
| Annotation, which changes no result | `title`, `description`, `default`, `examples`, `deprecated`, `readOnly`, `writeOnly`, `format`, `discriminator` |
| Value rule, which `jsonschema` checks | `type`, `enum`, `const`, `required`, `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `multipleOf`, `minLength`, `maxLength`, `pattern`, `minItems`, `maxItems`, `uniqueItems`, `minProperties`, `maxProperties` |
| Holds other schemas, which the check goes into | `properties`, `items`, `prefixItems`, `additionalProperties`, `propertyNames`, `anyOf`, `oneOf`, `$ref`, `$defs` |

`jsonschema` checks no `format`. pydantic checks it, see [Strict validation](#strict-validation). A field or a class can have the name of a keyword, for example a field `type` or `default`.

### Unions

A scalar member is a member whose schema can hold only null, a boolean, a number or a string. The check follows each `$ref` to its end. An array, an object, `Any` and each other schema are not scalars.

A contract for an `Entry` or an `Answer` refuses, when it is built, a union with two or more members that are not scalars and no discriminator on a field. Examples are `ModelA | ModelB`, `Model | dict[str, int]`, `list[int] | Model`, `list[A] | list[B]`, `tuple[A, int] | tuple[dict[str, int], int]`, `RootModel[A] | dict[str, int]` and `Model | Any`. The rule applies at each position: a field, a list item, a dict value and a field of a nested model. The rule also applies to members that have a `Literal` tag but no discriminator.

Reason: the schema accepts a value that one member names in full. pydantic can build another member that ignores a key of the value, so the key is lost with no error. To fix the union, give it a discriminator with `Field(discriminator="<tag field>")`, or use one shape.

These unions are accepted: a union with a discriminator on a field, and a union with at most one member that is not a scalar, for example `Model | None`, `Model | str`, `list[Model] | None` and `int | str`. A discriminator function, for example `Discriminator(<function>)`, is refused, because it can pick another member than the tag that `jsonschema` reads.

For a discriminated union, a problem in the member that the tag names gets its own line, for example `$.v.z: the schema names no such key`. This holds when the tag is a string and the union is not nested in another discriminated union. Else the line names the union, for example ``$.v: the value does not fit `oneOf` of the schema``.

A view does not check this rule, because `dump()` reads no input.
