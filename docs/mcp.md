# MCP Adapter

`langgraph_events.mcp` is for a [Model Context Protocol](https://modelcontextprotocol.io) server that runs an `EventGraph`. A host model sends JSON tool arguments. The package turns them into events, and turns events into JSON.

## Install

```bash
pip install "langgraph-events[mcp]"
```

The extra needs `langgraph>=1.2.20`. An import of `langgraph_events.mcp` without the extra raises `ModuleNotFoundError` that names this command.

## Contracts

A contract states how one exact class goes on the wire. `pydantic` derives the JSON Schema of each contract, validates each argument and dumps each event. Each contract is for one exact class. It does not cover a subclass.

| Contract | Direction | What it holds |
|---|---|---|
| `Entry(model, build)` | JSON to the seed event of a turn | The wire model, and `build(model) -> Event` |
| `Answer(question_type, model, build)` | JSON to the answer of one `Interrupted` class | The interrupt class, the wire model, and `build(question, model) -> Event` |
| `View(event_type, model, render)` | One event class to JSON | The event class, the wire model, and `render(event) -> model` |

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

`host_advice` selects the instruction that a host gets for a question. `HostAdvice.ASK_PERSON` is the default: the host must show the question to the person. `HostAdvice.HOST_CAN_DECIDE` lets the host answer with no person. It is advice. The library cannot check who decided an answer.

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

`View.dump(event)` raises `TypeError` when the event is not of the exact class `event_type`. The dump of a subclass through the model of its base drops the fields of the subclass.

### Field types

A field type that pydantic can read is accepted, a message class too. A contract raises `ContractError` when it is built in these cases:

- pydantic cannot make the schema, for example for a field of an arbitrary class.
- The schema of the model is not an object, for example for `int`.
- A field has an empty schema, as for `Any` or `object`.

### Strict validation

`parse()` validates strict JSON. The string `"yes"` is not a `bool`, and `"3"` is not an `int`. A list is accepted for a `tuple`, and a string for an enum, a `Literal` or a `datetime`. `parse()` raises `InvalidArgumentsError`. Its `errors` hold one line per problem: the path, for example `$.sections[0].heading`, and the reason.

### Unknown keys

`parse()` refuses a key that the schema does not name. The schema states this rule: each object schema with properties gets `additionalProperties: false`. A class that allows extra keys, for example a message class, keeps `additionalProperties: true` in its schema and accepts them.

`parse()` finds an unknown key when it compares the arguments with the dump of the validated value. So `Entry` and `Answer` raise `ContractError` when the dump of the model can drop an input key:

- A field whose validation alias differs from its serialization alias.
- A field with `Field(exclude=True)`.
- A custom serializer, for example `field_serializer` or `model_serializer`. A serializer that keeps each key is refused too.

A `computed_field` is accepted, because it only adds a key to the dump. A `View` never parses, so it accepts a custom serializer.

The schema does not state the other rules of a model. A field validator, a `"before"` validator or a custom `__init__` can refuse or drop a value that the schema allows.
