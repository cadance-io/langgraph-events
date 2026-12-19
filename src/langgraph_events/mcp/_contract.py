"""The wire contracts for an MCP server: JSON Schema, strict parse and dump."""

import annotationlib
import copy
import dataclasses
import enum
import json
import typing
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Protocol, cast

from jsonschema import Draft202012Validator  # type: ignore[import-untyped]
from pydantic import BaseModel, PydanticUserError, TypeAdapter, ValidationError

from langgraph_events import Event, Interrupted
from langgraph_events._event import is_abstract_event

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from jsonschema.exceptions import (  # type: ignore[import-untyped]
        ValidationError as SchemaError,
    )

type JsonValue = (
    None | bool | int | float | str | list[JsonValue] | dict[str, JsonValue]
)
type JsonObject = dict[str, JsonValue]
type _Location = tuple[int | str, ...]
type _Mode = Literal["validation", "serialization"]

_ANNOTATION_KEYWORDS = frozenset(
    {"title", "description", "default", "examples", "deprecated", "$comment"}
)


class ContractError(TypeError):
    """A contract cannot be built. Raised when the contract is built.

    Example: "StartReview.blob has no JSON type: its schema is empty, as for `Any`
    or `object`. Give the field a type, or pass Entry(<model>, <build>) with a model
    that holds only wire fields."
    """


class InvalidArgumentsError(ValueError):
    """The arguments of a host do not fit a contract. Raised by `parse`.

    `errors` holds one line for each problem: the path of the value and the reason.
    The lines come from the schema check, or from pydantic when the schema finds no
    problem. A path holds the keys of the input, an unknown key too. The reason of
    a schema line is a fixed text. The reason of a pydantic line is its `msg`
    without the `input` of the error. A `msg` can quote a part of the input, for
    example a character of a bad UUID, and a `msg` that a validator writes can hold
    any value.
    """

    errors: tuple[str, ...]

    def __init__(self, errors: tuple[str, ...]) -> None:
        super().__init__("\n".join(errors))
        self.errors = errors


class HostAdvice(enum.Enum):
    """The advice of an answer contract on who answers a question.

    It is advice, not a control: the library cannot check who decided an answer.
    """

    ASK_PERSON = "ask_person"
    HOST_CAN_DECIDE = "host_can_decide"


def _resolve(node: JsonObject, root: JsonObject) -> tuple[str | None, JsonObject]:
    """Follow a local `$ref` of *node*. Return the name of the definition, if any.

    pydantic writes each `$ref` as `#/$defs/<name>` and puts each definition in
    the `$defs` of the root.
    """
    ref = node.get("$ref")
    if not isinstance(ref, str):
        return None, node
    name = ref.rsplit("/", 1)[-1]
    definitions = cast("JsonObject", root["$defs"])
    return name, cast("JsonObject", definitions[name])


def _children(node: JsonObject) -> Iterator[tuple[str, JsonObject]]:
    """Each direct subschema of *node*, with the path step that leads to it."""
    properties = node.get("properties")
    if isinstance(properties, dict):
        for key, sub in properties.items():
            if isinstance(sub, dict):
                yield f".{key}", sub
    for word in ("anyOf", "oneOf", "allOf", "prefixItems"):
        members = node.get(word)
        if isinstance(members, list):
            for member in members:
                if isinstance(member, dict):
                    yield "", member
    items = node.get("items")
    if isinstance(items, dict):
        yield "[]", items
    values = node.get("additionalProperties")
    if isinstance(values, dict):
        yield ".*", values


def _walk(
    node: JsonObject,
    root: JsonObject,
    path: str = "",
    seen: frozenset[str] = frozenset(),
) -> Iterator[tuple[str, JsonObject]]:
    """Each schema reachable from *node*, with its path, through each `$ref`."""
    name, node = _resolve(node, root)
    if name is not None:
        if name in seen:
            return
        seen = seen | {name}
    yield path, node
    for step, child in _children(node):
        yield from _walk(child, root, path + step, seen)


def _is_empty(node: JsonObject) -> bool:
    return not set(node) - _ANNOTATION_KEYWORDS


def _name(model: object) -> str:
    return getattr(model, "__name__", repr(model))


def _field_types(model: type[object]) -> dict[str, object]:
    """The type of each top-level field of *model*. An undefined name stays a ref."""
    if isinstance(model, type) and issubclass(model, BaseModel):
        return {key: info.annotation for key, info in model.model_fields.items()}
    if dataclasses.is_dataclass(model):
        hints = typing.get_type_hints(model, format=annotationlib.Format.FORWARDREF)
        return {item.name: hints[item.name] for item in dataclasses.fields(model)}
    return {}


def _unreadable_field(model: type[object], mode: _Mode) -> str | None:
    """The first top-level field of *model* that has no JSON Schema in pydantic."""
    for key, hint in _field_types(model).items():
        try:
            TypeAdapter(hint).json_schema(mode=mode)
        except PydanticUserError:
            return key
    return None


def _wire_schema[M](
    model: type[M], call_form: str, mode: _Mode
) -> tuple[TypeAdapter[M], JsonObject]:
    """The adapter and the JSON Schema of *model*. Each object refuses unknown keys.

    Raises `ContractError` when the schema cannot go on the wire.
    """
    name = _name(model)
    try:
        adapter = TypeAdapter(model)
        schema: JsonObject = adapter.json_schema(mode=mode)
    except PydanticUserError as exc:
        unreadable = _unreadable_field(model, mode)
        where = name if unreadable is None else f"{name}.{unreadable}"
        if exc.code == "class-not-fully-defined":
            reason = "holds a name that is not defined. Define the name"
        else:
            reason = (
                "has a type that has no JSON Schema in pydantic. Give the field a "
                "JSON type"
            )
        raise ContractError(
            f"{where} {reason}, or pass {call_form} with a model that holds only "
            f"wire fields."
        ) from exc
    _, top = _resolve(schema, schema)
    if top.get("type") != "object":
        raise ContractError(
            f"{name} has no JSON object schema. A tool argument and a view must be "
            f"objects. Pass {call_form} with a dataclass or a pydantic model."
        )
    for path, node in _walk(schema, schema):
        if path and _is_empty(node):
            raise ContractError(
                f"{name}{path} has no JSON type: its schema is empty, as for `Any` "
                f"or `object`. Give the field a type, or pass {call_form} with a "
                f"model that holds only wire fields."
            )
        if "properties" in node and "additionalProperties" not in node:
            node["additionalProperties"] = False
    return adapter, schema


def _takes_object(node: JsonObject, root: JsonObject) -> bool:
    """Whether a value of *node* can be a JSON object."""
    _, node = _resolve(node, root)
    kind = node.get("type")
    if kind == "object" or (isinstance(kind, list) and "object" in kind):
        return True
    members = node.get("anyOf", node.get("oneOf"))
    return isinstance(members, list) and any(
        _takes_object(cast("JsonObject", member), root) for member in members
    )


def _refuse_object_unions(name: str, schema: JsonObject) -> None:
    """Raise `ContractError` for a union with two object members and no discriminator.

    `jsonschema` accepts an object that one member names in full. pydantic can
    build another member that ignores a key of the object, so the key is lost.
    """
    for path, node in _walk(schema, schema):
        members = node.get("anyOf", node.get("oneOf"))
        if not isinstance(members, list) or "discriminator" in node:
            continue
        objects = [m for m in members if _takes_object(cast("JsonObject", m), schema)]
        if len(objects) > 1:
            raise ContractError(
                f"{name}{path} is a union of {len(objects)} object shapes with no "
                f"discriminator, so a key of the input can be lost. Give the union "
                f"a discriminator, or use one shape."
            )


def _untyped_serializers(core: object, path: str = "") -> Iterator[str]:
    """The path of each custom serializer function in *core* with no return type.

    pydantic gives such a serializer the validation schema of its value, so the
    serialization schema does not state the dump.
    """
    if isinstance(core, dict):
        serialization = core.get("serialization")
        if (
            isinstance(serialization, dict)
            and serialization.get("type") in ("function-plain", "function-wrap")
            and "return_schema" not in serialization
        ):
            yield path
        for key, value in core.items():
            if key == "fields" and isinstance(value, dict):
                for name, sub in value.items():
                    yield from _untyped_serializers(sub, f"{path}.{name}")
            else:
                yield from _untyped_serializers(value, path)
    elif isinstance(core, list):
        for value in core:
            yield from _untyped_serializers(value, path)


def _refuse_abstract(cls: type[object]) -> None:
    if is_abstract_event(cls):
        raise ContractError(
            f"{_name(cls)} is abstract, so no event of this exact class can exist. "
            f"Pass one of its concrete subclasses."
        )


def _require_event(cls: type[object], call_form: str) -> None:
    if not (isinstance(cls, type) and issubclass(cls, Event)):
        raise ContractError(
            f"{_name(cls)} is not an Event. Pass {call_form} with an event class."
        )


def _path(location: _Location) -> str:
    return "$" + "".join(
        f"[{step}]" if isinstance(step, int) else f".{step}" for step in location
    )


def _tagged_member(error: SchemaError) -> int | None:
    """The index of the member that the discriminator of *error* names, if any."""
    schema = cast("JsonObject", error.schema)
    discriminator = schema.get("discriminator")
    if not isinstance(discriminator, dict) or not isinstance(error.instance, dict):
        return None
    mapping = cast("JsonObject", discriminator.get("mapping", {}))
    tag = error.instance.get(discriminator["propertyName"])
    ref = mapping.get(tag) if isinstance(tag, str) else None
    members = cast("list[JsonObject]", schema[error.validator])
    found = [i for i, member in enumerate(members) if member.get("$ref") == ref]
    return found[0] if ref and found else None


def _schema_problems(error: SchemaError) -> Iterator[tuple[_Location, str]]:
    """The location and the reason of each problem in one error of the schema.

    The reason names no input value. For `anyOf` and `oneOf`, the problems come
    from the member that the discriminator value names. With no discriminator,
    they come from the one member whose type fits, if there is exactly one.
    """
    where = tuple(error.absolute_path)
    if error.validator == "additionalProperties" and error.validator_value is False:
        named = cast("dict[str, object]", error.schema).get("properties", {})
        for key in cast("dict[str, object]", error.instance):
            if key not in cast("dict[str, object]", named):
                yield (*where, key), "the schema names no such key"
        return
    if error.validator == "required":
        for key in cast("list[str]", error.validator_value):
            if key not in cast("dict[str, object]", error.instance):
                yield (*where, key), "the schema requires this key"
        return
    if error.validator in ("anyOf", "oneOf") and error.context:
        members: dict[object, list[SchemaError]] = {}
        for sub in error.context:
            members.setdefault(sub.schema_path[0], []).append(sub)
        tagged = _tagged_member(error)
        if tagged is not None:
            fitting = [members.get(tagged, [])]
        else:
            fitting = [
                subs
                for subs in members.values()
                if not any(s.validator == "type" and not s.relative_path for s in subs)
            ]
        if len(fitting) == 1 and fitting[0]:
            for sub in fitting[0]:
                yield from _schema_problems(sub)
            return
    yield where, f"the value does not fit `{error.validator}` of the schema"


@dataclass(frozen=True)
class _Parser[M]:
    """The strict parse of one input model: the schema first, then pydantic.

    The schema judges the keys and each rule that it states. pydantic runs only
    when the schema finds no problem.
    """

    schema: JsonObject
    schema_validator: Draft202012Validator
    adapter: TypeAdapter[M]

    @classmethod
    def of(cls, model: type[M], call_form: str) -> _Parser[M]:
        adapter, schema = _wire_schema(model, call_form, "validation")
        _refuse_object_unions(_name(model), schema)
        return cls(schema, Draft202012Validator(schema), adapter)

    def parse(self, arguments: JsonValue) -> M:
        """The value of *arguments*. Raises `InvalidArgumentsError`."""
        found = [
            f"{_path(where)}: {reason}"
            for error in self.schema_validator.iter_errors(arguments)
            for where, reason in _schema_problems(error)
        ]
        if found:
            raise InvalidArgumentsError(tuple(found))
        try:
            return self.adapter.validate_json(json.dumps(arguments), strict=True)
        except ValidationError as exc:
            raise InvalidArgumentsError(
                tuple(f"{_path(tuple(e['loc']))}: {e['msg']}" for e in exc.errors())
            ) from exc


def _built(event: object, contract: str) -> Event:
    if not isinstance(event, Event):
        raise TypeError(
            f"The build of {contract} returned {type(event).__name__}, not an Event. "
            f"Return an Event from build."
        )
    return event


class EntryContract(Protocol):
    """What an adapter needs of an entry contract. `Entry` gives it."""

    def schema(self) -> JsonObject: ...

    def parse(self, arguments: JsonValue) -> Event: ...


class AnswerContract(Protocol):
    """What an adapter needs of an answer contract. `Answer` gives it.

    `exact_class` has no type parameter. A protocol member with the type of the
    generic field `question_type` makes mypy give `build` the base class as its
    question type.
    """

    @property
    def exact_class(self) -> type[Interrupted]: ...

    @property
    def host_advice(self) -> HostAdvice: ...

    def schema(self) -> JsonObject: ...

    def parse(self, question: Interrupted, arguments: JsonValue) -> Event: ...


class EventView(Protocol):
    """What an adapter needs of a view. `View` gives it.

    `exact_class` has no type parameter, for the reason that `AnswerContract` states.
    """

    @property
    def exact_class(self) -> type[Event]: ...

    def dump(self, event: Event) -> JsonObject: ...


@dataclass(frozen=True)
class Entry[M]:
    """How a tool argument becomes an event.

    `model` is the wire type. `build` gets the validated model, never a dict.
    `__post_init__` builds the schema, so a bad model fails here.
    """

    model: type[M]
    build: Callable[[M], Event]
    _parser: _Parser[M] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _refuse_abstract(self.model)
        parser = _Parser.of(self.model, "Entry(<model>, <build>)")
        object.__setattr__(self, "_parser", parser)

    @classmethod
    def of[E: Event](cls, event_type: type[E]) -> Entry[E]:
        """The event class is its own wire model. `build` returns its argument."""
        _require_event(event_type, "Entry.of(<event class>)")
        return Entry(event_type, _same)

    def schema(self) -> JsonObject:
        """A copy of the JSON Schema of the tool argument."""
        return copy.deepcopy(self._parser.schema)

    def parse(self, arguments: JsonValue) -> Event:
        """`build` of the strict parse of *arguments*.

        Raises `InvalidArgumentsError` when *arguments* do not fit the model.
        Raises `TypeError` when `build` returns a value that is not an `Event`.
        """
        built = self.build(self._parser.parse(arguments))
        return _built(built, f"Entry({_name(self.model)})")


def _same[E: Event](event: E) -> E:
    return event


@dataclass(frozen=True)
class View[E: Event, M]:
    """How an event of one exact class becomes wire data.

    A view of a class does not cover a subclass: the dump of a subclass through the
    model of its base drops the fields of the subclass.
    `__post_init__` checks the serialization schema of `model`, so a model whose
    dump is not a JSON object fails here.
    """

    event_type: type[E]
    model: type[M]
    render: Callable[[E], M]
    _adapter: TypeAdapter[M] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        call_form = "View(<event_type>, <model>, <render>)"
        _require_event(self.event_type, call_form)
        _refuse_abstract(self.event_type)
        if not isinstance(self.model, type) or typing.is_typeddict(self.model):
            raise ContractError(
                f"{_name(self.model)} is not a class, so dump cannot check that "
                f"render returns it. Pass {call_form} with a dataclass or a "
                f"pydantic model."
            )
        adapter, _ = _wire_schema(self.model, call_form, "serialization")
        for path in _untyped_serializers(adapter.core_schema):
            raise ContractError(
                f"{_name(self.model)}{path} has a custom serializer with no return "
                f"type, so the schema does not state its dump. Give the serializer "
                f"a return type."
            )
        object.__setattr__(self, "_adapter", adapter)

    @classmethod
    def of[T: Event](cls, event_type: type[T]) -> View[T, T]:
        """The event class is its own wire model."""
        return View(event_type, event_type, _same)

    @property
    def exact_class(self) -> type[Event]:
        """`event_type`, with no type parameter."""
        return self.event_type

    def dump(self, event: Event) -> JsonObject:
        """The wire data of *event*.

        Raises `TypeError` when *event* is not of the exact class `event_type`,
        or when `render` returns a value that is not an instance of `model`.
        """
        if type(event) is not self.event_type:
            raise TypeError(
                f"This view is for {self.event_type.__name__}, not for "
                f"{type(event).__name__}. A view is for one exact class only. "
                f"Pass a View for {type(event).__name__}."
            )
        rendered = self.render(event)
        if not isinstance(rendered, self.model):
            raise TypeError(
                f"The render of View({self.event_type.__name__}) returned "
                f"{type(rendered).__name__}, not {_name(self.model)}. Return a "
                f"{_name(self.model)} from render."
            )
        dumped: JsonObject = self._adapter.dump_python(rendered, mode="json")
        return dumped


@dataclass(frozen=True)
class Answer[Q: Interrupted, M]:
    """How a host answers an interrupt of one exact class.

    `question_type` is that class. It must be a subclass of `Interrupted`. An
    answer for a class does not cover a subclass. `build` gets the open question
    and the validated model. So an answer can hold a field of its question, and an
    interrupt class that already has a per-instance answer method is reused in one
    lambda.
    `__post_init__` builds the schema, so a bad model fails here.
    """

    question_type: type[Q]
    model: type[M]
    build: Callable[[Q, M], Event]
    host_advice: HostAdvice = HostAdvice.ASK_PERSON
    _parser: _Parser[M] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        call_form = "Answer(<question_type>, <model>, <build>)"
        question = self.question_type
        if not (
            isinstance(question, type)
            and issubclass(question, Interrupted)
            and question is not Interrupted
        ):
            raise ContractError(
                f"The question type {_name(question)} must be a subclass of "
                f"Interrupted. Pass {call_form} with the interrupt class first."
            )
        _refuse_abstract(question)
        _refuse_abstract(self.model)
        object.__setattr__(self, "_parser", _Parser.of(self.model, call_form))

    @classmethod
    def of[I: Interrupted, E: Event](
        cls,
        question_type: type[I],
        answer_type: type[E],
        *,
        host_advice: HostAdvice = HostAdvice.ASK_PERSON,
    ) -> Answer[I, E]:
        """The answer event class is its own wire model.

        `build` returns the answer and ignores the question.
        """
        _require_event(answer_type, "Answer.of(<question_type>, <answer class>)")
        return Answer(question_type, answer_type, _answer_itself, host_advice)

    @property
    def exact_class(self) -> type[Interrupted]:
        """`question_type`, with no type parameter."""
        return self.question_type

    def schema(self) -> JsonObject:
        """A copy of the JSON Schema of the answer argument."""
        return copy.deepcopy(self._parser.schema)

    def parse(self, question: Interrupted, arguments: JsonValue) -> Event:
        """`build` of *question* and the strict parse of *arguments*.

        Raises `TypeError` when *question* is not of the exact class `question_type`,
        or when `build` returns a value that is not an `Event`.
        Raises `InvalidArgumentsError` when *arguments* do not fit the model.
        """
        if type(question) is not self.question_type:
            raise TypeError(
                f"This answer is for {self.question_type.__name__}, not for "
                f"{type(question).__name__}. An answer is for one exact class only. "
                f"Pass an Answer for {type(question).__name__}."
            )
        built = self.build(question, self._parser.parse(arguments))
        return _built(built, f"Answer({self.question_type.__name__})")


def _answer_itself[E: Event](question: Interrupted, answer: E) -> E:
    return answer
