"""The wire contracts for an MCP server: JSON Schema, strict parse and dump."""

import annotationlib
import copy
import dataclasses
import enum
import json
import typing
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Protocol, cast

from jsonschema import Draft202012Validator
from pydantic import BaseModel, PydanticUserError, TypeAdapter, ValidationError

from langgraph_events import Event, Interrupted
from langgraph_events._event import is_abstract_event

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence

    from jsonschema.exceptions import (
        ValidationError as SchemaError,
    )

type JsonValue = (
    None | bool | int | float | str | list[JsonValue] | dict[str, JsonValue]
)
type JsonObject = dict[str, JsonValue]
type _Location = tuple[int | str, ...]
type _Mode = Literal["validation", "serialization"]


class ContractError(TypeError):
    """A contract cannot be built. Raised when the contract is built.

    Example: "ScheduledReview.clock has a type that has no JSON Schema in pydantic.
    Give the field a JSON type, or pass Entry(<model>, <build>) with a model that
    holds only wire fields."
    """


class InvalidArgumentsError(ValueError):
    """The arguments of a host do not fit a contract. Raised by `parse`.

    `errors` holds one line for each problem: the path of the value and the reason.
    The lines come from the schema check, or from pydantic when the schema finds no
    problem. A path holds the keys of the input, an unknown key and a key that does
    not fit the schema too. A control character of a key is escaped in the path.
    The reason of a schema line comes from the schema only.
    The reason of a pydantic line is its `msg` without the `input` of the error. A
    `msg` can quote a part of the input, for example a character of a bad UUID, and
    a `msg` that a validator writes can hold any value.
    `build` can raise it with its own lines. One string is refused with `TypeError`.
    """

    errors: tuple[str, ...]

    def __init__(self, errors: Iterable[str]) -> None:
        if isinstance(errors, str):
            raise TypeError(
                "InvalidArgumentsError takes a list of lines, not one string. "
                "Pass InvalidArgumentsError([line])."
            )
        self.errors = tuple(errors)
        super().__init__("\n".join(self.errors))


class HostAdvice(enum.Enum):
    """The advice of the server on who answers a question.

    It is advice, not a control: the server cannot check who decided an answer.
    """

    ASK_PERSON = "ask_person"
    HOST_CAN_DECIDE = "host_can_decide"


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
    """The adapter and the JSON Schema of *model* in *mode*.

    Raises `ContractError` when pydantic has no schema for *model*, or when the
    schema is not an object. In validation mode, each class node is closed.
    When the top level is a `$ref`, the referenced node is put at the top level.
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
    if isinstance(ref := schema.get("$ref"), str):
        definitions = cast("JsonObject", schema["$defs"])
        top = cast("JsonObject", definitions[ref.removeprefix("#/$defs/")])
        schema = {**top, "$defs": definitions}
    if schema.get("type") != "object":
        raise ContractError(
            f"{name} has no JSON object schema. A tool argument and a view must be "
            f"objects. Pass {call_form} with a dataclass or a pydantic model."
        )
    if mode == "validation":
        _close_classes(schema)
    return adapter, schema


def _close_classes(node: JsonValue) -> None:
    """Give `additionalProperties: false` to each class node that states none.

    pydantic writes `properties` on each class node, and `additionalProperties:
    true` on a class with `extra="allow"`. A dict node has no `properties`.
    """
    if isinstance(node, list):
        for item in node:
            _close_classes(item)
    elif isinstance(node, dict):
        if node.get("type") == "object" and "properties" in node:
            node.setdefault("additionalProperties", False)
        for key, value in node.items():
            if key in ("properties", "$defs") and isinstance(value, dict):
                for sub in value.values():
                    _close_classes(sub)
            elif key not in ("const", "default", "enum", "examples"):
                _close_classes(value)


def _refuse_abstract(cls: type[object]) -> None:
    if is_abstract_event(cls):
        raise ContractError(
            f"{_name(cls)} is abstract, so no event of this exact class can exist. "
            f"Pass one of its concrete subclasses."
        )


def _refuse_parameterized(cls: object, base: type[Event]) -> None:
    origin = typing.get_origin(cls)
    if isinstance(origin, type) and issubclass(origin, base):
        args = ", ".join(_name(arg) for arg in typing.get_args(cls))
        raise ContractError(
            f"{origin.__name__}[{args}] is a parameterized class. A contract takes "
            f"the class itself. Pass {origin.__name__}, not {origin.__name__}[{args}]."
        )


def _require_callable(function: object, role: str, call_form: str) -> None:
    if not callable(function):
        raise ContractError(
            f"{role} of {call_form} is not callable. Pass a function as {role}."
        )


def _require_event(cls: type[object], call_form: str) -> None:
    _refuse_parameterized(cls, Event)
    if not (isinstance(cls, type) and issubclass(cls, Event)):
        raise ContractError(
            f"{_name(cls)} is not an Event. Pass {call_form} with an event class."
        )


def json_path(location: tuple[int | str, ...]) -> str:
    """The path of *location* from `$`. A control character of a key is escaped."""
    return "$" + "".join(
        f"[{step}]" if isinstance(step, int) else f".{escaped(step)}"
        for step in location
    )


def escaped(key: str) -> str:
    """*key* with each character that is not printable as its escape."""
    return "".join(c if c.isprintable() else ascii(c)[1:-1] for c in key)


@dataclass(frozen=True)
class _TagFound:
    """The tag value names the member at `index` of the union."""

    index: int


@dataclass(frozen=True)
class _TagRefused:
    """The tag `name` is missing, or names no member. `allowed` holds each tag."""

    name: str
    allowed: tuple[JsonValue, ...]


@dataclass(frozen=True)
class _NoTag:
    """The union has no discriminator, or the value is not an object."""


def _tags(member: JsonObject, name: str, definitions: JsonObject) -> list[JsonValue]:
    """The `const` or the `enum` of the tag property *name* of *member*."""
    if isinstance(ref := member.get("$ref"), str):
        member = cast("JsonObject", definitions[ref.removeprefix("#/$defs/")])
    properties = cast("JsonObject", member.get("properties", {}))
    tag = cast("JsonObject", properties.get(name, {}))
    if "const" in tag:
        return [tag["const"]]
    return list(cast("list[JsonValue]", tag.get("enum", [])))


def _same_json(a: JsonValue, b: JsonValue) -> bool:
    return a == b and isinstance(a, bool) == isinstance(b, bool)


def _tag_of(
    error: SchemaError, definitions: JsonObject
) -> _TagFound | _TagRefused | _NoTag:
    """The member of a union that the tag value of *error* names."""
    schema = cast("JsonObject", error.schema)
    discriminator = schema.get("discriminator")
    if not isinstance(discriminator, dict) or not isinstance(error.instance, dict):
        return _NoTag()
    name = str(discriminator["propertyName"])
    members = cast("list[JsonObject]", schema[str(error.validator)])
    tags = [_tags(member, name, definitions) for member in members]
    if name in error.instance:
        given = cast("JsonValue", error.instance[name])
        for index, allowed in enumerate(tags):
            if any(_same_json(given, tag) for tag in allowed):
                return _TagFound(index)
    return _TagRefused(name, tuple(tag for allowed in tags for tag in allowed))


_TYPE_NAMES = {
    "string": "a string",
    "integer": "an integer",
    "number": "a number",
    "boolean": "a boolean",
    "null": "null",
    "object": "an object",
    "array": "an array",
}
_SHOWN_VALUES = 8


def _shown(value: object) -> str:
    return repr(value) if isinstance(value, str) else json.dumps(value)


def _expected(error: SchemaError) -> str | None:
    """What the schema node of *error* expects, for `type`, `enum` and `const`."""
    value = error.validator_value
    if error.validator == "type":
        kinds = value if isinstance(value, list) else [value]
        return " or ".join(_TYPE_NAMES.get(str(kind), str(kind)) for kind in kinds)
    if error.validator == "const":
        return _shown(value)
    if error.validator == "enum" and isinstance(value, list):
        return _one_of(value)
    return None


def _one_of(values: Sequence[JsonValue]) -> str:
    if len(values) == 1:
        return _shown(values[0])
    shown = ", ".join(_shown(v) for v in values[:_SHOWN_VALUES])
    more = len(values) - _SHOWN_VALUES
    return f"one of {shown}" + (f", and {more} more" if more > 0 else "")


def _one_problem(error: SchemaError, where: _Location) -> tuple[_Location, str]:
    """The location and the reason of an error of one keyword at *where*.

    When the value of the keyword is a number, the reason names it.
    """
    expected = _expected(error)
    rule = f"`{error.validator}`"
    bound = error.validator_value
    if isinstance(bound, int | float) and not isinstance(bound, bool):
        rule = f"{rule} {bound}"
    if "propertyNames" in error.absolute_schema_path:
        key = (*where, str(error.instance))
        if expected is None:
            return key, f"the key name does not fit {rule} of the schema"
        return key, f"the schema expects a key name that is {expected}"
    if expected is None:
        return where, f"the value does not fit {rule} of the schema"
    return where, f"the schema expects {expected}"


def _schema_problems(
    error: SchemaError, definitions: JsonObject
) -> Iterator[tuple[_Location, str]]:
    """The location and the reason of each problem in one error of the schema.

    The reason names no input value, but a path can hold a key of the input. For
    `type`, `enum` and `const`, the reason names what the schema expects. For a key
    that does not fit `propertyNames`, the path ends with that key. For `anyOf` and
    `oneOf`, see `_union_problems`.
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
        yield from _union_problems(error, where, definitions)
        return
    yield _one_problem(error, where)


def _refuses_type(error: SchemaError) -> bool:
    return error.validator == "type" and not error.relative_path


def _union_problems(
    error: SchemaError, where: _Location, definitions: JsonObject
) -> Iterator[tuple[_Location, str]]:
    """The problems of an `anyOf` or `oneOf` error that no member accepts.

    The problems come from the member whose tag property holds the tag value.
    *definitions* holds the `$defs` of the root schema. A missing or unknown tag
    gives one line at the tag, with the tag of each member as a JSON value. With no
    discriminator, they come from the one member whose type fits, if there is
    exactly one. When each member refuses only the type, the reason names each type.
    """
    members: dict[object, list[SchemaError]] = {}
    for sub in error.context or ():
        members.setdefault(sub.schema_path[0], []).append(sub)
    match _tag_of(error, definitions):
        case _TagRefused(name, allowed):
            yield (*where, name), f"the schema expects {_one_of(allowed)}"
            return
        case _TagFound(index):
            fitting = [members.get(index, [])]
        case _NoTag():
            fitting = [
                subs for subs in members.values() if not any(map(_refuses_type, subs))
            ]
    if len(fitting) == 1 and fitting[0]:
        for sub in fitting[0]:
            yield from _schema_problems(sub, definitions)
    elif all(len(subs) == 1 and _refuses_type(subs[0]) for subs in members.values()):
        kinds = " or ".join(str(_expected(subs[0])) for subs in members.values())
        yield where, f"the schema expects {kinds}"
    else:
        yield _one_problem(error, where)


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
        return cls(schema, Draft202012Validator(schema), adapter)

    def parse(self, arguments: JsonValue) -> M:
        """The value of *arguments*. Raises `InvalidArgumentsError`.

        Arguments that nest too deep for the schema check give one line at `$`.
        """
        definitions = cast("JsonObject", self.schema.get("$defs", {}))
        try:
            found = [
                f"{json_path(where)}: {reason}"
                for error in self.schema_validator.iter_errors(arguments)
                for where, reason in _schema_problems(error, definitions)
            ]
        except RecursionError as exc:
            raise InvalidArgumentsError(["$: the arguments nest too deep"]) from exc
        if found:
            raise InvalidArgumentsError(tuple(found))
        try:
            return self.adapter.validate_json(json.dumps(arguments), strict=True)
        except ValidationError as exc:
            raise InvalidArgumentsError(
                tuple(f"{json_path(tuple(e['loc']))}: {e['msg']}" for e in exc.errors())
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

    `model` is the wire type. `build` gets the value that pydantic validates: an
    instance of a class model, or a dict for a `TypedDict` model.
    `__post_init__` builds the schema, so a bad model fails here.
    """

    model: type[M]
    build: Callable[[M], Event]
    _parser: _Parser[M] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _require_callable(self.build, "build", "Entry(<model>, <build>)")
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
    schema of the dump is not a JSON object fails here.
    """

    event_type: type[E]
    model: type[M]
    render: Callable[[E], M]
    _adapter: TypeAdapter[M] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        call_form = "View(<event_type>, <model>, <render>)"
        _require_event(self.event_type, call_form)
        _require_callable(self.render, "render", call_form)
        _refuse_abstract(self.event_type)
        try:
            isinstance(None, self.model)
        except TypeError as exc:
            raise ContractError(
                f"{_name(self.model)} has no isinstance check, so dump cannot check "
                f"that render returns it. Pass {call_form} with a dataclass or a "
                f"pydantic model."
            ) from exc
        adapter, _ = _wire_schema(self.model, call_form, "serialization")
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
        Raises pydantic's `PydanticSerializationError` when the value of an `Any`
        field has no JSON form. Each key is written by its alias, as in the schema.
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
        dumped: JsonObject = self._adapter.dump_python(
            rendered, mode="json", by_alias=True
        )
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
        if question is Interrupted:
            raise ContractError(
                f"The question type is Interrupted itself. An answer is for one "
                f"exact class. Pass {call_form} with a subclass of Interrupted first."
            )
        _refuse_parameterized(question, Interrupted)
        if not (isinstance(question, type) and issubclass(question, Interrupted)):
            raise ContractError(
                f"The question type {_name(question)} must be a subclass of "
                f"Interrupted. Pass {call_form} with the interrupt class first."
            )
        _require_callable(self.build, "build", call_form)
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
