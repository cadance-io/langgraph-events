"""The wire contracts of the MCP adapter: JSON Schema, strict parse and dump."""

import dataclasses
import enum
import json
import typing
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, cast

from pydantic import PydanticSchemaGenerationError, TypeAdapter, ValidationError

from langgraph_events import Event, Interrupted

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

type JsonValue = (
    None | bool | int | float | str | list[JsonValue] | dict[str, JsonValue]
)
type JsonObject = dict[str, JsonValue]

_ANNOTATION_KEYWORDS = frozenset(
    {"title", "description", "default", "examples", "deprecated", "$comment"}
)


class ContractError(TypeError):
    """A contract cannot go on the wire. Raised when the contract is built.

    Example: "StartReview.blob has no JSON type: its schema is empty, as for `Any`
    or `object`. Give the field a type, or pass Entry(<model>, <build>) with a model
    that holds only wire fields."
    """


class InvalidArgumentsError(ValueError):
    """The arguments of a host do not fit a contract. Raised by `parse`.

    `errors` holds one line for each problem: the path of the value and the reason.
    The reason is the message of pydantic or of the key check, without the input
    value. A message that a validator of the model writes can hold a value.
    """

    errors: tuple[str, ...]

    def __init__(self, errors: tuple[str, ...]) -> None:
        super().__init__("\n".join(errors))
        self.errors = errors


class HostAdvice(enum.Enum):
    """What the server tells the host to do with a question.

    It selects the instruction text. It is an instruction, not a control: the library
    cannot check who decided an answer.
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


def _unreadable_field(model: type[object]) -> str | None:
    """The first top-level field of a dataclass *model* that pydantic cannot read."""
    if not dataclasses.is_dataclass(model):
        return None
    hints = typing.get_type_hints(model)
    for item in dataclasses.fields(model):
        try:
            TypeAdapter(hints[item.name])
        except PydanticSchemaGenerationError:
            return item.name
    return None


def _wire_schema[M](
    adapter: TypeAdapter[M], model: type[M], call_form: str
) -> JsonObject:
    """The JSON Schema of *model*, with a statement on unknown keys for each object."""
    name = getattr(model, "__name__", repr(model))
    schema: JsonObject = adapter.json_schema()
    _, top = _resolve(schema, schema)
    if top.get("type") != "object":
        raise ContractError(
            f"{name} has no JSON object schema. A tool argument must be an object. "
            f"Pass {call_form} with a dataclass or a pydantic model."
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
    return schema


def _build_adapter[M](model: type[M], call_form: str) -> TypeAdapter[M]:
    try:
        return TypeAdapter(model)
    except PydanticSchemaGenerationError as exc:
        name = getattr(model, "__name__", repr(model))
        unreadable = _unreadable_field(model)
        where = name if unreadable is None else f"{name}.{unreadable}"
        reason = str(exc).split("\n", 1)[0]
        raise ContractError(
            f"{where} has a type that pydantic cannot read: {reason} Give the field "
            f"a JSON type, or pass {call_form} with a model that holds only wire "
            f"fields."
        ) from exc


def _key_paths(schema: JsonObject) -> dict[str, set[str]]:
    """The property keys of each object schema of *schema*, by path."""
    found: dict[str, set[str]] = {}
    for path, node in _walk(schema, schema):
        properties = node.get("properties")
        if isinstance(properties, dict):
            found.setdefault(path, set()).update(properties)
    return found


def _custom_serializers(core: object, path: str = "") -> Iterator[tuple[str, str]]:
    """The field path and the kind of each custom serializer function in *core*."""
    if isinstance(core, dict):
        serialization = core.get("serialization")
        if isinstance(serialization, dict) and serialization.get("type") in (
            "function-plain",
            "function-wrap",
        ):
            yield path, str(serialization["type"])
        for key, value in core.items():
            if key == "fields" and isinstance(value, dict):
                for name, sub in value.items():
                    yield from _custom_serializers(sub, f"{path}.{name}")
            else:
                yield from _custom_serializers(value, path)
    elif isinstance(core, list | tuple):
        for value in core:
            yield from _custom_serializers(value, path)


def _require_echo_safe[M](
    adapter: TypeAdapter[M], model: type[M], call_form: str
) -> None:
    """Refuse an input model whose dump can drop a key that its validation accepts.

    The key check of `_parse` compares the input with the dump. So the dump must hold
    each input key at the same path. A key that only the dump has, as for a
    `computed_field`, is accepted. A custom serializer is refused, also one that
    keeps each key, because the schema cannot show what it does.
    """
    name = getattr(model, "__name__", repr(model))
    dumped = _key_paths(adapter.json_schema(mode="serialization"))
    for path, keys in _key_paths(adapter.json_schema(mode="validation")).items():
        for key in sorted(keys - dumped.get(path, set())):
            raise ContractError(
                f"{name}{path}.{key} is not a key of the dump of the model, so "
                f"parse() would refuse a key that the schema names. A validation "
                f"alias that differs from the serialization alias, exclude=True or "
                f"a model serializer drops it. Remove the setting, or pass "
                f"{call_form} with a model that dumps each input key."
            )
    for path, kind in _custom_serializers(adapter.core_schema):
        raise ContractError(
            f"{name}{path} has a custom serializer ({kind}), so its dump can "
            f"differ from its input and parse() would refuse a key that the schema "
            f"names. Remove the serializer, or pass {call_form} with a model that "
            f"dumps each input key."
        )


def _path(location: tuple[int | str, ...]) -> str:
    return "$" + "".join(
        f"[{step}]" if isinstance(step, int) else f".{step}" for step in location
    )


def _lost_keys(
    sent: JsonValue, dumped: object, location: tuple[int | str, ...] = ()
) -> Iterator[str]:
    """The path of each key of *sent* that *dumped* does not hold at the same path."""
    if isinstance(sent, dict) and isinstance(dumped, dict):
        for key, value in sent.items():
            if key in dumped:
                yield from _lost_keys(value, dumped[key], (*location, key))
            else:
                yield _path((*location, key))
    elif isinstance(sent, list) and isinstance(dumped, list):
        for index, (item, kept) in enumerate(zip(sent, dumped, strict=False)):
            yield from _lost_keys(item, kept, (*location, index))


def _parse[M](adapter: TypeAdapter[M], arguments: JsonValue) -> M:
    """Validate *arguments* as strict JSON, then refuse each key that was not kept.

    pydantic drops an unknown key with no error in some models, for example a model
    with a "before" validator. The dump of the value must hold each key of
    *arguments* at the same path, or the key is refused. Below
    `additionalProperties: true`, the model keeps each key, so none is refused.
    """
    try:
        value = adapter.validate_json(json.dumps(arguments), strict=True)
    except ValidationError as exc:
        raise InvalidArgumentsError(
            tuple(f"{_path(error['loc'])}: {error['msg']}" for error in exc.errors())
        ) from None
    dumped = adapter.dump_python(value, mode="json", by_alias=True)
    lost = tuple(
        f"{path}: the schema names no such key"
        for path in _lost_keys(arguments, dumped)
    )
    if lost:
        raise InvalidArgumentsError(lost)
    return value


def _input_contract[M](
    model: type[M], call_form: str
) -> tuple[TypeAdapter[M], JsonObject]:
    """The adapter and the wire schema of an input model. Raises `ContractError`."""
    adapter = _build_adapter(model, call_form)
    schema = _wire_schema(adapter, model, call_form)
    _require_echo_safe(adapter, model, call_form)
    return adapter, schema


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
    """How a tool argument becomes the seed event of a turn.

    `model` is the wire type. `build` gets the validated model, never a dict.
    `__post_init__` builds the schema and calls `_require_echo_safe`, so a bad model
    fails here.
    """

    model: type[M]
    build: Callable[[M], Event]
    _adapter: TypeAdapter[M] = field(init=False, repr=False, compare=False)
    _schema: JsonObject = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        adapter, schema = _input_contract(self.model, "Entry(<model>, <build>)")
        object.__setattr__(self, "_adapter", adapter)
        object.__setattr__(self, "_schema", schema)

    @classmethod
    def of[E: Event](cls, event_type: type[E]) -> Entry[E]:
        """The event class is its own wire model. `build` returns its argument."""
        return Entry(event_type, _same)

    def schema(self) -> JsonObject:
        """The JSON Schema of the tool argument."""
        return self._schema

    def parse(self, arguments: JsonValue) -> Event:
        """`build` of the strict parse of *arguments*.

        Raises `InvalidArgumentsError` when *arguments* do not fit the model.
        """
        return self.build(_parse(self._adapter, arguments))


def _same[E: Event](event: E) -> E:
    return event


@dataclass(frozen=True)
class View[E: Event, M]:
    """How an event of one exact class becomes wire data.

    An event type with no view never leaves the server. A view of a class does not
    cover a subclass: the dump of a subclass through the model of its base drops the
    fields of the subclass.
    `__post_init__` builds the schema, so a model with no JSON object schema fails
    here. A view never parses, so a custom serializer is accepted.
    """

    event_type: type[E]
    model: type[M]
    render: Callable[[E], M]
    _adapter: TypeAdapter[M] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        call_form = "View(<event_type>, <model>, <render>)"
        adapter = _build_adapter(self.model, call_form)
        _wire_schema(adapter, self.model, call_form)
        object.__setattr__(self, "_adapter", adapter)

    @classmethod
    def of[T: Event](cls, event_type: type[T]) -> View[T, T]:
        """The event class is its own wire model."""
        return View(event_type, event_type, _same)

    @property
    def exact_class(self) -> type[Event]:
        """`event_type`, as the type that `EventView` names."""
        return self.event_type

    def dump(self, event: Event) -> JsonObject:
        """The wire data of *event*.

        Raises `TypeError` when *event* is not of the exact class `event_type`.
        """
        if type(event) is not self.event_type:
            raise TypeError(
                f"This view is for {self.event_type.__name__}, not for "
                f"{type(event).__name__}. A view does not cover a subclass. "
                f"Pass a View for {type(event).__name__}."
            )
        dumped: JsonObject = self._adapter.dump_python(self.render(event), mode="json")
        return dumped


@dataclass(frozen=True)
class Answer[Q: Interrupted, M]:
    """How a host answers an interrupt of one exact class.

    `question_type` is that class. An answer for a class does not cover a subclass.
    `build` gets the open question and the validated model. So an answer can hold
    a field of its question, and an interrupt class that already has a per-instance
    answer method is reused in one lambda.
    `__post_init__` builds the schema and calls `_require_echo_safe`, so a bad model
    fails here.
    """

    question_type: type[Q]
    model: type[M]
    build: Callable[[Q, M], Event]
    host_advice: HostAdvice = HostAdvice.ASK_PERSON
    _adapter: TypeAdapter[M] = field(init=False, repr=False, compare=False)
    _schema: JsonObject = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        adapter, schema = _input_contract(
            self.model, "Answer(<question_type>, <model>, <build>)"
        )
        object.__setattr__(self, "_adapter", adapter)
        object.__setattr__(self, "_schema", schema)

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
        return Answer(question_type, answer_type, _answer_itself, host_advice)

    @property
    def exact_class(self) -> type[Interrupted]:
        """`question_type`, as the type that `AnswerContract` names."""
        return self.question_type

    def schema(self) -> JsonObject:
        """The JSON Schema of the answer argument."""
        return self._schema

    def parse(self, question: Interrupted, arguments: JsonValue) -> Event:
        """`build` of *question* and the strict parse of *arguments*.

        Raises `TypeError` when *question* is not of the exact class `question_type`.
        Raises `InvalidArgumentsError` when *arguments* do not fit the model.
        """
        if type(question) is not self.question_type:
            raise TypeError(
                f"This answer is for {self.question_type.__name__}, not for "
                f"{type(question).__name__}. An answer does not cover a subclass. "
                f"Pass an Answer for {type(question).__name__}."
            )
        return self.build(question, _parse(self._adapter, arguments))


def _answer_itself[E: Event](question: Interrupted, answer: E) -> E:
    return answer
