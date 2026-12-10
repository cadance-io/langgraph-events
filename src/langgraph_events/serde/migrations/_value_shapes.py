"""The stored shape of a value class: its field names, and the field names
of each class that its pydantic dump holds, at each place.

A shape is a payload template. The gate records each shape that a release
stored, sends it through the real read path, and judges the field names
that LangGraph receives against the live class.
"""

import abc
import annotationlib
import collections.abc
import contextlib
import dataclasses
import datetime
import decimal
import enum
import json
import typing
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

from langgraph_events.serde._stored import is_pydantic_model
from langgraph_events.serde._values import (
    StoredFields,
    annotation_types,
    is_root_model,
    is_value_class,
    value_field_hints,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from langgraph_events.serde.migrations._core import ValueIdentity

_OPTIONS = "|"
"""The template key of the options of one place. No field has this name."""

_MAX_TEMPLATE_NODES = 2000
_MAX_CLASS_REPEATS = 2
"""How often one class can be on the path to a place. Twice, so the first
level of a recursive model is judged too."""

_SCALARS = (str, int, float, bool, bytes, type(None), enum.Enum)


class _TooLargeError(Exception):
    """A template holds more than ``_MAX_TEMPLATE_NODES`` places."""


_CUT: Any = object()
"""The template of a place where the path already holds the class often
enough, or is too deep."""


_NO_SAMPLE: Any = object()
"""The sample of a place whose annotation gives no value."""

_SAMPLES: dict[object, object] = {
    str: "",
    int: 0,
    float: 0.0,
    bool: False,
    bytes: b"",
    type(None): None,
    datetime.datetime: datetime.datetime(2000, 1, 1, tzinfo=datetime.UTC),
    datetime.date: datetime.date(2000, 1, 1),
    datetime.time: datetime.time(0),
    datetime.timedelta: datetime.timedelta(0),
    uuid.UUID: uuid.UUID(int=0),
    decimal.Decimal: decimal.Decimal(0),
}
"""A fixed value of each plain type that a live sample holds."""

_EMPTY: dict[object, type] = {
    list: list,
    collections.abc.Sequence: list,
    set: set,
    frozenset: frozenset,
    collections.abc.Set: frozenset,
    dict: dict,
    collections.abc.Mapping: dict,
}
"""The container that a live sample holds, empty, for each origin."""


class _Build:
    """One build of a template. *depth* limits how many classes nest, and
    zero also lifts the size limit, so a build always ends.

    With *samples*, each plain place holds a value of its type, not
    ``None``. *unsampled* lists each place with no such value."""

    def __init__(self, depth: int, *, samples: bool = False) -> None:
        self.depth = depth
        self.samples = samples
        self.nodes = 0
        self.unverified: list[str] = []
        self.unsampled: list[str] = []

    def kept(self, node: object, path: str) -> object:
        """*node*, or ``None`` for a cut place. A cut place has no sample."""
        if node is not _CUT:
            return node
        if self.samples:
            self.unsampled.append(path)
        return None

    def fields(
        self, cls: type, path: str = "", stack: tuple[type, ...] = ()
    ) -> dict[str, Any]:
        template: dict[str, Any] = {}
        for name, place in sorted(_field_places(cls).items()):
            self.nodes += 1
            if self.depth and self.nodes > _MAX_TEMPLATE_NODES:
                raise _TooLargeError
            below = _below(path, name)
            template[name] = self.kept(
                place.template(self, below, (*stack, cls)), below
            )
        return template


def _below(path: str, name: str) -> str:
    return f"{path}.{name}" if path else name


class Problem(NamedTuple):
    """Why stored data does not fit one place. A ``container`` problem
    says that the place holds the wrong kind of container. A ``fields``
    problem names the fields of a class. *owner* is the innermost class
    whose fields hold the place, once a class judges the problem."""

    kind: Literal["container", "fields"]
    text: str
    owner: type | None = None


def _misfit(data: object, path: str) -> list[Problem]:
    """*data* is a container that the annotation at *path* does not accept.
    A value that is no container is never judged: a template holds ``None``
    for it."""
    if not isinstance(data, (dict, list)):
        return []
    kind = "a mapping" if isinstance(data, dict) else "a list"
    return [
        Problem(
            "container", f"{path} holds {kind}, which its annotation does not accept"
        )
    ]


class Place(abc.ABC):
    """What a pydantic dump stores at one place."""

    @abc.abstractmethod
    def template(self, build: _Build, path: str, stack: tuple[type, ...]) -> Any:  # noqa: ANN401 - JSON data or _CUT
        """The payload template of this place, or ``_CUT``."""

    @abc.abstractmethod
    def problems(self, data: object, path: str) -> list[Problem]:
        """Why the packed *data* does not fit this place."""


@dataclass(frozen=True)
class Leaf(Place):
    """A place that a template holds as its *tag*. *tag* is the one value
    of a ``Literal`` annotation, so each option of a union carries the tag
    that a transform can branch on. It is ``None`` for each other place.
    *scalar* says that no ``dict`` or ``list`` belongs there. *hides* says
    that a dump can hold a value class there, in a form that this module
    does not place. *sample* is a value of the annotation, or
    ``_NO_SAMPLE``."""

    scalar: bool = False
    hides: bool = False
    tag: str | int | bool | None = None
    sample: object = field(default=_NO_SAMPLE, compare=False)

    def template(self, build: _Build, path: str, stack: tuple[type, ...]) -> Any:  # noqa: ANN401 - see Place
        if not build.samples:
            if self.hides:
                build.unverified.append(path)
            return self.tag
        if self.sample is _NO_SAMPLE:
            build.unsampled.append(path)
            return None
        return self.sample

    def problems(self, data: object, path: str) -> list[Problem]:
        if self.tag is not None and data is not None and data != self.tag:
            return [
                Problem(
                    "fields",
                    f"{path} holds the tag {data!r}, and its annotation accepts "
                    f"only {self.tag!r}",
                )
            ]
        return _misfit(data, path) if self.scalar else []


@dataclass(frozen=True)
class Model(Place):
    """A class with fields, which the dump stores as a ``dict``."""

    cls: type

    def template(self, build: _Build, path: str, stack: tuple[type, ...]) -> Any:  # noqa: ANN401 - see Place
        if stack.count(self.cls) >= _MAX_CLASS_REPEATS:
            return _CUT
        if len(stack) > build.depth:
            build.unverified.append(path)
            return _CUT
        return build.fields(self.cls, path, stack)

    def problems(self, data: object, path: str) -> list[Problem]:
        if not isinstance(data, dict):
            return _misfit(data, path)
        return _name_problems(self.cls, data, path) + _nested_problems(
            self.cls, data, path
        )

    def held_tags(self, data: object) -> list[str]:
        """Each tag field of this class that *data* holds, in name order."""
        if not isinstance(data, dict):
            return []
        return sorted(
            name
            for name, place in _field_places(self.cls).items()
            if isinstance(place, Leaf) and place.tag is not None and name in data
        )

    def tagged_as(self, data: object) -> bool:
        """*data* holds a tag field of this class, and each tag field that
        it holds has the tag of this class."""
        held = self.held_tags(data)
        places = _field_places(self.cls)
        return bool(held) and all(
            typing.cast("dict[str, Any]", data)[name]
            == typing.cast("Leaf", places[name]).tag
            for name in held
        )


@dataclass(frozen=True)
class Items(Place):
    """A list, or a tuple of any length, of one place."""

    item: Place

    def template(self, build: _Build, path: str, stack: tuple[type, ...]) -> Any:  # noqa: ANN401 - see Place
        node = self.item.template(build, f"{path}[]", stack)
        return [] if node is _CUT else [node]

    def problems(self, data: object, path: str) -> list[Problem]:
        if not isinstance(data, list):
            return _misfit(data, path)
        return [p for node in data for p in self.item.problems(node, f"{path}[]")]


@dataclass(frozen=True)
class Entries(Place):
    """A mapping to one place."""

    value: Place

    def template(self, build: _Build, path: str, stack: tuple[type, ...]) -> Any:  # noqa: ANN401 - see Place
        node = self.value.template(build, f"{path}{{}}", stack)
        return {} if node is _CUT else {"": node}

    def problems(self, data: object, path: str) -> list[Problem]:
        if not isinstance(data, dict):
            return _misfit(data, path)
        return [
            p
            for node in data.values()
            for p in self.value.problems(node, f"{path}{{}}")
        ]


@dataclass(frozen=True)
class Positions(Place):
    """A tuple with one place per position."""

    items: tuple[Place, ...]

    def template(self, build: _Build, path: str, stack: tuple[type, ...]) -> Any:  # noqa: ANN401 - see Place
        return [
            build.kept(item.template(build, f"{path}[{i}]", stack), f"{path}[{i}]")
            for i, item in enumerate(self.items)
        ]

    def problems(self, data: object, path: str) -> list[Problem]:
        if not isinstance(data, list):
            return _misfit(data, path)
        if len(data) != len(self.items):
            return [
                Problem(
                    "container",
                    f"{path} holds {len(data)} items, and its annotation holds "
                    f"{len(self.items)}",
                )
            ]
        return [
            p
            for i, (item, node) in enumerate(zip(self.items, data, strict=True))
            for p in item.problems(node, f"{path}[{i}]")
        ]


@dataclass(frozen=True)
class OneOf(Place):
    """A union. Data that fits one option fits the union. When the data
    holds the tag of an option, only each option with that tag is judged.
    Otherwise each option with no tag field in the data is judged."""

    options: tuple[Place, ...]

    def template(self, build: _Build, path: str, stack: tuple[type, ...]) -> Any:  # noqa: ANN401 - see Place
        kept: list[Any] = []
        for option in self.options:
            node = option.template(build, path, stack)
            if node is not _CUT and node not in kept:
                kept.append(node)
        if not kept:
            return _CUT
        return kept[0] if len(kept) == 1 else {_OPTIONS: kept}

    def problems(self, data: object, path: str) -> list[Problem]:
        models = [o for o in self.options if isinstance(o, Model)]
        tagged = [o for o in models if o.tagged_as(data)]
        untagged = [
            o for o in self.options if not (isinstance(o, Model) and o.held_tags(data))
        ]
        if not tagged and not untagged:
            held = next(tags for o in models if (tags := o.held_tags(data)))
            tag = typing.cast("dict[str, Any]", data)[held[0]]
            return [Problem("fields", f"{path}: no option accepts the tag {tag!r}")]
        results = [option.problems(data, path) for option in tagged or untagged]
        # The fitting kind first, so a message names fields, not the kind.
        return [] if [] in results else max(results, key=_names_fields)


def _names_fields(problems: list[Problem]) -> bool:
    return all(problem.kind == "fields" for problem in problems)


def _place(annotation: object, aliases: frozenset[object] = frozenset()) -> Place:
    """What a pydantic dump stores for a field with *annotation*."""
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    place: Place = Leaf()
    if isinstance(annotation, typing.NewType):
        return _place(annotation.__supertype__, aliases)
    alias = annotation if isinstance(annotation, typing.TypeAliasType) else origin
    if isinstance(alias, typing.TypeAliasType) and alias not in aliases:
        try:
            value = _alias_value(alias, args)
        except NameError, TypeError, AttributeError, KeyError, ValueError:
            return _leaf(annotation)  # an alias that does not evaluate is opaque
        return _place(value, aliases | {alias})
    elif origin is typing.Annotated:
        return _place(args[0], aliases)
    elif origin is typing.Union:
        options = tuple(dict.fromkeys(_place(arg, aliases) for arg in args))
        if not all(option == Leaf(scalar=True) for option in options):
            place = OneOf(options)
    elif origin is tuple and args[1:] != (Ellipsis,):
        place = Positions(tuple(_place(arg, aliases) for arg in args))
    elif origin in (list, tuple, collections.abc.Sequence):
        place = Items(_place(args[0], aliases))
    elif origin in (dict, collections.abc.Mapping):
        place = Entries(_place(args[1], aliases))
    elif _holds_fields(annotation):
        place = Model(typing.cast("type", annotation))
    return place if _leads_to_fields(place) else _leaf(annotation)


def _alias_value(alias: typing.TypeAliasType, args: tuple[object, ...]) -> object:
    """The value of *alias*, with each type parameter bound to its argument
    in *args*. A bare alias has no argument.

    Raises:
        KeyError: when the value holds a parameter that *args* does not bind.
        ValueError: when *args* does not bind each parameter of *alias*.
    """
    value: Any = annotationlib.call_evaluate_function(
        alias.evaluate_value, annotationlib.Format.FORWARDREF
    )
    if not args:
        return value
    bound = dict(zip(alias.__type_params__, args, strict=True))
    if value in bound:
        return bound[value]
    params = getattr(value, "__parameters__", ())
    return value[tuple(bound[p] for p in params)] if params else value


def _leads_to_fields(place: Place) -> bool:
    """*place* holds the fields of a class, directly or below a container."""
    match place:
        case Model():
            return True
        case Items(inner) | Entries(inner):
            return _leads_to_fields(inner)
        case Positions(inners) | OneOf(inners):
            return any(_leads_to_fields(inner) for inner in inners)
    return False


def _leaf(annotation: object) -> Leaf:
    members = (
        typing.get_args(annotation)
        if typing.get_origin(annotation) is typing.Union
        else (annotation,)
    )
    return Leaf(
        scalar=all(
            typing.get_origin(tp) is typing.Literal
            or (isinstance(tp, type) and issubclass(tp, _SCALARS))
            for tp in members
        ),
        hides=any(
            typing.is_typeddict(tp)
            or (
                is_value_class(tp)
                and not issubclass(typing.cast("type", tp), enum.Enum)
            )
            for tp in annotation_types(annotation)
        ),
        tag=_tag(annotation),
        sample=_sample(annotation),
    )


def _sample(annotation: object) -> object:  # noqa: PLR0911 - one return per kind of annotation
    """A value of *annotation* that LangGraph can store, or ``_NO_SAMPLE``.
    A union holds the sample of its first option that has one."""
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if isinstance(annotation, typing.NewType):
        return _sample(annotation.__supertype__)
    alias = annotation if isinstance(annotation, typing.TypeAliasType) else origin
    if isinstance(alias, typing.TypeAliasType):
        try:
            return _sample(_alias_value(alias, args))
        except NameError, TypeError, AttributeError, KeyError, ValueError:
            return _NO_SAMPLE
    if origin is typing.Annotated:
        return _sample(args[0])
    if origin is typing.Literal:
        return args[0]
    if origin is typing.Union:
        samples = (_sample(arg) for arg in args)
        return next((v for v in samples if v is not _NO_SAMPLE), _NO_SAMPLE)
    if origin is tuple and args and args[1:] != (Ellipsis,):
        items = tuple(_sample(arg) for arg in args)
        return _NO_SAMPLE if _NO_SAMPLE in items else items
    if annotation is tuple or origin is tuple:
        return ()
    container = _EMPTY.get(origin or annotation)
    if container is not None:
        return container()
    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        return next(iter(annotation), _NO_SAMPLE)
    return _SAMPLES.get(annotation, _NO_SAMPLE)


def _tag(annotation: object) -> str | int | bool | None:
    """The one value of a ``Literal`` annotation, when JSON holds it."""
    if typing.get_origin(annotation) is not typing.Literal:
        return None
    values = typing.get_args(annotation)
    if len(values) == 1 and type(values[0]) in (str, int, bool):
        return typing.cast("str | int | bool", values[0])
    return None


def _holds_fields(tp: object) -> bool:
    """A dump stores *tp* as a ``dict`` of its fields. It stores a
    ``NamedTuple`` as a tuple, and a pydantic root model as its root."""
    if not isinstance(tp, type) or is_root_model(tp):
        return False
    return typing.is_typeddict(tp) or (
        is_value_class(tp) and (is_pydantic_model(tp) or dataclasses.is_dataclass(tp))
    )


def _field_places(cls: type) -> dict[str, Place]:
    hints = value_field_hints(cls)
    return {
        name: _place(hints.get(name, Any)) for name in StoredFields.of(cls).accepted
    }


@dataclass(frozen=True, order=True)
class ValueShape:
    """One stored shape, as the canonical JSON of its payload template.

    A template holds ``None`` for each plain value, the tag of a ``Literal``
    with one ``str``, ``int`` or ``bool`` value, a ``dict`` for each nested
    class, and the list or mapping around it. A union is ``{"|": [...]}``
    with one option each, in the order of their JSON text and ``None`` last.
    So the order of the union in the annotation does not count.
    """

    text: str

    @classmethod
    def read(cls, template: object) -> ValueShape:
        """The shape of a *template* from a baseline file.

        Raises:
            TypeError: when *template* is not an object.
        """
        if not isinstance(template, dict):
            raise TypeError(
                f"a value shape is a JSON {type(template).__name__}, not an object"
            )
        return cls(json.dumps(_options_in_order(template), sort_keys=True))

    @property
    def template(self) -> dict[str, Any]:
        return typing.cast("dict[str, Any]", json.loads(self.text))

    def payloads(self) -> list[Any]:
        """Stored fields of this shape. Each option of each union is in at
        least one payload."""
        return _variants(self.template)


class LiveShape(NamedTuple):
    """The shape that the code stores for a value class, each place whose
    fields the shape does not hold, and samples of the fields that the code
    stores."""

    shape: ValueShape
    unverified: tuple[str, ...]
    """Each place in a form that this module does not place, or below the
    size limit of a template. Each place is named once, also when two
    options of a union hold it."""
    samples: tuple[Any, ...]
    """Fields of the shape, with a value of its type at each plain place.
    Each option of each union is in at least one sample. Empty when
    *unsampled* names a place."""
    unsampled: tuple[str, ...]
    """Each place whose annotation gives no sample value."""

    @classmethod
    def of(cls, value: type) -> LiveShape:
        """The live shape of *value*. A pydantic root model stores its root,
        with no field names, so its shape holds no field, and its root is
        neither verified nor sampled."""
        if is_root_model(value):
            return cls(ValueShape.read({}), ("root",), (), ("root",))
        if not is_pydantic_model(value):
            hints = value_field_hints(value)
            leaves = {
                n: _leaf(hints.get(n, Any)) for n in StoredFields.of(value).accepted
            }
            sampled = {n: leaf.sample for n, leaf in leaves.items()}
            missing = tuple(sorted(n for n, v in sampled.items() if v is _NO_SAMPLE))
            return cls(
                ValueShape.read({n: leaf.tag for n, leaf in leaves.items()}),
                (),
                () if missing else (sampled,),
                missing,
            )
        for depth in (64, *range(8, -1, -1)):
            build = _Build(depth)
            with contextlib.suppress(_TooLargeError):
                template = build.fields(value)
                sampling = _Build(depth, samples=True)
                sampled = sampling.fields(value)
                missing = tuple(dict.fromkeys(sampling.unsampled))
                return cls(
                    ValueShape.read(template),
                    tuple(dict.fromkeys(build.unverified)),
                    () if missing else tuple(_variants(sampled)),
                    missing,
                )
        raise AssertionError("a build of depth zero has no size limit")

    def filled(self, payload: object) -> object:
        """*payload* with the value of the first sample at each place where
        *payload* holds ``None`` and that sample holds the place. With no
        sample, *payload* is returned unchanged."""
        return _filled(payload, self.samples[0]) if self.samples else payload


def _filled(node: object, sample: object) -> object:
    if node is None:
        return sample
    if isinstance(node, dict) and isinstance(sample, dict):
        return {
            key: _filled(value, sample[key]) if key in sample else value
            for key, value in node.items()
        }
    if isinstance(node, list) and isinstance(sample, (list, tuple)):
        return [
            _filled(item, sample[i]) if i < len(sample) else item
            for i, item in enumerate(node)
        ]
    return node


def _options_in_order(node: object) -> object:
    """*node* with the options of each union in one order."""
    if isinstance(node, dict) and node.keys() == {_OPTIONS}:
        options = [_options_in_order(option) for option in node[_OPTIONS]]
        return {_OPTIONS: sorted(options, key=_option_order)}
    if isinstance(node, dict):
        return {key: _options_in_order(value) for key, value in node.items()}
    if isinstance(node, list):
        return [_options_in_order(item) for item in node]
    return node


def _option_order(option: object) -> tuple[bool, str]:
    return option is None, json.dumps(option, sort_keys=True)


def unverified_places(shapes: Mapping[ValueIdentity, LiveShape]) -> tuple[str, ...]:
    """Each place that a shape of *shapes* does not hold, as
    ``<module>:<name> at <path>``."""
    return tuple(
        f"{identity.label} at {path}"
        for identity in sorted(shapes)
        for path in shapes[identity].unverified
    )


def unsampled_places(
    shapes: Mapping[ValueIdentity, LiveShape], transformed: Collection[tuple[str, str]]
) -> tuple[str, ...]:
    """Each place that gives no sample in a shape of *shapes* whose class is
    in *transformed*, as ``<module>:<name> at <path>``. A class with no
    transform reads a live value unchanged, so its places do not count."""
    return tuple(
        f"{identity.label} at {path}"
        for identity in sorted(shapes)
        if identity in transformed
        for path in shapes[identity].unsampled
    )


def _variants(node: object) -> list[Any]:
    if isinstance(node, dict) and node.keys() == {_OPTIONS}:
        return [v for option in node[_OPTIONS] for v in _variants(option)]
    if isinstance(node, dict):
        return [dict(zip(node, row, strict=True)) for row in _rows(node.values())]
    if isinstance(node, list):
        return _rows(node)
    return [node]


def _rows(nodes: typing.Iterable[object]) -> list[list[Any]]:
    """One row of first variants, then one row per other variant."""
    columns = [_variants(node) for node in nodes]
    base = [column[0] for column in columns]
    return [
        base,
        *(
            [*base[:i], variant, *base[i + 1 :]]
            for i, column in enumerate(columns)
            for variant in column[1:]
        ),
    ]


def converts_its_fields(cls: type) -> bool:
    """*cls* is a pydantic model with a ``before`` or ``wrap`` model
    validator, or with a validation alias. Such a class can convert old
    field names, so a misfit of the names of a stored shape does not prove
    that its constructor refuses the shape."""
    decorators = getattr(cls, "__pydantic_decorators__", None)
    if decorators is None:
        return False
    model_fields: Mapping[str, Any] = getattr(cls, "model_fields", {})
    return any(
        d.info.mode in ("before", "wrap") for d in decorators.model_validators.values()
    ) or any(info.validation_alias is not None for info in model_fields.values())


def shape_problems(value: type, stored: dict[str, Any]) -> list[Problem]:
    """Why LangGraph cannot build *value* from the field names of *stored*
    with no loss. A pydantic dump is judged at each place, because pydantic
    drops an unknown nested field too."""
    problems = _name_problems(value, stored, "")
    if is_pydantic_model(value):
        problems += _nested_problems(value, stored, "")
    return problems


def _name_problems(cls: type, stored: dict[str, Any], path: str) -> list[Problem]:
    fields = StoredFields.of(cls)
    where = f"{cls.__qualname__} at {path}" if path else cls.__qualname__
    extra = sorted(stored.keys() - fields.accepted)
    missing = sorted(fields.required - stored.keys())
    texts = [
        *([f"{where} does not accept the stored fields {extra}"] if extra else []),
        *(
            [f"{where} requires the fields {missing}, which are not stored"]
            if missing
            else []
        ),
    ]
    return [Problem("fields", text, cls) for text in texts]


def _nested_problems(cls: type, stored: dict[str, Any], path: str) -> list[Problem]:
    return [
        problem if problem.owner is not None else problem._replace(owner=cls)
        for name, place in sorted(_field_places(cls).items())
        for problem in place.problems(stored.get(name), _below(path, name))
    ]
