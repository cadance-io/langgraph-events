"""The rules of an input schema: each key that the schema accepts reaches the model.

`parse()` checks the arguments against the published schema, then pydantic builds
the model. A key that the schema accepts and the model does not read is lost with
no error. So a contract accepts an input schema only when these rules hold on each
node:

1. Each keyword of the node is in `KEYWORDS`.
2. A node that can hold an object was made by a class, a dict type or `Any`, and
   states its keys. `InputSchemaGenerator` checks the class or the dict type when
   it makes the node.
3. A union with two or more members that can be an object has a discriminator.
"""

import dataclasses
import enum
import json
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, cast

from pydantic.json_schema import GenerateJsonSchema, JsonSchemaMode, JsonSchemaValue

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping

    from pydantic_core import CoreSchema, core_schema

type JsonValue = (
    None | bool | int | float | str | list[JsonValue] | dict[str, JsonValue]
)
type JsonObject = dict[str, JsonValue]


class Keyword(enum.Enum):
    """What a JSON Schema keyword does in `jsonschema`."""

    ANNOTATION = "an annotation that changes no result"
    VALUE_RULE = "a value rule that jsonschema checks"
    ONE_SCHEMA = "an applicator that holds one schema"
    SCHEMA_LIST = "an applicator that holds a list of schemas"
    SCHEMA_MAP = "an applicator that holds one schema for each key"
    REFERENCE = "a reference to a definition of the root"
    DEFINITIONS = "the definitions of the root"


# Each keyword that pydantic 2.12 to 2.14 writes in a validation schema for the
# common field types, measured, except `patternProperties`, `contentSchema` and
# `contentMediaType`. Draft 2020-12 checks no `format` by default.
KEYWORDS: Mapping[str, Keyword] = {
    "title": Keyword.ANNOTATION,
    "description": Keyword.ANNOTATION,
    "default": Keyword.ANNOTATION,
    "examples": Keyword.ANNOTATION,
    "deprecated": Keyword.ANNOTATION,
    "readOnly": Keyword.ANNOTATION,
    "writeOnly": Keyword.ANNOTATION,
    "format": Keyword.ANNOTATION,
    "discriminator": Keyword.ANNOTATION,
    "type": Keyword.VALUE_RULE,
    "enum": Keyword.VALUE_RULE,
    "const": Keyword.VALUE_RULE,
    "required": Keyword.VALUE_RULE,
    "minimum": Keyword.VALUE_RULE,
    "maximum": Keyword.VALUE_RULE,
    "exclusiveMinimum": Keyword.VALUE_RULE,
    "exclusiveMaximum": Keyword.VALUE_RULE,
    "multipleOf": Keyword.VALUE_RULE,
    "minLength": Keyword.VALUE_RULE,
    "maxLength": Keyword.VALUE_RULE,
    "pattern": Keyword.VALUE_RULE,
    "minItems": Keyword.VALUE_RULE,
    "maxItems": Keyword.VALUE_RULE,
    "uniqueItems": Keyword.VALUE_RULE,
    "minProperties": Keyword.VALUE_RULE,
    "maxProperties": Keyword.VALUE_RULE,
    "items": Keyword.ONE_SCHEMA,
    "additionalProperties": Keyword.ONE_SCHEMA,
    "propertyNames": Keyword.ONE_SCHEMA,
    "prefixItems": Keyword.SCHEMA_LIST,
    "anyOf": Keyword.SCHEMA_LIST,
    "oneOf": Keyword.SCHEMA_LIST,
    "properties": Keyword.SCHEMA_MAP,
    "$ref": Keyword.REFERENCE,
    "$defs": Keyword.DEFINITIONS,
}

_ANNOTATIONS = frozenset(k for k, v in KEYWORDS.items() if v is Keyword.ANNOTATION)

_KEYWORD_FIXES = {
    "patternProperties": (
        "It comes from a dict key type with a pattern. Use `dict[str, X]` and check "
        "the key in build"
    ),
    "contentSchema": (
        "It comes from `Json[...]`, and jsonschema does not check it. Use the type "
        "inside `Json[...]` as the field type"
    ),
    "contentMediaType": (
        "It comes from `Json[...]`, and jsonschema does not check it. Use the type "
        "inside `Json[...]` as the field type"
    ),
}

_STR_TRANSFORMS = ("to_lower", "to_upper", "strip_whitespace")
_CONFIG_STR_TRANSFORMS = ("str_to_lower", "str_to_upper", "str_strip_whitespace")

# The key that holds the facts of a node in the output of `InputSchemaGenerator`.
# `first_problem` reads it and removes it.
_FACTS = "x-langgraph-events-facts"


@dataclass(frozen=True)
class _Facts:
    """What `InputSchemaGenerator` knows of a node that it made.

    `made_by` is "class", "dict", "any" or "tagged union". `keys` and `extra` hold
    the `properties` keys and the `additionalProperties` state that it checked.
    `problem` holds the reason and the fix of a rule that the node breaks.
    """

    made_by: str
    keys: tuple[str, ...] = ()
    extra: str = "none"
    problem: tuple[str, str] | None = None

    def mark(self, node: JsonSchemaValue) -> None:
        node[_FACTS] = json.dumps(dataclasses.asdict(self))

    @classmethod
    def taken_from(cls, node: dict[str, object]) -> _Facts | None:
        found = node.pop(_FACTS, None)
        if not isinstance(found, str):
            return None
        fields = json.loads(found)
        problem = fields["problem"]
        return cls(
            fields["made_by"],
            tuple(fields["keys"]),
            fields["extra"],
            None if problem is None else (problem[0], problem[1]),
        )


@dataclass(frozen=True)
class SchemaProblem:
    """A rule that a node breaks. `reason` starts with the field or the class."""

    reason: str
    fix: str


def _extra_state(value: object) -> str:
    if value is None or value is False:
        return "none"
    return "any" if value is True else "schema"


def _keys_read(
    name: str, field: Mapping[str, object], config: Mapping[str, object]
) -> set[str]:
    """The input keys that pydantic reads for one field of a class."""
    if field.get("init") is False:
        return set()
    alias = field.get("validation_alias")
    if not isinstance(alias, str):
        return {name}
    keys = {alias} if config.get("validate_by_alias", True) else set()
    return keys | ({name} if config.get("validate_by_name", False) else set())


class InputSchemaGenerator(GenerateJsonSchema):
    """The generator of pydantic, with a check of each class and dict type.

    It writes the facts of each node that a class, a dict type, `Any` or a tagged
    union makes. A class node that states no `additionalProperties` gets `false`.
    """

    # Whether a class of the schema sets a `str` transform in its config. pydantic
    # can apply it to a dict key of a definition that the class uses.
    _config_transforms_str = False

    def generate(
        self, schema: CoreSchema, mode: JsonSchemaMode = "validation"
    ) -> JsonSchemaValue:
        self._config_transforms_str = _sets_str_transform(schema)
        return super().generate(schema, mode)

    def model_schema(self, schema: core_schema.ModelSchema) -> JsonSchemaValue:
        if schema.get("root_model"):
            return super().model_schema(schema)
        inner = schema["schema"]
        while inner["type"] != "model-fields" and "schema" in inner:
            inner = cast("CoreSchema", inner["schema"])  # a model validator
        fields = cast("core_schema.ModelFieldsSchema", inner).get("fields", {})
        return self._class_node(
            schema["cls"].__name__,
            schema.get("config", {}),
            fields.items(),
            inner.get("extra_behavior"),
            partial(super().model_schema, schema),
        )

    def dataclass_schema(self, schema: core_schema.DataclassSchema) -> JsonSchemaValue:
        arguments = cast("core_schema.DataclassArgsSchema", schema["schema"])
        return self._class_node(
            schema["cls"].__name__,
            schema.get("config", {}),
            [(field["name"], field) for field in arguments["fields"]],
            None,
            partial(super().dataclass_schema, schema),
        )

    def typed_dict_schema(self, schema: core_schema.TypedDictSchema) -> JsonSchemaValue:
        cls = schema.get("cls")
        return self._class_node(
            getattr(cls, "__name__", "TypedDict"),
            schema.get("config", {}),
            schema["fields"].items(),
            schema.get("extra_behavior"),
            partial(super().typed_dict_schema, schema),
        )

    def _class_node(
        self,
        name: str,
        config: Mapping[str, object],
        fields: Iterable[tuple[str, Mapping[str, object]]],
        extra_behavior: object,
        build: Callable[[], JsonSchemaValue],
    ) -> JsonSchemaValue:
        node = build()
        problem = None
        read: set[str] = set()
        for key, field in fields:
            if isinstance(field.get("validation_alias"), list):
                problem = (
                    f"{name}.{key} has a validation alias that is an `AliasPath` or "
                    f"`AliasChoices`, and the schema can name one plain key only",
                    "Give the field a string alias",
                )
            read |= _keys_read(key, field, config)
        properties = cast("JsonObject", node.get("properties", {}))
        for key in properties:
            if key not in read:
                problem = problem or (
                    f"{name} names the key `{key}` in its schema, but the class does "
                    f"not read it, so its value is lost",
                    "Remove the key from the schema of the class",
                )
        extra = extra_behavior or config.get("extra_fields_behavior")
        if _extra_state(node.get("additionalProperties")) != "none" and (
            extra != "allow"
        ):
            problem = problem or (
                f"{name} allows extra keys in its schema, but the class ignores extra "
                f"keys, so their values are lost",
                'Set `extra="allow"` on the class, or remove `additionalProperties` '
                "from its schema",
            )
        node.setdefault("additionalProperties", False)
        extra_state = _extra_state(node["additionalProperties"])
        _Facts("class", tuple(sorted(properties)), extra_state, problem).mark(node)
        return node

    def dict_schema(self, schema: core_schema.DictSchema) -> JsonSchemaValue:
        node = super().dict_schema(schema)
        kind = _merging_key_type(schema.get("keys_schema"), self._config_transforms_str)
        problem = None
        if kind is not None:
            problem = (
                f"has a dict key of the type `{kind}`. pydantic can parse two input "
                f"keys to one key, so a value is lost",
                "Use `str`, a `Literal` of strings or an enum of strings as the key "
                "type, and convert the key in build",
            )
        extra_state = _extra_state(node.get("additionalProperties"))
        _Facts("dict", extra=extra_state, problem=problem).mark(node)
        return node

    def any_schema(self, schema: core_schema.AnySchema) -> JsonSchemaValue:
        node = super().any_schema(schema)
        _Facts("any").mark(node)
        return node

    def tagged_union_schema(
        self, schema: core_schema.TaggedUnionSchema
    ) -> JsonSchemaValue:
        node = super().tagged_union_schema(schema)
        if "oneOf" in node and _reads_one_tag_key(schema["discriminator"]):
            _Facts("tagged union").mark(node)
        return node


def _sets_str_transform(core: object) -> bool:
    """Whether a `config` of *core* sets `str_to_lower`, `str_to_upper` or
    `str_strip_whitespace`."""
    if isinstance(core, dict):
        config = core.get("config")
        if isinstance(config, dict) and any(
            config.get(k) for k in _CONFIG_STR_TRANSFORMS
        ):
            return True
        return any(_sets_str_transform(value) for value in core.values())
    if isinstance(core, list):
        return any(_sets_str_transform(value) for value in core)
    return False


def _reads_one_tag_key(discriminator: object) -> bool:
    """Whether pydantic reads the tag from a top-level key, as jsonschema does.

    A field with an alias gives one path for the name and one for the alias. A
    function can pick another member than the tag that jsonschema reads.
    """
    if isinstance(discriminator, str):
        return True
    return isinstance(discriminator, list) and all(
        isinstance(path, list) and len(path) == 1 and isinstance(path[0], str)
        for path in discriminator
    )


def _merging_key_type(keys: CoreSchema | None, config_transforms: bool) -> str | None:
    """The core type of a dict key that can parse two strings to one key, if any."""
    if keys is None or keys["type"] == "any":
        return None
    if keys["type"] == "str":
        transforms = any(keys.get(k) for k in _STR_TRANSFORMS)
        return "str" if transforms or config_transforms else None
    if keys["type"] == "literal":
        expected = cast("core_schema.LiteralSchema", keys)["expected"]
        return None if all(isinstance(v, str) for v in expected) else "literal"
    if keys["type"] == "enum":
        enum_schema = cast("core_schema.EnumSchema", keys)
        own_missing = "_missing_" in vars(enum_schema["cls"])
        values = [member.value for member in enum_schema["members"]]
        if all(isinstance(v, str) for v in values) and not own_missing:
            return None
        return "enum"
    return keys["type"]


def _take_facts(node: object, facts: dict[int, _Facts]) -> None:
    """Move the facts of each node of *node* into *facts*, by the id of the node."""
    if isinstance(node, dict):
        found = _Facts.taken_from(node)
        if found is not None:
            facts[id(node)] = found
        for key, value in node.items():
            if KEYWORDS.get(key) not in (Keyword.ANNOTATION, Keyword.VALUE_RULE):
                _take_facts(value, facts)
    elif isinstance(node, list):
        for value in node:
            _take_facts(value, facts)


def _holds_object_itself(node: JsonObject) -> bool:
    """Whether *node* accepts an object through its own keywords.

    A node with `$ref`, `anyOf` or `oneOf` passes the question to its targets.
    """
    if {"$ref", "anyOf", "oneOf"} & node.keys():
        return False
    kind = node.get("type")
    if kind is not None:
        return kind == "object" or (isinstance(kind, list) and "object" in kind)
    if "const" in node:
        return isinstance(node["const"], dict)
    if "enum" in node:
        return any(isinstance(v, dict) for v in cast("list[object]", node["enum"]))
    return True


@dataclass
class _Judge:
    """The walk of one schema, from the root through each `$ref`."""

    name: str
    root: JsonObject
    facts: dict[int, _Facts]
    seen: set[str]

    def problem(self, where: str, reason: str, fix: str) -> SchemaProblem:
        return SchemaProblem(f"{self.name}{where} {reason}", fix)

    def resolve(self, node: JsonObject) -> tuple[str | None, JsonObject]:
        """Follow a `$ref` of pydantic, which names `#/$defs/<name>` of the root."""
        ref = node.get("$ref")
        if not isinstance(ref, str):
            return None, node
        name = ref.removeprefix("#/$defs/")
        return name, cast("JsonObject", cast("JsonObject", self.root["$defs"])[name])

    def takes_object(self, node: JsonObject) -> bool:
        _, node = self.resolve(node)
        members = node.get("anyOf", node.get("oneOf"))
        if isinstance(members, list):
            return any(self.takes_object(cast("JsonObject", m)) for m in members)
        return _holds_object_itself(node)

    def visit(
        self, node: JsonObject, where: str, *, strings_only: bool
    ) -> Iterator[SchemaProblem]:
        for word in node:
            if word not in KEYWORDS:
                yield self.problem(
                    where,
                    f"has the JSON Schema keyword `{word}`, which the contract "
                    f"cannot judge",
                    _KEYWORD_FIXES.get(word, "Remove the custom schema"),
                )
                return
        if not strings_only:
            yield from self.check_object(node, where)
        yield from self.check_union(node, where)
        for word, value in node.items():
            yield from self.visit_value(word, value, where, strings_only=strings_only)

    def visit_value(
        self, word: str, value: JsonValue, where: str, *, strings_only: bool
    ) -> Iterator[SchemaProblem]:
        kind = KEYWORDS[word]
        if kind is Keyword.ONE_SCHEMA and isinstance(value, dict):
            step = {"items": "[]", "additionalProperties": ".*"}.get(word, "")
            names = strings_only or word == "propertyNames"
            yield from self.visit(value, where + step, strings_only=names)
        elif kind is Keyword.SCHEMA_LIST and isinstance(value, list):
            for index, member in enumerate(cast("list[JsonObject]", value)):
                step = f"[{index}]" if word == "prefixItems" else ""
                yield from self.visit(member, where + step, strings_only=strings_only)
        elif kind is Keyword.SCHEMA_MAP and isinstance(value, dict):
            for key, sub in cast("dict[str, JsonObject]", value).items():
                yield from self.visit(sub, f"{where}.{key}", strings_only=strings_only)
        elif kind is Keyword.REFERENCE:
            name, target = self.resolve({word: value})
            if name is not None and name not in self.seen:
                self.seen.add(name)
                yield from self.visit(target, where, strings_only=strings_only)

    def check_object(self, node: JsonObject, where: str) -> Iterator[SchemaProblem]:
        if not _holds_object_itself(node):
            return
        facts = self.facts.get(id(node))
        if facts is None:
            yield self.problem(
                where,
                "can hold an object, but has a schema that no class, dict type or "
                "`Any` made, for example a schema written by hand. The contract "
                "cannot check that the model reads each key of it",
                "Remove the custom schema",
            )
            return
        if facts.problem is not None:
            reason, fix = facts.problem
            if facts.made_by == "class":
                yield SchemaProblem(reason, fix)
            else:
                yield self.problem(where, reason, fix)
            return
        extra = _extra_state(node.get("additionalProperties"))
        match facts.made_by:
            case "class":
                keys = tuple(sorted(cast("JsonObject", node.get("properties", {}))))
                changed = keys != facts.keys or extra != facts.extra
            case "dict":
                changed = "properties" in node or extra != facts.extra
            case _:
                changed = bool(node.keys() - _ANNOTATIONS)
        if changed:
            yield self.problem(
                where,
                "has a schema that was changed after pydantic made it, so the "
                "contract cannot check that the model reads each key of it",
                "Remove the change of `properties` or `additionalProperties`",
            )

    def check_union(self, node: JsonObject, where: str) -> Iterator[SchemaProblem]:
        for word in ("anyOf", "oneOf"):
            members = node.get(word)
            if not isinstance(members, list):
                continue
            objects = [m for m in members if self.takes_object(cast("JsonObject", m))]
            facts = self.facts.get(id(node))
            tagged = word == "oneOf" and facts == _Facts("tagged union")
            if len(objects) > 1 and not tagged:
                yield self.problem(
                    where,
                    f"is a union of {len(objects)} object shapes with no "
                    f"discriminator, so a key of the input can be lost",
                    "Give the union a discriminator, or use one shape",
                )


def first_problem(name: str, schema: JsonObject) -> SchemaProblem | None:
    """The first rule that a node of *schema* breaks, if any. *name* is the model.

    *schema* is the output of `InputSchemaGenerator`. This call removes the facts
    from it, so the schema can go on the wire.
    """
    facts: dict[int, _Facts] = {}
    _take_facts(schema, facts)
    walk = _Judge(name, schema, facts, set()).visit(schema, "", strings_only=False)
    return next(walk, None)
