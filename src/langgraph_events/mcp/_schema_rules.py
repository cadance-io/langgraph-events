"""The rules of an input schema: each key that the schema accepts reaches the model.

`parse()` checks the arguments against the published schema, then pydantic builds
the model. A key that the schema accepts and the model does not read is lost with
no error. So a contract accepts an input schema only when these rules hold on each
node:

1. Each keyword of the node is in `KEYWORDS`.
2. A node that can hold an object was made by a class, a dict type or `Any`, and
   states its keys. `InputSchemaGenerator` checks the class or the dict type when
   it makes the node.
3. A union with two or more members that are not scalars has a discriminator.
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

_JSON_FIX = (
    "It comes from `Json` or `Json[X]`, and jsonschema does not check the decoded "
    "value. Use `X` for `Json[X]`, or `Any` for `Json`, as the field type"
)
_KEYWORD_FIXES = {
    "patternProperties": (
        "It comes from a dict key type with a pattern. Use `dict[str, X]`, and "
        "check the pattern of each key in a validator"
    ),
    "contentSchema": _JSON_FIX,
    "contentMediaType": _JSON_FIX,
}

_SCALAR_TYPES = frozenset({"null", "boolean", "number", "integer", "string"})

_STR_TRANSFORMS = ("to_lower", "to_upper", "strip_whitespace")
_CONFIG_STR_TRANSFORMS = ("str_to_lower", "str_to_upper", "str_strip_whitespace")

# Two input keys that strict pydantic parses to one key, for each core key type,
# measured on pydantic 2.12.0, 2.12.5 and 2.14.4.
_MERGED_KEYS = {
    "int": '"1" and "01"',
    "float": '"1" and "1.0"',
    "decimal": '"1" and "1.0"',
    "uuid": "a lower-case and an upper-case spelling of one UUID",
    "date": '"2020-01-01" and "1577836800"',
    "datetime": '"2020-01-01T00:00:00Z" and "2020-01-01T00:00:00+00:00"',
    "time": '"10:00" and "10:00:00"',
    "timedelta": '"PT1H" and "PT60M"',
    "bool": '"true" and "1"',
}
_KEY_TYPE_FIX = "Use `str`, a `Literal` or an enum as the key type"
_KEY_WIRE_FIX = (
    "Give that model `str` keys and a validator that accepts one spelling of each "
    "key, then convert the key in build"
)

# The key that holds the facts of a node in the output of `InputSchemaGenerator`.
# `first_problem` reads it and removes it.
_FACTS = "x-langgraph-events-facts"


@dataclass(frozen=True)
class _Facts:
    """What `InputSchemaGenerator` knows of a node that it made.

    `made_by` is "class", "dict", "any" or "tagged union". `keys` and `extra` hold
    the `properties` keys and the `additionalProperties` state that it checked.
    `problem` holds a rule that the node breaks.
    """

    made_by: str
    keys: tuple[str, ...] = ()
    extra: str = "none"
    problem: SchemaProblem | None = None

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
            None if problem is None else SchemaProblem(**problem),
        )


@dataclass(frozen=True)
class SchemaProblem:
    """A rule that a node breaks. `reason` starts with the field or the class.

    `fix` is a change of the model, if one exists. `wire_fix` is what a separate
    wire model must do, if the general advice of a wire model is not enough.
    """

    reason: str
    fix: str = ""
    wire_fix: str = ""


def _extra_state(value: object) -> str:
    if value is None or value is False:
        return "none"
    return "any" if value is True else "schema"


def _keys_read(
    name: str, field: Mapping[str, object], config: Mapping[str, object]
) -> set[str]:
    """The input keys that pydantic reads for one field of a class."""
    if field.get("init") is False or field.get("init_only"):
        return set()
    alias = field.get("validation_alias")
    if not isinstance(alias, str):
        return {name}
    keys = {alias} if config.get("validate_by_alias", True) else set()
    return keys | ({name} if config.get("validate_by_name", False) else set())


def _field_problem(
    where: str,
    field: Mapping[str, object],
    config: Mapping[str, object],
    properties: Mapping[str, object],
) -> SchemaProblem | None:
    """The rule that one field of a class breaks, if any. *where* is `Class.key`."""
    key = where.rpartition(".")[2]
    alias = field.get("validation_alias")
    if isinstance(alias, list):
        return SchemaProblem(
            f"{where} has a validation alias that is an `AliasPath` or "
            f"`AliasChoices`, and the schema can name one plain key only",
            "Give the field a string alias",
        )
    if field.get("init_only"):
        return SchemaProblem(
            f"{where} is an `InitVar`, so the class keeps no value of the key "
            f"`{key}`, and the contract cannot check that `__post_init__` reads it",
            wire_fix=(
                f"Make `{key}` a plain field of that model, and pass it to "
                f"{where.rpartition('.')[0]} in build"
            ),
        )
    if field.get("init") is False and key in properties:
        return SchemaProblem(
            f"{where} is not an argument of `__init__` (`init=False`), so the class "
            f"does not read the key `{key}` that its schema names, and its value is "
            f"lost",
            wire_fix=f"Leave `{key}` out of that model",
        )
    if (
        isinstance(alias, str)
        and alias in properties
        and not config.get("validate_by_alias", True)
    ):
        return SchemaProblem(
            f"{where} has the alias `{alias}` in its schema, but the class reads the "
            f"field by its name only, so the value of `{alias}` is lost",
            "Remove `validate_by_alias=False`",
        )
    return None


class InputSchemaGenerator(GenerateJsonSchema):
    """The generator of pydantic, with a check of each class and dict type.

    It writes the facts of each node that a class, a dict type, `Any` or a tagged
    union makes. A class node that states no `additionalProperties` gets `false`.
    """

    # A class of the schema that sets a `str` transform in its config, and the
    # setting. pydantic can apply it to a dict key of a definition that the class
    # uses.
    _config_transform: tuple[str, str] | None = None

    def generate(
        self, schema: CoreSchema, mode: JsonSchemaMode = "validation"
    ) -> JsonSchemaValue:
        self._config_transform = _str_transform_config(schema)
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
        properties = cast("JsonObject", node.get("properties", {}))
        for key, field in fields:
            problem = problem or _field_problem(
                f"{name}.{key}", field, config, properties
            )
            read |= _keys_read(key, field, config)
        for key in properties:
            if key not in read:
                problem = problem or SchemaProblem(
                    f"{name} names the key `{key}` in its schema, but the class does "
                    f"not read it, so its value is lost",
                    "Remove the key from the schema of the class",
                )
        extra = extra_behavior or config.get("extra_fields_behavior")
        if _extra_state(node.get("additionalProperties")) != "none" and (
            extra != "allow"
        ):
            problem = problem or SchemaProblem(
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
        problem = _key_problem(schema.get("keys_schema"), self._config_transform)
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


def _str_transform_config(core: object) -> tuple[str, str] | None:
    """The first class of *core* whose config sets `str_to_lower`, `str_to_upper`
    or `str_strip_whitespace`, and that setting."""
    found: Iterable[object] = ()
    if isinstance(core, dict):
        config = core.get("config")
        if isinstance(config, dict):
            for setting in _CONFIG_STR_TRANSFORMS:
                if config.get(setting):
                    return str(config.get("title", "a class of the model")), setting
        found = core.values()
    elif isinstance(core, list):
        found = core
    return next(filter(None, map(_str_transform_config, found)), None)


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


def _key_problem(
    keys: CoreSchema | None, config_transform: tuple[str, str] | None
) -> SchemaProblem | None:
    """The rule that the key type of a dict breaks, if any.

    The schema and strict pydantic accept a key of a `Literal` or an enum only when
    it is equal to a value of the type, so no two keys become one key.
    """
    if keys is None or keys["type"] in ("any", "literal", "enum"):
        return None
    kind = keys["type"]
    if kind == "str":
        transform = next((k for k in _STR_TRANSFORMS if keys.get(k)), None)
        if transform is not None:
            return SchemaProblem(
                f"has a dict key of the type `str` with `{transform}`, so two keys "
                f"can become one key, and a value is lost",
                f"Remove `{transform}` from the key type",
            )
        if config_transform is None:
            return None
        owner, setting = config_transform
        return SchemaProblem(
            f"has a dict key of the type `str`, and the setting `{setting}` of "
            f"{owner} can turn two keys into one key, so a value is lost",
            f"Remove `{setting}` from the config of {owner}, and set "
            f"`StringConstraints({setting.removeprefix('str_')}=True)` on each `str` "
            f"field that needs it",
        )
    if kind in _MERGED_KEYS:
        reason = (
            f"has a dict key of the type `{kind}`. pydantic parses two keys to one "
            f"key, for example {_MERGED_KEYS[kind]}, so a value is lost"
        )
    else:
        reason = (
            f"has a dict key of the type `{kind}`, and the contract cannot judge "
            f"that pydantic keeps two keys of this type apart"
        )
    return SchemaProblem(reason, _KEY_TYPE_FIX, _KEY_WIRE_FIX)


def _take_facts(node: JsonObject, facts: dict[int, _Facts]) -> None:
    """Move the facts of each schema in *node* into *facts*, by the id of the node.

    The walk goes into each schema that an applicator holds, and into each value of
    `properties` and `$defs` whatever its key.
    """
    found = _Facts.taken_from(cast("dict[str, object]", node))
    if found is not None:
        facts[id(node)] = found
    for word, value in node.items():
        kind = KEYWORDS.get(word)
        if kind is Keyword.ONE_SCHEMA and isinstance(value, dict):
            subs: Iterable[JsonValue] = (value,)
        elif kind is Keyword.SCHEMA_LIST and isinstance(value, list):
            subs = value
        elif kind in (Keyword.SCHEMA_MAP, Keyword.DEFINITIONS) and isinstance(
            value, dict
        ):
            subs = value.values()
        else:
            continue
        for sub in subs:
            if isinstance(sub, dict):
                _take_facts(sub, facts)


def resolve(node: JsonObject, root: JsonObject) -> tuple[str | None, JsonObject]:
    """Follow one `$ref` of *node*. Return the name of the definition, if any.

    pydantic writes each `$ref` as `#/$defs/<name>`, and puts each definition in
    the `$defs` of the root.
    """
    ref = node.get("$ref")
    if not isinstance(ref, str):
        return None, node
    name = ref.removeprefix("#/$defs/")
    return name, cast("JsonObject", cast("JsonObject", root["$defs"])[name])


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

    def problem(
        self, where: str, reason: str, fix: str, wire_fix: str = ""
    ) -> SchemaProblem:
        return SchemaProblem(f"{self.name}{where} {reason}", fix, wire_fix)

    def is_scalar(self, node: JsonObject, seen: frozenset[str] = frozenset()) -> bool:
        """Whether *node* can hold only null, a boolean, a number or a string.

        The check follows each `$ref` to its end. An array, an object, an empty
        schema and each other schema are not scalars.
        """
        name, target = resolve(node, self.root)
        if name is not None:
            return name not in seen and self.is_scalar(target, seen | {name})
        members = node.get("anyOf", node.get("oneOf"))
        if isinstance(members, list):
            return all(self.is_scalar(cast("JsonObject", m), seen) for m in members)
        kind = node.get("type")
        if kind is not None:
            kinds = kind if isinstance(kind, list) else [kind]
            return all(k in _SCALAR_TYPES for k in kinds)
        values = [node["const"]] if "const" in node else node.get("enum")
        return isinstance(values, list) and all(
            v is None or isinstance(v, bool | int | float | str) for v in values
        )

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
            name, target = resolve({word: value}, self.root)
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
            found = facts.problem
            if facts.made_by != "class":
                found = self.problem(where, found.reason, found.fix, found.wire_fix)
            yield found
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
            shapes = [m for m in members if not self.is_scalar(cast("JsonObject", m))]
            facts = self.facts.get(id(node))
            tagged = word == "oneOf" and facts == _Facts("tagged union")
            if len(shapes) > 1 and not tagged:
                yield self.problem(
                    where,
                    f"is a union of {len(shapes)} members that are not scalars, with "
                    f"no discriminator on a field, so pydantic can build a member "
                    f"that loses a key of the input",
                    "Give the union a discriminator on a field, or use one shape",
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
