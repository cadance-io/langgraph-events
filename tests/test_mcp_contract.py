"""Tests for the wire contracts of `langgraph_events.mcp`."""

import datetime  # noqa: TC003 - pydantic reads it at runtime
import enum
import json
import subprocess
import sys
import typing
import uuid
from collections.abc import Callable  # noqa: TC003 - pydantic reads it at runtime
from dataclasses import InitVar, dataclass, field
from typing import TYPE_CHECKING, Annotated, Any, Literal, TypedDict

import pytest
import typing_extensions
from langchain_core.messages import HumanMessage
from pydantic import (
    AliasChoices,
    AliasPath,
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    GetJsonSchemaHandler,
    Json,
    RootModel,
    StringConstraints,
    Tag,
    WithJsonSchema,
    computed_field,
    create_model,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)
from pydantic_core import PydanticSerializationError

from langgraph_events import IntegrationEvent, Interrupted, RunPaused
from langgraph_events.mcp import (
    Answer,
    ContractError,
    Entry,
    HostAdvice,
    InvalidArgumentsError,
    View,
)

if TYPE_CHECKING:
    from pydantic.json_schema import JsonSchemaValue
    from pydantic_core import CoreSchema


class StartReview(IntegrationEvent):
    title: str
    priority: Literal["low", "high"] = "low"


class ApprovalRequested(Interrupted):
    draft: str = ""


class UrgentApprovalRequested(ApprovalRequested):
    pass


class EditRequested(Interrupted):
    draft: str = ""


class ApprovalSubmitted(IntegrationEvent):
    approved: bool


class DraftWritten(IntegrationEvent):
    title: str
    reviewers: tuple[str, ...] = ()


class FinalDraftWritten(DraftWritten):
    pass


@dataclass(frozen=True)
class Section:
    heading: str


class OutlineSubmitted(IntegrationEvent):
    sections: tuple[Section, ...]


class NoteAdded(IntegrationEvent):
    note: HumanMessage


class TrimmedNote(BaseModel):
    text: str = ""

    @model_validator(mode="before")
    @classmethod
    def keep_text(cls, data: dict[str, object]) -> dict[str, object]:
        return {"text": data.get("text", "")}


class NoteFiled(IntegrationEvent):
    note: TrimmedNote


class ReviewRequest(BaseModel):
    text: str


class InputAlias(BaseModel):
    x: int = Field(validation_alias="in_name", serialization_alias="out_name")


class Ser(BaseModel):
    when: dict[str, int]

    @field_serializer("when")
    def wrap(self, when: dict[str, int]) -> dict[str, dict[str, int]]:
        return {"wrapped": when}


class Computed(BaseModel):
    a: int = 0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def double(self) -> int:
        return self.a * 2


class Verdict(BaseModel):
    verdict: Literal["accept", "reject"]


@dataclass(frozen=True)
class DraftCard:
    summary: str


class StampedCard(BaseModel):
    summary: str

    @field_serializer("summary")
    def shout(self, summary: str) -> str:
        return summary.upper()


def _draft(model: object) -> DraftWritten:
    return DraftWritten(title=type(model).__name__)


def _same_event(event: RunPaused) -> RunPaused:
    return event


class Clock:
    pass


class ScheduledReview(IntegrationEvent):
    clock: Clock | None = None


class LooseReview(IntegrationEvent):
    blob: Any = None


class HookedReview(IntegrationEvent):
    hook: Callable[[int], int] | None = None


class ClockHolder(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    clock: Clock


class ClockCard(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    clock: Clock

    @field_serializer("clock")
    def show(self, clock: Clock) -> str:
        return type(clock).__name__


class Summary(BaseModel):
    text: str

    @model_serializer
    def flat(self) -> str:
        return self.text


class LooseCard(BaseModel):
    count: int

    @field_serializer("count")
    def spell(self, count: int):  # type: ignore[no-untyped-def]
        return str(count)


@dataclass(frozen=True)
class Pending:
    later: Undefined  # type: ignore[name-defined]  # noqa: F821


@dataclass(frozen=True)
class Box:
    a: int


class Tally(IntegrationEvent):
    labels: dict[str, Section] = field(default_factory=dict)
    seats: frozenset[int] = frozenset()


class Bounded(IntegrationEvent):
    n: int = 0

    def __post_init__(self) -> None:
        if self.n < 0:
            raise ValueError("n must not be negative")
        if self.n > 9:
            raise TypeError("n is too large")


class Brief(BaseModel):
    a: int


class LongBrief(BaseModel):
    a: int
    b: int = 0


class Labels(TypedDict):
    a: int


class TwoModels(BaseModel):
    v: Brief | LongBrief


class ModelOrDict(BaseModel):
    v: Brief | dict[str, int]


class DictOrModel(BaseModel):
    v: dict[str, int] | Brief


class TwoDicts(BaseModel):
    v: dict[str, int] | dict[str, str]


class TypedDictOrModel(BaseModel):
    v: Labels | Brief


class BoxOrDict(IntegrationEvent):
    v: Box | dict[str, int] = field(default_factory=dict)


class TwoModelsInList(BaseModel):
    v: list[Brief | LongBrief]


class TwoModelsInDictValue(BaseModel):
    v: dict[str, Brief | LongBrief]


class TwoModelsInNestedModel(BaseModel):
    h: TwoModels


class Ask(BaseModel):
    kind: Literal["ask"]
    text: str


class Tell(BaseModel):
    kind: Literal["tell"]
    text: str


class AskOrTell(BaseModel):
    v: Ask | Tell


class TaggedAskOrTell(BaseModel):
    v: Ask | Tell = Field(discriminator="kind")


class AliasedAsk(BaseModel):
    kind_: Literal["ask"] = Field(alias="kind")
    text: str


class AliasedTell(BaseModel):
    kind_: Literal["tell"] = Field(alias="kind")
    text: str


class TaggedByAlias(BaseModel):
    v: AliasedAsk | AliasedTell = Field(discriminator="kind_")


class OptionalBrief(BaseModel):
    v: Brief | None = None


class IntOrStr(BaseModel):
    v: int | str


class ListOrBrief(BaseModel):
    v: list[int] | Brief


class BriefOrAny(BaseModel):
    v: Brief | Any


class TwoListsOfModels(BaseModel):
    v: list[Brief] | list[LongBrief]


class TwoListsOfScalars(BaseModel):
    v: list[int] | list[str]


class TwoTuples(BaseModel):
    v: tuple[Brief, int] | tuple[dict[str, int], int]


class RootBrief(RootModel[Brief]):
    pass


class RootModelOrDict(BaseModel):
    v: RootBrief | dict[str, int]


class BriefOrStr(BaseModel):
    v: Brief | str


class BriefsOrNone(BaseModel):
    v: list[Brief] | None = None


class AnyOrInt(BaseModel):
    v: Any | int


def _shape_of(value: object) -> str:
    return "long" if isinstance(value, dict) and "b" in value else "brief"


class PickedByFunction(BaseModel):
    v: Annotated[
        Annotated[Brief, Tag("brief")] | Annotated[LongBrief, Tag("long")],
        Discriminator(_shape_of),
    ]


class Counted(BaseModel):
    count: int


class LooseList(BaseModel):
    items: list[Any]


class JsonBrief(BaseModel):
    v: Json[Brief]


class PatternKeys(BaseModel):
    v: dict[Annotated[str, StringConstraints(pattern="^k")], int]


class NegatedCount(BaseModel):
    v: Annotated[int, WithJsonSchema({"type": "integer", "not": {"const": 0}})]


class BareObject(BaseModel):
    v: Annotated[Brief, WithJsonSchema({"type": "object"})]


class HandWrittenObject(BaseModel):
    v: Annotated[
        Brief,
        WithJsonSchema(
            {
                "type": "object",
                "properties": {"a": {"type": "integer"}, "z": {"type": "integer"}},
                "additionalProperties": False,
            }
        ),
    ]


class OnlyDescribed(BaseModel):
    v: Annotated[Brief, WithJsonSchema({"description": "a brief"})]


class ExtraKeyInSchema(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={"properties": {"a": {"type": "integer"}}}
    )


class AliasOnlyByName(BaseModel):
    model_config = ConfigDict(validate_by_alias=False, validate_by_name=True)
    a: int = Field(0, alias="A")


@dataclass
class Stamped:
    a: int
    stamp: int = field(default=0, init=False)


class OpenDict(BaseModel):
    v: dict[str, int] = Field(json_schema_extra={"additionalProperties": True})


class Inner(BaseModel):
    a: int

    @classmethod
    def __get_pydantic_json_schema__(
        cls, core_schema: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        found = handler.resolve_ref_schema(handler(core_schema))
        found["properties"]["z"] = {"type": "integer"}
        return found


class HoldsInner(BaseModel):
    v: Inner


class OpenSchema(BaseModel):
    model_config = ConfigDict(json_schema_extra={"additionalProperties": True})
    a: int


class PathAlias(BaseModel):
    a: str = Field(validation_alias=AliasPath("x", "y"))


class ChoiceAlias(BaseModel):
    a: int = Field(validation_alias=AliasChoices("p", "q"))


class Shade(enum.Enum):
    LIGHT = "light"
    DARK = "dark"


class ById(BaseModel):
    v: dict[uuid.UUID, int]


class ByRank(BaseModel):
    v: dict[int, int]


class ByWeight(BaseModel):
    v: dict[float, int]


class ByLowerName(BaseModel):
    v: dict[Annotated[str, StringConstraints(to_lower=True)], int]


class LowerConfig(BaseModel):
    model_config = ConfigDict(str_to_lower=True)
    v: dict[str, int]


type Counts = dict[str, int]


class LowerConfigThroughAlias(BaseModel):
    model_config = ConfigDict(str_to_lower=True)
    v: Counts
    w: Counts


class ByName(BaseModel):
    v: dict[str, int]


class ByTag(BaseModel):
    v: dict[Literal["a", "b"], int]


class ByShade(BaseModel):
    v: dict[Shade, int]


class Color(enum.Enum):
    RED = "red"

    @classmethod
    def _missing_(cls, value: object) -> Color | None:
        return cls.RED if isinstance(value, str) and value.lower() == "red" else None


class ByColor(BaseModel):
    v: dict[Color, int]


class ByDay(BaseModel):
    v: dict[datetime.date, int]


class ByBytes(BaseModel):
    v: dict[bytes, int]


class ByIdOnWire(BaseModel):
    v: dict[str, int]

    @field_validator("v")
    @classmethod
    def one_spelling_per_key(cls, value: dict[str, int]) -> dict[str, int]:
        for key in value:
            if str(uuid.UUID(key)) != key:
                raise ValueError("each key must be a UUID in lower case")
        return value


class LowerName(BaseModel):
    model_config = ConfigDict(str_to_lower=True)
    name: str


class LowerNameAndCounts(BaseModel):
    who: LowerName
    v: dict[str, int]


class LowerFieldAndCounts(BaseModel):
    name: Annotated[str, StringConstraints(to_lower=True)]
    v: dict[str, int]


class AliasByAliasAndName(BaseModel):
    model_config = ConfigDict(validate_by_name=True)
    a: int = Field(0, alias="A")


@dataclass
class Sealed:
    a: int
    secret: InitVar[str] = ""


class SealedOnWire(BaseModel):
    a: int
    secret: str = ""


class StampedOnWire(BaseModel):
    a: int


class PlainJson(BaseModel):
    v: Json


class KeywordNames(BaseModel):
    type: dict[str, int]
    description: Any = None
    default: Ask | Tell = Field(discriminator="kind")


class OneTag(BaseModel):
    v: Literal["ask"]


class TenTags(BaseModel):
    v: Literal["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"]


class ExtensionsLabels(typing_extensions.TypedDict):
    a: int


class TypingLabels(typing.TypedDict):
    a: int


def _schema_of_def(schema: dict[str, Any], name: str) -> dict[str, Any]:
    definitions = schema["$defs"]
    assert isinstance(definitions, dict)
    found = definitions[name]
    assert isinstance(found, dict)
    return found


def describe_entry():
    def describe_of():
        def describe_schema():
            def it_derives_an_object_schema():
                schema = Entry.of(StartReview).schema()

                assert schema["type"] == "object"
                assert schema["required"] == ["title"]
                assert set(schema["properties"]) == {"title", "priority"}

            def it_sets_additional_properties_false_on_a_dataclass():
                schema = Entry.of(StartReview).schema()

                assert schema["additionalProperties"] is False

        def when_a_field_is_a_nested_dataclass():
            def it_sets_additional_properties_false_on_the_nested_object():
                schema = Entry.of(OutlineSubmitted).schema()

                section = _schema_of_def(schema, "Section")
                assert section["additionalProperties"] is False

        def when_a_field_is_a_model_that_allows_extra_keys():
            def it_keeps_additional_properties_true():
                schema = Entry.of(NoteAdded).schema()

                message = _schema_of_def(schema, "HumanMessage")
                assert message["additionalProperties"] is True

        def when_a_field_is_an_arbitrary_class():
            def it_raises_contract_error_that_names_the_field():
                with pytest.raises(ContractError, match=r"ScheduledReview\.clock"):
                    Entry.of(ScheduledReview)

        def when_a_field_is_any():
            def it_keeps_each_key_of_the_value():
                event = Entry.of(LooseReview).parse({"blob": {"k": {"deep": 1}}})

                assert event == LooseReview(blob={"k": {"deep": 1}})

        def when_a_field_is_a_list_of_any():
            def it_keeps_each_item():
                entry = Entry(LooseList, lambda m: DraftWritten(title=str(m.items)))

                event = entry.parse({"items": [{"k": 1}, 2]})

                assert event == DraftWritten(title="[{'k': 1}, 2]")

        def when_a_field_is_a_callable():
            def it_raises_contract_error_that_names_the_field():
                with pytest.raises(ContractError, match=r"HookedReview\.hook"):
                    Entry.of(HookedReview)

        def when_the_class_is_abstract():
            def it_raises_contract_error():
                with pytest.raises(ContractError, match=r"RunPaused is abstract"):
                    Entry.of(RunPaused)

        def when_the_class_is_not_an_event():
            def it_raises_contract_error():
                with pytest.raises(ContractError, match=r"Section is not an Event"):
                    Entry.of(Section)  # type: ignore[type-var]

    def describe_schema():
        def when_the_caller_changes_the_returned_schema():
            def it_keeps_the_schema_of_the_contract():
                entry = Entry.of(StartReview)

                entry.schema()["properties"].clear()

                assert set(entry.schema()["properties"]) == {"title", "priority"}

    def describe_parse():
        def when_the_arguments_fit():
            def it_builds_the_event():
                event = Entry.of(StartReview).parse({"title": "Q3 plan"})

                assert event == StartReview(title="Q3 plan", priority="low")

        def when_a_bool_field_gets_the_string_yes():
            def it_raises_invalid_arguments_error():
                with pytest.raises(InvalidArgumentsError, match=r"\$\.approved"):
                    Entry.of(ApprovalSubmitted).parse({"approved": "yes"})

        def when_an_int_field_gets_a_string():
            def it_raises_invalid_arguments_error():
                entry = Entry(Counted, lambda m: DraftWritten(title=str(m.count)))

                with pytest.raises(InvalidArgumentsError, match=r"\$\.count"):
                    entry.parse({"count": "3"})

        def when_an_int_field_gets_a_float_that_has_no_fraction():
            def it_raises_invalid_arguments_error_that_quotes_pydantic():
                entry = Entry(Counted, lambda m: DraftWritten(title=str(m.count)))

                with pytest.raises(InvalidArgumentsError) as caught:
                    entry.parse({"count": 3.0})

                assert caught.value.errors == (
                    "$.count: Input should be a valid integer",
                )

        def when_a_tuple_field_gets_a_list():
            def it_builds_the_event():
                event = Entry.of(DraftWritten).parse(
                    {"title": "Q3 plan", "reviewers": ["ana", "bo"]}
                )

                assert event == DraftWritten(title="Q3 plan", reviewers=("ana", "bo"))

        def when_a_key_is_unknown():
            def when_it_is_at_the_top_level():
                def it_raises_invalid_arguments_error_that_names_the_path():
                    with pytest.raises(InvalidArgumentsError) as caught:
                        Entry.of(StartReview).parse({"title": "Q3", "owner": "ana"})

                    assert [line.split(":")[0] for line in caught.value.errors] == [
                        "$.owner"
                    ]

            def when_it_is_in_a_nested_dataclass():
                def it_raises_invalid_arguments_error_that_names_the_path():
                    with pytest.raises(InvalidArgumentsError) as caught:
                        Entry.of(OutlineSubmitted).parse(
                            {"sections": [{"heading": "Intro", "level": 2}]}
                        )

                    assert [line.split(":")[0] for line in caught.value.errors] == [
                        "$.sections[0].level"
                    ]

            def when_it_is_in_a_model_that_has_a_before_validator():
                def it_raises_invalid_arguments_error():
                    with pytest.raises(InvalidArgumentsError) as caught:
                        Entry.of(NoteFiled).parse(
                            {"note": {"text": "ok", "mood": "glad"}}
                        )

                    assert caught.value.errors == (
                        "$.note.mood: the schema names no such key",
                    )

            def when_it_is_in_a_list_item():
                def it_raises_invalid_arguments_error_that_names_the_path():
                    with pytest.raises(InvalidArgumentsError) as caught:
                        Entry.of(OutlineSubmitted).parse(
                            {
                                "sections": [
                                    {"heading": "Intro"},
                                    {"heading": "B", "x": 1},
                                ]
                            }
                        )

                    assert caught.value.errors == (
                        "$.sections[1].x: the schema names no such key",
                    )

            def when_it_is_in_a_dict_value():
                def it_raises_invalid_arguments_error_that_names_the_path():
                    with pytest.raises(InvalidArgumentsError) as caught:
                        Entry.of(Tally).parse(
                            {"labels": {"intro": {"heading": "I", "level": 2}}}
                        )

                    assert caught.value.errors == (
                        "$.labels.intro.level: the schema names no such key",
                    )

            def when_it_is_a_computed_field():
                def it_raises_invalid_arguments_error():
                    with pytest.raises(InvalidArgumentsError) as caught:
                        Entry(Computed, _draft).parse({"a": 2, "double": 4})

                    assert caught.value.errors == (
                        "$.double: the schema names no such key",
                    )

            def when_a_value_also_has_the_wrong_type():
                def it_gives_one_line_per_problem():
                    with pytest.raises(InvalidArgumentsError) as caught:
                        Entry.of(StartReview).parse({"title": 1, "a": 1, "b": 2})

                    assert sorted(caught.value.errors) == [
                        "$.a: the schema names no such key",
                        "$.b: the schema names no such key",
                        "$.title: the schema expects a string",
                    ]

            def when_it_is_at_the_top_level_of_a_pydantic_model():
                def it_raises_invalid_arguments_error_that_names_the_path():
                    with pytest.raises(InvalidArgumentsError) as caught:
                        Entry(Brief, _draft).parse({"a": 1, "z": 2})

                    assert caught.value.errors == ("$.z: the schema names no such key",)

        def when_the_schema_and_a_validator_both_refuse():
            def it_gives_only_the_lines_of_the_schema():
                with pytest.raises(InvalidArgumentsError) as caught:
                    Entry.of(Bounded).parse({"n": -1, "zz": 1})

                assert caught.value.errors == ("$.zz: the schema names no such key",)

            def when_it_is_in_a_model_that_allows_extra_keys():
                def it_builds_the_event():
                    event = Entry.of(NoteAdded).parse(
                        {"note": {"content": "hi", "type": "human", "mood": "glad"}}
                    )

                    assert isinstance(event, NoteAdded)
                    assert event.note.content == "hi"

        def when_a_value_breaks_a_schema_rule_that_pydantic_does_not_check():
            def it_raises_invalid_arguments_error_that_names_the_rule():
                with pytest.raises(InvalidArgumentsError) as caught:
                    Entry.of(Tally).parse({"seats": [1, 1]})

                assert caught.value.errors == (
                    "$.seats: the value does not fit `uniqueItems` of the schema",
                )

        def when_the_constructor_raises_value_error():
            def it_raises_invalid_arguments_error():
                with pytest.raises(
                    InvalidArgumentsError, match=r"must not be negative"
                ):
                    Entry.of(Bounded).parse({"n": -1})

        def when_the_constructor_raises_type_error():
            def it_raises_the_type_error_as_is():
                with pytest.raises(TypeError, match=r"n is too large"):
                    Entry.of(Bounded).parse({"n": 10})

        def when_build_raises_value_error():
            def it_raises_the_value_error_as_is():
                def build(m: ReviewRequest) -> DraftWritten:
                    raise ValueError("no such review")

                with pytest.raises(ValueError, match=r"^no such review$"):
                    Entry(ReviewRequest, build).parse({"text": "Q3"})

        def when_build_returns_no_event():
            def it_raises_type_error_that_names_the_contract():
                entry = Entry(ReviewRequest, lambda m: m.text)  # type: ignore[arg-type,return-value]

                with pytest.raises(
                    TypeError, match=r"build of Entry\(ReviewRequest\) returned str"
                ):
                    entry.parse({"text": "Q3"})

        def when_a_key_is_missing():
            def it_raises_invalid_arguments_error():
                with pytest.raises(InvalidArgumentsError, match=r"\$\.title"):
                    Entry.of(StartReview).parse({"priority": "high"})

        def when_a_value_is_not_in_the_enum_of_the_schema():
            def it_names_the_values_that_the_schema_expects():
                with pytest.raises(InvalidArgumentsError) as caught:
                    Entry.of(StartReview).parse({"title": "Q3", "priority": "top"})

                assert caught.value.errors == (
                    "$.priority: the schema expects one of 'low', 'high'",
                )

            def when_the_enum_has_more_than_eight_values():
                def it_names_the_first_eight_and_counts_the_rest():
                    with pytest.raises(InvalidArgumentsError) as caught:
                        Entry(TenTags, _draft).parse({"v": "z"})

                    assert caught.value.errors == (
                        "$.v: the schema expects one of 'a', 'b', 'c', 'd', 'e', "
                        "'f', 'g', 'h', and 2 more",
                    )

        def when_a_value_is_not_the_const_of_the_schema():
            def it_names_the_value_that_the_schema_expects():
                with pytest.raises(InvalidArgumentsError) as caught:
                    Entry(OneTag, _draft).parse({"v": "tell"})

                assert caught.value.errors == ("$.v: the schema expects 'ask'",)

        def when_a_dict_key_does_not_fit_the_schema():
            def it_puts_the_key_into_the_path():
                with pytest.raises(InvalidArgumentsError) as caught:
                    Entry(ByTag, _draft).parse({"v": {"a": 1, "c": 2}})

                assert caught.value.errors == (
                    "$.v.c: the schema expects a key name that is one of 'a', 'b'",
                )

        def when_the_arguments_do_not_fit():
            def it_gives_one_line_per_error_that_holds_no_input_value():
                with pytest.raises(InvalidArgumentsError) as caught:
                    Entry.of(StartReview).parse(
                        {"title": 48151623, "priority": "secret-level"}
                    )

                errors = caught.value.errors
                assert [line.split(":")[0] for line in errors] == [
                    "$.title",
                    "$.priority",
                ]
                assert not [line for line in errors if "48151623" in line]
                assert not [line for line in errors if "secret-level" in line]

    def when_the_model_is_explicit():
        def when_the_model_is_a_pydantic_model():
            def it_passes_the_validated_model_to_build():
                entry = Entry(
                    ReviewRequest, lambda m: NoteAdded(note=HumanMessage(m.text))
                )

                event = entry.parse({"text": "Review the Q3 plan"})

                assert isinstance(event, NoteAdded)
                assert event.note.content == "Review the Q3 plan"

        def when_the_model_is_not_an_object():
            def it_raises_contract_error():
                with pytest.raises(ContractError, match=r"int has no JSON object"):
                    Entry(int, lambda n: DraftWritten(title=str(n)))

        def when_a_field_has_a_validation_alias():
            def it_parses_the_key_that_the_schema_names():
                entry = Entry(InputAlias, _draft)

                assert set(entry.schema()["properties"]) == {"in_name"}
                assert entry.parse({"in_name": 1}) == DraftWritten(title="InputAlias")

        def when_a_field_has_a_custom_serializer():
            def it_builds_the_contract():
                entry = Entry(Ser, _draft)

                assert entry.parse({"when": {"a": 1}}) == DraftWritten(title="Ser")

        def when_a_field_has_an_arbitrary_class_that_the_model_allows():
            def it_raises_contract_error_that_names_the_field():
                with pytest.raises(
                    ContractError, match=r"ClockHolder\.clock"
                ) as caught:
                    Entry(ClockHolder, _draft)

                assert "arbitrary_types_allowed" not in str(caught.value)

        def when_a_field_names_an_undefined_type():
            def it_raises_contract_error_that_names_the_field():
                with pytest.raises(
                    ContractError, match=r"Pending\.later .*not defined"
                ):
                    Entry(Pending, _draft)

        def when_the_model_is_an_abstract_event():
            def it_raises_contract_error():
                with pytest.raises(ContractError, match=r"RunPaused is abstract"):
                    Entry(RunPaused, _same_event)

        def when_the_model_has_a_computed_field():
            def it_builds_the_contract():
                entry = Entry(Computed, _draft)

                assert entry.parse({"a": 2}) == DraftWritten(title="Computed")


def describe_unions():
    def when_a_union_has_two_members_that_are_not_scalars():
        def without_a_discriminator():
            @pytest.mark.parametrize(
                ("model", "where"),
                [
                    pytest.param(TwoModels, "TwoModels.v ", id="two-pydantic-models"),
                    pytest.param(ModelOrDict, "ModelOrDict.v ", id="model-or-dict"),
                    pytest.param(DictOrModel, "DictOrModel.v ", id="dict-or-model"),
                    pytest.param(TwoDicts, "TwoDicts.v ", id="two-dicts"),
                    pytest.param(
                        TypedDictOrModel, "TypedDictOrModel.v ", id="typed-dict"
                    ),
                    pytest.param(BoxOrDict, "BoxOrDict.v ", id="dataclass-or-dict"),
                    pytest.param(AskOrTell, "AskOrTell.v ", id="tags-only"),
                    pytest.param(
                        TwoModelsInList, "TwoModelsInList.v[] ", id="list-item"
                    ),
                    pytest.param(
                        TwoModelsInDictValue,
                        "TwoModelsInDictValue.v.* ",
                        id="dict-value",
                    ),
                    pytest.param(
                        TwoModelsInNestedModel,
                        "TwoModelsInNestedModel.h.v ",
                        id="field-of-a-nested-model",
                    ),
                    pytest.param(BriefOrAny, "BriefOrAny.v ", id="model-or-any"),
                    pytest.param(
                        PickedByFunction,
                        "PickedByFunction.v ",
                        id="discriminator-function",
                    ),
                    pytest.param(ListOrBrief, "ListOrBrief.v ", id="list-or-model"),
                    pytest.param(
                        TwoListsOfModels, "TwoListsOfModels.v ", id="two-lists"
                    ),
                    pytest.param(
                        TwoListsOfScalars,
                        "TwoListsOfScalars.v ",
                        id="two-lists-of-scalars",
                    ),
                    pytest.param(TwoTuples, "TwoTuples.v ", id="two-tuples"),
                    pytest.param(
                        RootModelOrDict,
                        "RootModelOrDict.v ",
                        id="root-model-or-dict",
                    ),
                ],
            )
            def it_refuses_the_entry(model: type[Any], where: str):
                with pytest.raises(ContractError) as caught:
                    Entry(model, _draft)

                message = str(caught.value)
                assert message.startswith(where)
                assert "members that are not scalars" in message
                assert (
                    "Give the union a discriminator on a field, or use one shape"
                    in message
                )

            def it_refuses_the_answer():
                with pytest.raises(ContractError, match=r"TwoModels\.v "):
                    Answer(ApprovalRequested, TwoModels, lambda q, m: _draft(m))

        def with_a_discriminator():
            def it_builds_the_member_that_the_tag_names():
                entry = Entry(TaggedAskOrTell, lambda m: DraftWritten(title=m.v.kind))

                event = entry.parse({"v": {"kind": "tell", "text": "t"}})

                assert event == DraftWritten(title="tell")

            def when_the_tag_field_has_an_alias():
                def it_builds_the_member_that_the_tag_names():
                    entry = Entry(
                        TaggedByAlias, lambda m: DraftWritten(title=type(m.v).__name__)
                    )

                    event = entry.parse({"v": {"kind": "tell", "text": "t"}})

                    assert event == DraftWritten(title="AliasedTell")

            def when_the_member_gets_an_unknown_key():
                def it_names_the_path_in_the_member():
                    with pytest.raises(InvalidArgumentsError) as caught:
                        Entry(TaggedAskOrTell, _draft).parse(
                            {"v": {"kind": "ask", "text": "t", "z": 1}}
                        )

                    assert caught.value.errors == (
                        "$.v.z: the schema names no such key",
                    )

            def when_a_value_of_the_member_has_the_wrong_type():
                def it_names_the_path_in_the_member():
                    with pytest.raises(InvalidArgumentsError) as caught:
                        Entry(TaggedAskOrTell, _draft).parse(
                            {"v": {"kind": "ask", "text": 1}}
                        )

                    assert caught.value.errors == (
                        "$.v.text: the schema expects a string",
                    )

    def when_a_union_has_one_member_that_is_not_a_scalar():
        @pytest.mark.parametrize(
            "model",
            [
                pytest.param(OptionalBrief, id="model-or-none"),
                pytest.param(BriefOrStr, id="model-or-str"),
            ],
        )
        def it_refuses_an_unknown_key_of_that_member(model: type[Any]):
            with pytest.raises(InvalidArgumentsError) as caught:
                Entry(model, _draft).parse({"v": {"a": 1, "z": 1}})

            assert caught.value.errors == ("$.v.z: the schema names no such key",)

        def when_the_member_is_a_list_of_models():
            def it_refuses_an_unknown_key_of_an_item():
                with pytest.raises(InvalidArgumentsError) as caught:
                    Entry(BriefsOrNone, _draft).parse({"v": [{"a": 1, "z": 1}]})

                assert caught.value.errors == (
                    "$.v[0].z: the schema names no such key",
                )

            def when_an_item_has_the_wrong_type():
                def it_gives_one_line_that_names_the_expected_type():
                    with pytest.raises(InvalidArgumentsError) as caught:
                        Entry(BriefsOrNone, _draft).parse({"v": [{"a": 1}, "x"]})

                    assert caught.value.errors == (
                        "$.v[1]: the schema expects an object",
                    )

        def when_the_member_is_any():
            def it_keeps_each_key_of_the_value():
                entry = Entry(AnyOrInt, lambda m: DraftWritten(title=str(m.v)))

                event = entry.parse({"v": {"k": {"deep": 1}}})

                assert event == DraftWritten(title="{'k': {'deep': 1}}")

    def when_a_union_has_only_scalar_members():
        def it_builds_the_event():
            event = Entry(IntOrStr, _draft).parse({"v": "s"})

            assert event == DraftWritten(title="IntOrStr")


def _refusal(model: type[Any]) -> str:
    with pytest.raises(ContractError) as caught:
        Entry(model, _draft)
    return str(caught.value)


def describe_schema_rules():
    def when_a_schema_has_a_keyword_that_the_contract_cannot_judge():
        @pytest.mark.parametrize(
            ("model", "start"),
            [
                pytest.param(
                    JsonBrief,
                    "JsonBrief.v has the JSON Schema keyword `contentMediaType`",
                    id="json-string",
                ),
                pytest.param(
                    PatternKeys,
                    "PatternKeys.v has the JSON Schema keyword `patternProperties`",
                    id="pattern-key",
                ),
                pytest.param(
                    NegatedCount,
                    "NegatedCount.v has the JSON Schema keyword `not`",
                    id="unknown-keyword",
                ),
            ],
        )
        def it_refuses_the_contract(model: type[Any], start: str):
            assert _refusal(model).startswith(start)

        def when_it_comes_from_a_json_field_that_has_no_inner_type():
            def it_names_any_as_the_field_type():
                assert "or `Any` for `Json`, as the field type" in _refusal(PlainJson)

            def when_the_step_of_the_message_is_followed():
                def it_builds_the_contract():
                    entry = Entry(LooseReview, lambda e: e)

                    assert entry.parse({"blob": {"a": 1}}) == LooseReview(blob={"a": 1})

    def when_a_field_is_named_after_a_schema_keyword():
        def it_builds_the_member_that_the_tag_names():
            entry = Entry(KeywordNames, lambda m: DraftWritten(title=m.default.kind))

            event = entry.parse(
                {
                    "type": {"a": 1},
                    "description": [1],
                    "default": {"kind": "tell", "text": "t"},
                }
            )

            assert event == DraftWritten(title="tell")

        def it_refuses_an_unknown_key_in_the_value_of_that_field():
            with pytest.raises(InvalidArgumentsError) as caught:
                Entry(KeywordNames, _draft).parse(
                    {"type": {"a": 1}, "default": {"kind": "ask", "text": "t", "z": 1}}
                )

            assert caught.value.errors == ("$.default.z: the schema names no such key",)

    def when_a_class_is_named_after_a_schema_keyword():
        def it_builds_the_contract():
            named = create_model("title", v=(dict[str, int], ...))
            holder = create_model("Holder", h=(named, ...))

            entry = Entry(holder, lambda m: DraftWritten(title=str(m.h.v)))

            assert entry.parse({"h": {"v": {"a": 1}}}) == DraftWritten(title="{'a': 1}")

    def when_an_object_schema_is_written_by_hand():
        @pytest.mark.parametrize(
            "model",
            [
                pytest.param(BareObject, id="object-with-no-keys"),
                pytest.param(HandWrittenObject, id="object-with-own-keys"),
                pytest.param(OnlyDescribed, id="schema-with-no-type"),
            ],
        )
        def it_refuses_the_contract(model: type[Any]):
            message = _refusal(model)

            assert message.startswith(f"{model.__name__}.v can hold an object")
            assert "that no class, dict type or `Any` made" in message

    def when_a_class_schema_names_a_key_that_the_class_does_not_read():
        def it_refuses_the_contract():
            assert _refusal(ExtraKeyInSchema).startswith(
                "ExtraKeyInSchema names the key `a` in its schema, but the class "
                "does not read it"
            )

        def when_validate_by_alias_is_off():
            def it_refuses_the_contract_or_parses_the_key_of_the_schema():
                # pydantic 2.12 names the alias in the schema and reads the name.
                # pydantic 2.14 names the name.
                try:
                    entry = Entry(
                        AliasOnlyByName, lambda m: DraftWritten(title=str(m.a))
                    )
                except ContractError as caught:
                    assert str(caught).startswith(
                        "AliasOnlyByName.a has the alias `A` in its schema, but the "
                        "class reads the field by its name only"
                    )
                    assert "Remove `validate_by_alias=False`" in str(caught)
                    return
                (key,) = entry.schema()["properties"]

                assert entry.parse({key: 5}) == DraftWritten(title="5")

            def when_the_step_of_the_message_is_followed():
                def it_parses_the_alias():
                    entry = Entry(
                        AliasByAliasAndName, lambda m: DraftWritten(title=str(m.a))
                    )

                    assert entry.parse({"A": 5}) == DraftWritten(title="5")

    def when_a_dataclass_field_is_not_an_argument_of_init():
        def it_names_the_step_of_a_wire_model():
            message = _refusal(Stamped)

            assert message.startswith("Stamped.stamp is not an argument of `__init__`")
            assert "Pass Entry(<model>, <build>) with a model that holds only wire" in (
                message
            )
            assert "Leave `stamp` out of that model." in message

        def when_the_step_of_the_message_is_followed():
            def it_builds_the_event():
                entry = Entry(StampedOnWire, lambda m: _draft(Stamped(a=m.a)))

                assert entry.parse({"a": 1}) == DraftWritten(title="Stamped")

    def when_a_dataclass_field_is_init_only():
        def it_names_the_step_of_a_wire_model():
            message = _refusal(Sealed)

            assert message.startswith("Sealed.secret is an `InitVar`")
            assert "Pass Entry(<model>, <build>) with a model that holds only wire" in (
                message
            )
            assert "Make `secret` a plain field of that model" in message

        def when_the_step_of_the_message_is_followed():
            def it_passes_the_value_to_the_dataclass():
                seen: list[str] = []

                def build(m: SealedOnWire) -> DraftWritten:
                    Sealed(a=m.a, secret=m.secret)
                    seen.append(m.secret)
                    return DraftWritten(title="sealed")

                Entry(SealedOnWire, build).parse({"a": 1, "secret": "s"})

                assert seen == ["s"]

    def when_a_schema_is_changed_after_pydantic_made_it():
        @pytest.mark.parametrize(
            "model",
            [
                pytest.param(OpenDict, id="json-schema-extra-of-a-dict-field"),
                pytest.param(HoldsInner, id="custom-json-schema-method"),
            ],
        )
        def it_refuses_the_contract(model: type[Any]):
            assert _refusal(model).startswith(
                f"{model.__name__}.v has a schema that was changed after pydantic "
                f"made it"
            )

    def when_a_class_schema_allows_extra_keys():
        def when_the_class_ignores_extra_keys():
            def it_refuses_the_contract():
                assert _refusal(OpenSchema).startswith(
                    "OpenSchema allows extra keys in its schema, but the class "
                    "ignores extra keys"
                )

    def when_a_field_has_a_validation_alias_that_is_not_a_string():
        @pytest.mark.parametrize(
            "model",
            [
                pytest.param(PathAlias, id="alias-path"),
                pytest.param(ChoiceAlias, id="alias-choices"),
            ],
        )
        def it_refuses_the_contract(model: type[Any]):
            assert _refusal(model).startswith(
                f"{model.__name__}.a has a validation alias that is an `AliasPath` "
                f"or `AliasChoices`"
            )

    def when_a_dict_key_type_can_parse_two_keys_to_one():
        @pytest.mark.parametrize(
            ("model", "start"),
            [
                pytest.param(
                    ById,
                    "ById.v has a dict key of the type `uuid`. pydantic parses two "
                    "keys to one key, for example a lower-case and an upper-case "
                    "spelling of one UUID",
                    id="uuid",
                ),
                pytest.param(
                    ByRank,
                    "ByRank.v has a dict key of the type `int`. pydantic parses two "
                    'keys to one key, for example "1" and "01"',
                    id="int",
                ),
                pytest.param(
                    ByWeight,
                    "ByWeight.v has a dict key of the type `float`. pydantic parses "
                    'two keys to one key, for example "1" and "1.0"',
                    id="float",
                ),
                pytest.param(
                    ByDay,
                    "ByDay.v has a dict key of the type `date`. pydantic parses two "
                    'keys to one key, for example "2020-01-01" and "1577836800"',
                    id="date",
                ),
            ],
        )
        def it_refuses_the_contract_and_gives_an_example(model: type[Any], start: str):
            assert _refusal(model).startswith(start)

        def it_names_the_step_of_a_wire_model():
            assert (
                "Give that model `str` keys and a validator that accepts one "
                "spelling of each key, then convert the key in build."
            ) in _refusal(ById)

        def when_the_step_of_the_message_is_followed():
            def it_gives_build_the_keys_to_convert():
                key = "6f1c2b3a-0000-4000-8000-00000000000a"
                entry = Entry(
                    ByIdOnWire,
                    lambda m: DraftWritten(title=str([uuid.UUID(k).hex for k in m.v])),
                )

                event = entry.parse({"v": {key: 1}})

                assert event == DraftWritten(title=f"['{uuid.UUID(key).hex}']")

            def when_a_key_has_another_spelling():
                def it_raises_invalid_arguments_error_that_names_the_path():
                    entry = Entry(ByIdOnWire, _draft)

                    with pytest.raises(InvalidArgumentsError) as caught:
                        entry.parse({"v": {"6F1C2B3A-0000-4000-8000-00000000000A": 1}})

                    assert caught.value.errors == (
                        "$.v: Value error, each key must be a UUID in lower case",
                    )

    def when_a_str_transform_can_turn_two_dict_keys_into_one():
        def when_the_key_type_sets_it():
            def it_names_the_transform():
                message = _refusal(ByLowerName)

                assert message.startswith(
                    "ByLowerName.v has a dict key of the type `str` with `to_lower`"
                )
                assert "Remove `to_lower` from the key type" in message

        @pytest.mark.parametrize(
            "model",
            [
                pytest.param(LowerConfig, id="str-to-lower-in-config"),
                pytest.param(
                    LowerConfigThroughAlias, id="str-to-lower-in-config-alias"
                ),
            ],
        )
        def it_names_the_setting_and_the_class_that_sets_it(model: type[Any]):
            message = _refusal(model)

            assert message.startswith(f"{model.__name__}.v has a dict key of the type")
            assert (
                f"Remove `str_to_lower` from the config of {model.__name__}" in message
            )

        def when_another_class_sets_it():
            def it_names_that_class():
                assert "Remove `str_to_lower` from the config of LowerName" in (
                    _refusal(LowerNameAndCounts)
                )

            def when_the_step_of_the_message_is_followed():
                def it_keeps_each_key():
                    entry = Entry(
                        LowerFieldAndCounts,
                        lambda m: DraftWritten(title=f"{m.name} {sorted(m.v)}"),
                    )

                    event = entry.parse({"name": "Ana", "v": {"A": 1, "a": 2}})

                    assert event == DraftWritten(title="ana ['A', 'a']")

    def when_the_contract_cannot_judge_a_dict_key_type():
        def it_refuses_the_contract():
            assert _refusal(ByBytes).startswith(
                "ByBytes.v has a dict key of the type `bytes`, and the contract "
                "cannot judge that pydantic keeps two keys of this type apart"
            )

    def when_a_dict_key_type_keeps_each_key():
        @pytest.mark.parametrize(
            ("model", "key"),
            [
                pytest.param(ByName, "any name", id="str"),
                pytest.param(ByTag, "a", id="literal"),
                pytest.param(ByShade, "dark", id="string-enum"),
                pytest.param(ByColor, "red", id="enum-that-defines-missing"),
            ],
        )
        def it_builds_the_event(model: type[Any], key: str):
            entry = Entry(model, lambda m: DraftWritten(title=str(len(m.v))))

            assert entry.parse({"v": {key: 1}}) == DraftWritten(title="1")

        def when_the_key_is_another_spelling_of_an_enum_value():
            def it_raises_invalid_arguments_error_before_missing_runs():
                with pytest.raises(InvalidArgumentsError) as caught:
                    Entry(ByColor, _draft).parse({"v": {"red": 1, "RED": 2}})

                assert caught.value.errors == (
                    "$.v.RED: the schema expects a key name that is 'red'",
                )

    def describe_published_schema():
        def it_holds_only_the_keywords_of_json_schema():
            schema = Entry.of(OutlineSubmitted).schema()

            assert set(_schema_of_def(schema, "Section")) == {
                "additionalProperties",
                "properties",
                "required",
                "title",
                "type",
            }
            assert "x-" not in json.dumps(schema)


def describe_answer():
    def describe_of():
        def it_defaults_to_the_advice_ask_person():
            answer = Answer.of(ApprovalRequested, ApprovalSubmitted)

            assert answer.host_advice is HostAdvice.ASK_PERSON

        def it_gives_its_question_type_as_exact_class():
            answer = Answer.of(ApprovalRequested, ApprovalSubmitted)

            assert answer.exact_class is ApprovalRequested

        @pytest.mark.parametrize(
            ("question_type", "answer_type"),
            [
                pytest.param(StartReview, ApprovalSubmitted, id="not-an-interrupt"),
                pytest.param(Interrupted, ApprovalSubmitted, id="the-base-class"),
                pytest.param(ApprovalSubmitted, ApprovalRequested, id="swapped"),
            ],
        )
        def it_refuses_a_question_type_that_is_no_interrupt_subclass(
            question_type: type[Any], answer_type: type[Any]
        ):
            with pytest.raises(
                ContractError, match=r"must be a subclass of Interrupted"
            ):
                Answer.of(question_type, answer_type)

        def it_refuses_an_abstract_answer_class():
            with pytest.raises(ContractError, match=r"RunPaused is abstract"):
                Answer.of(ApprovalRequested, RunPaused)

    def describe_schema():
        def when_one_event_class_answers_two_interrupt_classes():
            def it_gives_each_its_own_schema():
                approval = Answer.of(ApprovalRequested, ApprovalSubmitted)
                edit = Answer(
                    EditRequested,
                    Verdict,
                    lambda q, m: ApprovalSubmitted(approved=m.verdict == "accept"),
                )

                assert set(approval.schema()["properties"]) == {"approved"}
                assert set(edit.schema()["properties"]) == {"verdict"}

    def describe_parse():
        def when_the_answer_fits():
            def it_passes_the_open_question_to_build():
                answer = Answer(
                    ApprovalRequested,
                    Verdict,
                    lambda q, m: DraftWritten(title=f"{q.draft}: {m.verdict}"),
                )

                event = answer.parse(
                    ApprovalRequested(draft="Q3 plan"), {"verdict": "accept"}
                )

                assert event == DraftWritten(title="Q3 plan: accept")

        def when_the_answer_does_not_fit():
            def it_raises_invalid_arguments_error():
                answer = Answer.of(ApprovalRequested, ApprovalSubmitted)

                with pytest.raises(InvalidArgumentsError, match=r"\$\.approved"):
                    answer.parse(ApprovalRequested(), {"approved": 1})

        def when_the_question_is_a_subclass_of_the_question_type():
            def it_raises_type_error():
                answer = Answer.of(ApprovalRequested, ApprovalSubmitted)

                with pytest.raises(
                    TypeError,
                    match=r"for ApprovalRequested, not for UrgentApprovalRequested",
                ):
                    answer.parse(UrgentApprovalRequested(), {"approved": True})

        def when_the_question_is_of_another_class():
            def it_raises_type_error_that_names_the_exact_class_rule():
                answer = Answer.of(ApprovalRequested, ApprovalSubmitted)

                with pytest.raises(TypeError, match=r"one exact class only"):
                    answer.parse(EditRequested(), {"approved": True})


def describe_view():
    def describe_of():
        def it_dumps_json_types():
            view = View.of(DraftWritten)

            data = view.dump(DraftWritten(title="Q3 plan", reviewers=("ana", "bo")))

            assert data == {"title": "Q3 plan", "reviewers": ["ana", "bo"]}

    def when_render_is_given():
        def it_dumps_the_rendered_model():
            view = View(DraftWritten, DraftCard, lambda e: DraftCard(summary=e.title))

            assert view.dump(DraftWritten(title="Q3 plan")) == {"summary": "Q3 plan"}

    def when_render_returns_no_instance_of_the_model():
        def it_raises_type_error_that_names_the_view():
            view = View(DraftWritten, DraftCard, lambda e: e)  # type: ignore[arg-type,return-value]

            with pytest.raises(
                TypeError,
                match=r"render of View\(DraftWritten\) returned DraftWritten, "
                r"not DraftCard",
            ):
                view.dump(DraftWritten(title="Q3 plan"))

    def when_the_model_has_no_isinstance_check():
        @pytest.mark.parametrize(
            ("model", "name"),
            [
                pytest.param(TypingLabels, "TypingLabels", id="typing-typed-dict"),
                pytest.param(
                    ExtensionsLabels, "ExtensionsLabels", id="extensions-typed-dict"
                ),
                pytest.param(list[int], "list", id="generic-alias"),
            ],
        )
        def it_raises_contract_error(model: type[Any], name: str):
            with pytest.raises(ContractError) as caught:
                View(DraftWritten, model, lambda e: model())

            assert str(caught.value).startswith(
                f"{name} has no isinstance check, so dump cannot check"
            )

    def when_the_event_is_a_subclass_of_the_event_type():
        def it_raises_type_error():
            view = View.of(DraftWritten)

            with pytest.raises(
                TypeError, match=r"for DraftWritten, not for FinalDraftWritten"
            ):
                view.dump(FinalDraftWritten(title="Q3 plan"))

    def when_the_event_is_of_another_class():
        def it_raises_type_error_that_names_the_exact_class_rule():
            view = View.of(DraftWritten)

            with pytest.raises(TypeError, match=r"one exact class only"):
                view.dump(StartReview(title="Q3 plan"))

    def when_the_event_type_is_abstract():
        def it_raises_contract_error():
            with pytest.raises(ContractError, match=r"RunPaused is abstract"):
                View.of(RunPaused)

    def when_the_event_type_is_not_an_event():
        def it_raises_contract_error():
            with pytest.raises(ContractError, match=r"Section is not an Event"):
                View.of(Section)  # type: ignore[type-var]

    def when_the_dump_of_the_model_is_not_an_object():
        def it_raises_contract_error():
            with pytest.raises(ContractError, match=r"Summary has no JSON object"):
                View(DraftWritten, Summary, lambda e: Summary(text=e.title))

    def when_a_serializer_has_no_return_type():
        def it_raises_contract_error_that_names_the_field():
            with pytest.raises(ContractError, match=r"LooseCard\.count has a custom"):
                View(DraftWritten, LooseCard, lambda e: LooseCard(count=1))

    def when_only_the_serializer_gives_a_field_a_json_type():
        def it_dumps_the_serialized_field():
            view = View(DraftWritten, ClockCard, lambda e: ClockCard(clock=Clock()))

            assert view.dump(DraftWritten(title="Q3 plan")) == {"clock": "Clock"}

    def when_a_field_is_any():
        def it_dumps_the_json_form_of_the_value():
            view = View.of(LooseReview)

            assert view.dump(LooseReview(blob={"k": {1}})) == {"blob": {"k": [1]}}

        def when_the_value_has_no_json_form():
            def it_raises_pydantic_serialization_error():
                view = View.of(LooseReview)

                with pytest.raises(PydanticSerializationError):
                    view.dump(LooseReview(blob=Clock()))

    def when_the_model_has_a_custom_serializer():
        def it_builds_the_view():
            view = View(
                DraftWritten, StampedCard, lambda e: StampedCard(summary=e.title)
            )

            assert view.dump(DraftWritten(title="Q3 plan")) == {"summary": "Q3 PLAN"}


def describe_import_guard():
    def when_jsonschema_is_missing():
        def it_names_the_install_command(monkeypatch: pytest.MonkeyPatch):
            monkeypatch.setitem(sys.modules, "jsonschema", None)
            monkeypatch.delitem(sys.modules, "langgraph_events.mcp")
            monkeypatch.delitem(sys.modules, "langgraph_events.mcp._contract")

            with pytest.raises(
                ModuleNotFoundError,
                match=r"pip install 'langgraph-events\[mcp\]'",
            ):
                import langgraph_events.mcp  # noqa: F401

        def it_still_imports_langgraph_events():
            code = (
                "import sys; sys.modules['jsonschema'] = None; "
                "import langgraph_events; "
                "print('langgraph_events.mcp' in sys.modules)"
            )
            result = subprocess.run(  # noqa: S603 - fixed argv, no shell
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                check=True,
            )

            assert result.stdout.strip() == "False"

    def when_a_dependency_of_jsonschema_is_missing():
        def it_raises_the_error_of_that_dependency():
            code = (
                "import sys; sys.modules['referencing'] = None; "
                "import langgraph_events.mcp"
            )
            result = subprocess.run(  # noqa: S603 - fixed argv, no shell
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                check=False,
            )

            assert "ModuleNotFoundError" in result.stderr
            assert "'referencing'" in result.stderr
            assert "pip install" not in result.stderr
