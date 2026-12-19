"""Tests for the wire contracts of `langgraph_events.mcp`."""

import json
import subprocess
import sys
import typing
import uuid  # noqa: TC003 - pydantic reads it at runtime
from collections.abc import Callable  # noqa: TC003 - pydantic reads it at runtime
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

import pytest
import typing_extensions
from langchain_core.messages import HumanMessage
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    Json,
    WithJsonSchema,
    computed_field,
    create_model,
    field_serializer,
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


class BriefHolder(BaseModel):
    v: Brief


class NullableCount(BaseModel):
    v: int | None = None


class ModelOrDict(BaseModel):
    v: Brief | dict[str, int]


class Ask(BaseModel):
    kind: Literal["ask"]
    text: str


class Tell(BaseModel):
    kind: Literal["tell"]
    text: str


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


class Card(BaseModel):
    kind: Literal[1]
    number: str


class Cash(BaseModel):
    kind: Literal[2]
    amount: int


class TaggedByNumber(BaseModel):
    v: Card | Cash = Field(discriminator="kind")


class AskOrNote(BaseModel):
    kind: Literal["ask", "note"]
    text: str


class TaggedByEnum(BaseModel):
    v: AskOrNote | Tell = Field(discriminator="kind")


class OptionalBrief(BaseModel):
    v: Brief | None = None


class IntOrStr(BaseModel):
    v: int | str


class BriefOrStr(BaseModel):
    v: Brief | str


class BriefsOrNone(BaseModel):
    v: list[Brief] | None = None


class AnyOrInt(BaseModel):
    v: Any | int


class Counted(BaseModel):
    count: int


class LooseList(BaseModel):
    items: list[Any]


class JsonBrief(BaseModel):
    v: Json[Brief]


class BareObject(BaseModel):
    v: Annotated[Brief, WithJsonSchema({"type": "object"})]


class ById(BaseModel):
    v: dict[uuid.UUID, int]


class ByTag(BaseModel):
    v: dict[Literal["a", "b"], int]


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


class Tree(BaseModel):
    kids: list[Tree] = []


class Parcel[T](IntegrationEvent):
    item: str = ""


class PickRequested[T](Interrupted):
    hint: str = ""


class Person(BaseModel):
    first_name: str = Field(alias="firstName")


class Seats(BaseModel):
    n: int = Field(le=10)


class ShapeHolder(BaseModel):
    v: dict[str, Any] = Field(default={"type": "object", "properties": {}})


def _nested(depth: int) -> dict[str, Any]:
    tree: dict[str, Any] = {}
    for _ in range(depth):
        tree = {"kids": [tree]}
    return tree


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

        def when_the_class_is_parameterized():
            def it_raises_contract_error_that_names_the_class_itself():
                with pytest.raises(
                    ContractError, match=r"Pass Parcel, not Parcel\[int\]\.$"
                ):
                    Entry.of(Parcel[int])

    def when_build_is_not_callable():
        def it_raises_contract_error():
            with pytest.raises(ContractError, match=r"^build of Entry\("):
                Entry(Brief, None)  # type: ignore[arg-type]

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

            def when_it_is_in_a_nested_pydantic_model():
                def it_raises_invalid_arguments_error_that_names_the_path():
                    with pytest.raises(InvalidArgumentsError) as caught:
                        Entry(BriefHolder, _draft).parse({"v": {"a": 1, "z": 2}})

                    assert caught.value.errors == (
                        "$.v.z: the schema names no such key",
                    )

            def when_it_holds_a_control_character():
                def it_escapes_the_character_in_the_path():
                    with pytest.raises(InvalidArgumentsError) as caught:
                        Entry(Brief, _draft).parse({"a": 1, "x\ny": 2})

                    assert str(caught.value) == "$.x\\ny: the schema names no such key"

            def when_it_is_in_a_model_that_allows_extra_keys():
                def it_builds_the_event():
                    event = Entry.of(NoteAdded).parse(
                        {"note": {"content": "hi", "type": "human", "mood": "glad"}}
                    )

                    assert isinstance(event, NoteAdded)
                    assert event.note.content == "hi"

        def when_the_schema_and_a_validator_both_refuse():
            def it_gives_only_the_lines_of_the_schema():
                with pytest.raises(InvalidArgumentsError) as caught:
                    Entry.of(Bounded).parse({"n": -1, "zz": 1})

                assert caught.value.errors == ("$.zz: the schema names no such key",)

        def when_a_value_breaks_a_schema_rule_that_pydantic_does_not_check():
            def it_raises_invalid_arguments_error_that_names_the_rule():
                with pytest.raises(InvalidArgumentsError) as caught:
                    Entry.of(Tally).parse({"seats": [1, 1]})

                assert caught.value.errors == (
                    "$.seats: the value does not fit `uniqueItems` of the schema",
                )

        def when_a_value_is_out_of_a_numeric_bound():
            def it_names_the_bound():
                with pytest.raises(InvalidArgumentsError) as caught:
                    Entry(Seats, _draft).parse({"n": 11})

                assert caught.value.errors == (
                    "$.n: the value does not fit `maximum` 10 of the schema",
                )

        def when_the_arguments_nest_too_deep_for_the_schema_check():
            def it_raises_invalid_arguments_error_that_says_so():
                with pytest.raises(InvalidArgumentsError) as caught:
                    Entry(Tree, _draft).parse(_nested(sys.getrecursionlimit()))

                assert caught.value.errors == ("$: the arguments nest too deep",)

        def when_build_raises_invalid_arguments_error():
            def it_raises_the_lines_of_build():
                def build(m: Counted) -> DraftWritten:
                    raise InvalidArgumentsError([f"$.count: {m.count} is taken"])

                entry = Entry(Counted, build)

                with pytest.raises(InvalidArgumentsError) as caught:
                    entry.parse({"count": 3})

                assert caught.value.errors == ("$.count: 3 is taken",)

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
                with pytest.raises(InvalidArgumentsError) as caught:
                    Entry.of(StartReview).parse({"priority": "high"})

                assert caught.value.errors == ("$.title: the schema requires this key",)

        def when_a_nullable_field_gets_another_type():
            def it_names_the_types_that_the_schema_expects():
                with pytest.raises(InvalidArgumentsError) as caught:
                    Entry(NullableCount, _draft).parse({"v": "3"})

                assert caught.value.errors == (
                    "$.v: the schema expects an integer or null",
                )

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

        def when_the_model_is_a_typed_dict():
            def it_passes_a_dict_to_build():
                entry = Entry(TypingLabels, lambda m: DraftWritten(title=repr(m)))

                assert entry.parse({"a": 1}) == DraftWritten(title="{'a': 1}")


def describe_unions():
    def when_a_union_has_a_discriminator():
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

                assert caught.value.errors == ("$.v.z: the schema names no such key",)

        def when_a_value_of_the_member_has_the_wrong_type():
            def it_names_the_path_in_the_member():
                with pytest.raises(InvalidArgumentsError) as caught:
                    Entry(TaggedAskOrTell, _draft).parse(
                        {"v": {"kind": "ask", "text": 1}}
                    )

                assert caught.value.errors == ("$.v.text: the schema expects a string",)

        @pytest.mark.parametrize(
            "value",
            [
                pytest.param({"kind": "shout", "text": "t"}, id="unknown-tag"),
                pytest.param({"text": "t"}, id="missing-tag"),
            ],
        )
        def it_names_the_tag_path_and_the_allowed_tags(value: dict[str, Any]):
            with pytest.raises(InvalidArgumentsError) as caught:
                Entry(TaggedAskOrTell, _draft).parse({"v": value})

            assert caught.value.errors == (
                "$.v.kind: the schema expects one of 'ask', 'tell'",
            )

        def when_the_tags_are_numbers():
            def when_a_value_of_the_member_has_the_wrong_type():
                def it_names_the_path_in_the_member():
                    with pytest.raises(InvalidArgumentsError) as caught:
                        Entry(TaggedByNumber, _draft).parse(
                            {"v": {"kind": 1, "number": 5}}
                        )

                    assert caught.value.errors == (
                        "$.v.number: the schema expects a string",
                    )

            @pytest.mark.parametrize(
                "value",
                [
                    pytest.param({"kind": 3, "amount": 1}, id="unknown-tag"),
                    pytest.param({"kind": True, "amount": 1}, id="boolean-tag"),
                    pytest.param({"amount": 1}, id="missing-tag"),
                ],
            )
            def it_names_the_allowed_tags_as_numbers(value: dict[str, Any]):
                with pytest.raises(InvalidArgumentsError) as caught:
                    Entry(TaggedByNumber, _draft).parse({"v": value})

                assert caught.value.errors == (
                    "$.v.kind: the schema expects one of 1, 2",
                )

        def when_a_member_takes_more_than_one_tag():
            def it_names_the_path_in_the_member_of_the_second_tag():
                with pytest.raises(InvalidArgumentsError) as caught:
                    Entry(TaggedByEnum, _draft).parse({"v": {"kind": "note"}})

                assert caught.value.errors == (
                    "$.v.text: the schema requires this key",
                )

            def it_names_each_tag_of_each_member():
                with pytest.raises(InvalidArgumentsError) as caught:
                    Entry(TaggedByEnum, _draft).parse({"v": {"kind": "shout"}})

                assert caught.value.errors == (
                    "$.v.kind: the schema expects one of 'ask', 'note', 'tell'",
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


def describe_limits():
    def when_a_union_holds_a_class_and_a_dict():
        def it_builds_the_contract_and_accepts_an_unknown_key():
            entry = Entry(ModelOrDict, lambda m: DraftWritten(title=repr(m.v)))

            event = entry.parse({"v": {"a": 1, "z": 2}})

            assert event == DraftWritten(title="Brief(a=1)")

    def when_a_field_is_json_of_a_model():
        def it_builds_the_contract_and_accepts_an_unknown_key_in_the_string():
            entry = Entry(JsonBrief, lambda m: DraftWritten(title=repr(m.v)))

            event = entry.parse({"v": json.dumps({"a": 1, "z": 2})})

            assert event == DraftWritten(title="Brief(a=1)")

    def when_the_author_writes_the_schema_of_a_field():
        def it_builds_the_contract_and_accepts_an_unknown_key():
            entry = Entry(BareObject, lambda m: DraftWritten(title=repr(m.v)))

            event = entry.parse({"v": {"a": 1, "z": 2}})

            assert event == DraftWritten(title="Brief(a=1)")

    def when_a_dict_key_type_parses_two_keys_to_one():
        def it_builds_the_contract_and_keeps_one_of_the_two_keys():
            key = "6f1c2b3a-0000-4000-8000-00000000000a"
            entry = Entry(ById, lambda m: DraftWritten(title=str(len(m.v))))

            event = entry.parse({"v": {key: 1, key.upper(): 2}})

            assert event == DraftWritten(title="1")


def describe_published_schema():
    def when_pydantic_makes_a_class_node():
        def it_adds_only_additional_properties_false():
            schema = Entry.of(OutlineSubmitted).schema()

            assert _schema_of_def(schema, "Section") == {
                "additionalProperties": False,
                "properties": {"heading": {"title": "Heading", "type": "string"}},
                "required": ["heading"],
                "title": "Section",
                "type": "object",
            }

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
        def it_closes_the_class():
            named = create_model("title", v=(int, ...))
            holder = create_model("Holder", h=(named, ...))

            with pytest.raises(InvalidArgumentsError) as caught:
                Entry(holder, _draft).parse({"h": {"v": 1, "z": 2}})

            assert caught.value.errors == ("$.h.z: the schema names no such key",)

    def when_a_default_looks_like_a_class_node():
        def it_keeps_the_default_as_pydantic_writes_it():
            schema = Entry(ShapeHolder, _draft).schema()

            assert schema["properties"]["v"]["default"] == {
                "type": "object",
                "properties": {},
            }

    def when_the_model_is_recursive_at_the_top_level():
        def it_publishes_an_object_schema():
            schema = Entry(Tree, _draft).schema()

            assert schema["type"] == "object"
            assert schema["properties"]["kids"]["items"] == {"$ref": "#/$defs/Tree"}

        def it_refuses_an_unknown_key_at_depth():
            with pytest.raises(InvalidArgumentsError) as caught:
                Entry(Tree, _draft).parse({"kids": [{"kids": [{"z": 1}]}]})

            assert caught.value.errors == (
                "$.kids[0].kids[0].z: the schema names no such key",
            )


def describe_invalid_arguments_error():
    def when_it_gets_a_list():
        def it_holds_a_tuple():
            assert InvalidArgumentsError(["$.a: no"]).errors == ("$.a: no",)

    def when_it_gets_one_string():
        def it_raises_type_error_that_names_the_list_form():
            with pytest.raises(TypeError, match=r"InvalidArgumentsError\(\[line\]\)"):
                InvalidArgumentsError("$.a: no")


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

    def when_the_question_type_is_interrupted_itself():
        def it_raises_contract_error_that_asks_for_a_subclass():
            with pytest.raises(
                ContractError, match=r"Interrupted itself.*a subclass of Interrupted"
            ):
                Answer(Interrupted, Verdict, lambda q, m: StartReview(title="x"))

    def when_the_question_type_is_parameterized():
        def it_raises_contract_error_that_names_the_class_itself():
            with pytest.raises(
                ContractError,
                match=r"Pass PickRequested, not PickRequested\[int\]\.$",
            ):
                Answer(PickRequested[int], Verdict, lambda q, m: StartReview(title="x"))

    def when_build_is_not_callable():
        def it_raises_contract_error():
            with pytest.raises(ContractError, match=r"^build of Answer\("):
                Answer(ApprovalRequested, Verdict, "build")  # type: ignore[arg-type]

    def describe_schema():
        def when_the_caller_changes_the_returned_schema():
            def it_keeps_the_schema_of_the_contract():
                answer = Answer.of(ApprovalRequested, ApprovalSubmitted)

                answer.schema()["properties"].clear()

                assert set(answer.schema()["properties"]) == {"approved"}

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

    def when_the_event_type_is_parameterized():
        def it_raises_contract_error_that_names_the_class_itself():
            with pytest.raises(
                ContractError, match=r"Pass Parcel, not Parcel\[int\]\.$"
            ):
                View(Parcel[int], DraftCard, lambda e: DraftCard(summary=e.item))

    def when_render_is_not_callable():
        def it_raises_contract_error():
            with pytest.raises(ContractError, match=r"^render of View\("):
                View(DraftWritten, DraftCard, None)  # type: ignore[arg-type]

    def when_a_field_of_the_model_has_an_alias():
        def it_dumps_the_keys_that_the_entry_schema_names():
            view = View(DraftWritten, Person, lambda e: Person(firstName=e.title))

            data = view.dump(DraftWritten(title="Ana"))

            assert data == {"firstName": "Ana"}
            assert set(data) == set(Entry(Person, _draft).schema()["properties"])

    def when_the_dump_of_the_model_is_not_an_object():
        def it_raises_contract_error():
            with pytest.raises(ContractError, match=r"Summary has no JSON object"):
                View(DraftWritten, Summary, lambda e: Summary(text=e.title))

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
