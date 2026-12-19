"""Tests for the wire contracts of `langgraph_events.mcp`."""

import subprocess
import sys
import uuid
from collections.abc import Callable  # noqa: TC003 - pydantic reads it at runtime
from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict

import pytest
from langchain_core.messages import HumanMessage
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    field_serializer,
    model_serializer,
    model_validator,
)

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
    by_id: dict[uuid.UUID, int] = field(default_factory=dict)
    by_weight: dict[float, int] = field(default_factory=dict)
    by_rank: dict[int, int] = field(default_factory=dict)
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


class OptionalBrief(BaseModel):
    v: Brief | None = None


class IntOrStr(BaseModel):
    v: int | str


class ListOrBrief(BaseModel):
    v: list[int] | Brief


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
            def it_raises_contract_error():
                with pytest.raises(ContractError, match=r"LooseReview\.blob"):
                    Entry.of(LooseReview)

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
                class Counted(BaseModel):
                    count: int

                entry = Entry(Counted, lambda m: DraftWritten(title=str(m.count)))

                with pytest.raises(InvalidArgumentsError, match=r"\$\.count"):
                    entry.parse({"count": "3"})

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
                        "$.title: the value does not fit `type` of the schema",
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

        def when_a_dict_key_is_a_uuid_in_upper_case():
            def it_builds_the_event():
                key = "6F9619FF-8B86-D011-B42D-00C04FC964FF"

                event = Entry.of(Tally).parse({"by_id": {key: 1}})

                assert event == Tally(by_id={uuid.UUID(key): 1})

        def when_a_dict_key_is_a_number_in_another_form():
            def it_builds_the_event():
                event = Entry.of(Tally).parse(
                    {"by_weight": {"1": 1}, "by_rank": {"01": 2}}
                )

                assert event == Tally(by_weight={1.0: 1}, by_rank={1: 2})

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
    def when_a_union_has_two_object_members():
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
                ],
            )
            def it_refuses_the_entry(model: type[Any], where: str):
                with pytest.raises(ContractError) as caught:
                    Entry(model, _draft)

                message = str(caught.value)
                assert message.startswith(where)
                assert "Give the union a discriminator, or use one shape" in message

            def it_refuses_the_answer():
                with pytest.raises(ContractError, match=r"TwoModels\.v "):
                    Answer(ApprovalRequested, TwoModels, lambda q, m: _draft(m))

        def with_a_discriminator():
            def it_builds_the_member_that_the_tag_names():
                entry = Entry(TaggedAskOrTell, lambda m: DraftWritten(title=m.v.kind))

                event = entry.parse({"v": {"kind": "tell", "text": "t"}})

                assert event == DraftWritten(title="tell")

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
                        "$.v.text: the value does not fit `type` of the schema",
                    )

    def when_a_union_has_one_object_member():
        @pytest.mark.parametrize(
            "model",
            [
                pytest.param(OptionalBrief, id="model-or-none"),
                pytest.param(ListOrBrief, id="list-or-model"),
            ],
        )
        def it_refuses_an_unknown_key_of_that_member(model: type[Any]):
            with pytest.raises(InvalidArgumentsError) as caught:
                Entry(model, _draft).parse({"v": {"a": 1, "z": 1}})

            assert caught.value.errors == ("$.v.z: the schema names no such key",)

        def when_a_list_item_has_the_wrong_type():
            def it_gives_one_line():
                with pytest.raises(InvalidArgumentsError) as caught:
                    Entry(ListOrBrief, _draft).parse({"v": [1, "x"]})

                assert caught.value.errors == (
                    "$.v[1]: the value does not fit `type` of the schema",
                )

    def when_a_union_has_no_object_member():
        def it_builds_the_event():
            event = Entry(IntOrStr, _draft).parse({"v": "s"})

            assert event == DraftWritten(title="IntOrStr")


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

    def when_the_model_is_not_a_class():
        def it_raises_contract_error():
            with pytest.raises(ContractError, match=r"Labels is not a class"):
                View(DraftWritten, Labels, lambda e: Labels(a=1))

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
