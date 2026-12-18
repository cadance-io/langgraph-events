"""Tests for the wire contracts of `langgraph_events.mcp`."""

import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Literal

import pytest
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field, computed_field, field_serializer, model_validator

from langgraph_events import IntegrationEvent, Interrupted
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


class SplitAlias(BaseModel):
    x: int = Field(validation_alias="in_name", serialization_alias="out_name")


class Excluded(BaseModel):
    note: str = Field(default="", exclude=True)
    v: int = 0


class Ser(BaseModel):
    when: dict[str, int]

    @field_serializer("when")
    def wrap(self, when: dict[str, int]) -> dict[str, dict[str, int]]:
        return {"wrapped": when}


class NestedSer(BaseModel):
    inner: Ser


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


class Clock:
    pass


class ScheduledReview(IntegrationEvent):
    clock: Clock | None = None


class LooseReview(IntegrationEvent):
    blob: Any = None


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

            def when_it_is_in_a_model_that_allows_extra_keys():
                def it_builds_the_event():
                    event = Entry.of(NoteAdded).parse(
                        {"note": {"content": "hi", "type": "human", "mood": "glad"}}
                    )

                    assert isinstance(event, NoteAdded)
                    assert event.note.content == "hi"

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

        def when_a_field_has_a_validation_alias_that_differs_from_its_serialization_alias():  # noqa: E501
            def it_raises_contract_error_that_names_the_field():
                with pytest.raises(ContractError, match=r"SplitAlias\.in_name"):
                    Entry(SplitAlias, _draft)

        def when_a_field_is_excluded_from_the_dump():
            def it_raises_contract_error_that_names_the_field():
                with pytest.raises(ContractError, match=r"Excluded\.note"):
                    Entry(Excluded, _draft)

        def when_a_field_has_a_custom_serializer():
            def it_raises_contract_error_that_names_the_field():
                with pytest.raises(ContractError, match=r"NestedSer\.inner\.when"):
                    Entry(NestedSer, _draft)

        def when_the_model_has_a_computed_field():
            def it_builds_the_contract():
                entry = Entry(Computed, _draft)

                assert entry.parse({"a": 2}) == DraftWritten(title="Computed")


def describe_answer():
    def describe_of():
        def it_defaults_to_the_advice_ask_person():
            answer = Answer.of(ApprovalRequested, ApprovalSubmitted)

            assert answer.host_advice is HostAdvice.ASK_PERSON

        def it_gives_its_question_type_as_exact_class():
            answer = Answer.of(ApprovalRequested, ApprovalSubmitted)

            assert answer.exact_class is ApprovalRequested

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

    def when_the_event_is_a_subclass_of_the_event_type():
        def it_raises_type_error():
            view = View.of(DraftWritten)

            with pytest.raises(
                TypeError, match=r"for DraftWritten, not for FinalDraftWritten"
            ):
                view.dump(FinalDraftWritten(title="Q3 plan"))

    def when_the_model_has_a_custom_serializer():
        def it_builds_the_view():
            view = View(
                DraftWritten, StampedCard, lambda e: StampedCard(summary=e.title)
            )

            assert view.dump(DraftWritten(title="Q3 plan")) == {"summary": "Q3 PLAN"}


def describe_import_guard():
    def when_fastmcp_is_missing():
        def it_names_the_install_command(monkeypatch: pytest.MonkeyPatch):
            monkeypatch.setitem(sys.modules, "fastmcp", None)
            monkeypatch.delitem(sys.modules, "langgraph_events.mcp")

            with pytest.raises(
                ModuleNotFoundError,
                match=r"pip install 'langgraph-events\[mcp\]'",
            ):
                import langgraph_events.mcp  # noqa: F401

        def it_still_imports_langgraph_events():
            code = (
                "import sys; sys.modules['fastmcp'] = None; "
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
