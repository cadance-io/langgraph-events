"""Tests for the thread report and the tool results of `langgraph_events.mcp`."""

from typing import Literal

import pytest
from jsonschema import Draft202012Validator
from pydantic import BaseModel, TypeAdapter

from langgraph_events import (
    Abandoned,
    Cancelled,
    CancelledOnSignal,
    EventLog,
    Halted,
    IntegrationEvent,
    Interrupted,
    MaxRoundsExceeded,
    Namespace,
    RunPaused,
    RunPausedOnDeadline,
    RunPausedOnSignal,
    Unresumable,
)
from langgraph_events._thread_phase import (
    Failed,
    NotStarted,
    OpenInterrupt,
    Settled,
    Stopped,
    Stranded,
    Unfinished,
    Waiting,
)
from langgraph_events.mcp import (
    Answer,
    AnswerRefused,
    ContractError,
    EventsPage,
    HostAdvice,
    InvalidInput,
    SendRefused,
    StaleCursor,
    StaleInterruptId,
    ThreadRead,
    ThreadRefused,
    ThreadReport,
    TurnFailed,
    TurnRan,
    View,
    to_wire,
)
from langgraph_events.mcp._report import (
    AnswerResult,
    SendResult,
    StartResult,
    StatusResult,
    ThreadReporter,
    output_schema,
)


class StartReview(IntegrationEvent):
    title: str


class ApprovalRequested(Interrupted):
    draft: str = ""


class EditRequested(Interrupted):
    draft: str = ""


class ApprovalSubmitted(IntegrationEvent):
    approved: bool


class DraftWritten(IntegrationEvent):
    title: str


class FinalDraftWritten(DraftWritten):
    pass


class ReviewPaused(RunPaused):
    pass


class ReviewHalted(Halted):
    pass


class Billing(Namespace):
    class Approval(Interrupted):
        amount: int = 5


class Legal(Namespace):
    class Approval(Interrupted):
        clause: str = "c"


class Verdict(BaseModel):
    verdict: Literal["accept", "reject"]


class DraftCard(BaseModel):
    summary: str


APPROVAL = Answer.of(ApprovalRequested, ApprovalSubmitted)
EDIT = Answer(
    EditRequested,
    Verdict,
    lambda q, m: ApprovalSubmitted(approved=m.verdict == "accept"),
    host_advice=HostAdvice.HOST_CAN_DECIDE,
)


DRAFT_VIEW = View.of(DraftWritten)


def _reporter(answers=(APPROVAL,), events=(DRAFT_VIEW,), state=None) -> ThreadReporter:
    return ThreadReporter.of("review", answers, events, state)


def _report(phase, log=None, reporter=None) -> ThreadReport:
    return (reporter or _reporter()).report("t1", phase, log or EventLog([]))


def _waiting(*values: Interrupted) -> Waiting:
    return Waiting(
        tuple(
            OpenInterrupt(value, f"id{i}", f"ask{i}") for i, value in enumerate(values)
        )
    )


def _drafts(count: int) -> EventLog:
    return EventLog([DraftWritten(title=f"d{i}") for i in range(count)])


_REPORT = ThreadReport("t1", 0, _report(NotStarted()).phase, None, "Send.")
_PAGE = EventsPage((), 0, 0)
_RESULTS = [
    (TurnRan(_REPORT, _PAGE), "ran"),
    (TurnFailed(_REPORT, _PAGE), "run_failed"),
    (ThreadRead(_REPORT, _PAGE), "read"),
    (StaleInterruptId(_REPORT, "m"), "stale_interrupt_id"),
    (StaleCursor(_REPORT, "m"), "stale_cursor"),
    (SendRefused(_REPORT, "m"), "send_refused"),
    (AnswerRefused(_REPORT, "m"), "answer_refused"),
    (InvalidInput("m", ("$.a: e",)), "invalid_input"),
    (ThreadRefused("m"), "thread_refused"),
]


def describe_reporter_of():
    def when_each_class_has_one_contract():
        def it_maps_each_contract_by_its_exact_class():
            draft_view = View.of(DraftWritten)

            reporter = _reporter(answers=(APPROVAL, EDIT), events=(draft_view,))

            assert reporter.answers == {
                ApprovalRequested: APPROVAL,
                EditRequested: EDIT,
            }
            assert reporter.views == {DraftWritten: draft_view}

    def when_two_answers_name_one_class():
        def it_raises_value_error_that_names_the_class():
            other = Answer(ApprovalRequested, Verdict, lambda q, m: StartReview("x"))

            with pytest.raises(ValueError, match="ApprovalRequested"):
                _reporter(answers=(APPROVAL, other))

        def when_the_class_is_nested_in_a_class():
            def it_names_the_qualified_name():
                answer = Answer.of(Billing.Approval, ApprovalSubmitted)

                with pytest.raises(
                    ValueError,
                    match=r"^answers= holds two contracts for Billing\.Approval\.",
                ):
                    _reporter(answers=(answer, answer))

    def when_two_views_name_one_class():
        def it_raises_value_error_that_names_the_class():
            card = View(DraftWritten, DraftCard, lambda e: DraftCard(summary=e.title))

            with pytest.raises(ValueError, match="DraftWritten"):
                _reporter(events=(View.of(DraftWritten), card))

    def when_events_holds_a_view_of_an_interrupt_class():
        def it_uses_that_view_for_the_question():
            card = View(
                ApprovalRequested, DraftCard, lambda e: DraftCard(summary=e.draft)
            )

            report = _report(
                _waiting(ApprovalRequested(draft="v1")),
                reporter=_reporter(events=(card,)),
            )

            assert to_wire(ThreadRead(report, _PAGE))["thread"]["phase"]["questions"][
                0
            ]["data"] == {"summary": "v1"}

    def when_events_holds_no_view_of_an_interrupt_class():
        def it_uses_the_class_as_its_own_view():
            report = _report(_waiting(ApprovalRequested(draft="v1")))

            assert to_wire(ThreadRead(report, _PAGE))["thread"]["phase"]["questions"][
                0
            ]["data"] == {"draft": "v1"}

    def when_an_answered_class_cannot_go_on_the_wire():
        def it_raises_contract_error():
            class Note:
                pass

            class OpaqueRequested(Interrupted):
                note: Note | None = None

            opaque = Answer.of(OpaqueRequested, ApprovalSubmitted)

            with pytest.raises(ContractError, match="OpaqueRequested"):
                _reporter(answers=(opaque,))


def describe_report():
    def when_the_phase_is_not_started():
        def it_reports_not_started_at_cursor_zero():
            report = _report(NotStarted())

            assert to_wire(ThreadRead(report, _PAGE))["thread"] == {
                "thread_id": "t1",
                "cursor": 0,
                "phase": {"status": "not_started"},
                "state": None,
                "instruction": (
                    "This thread holds no event. Call review_send only with an "
                    "input that the person gives."
                ),
            }

    def when_the_phase_is_settled():
        def it_reports_settled_at_the_count_of_events():
            report = _report(Settled(), _drafts(3))

            assert report.cursor == 3
            assert to_wire(ThreadRead(report, _PAGE))["thread"]["phase"] == {
                "status": "settled"
            }

    def when_the_phase_is_waiting():
        def it_gives_each_question_its_interrupt_id_data_and_answer_schema():
            reporter = _reporter(answers=(APPROVAL, EDIT))

            report = _report(
                _waiting(ApprovalRequested(draft="v1"), EditRequested(draft="v2")),
                reporter=reporter,
            )

            phase = to_wire(ThreadRead(report, _PAGE))["thread"]["phase"]
            assert phase == {
                "status": "waiting",
                "questions": [
                    {
                        "interrupt_id": "id0",
                        "type": "ApprovalRequested",
                        "data": {"draft": "v1"},
                        "answer_schema": APPROVAL.schema(),
                        "host_advice": "ask_person",
                    },
                    {
                        "interrupt_id": "id1",
                        "type": "EditRequested",
                        "data": {"draft": "v2"},
                        "answer_schema": EDIT.schema(),
                        "host_advice": "host_can_decide",
                    },
                ],
                "unanswerable": [],
            }

        def when_an_open_interrupt_has_no_contract():
            def it_lists_it_as_unanswerable_by_type_and_node():
                report = _report(_waiting(EditRequested(draft="v2")))

                phase = to_wire(ThreadRead(report, _PAGE))["thread"]["phase"]
                assert phase["questions"] == []
                assert phase["unanswerable"] == [
                    {"type": "EditRequested", "node": "ask0"}
                ]

    def when_the_phase_is_failed():
        def it_gives_the_node_names_and_no_question():
            waiting = _waiting(ApprovalRequested(draft="secret")).interrupts

            report = _report(Failed(("write_draft",), waiting))

            thread = to_wire(ThreadRead(report, _PAGE))["thread"]
            assert thread["phase"] == {"status": "failed", "nodes": ["write_draft"]}
            assert "id0" not in str(thread)
            assert "secret" not in str(thread)

    def when_the_phase_is_unfinished():
        def it_gives_the_node_names():
            report = _report(Unfinished(("write_draft", "review")))

            assert to_wire(ThreadRead(report, _PAGE))["thread"]["phase"] == {
                "status": "unfinished",
                "nodes": ["write_draft", "review"],
            }

    def when_the_phase_is_stranded():
        def it_gives_the_type_names_and_no_data():
            waiting = _waiting(ApprovalRequested(draft="open")).interrupts

            report = _report(
                Stranded((EditRequested(draft="secret"),), ("failed_step",), waiting)
            )

            thread = to_wire(ThreadRead(report, _PAGE))["thread"]
            assert thread["phase"] == {"status": "stranded", "types": ["EditRequested"]}
            for hidden in ("secret", "failed_step", "open", "id0"):
                assert hidden not in str(thread)

    def when_the_phase_is_stopped():
        @pytest.mark.parametrize(
            ("event", "reason"),
            [
                (RunPausedOnDeadline(), "deadline"),
                (RunPausedOnSignal(), "pause_signal"),
                (ReviewPaused(), "paused"),
                (CancelledOnSignal(), "stop_signal"),
                (Cancelled(), "cancelled"),
                (MaxRoundsExceeded(rounds=3), "max_rounds"),
                (Abandoned(), "abandoned"),
                (Unresumable(), "unresumable"),
                (ReviewHalted(), "halted"),
            ],
        )
        def it_names_the_reason_of_each_stop_event(event, reason):
            report = _report(Stopped(event), EventLog([event]))

            assert to_wire(ThreadRead(report, _PAGE))["thread"]["phase"] == {
                "status": "stopped",
                "reason": reason,
            }

    def when_two_open_interrupt_classes_have_one_name():
        def it_gives_each_question_its_qualified_type():
            reporter = _reporter(
                answers=(
                    Answer.of(Billing.Approval, ApprovalSubmitted),
                    Answer.of(Legal.Approval, ApprovalSubmitted),
                )
            )

            report = _report(
                _waiting(Billing.Approval(), Legal.Approval()), reporter=reporter
            )

            phase = to_wire(ThreadRead(report, _PAGE))["thread"]["phase"]
            assert [q["type"] for q in phase["questions"]] == [
                "Billing.Approval",
                "Legal.Approval",
            ]

        def it_gives_each_unanswerable_interrupt_its_qualified_type():
            report = _report(_waiting(Billing.Approval(), Legal.Approval()))

            phase = to_wire(ThreadRead(report, _PAGE))["thread"]["phase"]
            assert [u["type"] for u in phase["unanswerable"]] == [
                "Billing.Approval",
                "Legal.Approval",
            ]

        def it_gives_each_stranded_interrupt_its_qualified_type():
            report = _report(Stranded((Billing.Approval(), Legal.Approval()), (), ()))

            phase = to_wire(ThreadRead(report, _PAGE))["thread"]["phase"]
            assert phase["types"] == ["Billing.Approval", "Legal.Approval"]

    def when_a_state_function_is_given():
        def it_holds_its_result():
            reporter = _reporter(state=lambda log: {"drafts": len(log)})

            report = _report(Settled(), _drafts(2), reporter=reporter)

            assert report.state == {"drafts": 2}

    def when_no_state_function_is_given():
        def it_holds_none():
            assert _report(Settled(), _drafts(1)).state is None

    def when_the_state_function_returns_no_dict():
        def it_raises_type_error_that_names_state():
            reporter = _reporter(state=lambda log: [len(log)])

            with pytest.raises(TypeError, match="state="):
                _report(Settled(), _drafts(1), reporter=reporter)


def describe_instruction():
    def when_a_question_has_the_advice_ask_person():
        def it_tells_the_host_to_stop():
            report = _report(_waiting(ApprovalRequested()))

            assert report.instruction == (
                "Stop. Show each question to the person. Call review_answer only "
                "with the answer of the person."
            )

    def when_each_question_has_the_advice_host_can_decide():
        def it_tells_the_host_to_answer():
            report = _report(
                _waiting(EditRequested(), EditRequested()),
                reporter=_reporter(answers=(EDIT,)),
            )

            assert report.instruction == (
                "Answer each question with review_answer. Each answer must fit its "
                "answer_schema."
            )

    def when_one_of_two_questions_has_the_advice_ask_person():
        def it_tells_the_host_to_stop():
            report = _report(
                _waiting(EditRequested(), ApprovalRequested()),
                reporter=_reporter(answers=(APPROVAL, EDIT)),
            )

            assert report.instruction == (
                "Stop. Show each question to the person. Call review_answer only "
                "with the answer of the person."
            )

    def when_a_question_and_an_unanswerable_interrupt_are_open():
        @pytest.mark.parametrize(
            ("answers", "first"),
            [
                pytest.param(
                    (APPROVAL,),
                    "Stop. Show each question to the person. Call review_answer "
                    "only with the answer of the person.",
                    id="ask-person",
                ),
                pytest.param(
                    (EDIT,),
                    "Answer each question with review_answer. Each answer must fit "
                    "its answer_schema.",
                    id="host-can-decide",
                ),
            ],
        )
        def it_also_tells_the_host_to_tell_the_person(answers, first):
            report = _report(
                _waiting(ApprovalRequested(), EditRequested()),
                reporter=_reporter(answers=answers),
            )

            assert report.instruction == (
                f"{first} The thread also waits on an interrupt that no tool can "
                "answer. Tell the person."
            )

    def when_no_question_of_the_waiting_thread_has_a_contract():
        def it_tells_the_host_that_the_server_owner_must_recover_the_thread():
            report = _report(_waiting(EditRequested()))

            assert report.instruction == (
                "Do not send or answer. This thread waits on a question that this "
                "server cannot take. Tell the person that the server owner must "
                "recover the thread."
            )

    def when_the_thread_is_failed():
        def it_forbids_send_and_answer():
            report = _report(Failed(("write_draft",), ()))

            assert report.instruction == (
                "Do not send or answer. A step of the thread failed. Tell the person "
                "that the server owner must recover the thread."
            )

    def when_the_thread_is_unfinished():
        def it_tells_the_host_to_read_later():
            report = _report(Unfinished(("write_draft",)))

            assert report.instruction == (
                "Do not send or answer. A turn can be live. Read review_status later. "
                "If the status stays, tell the person."
            )

    def when_the_thread_is_stranded():
        def it_forbids_send_and_answer():
            report = _report(Stranded((EditRequested(),), (), ()))

            assert report.instruction == (
                "Do not send or answer. The thread waits on a question of a step "
                "that this server no longer runs. Tell the person that the server "
                "owner must recover the thread."
            )

    def when_the_thread_stopped_on_max_rounds():
        def it_tells_the_host_to_tell_the_person():
            event = MaxRoundsExceeded(rounds=3)

            report = _report(Stopped(event), EventLog([event]))

            assert report.instruction == (
                "The last turn passed the round limit of the server. Tell the "
                "person that the last turn stopped, and give the reason that the "
                "phase states. review_send starts a new turn."
            )

    def when_the_thread_stopped_before_its_turn_ended():
        @pytest.mark.parametrize(
            "event",
            [
                RunPausedOnDeadline(),
                RunPausedOnSignal(),
                ReviewPaused(),
                CancelledOnSignal(),
                Cancelled(),
            ],
        )
        def it_says_that_the_server_does_not_continue(event):
            report = _report(Stopped(event), EventLog([event]))

            assert report.instruction == (
                "The last turn stopped before it ended. The server does not "
                "continue it. Tell the person that the last turn stopped, and give "
                "the reason that the phase states. review_send starts a new turn."
            )

    def when_the_thread_stopped_on_a_halt():
        @pytest.mark.parametrize("event", [Abandoned(), Unresumable(), ReviewHalted()])
        def it_tells_the_host_to_tell_the_person(event):
            report = _report(Stopped(event), EventLog([event]))

            assert report.instruction == (
                "The last turn ended on a stop of the graph. Tell the person that "
                "the last turn stopped, and give the reason that the phase states. "
                "review_send starts a new turn."
            )

    def when_the_thread_is_settled():
        def it_tells_the_host_to_show_the_result():
            report = _report(Settled(), _drafts(1))

            assert report.instruction == (
                "The turn is finished. Show the result to the person. Call "
                "review_send only with an input that the person gives."
            )


def describe_page():
    def when_the_log_holds_shown_and_hidden_events():
        def it_holds_the_log_index_of_each_shown_event():
            log = EventLog([StartReview(title="a"), DraftWritten(title="d")])

            page = _reporter().page(log, 0, 50)

            assert to_wire(ThreadRead(_REPORT, page))["events"] == {
                "events": [
                    {"index": 1, "type": "DraftWritten", "data": {"title": "d"}}
                ],
                "next": 2,
                "omitted": 0,
            }

    def when_an_event_class_has_no_view():
        def it_is_absent():
            page = _reporter().page(EventLog([StartReview(title="a")]), 0, 50)

            assert page.events == ()

    def when_an_event_is_a_subclass_of_a_viewed_class():
        def it_is_absent():
            page = _reporter().page(EventLog([FinalDraftWritten(title="f")]), 0, 50)

            assert page.events == ()

    def when_after_is_given():
        def it_starts_at_that_index():
            page = _reporter().page(_drafts(4), 2, 50)

            assert [event.index for event in page.events] == [2, 3]

    def when_more_events_exist_than_the_limit():
        def it_holds_the_limit_and_counts_the_rest():
            page = _reporter().page(_drafts(5), 0, 2)

            assert [event.index for event in page.events] == [0, 1]
            assert page.omitted == 3

        def it_gives_a_next_that_reads_the_rest():
            log = EventLog(
                [
                    DraftWritten(title="d0"),
                    StartReview(title="s"),
                    DraftWritten(title="d1"),
                    StartReview(title="s"),
                    DraftWritten(title="d2"),
                ]
            )
            reporter = _reporter()

            first = reporter.page(log, 0, 2)
            rest = reporter.page(log, first.next, 2)

            assert first.next == 3
            assert [e.index for e in first.events + rest.events] == [0, 2, 4]
            assert rest.omitted == 0

    def when_no_event_is_left():
        def it_gives_the_cursor_as_next():
            page = _reporter().page(_drafts(3), 3, 50)

            assert page == EventsPage((), 3, 0)

    def when_two_shown_classes_have_one_name():
        def it_gives_each_event_its_qualified_type():
            reporter = _reporter(
                events=(View.of(Billing.Approval), View.of(Legal.Approval))
            )

            page = reporter.page(
                EventLog([Billing.Approval(), Legal.Approval()]), 0, 50
            )

            assert [event.type for event in page.events] == [
                "Billing.Approval",
                "Legal.Approval",
            ]

    def when_after_is_negative():
        def it_raises_value_error_that_names_the_range():
            with pytest.raises(ValueError, match=r"after >= 0, not -1\."):
                _reporter().page(_drafts(3), -1, 50)

    def when_limit_is_below_one():
        @pytest.mark.parametrize("limit", [0, -1, -3])
        def it_raises_value_error_that_names_the_range(limit):
            with pytest.raises(ValueError, match=rf"limit >= 1, not {limit}\."):
                _reporter().page(_drafts(3), 0, limit)


def describe_shows():
    def when_the_exact_class_has_a_view():
        def it_is_true():
            assert _reporter().shows(DraftWritten(title="d"))

    def when_only_a_base_class_has_a_view():
        def it_is_false():
            assert not _reporter().shows(FinalDraftWritten(title="f"))


def describe_to_wire():
    def when_the_result_is_any_case():
        @pytest.mark.parametrize(("result", "outcome"), _RESULTS)
        def it_tags_each_result_by_its_outcome(result, outcome):
            assert to_wire(result)["outcome"] == outcome

    def when_the_result_is_a_refusal():
        @pytest.mark.parametrize("result", [result for result, _ in _RESULTS[3:7]])
        def it_holds_no_events_key(result):
            wire = to_wire(result)

            assert "events" not in wire
            assert wire["thread"]["thread_id"] == "t1"

    def when_the_result_has_no_thread():
        @pytest.mark.parametrize("result", [result for result, _ in _RESULTS[7:]])
        def it_holds_no_thread_key(result):
            assert "thread" not in to_wire(result)


_TOOL_OUTCOMES = {
    "start": {"ran", "run_failed", "invalid_input", "thread_refused"},
    "send": {
        "ran",
        "run_failed",
        "stale_cursor",
        "send_refused",
        "invalid_input",
        "thread_refused",
    },
    "answer": {
        "ran",
        "run_failed",
        "stale_interrupt_id",
        "answer_refused",
        "invalid_input",
        "thread_refused",
    },
    "status": {"read", "stale_cursor", "invalid_input", "thread_refused"},
}
_TOOL_RESULTS = {
    "start": StartResult,
    "send": SendResult,
    "answer": AnswerResult,
    "status": StatusResult,
}


def describe_output_schema():
    @pytest.mark.parametrize("tool", sorted(_TOOL_OUTCOMES))
    def it_is_an_object_schema_of_one_case_per_outcome_of_the_tool(tool):
        schema = output_schema(tool)

        defs = schema["$defs"]
        cases = [defs[case["$ref"].rsplit("/", 1)[-1]] for case in schema["oneOf"]]
        assert schema["type"] == "object"
        assert {case["properties"]["outcome"]["const"] for case in cases} == (
            _TOOL_OUTCOMES[tool]
        )

    @pytest.mark.parametrize("tool", sorted(_TOOL_OUTCOMES))
    def it_accepts_the_wire_form_of_each_result_of_the_tool(tool):
        validator = Draft202012Validator(output_schema(tool))

        for result, outcome in _RESULTS:
            assert validator.is_valid(to_wire(result)) == (
                outcome in _TOOL_OUTCOMES[tool]
            )

    def it_refuses_an_object_that_lacks_the_outcome():
        validator = Draft202012Validator(output_schema("status"))

        assert not validator.is_valid({"message": "m"})

    @pytest.mark.parametrize("tool", sorted(_TOOL_OUTCOMES))
    def it_requires_the_tag_of_each_case(tool):
        defs = output_schema(tool)["$defs"]

        tagged = {
            name: tag
            for name, case in defs.items()
            for tag in ("outcome", "status")
            if tag in case.get("properties", {})
        }
        assert tagged
        for name, tag in tagged.items():
            assert tag in defs[name]["required"], name

    @pytest.mark.parametrize(
        ("thread", "events"),
        [
            pytest.param({"cursor": -1}, {}, id="cursor"),
            pytest.param({}, {"next": -1}, id="next"),
            pytest.param({}, {"omitted": -1}, id="omitted"),
            pytest.param(
                {}, {"events": [{"index": -1, "type": "T", "data": {}}]}, id="index"
            ),
        ],
    )
    def it_refuses_a_negative_count(thread, events):
        wire = to_wire(ThreadRead(_REPORT, _PAGE))
        wire["thread"] |= thread
        wire["events"] |= events

        assert not Draft202012Validator(output_schema("status")).is_valid(wire)

    @pytest.mark.parametrize("tool", sorted(_TOOL_OUTCOMES))
    def it_reads_back_the_wire_form_of_each_result_of_the_tool(tool):
        adapter: TypeAdapter[object] = TypeAdapter(_TOOL_RESULTS[tool])

        for result, outcome in _RESULTS:
            if outcome in _TOOL_OUTCOMES[tool]:
                assert adapter.validate_python(to_wire(result)) == result
