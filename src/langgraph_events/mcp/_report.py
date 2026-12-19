"""The thread report and the tool results that a host reads. Pure: no checkpoint."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Literal, assert_never

from pydantic import Field, TypeAdapter
from pydantic.json_schema import GenerateJsonSchema

from langgraph_events._event import (
    Abandoned,
    Cancelled,
    CancelledOnSignal,
    Halted,
    MaxRoundsExceeded,
    RunPaused,
    RunPausedOnDeadline,
    RunPausedOnSignal,
    Unresumable,
)
from langgraph_events._thread_phase import (
    Failed,
    NotStarted,
    Settled,
    Stopped,
    Stranded,
    Unfinished,
    Waiting,
)
from langgraph_events.mcp._contract import HostAdvice, JsonObject, View

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from pydantic_core import core_schema

    from langgraph_events._event import Event, Interrupted
    from langgraph_events._event_log import EventLog
    from langgraph_events._thread_phase import OpenInterrupt, ThreadPhase
    from langgraph_events.mcp._contract import AnswerContract, EventView


@dataclass(frozen=True)
class ShownEvent:
    """One shown event of the log. `index` is its position in the log.

    `type` is the qualified name of the event type. `data` is the view of the event.
    """

    index: Annotated[int, Field(ge=0)]
    type: str
    data: JsonObject


@dataclass(frozen=True)
class EventsPage:
    """Shown events of the log from one index, in log order, up to a limit.

    `next` is the index from which the next read starts. When `omitted` is 0,
    `next` is the count of events in the log.
    `omitted` is the count of shown events from `next` that the page does not hold.
    """

    events: tuple[ShownEvent, ...]
    next: Annotated[int, Field(ge=0)]
    omitted: Annotated[int, Field(ge=0)]


@dataclass(frozen=True)
class Question:
    """One open interrupt that the host can answer.

    `interrupt_id` is the interrupt id. An answer names it.
    `type` is the qualified name of the interrupt type. `data` is its view.
    `answer_schema` is the schema that an answer must fit. `host_advice` states
    who decides the answer.
    """

    interrupt_id: str
    type: str
    data: JsonObject
    answer_schema: JsonObject
    host_advice: HostAdvice


@dataclass(frozen=True)
class Unanswerable:
    """One open interrupt that this server takes no answer for.

    `type` is the qualified name of the interrupt type. `node` is the name of the
    step that asked it. The report gives no id for it. Only the server owner can
    close it.
    """

    type: str
    node: str


@dataclass(frozen=True)
class ReportedNotStarted:
    """The thread holds no event."""

    status: Literal["not_started"] = "not_started"


@dataclass(frozen=True)
class ReportedSettled:
    """The thread holds events. No step is left to run, and no interrupt is open."""

    status: Literal["settled"] = "settled"


type StopReason = Literal[
    "deadline",  # RunPausedOnDeadline
    "pause_signal",  # RunPausedOnSignal
    "paused",  # another RunPaused subclass
    "stop_signal",  # CancelledOnSignal
    "cancelled",  # Cancelled
    "max_rounds",  # MaxRoundsExceeded
    "abandoned",  # Abandoned
    "unresumable",  # Unresumable
    "halted",  # another Halted subclass
]

_STOP_REASONS: tuple[tuple[type[Halted | RunPaused], StopReason], ...] = (
    (RunPausedOnDeadline, "deadline"),
    (RunPausedOnSignal, "pause_signal"),
    (RunPaused, "paused"),
    (CancelledOnSignal, "stop_signal"),
    (Cancelled, "cancelled"),
    (MaxRoundsExceeded, "max_rounds"),
    (Abandoned, "abandoned"),
    (Unresumable, "unresumable"),
    (Halted, "halted"),
)
"""The reason of each stop event class, the most specific class first."""


@dataclass(frozen=True)
class ReportedStopped:
    """The last turn ended on a stop. `reason` names the kind of stop."""

    reason: StopReason
    status: Literal["stopped"] = "stopped"

    @classmethod
    def of(cls, event: Halted | RunPaused) -> ReportedStopped:
        """The report of the stop *event*: the first class of `_STOP_REASONS`."""
        return cls(next(r for c, r in _STOP_REASONS if isinstance(event, c)))


@dataclass(frozen=True)
class ReportedWaiting:
    """One or more interrupts are open, and no step holds a stored error.

    Each open interrupt is in `questions` or in `unanswerable`.
    """

    questions: tuple[Question, ...]
    unanswerable: tuple[Unanswerable, ...]
    status: Literal["waiting"] = "waiting"


@dataclass(frozen=True)
class ReportedFailed:
    """One or more steps hold a stored error. `nodes` names each such step.

    The stored error text, each stored answer and each open question stay on
    the server.
    """

    nodes: tuple[str, ...]
    status: Literal["failed"] = "failed"


@dataclass(frozen=True)
class ReportedUnfinished:
    """A step is left to run. `nodes` names each such step."""

    nodes: tuple[str, ...]
    status: Literal["unfinished"] = "unfinished"


@dataclass(frozen=True)
class ReportedStranded:
    """The thread waits on an interrupt of a step that this server no longer runs.

    `types` holds the qualified type name of each such interrupt. Its data, each
    failed step and each open question of another step stay on the server.
    """

    types: tuple[str, ...]
    status: Literal["stranded"] = "stranded"


type ReportedPhase = Annotated[
    ReportedNotStarted
    | ReportedSettled
    | ReportedStopped
    | ReportedWaiting
    | ReportedFailed
    | ReportedUnfinished
    | ReportedStranded,
    Field(discriminator="status"),
]


@dataclass(frozen=True)
class ThreadReport:
    """What a host reads of one thread at one moment. It holds no event.

    `cursor` is the count of events in the log.
    An open question is not in the log, so it is in `phase`.
    `state` is null when the server has no state function.
    `instruction` is the next step for the host. It follows from `phase` only.
    """

    thread_id: str
    cursor: Annotated[int, Field(ge=0)]
    phase: ReportedPhase
    state: JsonObject | None
    instruction: str


@dataclass(frozen=True)
class TurnRan:
    """The call ran a turn, and the run ended. `thread` is the thread after the run.

    `events` starts at the cursor before the turn, and holds the shown events of
    the turn, `EVENT_LIMIT_DEFAULT` events at most.
    """

    thread: ThreadReport
    events: EventsPage
    outcome: Literal["ran"] = "ran"


@dataclass(frozen=True)
class TurnFailed:
    """The call started a turn, and the turn raised.

    It is not a refusal: steps of the turn can be stored. `thread` is the
    thread after the error. The error text is not in the result.
    """

    thread: ThreadReport
    events: EventsPage
    outcome: Literal["run_failed"] = "run_failed"


@dataclass(frozen=True)
class ThreadRead:
    """The call read the thread. Nothing ran.

    `events` starts at the `after` of the call, or at the end of the log when
    the call gives no `after`.
    """

    thread: ThreadReport
    events: EventsPage
    outcome: Literal["read"] = "read"


@dataclass(frozen=True)
class StaleInterruptId:
    """The call named an interrupt id that no open question has. Nothing ran."""

    thread: ThreadReport
    message: str
    outcome: Literal["stale_interrupt_id"] = "stale_interrupt_id"


@dataclass(frozen=True)
class StaleCursor:
    """The cursor of the call is not the cursor of the thread. Nothing ran."""

    thread: ThreadReport
    message: str
    outcome: Literal["stale_cursor"] = "stale_cursor"


@dataclass(frozen=True)
class SendRefused:
    """The thread takes no new input now. Nothing ran.

    `thread.phase` states why, and `thread.instruction` states the next step.
    """

    thread: ThreadReport
    message: str
    outcome: Literal["send_refused"] = "send_refused"


@dataclass(frozen=True)
class AnswerRefused:
    """The id names an open interrupt, and the server takes no answer for it.

    Nothing ran. `thread.phase` states why.
    """

    thread: ThreadReport
    message: str
    outcome: Literal["answer_refused"] = "answer_refused"


EVENT_LIMIT_DEFAULT = 50
"""The most shown events in the page of a turn, and the default `limit` of status."""
EVENT_LIMIT_MAX = 200
"""The largest `limit` that status takes."""

_ERROR_LINES_MAX = 20
_ERROR_LINE_LENGTH_MAX = 200
_CUT = " (cut)"


@dataclass(frozen=True)
class InvalidInput:
    """The arguments do not fit the schema. Nothing ran. It holds no thread data.

    `errors` holds one line for each problem: the path of the value and the reason.
    The adapter checks the arguments before it calls the `thread=` hook, except
    an answer: the open question selects its schema, so the hook runs first.
    """

    message: str
    errors: tuple[str, ...]
    outcome: Literal["invalid_input"] = "invalid_input"

    @classmethod
    def of(cls, message: str, errors: Sequence[str]) -> InvalidInput:
        """The result with 20 lines of *errors* at most, each 200 characters at most.

        A longer line ends with `(cut)`. When lines are left out, a last line
        gives their count.
        """
        kept = [
            line
            if len(line) <= _ERROR_LINE_LENGTH_MAX
            else line[: _ERROR_LINE_LENGTH_MAX - len(_CUT)] + _CUT
            for line in errors[:_ERROR_LINES_MAX]
        ]
        if len(errors) > _ERROR_LINES_MAX:
            kept.append(f"{len(errors) - _ERROR_LINES_MAX} more lines are not shown.")
        return cls(message, tuple(kept))


@dataclass(frozen=True)
class ThreadRefused:
    """The server refused the thread of the call. It holds no thread data.

    The `thread=` hook raised `ThreadRefusedError`. `message` is the text of that
    error. The hook runs before each read of the thread.
    """

    message: str
    outcome: Literal["thread_refused"] = "thread_refused"


type StartResult = Annotated[
    TurnRan | TurnFailed | InvalidInput | ThreadRefused,
    Field(discriminator="outcome"),
]
type SendResult = Annotated[
    TurnRan | TurnFailed | StaleCursor | SendRefused | InvalidInput | ThreadRefused,
    Field(discriminator="outcome"),
]
type AnswerResult = Annotated[
    TurnRan
    | TurnFailed
    | StaleInterruptId
    | AnswerRefused
    | InvalidInput
    | ThreadRefused,
    Field(discriminator="outcome"),
]
type StatusResult = Annotated[
    ThreadRead | StaleCursor | InvalidInput | ThreadRefused,
    Field(discriminator="outcome"),
]
type ToolResultCase = StartResult | SendResult | AnswerResult | StatusResult

_TOOL_RESULTS = {
    "start": StartResult,
    "send": SendResult,
    "answer": AnswerResult,
    "status": StatusResult,
}


def to_wire(result: ToolResultCase) -> JsonObject:
    """The JSON object of one result. `outcome` tags the case."""
    wire: JsonObject = TypeAdapter(type(result)).dump_python(result, mode="json")
    return wire


class _WireSchema(GenerateJsonSchema):
    """The schema of what `to_wire` writes. Each field is required.

    `to_wire` writes each field, a tag with a default too.
    """

    def field_is_required(
        self,
        field: core_schema.ModelField
        | core_schema.DataclassField
        | core_schema.TypedDictField,
        total: bool,
    ) -> bool:
        return True


def output_schema(tool: Literal["start", "send", "answer", "status"]) -> JsonObject:
    """One object schema for the results of one tool, tagged by `outcome`."""
    schema = TypeAdapter(_TOOL_RESULTS[tool]).json_schema(
        mode="serialization", schema_generator=_WireSchema
    )
    return {"type": "object", **schema}


@dataclass(frozen=True)
class ThreadReporter:
    """How one adapter shows a thread to a host. Pure: it reads no checkpoint.

    Each mapping has the exact class as its key. `questions` holds the view of
    each interrupt class of `answers`.
    """

    tool_prefix: str
    answers: Mapping[type[Interrupted], AnswerContract]
    questions: Mapping[type[Interrupted], EventView]
    views: Mapping[type[Event], EventView]
    state: Callable[[EventLog], JsonObject] | None

    @classmethod
    def of(
        cls,
        tool_prefix: str,
        answers: Sequence[AnswerContract],
        events: Sequence[EventView],
        state: Callable[[EventLog], JsonObject] | None,
    ) -> ThreadReporter:
        """Map each contract by its exact class.

        The question view of an answered class is its view in *events*, or
        `View.of(<class>)` when *events* holds none.

        Raises `ValueError` when two answers or two views name one class.
        Raises `ContractError` when an answered class has no view in *events*
        and cannot go on the wire as its own view.
        """
        by_answer = _by_exact_class(answers, "answers")
        views = _by_exact_class(events, "events")
        questions = {
            question: views.get(question) or View.of(question) for question in by_answer
        }
        return cls(tool_prefix, by_answer, questions, views, state)

    def report(self, thread_id: str, phase: ThreadPhase, log: EventLog) -> ThreadReport:
        """The report of one thread in *phase*, with *log* as its events.

        Raises `TypeError` when the state function returns a value that is not
        a `dict`. The values of the `dict` are not checked here.
        """
        reported = self._phase(phase)
        return ThreadReport(
            thread_id, len(log), reported, self._state(log), self._instruction(reported)
        )

    def page(self, log: EventLog, after: int, limit: int) -> EventsPage:
        """The shown events of *log* with `index >= after`, *limit* events at most.

        An event is shown when `views` holds its exact class.
        *after* must be 0 or more, and *limit* must be 1 or more. Raises
        `ValueError` for a value out of range.
        """
        if after < 0:
            raise ValueError(
                f"page() takes after >= 0, not {after}. Pass a log index of 0 or more."
            )
        if limit < 1:
            raise ValueError(
                f"page() takes limit >= 1, not {limit}. Pass a limit of 1 or more."
            )
        shown = [
            (index, event)
            for index, event in enumerate(log)
            if index >= after and self.shows(event)
        ]
        kept = shown[:limit]
        omitted = len(shown) - len(kept)
        return EventsPage(
            tuple(
                ShownEvent(
                    index, type(event).__qualname__, self.views[type(event)].dump(event)
                )
                for index, event in kept
            ),
            len(log) if omitted == 0 else kept[-1][0] + 1,
            omitted,
        )

    def shows(self, event: object) -> bool:
        """Whether `views` holds the exact class of *event*."""
        return type(event) in self.views

    def _phase(self, phase: ThreadPhase) -> ReportedPhase:  # noqa: PLR0911 - one return per phase
        match phase:
            case NotStarted():
                return ReportedNotStarted()
            case Settled():
                return ReportedSettled()
            case Stopped(event):
                return ReportedStopped.of(event)
            case Waiting(interrupts):
                return self._waiting(interrupts)
            case Failed(nodes, _):
                return ReportedFailed(nodes)
            case Unfinished(nodes):
                return ReportedUnfinished(nodes)
            case Stranded(values, _, _):
                return ReportedStranded(tuple(type(v).__qualname__ for v in values))
            case _:
                assert_never(phase)

    def _waiting(self, interrupts: tuple[OpenInterrupt, ...]) -> ReportedWaiting:
        questions: list[Question] = []
        unanswerable: list[Unanswerable] = []
        for interrupt in interrupts:
            question_type = type(interrupt.value)
            name = question_type.__qualname__
            contract = self.answers.get(question_type)
            if contract is None:
                unanswerable.append(Unanswerable(name, interrupt.node))
                continue
            data = self.questions[question_type].dump(interrupt.value)
            questions.append(
                Question(
                    interrupt.interrupt_id,
                    name,
                    data,
                    contract.schema(),
                    contract.host_advice,
                )
            )
        return ReportedWaiting(tuple(questions), tuple(unanswerable))

    def _state(self, log: EventLog) -> JsonObject | None:
        if self.state is None:
            return None
        state: object = self.state(log)
        if not isinstance(state, dict):
            raise TypeError(
                f"state= returned {type(state).__name__}, not a dict. Return a dict "
                f"of JSON values from the state= function."
            )
        return state

    def _instruction(  # noqa: PLR0911 - one return per row of the rule table
        self, phase: ReportedPhase
    ) -> str:
        """The next step for the host in *phase*. `<p>` is `tool_prefix`.

        A refusal that depends on the phase points to this text. It writes no
        next step of its own.
        """
        p = self.tool_prefix
        stopped = (
            "Tell the person that the last turn stopped, and give the reason that "
            f"the phase states. {p}_send starts a new turn."
        )
        match phase:
            case ReportedWaiting(questions=()):
                return (
                    "Do not send or answer. This thread waits on a question that this "
                    "server cannot take. Tell the person that the server owner must "
                    "recover the thread."
                )
            case ReportedWaiting(questions=questions, unanswerable=unanswerable):
                return self._questions_step(questions) + (
                    " The thread also waits on an interrupt that no tool can answer. "
                    "Tell the person."
                    if unanswerable
                    else ""
                )
            case ReportedFailed():
                return (
                    "Do not send or answer. A step of the thread failed. Tell the "
                    "person that the server owner must recover the thread."
                )
            case ReportedUnfinished():
                return (
                    f"Do not send or answer. A turn can be live. Read {p}_status "
                    f"later. If the status stays, tell the person."
                )
            case ReportedStranded():
                return (
                    "Do not send or answer. The thread waits on a question of a step "
                    "that this server no longer runs. Tell the person that the server "
                    "owner must recover the thread."
                )
            case ReportedStopped(reason="max_rounds"):
                return f"The last turn passed the round limit of the server. {stopped}"
            case ReportedStopped(reason="abandoned" | "unresumable" | "halted"):
                return f"The last turn ended on a stop of the graph. {stopped}"
            case ReportedStopped():
                return (
                    "The last turn stopped before it ended. The server does not "
                    f"continue it. {stopped}"
                )
            case ReportedSettled():
                return (
                    f"The turn is finished. Show the result to the person. Call "
                    f"{p}_send only with an input that the person gives."
                )
            case ReportedNotStarted():
                return (
                    f"This thread holds no event. Call {p}_send only with an input "
                    f"that the person gives."
                )
            case _:
                assert_never(phase)

    def _questions_step(self, questions: tuple[Question, ...]) -> str:
        """The next step for the host on the open *questions*. It is not empty."""
        p = self.tool_prefix
        if any(q.host_advice is HostAdvice.ASK_PERSON for q in questions):
            return (
                f"Stop. Show each question to the person. Call {p}_answer only with "
                f"the answer of the person."
            )
        return (
            f"Answer each question with {p}_answer. Each answer must fit its "
            f"answer_schema."
        )


def _by_exact_class[C: AnswerContract | EventView](
    contracts: Sequence[C], argument: str
) -> dict[type, C]:
    """Each of *contracts* by its exact class. Raises `ValueError` for a repeat."""
    found: dict[type, C] = {}
    for contract in contracts:
        cls = contract.exact_class
        if cls in found:
            raise ValueError(
                f"{argument}= holds two contracts for {cls.__qualname__}. A class has "
                f"one contract. Remove one of them."
            )
        found[cls] = contract
    return found
