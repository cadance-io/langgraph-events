"""The thread report and the tool results that a host reads. Pure: no checkpoint."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Literal, assert_never

from pydantic import Field, TypeAdapter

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
from langgraph_events.mcp._contract import HostAdvice, View
from langgraph_events.mcp._schema_rules import (
    JsonObject,  # noqa: TC001 - pydantic reads it at runtime
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from langgraph_events._event import Event, Interrupted
    from langgraph_events._event_log import EventLog
    from langgraph_events._thread_phase import OpenInterrupt, ThreadPhase
    from langgraph_events.mcp._contract import AnswerContract, EventView


@dataclass(frozen=True)
class ShownEvent:
    """One event of the log that has a view. `index` is its position in the log."""

    index: int
    type: str
    data: JsonObject


@dataclass(frozen=True)
class EventsPage:
    """Shown events of the log from one index, in log order, up to a limit.

    `events` holds `limit` shown events at most.
    `next` is the `after` of the next read. With `omitted == 0`, it is the count
    of events in the log.
    `omitted` is the count of shown events with `index >= next`.
    """

    events: tuple[ShownEvent, ...]
    next: int
    omitted: int


@dataclass(frozen=True)
class Question:
    """One open interrupt that the host can answer.

    `interrupt_id` is `OpenInterrupt.interrupt_id`. An answer names it.
    `answer_schema` and `host_advice` come from the `Answer` contract of the
    exact class of the interrupt.
    """

    interrupt_id: str
    type: str
    data: JsonObject
    answer_schema: JsonObject
    host_advice: HostAdvice


@dataclass(frozen=True)
class Unanswerable:
    """One open interrupt that this server takes no answer for.

    The answer contracts hold no contract for the exact class of its value. The
    report gives no id for it. Only the server owner can close it.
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
    """The last run ended on a stop event. `reason` names the class of that event."""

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
    """The thread waits on an interrupt of a step that this graph cannot schedule.

    `types` holds the class name of each such interrupt. Its data, each failed
    step and each open question of another step stay on the server.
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
    `state` is `None` when the reporter has no state function.
    `instruction` is the next step for the host. `ThreadReporter` derives it
    from `phase`.
    """

    thread_id: str
    cursor: int
    phase: ReportedPhase
    state: JsonObject | None
    instruction: str


@dataclass(frozen=True)
class TurnRan:
    """The call ran a turn, and the run ended. `thread` is the thread after the run."""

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
    """The call read the thread. Nothing ran."""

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


@dataclass(frozen=True)
class InvalidInput:
    """The arguments do not fit the schema. Nothing ran. It holds no thread data.

    `errors` holds one line for each problem: the path of the value and the reason.
    """

    message: str
    errors: tuple[str, ...]
    outcome: Literal["invalid_input"] = "invalid_input"


@dataclass(frozen=True)
class ThreadRefused:
    """The server refused the thread of the call. It holds no thread data."""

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


def output_schema(tool: Literal["start", "send", "answer", "status"]) -> JsonObject:
    """One object schema for the results of one tool, tagged by `outcome`."""
    return {"type": "object", **TypeAdapter(_TOOL_RESULTS[tool]).json_schema()}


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

        An event is shown when `views` holds its exact class. The caller checks
        the range of *after* and *limit*.
        """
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
                    index, type(event).__name__, self.views[type(event)].dump(event)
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
                return ReportedStranded(tuple(type(v).__name__ for v in values))
            case _:
                assert_never(phase)

    def _waiting(self, interrupts: tuple[OpenInterrupt, ...]) -> ReportedWaiting:
        questions: list[Question] = []
        unanswerable: list[Unanswerable] = []
        for interrupt in interrupts:
            question_type = type(interrupt.value)
            name = question_type.__name__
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
        match phase:
            case ReportedWaiting(questions=()):
                return (
                    "This thread waits on a question that this server cannot take. "
                    "Tell the person."
                )
            case ReportedWaiting(questions=questions) if any(
                q.host_advice is HostAdvice.ASK_PERSON for q in questions
            ):
                return (
                    f"Stop. Show each question to the person. Call {p}_answer only "
                    f"with the answer of the person."
                )
            case ReportedWaiting():
                return (
                    f"Answer each question with {p}_answer. Each answer must fit its "
                    f"answer_schema."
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
                    "that this server no longer runs. Tell the person."
                )
            case ReportedStopped(reason="max_rounds"):
                return (
                    f"The last turn passed the round limit of the server. Tell the "
                    f"person. {p}_send starts a new turn."
                )
            case ReportedStopped(reason="abandoned" | "unresumable" | "halted"):
                return (
                    f"The last turn ended on a stop of the graph. {p}_send starts a "
                    f"new turn."
                )
            case ReportedStopped():
                return (
                    f"The last turn stopped before it ended. The server does not "
                    f"continue it. Tell the person. {p}_send starts a new turn."
                )
            case ReportedSettled() | ReportedNotStarted():
                return f"Send the next input with {p}_send."
            case _:
                assert_never(phase)


def _by_exact_class[C: AnswerContract | EventView](
    contracts: Sequence[C], argument: str
) -> dict[type, C]:
    """Each of *contracts* by its exact class. Raises `ValueError` for a repeat."""
    found: dict[type, C] = {}
    for contract in contracts:
        cls = contract.exact_class
        if cls in found:
            raise ValueError(
                f"{argument}= holds two contracts for {cls.__name__}. A class has "
                f"one contract. Remove one of them."
            )
        found[cls] = contract
    return found
