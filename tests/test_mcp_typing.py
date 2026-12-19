"""Static typing assertions for the wire contracts of ``langgraph_events.mcp``.

These are checked by **mypy**, not pytest. The bodies are typing-only.
Run: ``uv run mypy tests/test_mcp_typing.py``

Under strict ``warn_unused_ignores`` an unused ignore is an error, so each ignore
below proves that mypy rejects that call.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, assert_never

from langgraph_events import Event, EventGraph, IntegrationEvent, Interrupted
from langgraph_events.mcp import (
    Answer,
    AnswerRefused,
    AnswerResult,
    Entry,
    InvalidInput,
    StaleInterruptId,
    ThreadRefused,
    TurnFailed,
    TurnRan,
    TurnStreams,
    View,
)

if TYPE_CHECKING:
    from langgraph_events.mcp._contract import (
        AnswerContract,
        EntryContract,
        EventView,
    )


class StartReview(IntegrationEvent):
    title: str = ""


class ApprovalRequested(Interrupted):
    draft: str = ""


class ApprovalSubmitted(IntegrationEvent):
    approved: bool = False


class PlanApproval(Interrupted):
    plan: str = ""

    def approve(self, scope: str) -> Event:
        return ApprovalSubmitted(approved=bool(scope and self.plan))


class DraftWritten(IntegrationEvent):
    title: str = ""


@dataclass
class ScopeChoice:
    scope: str


@dataclass
class DraftCard:
    summary: str


def contracts_satisfy_the_protocols() -> None:
    entry: EntryContract = Entry.of(StartReview)
    answer: AnswerContract = Answer.of(ApprovalRequested, ApprovalSubmitted)
    view: EventView = View.of(DraftWritten)
    del entry, answer, view


def build_gets_the_exact_question_class() -> None:
    Answer(PlanApproval, ScopeChoice, lambda q, m: q.approve(m.scope))
    Answer(PlanApproval, ScopeChoice, lambda q, m: q.reject(m.scope))  # type: ignore[attr-defined]


def render_gets_the_exact_event_class() -> None:
    View(DraftWritten, DraftCard, lambda e: DraftCard(summary=e.title))
    View(DraftWritten, DraftCard, lambda e: DraftCard(summary=e.name))  # type: ignore[attr-defined]


def an_event_graph_is_a_turn_streams(graph: EventGraph) -> None:
    turns: TurnStreams = graph
    del turns


def each_operation_returns_its_own_union(result: AnswerResult) -> str:
    match result:
        case TurnRan() | TurnFailed():
            return result.thread.thread_id
        case StaleInterruptId() | AnswerRefused():
            return result.message
        case InvalidInput():
            return "\n".join(result.errors)
        case ThreadRefused():
            return result.message
        case _:
            assert_never(result)
