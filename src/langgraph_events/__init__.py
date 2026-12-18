"""langgraph-events — Opinionated event-driven abstraction for LangGraph."""

from typing import Any

from langgraph_events._custom_event import (
    STATE_SNAPSHOT_EVENT_NAME,
    aemit_custom,
    aemit_state_snapshot,
    emit_custom,
    emit_state_snapshot,
)
from langgraph_events._event import (
    Abandoned,
    Cancelled,
    CancelledOnSignal,
    Command,
    Dismissed,
    DomainEvent,
    Event,
    Halted,
    HandlerAbandoned,
    HandlerAbandonedOnDeadline,
    HandlerAbandonedOnSignal,
    HandlerCutOnSignal,
    HandlerRaised,
    HandlerRetried,
    IntegrationEvent,
    Interrupted,
    Invariant,
    InvariantViolated,
    MaxRoundsExceeded,
    MessageEvent,
    Namespace,
    Resumed,
    RunPaused,
    RunPausedOnDeadline,
    RunPausedOnSignal,
    Scatter,
    SystemEvent,
    SystemPromptSet,
    Unresumable,
    on_namespace_finalize,
)
from langgraph_events._event_log import (
    Cause,
    CauseValue,
    EventLog,
    FrameworkEvent,
    NotRecorded,
    SourceDropped,
    UnknownCause,
)
from langgraph_events._graph import (
    EventGraph,
    GraphState,
    LLMStreamEnd,
    LLMToken,
    LLMToolCallChunk,
    ThreadPausedError,
    UnresumableError,
)
from langgraph_events._handler import (
    ServiceRequirement,
    on,
)
from langgraph_events._handler_call import RawInterruptError
from langgraph_events._namespace import NamespaceModel
from langgraph_events._namespace._command_privacy import CommandPrivacyError
from langgraph_events._namespace._smells import (
    CommandChainWarning,
    DomainPatternWarning,
)
from langgraph_events._open_questions import UnreadableInterruptError
from langgraph_events._reducer import (
    RESET,
    SKIP,
    BaseReducer,
    Derived,
    Foldable,
    FoldReducer,
    Reducer,
    ReducerNotSetError,
    ScalarReducer,
    SkipType,
    message_reducer,
)
from langgraph_events._reflection import QueryTool, Reflection
from langgraph_events._retry import RetryPolicy
from langgraph_events._revival import (
    ConstructorRaised,
    RevivedRaw,
    UnjudgedLoss,
    ValidationFailed,
    ValidationIssue,
    ValueJudgment,
)
from langgraph_events._rewrite import RewriteReport, ThreadRewrite
from langgraph_events._run_signals import ResumeStoppedError
from langgraph_events._services import RunScoped
from langgraph_events._store import EventStore
from langgraph_events._thread_phase import (
    Blocked,
    Failed,
    NotStarted,
    OpenInterrupt,
    Settled,
    Stopped,
    Stranded,
    ThreadPhase,
    Unfinished,
    Waiting,
)
from langgraph_events._topology import EventTopology, OrphanedEventWarning
from langgraph_events._types import (
    HandlerReturn as HandlerReturn,  # re-exported without promoting into __all__
)
from langgraph_events._types import PauseSignal
from langgraph_events._warn import warn_user

# --- Deprecated top-level aliases ----------------------------------------
# Kept callable for one minor version; emits ``DeprecationWarning`` per access.
# Drop in a future release. Names listed here are intentionally absent from
# ``__all__`` so ``from langgraph_events import *`` does not pull them in.
_DEPRECATED_AGUI_ALIASES: dict[str, str] = {
    "FrontendToolCallRequested": "langgraph_events.agui",
}


def __getattr__(name: str) -> Any:  # noqa: ANN401 - module __getattr__ returns lazily imported members
    target_module = _DEPRECATED_AGUI_ALIASES.get(name)
    if target_module is None:
        raise AttributeError(f"module 'langgraph_events' has no attribute {name!r}")
    import importlib  # noqa: PLC0415

    warn_user(
        f"'langgraph_events.{name}' has moved to '{target_module}.{name}'. "
        f"Update imports to 'from {target_module} import {name}'. The "
        f"top-level alias will be removed in a future release.",
        DeprecationWarning,
    )
    return getattr(importlib.import_module(target_module), name)


__all__ = [
    "RESET",
    "SKIP",
    "STATE_SNAPSHOT_EVENT_NAME",
    "Abandoned",
    "BaseReducer",
    "Blocked",
    "Cancelled",
    "CancelledOnSignal",
    "Cause",
    "CauseValue",
    "Command",
    "CommandChainWarning",
    "CommandPrivacyError",
    "ConstructorRaised",
    "Derived",
    "Dismissed",
    "DomainEvent",
    "DomainPatternWarning",
    "Event",
    "EventGraph",
    "EventLog",
    "EventStore",
    "EventTopology",
    "Failed",
    "FoldReducer",
    "Foldable",
    "FrameworkEvent",
    "GraphState",
    "Halted",
    "HandlerAbandoned",
    "HandlerAbandonedOnDeadline",
    "HandlerAbandonedOnSignal",
    "HandlerCutOnSignal",
    "HandlerRaised",
    "HandlerRetried",
    "IntegrationEvent",
    "Interrupted",
    "Invariant",
    "InvariantViolated",
    "LLMStreamEnd",
    "LLMToken",
    "LLMToolCallChunk",
    "MaxRoundsExceeded",
    "MessageEvent",
    "Namespace",
    "NamespaceModel",
    "NotRecorded",
    "NotStarted",
    "OpenInterrupt",
    "OrphanedEventWarning",
    "PauseSignal",
    "QueryTool",
    "RawInterruptError",
    "Reducer",
    "ReducerNotSetError",
    "Reflection",
    "ResumeStoppedError",
    "Resumed",
    "RetryPolicy",
    "RevivedRaw",
    "RewriteReport",
    "RunPaused",
    "RunPausedOnDeadline",
    "RunPausedOnSignal",
    "RunScoped",
    "ScalarReducer",
    "Scatter",
    "ServiceRequirement",
    "Settled",
    "SkipType",
    "SourceDropped",
    "Stopped",
    "Stranded",
    "SystemEvent",
    "SystemPromptSet",
    "ThreadPausedError",
    "ThreadPhase",
    "ThreadRewrite",
    "Unfinished",
    "UnjudgedLoss",
    "UnknownCause",
    "UnreadableInterruptError",
    "Unresumable",
    "UnresumableError",
    "ValidationFailed",
    "ValidationIssue",
    "ValueJudgment",
    "Waiting",
    "aemit_custom",
    "aemit_state_snapshot",
    "emit_custom",
    "emit_state_snapshot",
    "message_reducer",
    "on",
    "on_namespace_finalize",
]
