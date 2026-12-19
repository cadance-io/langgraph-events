"""Wire contracts and tool results for a Model Context Protocol server."""

_EXTRA_MODULES = frozenset({"jsonschema", "pydantic"})

try:
    from langgraph_events.mcp._contract import (
        Answer,
        ContractError,
        Entry,
        HostAdvice,
        InvalidArgumentsError,
        View,
    )
    from langgraph_events.mcp._report import (
        AnswerRefused,
        AnswerResult,
        EventsPage,
        InvalidInput,
        Question,
        ReportedFailed,
        ReportedNotStarted,
        ReportedPhase,
        ReportedSettled,
        ReportedStopped,
        ReportedStranded,
        ReportedUnfinished,
        ReportedWaiting,
        SendRefused,
        SendResult,
        ShownEvent,
        StaleCursor,
        StaleInterruptId,
        StartResult,
        StatusResult,
        StopReason,
        ThreadRead,
        ThreadRefused,
        ThreadReport,
        TurnFailed,
        TurnRan,
        Unanswerable,
        to_wire,
    )
except ModuleNotFoundError as exc:
    if exc.name not in _EXTRA_MODULES:
        raise
    raise ModuleNotFoundError(
        f"langgraph_events.mcp needs the 'mcp' extra: {exc.name} is missing. "
        "Run: pip install 'langgraph-events[mcp]'"
    ) from exc

__all__ = [
    "Answer",
    "AnswerRefused",
    "AnswerResult",
    "ContractError",
    "Entry",
    "EventsPage",
    "HostAdvice",
    "InvalidArgumentsError",
    "InvalidInput",
    "Question",
    "ReportedFailed",
    "ReportedNotStarted",
    "ReportedPhase",
    "ReportedSettled",
    "ReportedStopped",
    "ReportedStranded",
    "ReportedUnfinished",
    "ReportedWaiting",
    "SendRefused",
    "SendResult",
    "ShownEvent",
    "StaleCursor",
    "StaleInterruptId",
    "StartResult",
    "StatusResult",
    "StopReason",
    "ThreadRead",
    "ThreadRefused",
    "ThreadReport",
    "TurnFailed",
    "TurnRan",
    "Unanswerable",
    "View",
    "to_wire",
]
