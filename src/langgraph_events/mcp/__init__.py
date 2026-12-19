"""An `EventGraph` as tools of a Model Context Protocol server: the adapter, the wire
contracts and the tool results."""

_EXTRA_MODULES = frozenset({"fastmcp", "jsonschema", "pydantic"})

try:
    from langgraph_events.mcp._adapter import (
        EventLoopTurnLock,
        MCPAdapter,
        Progress,
        StoredThreadIdError,
        ThreadAction,
        ThreadRefusedError,
        ThreadScope,
        TurnLock,
        TurnStreams,
    )
    from langgraph_events.mcp._contract import (
        Answer,
        ContractError,
        Entry,
        HostAdvice,
        InvalidArgumentsError,
        View,
    )
    from langgraph_events.mcp._report import (
        EVENT_LIMIT_DEFAULT,
        EVENT_LIMIT_MAX,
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
    "EVENT_LIMIT_DEFAULT",
    "EVENT_LIMIT_MAX",
    "Answer",
    "AnswerRefused",
    "AnswerResult",
    "ContractError",
    "Entry",
    "EventLoopTurnLock",
    "EventsPage",
    "HostAdvice",
    "InvalidArgumentsError",
    "InvalidInput",
    "MCPAdapter",
    "Progress",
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
    "StoredThreadIdError",
    "ThreadAction",
    "ThreadRead",
    "ThreadRefused",
    "ThreadRefusedError",
    "ThreadReport",
    "ThreadScope",
    "TurnFailed",
    "TurnLock",
    "TurnRan",
    "TurnStreams",
    "Unanswerable",
    "View",
    "to_wire",
]
