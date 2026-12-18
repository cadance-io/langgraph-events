"""MCP adapter layer for langgraph-events."""

try:
    import fastmcp  # noqa: F401
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "langgraph_events.mcp needs the 'mcp' extra. "
        "Run: pip install 'langgraph-events[mcp]'"
    ) from exc

from langgraph_events.mcp._contract import (
    Answer,
    AnswerContract,
    ContractError,
    Entry,
    EntryContract,
    EventView,
    HostAdvice,
    InvalidArgumentsError,
    View,
)

__all__ = [
    "Answer",
    "AnswerContract",
    "ContractError",
    "Entry",
    "EntryContract",
    "EventView",
    "HostAdvice",
    "InvalidArgumentsError",
    "View",
]
