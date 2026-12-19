"""Wire contracts for a Model Context Protocol server of langgraph-events."""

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
except ModuleNotFoundError as exc:
    if exc.name not in _EXTRA_MODULES:
        raise
    raise ModuleNotFoundError(
        f"langgraph_events.mcp needs the 'mcp' extra: {exc.name} is missing. "
        "Run: pip install 'langgraph-events[mcp]'"
    ) from exc

__all__ = [
    "Answer",
    "ContractError",
    "Entry",
    "HostAdvice",
    "InvalidArgumentsError",
    "View",
]
