"""The four operations of an `MCPAdapter` as fastmcp tools.

Each tool checks its arguments before the adapter sees them. fastmcp does not
check the arguments of a `Tool` subclass against its `parameters`.
"""

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, NotRequired, TypedDict, cast

from fastmcp.server.dependencies import get_context
from fastmcp.tools import Tool, ToolResult
from mcp.types import ToolAnnotations
from pydantic import ConfigDict, Field, TypeAdapter, ValidationError

from langgraph_events.mcp._contract import JsonObject, JsonValue, escaped, json_path
from langgraph_events.mcp._report import (
    EVENT_LIMIT_MAX,
    InvalidInput,
    ToolResultCase,
    output_schema,
    to_wire,
)

if TYPE_CHECKING:
    from langgraph_events.mcp._adapter import MCPAdapter

_STRICT = ConfigDict(extra="forbid", strict=True)


class _StartArguments(TypedDict):
    __pydantic_config__ = _STRICT  # type: ignore[misc]
    input: dict[str, object]


class _SendArguments(TypedDict):
    __pydantic_config__ = _STRICT  # type: ignore[misc]
    thread_id: str
    cursor: Annotated[int, Field(ge=0)]
    input: dict[str, object]


class _AnswerArguments(TypedDict):
    __pydantic_config__ = _STRICT  # type: ignore[misc]
    thread_id: str
    interrupt_id: str
    answer: dict[str, object]


class _StatusArguments(TypedDict):
    __pydantic_config__ = _STRICT  # type: ignore[misc]
    thread_id: str
    after: NotRequired[Annotated[int, Field(ge=0)]]
    limit: NotRequired[Annotated[int, Field(ge=1, le=EVENT_LIMIT_MAX)]]


_ARGUMENTS_DO_NOT_FIT = (
    "The arguments do not fit the schema of the tool. Fix each line of errors, "
    "then call again."
)


@dataclass(frozen=True)
class _Envelope[A: Mapping[str, object]]:
    """The arguments of one tool: one type gives the schema and the check."""

    adapter: TypeAdapter[A]

    def schema(self, entry: JsonObject | None) -> JsonObject:
        """The `parameters` schema. *entry* replaces the schema of `input`.

        The `$defs` of *entry* go to the root, because a `$ref` resolves from
        the root of `parameters`.
        """
        schema: JsonObject = self.adapter.json_schema()
        if entry is not None:
            entry = dict(entry)
            definitions = entry.pop("$defs", None)
            properties = cast("JsonObject", schema["properties"])
            properties["input"] = entry
            if definitions is not None:
                schema["$defs"] = definitions
        return schema

    def check(self, arguments: Mapping[str, object]) -> A | InvalidInput:
        """The checked *arguments*, or the problems with them.

        A string or a key with a lone surrogate gives a line first, because
        it has no JSON form.
        """
        surrogates = list(_lone_surrogates(cast("JsonValue", arguments), ()))
        if surrogates:
            return InvalidInput.of(_ARGUMENTS_DO_NOT_FIT, surrogates)
        try:
            return self.adapter.validate_python(arguments)
        except ValidationError as exc:
            return InvalidInput.of(
                _ARGUMENTS_DO_NOT_FIT,
                [f"{json_path(tuple(e['loc']))}: {e['msg']}" for e in exc.errors()],
            )


def _has_lone_surrogate(text: str) -> bool:
    return any("\ud800" <= c <= "\udfff" for c in text)


def _lone_surrogates(value: JsonValue, where: tuple[int | str, ...]) -> list[str]:
    """One line for each string and each key of *value* with a lone surrogate."""
    if isinstance(value, str):
        return (
            [f"{json_path(where)}: the string holds a lone surrogate"]
            if _has_lone_surrogate(value)
            else []
        )
    if isinstance(value, list):
        return [
            line
            for index, item in enumerate(value)
            for line in _lone_surrogates(item, (*where, index))
        ]
    if isinstance(value, dict):
        lines: list[str] = []
        for key, item in value.items():
            if _has_lone_surrogate(key):
                path = json_path(where) + "." + escaped(key)
                lines.append(f"{path}: the key holds a lone surrogate")
            else:
                lines.extend(_lone_surrogates(item, (*where, key)))
        return lines
    return []


_START = _Envelope(TypeAdapter(_StartArguments))
_SEND = _Envelope(TypeAdapter(_SendArguments))
_ANSWER = _Envelope(TypeAdapter(_AnswerArguments))
_STATUS = _Envelope(TypeAdapter(_StatusArguments))


class _OperationTool(Tool):
    """One operation of an adapter as a tool.

    `operation` gets the arguments of the call, and returns one result.
    """

    operation: Callable[[Mapping[str, object]], Awaitable[ToolResultCase]]

    async def run(self, arguments: dict[str, Any]) -> ToolResult:
        """The result as structured content, and one summary line as content."""
        result = await self.operation(arguments)
        wire = to_wire(result)
        thread = wire.get("thread")
        summary = thread["instruction"] if isinstance(thread, dict) else wire["message"]
        return ToolResult(
            content=f"{result.outcome}: {summary}", structured_content=wire
        )


async def _report_progress(
    progress: float, total: float | None, message: str | None
) -> None:
    await get_context().report_progress(progress, total, message)


def adapter_tools(
    adapter: MCPAdapter, name: str, entry: JsonObject, *, can_start: bool
) -> tuple[Tool, ...]:
    """The tools of *adapter*, with *name* as prefix and *entry* as input schema.

    The start tool is first, and only when *can_start* is true.
    """

    async def start(arguments: Mapping[str, object]) -> ToolResultCase:
        checked = _START.check(arguments)
        if isinstance(checked, InvalidInput):
            return checked
        return await adapter.start(
            cast("JsonValue", checked["input"]), progress=_report_progress
        )

    async def send(arguments: Mapping[str, object]) -> ToolResultCase:
        checked = _SEND.check(arguments)
        if isinstance(checked, InvalidInput):
            return checked
        return await adapter.send(
            checked["thread_id"],
            checked["cursor"],
            cast("JsonValue", checked["input"]),
            progress=_report_progress,
        )

    async def answer(arguments: Mapping[str, object]) -> ToolResultCase:
        checked = _ANSWER.check(arguments)
        if isinstance(checked, InvalidInput):
            return checked
        return await adapter.answer(
            checked["thread_id"],
            checked["interrupt_id"],
            cast("JsonValue", checked["answer"]),
            progress=_report_progress,
        )

    async def status(arguments: Mapping[str, object]) -> ToolResultCase:
        checked = _STATUS.check(arguments)
        if isinstance(checked, InvalidInput):
            return checked
        if "limit" in checked:
            return await adapter.status(
                checked["thread_id"],
                after=checked.get("after"),
                limit=checked["limit"],
            )
        return await adapter.status(checked["thread_id"], after=checked.get("after"))

    tools = (
        _OperationTool(
            name=f"{name}_send",
            description=(
                "Send the next input to a thread. Pass the cursor of the last "
                "result of this thread."
            ),
            parameters=_SEND.schema(entry),
            output_schema=output_schema("send"),
            operation=send,
        ),
        _OperationTool(
            name=f"{name}_answer",
            description=(
                "Answer one open question of a thread. Pass the interrupt_id of the "
                "question and an answer that fits its answer_schema. Give an answer "
                "that the person decided, unless the host_advice of the question is "
                "host_can_decide."
            ),
            parameters=_ANSWER.schema(None),
            output_schema=output_schema("answer"),
            operation=answer,
        ),
        _OperationTool(
            name=f"{name}_status",
            description=(
                "Read a thread. It changes nothing. Pass after to read events from "
                "that index."
            ),
            parameters=_STATUS.schema(None),
            output_schema=output_schema("status"),
            annotations=ToolAnnotations.model_validate({"readOnlyHint": True}),
            operation=status,
        ),
    )
    if not can_start:
        return tools
    start_tool = _OperationTool(
        name=f"{name}_start",
        description=(
            "Start a new thread with the first input. The result holds the "
            "thread_id for each later call."
        ),
        parameters=_START.schema(entry),
        output_schema=output_schema("start"),
        operation=start,
    )
    return (start_tool, *tools)
