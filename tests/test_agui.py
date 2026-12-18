"""AG-UI adapter tests — BDD-style with real EventGraph, no HTTP."""

import asyncio
import json
import logging
import pickle
import warnings
from typing import Any, NoReturn

import pytest
import pytest_asyncio
from ag_ui.core import (
    AudioPart,
    BaseEvent,
    CustomEvent,
    DataSource,
    DocumentPart,
    EventType,
    FileSource,
    ImagePart,
    ResumeEntry,
    RunAgentInput,
    RunErrorEvent,
    RunFinishedCancelledOutcome,
    RunFinishedEvent,
    RunFinishedInterruptOutcome,
    TextPart,
    Tool,
    UrlSource,
    VideoPart,
)
from ag_ui.core import Interrupt as AguiInterrupt
from ag_ui.core import ToolMessage as AguiToolMessage
from ag_ui.core import UserMessage as AguiUserMessage
from conftest import (
    A_DATACLASS_THAT_CANNOT_BE_REBUILT_READS_AS_A_DICT,
    EACH_INTERRUPT_HAS_ITS_OWN_ID,
    Counted,
    LoadCountingSaver,
    count_to_twenty,
)
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig  # noqa: TC002 -- @on resolves it
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command as LGCommand
from langgraph.types import interrupt as lg_interrupt
from pydantic import BaseModel

from langgraph_events import (
    SKIP,
    CancelledOnSignal,
    Derived,
    Dismissed,
    Event,
    EventGraph,
    EventLog,
    HandlerCutOnSignal,
    IntegrationEvent,
    Interrupted,
    MessageEvent,
    Reducer,
    RunPaused,
    RunPausedOnSignal,
    ScalarReducer,
    SkipType,
    message_reducer,
    on,
)
from langgraph_events.agui import (
    AGUI_HELD_PARTS_KEY,
    AGUIAdapter,
    FrontendStateMutated,
    FrontendToolCallRequested,
    InterruptedWithPayload,
    MapperContext,
    RunRefusedError,
    UnmappedEventError,
    agui_messages_to_langchain,
    build_langchain_tools,
    detect_new_tool_results,
    extract_resume_input,
    held_parts,
)
from langgraph_events.agui._mappers import _warned_classes, _warned_extras

# ---------------------------------------------------------------------------
# Test event classes
# ---------------------------------------------------------------------------


class UserAsked(IntegrationEvent):
    question: str = ""

    def agui_dict(self) -> dict[str, Any]:
        return {"question": self.question}


class AgentReplied(IntegrationEvent, MessageEvent):
    message: AIMessage = None  # type: ignore[assignment]


class AgentCalledTools(IntegrationEvent, MessageEvent):
    message: AIMessage = None  # type: ignore[assignment]


class ToolsExecuted(IntegrationEvent, MessageEvent):
    messages: tuple[ToolMessage, ...] = ()


class AgentAndToolMessages(IntegrationEvent, MessageEvent):
    messages: tuple[Any, ...] = ()


class UserSent(IntegrationEvent, MessageEvent):
    message: HumanMessage = None  # type: ignore[assignment]

    def agui_dict(self) -> dict[str, Any]:
        return {"content": self.message.content if self.message else ""}


class FollowUpReply(IntegrationEvent, MessageEvent):
    message: AIMessage = None  # type: ignore[assignment]


class TaskCreated(IntegrationEvent):
    title: str = ""

    def agui_dict(self) -> dict[str, Any]:
        return {"title": self.title}


class ApprovalRequested(Interrupted):
    draft: str = ""

    def agui_dict(self) -> dict[str, Any]:
        return {"draft": self.draft}

    def agui_answer(self, payload: Any) -> ApprovalGiven:
        return ApprovalGiven(approved=payload["approved"], draft=self.draft)


class PlainInterrupt(Interrupted):
    """An Interrupted subclass with no AG-UI mapping (no agui_dict())."""


class _ReviewPayload(dict):
    pass


class ReviewWithPayload(InterruptedWithPayload[_ReviewPayload]):
    """Payload-typed interrupt without an explicit agui_dict() override."""

    draft: str = ""

    def interrupt_payload(self) -> _ReviewPayload:
        return _ReviewPayload(kind="review", draft=self.draft)


_UNMAPPABLE_BLOCK = {"type": "custom", "data": 1}
"""A block that LangChain reads as non-standard, so it has no AG-UI content part."""


class Note(BaseModel):
    """A client value with an optional field, to check the None on the wire."""

    text: str
    owner: str | None = None


class ApprovalGiven(IntegrationEvent):
    approved: bool = True
    draft: str = ""

    def agui_dict(self) -> dict[str, Any]:
        return {"approved": self.approved}


class PhaseA(IntegrationEvent, MessageEvent):
    messages: tuple[Any, ...] = ()


class PhaseB(IntegrationEvent, MessageEvent):
    messages: tuple[Any, ...] = ()


class SystemPromptDelivered(IntegrationEvent, MessageEvent):
    message: SystemMessage = None  # type: ignore[assignment]


class ErrorTrigger(IntegrationEvent):
    def agui_dict(self) -> dict[str, Any]:
        return {}


# Module-level event classes used as handler return annotations in the
# test bodies below. Defining them inline would break get_type_hints()
# resolution (see CLAUDE.md forward-reference convention).


class PlainEvent(IntegrationEvent):
    value: str = "no-dict"


class NoDict1(IntegrationEvent):
    x: int = 0


class NoDict2(IntegrationEvent):
    x: int = 0


class DraftUserSent(IntegrationEvent, MessageEvent):
    message: HumanMessage = None  # type: ignore[assignment]


class AgentDrafted(IntegrationEvent, MessageEvent):
    message: AIMessage = None  # type: ignore[assignment]


class AgentRevised(IntegrationEvent, MessageEvent):
    message: AIMessage = None  # type: ignore[assignment]


class MultimodalReply(IntegrationEvent, MessageEvent):
    message: AIMessage = None  # type: ignore[assignment]


class NamedEvent(IntegrationEvent):
    data: str = ""

    @property
    def agui_event_name(self) -> str:
        return "custom.named"

    def agui_dict(self) -> dict[str, Any]:
        return {"data": self.data}


class NameOnlyEvent(IntegrationEvent):
    data: str = ""

    @property
    def agui_event_name(self) -> str:
        return "custom.name"


class ValuedEvent(IntegrationEvent):
    """Base for the value-only integration events used below."""

    value: str = ""

    def agui_dict(self) -> dict[str, Any]:
        return {"value": self.value}


class StepA(ValuedEvent):
    pass


class StepB(ValuedEvent):
    pass


class FocusLogged(ValuedEvent):
    pass


class FocusEcho(IntegrationEvent):
    """Module-level for handler-annotation type resolution (per CLAUDE.md).

    Used by the C1 regression test that primes an accumulator reducer
    before a resume.
    """

    value: str = ""


# ---------------------------------------------------------------------------
# Shared handlers
#
# The plain, content-only handlers that most scenarios below only need as
# something for the adapter to run.  Scenario-specific handlers stay inline.
# ---------------------------------------------------------------------------


@on(UserAsked)
def reply(event: UserAsked) -> AgentReplied:
    return AgentReplied(message=AIMessage(content="ok"))


@on(UserAsked)
def reply_hi(event: UserAsked) -> AgentReplied:
    return AgentReplied(message=AIMessage(content="hi"))


@on(UserAsked)
def echo_question(event: UserAsked) -> AgentReplied:
    return AgentReplied(message=AIMessage(content=event.question))


@on(UserAsked)
def reply_hello(event: UserAsked) -> AgentReplied:
    return AgentReplied(message=AIMessage(content="hello"))


@on(UserAsked)
def reply_done(event: UserAsked) -> AgentReplied:
    return AgentReplied(message=AIMessage(content="done"))


@on(UserAsked)
def ask_approval(event: UserAsked) -> ApprovalRequested:
    return ApprovalRequested(draft="needs approval")


@on(UserAsked)
def ask_ok(event: UserAsked) -> ApprovalRequested:
    return ApprovalRequested(draft="ok?")


@on(UserAsked)
def ask_draft(event: UserAsked) -> ApprovalRequested:
    return ApprovalRequested(draft="draft")


@on(UserAsked)
def ask_pending(event: UserAsked) -> ApprovalRequested:
    return ApprovalRequested(draft="pending")


@on(UserAsked)
def ask_ship(event: UserAsked) -> ApprovalRequested:
    return ApprovalRequested(draft="ship it?")


@on(UserAsked)
def ask_twice(event: UserAsked) -> AgentReplied:
    lg_interrupt(ApprovalRequested(draft="first"))
    lg_interrupt(ApprovalRequested(draft="second"))
    return AgentReplied(message=AIMessage(content="Approved twice!"))


@on(UserAsked)
def ask_twice_for_answers(event: UserAsked) -> AgentReplied:
    """Pauses two times in one step, and replies with the two answers in order."""
    first: ApprovalGiven = lg_interrupt(ApprovalRequested(draft="first"))
    second: ApprovalGiven = lg_interrupt(ApprovalRequested(draft="second"))
    return AgentReplied(
        message=AIMessage(
            content=f"{first.draft}={first.approved},{second.draft}={second.approved}"
        )
    )


@on(UserAsked)
def ask_plain_interrupt(event: UserAsked) -> PlainInterrupt:
    return PlainInterrupt()


@on(ApprovalGiven)
def approve(event: ApprovalGiven) -> AgentReplied:
    return AgentReplied(message=AIMessage(content="Approved!"))


@on(ApprovalGiven)
def finish(event: ApprovalGiven) -> AgentReplied:
    return AgentReplied(message=AIMessage(content="done"))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_input(**overrides: Any) -> RunAgentInput:
    defaults: dict[str, Any] = {
        "thread_id": "thread-1",
        "run_id": "run-1",
        "state": {},
        "messages": [],
        "tools": [],
        "context": [],
        "forwarded_props": {},
    }
    defaults.update(overrides)
    return RunAgentInput(**defaults)


async def _collect(adapter: AGUIAdapter, input_data: RunAgentInput) -> list[BaseEvent]:
    events: list[BaseEvent] = []
    async for event in adapter.stream(input_data):
        events.append(event)
    return events


def _types(events: list[BaseEvent]) -> list[EventType]:
    return [e.type for e in events]


def _ask(question: str = "go") -> Any:
    """Seed factory producing ``UserAsked(question=...)``."""
    return lambda inp: UserAsked(question=question)


def _config(thread_id: str) -> dict[str, Any]:
    """The LangGraph runnable config for ``thread_id``."""
    return {"configurable": {"thread_id": thread_id}}


def _graph(*handlers: Any, **overrides: Any) -> EventGraph:
    """``EventGraph`` with the ``message_reducer()`` these tests always install."""
    overrides.setdefault("reducers", [message_reducer()])
    return EventGraph(list(handlers), **overrides)


def _refusing(*_: Any) -> NoReturn:
    """Seed or resume factory that refuses the run."""
    raise RunRefusedError("too_large", "The file is too large.")


async def _stored_events(graph: Any, thread_id: str) -> list[Any]:
    """The events that the checkpoint of ``thread_id`` holds."""
    snapshot = await graph.compiled.aget_state(_config(thread_id))
    return list(snapshot.values.get("events", []))


async def _paused(thread_id: str) -> EventGraph:
    """A graph whose thread ``thread_id`` waits on ``ApprovalRequested``."""
    graph = _graph(ask_approval, approve, checkpointer=MemorySaver())
    await graph.ainvoke(UserAsked(question="go"), config=_config(thread_id))
    return graph


def _assert_refused(events: list[BaseEvent]) -> None:
    """The run starts, then ends with the refusal of ``_refusing``."""
    assert _types(events) == [EventType.RUN_STARTED, EventType.RUN_ERROR]
    assert events[-1].code == "too_large"
    assert events[-1].message == "The file is too large."


def _adapter(graph: Any, **overrides: Any) -> AGUIAdapter:
    """``AGUIAdapter`` seeded with ``UserAsked(question="go")`` by default."""
    overrides.setdefault("seed_factory", _ask())
    return AGUIAdapter(graph=graph, **overrides)


async def _stream(
    graph: Any,
    input_data: RunAgentInput | None = None,
    **overrides: Any,
) -> list[BaseEvent]:
    """Drain ``stream`` on the default adapter for ``graph``."""
    return await _collect(_adapter(graph, **overrides), input_data or _make_input())


async def _resume(
    graph: Any,
    input_data: RunAgentInput,
    **overrides: Any,
) -> list[BaseEvent]:
    """Stream the resume branch: an unused seed plus an ``ApprovalGiven`` resume."""
    overrides.setdefault("seed_factory", _ask("unused"))
    overrides.setdefault("resume_factory", lambda inp: ApprovalGiven(approved=True))
    return await _stream(graph, input_data, **overrides)


async def _stream_warnings(graph: Any, runs: int = 1, **overrides: Any) -> list[Any]:
    """Stream ``graph`` ``runs`` times on one adapter; return the warnings raised."""
    adapter = _adapter(graph, **overrides)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(runs):
            await _collect(adapter, _make_input())
    return list(caught)


async def _connect(
    graph: Any,
    input_data: RunAgentInput | None = None,
    **overrides: Any,
) -> list[BaseEvent]:
    """Drain ``connect`` on the default adapter for ``graph``."""
    adapter = _adapter(graph, **overrides)
    return [event async for event in adapter.connect(input_data or _make_input())]


def _emitting(message: Any) -> Any:
    """A handler emitting ``message`` through the ``MessageEvent`` for its type."""

    @on(UserAsked)
    def emit_system(event: UserAsked) -> SystemPromptDelivered:
        return SystemPromptDelivered(message=message)

    @on(UserAsked)
    def emit_human(event: UserAsked) -> UserSent:
        return UserSent(message=message)

    @on(UserAsked)
    def emit_tool(event: UserAsked) -> ToolsExecuted:
        return ToolsExecuted(messages=(message,))

    @on(UserAsked)
    def emit_ai(event: UserAsked) -> AgentReplied:
        return AgentReplied(message=message)

    if isinstance(message, SystemMessage):
        return emit_system
    if isinstance(message, HumanMessage):
        return emit_human
    if isinstance(message, ToolMessage):
        return emit_tool
    return emit_ai


async def _emit(message: Any, **overrides: Any) -> list[BaseEvent]:
    """Stream a one-handler graph whose only output is ``message``."""
    return await _stream(_graph(_emitting(message)), **overrides)


def _llm_replier(*responses: str) -> Any:
    """A ``UserAsked`` handler streaming ``responses`` from a fake chat model."""
    llm = FakeListChatModel(responses=list(responses), sleep=0)

    @on(UserAsked)
    async def stream_reply(
        event: UserAsked, messages: list[BaseMessage]
    ) -> AgentReplied:
        response = await llm.ainvoke([*messages, HumanMessage(content=event.question)])
        return AgentReplied(message=response)

    return stream_reply


def _agui_tool_message(**fields: Any) -> AguiToolMessage:
    """An inbound AG-UI tool message; ``fields`` override the defaults."""
    defaults: dict[str, Any] = {
        "id": "m-1",
        "role": "tool",
        "content": "42",
        "tool_call_id": "tc-1",
    }
    defaults.update(fields)
    return AguiToolMessage(**defaults)


def _tool_input(**fields: Any) -> RunAgentInput:
    """``RunAgentInput`` carrying a single inbound AG-UI tool message."""
    return _make_input(messages=[_agui_tool_message(**fields)])


def _patch_astream(monkeypatch: Any, target: Any, *frames: Any) -> list[dict[str, Any]]:
    """Stub ``target.astream_events`` to yield ``frames``; return recorded kwargs."""
    calls: list[dict[str, Any]] = []

    async def fake_astream_events(seed: Any, **kwargs: Any) -> Any:
        del seed
        calls.append(
            {
                key: kwargs[key]
                for key in (
                    "include_reducers",
                    "include_llm_tokens",
                    "include_custom_events",
                    "config",
                )
            }
        )
        for frame in frames:
            yield frame

    monkeypatch.setattr(target, "astream_events", fake_astream_events)
    return calls


def _task_mapper(name: str, key: str) -> Any:
    """A mapper claiming ``TaskCreated`` as the custom AG-UI event ``name``."""

    class TaskMapper:
        def map(self, event: Any, ctx: Any) -> Any:
            if isinstance(event, TaskCreated):
                return [
                    CustomEvent(
                        type=EventType.CUSTOM,
                        name=name,
                        value={key: event.title},
                    )
                ]
            return None

    return TaskMapper()


def _chat_model_end(run_id: str, message: AIMessage) -> dict[str, Any]:
    """A raw LangChain ``on_chat_model_end`` stream event."""
    return {"event": "on_chat_model_end", "run_id": run_id, "data": {"output": message}}


def _patch_compiled_astream(monkeypatch: Any, graph: Any, *events: Any) -> None:
    """Stub ``graph.compiled.astream_events`` to yield raw LangChain ``events``."""

    async def fake_astream(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        for event in events:
            yield event

    monkeypatch.setattr(graph.compiled, "astream_events", fake_astream)


_TOOL_CALL_TRIPLE = [
    EventType.TOOL_CALL_START,
    EventType.TOOL_CALL_ARGS,
    EventType.TOOL_CALL_END,
]


def _tool_call_types(events: list[BaseEvent]) -> list[EventType]:
    """The ``TOOL_CALL_*`` event types in ``events``, in emission order."""
    return [e.type for e in events if e.type in _TOOL_CALL_TRIPLE]


def _of_type(events: list[BaseEvent], event_type: EventType) -> list[Any]:
    return [e for e in events if e.type == event_type]


def _custom(events: list[BaseEvent], name: str) -> list[Any]:
    return [e for e in _of_type(events, EventType.CUSTOM) if e.name == name]


class _PauseMapper:
    """Map each ``RunPaused`` of class *cause* to a ``run.paused`` custom event."""

    def __init__(self, cause: type[RunPaused] = RunPaused) -> None:
        self._cause = cause

    def map(self, event: Event, ctx: MapperContext) -> list[BaseEvent] | None:
        if not isinstance(event, self._cause):
            return None
        return [
            CustomEvent(
                type=EventType.CUSTOM,
                name="run.paused",
                value={"elapsed_seconds": event.elapsed_seconds},
            )
        ]


def _snapshots(events: list[BaseEvent]) -> list[Any]:
    return _of_type(events, EventType.MESSAGES_SNAPSHOT)


def _last_snapshot(events: list[BaseEvent]) -> Any:
    snapshots = _snapshots(events)
    assert len(snapshots) >= 1
    return snapshots[-1]


def _snapshot_messages(events: list[BaseEvent]) -> list[Any]:
    """Messages of the final ``MESSAGES_SNAPSHOT`` (asserting one was emitted)."""
    return list(_last_snapshot(events).messages)


def _by_role(messages: list[Any], role: str) -> list[Any]:
    return [m for m in messages if m.role == role]


def _roled(events: list[BaseEvent], role: str) -> list[Any]:
    """Messages with ``role`` in the final ``MESSAGES_SNAPSHOT``."""
    return _by_role(_snapshot_messages(events), role)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def describe_default_state_projection():
    """Direct coverage of the framework-strip layer.

    Module-internal but load-bearing: every snapshot (outbound + inbound)
    flows through it.  A regression here would silently leak framework
    channels (``events``, ``_cursor``, …) or dedicated AG-UI keys
    (``messages``) to clients — so we test it directly, independent of
    the AGUIAdapter integration that also exercises it.
    """

    def when_input_has_framework_keys():
        def it_strips_them():
            from langgraph_events.agui._state import _default_state_projection

            result = _default_state_projection(
                {
                    "events": ["audit-log"],
                    "_cursor": 7,
                    "_pending": [],
                    "_round": 3,
                    "focus": "scene-1",
                }
            )
            assert result == {"focus": "scene-1"}

    def when_input_has_messages_key():
        def it_strips_the_dedicated_channel():
            from langgraph_events.agui._state import _default_state_projection

            result = _default_state_projection({"messages": ["m1"], "focus": "scene-2"})
            assert result == {"focus": "scene-2"}

    def when_input_has_only_user_keys():
        def it_passes_them_through_unchanged():
            from langgraph_events.agui._state import _default_state_projection

            payload = {"focus": "scene-3", "scene": "@scene-3", "count": 7}
            assert _default_state_projection(payload) == payload

    def when_input_is_empty():
        def it_returns_empty():
            from langgraph_events.agui._state import _default_state_projection

            assert _default_state_projection({}) == {}


def describe_AGUIAdapter():
    def describe_stream():
        @pytest.fixture
        def simple_graph():
            @on(UserAsked)
            def reply(event: UserAsked) -> AgentReplied:
                return AgentReplied(
                    message=AIMessage(content=f"Answer to: {event.question}")
                )

            return _graph(reply)

        def when_default_configuration():
            async def it_emits_run_started_and_finished(simple_graph):
                events = await _stream(simple_graph, seed_factory=_ask("hi"))

                assert events[0].type == EventType.RUN_STARTED
                assert events[0].thread_id == "thread-1"
                assert events[0].run_id == "run-1"
                assert events[-1].type == EventType.RUN_FINISHED
                assert events[-1].thread_id == "thread-1"

            async def it_delivers_ai_messages_via_snapshot(simple_graph):
                events = await _stream(simple_graph, seed_factory=_ask("hello"))

                ai_msgs = _roled(events, "assistant")
                assert len(ai_msgs) >= 1
                assert "Answer to: hello" in ai_msgs[-1].content

            async def it_delivers_tool_calls_via_snapshot():
                @on(UserAsked)
                def call_tool(event: UserAsked) -> AgentCalledTools:
                    return AgentCalledTools(
                        message=AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "id": "tc-1",
                                    "name": "search",
                                    "args": {"query": "test"},
                                }
                            ],
                        )
                    )

                graph = _graph(call_tool)
                events = await _stream(graph, seed_factory=_ask("search"))

                ai_msgs = _roled(events, "assistant")
                assert len(ai_msgs) >= 1
                assert len(ai_msgs[-1].tool_calls) == 1
                assert ai_msgs[-1].tool_calls[0].id == "tc-1"
                assert ai_msgs[-1].tool_calls[0].function.name == "search"

            async def it_delivers_tool_results_via_snapshot():
                events = await _emit(
                    ToolMessage(
                        content="result-1",
                        tool_call_id="tc-1",
                    ),
                    seed_factory=_ask("run"),
                )

                tool_msgs = _roled(events, "tool")
                assert len(tool_msgs) >= 1
                assert tool_msgs[0].content == "result-1"

            async def it_delivers_mixed_messages_via_snapshot():
                @on(UserAsked)
                def reply_tool_result(event: UserAsked) -> AgentAndToolMessages:
                    return AgentAndToolMessages(
                        messages=(
                            AIMessage(content="I used a tool"),
                            ToolMessage(content="tool output", tool_call_id="tc-mixed"),
                        )
                    )

                graph = _graph(reply_tool_result)
                events = await _stream(graph, seed_factory=_ask("mixed"))

                last_snap = _last_snapshot(events)
                ai_msgs = _by_role(last_snap.messages, "assistant")
                tool_msgs = _by_role(last_snap.messages, "tool")
                assert any("I used a tool" in m.content for m in ai_msgs)
                assert len(tool_msgs) >= 1
                assert tool_msgs[0].content == "tool output"

            async def it_maps_interrupted_to_custom_event():
                @on(UserAsked)
                def ask_approval(event: UserAsked) -> ApprovalRequested:
                    return ApprovalRequested(draft="draft text")

                graph = _graph(ask_approval, checkpointer=MemorySaver())
                events = await _stream(graph, seed_factory=_ask("approve?"))

                custom_events = _custom(events, "interrupted")
                assert len(custom_events) == 1
                assert custom_events[0].value["draft"] == "draft text"

            async def it_suppresses_resumed_events():
                @on(UserAsked)
                def ask_approval(event: UserAsked) -> ApprovalRequested:
                    return ApprovalRequested(draft="draft")

                @on(ApprovalGiven)
                def handle_approval(event: ApprovalGiven) -> AgentReplied:
                    return AgentReplied(message=AIMessage(content="Approved!"))

                graph = _graph(
                    ask_approval, handle_approval, checkpointer=MemorySaver()
                )

                # First run — triggers interrupt
                config = _config("thread-resume")
                # Run directly to create interrupt checkpoint
                await graph.ainvoke(UserAsked(question="approve?"), config=config)

                # Resume run
                events = await _resume(graph, _make_input(thread_id="thread-resume"))

                # Resumed events should be suppressed
                resumed_custom = _custom(events, "Resumed")
                assert len(resumed_custom) == 0

            async def it_maps_unknown_events_to_custom_events():
                @on(UserAsked)
                def create_task(event: UserAsked) -> TaskCreated:
                    return TaskCreated(title="new task")

                graph = _graph(create_task)
                events = await _stream(graph, seed_factory=_ask("task"))

                custom_events = _custom(events, "TaskCreated")
                assert len(custom_events) == 1
                assert custom_events[0].value["title"] == "new task"

            async def it_emits_run_error_on_exception():
                @on(ErrorTrigger)
                def blow_up(event: ErrorTrigger) -> None:
                    raise RuntimeError("boom")

                graph = _graph(blow_up)
                events = await _stream(graph, seed_factory=lambda inp: ErrorTrigger())

                assert events[0].type == EventType.RUN_STARTED
                error_events = _of_type(events, EventType.RUN_ERROR)
                assert len(error_events) == 1
                assert "boom" in error_events[0].message
                # RunFinished should NOT appear after error
                assert events[-1].type == EventType.RUN_ERROR

            async def it_streams_text_message_content_during_llm_calls():
                graph = _graph(_llm_replier("stream me"))
                events = await _stream(graph)

                text_events = [
                    e
                    for e in events
                    if e.type
                    in (
                        EventType.TEXT_MESSAGE_START,
                        EventType.TEXT_MESSAGE_CONTENT,
                        EventType.TEXT_MESSAGE_END,
                    )
                ]
                assert text_events[0].type == EventType.TEXT_MESSAGE_START
                deltas = [
                    e.delta
                    for e in text_events
                    if e.type == EventType.TEXT_MESSAGE_CONTENT
                ]
                assert len(deltas) > 1
                assert "".join(deltas) == "stream me"
                assert text_events[-1].type == EventType.TEXT_MESSAGE_END

            async def it_skips_events_lacking_agui_dict():
                @on(UserAsked)
                def emit_plain(event: UserAsked) -> PlainEvent:
                    return PlainEvent(value="hello")

                graph = _graph(emit_plain)
                adapter = _adapter(graph)
                _warned_classes.discard(PlainEvent)
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    events = await _collect(adapter, _make_input())

                custom_events = _custom(events, "PlainEvent")
                assert len(custom_events) == 0
                assert any("PlainEvent" in str(warning.message) for warning in w)

            async def it_emits_events_having_agui_dict():
                @on(UserAsked)
                def create_task(event: UserAsked) -> TaskCreated:
                    return TaskCreated(title="with dict")

                graph = _graph(create_task)
                events = await _stream(graph)

                custom_events = _custom(events, "TaskCreated")
                assert len(custom_events) == 1
                assert custom_events[0].value == {"title": "with dict"}

            async def it_warns_once_per_class():
                @on(UserAsked)
                def step1(event: UserAsked) -> NoDict1:
                    return NoDict1(x=1)

                @on(NoDict1)
                def step2(event: NoDict1) -> NoDict2:
                    return NoDict2(x=2)

                graph = _graph(step1, step2)
                adapter = _adapter(graph)
                _warned_classes.discard(NoDict1)
                _warned_classes.discard(NoDict2)
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    await _collect(adapter, _make_input())

                nodict1_warnings = [x for x in w if "NoDict1" in str(x.message)]
                nodict2_warnings = [x for x in w if "NoDict2" in str(x.message)]
                # Each class warned exactly once
                assert len(nodict1_warnings) == 1
                assert len(nodict2_warnings) == 1

        def when_on_unmapped_policy():
            async def it_ignore_suppresses_warning_but_still_emits_serializable():
                @on(UserAsked)
                def emit_plain(event: UserAsked) -> PlainEvent:
                    return PlainEvent(value="hi")

                @on(PlainEvent)
                def emit_dict(event: PlainEvent) -> TaskCreated:
                    return TaskCreated(title="ok")

                graph = _graph(emit_plain, emit_dict)
                adapter = _adapter(graph, on_unmapped="ignore")
                _warned_classes.discard(PlainEvent)
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    events = await _collect(adapter, _make_input())

                assert not any("PlainEvent" in str(x.message) for x in w)
                serialized = _custom(events, "TaskCreated")
                assert len(serialized) == 1
                assert serialized[0].value == {"title": "ok"}

            async def it_raise_raises_unmapped_event_error_naming_class():
                @on(UserAsked)
                def emit_plain(event: UserAsked) -> PlainEvent:
                    return PlainEvent(value="hi")

                graph = _graph(emit_plain)
                adapter = _adapter(graph, on_unmapped="raise")
                with pytest.raises(UnmappedEventError, match="PlainEvent"):
                    await _collect(adapter, _make_input())

            def it_unmapped_event_error_is_a_typeerror():
                assert issubclass(UnmappedEventError, TypeError)

            async def it_applies_to_interrupted_mapper_ignore():
                graph = _graph(ask_plain_interrupt, checkpointer=MemorySaver())
                adapter = _adapter(graph, on_unmapped="ignore")
                _warned_classes.discard(PlainInterrupt)
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    events = await _collect(adapter, _make_input())

                assert not any("PlainInterrupt" in str(x.message) for x in w)
                # No "interrupted" custom event emitted for the dropped interrupt.
                assert not any(
                    e.type == EventType.CUSTOM and e.name == "interrupted"
                    for e in events
                )

            async def it_applies_to_interrupted_mapper_raise():
                graph = _graph(ask_plain_interrupt, checkpointer=MemorySaver())
                adapter = _adapter(graph, on_unmapped="raise")
                with pytest.raises(UnmappedEventError, match="PlainInterrupt"):
                    await _collect(adapter, _make_input())

            def it_rejects_invalid_policy_value(simple_graph):
                with pytest.raises(ValueError, match="on_unmapped"):
                    _adapter(simple_graph, on_unmapped="silent")

        def when_include_reducers():
            async def it_emits_state_snapshot():
                graph = _graph(reply_hello)
                events = await _stream(graph, seed_factory=_ask("hi"))

                snapshots = _of_type(events, EventType.STATE_SNAPSHOT)
                assert len(snapshots) >= 1
                # Snapshot should not duplicate dedicated messages channel
                assert "messages" not in snapshots[-1].snapshot

            async def it_excludes_messages_from_state_snapshot():
                graph = _graph(reply_hello)
                events = await _stream(graph, seed_factory=_ask("hi"))

                state_snapshots = _of_type(events, EventType.STATE_SNAPSHOT)
                message_snapshots = _of_type(events, EventType.MESSAGES_SNAPSHOT)

                assert len(state_snapshots) >= 1
                assert all(
                    "messages" not in snapshot.snapshot for snapshot in state_snapshots
                )
                assert len(message_snapshots) >= 1
                assert isinstance(message_snapshots[-1].messages, list)
                assert len(message_snapshots[-1].messages) >= 1

        def when_messages_reducer_present():
            async def it_emits_messages_snapshot():
                graph = _graph(reply_hello)
                events = await _stream(graph, seed_factory=_ask("hi"))

                last_snap = _last_snapshot(events)
                assert isinstance(last_snap.messages, list)
                assert len(last_snap.messages) >= 1

        def when_error_message_provided():
            async def it_uses_custom_error_message():
                @on(ErrorTrigger)
                def blow_up(event: ErrorTrigger) -> None:
                    raise RuntimeError("boom")

                graph = _graph(blow_up)
                events = await _stream(
                    graph,
                    seed_factory=lambda inp: ErrorTrigger(),
                    error_message="Something went wrong. Please try again.",
                )

                error_events = _of_type(events, EventType.RUN_ERROR)
                assert len(error_events) == 1
                assert (
                    error_events[0].message == "Something went wrong. Please try again."
                )

        def when_a_handler_raises_run_refused_error():
            async def it_sends_the_generic_error():
                @on(UserAsked)
                def refuse(event: UserAsked) -> None:
                    _refusing()

                events = await _stream(_graph(refuse), error_message="generic")

                assert events[-1].type == EventType.RUN_ERROR
                assert events[-1].code is None
                assert events[-1].message == "generic"

        def when_messages_unchanged():
            async def it_skips_redundant_messages_snapshots():
                @on(AgentReplied)
                def followup(event: AgentReplied) -> TaskCreated:
                    return TaskCreated(title="no new messages")

                graph = _graph(reply_hello, followup)
                events = await _stream(graph, seed_factory=_ask("hi"))

                state_count = sum(
                    1 for e in events if e.type == EventType.STATE_SNAPSHOT
                )
                msg_count = sum(
                    1 for e in events if e.type == EventType.MESSAGES_SNAPSHOT
                )
                # With StreamFrame.changed_reducers, state snapshots are only
                # emitted initially (or when non-dedicated reducers change).
                assert state_count == 1
                assert msg_count == 1

            async def it_detects_message_content_changes():
                """MessagesSnapshot emits when add_messages replaces in-place."""

                @on(DraftUserSent)
                def draft(event: DraftUserSent) -> AgentDrafted:
                    return AgentDrafted(
                        message=AIMessage(content="draft v1", id="msg-ai")
                    )

                @on(AgentDrafted)
                def revise(event: AgentDrafted) -> AgentRevised:
                    # Same ID, different content — add_messages replaces in-place
                    return AgentRevised(
                        message=AIMessage(content="draft v2", id="msg-ai")
                    )

                graph = _graph(draft, revise)
                events = await _stream(
                    graph,
                    seed_factory=lambda inp: DraftUserSent(
                        message=HumanMessage(content="go")
                    ),
                )

                msg_snapshots = _of_type(events, EventType.MESSAGES_SNAPSHOT)
                # Must have at least 2: one after draft, one after revise
                assert len(msg_snapshots) >= 2
                # The last snapshot must contain the REVISED content
                last_snap = msg_snapshots[-1]
                ai_msgs = _by_role(last_snap.messages, "assistant")
                assert len(ai_msgs) == 1
                assert ai_msgs[0].content == "draft v2"

            async def it_detects_message_tool_call_changes():
                """MessagesSnapshot emits when AI tool_calls change in-place."""

                @on(UserAsked)
                def draft(event: UserAsked) -> AgentCalledTools:
                    return AgentCalledTools(
                        message=AIMessage(
                            id="msg-ai",
                            content="working",
                            tool_calls=[
                                {
                                    "id": "tc-1",
                                    "name": "lookup",
                                    "args": {"query": "v1"},
                                }
                            ],
                        )
                    )

                @on(AgentCalledTools)
                def revise(event: AgentCalledTools) -> AgentReplied:
                    # Same ID/content, different tool_calls
                    return AgentReplied(
                        message=AIMessage(
                            id="msg-ai",
                            content="working",
                            tool_calls=[
                                {
                                    "id": "tc-2",
                                    "name": "lookup",
                                    "args": {"query": "v2"},
                                }
                            ],
                        )
                    )

                graph = _graph(draft, revise)
                events = await _stream(graph, include_reducers=True)

                msg_snapshots = _of_type(events, EventType.MESSAGES_SNAPSHOT)
                # Must have at least 2: one after draft, one after revise
                assert len(msg_snapshots) >= 2

                first_ai = next(
                    m for m in msg_snapshots[0].messages if m.role == "assistant"
                )
                last_ai = next(
                    m for m in msg_snapshots[-1].messages if m.role == "assistant"
                )

                assert first_ai.tool_calls is not None
                assert last_ai.tool_calls is not None
                assert first_ai.tool_calls[0].id == "tc-1"
                assert last_ai.tool_calls[0].id == "tc-2"
                assert json.loads(last_ai.tool_calls[0].function.arguments) == {
                    "query": "v2"
                }

        def when_multimodal_ai_message():
            async def it_handles_list_content_in_snapshot():
                """Multimodal AIMessage.content (list) must not crash snapshot."""

                @on(UserAsked)
                def reply(event: UserAsked) -> MultimodalReply:
                    return MultimodalReply(
                        message=AIMessage(
                            content=[
                                {"type": "text", "text": "hello"},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": "data:image/png;base64,abc"},
                                },
                            ],
                            id="multi-1",
                        )
                    )

                graph = _graph(reply)
                events = await _stream(graph, include_reducers=True)

                # Must not crash — no RUN_ERROR
                error_events = _of_type(events, EventType.RUN_ERROR)
                assert len(error_events) == 0

                ai_msgs = _roled(events, "assistant")
                assert len(ai_msgs) == 1
                # List content not representable as str → None
                assert ai_msgs[0].content is None

        def when_deadline_is_already_expired():

            async def it_does_not_emit_RunPaused_on_the_wire_by_default():
                """Issue #88 DX change: ``RunPaused`` no longer
                masquerades as ``CustomEvent(name="interrupted")``
                on the wire. The class intentionally does not
                implement ``agui_dict`` / ``agui_event_name``, so
                ``FallbackMapper`` suppresses it (with the standard
                one-time warning). Apps that want a wire signal opt
                in by registering their own ``EventMapper``.

                This removes the previous overload with HITL
                ``Interrupted`` events (which legitimately share
                ``name="interrupted"``) and hands wire shape control
                back to the application.
                """

                graph = _graph(reply_hi)
                adapter = _adapter(graph, seed_factory=_ask("hi"))

                # Reset the one-time warning cache so this test is
                # order-independent.
                _warned_classes.discard(RunPaused)

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    events: list[BaseEvent] = []
                    async for event in adapter.stream(_make_input(), deadline=0.0):
                        events.append(event)

                interrupted = [
                    e
                    for e in events
                    if e.type == EventType.CUSTOM
                    and e.name == "interrupted"
                    and e.value.get("kind") == "soft_timeout"
                ]
                assert interrupted == [], (
                    'RunPaused must not emit CustomEvent(name="interrupted", '
                    f'kind="soft_timeout") by default; got {interrupted!r}'
                )

            async def it_supports_a_user_mapper_to_surface_RunPaused():
                """Counterpart to the suppression default: an app that
                wants RunPaused on the wire registers a custom
                ``EventMapper``. This is the supported DX path per #88.
                """

                graph = _graph(reply_hi)
                adapter = _adapter(
                    graph, seed_factory=_ask("hi"), mappers=[_PauseMapper()]
                )

                events: list[BaseEvent] = []
                async for event in adapter.stream(_make_input(), deadline=0.0):
                    events.append(event)

                paused = _custom(events, "run.paused")
                assert len(paused) == 1, (
                    f"expected 1 run.paused CustomEvent via the user "
                    f"mapper, got {len(paused)}"
                )
                assert "elapsed_seconds" in paused[0].value

            async def it_emits_run_finished_as_the_last_event():
                """The existing finalize path inside ``AGUIAdapter.stream``
                still closes the stream cleanly when the run pauses; no
                early break needed in the adapter.
                """

                graph = _graph(reply_hi)
                adapter = _adapter(graph, seed_factory=_ask("hi"))

                events: list[BaseEvent] = []
                async for event in adapter.stream(_make_input(), deadline=0.0):
                    events.append(event)

                assert events[-1].type == EventType.RUN_FINISHED

        def when_the_pause_signal_is_set():

            async def it_maps_the_pause_and_finishes_the_run():
                graph = _graph(reply_hi)
                adapter = _adapter(
                    graph,
                    seed_factory=_ask("hi"),
                    mappers=[_PauseMapper(RunPausedOnSignal)],
                )
                signal = asyncio.Event()
                signal.set()

                events = [
                    event
                    async for event in adapter.stream(_make_input(), pause_on=signal)
                ]

                assert len(_custom(events, "run.paused")) == 1
                assert events[-1].type == EventType.RUN_FINISHED

            def when_the_turn_resumes_an_interrupt():
                async def it_dispatches_the_resume_value_then_pauses():
                    @on(ApprovalGiven)
                    def approve(event: ApprovalGiven) -> TaskCreated:
                        return TaskCreated(title="approved")

                    followed_up: list[str] = []

                    @on(TaskCreated)
                    def follow_up(event: TaskCreated) -> AgentReplied:
                        followed_up.append(event.title)
                        return AgentReplied(message=AIMessage(content="later"))

                    graph = _graph(
                        ask_draft, approve, follow_up, checkpointer=MemorySaver()
                    )
                    config = _config("t-resume-signal")
                    await graph.ainvoke(UserAsked(question="go"), config=config)
                    adapter = _adapter(
                        graph,
                        seed_factory=_ask("unused"),
                        resume_factory=lambda inp: ApprovalGiven(approved=True),
                        mappers=[
                            _task_mapper("task.created", "title"),
                            _PauseMapper(RunPausedOnSignal),
                        ],
                    )
                    signal = asyncio.Event()
                    signal.set()

                    events = [
                        event
                        async for event in adapter.stream(
                            _make_input(thread_id="t-resume-signal"), pause_on=signal
                        )
                    ]

                    assert [
                        e.value["title"] for e in _custom(events, "task.created")
                    ] == ["approved"]
                    assert len(_custom(events, "run.paused")) == 1
                    assert followed_up == []
                    assert events[-1].type == EventType.RUN_FINISHED

        def when_the_stop_signal_is_set_while_a_handler_awaits():

            async def it_stores_cancelled_and_finishes_the_run():
                stop = asyncio.Event()

                @on(UserAsked)
                async def slow(event: UserAsked) -> AgentReplied:
                    stop.set()
                    await asyncio.sleep(100)
                    return AgentReplied(message=AIMessage(content="late"))

                graph = _graph(slow, checkpointer=MemorySaver())
                adapter = _adapter(graph, seed_factory=_ask("hi"))

                events = [
                    event
                    async for event in adapter.stream(
                        _make_input(thread_id="t-stop"), stop_on=stop
                    )
                ]

                assert events[-1] == RunFinishedEvent(
                    thread_id="t-stop",
                    run_id=events[-1].run_id,
                    outcome=RunFinishedCancelledOutcome(),
                )
                state = await graph.compiled.aget_state(_config("t-stop"))
                assert type(state.values["events"][-1]).__name__ == "CancelledOnSignal"

            def when_a_sibling_handler_interrupts_in_the_same_round():

                async def it_sends_the_interrupt_outcome():
                    stop = asyncio.Event()

                    @on(UserAsked)
                    async def slow(event: UserAsked) -> AgentReplied:
                        await asyncio.sleep(0.05)
                        stop.set()
                        await asyncio.sleep(100)
                        return AgentReplied(message=AIMessage(content="late"))

                    graph = _graph(ask_draft, slow, checkpointer=MemorySaver())
                    adapter = _adapter(graph)

                    events = [
                        event
                        async for event in adapter.stream(
                            _make_input(thread_id="t-stop-ask"), stop_on=stop
                        )
                    ]

                    assert [e.value for e in _custom(events, "interrupted")] == [
                        {"draft": "draft"}
                    ]
                    (interrupt_id,) = await _open_interrupt_ids(graph, "t-stop-ask")
                    assert events[-1].outcome == RunFinishedInterruptOutcome(
                        interrupts=[
                            AguiInterrupt(
                                id=interrupt_id,
                                reason="ApprovalRequested",
                                metadata={"payload": {"draft": "draft"}},
                            )
                        ]
                    )

                def when_the_next_turn_resumes_the_interrupt():

                    @pytest.mark.parametrize("on_unmapped", ["raise", "warn"])
                    async def it_stores_the_cut_silently(on_unmapped):
                        stop = asyncio.Event()

                        @on(UserAsked)
                        async def slow(event: UserAsked) -> AgentReplied:
                            await asyncio.sleep(0.05)
                            stop.set()
                            await asyncio.sleep(100)
                            return AgentReplied(message=AIMessage(content="late"))

                        @on(ApprovalGiven)
                        async def approve(event: ApprovalGiven) -> TaskCreated:
                            return TaskCreated(title="approved")

                        graph = _graph(
                            ask_draft, slow, approve, checkpointer=MemorySaver()
                        )
                        thread_id = f"t-cut-{on_unmapped}"
                        [
                            event
                            async for event in _adapter(
                                graph, on_unmapped=on_unmapped
                            ).stream(_make_input(thread_id=thread_id), stop_on=stop)
                        ]
                        resume = _adapter(
                            graph,
                            on_unmapped=on_unmapped,
                            resume_factory=lambda inp: ApprovalGiven(approved=True),
                        )
                        _warned_classes.clear()

                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            events = [
                                event
                                async for event in resume.stream(
                                    _make_input(thread_id=thread_id)
                                )
                            ]
                        state = await graph.compiled.aget_state(_config(thread_id))

                        assert [str(w.message) for w in caught] == []
                        assert events[-1] == RunFinishedEvent(
                            thread_id=thread_id, run_id=events[-1].run_id
                        )
                        assert "HandlerCutOnSignal" not in [
                            e.name for e in events if isinstance(e, CustomEvent)
                        ]
                        assert [
                            e
                            for e in state.values["events"]
                            if isinstance(e, (HandlerCutOnSignal, TaskCreated))
                        ] == [
                            HandlerCutOnSignal(handler="slow"),
                            TaskCreated(title="approved"),
                        ]

            def when_the_turn_resumes_an_interrupt():

                async def it_cancels_the_answer_handler():
                    stop = asyncio.Event()

                    @on(ApprovalGiven)
                    async def approve(event: ApprovalGiven) -> TaskCreated:
                        stop.set()
                        await asyncio.sleep(100)
                        return TaskCreated(title="approved")

                    graph = _graph(ask_draft, approve, checkpointer=MemorySaver())
                    await graph.ainvoke(
                        UserAsked(question="go"), config=_config("t-stop-resume")
                    )
                    adapter = _adapter(
                        graph,
                        resume_factory=lambda inp: ApprovalGiven(approved=True),
                    )

                    async with asyncio.timeout(5):
                        events = [
                            event
                            async for event in adapter.stream(
                                _make_input(thread_id="t-stop-resume"), stop_on=stop
                            )
                        ]

                    assert events[-1] == RunFinishedEvent(
                        thread_id="t-stop-resume",
                        run_id=events[-1].run_id,
                        outcome=RunFinishedCancelledOutcome(),
                    )

                def when_the_stop_signal_is_already_set():

                    async def it_ends_cancelled_and_keeps_the_question():
                        answered: list[bool] = []

                        @on(ApprovalGiven)
                        def record(event: ApprovalGiven) -> AgentReplied:
                            answered.append(event.approved)
                            return AgentReplied(message=AIMessage(content="Approved!"))

                        graph = _graph(ask_approval, record, checkpointer=MemorySaver())
                        await graph.ainvoke(
                            UserAsked(question="go"), config=_config("o-stop")
                        )
                        before = await graph.aget_state(_config("o-stop"))
                        stored = await _stored_events(graph, "o-stop")
                        stop = asyncio.Event()
                        stop.set()

                        events = [
                            event
                            async for event in _adapter(
                                graph,
                                resume_factory=lambda inp: ApprovalGiven(approved=True),
                            ).stream(
                                _make_input(thread_id="o-stop", state={"focus": "x"}),
                                stop_on=stop,
                            )
                        ]
                        after = await graph.aget_state(_config("o-stop"))

                        assert _types(events) == [
                            EventType.RUN_STARTED,
                            EventType.RUN_FINISHED,
                        ]
                        assert events[-1].outcome == RunFinishedCancelledOutcome()
                        assert after.interrupted == before.interrupted
                        assert await _stored_events(graph, "o-stop") == stored
                        assert answered == []

        def when_the_stop_signal_is_set_after_the_last_handler():

            async def it_reports_the_cancelled_outcome():
                stop = asyncio.Event()

                @on(UserAsked)
                async def reply(event: UserAsked) -> AgentReplied:
                    return AgentReplied(message=AIMessage(content="hi"))

                def set_stop(event: AgentReplied) -> list[str]:
                    stop.set()
                    return []

                graph = _graph(
                    reply,
                    checkpointer=MemorySaver(),
                    reducers=[
                        message_reducer(),
                        Reducer[AgentReplied, str](
                            name="replied", event_type=AgentReplied, fn=set_stop
                        ),
                    ],
                )
                adapter = _adapter(graph, seed_factory=_ask("hi"))

                events = [
                    event
                    async for event in adapter.stream(
                        _make_input(thread_id="t-late-stop"), stop_on=stop
                    )
                ]

                assert events[-1] == RunFinishedEvent(
                    thread_id="t-late-stop",
                    run_id=events[-1].run_id,
                    outcome=RunFinishedCancelledOutcome(),
                )
                state = await graph.compiled.aget_state(_config("t-late-stop"))
                assert [type(e).__name__ for e in state.values["events"]][-2:] == [
                    "AgentReplied",
                    "CancelledOnSignal",
                ]

        def when_a_user_mapper_maps_cancelled_on_signal():

            async def it_emits_the_mapped_event_before_run_finished():
                stop = asyncio.Event()

                @on(UserAsked)
                async def slow(event: UserAsked) -> AgentReplied:
                    stop.set()
                    await asyncio.sleep(100)
                    return AgentReplied(message=AIMessage(content="late"))

                class StopMapper:
                    def map(
                        self, event: Event, ctx: MapperContext
                    ) -> list[BaseEvent] | None:
                        if not isinstance(event, CancelledOnSignal):
                            return None
                        return [
                            CustomEvent(
                                type=EventType.CUSTOM,
                                name="run.stopped",
                                value={"discarded": event.discarded},
                            )
                        ]

                adapter = _adapter(
                    _graph(slow), seed_factory=_ask("hi"), mappers=[StopMapper()]
                )

                events = [
                    event
                    async for event in adapter.stream(
                        _make_input(thread_id="t-stop-mapped"), stop_on=stop
                    )
                ]

                assert [e.value for e in _custom(events, "run.stopped")] == [
                    {"discarded": "slow"}
                ]
                assert events[-1] == RunFinishedEvent(
                    thread_id="t-stop-mapped",
                    run_id=events[-1].run_id,
                    outcome=RunFinishedCancelledOutcome(),
                )

        def when_the_stop_signal_is_set_under_an_on_unmapped_policy():

            @pytest.mark.parametrize("on_unmapped", ["raise", "warn", "ignore"])
            async def it_reports_only_the_cancelled_outcome(on_unmapped):
                stop = asyncio.Event()

                @on(UserAsked)
                async def slow(event: UserAsked) -> AgentReplied:
                    stop.set()
                    await asyncio.sleep(100)
                    return AgentReplied(message=AIMessage(content="late"))

                adapter = _adapter(
                    _graph(slow), seed_factory=_ask("hi"), on_unmapped=on_unmapped
                )
                _warned_classes.clear()

                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    events = [
                        event
                        async for event in adapter.stream(
                            _make_input(thread_id="t-stop-unmapped"), stop_on=stop
                        )
                    ]

                assert [str(warning.message) for warning in caught] == []
                assert events[-1] == RunFinishedEvent(
                    thread_id="t-stop-unmapped",
                    run_id=events[-1].run_id,
                    outcome=RunFinishedCancelledOutcome(),
                )

        def when_the_pause_signal_has_no_is_set_method():

            def it_raises_TypeError_at_call_time():
                adapter = _adapter(_graph(reply_hi), seed_factory=_ask("hi"))

                with pytest.raises(TypeError, match="pause_on"):
                    adapter.stream(_make_input(), pause_on=True)

        def when_the_client_forwards_framework_pause_keys():

            @pytest.fixture
            def seen() -> dict[str, Any]:
                return {}

            @pytest.fixture
            async def events(seen):
                @on(UserAsked)
                def read_config(
                    event: UserAsked, config: RunnableConfig
                ) -> AgentReplied:
                    seen.update(config["configurable"])
                    return AgentReplied(message=AIMessage(content="hi"))

                adapter = _adapter(
                    _graph(read_config),
                    seed_factory=_ask("hi"),
                    mappers=[_PauseMapper()],
                )
                planted = {"__lge_pause_budget": "not-a-budget", "__lge_x": 1}

                events = [
                    event
                    async for event in adapter.stream(
                        _make_input(
                            forwarded_props={
                                "configurable": {"tenant_id": "acme", **planted}
                            }
                        ),
                        client_configurable={"tenant_id"},
                    )
                ]

                return events

            def it_runs_to_the_end_unpaused(events):
                assert not [e for e in events if e.type == EventType.RUN_ERROR]
                assert _custom(events, "run.paused") == []
                assert events[-1].type == EventType.RUN_FINISHED

            def it_drops_every_framework_key(events, seen):
                assert not [key for key in seen if key.startswith("__lge_")]

            def it_keeps_a_normal_key(events, seen):
                assert seen["tenant_id"] == "acme"

    def describe_custom_mappers():
        async def it_allows_user_mapper_to_claim_events():
            @on(UserAsked)
            def create_task(event: UserAsked) -> TaskCreated:
                return TaskCreated(title="my task")

            graph = _graph(create_task)
            events = await _stream(
                graph,
                seed_factory=_ask("create"),
                mappers=[_task_mapper("task.created", "title")],
            )

            custom = _custom(events, "task.created")
            assert len(custom) == 1
            assert custom[0].value["title"] == "my task"

        async def it_user_mapper_before_fallback():
            """User mappers run before FallbackMapper, claiming events first."""

            @on(UserAsked)
            def create_task(event: UserAsked) -> TaskCreated:
                return TaskCreated(title="test")

            graph = _graph(create_task)
            events = await _stream(graph, mappers=[_task_mapper("custom.task", "t")])

            # Should see custom.task (user mapper), not TaskCreated (fallback)
            task_events = [
                e
                for e in events
                if e.type == EventType.CUSTOM
                and e.name in ("custom.task", "TaskCreated")
            ]
            assert len(task_events) == 1
            assert task_events[0].name == "custom.task"

    def describe_a_mapper_that_returns_run_error():
        @pytest_asyncio.fixture(scope="module", loop_scope="module")
        async def run() -> tuple[list[BaseEvent], list[Any]]:
            @on(UserAsked)
            def create_task(event: UserAsked) -> TaskCreated:
                return TaskCreated(title="t")

            @on(TaskCreated)
            def reply_to_task(event: TaskCreated) -> AgentReplied:
                return AgentReplied(message=AIMessage(content="done"))

            class ErrorMapper:
                def map(self, event: Any, ctx: Any) -> Any:
                    if isinstance(event, TaskCreated):
                        return [RunErrorEvent(type=EventType.RUN_ERROR, message="x")]
                    return None

            graph = _graph(create_task, reply_to_task, checkpointer=MemorySaver())
            events = await _stream(
                graph, _make_input(thread_id="t-map-err"), mappers=[ErrorMapper()]
            )
            return events, await _stored_events(graph, "t-map-err")

        def it_runs_the_later_handlers(run: tuple[list[BaseEvent], list[Any]]):
            _, stored = run

            assert any(isinstance(e, AgentReplied) for e in stored)

        def it_finishes_the_run(run: tuple[list[BaseEvent], list[Any]]):
            events, _ = run

            assert EventType.RUN_ERROR in _types(events)
            assert events[-1].type == EventType.RUN_FINISHED

    def describe_resume():
        def when_resume_factory_available():
            async def it_uses_resume_factory():
                @on(ApprovalGiven)
                def approve(event: ApprovalGiven) -> AgentReplied:
                    return AgentReplied(message=AIMessage(content="Done!"))

                graph = _graph(ask_draft, approve, checkpointer=MemorySaver())

                # Create the interrupt
                config = _config("t-resume-factory")
                await graph.ainvoke(UserAsked(question="go"), config=config)

                # Resume via adapter
                events = await _resume(graph, _make_input(thread_id="t-resume-factory"))

                assert events[0].type == EventType.RUN_STARTED
                assert events[-1].type == EventType.RUN_FINISHED

                # Should contain message from the approve handler
                ai_msgs = _roled(events, "assistant")
                assert any("Done!" in m.content for m in ai_msgs)

            async def it_streams_resume_events():
                @on(UserAsked)
                def ask(event: UserAsked) -> ApprovalRequested:
                    return ApprovalRequested(draft="check this")

                @on(ApprovalGiven)
                def approve(event: ApprovalGiven) -> TaskCreated:
                    return TaskCreated(title="approved task")

                graph = _graph(ask, approve, checkpointer=MemorySaver())

                config = _config("t-stream-resume")
                await graph.ainvoke(UserAsked(question="go"), config=config)

                events = await _resume(graph, _make_input(thread_id="t-stream-resume"))

                # Should have TaskCreated as a custom event
                custom = _custom(events, "TaskCreated")
                assert len(custom) == 1
                assert custom[0].value["title"] == "approved task"

            async def it_does_not_emit_interrupted_during_successful_resume():
                graph = _graph(ask_approval, approve, checkpointer=MemorySaver())

                # Create the interrupt
                config = _config("t-no-stale-interrupt")
                await graph.ainvoke(UserAsked(question="go"), config=config)

                # Resume — should complete successfully
                events = await _resume(
                    graph, _make_input(thread_id="t-no-stale-interrupt")
                )

                assert events[-1].type == EventType.RUN_FINISHED

                # No "interrupted" CustomEvents should appear during successful resume
                interrupted_events = _custom(events, "interrupted")
                assert len(interrupted_events) == 0

            async def it_emits_new_interrupted_event_created_during_resume():
                @on(UserAsked)
                def ask(event: UserAsked) -> ApprovalRequested:
                    return ApprovalRequested(draft="walkthrough preference")

                @on(ApprovalGiven)
                def request_persona_review(event: ApprovalGiven) -> ApprovalRequested:
                    return ApprovalRequested(draft="persona review")

                graph = _graph(ask, request_persona_review, checkpointer=MemorySaver())

                # First run creates an interrupt.
                config = _config("t-resume-new-interrupt")
                await graph.ainvoke(UserAsked(question="go"), config=config)

                # Resume creates a new interrupt. The adapter drops the
                # resolved interrupt from the stream frames, and it emits the
                # new one from the stream's InterruptFrame.
                events = await _resume(
                    graph, _make_input(thread_id="t-resume-new-interrupt")
                )

                interrupted_events = _custom(events, "interrupted")
                assert len(interrupted_events) == 1
                assert interrupted_events[0].value["draft"] == "persona review"
                assert events[-1].type == EventType.RUN_FINISHED

            def when_another_handler_writes_in_the_paused_step():
                """LangGraph streams the saved writes of that step again on resume."""

                async def it_shows_an_id_less_message_once():
                    graph = _graph(
                        reply, ask_approval, approve, checkpointer=MemorySaver()
                    )
                    config = _config("t-paused-step-message")
                    await graph.ainvoke(UserAsked(question="go"), config=config)

                    events = await _resume(
                        graph, _make_input(thread_id="t-paused-step-message")
                    )

                    assert [m.content for m in _roled(events, "assistant")] == [
                        "ok",
                        "Approved!",
                    ]

            async def it_passes_checkpoint_state_to_resume_factory():
                seen_state: dict[str, Any] = {}

                graph = _graph(ask_approval, approve, checkpointer=MemorySaver())

                config = _config("t-resume-state")
                await graph.ainvoke(UserAsked(question="go"), config=config)

                def resume_state(
                    input_data: RunAgentInput,
                    checkpoint_state: dict[str, Any] | None,
                ) -> Event | None:
                    if checkpoint_state is not None:
                        seen_state.update(checkpoint_state)
                    return ApprovalGiven(approved=True)

                events = await _stream(
                    graph,
                    _make_input(thread_id="t-resume-state"),
                    seed_factory=_ask("unused"),
                    resume_factory=resume_state,
                )

                assert events[-1].type == EventType.RUN_FINISHED
                assert seen_state["is_interrupted"] is True
                assert isinstance(seen_state["reducers"], dict)
                assert "events" in seen_state
                assert "messages" in seen_state
                assert len(seen_state["pending_interrupts"]) == 1

        def when_the_resume_factory_mutates_the_checkpoint_state():
            async def it_streams_the_stored_messages_only():
                def mutating_factory(
                    input_data: RunAgentInput, checkpoint_state: Any
                ) -> ApprovalGiven:
                    stored = checkpoint_state["reducers"]["messages"]
                    stored.append(AIMessage(id="injected", content="not stored"))
                    return ApprovalGiven(approved=True)

                graph = _graph(reply, ask_approval, approve, checkpointer=MemorySaver())
                config = _config("t-mutating-factory")
                await graph.ainvoke(UserAsked(question="go"), config=config)

                events = await _resume(
                    graph,
                    _make_input(thread_id="t-mutating-factory"),
                    resume_factory=mutating_factory,
                )

                messages = _last_snapshot(events).messages
                assert "injected" not in [m.id for m in messages]
                assert messages[-1].content == "Approved!"

        def when_the_resume_factory_returns_a_non_event():
            async def it_keeps_the_thread_resumable():
                graph = _graph(ask_approval, approve, checkpointer=MemorySaver())
                config = _config("t-bad-resume")
                await graph.ainvoke(UserAsked(question="go"), config=config)
                failed = await _resume(
                    graph,
                    _make_input(thread_id="t-bad-resume"),
                    resume_factory=lambda inp: {"approved": True},
                )

                events = await _resume(graph, _make_input(thread_id="t-bad-resume"))

                assert failed[-1].type == EventType.RUN_ERROR
                assert events[-1].type == EventType.RUN_FINISHED
                assert _roled(events, "assistant")[-1].content == "Approved!"

        def when_one_handler_pauses_twice():
            async def it_replays_the_second_interrupt_on_connect():
                graph = _graph(ask_twice, checkpointer=MemorySaver())
                config = _config("t-pause-twice-connect")
                await graph.ainvoke(UserAsked(question="go"), config=config)
                await _resume(graph, _make_input(thread_id="t-pause-twice-connect"))

                events = await _connect(
                    graph, _make_input(thread_id="t-pause-twice-connect")
                )

                assert [e.value["draft"] for e in _custom(events, "interrupted")] == [
                    "second"
                ]

            async def it_resumes_the_second_interrupt():
                graph = _graph(ask_twice, checkpointer=MemorySaver())
                config = _config("t-pause-twice")
                await graph.ainvoke(UserAsked(question="go"), config=config)
                await _resume(graph, _make_input(thread_id="t-pause-twice"))

                events = await _resume(graph, _make_input(thread_id="t-pause-twice"))

                assert events[-1].type == EventType.RUN_FINISHED
                assert _roled(events, "assistant")[-1].content == "Approved twice!"

        def when_the_resume_factory_is_async():
            async def it_resumes_the_run_from_the_awaited_event():
                async def factory(inp: RunAgentInput) -> ApprovalGiven:
                    await asyncio.sleep(0)
                    return ApprovalGiven(approved=True)

                graph = await _paused("t-a")

                events = await _resume(
                    graph, _make_input(thread_id="t-a"), resume_factory=factory
                )

                assert events[-1].type == EventType.RUN_FINISHED
                assert _roled(events, "assistant")[-1].content == "Approved!"

        def when_the_resume_factory_raises_run_refused_error():
            async def it_sends_the_refusal_code():
                graph = await _paused("t-r")

                events = await _resume(
                    graph,
                    _make_input(thread_id="t-r"),
                    resume_factory=_refusing,
                    error_message="generic",
                )

                _assert_refused(events)

            async def it_stores_nothing_for_the_run():
                graph = await _paused("t-r")
                stored = await _stored_events(graph, "t-r")

                await _resume(
                    graph,
                    _make_input(thread_id="t-r", state={"focus": "x"}),
                    resume_factory=_refusing,
                )

                assert await _stored_events(graph, "t-r") == stored

            async def it_keeps_the_thread_resumable():
                graph = await _paused("t-r")
                await _resume(
                    graph, _make_input(thread_id="t-r"), resume_factory=_refusing
                )

                events = await _resume(graph, _make_input(thread_id="t-r"))

                assert _roled(events, "assistant")[-1].content == "Approved!"

    def describe_init():
        def when_resume_factory_missing_checkpointer():
            def it_raises():
                graph = _graph(reply_hi)  # no checkpointer
                with pytest.raises(
                    ValueError, match="resume_factory requires a checkpointer"
                ):
                    _adapter(
                        graph,
                        seed_factory=_ask("hi"),
                        resume_factory=lambda inp: ApprovalGiven(approved=True),
                    )

        def when_graph_has_no_message_reducer():
            async def it_raises():
                graph = EventGraph([reply_hi])
                with pytest.raises(ValueError, match="message_reducer"):
                    _adapter(graph, seed_factory=_ask("hi"))

        def when_include_reducers_false():
            @pytest.mark.asyncio
            async def it_auto_includes_messages():
                """include_reducers=False is overridden to include messages."""

                events = await _emit(
                    AIMessage(content="auto-included"),
                    seed_factory=_ask("hi"),
                    include_reducers=False,
                )
                snapshots = _of_type(events, EventType.MESSAGES_SNAPSHOT)
                assert len(snapshots) >= 1

        def when_include_reducers_list_excludes_messages():
            @pytest.mark.asyncio
            async def it_auto_adds_messages():
                """include_reducers=[] auto-adds 'messages'."""

                events = await _emit(
                    AIMessage(content="list-fix"),
                    seed_factory=_ask("hi"),
                    include_reducers=[],
                )
                snapshots = _of_type(events, EventType.MESSAGES_SNAPSHOT)
                assert len(snapshots) >= 1

        def when_include_reducers_names_an_unknown_name():
            def it_raises_at_construction():
                graph = _graph(reply)
                with pytest.raises(
                    ValueError, match=r"has unknown name\(s\): 'mesages'"
                ):
                    _adapter(
                        graph, seed_factory=_ask("hi"), include_reducers=["mesages"]
                    )

        def when_include_reducers_is_malformed():
            def it_raises_typeerror_at_construction():
                """Garbage values (int, dict, callable, etc.) fail loudly at
                init, not silently as empty snapshots at runtime."""

                graph = _graph(reply)
                with pytest.raises(TypeError, match="include_reducers"):
                    _adapter(graph, seed_factory=_ask("hi"), include_reducers=42)

            @pytest.mark.parametrize(
                ("element", "type_name"), [(None, "NoneType"), (1, "int")]
            )
            def it_rejects_an_element_that_is_not_a_str(element, type_name):
                graph = _graph(reply)
                with pytest.raises(
                    TypeError, match=rf"got {element!r} of type {type_name}\."
                ):
                    _adapter(graph, seed_factory=_ask("hi"), include_reducers=[element])

            def it_rejects_a_callable():
                """Bare callables aren't a supported include_reducers shape —
                use the list[str] allow-list form."""

                graph = _graph(reply)
                with pytest.raises(TypeError, match="include_reducers"):
                    _adapter(
                        graph, seed_factory=_ask("hi"), include_reducers=lambda r: r
                    )

    def describe_seed_factory():
        def when_the_factory_is_sync():
            async def it_passes_input_to_factory():
                received_inputs: list[Any] = []

                def tracking_factory(inp: RunAgentInput) -> UserAsked:
                    received_inputs.append(inp)
                    return UserAsked(question="from factory")

                graph = _graph(echo_question)
                adapter = _adapter(graph, seed_factory=tracking_factory)
                input_data = _make_input(thread_id="t-seed")
                events = await _collect(adapter, input_data)

                assert len(received_inputs) == 1
                assert received_inputs[0].thread_id == "t-seed"

                ai_msgs = _roled(events, "assistant")
                assert any("from factory" in m.content for m in ai_msgs)

        def when_the_factory_is_async():
            async def it_seeds_the_run_from_the_awaited_event():
                async def factory(inp: RunAgentInput, state: Any) -> UserAsked:
                    await asyncio.sleep(0)
                    return UserAsked(question="awaited")

                graph = _graph(echo_question)
                events = await _stream(graph, seed_factory=factory)

                assert events[-1].type == EventType.RUN_FINISHED
                assert _roled(events, "assistant")[-1].content == "awaited"

        def when_the_factory_raises_run_refused_error():
            async def it_sends_the_refusal_code():
                graph = _graph(reply)
                events = await _stream(
                    graph, seed_factory=_refusing, error_message="generic"
                )

                _assert_refused(events)

            async def it_stores_nothing_for_the_run():
                graph = _graph(reply, checkpointer=MemorySaver())
                await graph.ainvoke(UserAsked(question="go"), config=_config("t-ref"))
                stored = await _stored_events(graph, "t-ref")

                await _stream(
                    graph, _make_input(thread_id="t-ref"), seed_factory=_refusing
                )

                assert await _stored_events(graph, "t-ref") == stored

            async def it_logs_one_warning_that_names_only_the_code(caplog):
                with caplog.at_level(logging.INFO, logger="langgraph_events.agui"):
                    await _stream(_graph(reply), seed_factory=_refusing)

                assert [r.levelno for r in caplog.records] == [logging.WARNING]
                logged = caplog.records[0].getMessage()
                assert "too_large" in logged
                assert "The file is too large." not in logged

        def when_the_factory_raises_another_exception():
            async def it_sends_the_generic_error():
                def factory(inp: RunAgentInput) -> UserAsked:
                    raise RuntimeError("database down")

                events = await _stream(
                    _graph(reply), seed_factory=factory, error_message="generic"
                )

                assert _types(events) == [EventType.RUN_STARTED, EventType.RUN_ERROR]
                assert events[-1].code is None
                assert events[-1].message == "generic"


def describe_transport():
    async def it_encodes_events_as_sse():
        from ag_ui.core import RunStartedEvent

        from langgraph_events.agui import encode_sse_stream

        async def _events():
            yield RunStartedEvent(
                type=EventType.RUN_STARTED,
                thread_id="t1",
                run_id="r1",
            )

        lines = [line async for line in encode_sse_stream(_events())]
        assert len(lines) == 1
        assert lines[0].startswith("data: ")
        assert lines[0].endswith("\n\n")

    async def it_creates_starlette_response():
        pytest.importorskip("starlette")
        from ag_ui.core import RunStartedEvent
        from starlette.responses import StreamingResponse

        from langgraph_events.agui import create_starlette_response

        async def _events():
            yield RunStartedEvent(
                type=EventType.RUN_STARTED,
                thread_id="t1",
                run_id="r1",
            )

        response = create_starlette_response(_events())
        assert isinstance(response, StreamingResponse)


def describe_encode_sse_stream():
    """A ``None`` field of a nested model must reach the client as ``null``.

    This is an upgrade guard on ``ag-ui-protocol``. Before 1.0.0, its encoder
    dumped each event with ``exclude_none=True``. Pydantic applied that flag to
    every nested model. This test fails if a later release does that again.
    """

    async def _wire(events: list[BaseEvent]) -> list[dict[str, Any]]:
        from langgraph_events.agui import encode_sse_stream

        async def _events():
            for event in events:
                yield event

        lines = [line async for line in encode_sse_stream(_events())]
        return [json.loads(line.removeprefix("data: ")) for line in lines]

    def when_a_reducer_holds_a_model():
        async def it_keeps_a_none_field_as_null():
            from langgraph_events import ScalarReducer

            note = ScalarReducer[UserAsked, Any](
                name="note", event_type=UserAsked, fn=lambda e: Note(text=e.question)
            )
            graph = _graph(reply, reducers=[message_reducer(), note])

            wire = await _wire(await _stream(graph))

            snapshots = [w for w in wire if w["type"] == "STATE_SNAPSHOT"]
            assert snapshots[-1]["snapshot"]["note"] == {"text": "go", "owner": None}


def describe_interrupt_detection():
    async def it_detects_interrupts_from_checkpoint():
        """Adapter emits interrupted CustomEvent from checkpoint."""

        @on(UserAsked)
        def ask_approval(event: UserAsked) -> ApprovalRequested:
            return ApprovalRequested(draft="needs review")

        graph = _graph(ask_approval, checkpointer=MemorySaver())
        events = await _stream(graph, seed_factory=_ask("check"))

        interrupted_events = _custom(events, "interrupted")
        assert len(interrupted_events) == 1
        assert interrupted_events[0].value["draft"] == "needs review"


def describe_resume_reducers():
    async def it_emits_state_snapshot_during_resume():
        graph = _graph(ask_draft, approve, checkpointer=MemorySaver())

        config = _config("t-resume-reducers")
        await graph.ainvoke(UserAsked(question="go"), config=config)

        events = await _resume(
            graph, _make_input(thread_id="t-resume-reducers"), include_reducers=True
        )

        snapshots = _of_type(events, EventType.STATE_SNAPSHOT)
        assert len(snapshots) >= 1


def describe_connect():
    def when_reconnect():

        def it_is_alias_for_connect():
            assert AGUIAdapter.reconnect is AGUIAdapter.connect

    def when_replay_succeeds():

        async def it_wraps_the_replay_in_run_lifecycle_events():
            graph = _graph(ask_pending, checkpointer=MemorySaver())
            await graph.ainvoke(
                UserAsked(question="go"),
                config=_config("t-connect-lifecycle"),
            )

            events = await _connect(
                graph,
                _make_input(thread_id="t-connect-lifecycle", run_id="run-7"),
            )

            assert [e.type for e in events] == [
                EventType.RUN_STARTED,
                EventType.STATE_SNAPSHOT,
                EventType.MESSAGES_SNAPSHOT,
                EventType.CUSTOM,
                EventType.RUN_FINISHED,
            ]
            for lifecycle in (events[0], events[-1]):
                assert lifecycle.thread_id == "t-connect-lifecycle"
                assert lifecycle.run_id == "run-7"

    def when_replay_raises():

        async def it_emits_run_error_last(monkeypatch):
            graph = _graph(reply, checkpointer=MemorySaver())

            async def failing_aget_state(config):
                raise RuntimeError("checkpoint unreadable")

            monkeypatch.setattr(graph.compiled, "aget_state", failing_aget_state)

            events = await _connect(graph, _make_input(thread_id="t-connect-error"))

            assert [e.type for e in events] == [
                EventType.RUN_STARTED,
                EventType.RUN_ERROR,
            ]
            assert events[-1].message == "checkpoint unreadable"

        def when_on_unmapped_is_raise():

            async def it_propagates_unmapped_event_error_after_the_snapshots():
                graph = _graph(ask_plain_interrupt, checkpointer=MemorySaver())
                await graph.ainvoke(
                    UserAsked(question="go"),
                    config=_config("t-connect-unmapped"),
                )
                adapter = _adapter(graph, on_unmapped="raise")
                events: list[BaseEvent] = []

                with pytest.raises(UnmappedEventError, match="PlainInterrupt"):
                    async for event in adapter.connect(
                        _make_input(thread_id="t-connect-unmapped")
                    ):
                        events.append(event)

                assert _types(events) == [
                    EventType.RUN_STARTED,
                    EventType.STATE_SNAPSHOT,
                    EventType.MESSAGES_SNAPSHOT,
                ]

    def when_checkpointer_present():

        def when_existing_thread():

            async def it_replays_state_from_checkpoint():
                graph = _graph(ask_pending, checkpointer=MemorySaver())
                await graph.ainvoke(
                    UserAsked(question="go"),
                    config=_config("t-connect"),
                )

                events = await _connect(
                    graph,
                    _make_input(thread_id="t-connect"),
                    seed_factory=_ask("unused"),
                )

                assert any(e.type == EventType.STATE_SNAPSHOT for e in events)
                assert any(e.type == EventType.MESSAGES_SNAPSHOT for e in events)
                interrupted = _custom(events, "interrupted")
                assert len(interrupted) == 1
                assert interrupted[0].value["draft"] == "pending"

            def when_the_class_of_the_open_interrupt_cannot_be_rebuilt():
                # The class is local, so LangGraph's default serde cannot
                # import it again.
                async def _paused_on_a_lost_class(thread_id: str) -> EventGraph:
                    class _Unimportable(Interrupted):
                        note: str = ""

                    @on(UserAsked)
                    def ask_lost(event: UserAsked) -> _Unimportable:
                        return _Unimportable(note="lost")

                    graph = _graph(ask_lost, checkpointer=MemorySaver())
                    await graph.ainvoke(
                        UserAsked(question="go"), config=_config(thread_id)
                    )
                    return graph

                def when_langgraph_checkpoint_is_older_than_4_3_0():
                    @pytest.mark.skipif(
                        A_DATACLASS_THAT_CANNOT_BE_REBUILT_READS_AS_A_DICT,
                        reason="langgraph-checkpoint 4.3.0 or newer returns a dict",
                    )
                    async def it_reports_no_interrupt():
                        graph = await _paused_on_a_lost_class("t-lost-old")

                        events = await _connect(
                            graph, _make_input(thread_id="t-lost-old")
                        )

                        assert _types(events) == [
                            EventType.RUN_STARTED,
                            EventType.STATE_SNAPSHOT,
                            EventType.MESSAGES_SNAPSHOT,
                            EventType.RUN_FINISHED,
                        ]
                        assert events[-1].outcome is None

                def when_langgraph_checkpoint_is_4_3_0_or_newer():
                    @pytest.mark.skipif(
                        not A_DATACLASS_THAT_CANNOT_BE_REBUILT_READS_AS_A_DICT,
                        reason="langgraph-checkpoint older than 4.3.0 returns None",
                    )
                    async def it_names_dict_as_the_reason_of_the_interrupt():
                        graph = await _paused_on_a_lost_class("t-lost-new")
                        (interrupt_id,) = await _open_interrupt_ids(graph, "t-lost-new")

                        events = await _connect(
                            graph, _make_input(thread_id="t-lost-new")
                        )

                        assert events[-1].outcome == RunFinishedInterruptOutcome(
                            interrupts=[AguiInterrupt(id=interrupt_id, reason="dict")]
                        )

                    def when_on_unmapped_is_raise():
                        @pytest.mark.skipif(
                            not A_DATACLASS_THAT_CANNOT_BE_REBUILT_READS_AS_A_DICT,
                            reason="langgraph-checkpoint older than 4.3.0 returns None",
                        )
                        async def it_raises_unmapped_event_error_for_the_dict():
                            graph = await _paused_on_a_lost_class("t-lost-raise")
                            adapter = _adapter(graph, on_unmapped="raise")

                            with pytest.raises(
                                UnmappedEventError, match="dict has no AG-UI mapping"
                            ):
                                async for _ in adapter.connect(
                                    _make_input(thread_id="t-lost-raise")
                                ):
                                    pass

        def when_new_thread():

            async def it_emits_empty_snapshots():
                graph = _graph(reply, checkpointer=MemorySaver())
                events = await _connect(
                    graph,
                    _make_input(thread_id="brand-new-thread"),
                    seed_factory=_ask("unused"),
                )
                replay = events[1:-1]
                assert len(replay) == 2
                assert replay[0].type == EventType.STATE_SNAPSHOT
                assert replay[0].snapshot == {}
                assert replay[1].type == EventType.MESSAGES_SNAPSHOT
                assert replay[1].messages == []

    def when_no_checkpointer():

        async def it_emits_empty_snapshots():
            graph = _graph(reply)
            events = await _connect(graph, seed_factory=_ask("unused"))
            replay = events[1:-1]
            assert len(replay) == 2
            assert replay[0].type == EventType.STATE_SNAPSHOT
            assert replay[0].snapshot == {}
            assert replay[1].type == EventType.MESSAGES_SNAPSHOT
            assert replay[1].messages == []

    def when_the_client_forwards_a_run_config():

        async def it_reads_the_checkpoint_by_thread_id_only(monkeypatch):
            graph = _graph(ask_pending, checkpointer=MemorySaver())
            await graph.ainvoke(
                UserAsked(question="go"),
                config=_config("t-connect-config"),
            )

            captured: list[dict[str, Any]] = []
            original_aget_state = graph.compiled.aget_state

            async def capture_aget_state(config):
                captured.append(config)
                return await original_aget_state(config)

            monkeypatch.setattr(graph.compiled, "aget_state", capture_aget_state)

            events = await _connect(
                graph,
                _make_input(
                    thread_id="t-connect-config",
                    forwarded_props={
                        "langgraph_config": {
                            "recursion_limit": 13,
                            "configurable": {"tenant_id": "acme"},
                        }
                    },
                ),
                seed_factory=_ask("unused"),
            )

            assert captured == [{"configurable": {"thread_id": "t-connect-config"}}]
            assert any(e.type == EventType.STATE_SNAPSHOT for e in events)

    def when_the_checkpointer_reads_a_configurable_key():

        @pytest.fixture
        async def adapter():
            adapter = _adapter(
                _graph(ask_pending, checkpointer=_TenantSaver()),
                seed_factory=_ask("go"),
            )
            [
                event
                async for event in adapter.stream(
                    _make_input(thread_id="t-tenant"), config=_TENANT_CONFIG
                )
            ]
            return adapter

        async def it_replays_the_checkpoint(adapter):
            events = [
                event
                async for event in adapter.connect(
                    _make_input(thread_id="t-tenant"), config=_TENANT_CONFIG
                )
            ]

            assert events[-1].type == EventType.RUN_FINISHED
            interrupted = _custom(events, "interrupted")
            assert interrupted[0].value["draft"] == "pending"

        def when_the_server_config_is_absent():

            async def it_ends_the_replay_as_the_checkpointer_dictates(adapter):
                input_data = _make_input(thread_id="t-tenant")
                events = [event async for event in adapter.connect(input_data)]

                assert _types(events) == [EventType.RUN_STARTED, EventType.RUN_ERROR]
                assert "tenant" in events[-1].message

    def when_the_server_config_names_a_reserved_key():

        @pytest.mark.parametrize("key", ["thread_id", "__lge_pause_budget"])
        def it_raises_at_call_time(key):
            adapter = _adapter(_graph(ask_pending, checkpointer=MemorySaver()))

            with pytest.raises(ValueError, match="config=") as raised:
                adapter.connect(_make_input(), config={"configurable": {key: "x"}})

            assert key in str(raised.value)

    def when_internal_audit_log_present():
        async def it_strips_events_audit_log_from_state_snapshot():
            """`events` is graph-internal and must not leak into client state.

            The EventGraph auto-injects an `events` reducer for the cumulative
            audit log.  AG-UI clients echo any `state.*` key back via
            `RunAgentInput.state` on every Send — round-tripping the entire
            audit log every run is O(history) wire bloat and the log itself is
            never a client concern.
            """
            from langgraph_events import SKIP, ScalarReducer

            focus = ScalarReducer[UserAsked, str](
                name="focus",
                event_type=UserAsked,
                fn=lambda e: e.question or SKIP,
            )

            graph = _graph(
                reply_hi,
                checkpointer=MemorySaver(),
                reducers=[message_reducer(), focus],
            )
            config = _config("t-connect-no-events-leak")
            await graph.ainvoke(UserAsked(question="scene-7"), config=config)

            # Sanity: the checkpoint really does carry a non-empty audit log.
            checkpoint_events = graph.get_state(config).events
            assert len(checkpoint_events) >= 1

            events = await _connect(
                graph,
                _make_input(thread_id="t-connect-no-events-leak"),
                seed_factory=_ask("unused"),
            )

            state_snapshots = _of_type(events, EventType.STATE_SNAPSHOT)
            assert len(state_snapshots) == 1
            snapshot = state_snapshots[0].snapshot
            # The internal audit log must NOT leak to the client.
            assert "events" not in snapshot
            # Dedicated channels remain stripped.
            assert "messages" not in snapshot
            # User-defined reducers must STILL be present (no over-filtering).
            assert snapshot.get("focus") == "scene-7"


def describe_snapshot():
    def when_the_thread_is_paused_on_an_interrupt():

        @pytest.fixture
        async def graph():
            graph = _graph(ask_pending, checkpointer=MemorySaver())
            await graph.ainvoke(UserAsked(question="go"), config=_config("t-snap"))
            return graph

        async def it_emits_connect_less_the_interrupt_events_and_outcome(graph):
            adapter = _adapter(graph)
            input_data = _make_input(thread_id="t-snap", run_id="run-9")

            snapshot = [event async for event in adapter.snapshot(input_data)]
            connect = [event async for event in adapter.connect(input_data)]

            assert _types(snapshot) == [
                EventType.RUN_STARTED,
                EventType.STATE_SNAPSHOT,
                EventType.MESSAGES_SNAPSHOT,
                EventType.RUN_FINISHED,
            ]
            interrupted = _custom(connect, "interrupted")
            assert len(interrupted) == 1
            assert connect[:-1] == [*snapshot[:-1], *interrupted]
            assert connect[-1].outcome.type == "interrupt"
            assert snapshot[-1].outcome is None

    def when_the_interrupt_is_a_frontend_tool_call():

        async def it_emits_no_tool_call_event():
            @on(AskConfirm)
            def request(event: AskConfirm) -> FrontendToolCallRequested:
                return FrontendToolCallRequested(
                    name="confirm", args={}, tool_call_id="tc-snap-1"
                )

            graph = _graph(request, checkpointer=MemorySaver())
            await graph.ainvoke(AskConfirm(prompt="Ship?"), config=_config("t-fe"))
            adapter = _adapter(graph)

            events = [e async for e in adapter.snapshot(_make_input(thread_id="t-fe"))]

            assert _types(events) == [
                EventType.RUN_STARTED,
                EventType.STATE_SNAPSHOT,
                EventType.MESSAGES_SNAPSHOT,
                EventType.RUN_FINISHED,
            ]

    def when_the_thread_has_no_checkpoint():

        async def it_emits_empty_snapshots_in_a_run():
            adapter = _adapter(_graph(reply, checkpointer=MemorySaver()))

            events = [e async for e in adapter.snapshot(_make_input(thread_id="t-new"))]

            assert _types(events) == [
                EventType.RUN_STARTED,
                EventType.STATE_SNAPSHOT,
                EventType.MESSAGES_SNAPSHOT,
                EventType.RUN_FINISHED,
            ]
            assert events[1].snapshot == {}
            assert events[2].messages == []

    def when_the_server_config_names_a_reserved_key():

        def it_raises_at_call_time():
            adapter = _adapter(_graph(ask_pending, checkpointer=MemorySaver()))

            with pytest.raises(ValueError, match="thread_id"):
                adapter.snapshot(
                    _make_input(), config={"configurable": {"thread_id": "x"}}
                )


def describe_the_thread_id_of_the_input():
    def when_it_is_empty():

        @pytest.mark.parametrize("method", ["stream", "connect", "snapshot"])
        def it_raises_at_call_time(method):
            adapter = _adapter(_graph(reply))

            with pytest.raises(ValueError, match=r"thread_id.*''"):
                getattr(adapter, method)(_make_input(thread_id=""))


class _TenantSaver(MemorySaver):
    """A ``MemorySaver`` that refuses a config without ``configurable["tenant"]``."""

    @staticmethod
    def _require_tenant(config: Any) -> None:
        if "tenant" not in config["configurable"]:
            raise KeyError("the checkpointer needs configurable['tenant']")

    async def aget_tuple(self, config: Any) -> Any:
        self._require_tenant(config)
        return await super().aget_tuple(config)

    async def aput(self, config: Any, *args: Any) -> Any:
        self._require_tenant(config)
        return await super().aput(config, *args)


_TENANT_CONFIG: RunnableConfig = {"configurable": {"tenant": "acme"}}

_CLIENT_RUN_CONFIG: dict[str, Any] = {
    "recursion_limit": 1_000_000,
    "metadata": {"probe": "client"},
    "tags": ["client"],
    "run_name": "client",
    "configurable": {"llm_override": "client-model", "locale": "en"},
}


def describe_stream_run_config():

    @pytest.fixture
    def seen() -> dict[str, Any]:
        return {}

    @pytest.fixture
    def adapter(seen):
        @on(UserAsked)
        def read_config(event: UserAsked, config: RunnableConfig) -> AgentReplied:
            seen.update(config)
            return AgentReplied(message=AIMessage(content="hi"))

        return _adapter(_graph(read_config))

    async def _drain(adapter, forwarded_props=None, **kwargs):
        input_data = _make_input(
            thread_id="t-run", forwarded_props=forwarded_props or {}
        )
        return [event async for event in adapter.stream(input_data, **kwargs)]

    def when_no_server_config():

        async def it_gives_the_handler_the_thread_id(adapter, seen):
            await _drain(adapter)

            assert seen["configurable"]["thread_id"] == "t-run"

        async def it_runs_a_long_turn_under_the_auto_sized_limit():
            events = await _stream(
                _graph(count_to_twenty), seed_factory=lambda inp: Counted()
            )

            assert events[-1].type == EventType.RUN_FINISHED

        @pytest.mark.parametrize(
            "forwarded_props",
            [
                {"langgraph_config": _CLIENT_RUN_CONFIG},
                {"config": _CLIENT_RUN_CONFIG},
                _CLIENT_RUN_CONFIG,
            ],
            ids=["langgraph_config", "config", "top_level"],
        )
        async def it_ignores_the_client_run_config(adapter, seen, forwarded_props):
            await _drain(adapter, forwarded_props)

            assert "llm_override" not in seen["configurable"]
            assert "locale" not in seen["configurable"]
            assert seen["recursion_limit"] != 1_000_000
            assert "probe" not in seen.get("metadata", {})
            assert "client" not in seen.get("tags", [])
            assert seen.get("run_name") != "client"

    def when_server_config():

        async def it_gives_the_values_to_the_handler(adapter, seen):
            await _drain(
                adapter,
                config={
                    "configurable": {"locale": "fr"},
                    "recursion_limit": 50,
                    "metadata": {"probe": "server"},
                },
            )

            assert seen["configurable"]["locale"] == "fr"
            assert seen["configurable"]["thread_id"] == "t-run"
            assert seen["recursion_limit"] == 50
            assert seen["metadata"]["probe"] == "server"

        async def it_ignores_a_client_key_of_another_name(adapter, seen):
            await _drain(
                adapter,
                {"langgraph_config": _CLIENT_RUN_CONFIG},
                config={"configurable": {"tenant_id": "acme"}},
            )

            assert seen["configurable"]["tenant_id"] == "acme"
            assert "llm_override" not in seen["configurable"]

        @pytest.mark.parametrize("key", ["thread_id", "__lge_pause_budget"])
        def it_raises_at_call_time(adapter, seen, key):
            with pytest.raises(ValueError, match="config=") as raised:
                adapter.stream(
                    _make_input(thread_id="t-run"),
                    config={"configurable": {key: "x"}},
                )

            assert key in str(raised.value)
            assert seen == {}

        @pytest.mark.parametrize("key", ["checkpoint_ns", "checkpoint_id"])
        async def it_accepts_a_checkpoint_key(adapter, key):
            adapter.stream(_make_input(), config={"configurable": {key: ""}})

    def when_client_configurable():

        async def it_gives_an_allowed_client_key_to_the_handler(adapter, seen):
            await _drain(
                adapter,
                {"langgraph_config": _CLIENT_RUN_CONFIG},
                client_configurable={"locale"},
            )

            assert seen["configurable"]["locale"] == "en"
            assert "llm_override" not in seen["configurable"]
            assert seen["recursion_limit"] != 1_000_000

        async def it_lets_a_server_key_of_the_same_name_win(adapter, seen):
            await _drain(
                adapter,
                {"langgraph_config": _CLIENT_RUN_CONFIG},
                config={"configurable": {"locale": "fr"}},
                client_configurable={"locale"},
            )

            assert seen["configurable"]["locale"] == "fr"

        @pytest.mark.parametrize(
            "key",
            ["thread_id", "checkpoint_id", "checkpoint_ns", "__lge_pause_budget"],
        )
        def it_raises_on_a_reserved_name_at_call_time(adapter, seen, key):
            with pytest.raises(ValueError, match=key):
                adapter.stream(_make_input(), client_configurable={key})

            assert seen == {}

        def when_it_is_a_string():

            def it_raises_TypeError_at_call_time(adapter):
                with pytest.raises(TypeError, match="client_configurable"):
                    adapter.stream(_make_input(), client_configurable="locale")


def describe_custom_event_passthrough():
    async def it_maps_state_snapshot_frame_to_state_snapshot(monkeypatch):
        from langgraph_events.stream import StateSnapshotFrame

        graph = _graph(reply)
        calls = _patch_astream(
            monkeypatch,
            graph,
            StateSnapshotFrame(data={"messages": [], "step": "draft"}),
        )

        events = await _stream(graph)
        snapshots = _of_type(events, EventType.STATE_SNAPSHOT)

        assert len(calls) == 1
        assert calls[0]["include_llm_tokens"] is True
        assert calls[0]["include_custom_events"] is True
        assert len(snapshots) == 1
        assert snapshots[0].snapshot == {"messages": [], "step": "draft"}

    async def it_passes_intermediate_state_custom_event_frame_through(monkeypatch):
        from langgraph_events._custom_event import STATE_SNAPSHOT_EVENT_NAME
        from langgraph_events.stream import CustomEventFrame

        graph = _graph(reply)
        _patch_astream(
            monkeypatch,
            graph,
            CustomEventFrame(
                name=STATE_SNAPSHOT_EVENT_NAME,
                data={"messages": [], "step": "draft"},
            ),
        )

        events = await _stream(graph)
        custom_events = _custom(events, STATE_SNAPSHOT_EVENT_NAME)

        assert len(custom_events) == 1
        assert custom_events[0].value == {"messages": [], "step": "draft"}

    async def it_maps_custom_event_frame_to_custom_event(monkeypatch):
        from langgraph_events.stream import CustomEventFrame

        graph = _graph(reply)
        _patch_astream(
            monkeypatch, graph, CustomEventFrame(name="tool.progress", data={"pct": 80})
        )

        events = await _stream(graph)
        custom_events = _custom(events, "tool.progress")

        assert len(custom_events) == 1
        assert custom_events[0].value == {"pct": 80}


def describe_async_checkpoint_reads():
    async def it_uses_aget_state_for_interrupt_detection(monkeypatch):
        @on(UserAsked)
        def ask(event: UserAsked) -> ApprovalRequested:
            return ApprovalRequested(draft="needs review")

        graph = _graph(ask, checkpointer=MemorySaver())
        adapter = _adapter(graph)

        called = {"sync": False}

        def fail_get_state(config):
            called["sync"] = True
            raise AssertionError("sync get_state should not be called")

        monkeypatch.setattr(graph.compiled, "get_state", fail_get_state)
        events = await _collect(adapter, _make_input(thread_id="t-async-state"))

        assert called["sync"] is False
        interrupted = _custom(events, "interrupted")
        assert len(interrupted) == 1


def describe_checkpoint_loads_per_turn():
    # Each test runs the same turn twice on one saver: once as a plain
    # LangGraph run or graph call, and once through the adapter. The
    # difference is the number of loads that the adapter adds.

    async def _plain_resume_loads(saver: LoadCountingSaver, graph: Any) -> int:
        config = _config("t-plain")
        await graph.ainvoke(UserAsked(question="go"), config=config)
        _, loads = await saver.count_loads(
            graph.compiled.ainvoke(
                LGCommand(resume=ApprovalGiven(approved=True)), config=config
            )
        )
        return loads

    def when_the_turn_resumes_an_interrupt():
        async def it_adds_one_load_to_the_run():
            saver = LoadCountingSaver()
            graph = _graph(ask_approval, approve, checkpointer=saver)
            run_loads = await _plain_resume_loads(saver, graph)
            await graph.ainvoke(UserAsked(question="go"), config=_config("t-loads"))

            events, loads = await saver.count_loads(
                _resume(graph, _make_input(thread_id="t-loads"))
            )

            assert loads == run_loads + 1
            assert events[-1].type == EventType.RUN_FINISHED
            assert _last_snapshot(events).messages[-1].content == "Approved!"

        def when_the_resume_raises_a_new_interrupt():
            async def it_takes_the_new_interrupt_from_the_stream():
                @on(ApprovalGiven)
                def ask_again(event: ApprovalGiven) -> ApprovalRequested:
                    return ApprovalRequested(draft="second")

                saver = LoadCountingSaver()
                graph = _graph(ask_approval, ask_again, checkpointer=saver)
                run_loads = await _plain_resume_loads(saver, graph)
                config = _config("t-loads-again")
                await graph.ainvoke(UserAsked(question="go"), config=config)

                events, loads = await saver.count_loads(
                    _resume(graph, _make_input(thread_id="t-loads-again"))
                )

                assert loads == run_loads + 1
                assert [e.value["draft"] for e in _custom(events, "interrupted")] == [
                    "second"
                ]

        def when_the_resume_commits_client_state():
            async def it_loads_no_extra_checkpoint():
                saver = LoadCountingSaver()
                focus = ScalarReducer[FrontendStateMutated, str](
                    name="focus",
                    event_type=FrontendStateMutated,
                    fn=lambda e: e.state.get("focus", SKIP),
                )
                graph = _graph(
                    ask_approval,
                    approve,
                    reducers=[message_reducer(), focus],
                    checkpointer=saver,
                )
                run_loads = await _plain_resume_loads(saver, graph)
                config = _config("t-loads-state")
                await graph.ainvoke(UserAsked(question="go"), config=config)

                events, loads = await saver.count_loads(
                    _resume(
                        graph,
                        _make_input(thread_id="t-loads-state", state={"focus": "x"}),
                    )
                )

                # The adapter loads the checkpoint at the start of the turn.
                # The resume command writes the client state, so the client
                # state adds no load.
                turn_load = 1
                assert loads == run_loads + turn_load
                state = _of_type(events, EventType.STATE_SNAPSHOT)[-1].snapshot
                assert state["focus"] == "x"

    def when_the_turn_runs_a_seed():
        async def it_adds_no_load_to_the_run():
            saver = LoadCountingSaver()
            graph = _graph(reply, checkpointer=saver)
            _, run_loads = await saver.count_loads(
                graph.ainvoke(UserAsked(question="go"), config=_config("t-plain"))
            )

            events, loads = await saver.count_loads(
                _stream(graph, _make_input(thread_id="t-loads-seed"))
            )

            assert loads == run_loads
            assert _last_snapshot(events).messages[-1].content == "ok"

        def when_the_run_pauses():
            async def it_takes_the_interrupt_from_the_stream():
                saver = LoadCountingSaver()
                graph = _graph(ask_approval, checkpointer=saver)
                _, run_loads = await saver.count_loads(
                    graph.ainvoke(UserAsked(question="go"), config=_config("t-plain"))
                )

                events, loads = await saver.count_loads(
                    _stream(graph, _make_input(thread_id="t-loads-pause"))
                )

                assert loads == run_loads
                assert [e.value["draft"] for e in _custom(events, "interrupted")] == [
                    "needs approval"
                ]


def describe_seed_factory_state():
    def when_factory_accepts_state():
        async def it_passes_checkpoint_state_to_seed_factory():
            received_states: list[Any] = []

            def stateful_factory(inp: RunAgentInput, state: Any) -> UserAsked:
                received_states.append(state)
                return UserAsked(question="from stateful")

            graph = _graph(reply, checkpointer=MemorySaver())
            # Create a thread with state
            await graph.ainvoke(
                UserAsked(question="first"),
                config=_config("t-seed-state"),
            )

            adapter = _adapter(graph, seed_factory=stateful_factory)
            await _collect(adapter, _make_input(thread_id="t-seed-state"))

            assert len(received_states) == 1
            state = received_states[0]
            assert state is not None
            assert "events" in state
            # Raw snapshot passthrough for advanced access
            assert state["snapshot"] is not None
            assert hasattr(state["snapshot"], "values")
            assert hasattr(state["snapshot"], "next")
            # Prove identity — snapshot.values IS the reducers dict
            snapshot_vals = state["snapshot"].values
            assert isinstance(snapshot_vals, dict)
            assert snapshot_vals == state["reducers"]

    def when_single_arg_seed_factory():
        async def it_accepts_single_arg_factory():
            graph = _graph(reply)
            events = await _stream(graph, seed_factory=_ask("simple"))

            assert events[0].type == EventType.RUN_STARTED
            assert events[-1].type == EventType.RUN_FINISHED

        async def it_passes_only_the_input_to_a_bound_method():
            class Seeds:
                def __init__(self) -> None:
                    self.received: list[RunAgentInput] = []

                def seed(self, input_data: RunAgentInput, /) -> UserAsked:
                    self.received.append(input_data)
                    return UserAsked(question="bound")

            seeds = Seeds()
            input_data = _make_input()
            graph = _graph(reply, checkpointer=MemorySaver())

            events = await _stream(graph, input_data, seed_factory=seeds.seed)

            assert seeds.received == [input_data]
            assert events[-1].type == EventType.RUN_FINISHED

    def when_no_checkpointer():
        async def it_seed_factory_receives_none():
            received_states: list[Any] = []

            def stateful_factory(inp: RunAgentInput, state: Any) -> UserAsked:
                received_states.append(state)
                return UserAsked(question="no cp")

            graph = _graph(reply)  # no checkpointer
            adapter = _adapter(graph, seed_factory=stateful_factory)
            await _collect(adapter, _make_input())

            assert len(received_states) == 1
            assert received_states[0] is None


def describe_interrupt_replay():
    def when_interrupted():
        async def it_replays_interrupt_on_reconnect():
            call_count = {"n": 0}

            @on(UserAsked)
            def ask(event: UserAsked) -> ApprovalRequested:
                call_count["n"] += 1
                return ApprovalRequested(draft="pending")

            graph = _graph(ask, checkpointer=MemorySaver())
            # Create interrupted thread
            await graph.ainvoke(
                UserAsked(question="go"),
                config=_config("t-gate"),
            )
            initial_calls = call_count["n"]

            events = await _stream(
                graph, _make_input(thread_id="t-gate"), seed_factory=_ask("retry")
            )

            # Handler should NOT have been called again
            assert call_count["n"] == initial_calls
            # Should have state + interrupt, wrapped in run lifecycle
            assert events[0].type == EventType.RUN_STARTED
            assert events[-1].type == EventType.RUN_FINISHED
            assert any(e.type == EventType.STATE_SNAPSHOT for e in events)
            interrupted = _custom(events, "interrupted")
            assert len(interrupted) == 1
            assert interrupted[0].value["draft"] == "pending"

    def when_not_interrupted():
        async def it_executes_normally():
            graph = _graph(reply_done, checkpointer=MemorySaver())
            events = await _stream(graph, _make_input(thread_id="t-gate-clean"))

            assert events[0].type == EventType.RUN_STARTED
            assert events[-1].type == EventType.RUN_FINISHED
            ai_msgs = _roled(events, "assistant")
            assert any("done" in m.content for m in ai_msgs)


def describe_AGUICustomEvent():
    def when_agui_event_name_implemented():
        async def it_uses_agui_event_name():
            @on(UserAsked)
            def emit(event: UserAsked) -> NamedEvent:
                return NamedEvent(data="hello")

            graph = _graph(emit)
            events = await _stream(graph)

            custom = _custom(events, "custom.named")
            assert len(custom) == 1
            assert custom[0].value == {"data": "hello"}

    def when_agui_event_name_not_implemented():
        async def it_falls_back_to_class_name():
            @on(UserAsked)
            def emit(event: UserAsked) -> TaskCreated:
                return TaskCreated(title="fallback")

            graph = _graph(emit)
            events = await _stream(graph)

            # Should use class name, not agui_event_name
            custom = _custom(events, "TaskCreated")
            assert len(custom) == 1


def describe_RunRefusedError():
    def when_pickled():
        def it_keeps_the_code_and_the_message():
            dumped = pickle.dumps(RunRefusedError("too_large", "Too big."))

            err = pickle.loads(dumped)  # noqa: S301 - the test wrote the bytes

            assert (err.code, err.message) == ("too_large", "Too big.")

    def when_printed():
        def it_shows_the_code_and_the_message():
            assert str(RunRefusedError("too_large", "Too big.")) == (
                "too_large: Too big."
            )


def describe_connect_frontend_tool_interrupt():
    async def it_replays_tool_call_triple():
        @on(AskConfirm)
        def request(event: AskConfirm) -> FrontendToolCallRequested:
            return FrontendToolCallRequested(
                name="confirm",
                args={"prompt": event.prompt},
                tool_call_id="tc-connect-1",
            )

        graph = _graph(request, checkpointer=MemorySaver())
        await graph.ainvoke(
            AskConfirm(prompt="Ship v1?"),
            config=_config("t-connect-fe"),
        )

        events = await _connect(
            graph,
            _make_input(thread_id="t-connect-fe"),
            seed_factory=lambda inp: AskConfirm(prompt="unused"),
        )

        triple = _tool_call_types(events)
        assert triple == _TOOL_CALL_TRIPLE
        start = next(e for e in events if e.type == EventType.TOOL_CALL_START)
        args_ev = next(e for e in events if e.type == EventType.TOOL_CALL_ARGS)
        assert start.tool_call_id == "tc-connect-1"
        assert start.tool_call_name == "confirm"
        assert json.loads(args_ev.delta) == {"prompt": "Ship v1?"}

        # No generic "interrupted" CustomEvent — the frontend-tool mapper preempted it
        assert not any(
            e.type == EventType.CUSTOM and e.name == "interrupted" for e in events
        )


def describe_connect_completed_thread():
    async def it_emits_state_and_messages():
        graph = _graph(reply_done, checkpointer=MemorySaver())
        await graph.ainvoke(
            UserAsked(question="go"),
            config=_config("t-completed"),
        )

        events = await _connect(
            graph, _make_input(thread_id="t-completed"), seed_factory=_ask("unused")
        )

        assert any(e.type == EventType.STATE_SNAPSHOT for e in events)
        assert any(e.type == EventType.MESSAGES_SNAPSHOT for e in events)
        # No interrupt — thread completed successfully
        interrupted = _custom(events, "interrupted")
        assert len(interrupted) == 0


def describe_agui_event_name_edge_cases():
    def when_event_has_name_but_no_agui_dict():

        async def it_warns_and_suppresses():
            @on(UserAsked)
            def emit(event: UserAsked) -> NameOnlyEvent:
                return NameOnlyEvent(data="test")

            graph = _graph(emit)
            adapter = _adapter(graph)
            _warned_classes.discard(NameOnlyEvent)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                events = await _collect(adapter, _make_input())

            # Not AGUISerializable → suppressed with warning
            custom = _custom(events, "custom.name")
            assert len(custom) == 0
            assert any("NameOnlyEvent" in str(x.message) for x in w)


def describe_multi_seed_factory():
    async def it_handles_list_of_seeds():
        @on(UserAsked)
        def reply(event: UserAsked) -> AgentReplied:
            return AgentReplied(message=AIMessage(content=f"Re: {event.question}"))

        graph = _graph(reply)
        events = await _stream(
            graph,
            seed_factory=lambda inp: [
                UserAsked(question="first"),
                UserAsked(question="second"),
            ],
        )

        assert events[0].type == EventType.RUN_STARTED
        assert events[-1].type == EventType.RUN_FINISHED
        # Both seeds should produce replies
        last_snap = _last_snapshot(events)
        all_content = " ".join(
            m.content for m in last_snap.messages if m.role == "assistant"
        )
        assert "first" in all_content
        assert "second" in all_content


def describe_llm_streaming_single_start():
    async def it_emits_text_message_start_exactly_once():
        """LLM streaming emits exactly one TEXT_MESSAGE_START per call."""
        graph = _graph(_llm_replier("dedup me"))
        events = await _stream(graph)

        starts = _of_type(events, EventType.TEXT_MESSAGE_START)
        # Exactly one start — from LLM streaming
        assert len(starts) == 1


def describe_llm_streaming_on_resume():
    async def it_streams_tokens_during_resume():
        llm = FakeListChatModel(responses=["resumed reply"], sleep=0)

        @on(ApprovalGiven)
        async def approve(
            event: ApprovalGiven,
            messages: list[BaseMessage],
        ) -> AgentReplied:
            response = await llm.ainvoke([*messages, HumanMessage(content="approved")])
            return AgentReplied(message=response)

        graph = _graph(ask_approval, approve, checkpointer=MemorySaver())
        await graph.ainvoke(
            UserAsked(question="go"),
            config=_config("t-llm-resume"),
        )

        events = await _resume(
            graph, _make_input(thread_id="t-llm-resume"), include_reducers=True
        )

        assert events[0].type == EventType.RUN_STARTED
        assert events[-1].type == EventType.RUN_FINISHED
        # Should have streamed tokens
        deltas = [e.delta for e in events if e.type == EventType.TEXT_MESSAGE_CONTENT]
        assert len(deltas) >= 1
        assert "".join(deltas) == "resumed reply"


def describe_MapperContext():
    def it_generates_incrementing_message_ids():
        ctx = MapperContext(
            run_id="r1",
            thread_id="t1",
            input_data=_make_input(),
        )
        assert ctx.next_message_id() == "msg-1"
        assert ctx.next_message_id() == "msg-2"
        assert ctx.next_message_id() == "msg-3"

    def it_allows_reused_llm_run_id_after_close():
        ctx = MapperContext(
            run_id="r1",
            thread_id="t1",
            input_data=_make_input(),
        )

        first_id, is_new_first = ctx.ensure_stream_message_id("llm-run")
        assert is_new_first is True
        assert first_id == "msg-1"

        assert ctx.close_stream_message_id("llm-run") == "msg-1"

        second_id, is_new_second = ctx.ensure_stream_message_id("llm-run")
        assert is_new_second is True
        assert second_id == "msg-2"


def describe_snapshot_uses_langchain_ids():
    """Snapshots use original LangChain IDs for cross-run consistency."""

    async def it_uses_langchain_ids_not_streaming_ids():
        """Snapshot AI message keeps its LangChain ID, not the streaming msg-N ID."""
        graph = _graph(_llm_replier("hello"))
        events = await _stream(graph, include_reducers=True)

        starts = _of_type(events, EventType.TEXT_MESSAGE_START)
        assert len(starts) == 1
        stream_msg_id = starts[0].message_id

        ai_msgs = _roled(events, "assistant")
        assert len(ai_msgs) >= 1
        # Snapshot uses LangChain ID, NOT the streaming ID
        assert ai_msgs[-1].id != stream_msg_id
        assert ai_msgs[-1].id.startswith("lc_run--")

    async def it_preserves_all_original_ids():
        """All messages in snapshot keep their LangChain IDs."""
        llm = FakeListChatModel(responses=["reply"], sleep=0)

        @on(UserSent)
        async def stream_reply(
            event: UserSent,
            messages: list[BaseMessage],
        ) -> AgentReplied:
            response = await llm.ainvoke(messages)
            return AgentReplied(message=response)

        graph = _graph(stream_reply)
        events = await _stream(
            graph,
            seed_factory=lambda inp: UserSent(
                message=HumanMessage(content="hello", id="human-1")
            ),
            include_reducers=True,
        )

        last_snap = _last_snapshot(events)

        human_msgs = _by_role(last_snap.messages, "user")
        assert len(human_msgs) >= 1
        assert human_msgs[0].id == "human-1"

        ai_msgs = _by_role(last_snap.messages, "assistant")
        assert len(ai_msgs) >= 1
        # AI message uses LangChain ID, not streaming ID
        assert not ai_msgs[-1].id.startswith("msg-")

    async def it_uses_langchain_ids_across_multiple_llm_calls():
        """Both AI messages keep LangChain IDs after two LLM streams."""
        llm = FakeListChatModel(responses=["first reply", "second reply"], sleep=0)

        @on(UserAsked)
        async def first_reply(
            event: UserAsked,
            messages: list[BaseMessage],
        ) -> AgentReplied:
            response = await llm.ainvoke(
                [*messages, HumanMessage(content=event.question)]
            )
            return AgentReplied(message=response)

        @on(AgentReplied)
        async def second_reply(
            event: AgentReplied,
            messages: list[BaseMessage],
        ) -> FollowUpReply:
            response = await llm.ainvoke([*messages, HumanMessage(content="follow up")])
            return FollowUpReply(message=response)

        graph = _graph(first_reply, second_reply)
        events = await _stream(graph, include_reducers=True)

        starts = _of_type(events, EventType.TEXT_MESSAGE_START)
        assert len(starts) == 2

        msg_snapshots = _of_type(events, EventType.MESSAGES_SNAPSHOT)
        last_snap = msg_snapshots[-1]
        ai_msgs = _by_role(last_snap.messages, "assistant")
        assert len(ai_msgs) == 2
        for m in ai_msgs:
            assert m.id.startswith("lc_run--"), f"Expected LangChain ID, got {m.id}"
            assert not m.id.startswith("msg-")


def describe_non_streamed_id_reconciliation():
    """Non-streamed AI messages appear only in MESSAGES_SNAPSHOT."""

    def when_non_streamed_ai_message():
        async def it_delivers_via_snapshot_only():
            """Snapshot delivers non-streamed AI with original LC ID."""
            ai = AIMessage(content="from history", id="lc-ai-1")

            @on(UserAsked)
            def emit(event: UserAsked) -> PhaseA:
                return PhaseA(messages=(ai,))

            graph = _graph(emit)
            events = await _stream(graph)

            starts = _of_type(events, EventType.TEXT_MESSAGE_START)
            assert len(starts) == 0

            ai_msgs = _roled(events, "assistant")
            assert len(ai_msgs) == 1
            assert ai_msgs[0].id == "lc-ai-1"

    def when_multiple_non_streamed_ai_messages():
        async def it_delivers_all_via_snapshot_using_original_ids():
            ai1 = AIMessage(content="first", id="lc-ai-1")
            ai2 = AIMessage(content="second", id="lc-ai-2")

            @on(UserAsked)
            def step1(event: UserAsked) -> PhaseA:
                return PhaseA(messages=(ai1,))

            @on(PhaseA)
            def step2(event: PhaseA) -> PhaseB:
                return PhaseB(messages=(ai2,))

            graph = _graph(step1, step2)
            events = await _stream(graph)

            starts = _of_type(events, EventType.TEXT_MESSAGE_START)
            assert len(starts) == 0

            snapshots = _of_type(events, EventType.MESSAGES_SNAPSHOT)
            last_snap = snapshots[-1]
            ai_msgs = _by_role(last_snap.messages, "assistant")
            snapshot_ids = {m.id for m in ai_msgs}
            assert snapshot_ids == {"lc-ai-1", "lc-ai-2"}

    def when_ai_message_has_no_content_or_tool_calls():
        async def it_does_not_create_orphan_id_override():
            """Empty AI message appears in snapshot with original LC ID."""
            empty_ai = AIMessage(content="", id="lc-empty")

            @on(UserAsked)
            def emit(event: UserAsked) -> PhaseA:
                return PhaseA(messages=(empty_ai,))

            graph = _graph(emit)
            events = await _stream(graph)

            # No TextMessageStart should have been emitted
            starts = _of_type(events, EventType.TEXT_MESSAGE_START)
            assert len(starts) == 0

            # Snapshot should keep the original LC ID, not rewrite to an orphan msg-*
            ai_msgs = _roled(events, "assistant")
            for m in ai_msgs:
                assert not m.id.startswith("msg-"), (
                    f"Orphan override: snapshot rewrote to {m.id} with no "
                    f"corresponding TextMessageStart"
                )


def describe_unclosed_stream_on_error():
    async def it_emits_text_message_end_before_run_error(monkeypatch):
        """TEXT_MESSAGE_END must be emitted for open streams before RUN_ERROR."""
        from langgraph_events.stream import LLMToken

        graph = _graph(reply)

        async def exploding_stream(seed: Any, **kwargs: Any) -> Any:
            del seed, kwargs
            yield LLMToken(run_id="llm-run-1", content="partial ")
            yield LLMToken(run_id="llm-run-1", content="content")
            raise RuntimeError("mid-stream failure")

        monkeypatch.setattr(graph, "astream_events", exploding_stream)

        events = await _stream(graph)

        types = _types(events)
        assert EventType.RUN_STARTED in types
        assert EventType.TEXT_MESSAGE_START in types
        assert EventType.TEXT_MESSAGE_CONTENT in types
        assert EventType.RUN_ERROR in types

        # TEXT_MESSAGE_END must appear before RUN_ERROR
        assert EventType.TEXT_MESSAGE_END in types
        end_idx = types.index(EventType.TEXT_MESSAGE_END)
        error_idx = types.index(EventType.RUN_ERROR)
        assert end_idx < error_idx, (
            f"TEXT_MESSAGE_END (idx={end_idx}) must come before "
            f"RUN_ERROR (idx={error_idx})"
        )


def describe_changed_reducers_none_fallback():
    """Adapter handles StreamFrame.changed_reducers=None (v1/sync path)."""

    async def it_emits_state_and_messages_on_first_frame(monkeypatch):
        """When changed_reducers is None, first frame emits both snapshots."""
        from langgraph_events.stream import StreamFrame

        graph = _graph(reply)
        # Simulate v1 path: changed_reducers=None
        _patch_astream(
            monkeypatch,
            graph,
            StreamFrame(
                event=UserAsked(question="go"),
                reducers={"messages": [HumanMessage(content="go")]},
                changed_reducers=None,
            ),
            StreamFrame(
                event=AgentReplied(message=AIMessage(content="ok")),
                reducers={
                    "messages": [
                        HumanMessage(content="go"),
                        AIMessage(content="ok"),
                    ]
                },
                changed_reducers=None,
            ),
        )

        events = await _stream(graph)

        state_snapshots = _of_type(events, EventType.STATE_SNAPSHOT)
        msg_snapshots = _of_type(events, EventType.MESSAGES_SNAPSHOT)

        # First frame emits state snapshot; second does not (since
        # changed_reducers=None falls through to "already emitted" check)
        assert len(state_snapshots) == 1
        # Messages are present in reducers but changed_reducers is None,
        # so MessagesSnapshot is NOT emitted (requires explicit "messages"
        # in changed_reducers).
        assert len(msg_snapshots) == 0


def describe_system_message_conversion():
    """SystemMessage in message_reducer is converted to AG-UI SystemMessage."""

    async def it_includes_system_message_in_snapshot():
        events = await _emit(SystemMessage(content="You are a helpful assistant"))

        sys_msgs = _roled(events, "system")
        assert len(sys_msgs) >= 1
        assert sys_msgs[0].content == "You are a helpful assistant"


def describe_agui_message_extras():
    """The reserved `additional_kwargs` key rides through onto the AG-UI message."""

    def when_the_reserved_key_carries_a_mapping():
        async def it_forwards_each_entry_as_an_agui_message_field():
            events = await _emit(
                SystemMessage(
                    content="the step failed",
                    additional_kwargs={
                        "langgraph_events.agui": {"failure": {"retryable": True}}
                    },
                )
            )

            [sys_msg] = _roled(events, "system")
            assert sys_msg.model_dump()["failure"] == {"retryable": True}

        async def it_forwards_on_a_tool_message():
            events = await _emit(
                ToolMessage(
                    content="42",
                    tool_call_id="tc-1",
                    additional_kwargs={"langgraph_events.agui": {"latency_ms": 12}},
                )
            )

            [tool_msg] = _roled(events, "tool")
            assert tool_msg.model_dump()["latency_ms"] == 12

        async def it_forwards_on_a_user_message():
            events = await _emit(
                HumanMessage(
                    content="hello",
                    additional_kwargs={"langgraph_events.agui": {"source": "voice"}},
                )
            )

            [user_msg] = _roled(events, "user")
            assert user_msg.model_dump()["source"] == "voice"

        async def it_forwards_on_an_assistant_message():
            events = await _emit(
                AIMessage(
                    content="hi",
                    additional_kwargs={"langgraph_events.agui": {"confidence": 0.9}},
                )
            )

            [ai_msg] = _roled(events, "assistant")
            assert ai_msg.model_dump()["confidence"] == 0.9

    def when_the_reserved_key_is_absent():
        async def it_adds_no_fields():
            events = await _emit(
                SystemMessage(
                    content="plain",
                    additional_kwargs={"internal_trace_id": "t-1"},
                )
            )

            [sys_msg] = _roled(events, "system")
            assert sys_msg.model_extra == {}

    def when_an_entry_names_metadata():
        """AG-UI 1.0 declares ``metadata`` as an open container of extra data.

        Before 1.0 it was an extra field, so the slot keeps carrying it.
        """

        async def it_sets_the_declared_metadata_field():
            events = await _emit(
                SystemMessage(
                    content="plain",
                    additional_kwargs={
                        "langgraph_events.agui": {"metadata": {"tag": "a"}}
                    },
                )
            )

            [sys_msg] = _roled(events, "system")
            assert sys_msg.metadata == {"tag": "a"}

        def when_the_value_is_not_a_mapping():
            def _bad_metadata_message() -> SystemMessage:
                return SystemMessage(
                    content="plain",
                    additional_kwargs={
                        "langgraph_events.agui": {"metadata": "x", "failure": "kept"}
                    },
                )

            async def it_drops_the_entry_and_keeps_the_rest():
                events = await _emit(_bad_metadata_message())

                assert not _of_type(events, EventType.RUN_ERROR)
                [sys_msg] = _roled(events, "system")
                assert sys_msg.metadata is None
                assert sys_msg.model_extra == {"failure": "kept"}

            async def it_warns_naming_the_key():
                _warned_extras.clear()
                caught = await _stream_warnings(
                    _graph(_emitting(_bad_metadata_message()))
                )

                assert [
                    x for x in caught if "metadata must be a mapping" in str(x.message)
                ]

    def when_an_entry_names_a_declared_agui_field():
        """The declared field wins — the entry would rewrite protocol data."""

        def _hijacking_message() -> SystemMessage:
            return SystemMessage(
                content="plain",
                additional_kwargs={"langgraph_events.agui": {"content": "hijacked"}},
            )

        async def it_drops_the_entry_and_keeps_the_rest():
            events = await _emit(
                SystemMessage(
                    content="plain",
                    additional_kwargs={
                        "langgraph_events.agui": {
                            "content": "hijacked",
                            "failure": "kept",
                        }
                    },
                )
            )

            assert not _of_type(events, EventType.RUN_ERROR)
            [sys_msg] = _roled(events, "system")
            assert sys_msg.content == "plain"
            assert sys_msg.model_extra == {"failure": "kept"}

        async def it_warns_naming_the_key():
            _warned_extras.clear()
            caught = await _stream_warnings(_graph(_emitting(_hijacking_message())))

            assert [x for x in caught if "declares content" in str(x.message)]

        async def it_warns_once_for_the_repeated_drop():
            _warned_extras.clear()
            caught = await _stream_warnings(
                _graph(_emitting(_hijacking_message())), runs=2
            )

            assert len([x for x in caught if "declares content" in str(x.message)]) == 1

        async def it_rejects_a_camel_case_alias_of_a_declared_field():
            events = await _emit(
                ToolMessage(
                    content="42",
                    tool_call_id="tc-1",
                    additional_kwargs={
                        "langgraph_events.agui": {"toolCallId": "spoofed"}
                    },
                )
            )

            assert not _of_type(events, EventType.RUN_ERROR)
            [tool_msg] = _roled(events, "tool")
            assert tool_msg.tool_call_id == "tc-1"
            assert tool_msg.model_extra == {}

    def when_an_entry_key_is_not_a_string():
        async def it_drops_the_entry_and_keeps_the_rest():
            events = await _emit(
                SystemMessage(
                    content="plain",
                    additional_kwargs={
                        "langgraph_events.agui": {7: "numeric", "failure": "kept"}
                    },
                )
            )

            assert not _of_type(events, EventType.RUN_ERROR)
            [sys_msg] = _roled(events, "system")
            assert sys_msg.model_extra == {"failure": "kept"}

    def when_the_reserved_key_is_not_a_mapping():
        def _list_valued_message() -> SystemMessage:
            return SystemMessage(
                content="plain",
                additional_kwargs={"langgraph_events.agui": ["not", "a", "mapping"]},
            )

        async def it_drops_the_value():
            events = await _emit(_list_valued_message())

            assert not _of_type(events, EventType.RUN_ERROR)
            [sys_msg] = _roled(events, "system")
            assert sys_msg.content == "plain"
            assert sys_msg.model_extra == {}

        async def it_warns_naming_the_type_it_got():
            _warned_extras.clear()
            caught = await _stream_warnings(_graph(_emitting(_list_valued_message())))

            assert [x for x in caught if "list" in str(x.message)]

    def when_a_bad_reserved_key_is_already_in_the_checkpoint():
        """`build_messages_snapshot` runs on every `connect()`.

        A raise inside it escapes the async generator into the consumer's
        HTTP handler and never becomes a RUN_ERROR. The bad value sits in
        the checkpoint, so the thread would raise forever.
        """

        async def it_still_serves_the_connect_snapshot():
            poisoned = SystemMessage(
                content="plain",
                additional_kwargs={"langgraph_events.agui": ["not", "a", "mapping"]},
            )
            graph = _graph(_emitting(poisoned), checkpointer=MemorySaver())
            await graph.ainvoke(
                UserAsked(question="go"),
                config=_config("t-poisoned"),
            )
            events = await _connect(
                graph, _make_input(thread_id="t-poisoned"), seed_factory=_ask("unused")
            )

            [sys_msg] = _roled(events, "system")
            assert sys_msg.content == "plain"
            assert sys_msg.model_extra == {}


def describe_agui_message_extras_round_trip():
    """A client's extra fields come back out on the next snapshot."""

    def when_an_inbound_message_carries_extra_fields():
        async def it_returns_them_to_the_client_unchanged():

            carried: list[Any] = []

            def seed(inp: RunAgentInput) -> UserAsked:
                carried.extend(agui_messages_to_langchain(inp.messages))
                return UserAsked(question="go")

            @on(UserAsked)
            def replay(event: UserAsked) -> ToolsExecuted:
                return ToolsExecuted(messages=tuple(carried))

            graph = _graph(replay)
            events = await _stream(
                graph,
                _make_input(
                    messages=[
                        AguiToolMessage(
                            id="m-1",
                            role="tool",
                            content="42",
                            tool_call_id="tc-1",
                            latency_ms=12,
                        )
                    ]
                ),
                seed_factory=seed,
            )

            [tool_msg] = _roled(events, "tool")
            assert tool_msg.model_dump()["latency_ms"] == 12


def describe_message_name_forwarding():
    """LangChain `BaseMessage.name` reaches the AG-UI message that declares it."""

    def when_the_langchain_message_has_a_name():
        async def it_forwards_the_name_on_an_assistant_message():
            events = await _emit(AIMessage(content="hi", name="planner"))

            [ai_msg] = _roled(events, "assistant")
            assert ai_msg.name == "planner"

        async def it_forwards_the_name_on_a_user_message():
            events = await _emit(HumanMessage(content="hi", name="alice"))

            [user_msg] = _roled(events, "user")
            assert user_msg.name == "alice"

        async def it_forwards_the_name_on_a_system_message():
            events = await _emit(SystemMessage(content="rules", name="policy"))

            [sys_msg] = _roled(events, "system")
            assert sys_msg.name == "policy"

    def when_the_langchain_message_has_no_name():
        async def it_leaves_the_name_unset():
            graph = _graph(reply_hi)
            events = await _stream(graph)

            [ai_msg] = _roled(events, "assistant")
            assert ai_msg.name is None


def describe_tool_message_status_conversion():
    """LangChain `ToolMessage.status` maps to the AG-UI `error` field."""

    def when_the_status_is_error():
        async def it_sets_the_agui_error_field():
            events = await _emit(
                ToolMessage(
                    content="boom",
                    tool_call_id="tc-1",
                    status="error",
                )
            )

            [tool_msg] = _roled(events, "tool")
            assert tool_msg.error == "boom"
            assert tool_msg.content == "boom"

        def when_the_content_is_empty():
            async def it_still_sets_a_truthy_error():
                events = await _emit(
                    ToolMessage(
                        content="",
                        tool_call_id="tc-1",
                        status="error",
                    )
                )

                [tool_msg] = _roled(events, "tool")
                assert tool_msg.error == "error"
                assert tool_msg.content == ""

        def when_the_content_is_a_block_list():
            async def it_still_sets_a_truthy_error():
                events = await _emit(
                    ToolMessage(
                        content=[{"type": "text", "text": "boom"}],
                        tool_call_id="tc-1",
                        status="error",
                    )
                )

                [tool_msg] = _roled(events, "tool")
                assert tool_msg.error == "error"
                assert tool_msg.content == [TextPart(text="boom")]

    def when_the_status_is_success():
        async def it_leaves_the_agui_error_field_unset():
            events = await _emit(ToolMessage(content="42", tool_call_id="tc-1"))

            [tool_msg] = _roled(events, "tool")
            assert tool_msg.error is None

    def when_the_content_is_a_block_list():
        async def it_sends_the_blocks_as_content_parts():
            events = await _emit(
                ToolMessage(
                    content=[
                        {"type": "text", "text": "42"},
                        {"type": "image", "url": "https://x/y"},
                    ],
                    tool_call_id="tc-1",
                )
            )

            [tool_msg] = _roled(events, "tool")
            assert tool_msg.content == [
                TextPart(text="42"),
                ImagePart(source=UrlSource(value="https://x/y")),
            ]

        def when_a_block_has_no_agui_part():
            async def it_logs_a_warning_naming_the_tool_call(caplog):
                @on(UserAsked)
                def run_tool(event: UserAsked) -> ToolsExecuted:
                    return ToolsExecuted(
                        messages=(
                            ToolMessage(
                                content=[_UNMAPPABLE_BLOCK],
                                tool_call_id="tc-dropped",
                            ),
                        )
                    )

                graph = _graph(run_tool)
                adapter = _adapter(graph)
                await _collect(adapter, _make_input())

                assert any("tc-dropped" in r.message for r in caplog.records)


def describe_user_message_content_conversion():
    """LangChain standard blocks become the AG-UI 1.0 content parts."""

    async def _user_content(content: list[Any]) -> list[Any]:
        events = await _emit(HumanMessage(content=content))
        [user_msg] = _roled(events, "user")
        return user_msg.content

    def when_a_block_is_text():
        async def it_sends_a_text_part():
            content = await _user_content([{"type": "text", "text": "hi", "id": "p1"}])
            assert content == [TextPart(id="p1", text="hi")]

    def when_an_entry_is_a_string():
        async def it_sends_a_text_part():
            assert await _user_content(["hi"]) == [TextPart(text="hi")]

    def when_a_block_is_media():
        @pytest.mark.parametrize(
            ("block_type", "part_type"),
            [
                ("image", ImagePart),
                ("audio", AudioPart),
                ("video", VideoPart),
                ("file", DocumentPart),
            ],
        )
        async def it_sends_the_part_of_the_same_modality(
            block_type: str, part_type: Any
        ):
            content = await _user_content([{"type": block_type, "url": "https://x/y"}])
            assert content == [part_type(source=UrlSource(value="https://x/y"))]

        def with_inline_base64():
            async def it_sends_a_data_source():
                block = {"type": "image", "base64": "AAA=", "mime_type": "image/png"}
                content = await _user_content([block])
                source = DataSource(value="AAA=", mime_type="image/png")
                assert content == [ImagePart(source=source)]

            def when_the_mime_type_is_missing():
                async def it_drops_the_block():
                    block = {"type": "image", "base64": "AAA="}
                    assert await _user_content([block, "kept"]) == [
                        TextPart(text="kept")
                    ]

        def with_a_file_id():
            async def it_sends_a_file_source():
                content = await _user_content([{"type": "file", "file_id": "f-1"}])
                assert content == [DocumentPart(source=FileSource(value="f-1"))]

    def when_a_block_is_in_a_provider_format():
        """LangChain translates the block. Before 1.0 the adapter stored this shape."""

        def with_a_data_url():
            async def it_sends_a_data_source():
                url = "data:image/png;base64,AAA="
                block = {"type": "image_url", "image_url": {"url": url}}
                content = await _user_content([block])
                source = DataSource(value="AAA=", mime_type="image/png")
                assert content == [ImagePart(source=source)]

        def with_a_remote_url():
            async def it_sends_a_url_source():
                block = {"type": "image_url", "image_url": {"url": "https://x/y"}}
                content = await _user_content([block])
                assert content == [ImagePart(source=UrlSource(value="https://x/y"))]

    def when_a_block_is_in_the_langchain_v0_shape():
        async def it_sends_the_part():
            block = {
                "type": "image",
                "source_type": "base64",
                "data": "AAA=",
                "mime_type": "image/png",
            }
            content = await _user_content([block])
            source = DataSource(value="AAA=", mime_type="image/png")
            assert content == [ImagePart(source=source)]

    def when_the_content_came_from_a_client():
        async def it_sends_back_the_same_parts():
            parts = [
                TextPart(id="p1", text="look"),
                ImagePart(source=DataSource(value="AAA=", mime_type="image/png")),
                DocumentPart(source=UrlSource(value="https://x/y", mime_type="a/b")),
                VideoPart(source=UrlSource(value="https://x/v")),
            ]
            [inbound] = agui_messages_to_langchain(
                [AguiUserMessage(id="u1", content=parts)]
            )

            events = await _emit(inbound)

            [user_msg] = _roled(events, "user")
            assert user_msg.content == parts

    def when_a_block_has_no_agui_part():
        async def it_drops_the_block_and_keeps_the_rest():
            events = await _emit(HumanMessage(content=[_UNMAPPABLE_BLOCK, "kept"]))

            assert not _of_type(events, EventType.RUN_ERROR)
            [user_msg] = _roled(events, "user")
            assert user_msg.content == [TextPart(text="kept")]

    def when_a_block_type_is_not_a_string():
        async def it_drops_the_block_and_keeps_the_rest():
            events = await _emit(HumanMessage(content=[{"type": ["x"]}, "kept"]))

            assert not _of_type(events, EventType.RUN_ERROR)
            [user_msg] = _roled(events, "user")
            assert user_msg.content == [TextPart(text="kept")]


def _held_doc(**overrides: Any) -> DocumentPart:
    source = FileSource(value="file-42", provider="host", mime_type="application/pdf")
    return DocumentPart(source=source, **overrides)


def describe_held_parts_round_trip():
    def when_a_user_message_holds_a_part():
        @pytest.mark.parametrize(
            "parts",
            [
                [TextPart(text="read this"), _held_doc(metadata={"title": "Q3"})],
                [_held_doc()],
                [_held_doc(id="d1"), TextPart(text="and"), _held_doc(id="d2")],
                [
                    DocumentPart.model_validate(
                        {
                            "source": {"type": "file", "value": "f", "x": None},
                            "extraField": None,
                        }
                    )
                ],
                [TextPart(text="a"), TextPart(text="b"), _held_doc()],
                [ImagePart(source=UrlSource(value="https://x/y")), _held_doc()],
                [TextPart(id="p1", text="kept"), _held_doc()],
                [TextPart(text=""), _held_doc()],
            ],
        )
        async def it_sends_back_the_same_parts(parts: list[Any]):
            [inbound] = agui_messages_to_langchain(
                [AguiUserMessage(id="u1", content=parts)]
            )

            events = await _emit(inbound)

            [user_msg] = _roled(events, "user")
            assert user_msg.content == parts

    def when_a_tool_message_holds_a_part():
        async def it_sends_back_the_same_parts():
            parts = [TextPart(text="report"), _held_doc()]
            [inbound] = agui_messages_to_langchain(
                [AguiToolMessage(id="t1", content=parts, tool_call_id="tc1")]
            )

            events = await _emit(inbound)

            [tool_msg] = _roled(events, "tool")
            assert tool_msg.content == parts

    def when_a_handler_rewrote_the_content():
        def _message() -> HumanMessage:
            slot = [{"position": 5, "part": _held_doc().model_dump(by_alias=True)}]
            return HumanMessage(
                id="h-short",
                content="new",
                additional_kwargs={AGUI_HELD_PARTS_KEY: slot},
            )

        async def it_puts_the_part_at_the_end_of_the_shorter_content():
            events = await _emit(_message())

            [user_msg] = _roled(events, "user")
            assert user_msg.content == [TextPart(text="new"), _held_doc()]

        async def it_logs_a_warning_naming_the_message(caplog):
            await _emit(_message())

            assert any(
                r.levelname == "WARNING" and "h-short" in r.message
                for r in caplog.records
            )

    def when_a_corrupt_slot_is_already_in_the_checkpoint():
        def when_a_position_exceeds_the_list_size_limit():
            async def it_puts_the_part_at_the_end():
                part = _held_doc().model_dump(by_alias=True)
                slot = [{"position": 10**30, "part": part}]
                message = HumanMessage(
                    content="hi", additional_kwargs={AGUI_HELD_PARTS_KEY: slot}
                )

                events = await _emit(message)

                [user_msg] = _roled(events, "user")
                assert user_msg.content == [TextPart(text="hi"), _held_doc()]

        async def it_still_serves_the_connect_snapshot():
            good = {"position": 1, "part": _held_doc().model_dump(by_alias=True)}
            slot = [{"position": 0, "part": {"type": "document"}}, "junk", good]
            poisoned = HumanMessage(
                content="hi", additional_kwargs={AGUI_HELD_PARTS_KEY: slot}
            )
            graph = _graph(_emitting(poisoned), checkpointer=MemorySaver())
            await graph.ainvoke(UserAsked(question="go"), config=_config("t-held"))

            events = await _connect(
                graph, _make_input(thread_id="t-held"), seed_factory=_ask("unused")
            )

            [user_msg] = _roled(events, "user")
            assert user_msg.content == [TextPart(text="hi"), _held_doc()]

        async def it_logs_a_warning(caplog):
            slot = [{"position": 0, "part": {"type": "document"}}]
            message = HumanMessage(
                id="h-bad", content="hi", additional_kwargs={AGUI_HELD_PARTS_KEY: slot}
            )

            events = await _emit(message)

            [user_msg] = _roled(events, "user")
            assert user_msg.content == "hi"
            assert any(
                r.levelname == "WARNING" and "h-bad" in r.message
                for r in caplog.records
            )

        def when_the_slot_is_not_a_list():
            async def it_sends_the_content_unchanged():
                message = HumanMessage(
                    content="hi", additional_kwargs={AGUI_HELD_PARTS_KEY: {"a": 1}}
                )

                events = await _emit(message)

                assert not _of_type(events, EventType.RUN_ERROR)
                [user_msg] = _roled(events, "user")
                assert user_msg.content == "hi"


def describe_multiple_custom_reducers():
    """StateSnapshot tracks changes across multiple non-message reducers."""

    def when_custom_reducers_change():
        async def it_emits_state_snapshot_for_each_change():
            from langgraph_events._reducer import ScalarReducer

            reducer_a = ScalarReducer[StepA, Any](
                name="counter_a",
                event_type=StepA,
                fn=lambda e: e.value,
            )
            reducer_b = ScalarReducer[StepB, Any](
                name="counter_b",
                event_type=StepB,
                fn=lambda e: e.value,
            )

            @on(StepA)
            def handle_a(event: StepA) -> StepB:
                return StepB(value="from_a")

            graph = _graph(handle_a, reducers=[message_reducer(), reducer_a, reducer_b])
            events = await _stream(graph, seed_factory=lambda inp: StepA(value="first"))

            state_snapshots = _of_type(events, EventType.STATE_SNAPSHOT)
            msg_snapshots = _of_type(events, EventType.MESSAGES_SNAPSHOT)

            # StateSnapshot should appear: initial + when custom reducers change
            assert len(state_snapshots) >= 2
            # Messages reducer never changes (no MessageEvent), so no msg snapshot
            assert len(msg_snapshots) == 0
            # State should contain custom reducer keys, not "messages"
            for snap in state_snapshots:
                assert "messages" not in snap.snapshot
            # Final state snapshot should contain both reducer values
            last_state = state_snapshots[-1].snapshot
            assert "counter_a" in last_state
            assert "counter_b" in last_state
            assert last_state["counter_a"] == "first"
            assert last_state["counter_b"] == "from_a"


# ---------------------------------------------------------------------------
# Tool-call streaming — LLM-initiated outbound path
# ---------------------------------------------------------------------------


def _tool_call_chunk_event(
    run_id: str,
    *chunks: dict[str, Any],
    content: str = "",
) -> dict[str, Any]:
    from langchain_core.messages import AIMessageChunk

    return {
        "event": "on_chat_model_stream",
        "run_id": run_id,
        "data": {
            "chunk": AIMessageChunk(
                content=content,
                tool_call_chunks=[{**c, "type": "tool_call_chunk"} for c in chunks],
            ),
        },
    }


def _client_tools_input(*names: str) -> RunAgentInput:
    return _make_input(
        tools=[Tool(name=n, description=n, parameters={}) for n in names]
    )


def _text(events: list[BaseEvent]) -> str:
    return "".join(e.delta for e in _of_type(events, EventType.TEXT_MESSAGE_CONTENT))


def describe_tool_call_streaming():

    def when_the_client_does_not_list_the_tool():
        async def it_emits_no_tool_call_events_and_streams_the_text(monkeypatch):
            graph = _graph(reply)

            _patch_compiled_astream(
                monkeypatch,
                graph,
                _tool_call_chunk_event(
                    "run-b",
                    {"name": "route", "args": "", "id": "tc-b", "index": 0},
                    content="routing",
                ),
                _tool_call_chunk_event(
                    "run-b",
                    {"name": "", "args": '{"to":"x"}', "id": "", "index": 0},
                ),
                _chat_model_end("run-b", AIMessage(id="msg-b", content="routing")),
            )

            events = await _stream(
                graph, _client_tools_input("search"), seed_factory=_ask("q")
            )

            assert _tool_call_types(events) == []
            assert _text(events) == "routing"

        async def it_logs_the_skipped_tool_once_at_debug(monkeypatch, caplog):
            caplog.set_level(logging.DEBUG, logger="langgraph_events.agui")
            graph = _graph(reply)

            _patch_compiled_astream(
                monkeypatch,
                graph,
                _tool_call_chunk_event(
                    "run-b",
                    {"name": "route", "args": "", "id": "tc-b", "index": 0},
                ),
                _tool_call_chunk_event(
                    "run-b",
                    {"name": "", "args": '{"to":"x"}', "id": "", "index": 0},
                ),
                _chat_model_end("run-b", AIMessage(id="msg-b", content="")),
            )

            await _stream(graph, _client_tools_input("search"), seed_factory=_ask("q"))

            skipped = [r for r in caplog.records if "route" in r.getMessage()]
            assert [r.levelno for r in skipped] == [logging.DEBUG]

    def when_the_client_lists_one_of_two_parallel_tools():
        async def it_emits_only_the_listed_triple(monkeypatch):
            graph = _graph(reply)

            _patch_compiled_astream(
                monkeypatch,
                graph,
                _tool_call_chunk_event(
                    "run-q",
                    {"name": "route", "args": "", "id": "tc-r", "index": 0},
                    {"name": "search", "args": "", "id": "tc-s", "index": 1},
                ),
                _tool_call_chunk_event(
                    "run-q",
                    {"name": "", "args": '{"to":"x"}', "id": "", "index": 0},
                    {"name": "", "args": '{"q":"a"}', "id": "", "index": 1},
                ),
                _chat_model_end("run-q", AIMessage(id="msg-q", content="")),
            )

            events = await _stream(
                graph, _client_tools_input("search"), seed_factory=_ask("q")
            )

            tool_events = [e for e in events if e.type in _TOOL_CALL_TRIPLE]
            assert [(e.type, e.tool_call_id) for e in tool_events] == [
                (EventType.TOOL_CALL_START, "tc-s"),
                (EventType.TOOL_CALL_ARGS, "tc-s"),
                (EventType.TOOL_CALL_END, "tc-s"),
            ]

    def when_the_stream_errors_inside_an_unlisted_call():
        async def it_emits_no_tool_call_end(monkeypatch):
            graph = _graph(reply)

            async def fake_astream(*args, **kwargs):
                del args, kwargs
                yield _tool_call_chunk_event(
                    "run-u",
                    {"name": "route", "args": "", "id": "tc-u", "index": 0},
                )
                raise RuntimeError("LLM failed")

            monkeypatch.setattr(graph.compiled, "astream_events", fake_astream)

            events = await _stream(graph, seed_factory=_ask("q"))

            assert _tool_call_types(events) == []
            assert events[-1].type == EventType.RUN_ERROR

    def when_resuming():
        async def _resume_streaming(monkeypatch, input_data, name):
            graph = _graph(ask_approval, reply, checkpointer=MemorySaver())
            await graph.ainvoke(
                UserAsked(question="go"), config=_config(input_data.thread_id)
            )
            _patch_compiled_astream(
                monkeypatch,
                graph,
                _tool_call_chunk_event(
                    "run-r",
                    {"name": name, "args": "", "id": "tc-r", "index": 0},
                    content="resumed",
                ),
                _tool_call_chunk_event(
                    "run-r",
                    {"name": "", "args": "{}", "id": "", "index": 0},
                ),
                _chat_model_end("run-r", AIMessage(id="msg-r", content="resumed")),
            )
            return await _resume(graph, input_data)

        def when_the_client_does_not_list_the_tool():
            async def it_emits_no_tool_call_events_and_streams_the_text(
                monkeypatch,
            ):
                events = await _resume_streaming(
                    monkeypatch, _client_tools_input(), "route"
                )

                assert _tool_call_types(events) == []
                assert _text(events) == "resumed"

        def when_the_client_lists_the_tool():
            async def it_emits_start_args_end(monkeypatch):
                events = await _resume_streaming(
                    monkeypatch, _client_tools_input("search"), "search"
                )

                assert _tool_call_types(events) == _TOOL_CALL_TRIPLE

    def when_single_tool_call():
        async def it_emits_start_args_end_in_order(monkeypatch):
            graph = _graph(reply)

            _patch_compiled_astream(
                monkeypatch,
                graph,
                _tool_call_chunk_event(
                    "run-a",
                    {"name": "search", "args": "", "id": "tc-1", "index": 0},
                ),
                _tool_call_chunk_event(
                    "run-a",
                    {"name": "", "args": '{"q":"hi"}', "id": "", "index": 0},
                ),
                _chat_model_end("run-a", AIMessage(id="msg-x", content="ok")),
            )

            events = await _stream(
                graph, _client_tools_input("search"), seed_factory=_ask("q")
            )

            tc_types = _tool_call_types(events)
            assert tc_types == _TOOL_CALL_TRIPLE
            start = next(e for e in events if e.type == EventType.TOOL_CALL_START)
            args_ev = next(e for e in events if e.type == EventType.TOOL_CALL_ARGS)
            end = next(e for e in events if e.type == EventType.TOOL_CALL_END)
            assert start.tool_call_id == "tc-1"
            assert start.tool_call_name == "search"
            assert args_ev.tool_call_id == "tc-1"
            assert args_ev.delta == '{"q":"hi"}'
            assert end.tool_call_id == "tc-1"

    def when_parallel_tool_calls():
        async def it_gives_each_index_its_own_triple(monkeypatch):
            graph = _graph(reply)

            _patch_compiled_astream(
                monkeypatch,
                graph,
                _tool_call_chunk_event(
                    "run-p",
                    {"name": "search", "args": "", "id": "tc-1", "index": 0},
                    {"name": "lookup", "args": "", "id": "tc-2", "index": 1},
                ),
                _tool_call_chunk_event(
                    "run-p",
                    {"name": "", "args": '{"q":"a"}', "id": "", "index": 0},
                    {"name": "", "args": '{"k":"b"}', "id": "", "index": 1},
                ),
                _chat_model_end("run-p", AIMessage(id="msg-y", content="ok")),
            )

            events = await _stream(
                graph,
                _client_tools_input("search", "lookup"),
                seed_factory=_ask("q"),
            )

            starts = _of_type(events, EventType.TOOL_CALL_START)
            args_evs = _of_type(events, EventType.TOOL_CALL_ARGS)
            ends = _of_type(events, EventType.TOOL_CALL_END)
            assert {s.tool_call_id for s in starts} == {"tc-1", "tc-2"}
            assert len(args_evs) == 2
            assert {e.tool_call_id for e in ends} == {"tc-1", "tc-2"}

    def when_chunk_carries_text_and_tool_call():
        async def it_emits_text_message_and_uses_its_id_as_parent(monkeypatch):
            graph = _graph(reply)

            _patch_compiled_astream(
                monkeypatch,
                graph,
                _tool_call_chunk_event(
                    "run-m",
                    {"name": "search", "args": "", "id": "tc-9", "index": 0},
                    content="thinking…",
                ),
                _chat_model_end("run-m", AIMessage(id="msg-z", content="thinking…")),
            )

            events = await _stream(
                graph, _client_tools_input("search"), seed_factory=_ask("q")
            )

            text_start = next(
                e for e in events if e.type == EventType.TEXT_MESSAGE_START
            )
            tc_start = next(e for e in events if e.type == EventType.TOOL_CALL_START)
            assert tc_start.parent_message_id == text_start.message_id

    def when_no_text_message_in_stream():
        async def it_emits_none_parent_message_id(monkeypatch):
            graph = _graph(reply)

            _patch_compiled_astream(
                monkeypatch,
                graph,
                _tool_call_chunk_event(
                    "run-n",
                    {"name": "search", "args": "", "id": "tc-n", "index": 0},
                ),
                _chat_model_end("run-n", AIMessage(id="msg-n", content="")),
            )

            events = await _stream(
                graph, _client_tools_input("search"), seed_factory=_ask("q")
            )

            tc_start = next(e for e in events if e.type == EventType.TOOL_CALL_START)
            assert tc_start.parent_message_id is None

    def when_first_chunk_has_no_id():
        async def it_emits_run_error(monkeypatch):
            graph = _graph(reply)

            _patch_compiled_astream(
                monkeypatch,
                graph,
                _tool_call_chunk_event(
                    "run-no-id",
                    {"name": "search", "args": "", "id": "", "index": 0},
                ),
            )

            events = await _stream(graph, seed_factory=_ask("q"))

            run_err = next((e for e in events if e.type == EventType.RUN_ERROR), None)
            assert run_err is not None
            assert "no 'id'" in run_err.message
            # No TOOL_CALL_START should have been emitted
            assert not any(e.type == EventType.TOOL_CALL_START for e in events)

    def when_first_chunk_has_no_name():
        async def it_emits_run_error(monkeypatch):
            graph = _graph(reply)

            _patch_compiled_astream(
                monkeypatch,
                graph,
                _tool_call_chunk_event(
                    "run-no-name",
                    {"name": "", "args": "", "id": "tc-x", "index": 0},
                ),
            )

            events = await _stream(graph, seed_factory=_ask("q"))

            run_err = next((e for e in events if e.type == EventType.RUN_ERROR), None)
            assert run_err is not None
            assert "no 'name'" in run_err.message
            assert not any(e.type == EventType.TOOL_CALL_START for e in events)

    def when_stream_errors_mid_call():
        async def it_drains_tool_call_end_before_run_error(monkeypatch):
            graph = _graph(reply)

            async def fake_astream(*args, **kwargs):
                del args, kwargs
                yield _tool_call_chunk_event(
                    "run-e",
                    {"name": "search", "args": "", "id": "tc-err", "index": 0},
                )
                raise RuntimeError("LLM blew up")

            monkeypatch.setattr(graph.compiled, "astream_events", fake_astream)

            events = await _stream(
                graph, _client_tools_input("search"), seed_factory=_ask("q")
            )

            tc_end = next(
                (e for e in events if e.type == EventType.TOOL_CALL_END), None
            )
            run_err = next((e for e in events if e.type == EventType.RUN_ERROR), None)
            assert tc_end is not None
            assert tc_end.tool_call_id == "tc-err"
            assert run_err is not None
            # End before RunError
            assert events.index(tc_end) < events.index(run_err)


# ---------------------------------------------------------------------------
# FrontendToolCallRequested — handler-initiated outbound path
# ---------------------------------------------------------------------------


class AskConfirm(IntegrationEvent):
    prompt: str = ""


class AskShip(IntegrationEvent):
    release: str = ""


class Shipped(IntegrationEvent):
    release: str = ""
    approved: bool = False

    def agui_dict(self) -> dict[str, Any]:
        return {"release": self.release, "approved": self.approved}


def describe_FrontendToolCallRequested_mapping():

    def when_handler_returns_event():
        async def it_emits_tool_call_triple_and_no_custom_interrupted():
            @on(AskConfirm)
            def request(event: AskConfirm) -> FrontendToolCallRequested:
                return FrontendToolCallRequested(
                    name="confirm",
                    args={"prompt": event.prompt},
                    tool_call_id="tc-c1",
                )

            graph = _graph(request, checkpointer=MemorySaver())
            events = await _stream(
                graph,
                _make_input(thread_id="t-fe-1"),
                seed_factory=lambda inp: AskConfirm(prompt="Ship?"),
            )

            triple = _tool_call_types(events)
            assert triple == _TOOL_CALL_TRIPLE

            start = next(e for e in events if e.type == EventType.TOOL_CALL_START)
            args_ev = next(e for e in events if e.type == EventType.TOOL_CALL_ARGS)
            assert start.tool_call_name == "confirm"
            assert start.tool_call_id == "tc-c1"
            assert json.loads(args_ev.delta) == {"prompt": "Ship?"}

            # No generic CustomEvent("interrupted", …) — the mapper preempted it
            custom_names = [e.name for e in events if e.type == EventType.CUSTOM]
            assert "interrupted" not in custom_names

    def when_args_empty():
        async def it_serializes_empty_object():
            @on(AskConfirm)
            def request(event: AskConfirm) -> FrontendToolCallRequested:
                return FrontendToolCallRequested(name="ping", tool_call_id="tc-ping")

            graph = _graph(request, checkpointer=MemorySaver())
            events = await _stream(
                graph,
                _make_input(thread_id="t-fe-2"),
                seed_factory=lambda inp: AskConfirm(prompt=""),
            )
            args_ev = next(e for e in events if e.type == EventType.TOOL_CALL_ARGS)
            assert args_ev.delta == "{}"

    def when_tool_result_received():
        async def it_continues_graph_after_resume():

            @on(AskShip)
            def request(event: AskShip) -> FrontendToolCallRequested:
                return FrontendToolCallRequested(
                    name="confirm",
                    args={"release": event.release},
                    tool_call_id="tc-ship-1",
                )

            @on(ToolsExecuted)
            def ship(event: ToolsExecuted) -> Shipped:
                approved = False
                for m in event.messages:
                    approved = bool(json.loads(m.content or "{}").get("approved"))
                return Shipped(release="v1", approved=approved)

            graph = _graph(request, ship, checkpointer=MemorySaver())

            def resume_factory(input_data, checkpoint_state=None):
                results = detect_new_tool_results(input_data, checkpoint_state)
                return ToolsExecuted(messages=tuple(results)) if results else None

            adapter = _adapter(
                graph,
                seed_factory=lambda inp: AskShip(release="v1"),
                resume_factory=resume_factory,
            )

            # Step 1 — initial run pauses on FrontendToolCallRequested
            first = await _collect(adapter, _make_input(thread_id="t-roundtrip"))
            assert _tool_call_types(first) == _TOOL_CALL_TRIPLE
            # ship handler has not run yet
            assert not any(
                e.type == EventType.CUSTOM and e.name == "Shipped" for e in first
            )

            # Step 2 — frontend echoes tool message back; graph resumes, ship runs
            second_input = _make_input(
                thread_id="t-roundtrip",
                messages=[
                    AguiToolMessage(
                        id="fe-reply-1",
                        role="tool",
                        content='{"approved": true}',
                        tool_call_id="tc-ship-1",
                    ),
                ],
            )
            second = await _collect(adapter, second_input)

            shipped = _custom(second, "Shipped")
            assert len(shipped) == 1
            assert shipped[0].value == {"release": "v1", "approved": True}
            assert second[-1].type == EventType.RUN_FINISHED

    def when_args_not_json_serializable():
        async def it_surfaces_typeerror_as_run_error():
            from datetime import UTC, datetime

            @on(AskConfirm)
            def request(event: AskConfirm) -> FrontendToolCallRequested:
                return FrontendToolCallRequested(
                    name="confirm",
                    args={"when": datetime(2026, 4, 19, tzinfo=UTC)},
                    tool_call_id="tc-bad-args",
                )

            graph = _graph(request, checkpointer=MemorySaver())
            events = await _stream(
                graph,
                _make_input(thread_id="t-fe-bad-args"),
                seed_factory=lambda inp: AskConfirm(prompt="x"),
            )

            run_err = next((e for e in events if e.type == EventType.RUN_ERROR), None)
            assert run_err is not None
            assert not any(e.type == EventType.TOOL_CALL_ARGS for e in events)


# Regression coverage: the existing `describe_AGUIAdapter.describe_stream
# .it_delivers_tool_calls_via_snapshot` test (above) validates that the
# MessagesSnapshot path still carries AIMessage.tool_calls unchanged when a
# handler emits an AIMessage with tool_calls. Streaming ToolCall* events and
# the post-stream MessagesSnapshot coexist: the frontend reconciles by
# tool_call_id (CopilotKit's useFrontendTool is idempotent), so the SDK does
# not deduplicate between the two paths.


# ---------------------------------------------------------------------------
# Tool-def bridging — build_langchain_tools
# ---------------------------------------------------------------------------


def describe_build_langchain_tools():

    def when_tools_present():
        def it_builds_openai_function_shape():
            from ag_ui.core import Tool

            tools = [
                Tool(
                    name="confirm",
                    description="Ask the user to confirm",
                    parameters={"type": "object", "properties": {}},
                ),
            ]
            out = build_langchain_tools(tools)
            assert out == [
                {
                    "type": "function",
                    "function": {
                        "name": "confirm",
                        "description": "Ask the user to confirm",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ]

    def when_empty_or_none():
        def it_returns_empty_list_for_empty():
            assert build_langchain_tools([]) == []

        def it_returns_empty_list_for_none():
            assert build_langchain_tools(None) == []


# ---------------------------------------------------------------------------
# Inbound routing — detect_new_tool_results
# ---------------------------------------------------------------------------


def describe_detect_new_tool_results():

    def when_fresh_run():
        def it_returns_empty():
            assert detect_new_tool_results(_tool_input(), None) == []

    def when_all_tool_ids_known():
        def it_returns_empty():
            checkpoint = {
                "messages": [
                    ToolMessage(content="42", tool_call_id="tc-1"),
                ],
            }
            assert detect_new_tool_results(_tool_input(), checkpoint) == []

    def when_some_new():
        def it_returns_only_unknown_ids():
            inp = _make_input(
                messages=[
                    _agui_tool_message(content="old", tool_call_id="tc-old"),
                    _agui_tool_message(id="m-2", content="new", tool_call_id="tc-new"),
                ],
            )
            checkpoint = {
                "messages": [ToolMessage(content="old", tool_call_id="tc-old")],
            }
            out = detect_new_tool_results(inp, checkpoint)
            assert len(out) == 1
            assert out[0].tool_call_id == "tc-new"
            assert out[0].content == "new"

    def when_checkpoint_messages_none():
        def it_treats_as_no_history():
            out = detect_new_tool_results(
                _tool_input(content="hello"), {"messages": None}
            )
            assert len(out) == 1
            assert out[0].tool_call_id == "tc-1"

    def when_tool_message_lacks_id():
        def it_raises():
            from types import SimpleNamespace

            # ag_ui's ToolMessage validates tool_call_id at construction,
            # so simulate a non-conformant inbound message via a duck type.
            bad_msg = SimpleNamespace(
                id="m-1", role="tool", content="42", tool_call_id=""
            )
            inp = _make_input(messages=[])
            inp.messages = [bad_msg]  # type: ignore[assignment]

            with pytest.raises(ValueError, match=r"tool_call_id"):
                detect_new_tool_results(inp, {"messages": []})

    def when_tool_message_id_field_absent():
        def it_raises():
            from types import SimpleNamespace

            bad_msg = SimpleNamespace(id="m-1", role="tool", content="42")
            inp = _make_input(messages=[])
            inp.messages = [bad_msg]  # type: ignore[assignment]

            with pytest.raises(ValueError, match=r"tool_call_id"):
                detect_new_tool_results(inp, {"messages": []})

    def when_the_agui_message_reports_an_error():
        def it_marks_the_langchain_message_as_an_error():
            inp = _tool_input(content="boom", error="boom")
            [out] = detect_new_tool_results(inp, {"messages": []})
            assert out.status == "error"

    def when_the_agui_message_reports_no_error():
        def it_marks_the_langchain_message_as_a_success():
            [out] = detect_new_tool_results(_tool_input(), {"messages": []})
            assert out.status == "success"

    def when_the_agui_error_field_is_an_empty_string():
        """A client that initialises `error: ""` reports no failure.

        The outbound mapper never sends an empty `error`, because a client
        writing `if (msg.error)` would read it as a success. Truthiness is
        therefore the one rule that governs the field, in both directions.
        """

        def it_marks_the_langchain_message_as_a_success():
            [out] = detect_new_tool_results(_tool_input(error=""), {"messages": []})
            assert out.status == "success"

    def when_the_agui_message_carries_extra_fields():
        """The same slot `agui_messages_to_langchain` fills on the other path."""

        def it_collects_them_under_the_reserved_additional_kwargs_key():
            inp = _tool_input(latency_ms=12)
            [out] = detect_new_tool_results(inp, {"messages": []})
            assert out.additional_kwargs == {
                "langgraph_events.agui": {"latency_ms": 12}
            }

        def when_the_extra_fields_exceed_the_cap():
            def it_drops_them():
                inp = _tool_input(blob="a" * 9000)
                [out] = detect_new_tool_results(inp, {"messages": []})
                assert out.additional_kwargs == {}

    def when_the_agui_message_carries_no_extra_fields():
        def it_leaves_additional_kwargs_empty():
            [out] = detect_new_tool_results(_tool_input(), {"messages": []})
            assert out.additional_kwargs == {}

    def when_the_agui_message_has_content_parts():
        def it_converts_each_part_to_a_langchain_block():
            image = ImagePart(source=UrlSource(value="https://x/y"))
            inp = _tool_input(content=[TextPart(text="report"), image])
            [out] = detect_new_tool_results(inp, {"messages": []})
            assert out.content == [
                {"type": "text", "text": "report"},
                {"type": "image", "url": "https://x/y"},
            ]

        def when_a_part_has_a_file_source():
            def it_keeps_the_part_off_the_model_input():
                inp = _tool_input(content=[TextPart(text="report"), _held_doc()])
                [out] = detect_new_tool_results(inp, {"messages": []})
                assert out.content == [{"type": "text", "text": "report"}]

            def it_holds_the_part():
                inp = _tool_input(content=[TextPart(text="report"), _held_doc()])
                [out] = detect_new_tool_results(inp, {"messages": []})
                assert held_parts(out) == [_held_doc()]


def describe_frontend_state_mutated_event_class():
    """Shape checks for the new FrontendStateMutated event."""

    def when_instantiated():
        def it_is_an_integration_event():
            from langgraph_events.agui import FrontendStateMutated

            event = FrontendStateMutated(state={"focus": "scene-1"})
            assert isinstance(event, IntegrationEvent)
            assert event.state == {"focus": "scene-1"}

        def it_defaults_to_empty_state():
            from langgraph_events.agui import FrontendStateMutated

            event = FrontendStateMutated()
            assert event.state == {}


def describe_frontend_state_mutated():
    """AG-UI adapter emits FrontendStateMutated before the seed event."""

    def _focus_reducer(transform: Any = None) -> Any:
        """A ``focus`` ScalarReducer fed from ``FrontendStateMutated.state``."""
        from langgraph_events import SKIP, ScalarReducer
        from langgraph_events.agui import FrontendStateMutated

        def read(event: FrontendStateMutated) -> str | SkipType:
            if "focus" not in event.state:
                return SKIP
            value = event.state["focus"]
            return transform(value) if transform else value

        return ScalarReducer[FrontendStateMutated, str](
            name="focus", event_type=FrontendStateMutated, fn=read
        )

    def _focus_recorder(seen: list[str | None]) -> Any:
        """A ``UserAsked`` handler recording the ``focus`` channel it was given."""

        @on(UserAsked)
        def reply_focus(event: UserAsked, focus: str | None = None) -> AgentReplied:
            seen.append(focus)
            return AgentReplied(message=AIMessage(content="ok"))

        return reply_focus

    def _focus_approver(seen: list[str | None]) -> Any:
        """An ``ApprovalGiven`` handler recording the ``focus`` channel."""

        @on(ApprovalGiven)
        def finish_focus(
            event: ApprovalGiven,
            focus: str | None = None,
        ) -> AgentReplied:
            seen.append(focus)
            return AgentReplied(message=AIMessage(content="ok"))

        return finish_focus

    def _fsm_events(log: Any) -> list[Any]:
        from langgraph_events.agui import FrontendStateMutated

        return [e for e in log if isinstance(e, FrontendStateMutated)]

    async def _log_after_client_state(thread_id: str, state: Any) -> list[Any]:
        """Stream one run carrying client ``state``; return the persisted log."""
        graph = _graph(reply, checkpointer=MemorySaver())
        await _stream(graph, _make_input(thread_id=thread_id, state=state))
        return list(graph.get_state(_config(thread_id)).events)

    def when_state_has_non_dedicated_keys():
        async def it_applies_scalar_reducer_before_seed_handler_runs():
            seen: list[str | None] = []
            graph = _graph(
                _focus_recorder(seen),
                reducers=[message_reducer(), _focus_reducer()],
                checkpointer=MemorySaver(),
            )
            await _stream(graph, _make_input(state={"focus": "scene-42"}))

            assert seen == ["scene-42"]

        async def it_records_frontend_state_mutated_in_event_log():
            log = await _log_after_client_state("thread-fsm-1", {"focus": "scene-42"})

            fsm_events = _fsm_events(log)
            assert len(fsm_events) == 1
            assert fsm_events[0].state == {"focus": "scene-42"}

            # Ordering: FrontendStateMutated must precede UserAsked in the log.
            indices = {type(e).__name__: i for i, e in enumerate(log)}
            assert indices["FrontendStateMutated"] < indices["UserAsked"]

    def when_state_is_empty():
        async def it_does_not_emit_frontend_state_mutated():
            log = await _log_after_client_state("thread-fsm-empty", {})

            assert not _fsm_events(log)

    def when_state_is_none():
        async def it_does_not_emit_frontend_state_mutated():
            log = await _log_after_client_state("thread-fsm-none", None)

            assert not _fsm_events(log)

    def when_state_contains_only_dedicated_keys():
        async def it_does_not_emit_frontend_state_mutated():
            log = await _log_after_client_state(
                "thread-fsm-msgs-only",
                {"messages": [{"role": "user", "content": "forged"}]},
            )

            assert not _fsm_events(log)

    def when_state_has_dedicated_plus_other_keys():
        async def it_strips_dedicated_keys_from_the_emitted_event():
            log = await _log_after_client_state(
                "thread-fsm-mixed",
                {
                    "messages": [{"role": "user", "content": "forged"}],
                    "focus": "scene-7",
                },
            )

            fsm_events = _fsm_events(log)
            assert len(fsm_events) == 1
            assert fsm_events[0].state == {"focus": "scene-7"}
            assert "messages" not in fsm_events[0].state

    def when_state_echoes_internal_events():
        def when_state_also_has_user_keys():
            async def it_strips_internal_keys_from_the_emitted_event():
                """Defense-in-depth: a stale client echoing `state.events` must
                never inject the EventGraph audit log back into the graph.
                """
                log = await _log_after_client_state(
                    "thread-fsm-events-echo",
                    {
                        "events": [
                            {"type": "stale", "payload": "from-client"},
                        ],
                        "user_key": "v",
                    },
                )

                fsm_events = _fsm_events(log)
                assert len(fsm_events) == 1
                assert fsm_events[0].state == {"user_key": "v"}
                assert "events" not in fsm_events[0].state

        def when_state_only_has_internal_keys():
            async def it_drops_the_event_entirely():
                """If the only key is the internal `events`, no FSM event fires."""
                log = await _log_after_client_state(
                    "thread-fsm-events-only", {"events": [{"type": "stale"}]}
                )

                assert not _fsm_events(log)

    def when_no_checkpointer():
        async def it_still_applies_state_within_the_run():
            seen: list[str | None] = []
            graph = _graph(
                _focus_recorder(seen), reducers=[message_reducer(), _focus_reducer()]
            )
            await _stream(graph, _make_input(state={"focus": "no-ckpt"}))

            assert seen == ["no-ckpt"]

    def when_reducer_fn_transforms_the_value():
        """The reducer's ``fn`` runs on both the non-resume and resume paths.

        On resume the adapter computes per-reducer contributions from the
        ``FrontendStateMutated`` event and writes them to channels via
        ``apre_seed`` *before* the resume's domain dispatch — preserving
        ``fn`` semantics (transformations, ``SKIP``) symmetrically with the
        non-resume path.
        """

        async def it_applies_the_transformation_on_non_resume():
            seen: list[str | None] = []
            graph = _graph(
                _focus_recorder(seen),
                reducers=[message_reducer(), _focus_reducer(str.upper)],
                checkpointer=MemorySaver(),
            )
            await _stream(graph, _make_input(state={"focus": "scene-lc"}))

            assert seen == ["SCENE-LC"]

        async def it_applies_the_transformation_on_resume():
            seen: list[str | None] = []
            graph = _graph(
                ask_ship,
                _focus_approver(seen),
                reducers=[message_reducer(), _focus_reducer(str.upper)],
                checkpointer=MemorySaver(),
            )

            thread_id = "thread-fsm-fn-resume"
            await graph.ainvoke(
                UserAsked(question="approve?"), config=_config(thread_id)
            )

            await _resume(
                graph, _make_input(thread_id=thread_id, state={"focus": "scene-lc"})
            )

            # Transformed value — fn's `.upper()` ran on resume too.
            assert seen == ["SCENE-LC"]

    def when_handler_subscribes_to_frontend_state_mutated():
        async def it_fires_and_its_output_event_appears_in_the_log():
            from langgraph_events.agui import FrontendStateMutated

            @on(FrontendStateMutated)
            def log_focus(event: FrontendStateMutated) -> FocusLogged | None:
                focus = event.state.get("focus")
                if focus is None:
                    return None
                return FocusLogged(value=focus)

            thread_id = "thread-fsm-handler"
            graph = _graph(log_focus, reply, checkpointer=MemorySaver())
            await _stream(
                graph,
                _make_input(thread_id=thread_id, state={"focus": "handler-case"}),
            )

            log = graph.get_state(_config(thread_id)).events
            focus_events = [e for e in log if isinstance(e, FocusLogged)]
            assert len(focus_events) == 1
            assert focus_events[0].value == "handler-case"

    def when_resuming():
        def with_state_change_from_client():
            async def it_applies_state_before_resume_event_handler_runs():
                seen: list[str | None] = []
                graph = _graph(
                    ask_ship,
                    _focus_approver(seen),
                    reducers=[message_reducer(), _focus_reducer()],
                    checkpointer=MemorySaver(),
                )

                thread_id = "thread-fsm-resume"
                # Drive the graph to an interrupt (bypassing the adapter —
                # mirrors the priming pattern in
                # `it_suppresses_resumed_events`).
                await graph.ainvoke(
                    UserAsked(question="approve?"), config=_config(thread_id)
                )

                # Now resume via the adapter, shipping client state along
                # with the resume input.  The checkpoint's pending
                # interrupt causes the adapter to take the resume branch.
                await _resume(
                    graph,
                    _make_input(thread_id=thread_id, state={"focus": "resume-case"}),
                )

                assert seen == ["resume-case"]

        def with_backend_authoritative_channel():
            async def it_lets_the_resume_domain_event_win():
                """Cadance reproduction (`d1b7d7cf-…`, `560203cc-…`).

                A channel driven by a backend domain event must not be
                overwritten by a stale frontend snapshot key on resume.
                The reducer subscribes to the backend event only — FSM
                dispatch is a no-op for that channel, so the resume's
                domain dispatch wins.
                """
                from langgraph_events import ScalarReducer

                # Backend-authoritative: channel only updates from the
                # domain event, NOT from FrontendStateMutated.
                strategy = ScalarReducer[ApprovalGiven, str](
                    name="walkthrough_strategy",
                    event_type=ApprovalGiven,
                    fn=lambda e: "guided" if e.approved else "skipped",
                )
                # Backend reads strategy after resume.
                seen_strategy: list[str | None] = []

                @on(UserAsked)
                def ask(event: UserAsked) -> ApprovalRequested:
                    return ApprovalRequested(draft="proceed?")

                @on(ApprovalGiven)
                def finish_strategy(
                    event: ApprovalGiven,
                    walkthrough_strategy: str | None = None,
                ) -> AgentReplied:
                    seen_strategy.append(walkthrough_strategy)
                    return AgentReplied(message=AIMessage(content="ok"))

                graph = _graph(
                    ask,
                    finish_strategy,
                    reducers=[message_reducer(), strategy],
                    checkpointer=MemorySaver(),
                )

                thread_id = "thread-backend-authoritative"
                await graph.ainvoke(UserAsked(question="?"), config=_config(thread_id))

                # Stale frontend snapshot tries to inject a NULL strategy.
                # Under the old apre_seed bypass this would clobber the
                # channel; under FSM dispatch the reducer doesn't subscribe
                # to FSM, so it's a no-op and the domain event wins.
                await _resume(
                    graph,
                    _make_input(
                        thread_id=thread_id, state={"walkthrough_strategy": None}
                    ),
                )

                assert seen_strategy == ["guided"]

        def with_accumulator_reducer_subscribed_to_fsm():
            async def it_does_not_double_count_the_contribution():
                """Regression for C1 (PR #56 final review): an
                ``operator.add``-style accumulator reducer wired to
                ``FrontendStateMutated`` must not have its FSM contribution
                applied twice on the resume path — once via the adapter's
                ``apre_seed`` (which writes the channel), then a second time
                via ``_astream_v2``'s seed-merge loop on top of the
                already-written checkpoint state.

                Symptom (pre-fix): the streamed STATE_SNAPSHOT shows the
                FSM contribution doubled (``["X", "X"]``) while the
                persisted checkpoint correctly shows ``["X"]``.
                """
                import operator

                from langgraph_events import Reducer
                from langgraph_events.agui import FrontendStateMutated

                # Append-style reducer: each FSM event contributes
                # [state["focus"]], merged via operator.add on the channel.
                focus_log = Reducer[FrontendStateMutated, Any](
                    name="focus_log",
                    event_type=FrontendStateMutated,
                    fn=lambda e: [e.state["focus"]] if "focus" in e.state else [],
                    reducer=operator.add,
                )

                graph = _graph(
                    ask_ok,
                    finish,
                    reducers=[message_reducer(), focus_log],
                    checkpointer=MemorySaver(),
                )

                thread_id = "thread-fsm-no-double-count"
                config = _config(thread_id)
                await graph.ainvoke(UserAsked(question="?"), config=config)

                events = await _resume(
                    graph, _make_input(thread_id=thread_id, state={"focus": "X"})
                )

                # Persisted checkpoint: single contribution (correct).
                checkpoint_values = (await graph.compiled.aget_state(config)).values
                assert checkpoint_values.get("focus_log") == ["X"]

                # Streamed STATE_SNAPSHOT: must also be single contribution.
                snapshots = _of_type(events, EventType.STATE_SNAPSHOT)
                assert snapshots, "expected at least one STATE_SNAPSHOT"
                last = snapshots[-1].snapshot
                assert last.get("focus_log") == ["X"], (
                    f"expected ['X'], got {last.get('focus_log')!r} — FSM "
                    "contribution was double-counted in the streamed snapshot"
                )

            async def it_layers_one_new_entry_onto_existing_accumulator_state():
                """Stronger C1 regression: when the channel already holds
                accumulated values from a prior run, the resume's FSM
                contribution must add exactly one new entry, not two."""
                import operator

                from langgraph_events import Reducer
                from langgraph_events.agui import FrontendStateMutated

                # Reducer accumulates from BOTH a domain event (priming) and
                # FSM (resume payload), so we can prime with real prior
                # state then layer the FSM contribution on top.  FocusEcho
                # is defined at module level so handler annotations resolve.
                focus_log = Reducer[FocusEcho | FrontendStateMutated, Any](
                    name="focus_log",
                    event_type=(FocusEcho, FrontendStateMutated),
                    fn=lambda e: (
                        [e.value]
                        if isinstance(e, FocusEcho)
                        else ([e.state["focus"]] if "focus" in e.state else [])
                    ),
                    reducer=operator.add,
                )

                @on(FocusEcho)
                def prime(event: FocusEcho) -> ApprovalRequested | None:
                    if event.value != "b":
                        return None
                    return ApprovalRequested(draft="ok?")

                graph = _graph(
                    prime,
                    finish,
                    reducers=[message_reducer(), focus_log],
                    checkpointer=MemorySaver(),
                )

                thread_id = "thread-fsm-layered"
                config = _config(thread_id)
                # Prime the channel: two prior FocusEcho events accumulate
                # ["a", "b"] before the interrupt.
                await graph.ainvoke(
                    [FocusEcho(value="a"), FocusEcho(value="b")], config=config
                )
                checkpoint_before = (await graph.compiled.aget_state(config)).values
                assert checkpoint_before.get("focus_log") == ["a", "b"]

                events = await _resume(
                    graph,
                    _make_input(thread_id=thread_id, state={"focus": "X"}),
                    seed_factory=lambda inp: FocusEcho(value="unused"),
                )

                # Persisted checkpoint: exactly one new entry layered on top.
                checkpoint_after = (await graph.compiled.aget_state(config)).values
                assert checkpoint_after.get("focus_log") == ["a", "b", "X"]

                # Streamed STATE_SNAPSHOT: same — no double-count regression.
                snapshots = _of_type(events, EventType.STATE_SNAPSHOT)
                assert snapshots, "expected at least one STATE_SNAPSHOT"
                last = snapshots[-1].snapshot
                assert last.get("focus_log") == ["a", "b", "X"], (
                    f"expected ['a', 'b', 'X'], got {last.get('focus_log')!r}"
                    " — FSM contribution was double-counted on top of "
                    "pre-existing accumulator state"
                )

        def with_state_yielded_in_output_stream():
            async def it_emits_a_frontend_state_mutated_event_on_resume():
                """FSM appears in the audit log on the resume path,
                exactly like the non-resume path."""
                graph = _graph(ask_ok, finish, checkpointer=MemorySaver())

                thread_id = "thread-fsm-resume-audit"
                config = _config(thread_id)
                await graph.ainvoke(UserAsked(question="?"), config=config)

                await _resume(
                    graph,
                    _make_input(thread_id=thread_id, state={"focus": "resume-audit"}),
                )

                fsm_events = _fsm_events(graph.get_state(config).events)
                assert len(fsm_events) == 1
                assert fsm_events[0].state == {"focus": "resume-audit"}

        def with_dispatch_ordering():
            async def it_records_fsm_before_the_resume_domain_event():
                """Plan acceptance criterion 4(a): FSM lands in the audit log
                before the resume's domain event, so reducers/observers see
                client-state contributions first and the resume handler's
                output reduces on top."""
                from langgraph_events.agui import FrontendStateMutated

                graph = _graph(ask_ok, finish, checkpointer=MemorySaver())

                thread_id = "thread-fsm-resume-order"
                config = _config(thread_id)
                await graph.ainvoke(UserAsked(question="?"), config=config)

                await _resume(
                    graph,
                    _make_input(thread_id=thread_id, state={"focus": "ordering"}),
                )

                log = list(graph.get_state(config).events)
                idx_fsm = next(
                    i for i, e in enumerate(log) if isinstance(e, FrontendStateMutated)
                )
                idx_resume_event = next(
                    i for i, e in enumerate(log) if isinstance(e, ApprovalGiven)
                )
                assert idx_fsm < idx_resume_event, (
                    f"FSM must precede the resume domain event "
                    f"(idx_fsm={idx_fsm}, idx_resume={idx_resume_event})"
                )

    def when_mapping_to_agui_output():
        async def it_does_not_warn_about_missing_agui_dict():
            from langgraph_events.agui import FrontendStateMutated
            from langgraph_events.agui._mappers import _warned_classes

            # Ensure the warning can fire for this class in this test run.
            _warned_classes.discard(FrontendStateMutated)

            graph = _graph(reply, checkpointer=MemorySaver())
            adapter = _adapter(graph)

            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                events = await _collect(
                    adapter,
                    _make_input(state={"focus": "wire-check"}),
                )

            # No missing-agui_dict warning for FrontendStateMutated.
            assert not any("FrontendStateMutated" in str(w.message) for w in captured)
            # And no CustomEvent echoing the event to the client.
            custom_names = [e.name for e in events if isinstance(e, CustomEvent)]
            assert "FrontendStateMutated" not in custom_names


def describe_InterruptedMapper():
    def when_event_subclasses_InterruptedWithPayload():
        def it_emits_a_CustomEvent_using_interrupt_payload():
            from langgraph_events.agui._mappers import InterruptedMapper

            event = ReviewWithPayload(draft="hello")
            ctx = MapperContext(
                run_id="r-1",
                thread_id="t-1",
                input_data=_make_input(),
            )

            result = InterruptedMapper().map(event, ctx)

            assert result is not None
            assert len(result) == 1
            emitted = result[0]
            assert isinstance(emitted, CustomEvent)
            assert emitted.type == EventType.CUSTOM
            assert emitted.name == "interrupted"
            assert emitted.value == {"kind": "review", "draft": "hello"}

    def when_event_implements_AGUISerializable_but_not_InterruptedWithPayload():
        def it_falls_through_to_agui_dict():
            from langgraph_events.agui._mappers import InterruptedMapper

            event = ApprovalRequested(draft="legacy-shape")
            ctx = MapperContext(run_id="r-2", thread_id="t-2", input_data=_make_input())

            result = InterruptedMapper().map(event, ctx)

            assert result is not None
            assert len(result) == 1
            emitted = result[0]
            assert isinstance(emitted, CustomEvent)
            assert emitted.name == "interrupted"
            # ApprovalRequested.agui_dict returns {"draft": ...}; this path
            # must keep working for callers that haven't migrated to
            # InterruptedWithPayload.
            assert emitted.value == {"draft": "legacy-shape"}

    def when_event_is_a_bare_Interrupted_subclass():
        def without_agui_dict_implementation():
            def it_warns_and_returns_empty():
                from langgraph_events.agui._mappers import (
                    InterruptedMapper,
                    _warned_classes,
                )

                class Bare(Interrupted):
                    draft: str = ""

                _warned_classes.discard(Bare)
                event = Bare(draft="x")
                ctx = MapperContext(
                    run_id="r-3", thread_id="t-3", input_data=_make_input()
                )

                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    result = InterruptedMapper().map(event, ctx)

                assert result == []
                assert any(
                    "Bare" in str(w.message) and "agui_dict" in str(w.message)
                    for w in caught
                )


def describe_FrontendToolCallRequested():
    def when_only_name_provided():
        def it_is_an_interrupted_subclass():
            e = FrontendToolCallRequested(name="confirm")
            assert isinstance(e, Interrupted)
            assert isinstance(e, Event)

        def it_defaults_args_to_empty_dict():
            e = FrontendToolCallRequested(name="confirm")
            assert e.args == {}

        def it_auto_generates_tool_call_id():
            a = FrontendToolCallRequested(name="confirm")
            b = FrontendToolCallRequested(name="confirm")
            assert a.tool_call_id
            assert b.tool_call_id
            assert a.tool_call_id != b.tool_call_id

    def when_explicit_fields():
        def it_preserves_all_fields():
            e = FrontendToolCallRequested(
                name="run_scenario",
                args={"scenario_id": "s-1"},
                tool_call_id="tc-fixed",
            )
            assert e.name == "run_scenario"
            assert e.args == {"scenario_id": "s-1"}
            assert e.tool_call_id == "tc-fixed"

    def when_agui_dict_called():
        def it_returns_name_args_and_id():
            e = FrontendToolCallRequested(
                name="confirm",
                args={"message": "Ship?"},
                tool_call_id="tc-1",
            )
            d = e.agui_dict()
            assert d == {
                "name": "confirm",
                "args": {"message": "Ship?"},
                "tool_call_id": "tc-1",
            }

    def when_name_is_empty():
        def it_raises_on_construction():
            with pytest.raises(ValueError, match=r"non-empty tool name"):
                FrontendToolCallRequested(name="")

    def when_name_is_whitespace():
        def it_raises_on_construction():
            with pytest.raises(ValueError, match=r"non-empty tool name"):
                FrontendToolCallRequested(name="   ")

    def when_no_args():
        def it_raises_missing_name():
            with pytest.raises(TypeError, match=r"missing.*name"):
                FrontendToolCallRequested()  # type: ignore[call-arg]


def describe_InterruptedWithPayload():
    def when_subclassed():
        def with_a_typed_payload():
            def it_returns_the_payload_from_interrupt_payload():
                class ReviewPayload(dict):
                    pass

                class ReviewInterrupted(InterruptedWithPayload[ReviewPayload]):
                    draft: str
                    revision: int

                    def interrupt_payload(self) -> ReviewPayload:
                        return ReviewPayload(
                            kind="review",
                            draft=self.draft,
                            revision=self.revision,
                        )

                event = ReviewInterrupted(draft="hello", revision=2)
                assert event.interrupt_payload() == {
                    "kind": "review",
                    "draft": "hello",
                    "revision": 2,
                }

            def it_remains_substitutable_for_Interrupted():
                class P(dict):
                    pass

                class MyInterrupt(InterruptedWithPayload[P]):
                    value: str

                    def interrupt_payload(self) -> P:
                        return P(value=self.value)

                assert issubclass(MyInterrupt, Interrupted)
                assert isinstance(MyInterrupt(value="x"), Interrupted)

        def without_overriding_interrupt_payload():
            def it_raises_NotImplementedError_naming_the_method():
                class P(dict):
                    pass

                class Forgotten(InterruptedWithPayload[P]):
                    pass

                with pytest.raises(NotImplementedError, match="interrupt_payload"):
                    Forgotten().interrupt_payload()


def describe_FrontendToolCallRequested_deprecated_top_level_alias():
    def when_imported_from_top_level_langgraph_events():
        def it_resolves_to_the_agui_class_and_warns():
            import langgraph_events
            from langgraph_events.agui import FrontendToolCallRequested as Canonical

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                shim_cls = langgraph_events.FrontendToolCallRequested

            assert shim_cls is Canonical
            depr = [w for w in caught if issubclass(w.category, DeprecationWarning)]
            assert depr, (
                "expected DeprecationWarning when accessing the top-level "
                "FrontendToolCallRequested alias"
            )
            assert any("langgraph_events.agui" in str(w.message) for w in depr), (
                "deprecation message should point users at the new import path"
            )

        def it_appears_neither_in___all___nor_at_module_attribute_dir():
            # The deprecated alias is reachable via attribute access for back
            # compat, but tooling (autoimport, * imports) should not surface it.
            import langgraph_events

            assert "FrontendToolCallRequested" not in langgraph_events.__all__


# ---------------------------------------------------------------------------
# Derived values in the AG-UI state
# ---------------------------------------------------------------------------


class ParcelPlaced(IntegrationEvent):
    pass


class ParcelAsked(IntegrationEvent):
    pass


_parcel_placed = ScalarReducer[ParcelPlaced, bool](
    name="placed", event_type=ParcelPlaced, fn=lambda e: True
)


def _parcel_stage_of(placed: bool | None) -> str:
    return "placed" if placed else "new"


_parcel_stage = Derived(name="stage", fn=_parcel_stage_of)


@on(ParcelAsked)
def _place_parcel(event: ParcelAsked) -> ParcelPlaced:
    return ParcelPlaced()


def _parcel_graph() -> EventGraph:
    return EventGraph(
        [_place_parcel],
        reducers=[message_reducer(), _parcel_placed, _parcel_stage],
        checkpointer=MemorySaver(),
    )


def _parcel_adapter(graph: EventGraph, **kwargs: Any) -> AGUIAdapter:
    return AGUIAdapter(graph, seed_factory=lambda inp: ParcelAsked(), **kwargs)


def _state_snapshots(events: list[BaseEvent]) -> list[dict[str, Any]]:
    return [e.snapshot for e in events if e.type == EventType.STATE_SNAPSHOT]


def describe_AGUIAdapter_derived_values():
    def when_include_reducers_names_a_derived():
        async def it_includes_the_derived_in_the_stream():
            adapter = _parcel_adapter(_parcel_graph(), include_reducers=["stage"])

            events = await _collect(adapter, _make_input(thread_id="d-1"))

            assert _state_snapshots(events)[-1] == {"stage": "placed"}

        async def it_includes_the_derived_in_the_snapshot_of_a_checkpoint():
            adapter = _parcel_adapter(_parcel_graph(), include_reducers=["stage"])
            await _collect(adapter, _make_input(thread_id="d-2"))

            events = [e async for e in adapter.snapshot(_make_input(thread_id="d-2"))]

            assert _state_snapshots(events) == [{"stage": "placed"}]

    def when_include_reducers_is_the_default():
        async def it_includes_each_reducer_and_each_derived_in_the_stream():
            adapter = _parcel_adapter(_parcel_graph())

            events = await _collect(adapter, _make_input(thread_id="d-3"))

            assert _state_snapshots(events)[-1] == {"placed": True, "stage": "placed"}

    def when_the_thread_has_no_checkpoint():
        async def it_computes_the_derived_from_the_empty_defaults():
            adapter = _parcel_adapter(_parcel_graph(), include_reducers=["stage"])

            events = [e async for e in adapter.snapshot(_make_input(thread_id="d-4"))]

            assert _state_snapshots(events) == [{"stage": "new"}]

        async def it_shows_the_empty_default_of_each_stored_reducer():
            adapter = _parcel_adapter(_parcel_graph())

            events = [e async for e in adapter.connect(_make_input(thread_id="d-5"))]

            assert _state_snapshots(events) == [{"placed": None, "stage": "new"}]

    def when_the_client_state_holds_a_derived():
        async def it_drops_the_derived_from_frontend_state_mutated():
            seen: list[dict[str, Any]] = []

            @on(FrontendStateMutated)
            def keep(event: FrontendStateMutated) -> None:
                seen.append(dict(event.state))

            graph = EventGraph(
                [keep], reducers=[message_reducer(), _parcel_placed, _parcel_stage]
            )
            adapter = _parcel_adapter(graph)

            await _collect(adapter, _make_input(state={"stage": "x", "placed": 1}))

            assert seen == [{"placed": 1}]


def _count_events(log: EventLog) -> int:
    return len(log)


_parcel_seen = Derived(name="seen", fn=_count_events)


def _seen_graph() -> EventGraph:
    return EventGraph(
        [_place_parcel],
        reducers=[message_reducer(), _parcel_seen],
        checkpointer=MemorySaver(),
    )


def describe_AGUIAdapter_derived_value_that_reads_the_log():
    def when_the_thread_has_no_checkpoint():
        async def it_computes_the_value_from_an_empty_log():
            adapter = _parcel_adapter(_seen_graph(), include_reducers=["seen"])

            events = [e async for e in adapter.snapshot(_make_input(thread_id="l-1"))]

            assert _state_snapshots(events) == [{"seen": 0}]

    def when_the_thread_has_a_checkpoint():
        async def it_computes_the_value_from_the_checkpointed_log():
            graph = _seen_graph()
            adapter = _parcel_adapter(graph, include_reducers=["seen"])
            await _collect(adapter, _make_input(thread_id="l-2"))
            stored = await graph.compiled.aget_state(_config("l-2"))

            events = [e async for e in adapter.snapshot(_make_input(thread_id="l-2"))]

            assert _state_snapshots(events) == [{"seen": len(stored.values["events"])}]

        async def it_shows_the_same_value_in_the_stream_and_the_snapshot():
            adapter = _parcel_adapter(_seen_graph(), include_reducers=["seen"])
            streamed = await _collect(adapter, _make_input(thread_id="l-3"))

            events = [e async for e in adapter.snapshot(_make_input(thread_id="l-3"))]

            assert _state_snapshots(events) == [_state_snapshots(streamed)[-1]]


def _approve_from_resume(input_data: RunAgentInput) -> ApprovalGiven | None:
    """Resume factory that reads the answer through ``extract_resume_input``."""
    answer = extract_resume_input(input_data)
    if answer is None:
        return None
    return ApprovalGiven(approved=answer["approved"])


def _resolved(interrupt_id: str, payload: Any) -> ResumeEntry:
    return ResumeEntry(interrupt_id=interrupt_id, status="resolved", payload=payload)


async def _open_interrupt_ids(graph: Any, thread_id: str) -> list[str]:
    """The LangGraph ids of the interrupts that the thread holds open."""
    snapshot = await graph.compiled.aget_state(_config(thread_id))
    return [i.id for i in snapshot.interrupts]


async def _open_ids_by_draft(graph: Any, thread_id: str) -> dict[str, str]:
    """The open interrupt ids of the thread, keyed by the draft of the question."""
    snapshot = await graph.compiled.aget_state(_config(thread_id))
    return {i.value.draft: i.id for i in snapshot.interrupts}


def _interrupt_outcome(*interrupt_ids: str) -> RunFinishedInterruptOutcome:
    """The outcome of a run paused on ``ask_approval`` once per id."""
    return RunFinishedInterruptOutcome(
        interrupts=[
            AguiInterrupt(
                id=interrupt_id,
                reason="ApprovalRequested",
                metadata={"payload": {"draft": "needs approval"}},
            )
            for interrupt_id in interrupt_ids
        ]
    )


def describe_run_finished_outcome():
    def when_the_run_pauses_on_an_interrupt():
        async def it_names_the_question_in_the_interrupt_outcome():
            graph = _graph(ask_approval, approve, checkpointer=MemorySaver())

            events = await _stream(graph, _make_input(thread_id="o-pause"))

            assert events[-1] == RunFinishedEvent(
                thread_id="o-pause",
                run_id="run-1",
                outcome=_interrupt_outcome(
                    *await _open_interrupt_ids(graph, "o-pause")
                ),
            )

        async def it_keeps_the_interrupted_custom_event():
            graph = _graph(ask_approval, approve, checkpointer=MemorySaver())

            events = await _stream(graph, _make_input(thread_id="o-custom"))

            assert [e.value for e in _custom(events, "interrupted")] == [
                {"draft": "needs approval"}
            ]

        def when_the_interrupt_has_no_agui_mapping():
            async def it_omits_the_payload():
                graph = _graph(ask_plain_interrupt, checkpointer=MemorySaver())

                events = await _stream(
                    graph, _make_input(thread_id="o-plain"), on_unmapped="ignore"
                )

                assert events[-1].outcome == RunFinishedInterruptOutcome(
                    interrupts=[
                        AguiInterrupt(
                            id=(await _open_interrupt_ids(graph, "o-plain"))[0],
                            reason="PlainInterrupt",
                        )
                    ]
                )

        def when_the_interrupt_requests_a_frontend_tool_call():
            async def it_reports_no_outcome():
                @on(AskConfirm)
                def request(event: AskConfirm) -> FrontendToolCallRequested:
                    return FrontendToolCallRequested(
                        name="confirm", args={}, tool_call_id="tc-o-1"
                    )

                graph = _graph(request, checkpointer=MemorySaver())

                events = await _stream(
                    graph,
                    _make_input(thread_id="o-tool"),
                    seed_factory=lambda inp: AskConfirm(prompt="Ship v1?"),
                )

                assert events[-1] == RunFinishedEvent(
                    thread_id="o-tool", run_id="run-1"
                )

        def when_the_next_run_answers_it_in_the_resume_list():
            async def it_runs_the_answer_handler():
                graph = await _paused("o-answer")
                (interrupt_id,) = await _open_interrupt_ids(graph, "o-answer")

                events = await _stream(
                    graph,
                    _make_input(
                        thread_id="o-answer",
                        resume=[_resolved(interrupt_id, {"approved": True})],
                    ),
                )

                assert _roled(events, "assistant")[-1].content == "Approved!"
                assert events[-1] == RunFinishedEvent(
                    thread_id="o-answer", run_id="run-1"
                )

        def when_the_resume_list_names_an_interrupt_that_is_not_open():
            async def it_keeps_the_question_open(caplog):
                graph = await _paused("o-unknown")
                interrupt_ids = await _open_interrupt_ids(graph, "o-unknown")

                with caplog.at_level(logging.WARNING, "langgraph_events"):
                    events = await _stream(
                        graph,
                        _make_input(
                            thread_id="o-unknown",
                            resume=[_resolved("not-open", {"approved": True})],
                        ),
                    )

                assert events[-1] == RunFinishedEvent(
                    thread_id="o-unknown",
                    run_id="run-1",
                    outcome=_interrupt_outcome(*interrupt_ids),
                )
                assert _roled(events, "assistant") == []
                assert [r.getMessage() for r in caplog.records] == [
                    "Dropping AG-UI resume entries that name no open interrupt: 1."
                ]

        def when_one_handler_pauses_twice_in_one_step():
            def when_the_first_answer_is_sent_again():
                async def _resend_first_answer(
                    thread_id: str,
                ) -> tuple[EventGraph, str, list[BaseEvent]]:
                    """Answer the first question, then send that answer again.

                    Returns the graph, the id of the second question and the
                    events of the repeated run.
                    """
                    graph = _graph(ask_twice_for_answers, checkpointer=MemorySaver())
                    await graph.ainvoke(
                        UserAsked(question="go"), config=_config(thread_id)
                    )
                    (first_id,) = await _open_interrupt_ids(graph, thread_id)
                    answer = _make_input(
                        thread_id=thread_id,
                        resume=[_resolved(first_id, {"approved": True})],
                    )
                    await _stream(graph, answer)
                    (second_id,) = await _open_interrupt_ids(graph, thread_id)
                    return graph, second_id, await _stream(graph, answer)

                def when_langgraph_is_older_than_1_2_20():
                    @pytest.mark.skipif(
                        EACH_INTERRUPT_HAS_ITS_OWN_ID,
                        reason="LangGraph 1.2.20 gives each interrupt its own id",
                    )
                    async def it_gives_the_first_answer_to_the_second_question():
                        _, _, events = await _resend_first_answer("o-resend-old")

                        assert events[-1] == RunFinishedEvent(
                            thread_id="o-resend-old", run_id="run-1"
                        )
                        assert (
                            _roled(events, "assistant")[-1].content
                            == "first=True,second=True"
                        )

                def when_langgraph_is_1_2_20_or_newer():
                    @pytest.mark.skipif(
                        not EACH_INTERRUPT_HAS_ITS_OWN_ID,
                        reason="LangGraph before 1.2.20 repeats the id of the step",
                    )
                    async def it_drops_the_answer_and_keeps_the_second_question(
                        caplog,
                    ):
                        with caplog.at_level(logging.WARNING, "langgraph_events"):
                            graph, second_id, events = await _resend_first_answer(
                                "o-resend-new"
                            )

                        assert events[-1].outcome == RunFinishedInterruptOutcome(
                            interrupts=[
                                AguiInterrupt(
                                    id=second_id,
                                    reason="ApprovalRequested",
                                    metadata={"payload": {"draft": "second"}},
                                )
                            ]
                        )
                        assert _roled(events, "assistant") == []
                        assert await _open_interrupt_ids(graph, "o-resend-new") == [
                            second_id
                        ]
                        assert _adapter_warnings(caplog) == [
                            "Dropping AG-UI resume entries that name no open "
                            "interrupt: 1."
                        ]

        def when_the_resume_list_cancels_the_interrupt():
            async def it_dispatches_the_dismissal_of_the_question():
                dismissed: list[str] = []

                @on(Dismissed, interrupted=ApprovalRequested)
                def note(event: Dismissed, interrupted: ApprovalRequested) -> None:
                    dismissed.append(interrupted.draft)

                graph = _graph(ask_approval, note, checkpointer=MemorySaver())
                await graph.ainvoke(
                    UserAsked(question="go"), config=_config("o-cancel")
                )
                (interrupt_id,) = await _open_interrupt_ids(graph, "o-cancel")

                events = await _stream(
                    graph,
                    _make_input(
                        thread_id="o-cancel",
                        resume=[
                            ResumeEntry(interrupt_id=interrupt_id, status="cancelled")
                        ],
                    ),
                )

                assert dismissed == ["needs approval"]
                assert events[-1] == RunFinishedEvent(
                    thread_id="o-cancel", run_id="run-1"
                )

        def when_the_resume_list_names_one_interrupt_two_times():
            async def it_refuses_the_run_and_keeps_the_question():
                graph = await _paused("o-twice")
                (interrupt_id,) = await _open_interrupt_ids(graph, "o-twice")

                events = await _stream(
                    graph,
                    _make_input(
                        thread_id="o-twice",
                        resume=[
                            _resolved(interrupt_id, {"approved": True}),
                            _resolved(interrupt_id, {"approved": False}),
                        ],
                    ),
                )

                assert _types(events) == [EventType.RUN_STARTED, EventType.RUN_ERROR]
                assert events[-1].code == "duplicate_resume_entry"
                assert await _open_interrupt_ids(graph, "o-twice") == [interrupt_id]

        def when_the_question_cannot_read_an_answer():
            async def it_refuses_the_run_and_keeps_the_question():
                graph = _graph(ask_plain_interrupt, checkpointer=MemorySaver())
                await graph.ainvoke(
                    UserAsked(question="go"), config=_config("o-plain-answer")
                )
                (interrupt_id,) = await _open_interrupt_ids(graph, "o-plain-answer")

                events = await _stream(
                    graph,
                    _make_input(
                        thread_id="o-plain-answer",
                        resume=[_resolved(interrupt_id, {"approved": True})],
                    ),
                    on_unmapped="ignore",
                )

                assert _types(events) == [EventType.RUN_STARTED, EventType.RUN_ERROR]
                assert events[-1].code == "unanswerable_interrupt"
                assert await _open_interrupt_ids(graph, "o-plain-answer") == [
                    interrupt_id
                ]

        def when_the_next_run_does_not_answer_it():
            async def it_sends_the_interrupt_outcome_again():
                graph = await _paused("o-uncovered")
                interrupt_ids = await _open_interrupt_ids(graph, "o-uncovered")

                events = await _stream(
                    graph,
                    _make_input(thread_id="o-uncovered"),
                    resume_factory=_approve_from_resume,
                )

                assert events[-1] == RunFinishedEvent(
                    thread_id="o-uncovered",
                    run_id="run-1",
                    outcome=_interrupt_outcome(*interrupt_ids),
                )
                assert _roled(events, "assistant") == []

        def when_a_client_connects():
            async def it_sends_the_interrupt_outcome():
                graph = await _paused("o-connect")
                interrupt_ids = await _open_interrupt_ids(graph, "o-connect")

                events = await _connect(graph, _make_input(thread_id="o-connect"))

                assert events[-1] == RunFinishedEvent(
                    thread_id="o-connect",
                    run_id="run-1",
                    outcome=_interrupt_outcome(*interrupt_ids),
                )

        def when_a_client_reads_a_snapshot():
            async def it_reports_no_outcome():
                graph = await _paused("o-snapshot")
                adapter = _adapter(graph)

                events = [
                    e
                    async for e in adapter.snapshot(_make_input(thread_id="o-snapshot"))
                ]

                assert events[-1] == RunFinishedEvent(
                    thread_id="o-snapshot", run_id="run-1"
                )

    def when_the_run_pauses_on_two_interrupts():
        def when_the_resume_list_answers_both():
            async def it_dispatches_both_answers():
                answered: list[tuple[str, bool]] = []

                @on(ApprovalGiven)
                def record(event: ApprovalGiven) -> None:
                    answered.append((event.draft, event.approved))

                graph = _graph(
                    ask_approval, ask_draft, record, checkpointer=MemorySaver()
                )
                await graph.ainvoke(UserAsked(question="go"), config=_config("o-both"))
                ids = await _open_ids_by_draft(graph, "o-both")

                events = await _stream(
                    graph,
                    _make_input(
                        thread_id="o-both",
                        resume=[
                            _resolved(ids["needs approval"], {"approved": True}),
                            _resolved(ids["draft"], {"approved": False}),
                        ],
                    ),
                )

                assert sorted(answered) == [
                    ("draft", False),
                    ("needs approval", True),
                ]
                assert events[-1] == RunFinishedEvent(
                    thread_id="o-both", run_id="run-1"
                )

        def when_the_resume_list_answers_one():
            async def it_sends_the_interrupt_outcome_for_the_other():
                graph = _graph(ask_approval, ask_draft, checkpointer=MemorySaver())
                await graph.ainvoke(UserAsked(question="go"), config=_config("o-part"))
                ids = await _open_ids_by_draft(graph, "o-part")

                events = await _stream(
                    graph,
                    _make_input(
                        thread_id="o-part",
                        resume=[_resolved(ids["needs approval"], {"approved": True})],
                    ),
                )

                assert events[-1].outcome == RunFinishedInterruptOutcome(
                    interrupts=[
                        AguiInterrupt(
                            id=ids["draft"],
                            reason="ApprovalRequested",
                            metadata={"payload": {"draft": "draft"}},
                        )
                    ]
                )

            def when_the_next_run_answers_the_other():
                async def it_dispatches_both_answers():
                    answered: list[tuple[str, bool]] = []

                    @on(ApprovalGiven)
                    def record(event: ApprovalGiven) -> None:
                        answered.append((event.draft, event.approved))

                    graph = _graph(
                        ask_approval, ask_draft, record, checkpointer=MemorySaver()
                    )
                    config = _config("o-part-next")
                    await graph.ainvoke(UserAsked(question="go"), config=config)
                    ids = await _open_ids_by_draft(graph, "o-part-next")
                    for draft, approved in (("needs approval", True), ("draft", False)):
                        events = await _stream(
                            graph,
                            _make_input(
                                thread_id="o-part-next",
                                resume=[_resolved(ids[draft], {"approved": approved})],
                            ),
                        )

                    assert sorted(answered) == [
                        ("draft", False),
                        ("needs approval", True),
                    ]
                    assert events[-1] == RunFinishedEvent(
                        thread_id="o-part-next", run_id="run-1"
                    )


@on(UserAsked)
def ask_tool(event: UserAsked) -> FrontendToolCallRequested:
    return FrontendToolCallRequested(name="confirm", args={}, tool_call_id="tc-mix")


def describe_resume_list_beside_other_input():
    def when_the_input_also_carries_client_state():
        async def it_answers_the_question():
            answered: list[bool] = []

            @on(ApprovalGiven)
            def record(event: ApprovalGiven) -> None:
                answered.append(event.approved)

            graph = _graph(ask_approval, record, checkpointer=MemorySaver())
            await graph.ainvoke(UserAsked(question="go"), config=_config("b-state"))
            (interrupt_id,) = await _open_interrupt_ids(graph, "b-state")

            events = await _stream(
                graph,
                _make_input(
                    thread_id="b-state",
                    state={"focus": "x"},
                    resume=[_resolved(interrupt_id, {"approved": True})],
                ),
            )

            assert answered == [True]
            assert events[-1] == RunFinishedEvent(thread_id="b-state", run_id="run-1")

    def when_the_input_also_carries_a_frontend_tool_result():
        async def it_answers_the_question_and_the_tool_call():
            seen: list[str] = []

            @on(ApprovalGiven)
            def record(event: ApprovalGiven) -> None:
                seen.append("approval")

            @on(ToolsExecuted)
            def record_tool(event: ToolsExecuted) -> None:
                seen.append("tool")

            graph = _graph(
                ask_approval, ask_tool, record, record_tool, checkpointer=MemorySaver()
            )
            await graph.ainvoke(UserAsked(question="go"), config=_config("b-tool"))
            ids = await _open_ids_by_draft_or_tool(graph, "b-tool")

            def factory(input_data, checkpoint_state):
                results = detect_new_tool_results(input_data, checkpoint_state)
                return ToolsExecuted(messages=tuple(results)) if results else None

            events = await _stream(
                graph,
                _make_input(
                    thread_id="b-tool",
                    messages=[
                        AguiToolMessage(
                            id="m-tool",
                            role="tool",
                            content="yes",
                            tool_call_id="tc-mix",
                        )
                    ],
                    resume=[_resolved(ids["needs approval"], {"approved": True})],
                ),
                resume_factory=factory,
            )

            assert sorted(seen) == ["approval", "tool"]
            assert _tool_call_types(events) == []
            assert events[-1] == RunFinishedEvent(thread_id="b-tool", run_id="run-1")

    def when_the_resume_factory_answers_beside_the_list():
        def when_no_frontend_tool_call_is_open():
            async def it_refuses_the_run_and_keeps_the_question():
                graph = await _paused("b-extra")
                (interrupt_id,) = await _open_interrupt_ids(graph, "b-extra")

                events = await _stream(
                    graph,
                    _make_input(
                        thread_id="b-extra",
                        resume=[_resolved(interrupt_id, {"approved": True})],
                    ),
                    resume_factory=lambda inp: ApprovalGiven(approved=True),
                )

                assert _types(events) == [EventType.RUN_STARTED, EventType.RUN_ERROR]
                assert events[-1].code == "unanswerable_interrupt"
                assert await _open_interrupt_ids(graph, "b-extra") == [interrupt_id]


async def _open_ids_by_draft_or_tool(graph: Any, thread_id: str) -> dict[str, str]:
    snapshot = await graph.compiled.aget_state(_config(thread_id))
    return {
        getattr(i.value, "draft", None) or i.value.tool_call_id: i.id
        for i in snapshot.interrupts
    }


class _StoppedReplay:
    """A thread paused on two questions, and a resume whose replay stops."""

    def __init__(self, thread_id: str) -> None:
        self.thread_id = thread_id
        self.stop = asyncio.Event()
        self.armed = False
        self.answered: list[tuple[str, bool]] = []
        focus = ScalarReducer[FrontendStateMutated, str](
            name="focus",
            event_type=FrontendStateMutated,
            fn=lambda e: e.state.get("focus", SKIP),
        )

        @on(UserAsked)
        async def ask_first(event: UserAsked) -> ApprovalRequested:
            if self.armed:
                self.stop.set()
                await asyncio.sleep(100)
            return ApprovalRequested(draft="first")

        @on(UserAsked)
        async def ask_second(event: UserAsked) -> ApprovalRequested:
            if self.armed:
                await asyncio.sleep(100)
            return ApprovalRequested(draft="second")

        @on(ApprovalGiven)
        def record(event: ApprovalGiven) -> None:
            self.answered.append((event.draft, event.approved))

        self.graph = _graph(
            ask_first,
            ask_second,
            record,
            reducers=[message_reducer(), focus],
            checkpointer=MemorySaver(),
        )

    async def pause(self) -> dict[str, str]:
        await self.graph.ainvoke(
            UserAsked(question="go"), config=_config(self.thread_id)
        )
        return await _open_ids_by_draft(self.graph, self.thread_id)

    def answer_both(self, ids: dict[str, str], focus: str) -> RunAgentInput:
        return _make_input(
            thread_id=self.thread_id,
            state={"focus": focus},
            resume=[
                _resolved(ids["first"], {"approved": True}),
                _resolved(ids["second"], {"approved": True}),
            ],
        )

    async def stopped_run(self, ids: dict[str, str]) -> list[BaseEvent]:
        self.armed = True
        async with asyncio.timeout(5):
            events = [
                e
                async for e in _adapter(self.graph).stream(
                    self.answer_both(ids, "stopped"), stop_on=self.stop
                )
            ]
        self.armed = False
        return events


def describe_a_stop_during_the_replay_of_the_questions():
    def when_the_resume_list_answers_two_questions():
        async def it_ends_cancelled_and_stores_no_answer():
            replay = _StoppedReplay("r-stop")
            ids = await replay.pause()

            events = await replay.stopped_run(ids)

            assert events[-1].outcome == RunFinishedCancelledOutcome()
            assert RunErrorEvent not in [type(e) for e in events]
            assert await _open_ids_by_draft(replay.graph, "r-stop") == ids
            assert replay.answered == []

        async def it_stores_no_client_state():
            replay = _StoppedReplay("r-state")
            ids = await replay.pause()
            stored = await _stored_events(replay.graph, "r-state")

            await replay.stopped_run(ids)

            state = await replay.graph.compiled.aget_state(_config("r-state"))
            assert state.values["focus"] is None
            assert await _stored_events(replay.graph, "r-state") == stored

        def when_two_runs_in_a_row_are_stopped():
            async def it_stores_only_the_client_state_of_the_later_run():
                replay = _StoppedReplay("r-twice")
                ids = await replay.pause()
                await replay.stopped_run(ids)
                await replay.stopped_run(ids)

                await _stream(replay.graph, replay.answer_both(ids, "kept"))

                state = await replay.graph.compiled.aget_state(_config("r-twice"))
                assert [
                    e.state
                    for e in state.values["events"]
                    if isinstance(e, FrontendStateMutated)
                ] == [{"focus": "kept"}]
                assert sorted(replay.answered) == [("first", True), ("second", True)]

        def when_a_later_run_answers_them():
            async def it_dispatches_only_the_later_answers():
                replay = _StoppedReplay("r-later")
                ids = await replay.pause()
                await replay.stopped_run(ids)

                events = await _stream(replay.graph, replay.answer_both(ids, "kept"))
                state = await replay.graph.compiled.aget_state(_config("r-later"))

                assert events[-1] == RunFinishedEvent(
                    thread_id="r-later", run_id="run-1"
                )
                assert sorted(replay.answered) == [("first", True), ("second", True)]
                assert state.values["focus"] == "kept"


def describe_the_client_state_of_a_resume():
    async def it_dispatches_the_client_state_once():
        seen: list[dict[str, Any]] = []

        @on(FrontendStateMutated)
        def note(event: FrontendStateMutated) -> None:
            seen.append(event.state)

        graph = _graph(ask_approval, approve, note, checkpointer=MemorySaver())
        await graph.ainvoke(UserAsked(question="go"), config=_config("c-state"))

        await _resume(graph, _make_input(thread_id="c-state", state={"focus": "x"}))

        assert seen == [{"focus": "x"}]


@on(UserAsked)
def ask_raw(event: UserAsked) -> AgentReplied:
    answer = lg_interrupt(ApprovalRequested(draft="raw"))
    return AgentReplied(message=AIMessage(content=f"approved={answer.approved}"))


@on(UserAsked)
def ask_raw_declared(event: UserAsked) -> ApprovalRequested | AgentReplied:
    answer = lg_interrupt(ApprovalRequested(draft="raw"))
    return AgentReplied(message=AIMessage(content=f"approved={answer.approved}"))


def describe_client_state_for_a_paused_handler():
    def when_the_handler_paused_on_a_raw_interrupt():
        @pytest.mark.parametrize("handler", [ask_raw, ask_raw_declared])
        async def it_refuses_the_run_and_keeps_the_question(handler):
            graph = _graph(handler, checkpointer=MemorySaver())
            await graph.ainvoke(UserAsked(question="go"), config=_config("raw-state"))
            (interrupt_id,) = await _open_interrupt_ids(graph, "raw-state")
            stored = await _stored_events(graph, "raw-state")

            events = await _stream(
                graph,
                _make_input(
                    thread_id="raw-state",
                    state={"focus": "x"},
                    resume=[_resolved(interrupt_id, {"approved": True})],
                ),
            )

            assert _types(events) == [EventType.RUN_STARTED, EventType.RUN_ERROR]
            assert events[-1].code == "raw_interrupt_takes_no_client_state"
            assert await _open_interrupt_ids(graph, "raw-state") == [interrupt_id]
            assert await _stored_events(graph, "raw-state") == stored

        def when_the_input_carries_no_client_state():
            async def it_answers_the_question():
                graph = _graph(ask_raw, checkpointer=MemorySaver())
                await graph.ainvoke(
                    UserAsked(question="go"), config=_config("raw-plain")
                )
                (interrupt_id,) = await _open_interrupt_ids(graph, "raw-plain")

                events = await _stream(
                    graph,
                    _make_input(
                        thread_id="raw-plain",
                        resume=[_resolved(interrupt_id, {"approved": True})],
                    ),
                )

                assert _roled(events, "assistant")[-1].content == "approved=True"

    def when_the_handler_pauses_a_second_time():
        async def it_stores_the_client_state_of_each_resume():
            graph = _graph(ask_approval, approve, checkpointer=MemorySaver())
            config = _config("twice-state")
            await graph.ainvoke(
                [UserAsked(question="a"), UserAsked(question="b")], config=config
            )
            for focus in ("one", "two"):
                (interrupt_id,) = await _open_interrupt_ids(graph, "twice-state")
                await _stream(
                    graph,
                    _make_input(
                        thread_id="twice-state",
                        state={"focus": focus},
                        resume=[_resolved(interrupt_id, {"approved": True})],
                    ),
                )

            state = await graph.compiled.aget_state(config)
            assert [
                e.state
                for e in state.values["events"]
                if isinstance(e, FrontendStateMutated)
            ] == [{"focus": "one"}, {"focus": "two"}]


def _no_open_interrupt_warning(thread_id: str) -> str:
    return (
        f"Dropping the answer of an AG-UI run: the thread {thread_id!r} is not paused."
    )


def _adapter_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    """The messages that ``langgraph_events`` logged, without LangGraph ones."""
    return [
        r.getMessage() for r in caplog.records if r.name.startswith("langgraph_events")
    ]


async def _answered(thread_id: str) -> EventGraph:
    """A graph whose thread ``thread_id`` paused once, and got its answer."""
    graph = await _paused(thread_id)
    await _resume(graph, _make_input(thread_id=thread_id, state={"focus": "x"}))
    return graph


async def _abandoned(thread_id: str) -> EventGraph:
    """A graph whose thread ``thread_id`` paused once, then was abandoned."""
    graph = await _paused(thread_id)
    await graph.event_store.aabandon(_config(thread_id))
    return graph


async def _completed(thread_id: str) -> EventGraph:
    """A graph whose thread ``thread_id`` ran to the end without a question."""
    graph = _graph(reply_hi, approve, checkpointer=MemorySaver())
    await graph.ainvoke(UserAsked(question="go"), config=_config(thread_id))
    return graph


_failing = {"on": True}


@on(ApprovalGiven)
def approve_or_fail(event: ApprovalGiven) -> AgentReplied:
    if _failing["on"]:
        raise RuntimeError("boom")
    return AgentReplied(message=AIMessage(content="Approved!"))


async def _failed_after_answer(thread_id: str) -> EventGraph:
    """A graph whose answer handler failed: a run is pending, with no question."""
    graph = _graph(ask_approval, approve_or_fail, checkpointer=MemorySaver())
    await graph.ainvoke(UserAsked(question="go"), config=_config(thread_id))
    _failing["on"] = True
    with pytest.raises(RuntimeError):
        await graph.aresume(ApprovalGiven(approved=True), config=_config(thread_id))
    _failing["on"] = False
    return graph


def describe_an_answer_to_a_failed_run():
    def when_the_input_carries_no_client_state():
        async def it_resumes_the_pending_run():
            graph = await _failed_after_answer("pending-run")

            events = await _resume(graph, _make_input(thread_id="pending-run"))

            assert events[-1] == RunFinishedEvent(
                thread_id="pending-run", run_id="run-1"
            )
            assert _roled(events, "assistant")[-1].content == "Approved!"

    def when_the_input_carries_client_state():
        async def it_refuses_the_run_and_keeps_the_pending_run():
            graph = await _failed_after_answer("pending-state")
            before = await graph.compiled.aget_state(_config("pending-state"))

            events = await _resume(
                graph, _make_input(thread_id="pending-state", state={"focus": "x"})
            )

            after = await graph.compiled.aget_state(_config("pending-state"))
            assert _types(events) == [EventType.RUN_STARTED, EventType.RUN_ERROR]
            assert events[-1].code == "pending_run_takes_no_client_state"
            assert after.next == before.next
            assert after.values["events"] == before.values["events"]


def describe_an_answer_to_a_thread_that_is_not_paused():
    def when_the_answer_comes_from_the_resume_factory():
        def when_the_input_carries_client_state():
            @pytest.mark.parametrize("thread", [_completed, _abandoned, _answered])
            async def it_drops_the_answer_and_applies_the_client_state(thread, caplog):
                graph = await thread("no-open")
                stored = await _stored_events(graph, "no-open")

                with caplog.at_level(logging.WARNING, "langgraph_events"):
                    events = await _resume(
                        graph, _make_input(thread_id="no-open", state={"focus": "y"})
                    )

                assert events[-1] == RunFinishedEvent(
                    thread_id="no-open", run_id="run-1"
                )
                assert EventType.RUN_ERROR not in _types(events)
                assert await _stored_events(graph, "no-open") == [
                    *stored,
                    FrontendStateMutated(state={"focus": "y"}),
                ]
                assert _adapter_warnings(caplog) == [
                    _no_open_interrupt_warning("no-open")
                ]

        def when_the_input_carries_no_client_state():
            async def it_drops_the_answer_and_stores_nothing(caplog):
                graph = await _answered("no-open-plain")
                stored = await _stored_events(graph, "no-open-plain")

                with caplog.at_level(logging.WARNING, "langgraph_events"):
                    events = await _resume(
                        graph, _make_input(thread_id="no-open-plain")
                    )

                assert events[-1] == RunFinishedEvent(
                    thread_id="no-open-plain", run_id="run-1"
                )
                assert EventType.RUN_ERROR not in _types(events)
                assert await _stored_events(graph, "no-open-plain") == stored
                assert _adapter_warnings(caplog) == [
                    _no_open_interrupt_warning("no-open-plain")
                ]

    def when_the_answer_comes_in_a_resume_list():
        async def it_drops_the_answer_and_applies_the_client_state(caplog):
            graph = await _answered("no-open-list")
            stored = await _stored_events(graph, "no-open-list")

            with caplog.at_level(logging.WARNING, "langgraph_events"):
                events = await _stream(
                    graph,
                    _make_input(
                        thread_id="no-open-list",
                        state={"focus": "y"},
                        resume=[_resolved("answered", {"approved": True})],
                    ),
                    resume_factory=lambda inp: ApprovalGiven(approved=True),
                )

            assert events[-1] == RunFinishedEvent(
                thread_id="no-open-list", run_id="run-1"
            )
            assert await _stored_events(graph, "no-open-list") == [
                *stored,
                FrontendStateMutated(state={"focus": "y"}),
            ]
            assert _adapter_warnings(caplog) == [
                _no_open_interrupt_warning("no-open-list")
            ]
