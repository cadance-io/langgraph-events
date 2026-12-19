"""Tests for `MCPAdapter`: four tools that a host calls on one `EventGraph`.

Each test builds a real `EventGraph` with a checkpointer and calls the tools
through an in-memory fastmcp client, as a host does.
"""

import asyncio
import contextlib
import itertools
import json
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pytest
from fastmcp import Client, FastMCP
from fastmcp.exceptions import ToolError
from jsonschema import Draft202012Validator
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.encrypted import EncryptedSerializer
from pydantic import BaseModel

from langgraph_events import (
    DomainEvent,
    Event,
    EventGraph,
    IntegrationEvent,
    Interrupted,
    Namespace,
    Reducer,
    on,
)
from langgraph_events.mcp import (
    Answer,
    ContractError,
    Entry,
    EventLoopTurnLock,
    MCPAdapter,
    StoredThreadIdError,
    ThreadAction,
    ThreadRefusedError,
    View,
    to_wire,
)
from langgraph_events.mcp._report import output_schema
from langgraph_events.serde import NamespaceAwareSerde

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping

# --- The document review domain ------------------------------------------------


class StartReview(IntegrationEvent):
    title: str


class DraftWritten(IntegrationEvent):
    title: str


class ApprovalRequested(Interrupted):
    draft: str = ""


class EditRequested(Interrupted):
    draft: str = ""


class SpecialApproval(ApprovalRequested):
    pass


class Unlisted(Interrupted):
    draft: str = ""


class ApprovalSubmitted(IntegrationEvent):
    approved: bool


class ReviewCompleted(IntegrationEvent):
    approved: bool


class Decided(IntegrationEvent):
    choice: str
    draft: str


class Billing(Namespace):
    class Approval(Interrupted):
        draft: str = ""

    class Noted(DomainEvent):
        title: str


class Address(BaseModel):
    city: str


class ReviewInput(BaseModel):
    name: str


class NestedInput(BaseModel):
    title: str
    address: Address


class ApprovalInput(BaseModel):
    verdict: str


class EditInput(BaseModel):
    edit: str


@dataclass
class RunFacts:
    locale: str


NAME = "review"


@on(StartReview)
def write(event: StartReview) -> DraftWritten:
    return DraftWritten(title=event.title)


@on(DraftWritten)
def ask(event: DraftWritten) -> ApprovalRequested:
    return ApprovalRequested(draft=event.title)


@on(ApprovalSubmitted)
def complete(event: ApprovalSubmitted) -> ReviewCompleted:
    return ReviewCompleted(approved=event.approved)


APPROVAL = Answer.of(ApprovalRequested, ApprovalSubmitted)


@dataclass
class Gate:
    """Signals that make a handler wait until the test releases it."""

    entered: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)
    second_hook_called: asyncio.Event = field(default_factory=asyncio.Event)
    entered_again: asyncio.Event = field(default_factory=asyncio.Event)


def gated_ask(gate: Gate) -> Any:
    """An asking handler whose run after an answer waits on *gate*.

    LangGraph runs the step of a question again when it takes the answer. While
    that run waits, the phase of the thread still shows the question.
    """
    runs = itertools.count(1)

    @on(DraftWritten)
    async def ask(event: DraftWritten) -> ApprovalRequested:
        run = next(runs)
        if run > 1:
            (gate.entered if run == 2 else gate.entered_again).set()
            await gate.release.wait()
        return ApprovalRequested(draft=event.title)

    return ask


def recording(ran: list[bool]) -> Any:
    """A handler of the answer event that records each answer that it gets."""

    @on(ApprovalSubmitted)
    def complete(event: ApprovalSubmitted) -> ReviewCompleted:
        ran.append(event.approved)
        return ReviewCompleted(approved=event.approved)

    return complete


@on(StartReview)
def fails(event: StartReview) -> DraftWritten:
    raise RuntimeError("secret detail of the server")


@on(StartReview)
def ask_billing(event: StartReview) -> Billing.Approval:
    return Billing.Approval(draft=event.title)


@on(StartReview)
def note_billing(event: StartReview) -> Billing.Noted:
    return Billing.Noted(title=event.title)


class XorCipher:
    """A test cipher for `EncryptedSerializer`. It keeps no secret."""

    def encrypt(self, plaintext: bytes) -> tuple[str, bytes]:
        return "xor", bytes(b ^ 1 for b in plaintext)

    def decrypt(self, ciphername: str, ciphertext: bytes) -> bytes:
        return bytes(b ^ 1 for b in ciphertext)


# --- Helpers ---------------------------------------------------------------------


def config_of(thread_id: str) -> Any:
    return {"configurable": {"thread_id": thread_id}}


async def scope(thread_id: str, action: ThreadAction) -> Any:
    return config_of(thread_id)


def minter() -> Any:
    counter = itertools.count(1)

    async def new_thread_id() -> str:
        return f"thread-{next(counter)}"

    return new_thread_id


@contextlib.asynccontextmanager
async def no_lock(config: Any) -> AsyncIterator[None]:
    yield


def adapter_of(graph: EventGraph, **overrides: Any) -> MCPAdapter:
    arguments: dict[str, Any] = {
        "name": NAME,
        "entry": Entry.of(StartReview),
        "answers": [APPROVAL],
        "events": [View.of(DraftWritten), View.of(ReviewCompleted)],
        "thread": scope,
        "turn_lock": EventLoopTurnLock(),
        "new_thread_id": minter(),
    }
    arguments.update(overrides)
    return MCPAdapter(graph, **arguments)


def server_of(adapter: MCPAdapter) -> FastMCP:
    server = FastMCP("test")
    for tool in adapter.tools:
        server.add_tool(tool)
    return server


async def call(
    adapter: MCPAdapter, tool: str, arguments: dict[str, Any], **options: Any
) -> dict[str, Any]:
    async with Client(server_of(adapter)) as client:
        result = await client.call_tool(f"{NAME}_{tool}", arguments, **options)
    content: dict[str, Any] = result.structured_content
    return content


async def listed(adapter: MCPAdapter) -> dict[str, Any]:
    async with Client(server_of(adapter)) as client:
        return {tool.name: tool for tool in await client.list_tools()}


def review_graph(*handlers: Any, **options: Any) -> EventGraph:
    options.setdefault("checkpointer", InMemorySaver())
    return EventGraph(list(handlers or (write, ask, complete)), **options)


def log_length(graph: EventGraph, thread_id: str) -> int:
    return len(graph.get_state(config_of(thread_id)).events)


def open_ids(graph: EventGraph, thread_id: str) -> list[str]:
    phase: Any = graph.get_phase(config_of(thread_id))
    return [i.interrupt_id for i in phase.interrupts]


async def started(adapter: MCPAdapter, title: str = "Q3 plan") -> dict[str, Any]:
    return await call(adapter, "start", {"input": {"title": title}})


def question_of(result: dict[str, Any]) -> dict[str, Any]:
    question: dict[str, Any] = result["thread"]["phase"]["questions"][0]
    return question


def shown_types(result: dict[str, Any]) -> list[str]:
    return [shown["type"] for shown in result["events"]["events"]]


# --- Tests -----------------------------------------------------------------------


def describe_init():
    def when_each_interrupt_class_has_a_contract():
        def it_accepts_the_graph():
            assert len(adapter_of(review_graph()).tools) == 4

    def when_the_graph_has_no_checkpointer():
        def it_raises_value_error_that_names_the_keyword():
            with pytest.raises(ValueError, match=r"EventGraph\(\.\.\., checkpointer="):
                adapter_of(review_graph(checkpointer=None))

    def when_an_interrupt_class_has_no_answer():
        def it_raises_value_error_that_names_the_class():
            with pytest.raises(
                ValueError,
                match=r"ApprovalRequested has no answer contract\. Add "
                r"Answer\(ApprovalRequested, \.\.\.\) to answers=\.",
            ):
                adapter_of(review_graph(), answers=[])

    def when_an_answer_names_only_the_base_of_an_interrupt_class():
        def it_raises_value_error():
            @on(StartReview)
            def ask_special(event: StartReview) -> SpecialApproval:
                return SpecialApproval()

            with pytest.raises(
                ValueError, match="An answer for a base class does not cover a subclass"
            ):
                adapter_of(review_graph(ask_special))

    def describe_name():
        def when_the_name_does_not_fit():
            @pytest.mark.parametrize("name", ["re.view", "", "x" * 58])
            def it_raises_value_error(name: str):
                with pytest.raises(ValueError, match=r"\[A-Za-z0-9_-\]\{1,57\}"):
                    adapter_of(review_graph(), name=name)

        def when_the_name_has_57_characters():
            def it_accepts_the_name():
                assert len(adapter_of(review_graph(), name="x" * 57).tools) == 4

    def when_the_graph_needs_a_run_context():
        def when_no_turns_object_is_given():
            def it_raises_value_error():
                with pytest.raises(ValueError, match="Pass turns= with an object"):
                    adapter_of(review_graph(context_schema=RunFacts))

        def when_a_turns_object_is_given():
            def it_accepts_the_graph():
                graph = review_graph(context_schema=RunFacts)
                assert len(adapter_of(graph, turns=graph).tools) == 4

    def when_no_turn_lock_is_given():
        def it_raises_type_error():
            with pytest.raises(TypeError, match="turn_lock"):
                MCPAdapter(  # type: ignore[call-arg]
                    review_graph(),
                    name=NAME,
                    entry=Entry.of(StartReview),
                    answers=[APPROVAL],
                    thread=scope,
                )

    def when_no_thread_hook_is_given():
        def it_raises_type_error():
            with pytest.raises(TypeError, match="thread"):
                MCPAdapter(  # type: ignore[call-arg]
                    review_graph(),
                    name=NAME,
                    entry=Entry.of(StartReview),
                    answers=[APPROVAL],
                    turn_lock=EventLoopTurnLock(),
                )

    def when_a_class_nested_in_a_class_reaches_the_host():
        def when_the_serde_is_not_namespace_aware():
            @pytest.mark.parametrize(
                ("handlers", "overrides"),
                [
                    pytest.param(
                        (ask_billing,),
                        {"answers": [Answer.of(Billing.Approval, ApprovalSubmitted)]},
                        id="interrupt class",
                    ),
                    pytest.param(
                        (note_billing,),
                        {"answers": [], "events": [View.of(Billing.Noted)]},
                        id="viewed event class",
                    ),
                ],
            )
            def it_raises_contract_error_that_names_the_class_and_the_serde(
                handlers, overrides
            ):
                with pytest.raises(
                    ContractError,
                    match=r"^Billing\.\w+ is a class nested in a class, and the serde "
                    r"of the checkpointer is not a NamespaceAwareSerde\. LangGraph's "
                    r"default serde stores only the short name of a class, so the "
                    r"adapter cannot read this class back\. Build the checkpointer "
                    r"with serde=NamespaceAwareSerde\(\), or wrap "
                    r"NamespaceAwareSerde\(\) in your serde\.$",
                ):
                    adapter_of(review_graph(*handlers), **overrides)

        def when_the_serde_is_namespace_aware():
            async def it_answers_the_question():
                graph = review_graph(
                    ask_billing,
                    complete,
                    checkpointer=InMemorySaver(serde=NamespaceAwareSerde()),
                )
                adapter = adapter_of(
                    graph, answers=[Answer.of(Billing.Approval, ApprovalSubmitted)]
                )
                first = await started(adapter)
                result = await call(
                    adapter,
                    "answer",
                    {
                        "thread_id": "thread-1",
                        "interrupt_id": question_of(first)["interrupt_id"],
                        "answer": {"approved": True},
                    },
                )
                assert question_of(first)["type"] == "Billing.Approval"
                assert result["thread"]["phase"] == {"status": "settled"}

        def when_an_encrypted_serde_wraps_the_namespace_aware_serde():
            def it_accepts_the_graph():
                serde = EncryptedSerializer(XorCipher(), NamespaceAwareSerde())
                graph = review_graph(
                    note_billing, checkpointer=InMemorySaver(serde=serde)
                )
                adapter = adapter_of(graph, answers=[], events=[View.of(Billing.Noted)])
                assert len(adapter.tools) == 4

    def when_a_class_in_a_function_body_reaches_the_host():
        def it_raises_contract_error_that_names_the_class():
            class Noted(IntegrationEvent):
                title: str

            graph = review_graph(
                write, checkpointer=InMemorySaver(serde=NamespaceAwareSerde())
            )
            with pytest.raises(
                ContractError,
                match=r"\.<locals>\.Noted is defined in a function body\. No serde "
                r"can read it back from a checkpoint\. Define it at module level, "
                r"or in a class body\.$",
            ):
                adapter_of(graph, events=[View.of(Noted)])

    def when_the_entry_is_not_an_entry_contract():
        @pytest.mark.parametrize(
            ("entry", "kind"),
            [
                pytest.param(APPROVAL, "Answer", id="an answer"),
                pytest.param(View.of(StartReview), "View", id="a view"),
            ],
        )
        def it_raises_contract_error(entry, kind):
            with pytest.raises(
                ContractError,
                match=rf"^entry= takes an Entry, not {kind}\. Pass "
                r"Entry\.of\(<event class>\) or Entry\(<model>, <build>\)\.$",
            ):
                adapter_of(review_graph(), entry=entry)

    def when_the_turn_lock_is_not_a_lock_function():
        @pytest.mark.parametrize(
            "turn_lock",
            [
                pytest.param(EventLoopTurnLock, id="a class"),
                pytest.param(asyncio.Lock(), id="a lock object"),
            ],
        )
        def it_raises_type_error(turn_lock):
            with pytest.raises(
                TypeError,
                match=r"^turn_lock= must be a function of a config that returns an "
                r"async context manager, for example EventLoopTurnLock\(\)\. It got ",
            ):
                adapter_of(review_graph(), turn_lock=turn_lock)


def describe_tools():
    def when_a_minter_is_given():
        async def it_lists_start_send_answer_and_status_under_the_name_as_prefix():
            assert sorted(await listed(adapter_of(review_graph()))) == [
                "review_answer",
                "review_send",
                "review_start",
                "review_status",
            ]

    def when_no_minter_is_given():
        async def it_lists_no_start_tool():
            adapter = adapter_of(review_graph(), new_thread_id=None)
            assert sorted(await listed(adapter)) == [
                "review_answer",
                "review_send",
                "review_status",
            ]

    def when_the_entry_has_a_nested_model():
        @pytest.fixture
        async def validator() -> Draft202012Validator:
            entry = Entry(NestedInput, lambda m: StartReview(title=m.title))
            tools = await listed(adapter_of(review_graph(), entry=entry))
            return Draft202012Validator(tools["review_send"].inputSchema)

        def it_lists_a_schema_that_accepts_a_good_argument(validator):
            good = {"title": "t", "address": {"city": "c"}}
            arguments = {"thread_id": "t", "cursor": 0, "input": good}
            assert list(validator.iter_errors(arguments)) == []

        def it_lists_a_schema_that_refuses_a_bad_argument(validator):
            bad = {"title": "t", "address": {"city": 5}}
            arguments = {"thread_id": "t", "cursor": 0, "input": bad}
            assert len(list(validator.iter_errors(arguments))) == 1


def describe_content():
    async def it_holds_the_structured_result_as_json_text():
        async with Client(server_of(adapter_of(review_graph()))) as client:
            result = await client.call_tool(
                "review_start", {"input": {"title": "Q3 plan"}}
            )
        (text,) = result.content
        assert json.loads(text.text) == result.structured_content
        assert question_of(result.structured_content)["answer_schema"]


def describe_schemas():
    async def it_marks_only_status_as_read_only():
        tools = await listed(adapter_of(review_graph()))
        read_only = {
            name: bool(tool.annotations and tool.annotations.readOnlyHint)
            for name, tool in tools.items()
        }
        assert read_only == {
            "review_answer": False,
            "review_send": False,
            "review_start": False,
            "review_status": True,
        }

    async def it_puts_the_entry_schema_under_input():
        tools = await listed(adapter_of(review_graph()))
        schema = tools["review_send"].inputSchema
        assert schema["properties"]["input"] == Entry.of(StartReview).schema()
        assert schema["required"] == ["thread_id", "cursor", "input"]
        assert schema["additionalProperties"] is False

    async def it_lists_the_output_schema_of_each_tool():
        tools = await listed(adapter_of(review_graph()))
        assert {name: tool.outputSchema for name, tool in tools.items()} == {
            "review_answer": output_schema("answer"),
            "review_send": output_schema("send"),
            "review_start": output_schema("start"),
            "review_status": output_schema("status"),
        }


def describe_start():
    def when_the_input_fits():
        async def it_mints_an_id_and_runs_the_first_turn():
            result = await started(adapter_of(review_graph(write)))
            assert result["outcome"] == "ran"
            assert result["thread"]["thread_id"] == "thread-1"
            assert result["thread"]["phase"] == {"status": "settled"}

        async def it_gives_the_events_from_index_zero():
            result = await started(adapter_of(review_graph(write)))
            assert result["events"] == {
                "events": [
                    {"index": 1, "type": "DraftWritten", "data": {"title": "Q3 plan"}}
                ],
                "next": 2,
                "omitted": 0,
            }

    def when_the_input_does_not_fit():
        async def it_gives_invalid_input_and_mints_no_id():
            minted: list[str] = []

            async def new_thread_id() -> str:
                minted.append("x")
                return "thread-x"

            adapter = adapter_of(review_graph(), new_thread_id=new_thread_id)
            result = await call(adapter, "start", {"input": {"name": "Q3"}})
            assert result == {
                "message": "The input does not fit its schema. Fix each line of "
                "errors, then call again.",
                "errors": [
                    "$.title: the schema requires this key",
                    "$.name: the schema names no such key",
                ],
                "outcome": "invalid_input",
            }
            assert minted == []

    def when_the_minted_id_names_a_stored_thread():
        async def it_raises_stored_thread_id_error_and_runs_nothing():
            graph = review_graph(write)
            graph.invoke(StartReview(title="old"), config=config_of("thread-1"))
            adapter = adapter_of(graph)
            with pytest.raises(
                StoredThreadIdError,
                match="new_thread_id returned 'thread-1', and that thread holds events",
            ):
                await adapter.start({"title": "new"})
            assert log_length(graph, "thread-1") == 2

        async def it_reaches_the_host_as_a_tool_error():
            graph = review_graph(write)
            graph.invoke(StartReview(title="old"), config=config_of("thread-1"))
            with pytest.raises(ToolError, match="new_thread_id must return an id"):
                await started(adapter_of(graph))

    def when_the_turn_shows_more_events_than_the_page_limit():
        async def it_gives_fifty_events_and_the_count_of_the_rest():
            @on(DraftWritten)
            def again(event: DraftWritten) -> DraftWritten | None:
                count = int(event.title)
                return DraftWritten(title=str(count + 1)) if count < 60 else None

            graph = review_graph(write, again)
            result = await call(adapter_of(graph), "start", {"input": {"title": "1"}})
            assert len(result["events"]["events"]) == 50
            assert result["events"]["omitted"] == 10

    def when_the_turn_ends_on_a_question():
        async def it_reports_the_question_as_waiting():
            graph = review_graph()
            result = await started(adapter_of(graph))
            assert result["thread"]["phase"]["status"] == "waiting"
            assert question_of(result)["interrupt_id"] == open_ids(graph, "thread-1")[0]
            assert question_of(result)["data"] == {"draft": "Q3 plan"}


def describe_send():
    def when_the_thread_is_settled():
        async def it_runs_the_next_turn_on_the_same_thread():
            graph = review_graph(write)
            adapter = adapter_of(graph)
            first = await started(adapter)
            result = await call(
                adapter,
                "send",
                {"thread_id": "thread-1", "cursor": 2, "input": {"title": "Q4"}},
            )
            assert result["outcome"] == "ran"
            assert first["thread"]["cursor"] == 2
            assert result["thread"]["cursor"] == 4

        async def it_gives_the_events_from_the_cursor_of_the_call():
            adapter = adapter_of(review_graph(write))
            await started(adapter)
            result = await call(
                adapter,
                "send",
                {"thread_id": "thread-1", "cursor": 2, "input": {"title": "Q4"}},
            )
            assert result["events"]["events"] == [
                {"index": 3, "type": "DraftWritten", "data": {"title": "Q4"}}
            ]

    def when_the_thread_is_not_started():
        async def it_runs_the_first_turn():
            result = await call(
                adapter_of(review_graph(write)),
                "send",
                {"thread_id": "fresh", "cursor": 0, "input": {"title": "Q4"}},
            )
            assert result["outcome"] == "ran"
            assert result["thread"]["thread_id"] == "fresh"
            assert result["thread"]["cursor"] == 2

    def when_the_thread_stopped_on_a_deadline():
        async def it_runs_the_turn():
            graph = review_graph(write)
            graph.invoke(
                StartReview(title="old"),
                config=config_of("t"),
                deadline=time.monotonic() - 1.0,
            )
            n = log_length(graph, "t")
            result = await call(
                adapter_of(graph),
                "send",
                {"thread_id": "t", "cursor": n, "input": {"title": "Q4"}},
            )
            assert result["outcome"] == "ran"
            assert result["events"]["events"][-1]["data"] == {"title": "Q4"}

    def when_the_thread_stopped_on_max_rounds():
        async def it_dispatches_the_next_event():
            @on(StartReview)
            def draft(event: StartReview) -> DraftWritten:
                return DraftWritten(title=event.title)

            @on(DraftWritten)
            def loop(event: DraftWritten) -> DraftWritten:
                return DraftWritten(title=event.title)

            graph = review_graph(draft, loop, max_rounds=3)
            graph.invoke(StartReview(title="old"), config=config_of("t"))
            n = log_length(graph, "t")
            result = await call(
                adapter_of(graph),
                "send",
                {"thread_id": "t", "cursor": n, "input": {"title": "Q4"}},
            )
            assert result["outcome"] == "ran"
            assert result["events"]["events"][0] == {
                "index": n + 1,
                "type": "DraftWritten",
                "data": {"title": "Q4"},
            }

    def when_the_thread_waits():
        async def it_gives_send_refused_that_holds_the_question():
            graph = review_graph()
            adapter = adapter_of(graph)
            first = await started(adapter)
            result = await call(
                adapter,
                "send",
                {"thread_id": "thread-1", "cursor": 2, "input": {"title": "Q4"}},
            )
            assert result["outcome"] == "send_refused"
            assert result["message"] == (
                "The thread takes no new input now. Follow thread.instruction."
            )
            assert result["thread"]["phase"] == first["thread"]["phase"]

    def when_the_thread_is_failed():
        async def it_gives_send_refused_and_stores_nothing():
            @on(StartReview)
            def fails(event: StartReview) -> DraftWritten:
                raise RuntimeError("the step fails")

            graph = review_graph(fails)
            with pytest.raises(RuntimeError):
                graph.invoke(StartReview(title="old"), config=config_of("t"))
            result = await call(
                adapter_of(graph),
                "send",
                {"thread_id": "t", "cursor": 1, "input": {"title": "Q4"}},
            )
            assert result["outcome"] == "send_refused"
            assert result["thread"]["phase"] == {"nodes": ["fails"], "status": "failed"}
            assert log_length(graph, "t") == 1

    def when_the_thread_is_unfinished():
        async def it_gives_send_refused_and_stores_nothing():
            @on(DraftWritten)
            def cut(event: DraftWritten) -> ReviewCompleted:
                raise KeyboardInterrupt

            graph = review_graph(write, cut)
            with pytest.raises(KeyboardInterrupt):
                graph.invoke(StartReview(title="old"), config=config_of("t"))
            result = await call(
                adapter_of(graph),
                "send",
                {"thread_id": "t", "cursor": 2, "input": {"title": "Q4"}},
            )
            assert result["outcome"] == "send_refused"
            assert result["thread"]["phase"] == {
                "nodes": ["cut"],
                "status": "unfinished",
            }
            assert log_length(graph, "t") == 2

    def when_the_thread_is_stranded():
        async def it_gives_send_refused_and_keeps_the_question():
            saver = InMemorySaver()
            review_graph(write, ask, checkpointer=saver).invoke(
                StartReview(title="old"), config=config_of("t")
            )
            graph = review_graph(write, checkpointer=saver)
            result = await call(
                adapter_of(graph, answers=[]),
                "send",
                {"thread_id": "t", "cursor": 2, "input": {"title": "Q4"}},
            )
            assert result["outcome"] == "send_refused"
            assert result["thread"]["phase"] == {
                "types": ["ApprovalRequested"],
                "status": "stranded",
            }
            assert log_length(graph, "t") == 2

    def when_the_cursor_is_old():
        async def it_gives_stale_cursor_and_stores_nothing():
            graph = review_graph(write)
            adapter = adapter_of(graph)
            await started(adapter)
            result = await call(
                adapter,
                "send",
                {"thread_id": "thread-1", "cursor": 1, "input": {"title": "Q4"}},
            )
            assert result["outcome"] == "stale_cursor"
            assert result["message"] == (
                "The call has cursor 1, and the thread has cursor 2. Nothing ran. "
                "Read thread for the current state, and follow thread.instruction. "
                "To send, call review_send with cursor 2."
            )
            assert log_length(graph, "thread-1") == 2

    def when_the_call_is_repeated():
        async def it_gives_stale_cursor():
            adapter = adapter_of(review_graph(write))
            await started(adapter)
            arguments = {"thread_id": "thread-1", "cursor": 2, "input": {"title": "Q4"}}
            first = await call(adapter, "send", arguments)
            second = await call(adapter, "send", arguments)
            assert (first["outcome"], second["outcome"]) == ("ran", "stale_cursor")

    def when_the_input_does_not_fit():
        async def it_gives_invalid_input_before_the_thread_hook():
            actions: list[ThreadAction] = []

            async def recording(thread_id: str, action: ThreadAction) -> Any:
                actions.append(action)
                return config_of(thread_id)

            result = await call(
                adapter_of(review_graph(write), thread=recording),
                "send",
                {"thread_id": "t", "cursor": 0, "input": {"title": 5}},
            )
            assert result["errors"] == ["$.title: the schema expects a string"]
            assert actions == []

    def when_the_entry_has_an_explicit_model():
        async def it_builds_the_event_from_the_validated_model():
            entry = Entry(ReviewInput, lambda m: StartReview(title=m.name.upper()))
            result = await call(
                adapter_of(review_graph(write), entry=entry),
                "send",
                {"thread_id": "t", "cursor": 0, "input": {"name": "q3"}},
            )
            assert result["events"]["events"][0]["data"] == {"title": "Q3"}

    def when_a_second_send_overlaps_a_slow_step():
        @pytest.fixture
        async def overlap() -> tuple[list[str], dict[str, Any], dict[str, Any]]:
            gate = Gate()
            ran: list[str] = []
            sends = itertools.count(1)

            @on(StartReview)
            async def slow(event: StartReview) -> DraftWritten:
                ran.append(event.title)
                gate.entered.set()
                await gate.release.wait()
                return DraftWritten(title=event.title)

            async def hook(thread_id: str, action: ThreadAction) -> Any:
                if action is ThreadAction.SEND and next(sends) == 2:
                    gate.second_hook_called.set()
                return config_of(thread_id)

            adapter = adapter_of(review_graph(slow), thread=hook)

            def send(title: str) -> Any:
                arguments = {"thread_id": "t", "cursor": 0, "input": {"title": title}}
                return asyncio.create_task(call(adapter, "send", arguments))

            first = send("first")
            await gate.entered.wait()
            second = send("second")
            await gate.second_hook_called.wait()
            gate.release.set()
            return ran, await first, await second

        def it_gives_the_second_call_stale_cursor(overlap):
            _, first, second = overlap
            assert (first["outcome"], second["outcome"]) == ("ran", "stale_cursor")

        def it_runs_the_handler_one_time(overlap):
            ran, _, _ = overlap
            assert ran == ["first"]


def describe_answer():
    def when_the_question_is_open():
        async def it_resumes_the_thread_by_the_built_event():
            adapter = adapter_of(review_graph())
            first = await started(adapter)
            result = await call(
                adapter,
                "answer",
                {
                    "thread_id": "thread-1",
                    "interrupt_id": question_of(first)["interrupt_id"],
                    "answer": {"approved": True},
                },
            )
            assert result["outcome"] == "ran"
            assert result["thread"]["phase"] == {"status": "settled"}
            assert result["events"]["events"][-1]["data"] == {"approved": True}

        async def it_gives_the_events_from_the_cursor_before_the_answer():
            adapter = adapter_of(review_graph())
            first = await started(adapter)
            result = await call(
                adapter,
                "answer",
                {
                    "thread_id": "thread-1",
                    "interrupt_id": question_of(first)["interrupt_id"],
                    "answer": {"approved": True},
                },
            )
            assert first["thread"]["cursor"] == 2
            assert [shown["index"] for shown in result["events"]["events"]] == [5]
            assert result["events"]["next"] == result["thread"]["cursor"]

    def when_the_call_is_repeated():
        @pytest.fixture
        async def repeated() -> tuple[list[bool], dict[str, Any], dict[str, Any]]:
            ran: list[bool] = []

            @on(ApprovalSubmitted)
            def record(event: ApprovalSubmitted) -> ReviewCompleted:
                ran.append(event.approved)
                return ReviewCompleted(approved=event.approved)

            adapter = adapter_of(review_graph(write, ask, record))
            first = await started(adapter)
            arguments = {
                "thread_id": "thread-1",
                "interrupt_id": question_of(first)["interrupt_id"],
                "answer": {"approved": True},
            }
            return (
                ran,
                await call(adapter, "answer", arguments),
                await call(adapter, "answer", arguments),
            )

        def it_gives_stale_interrupt_id(repeated):
            _, first, second = repeated
            assert first["outcome"] == "ran"
            assert second["outcome"] == "stale_interrupt_id"
            assert second["message"] == (
                "No open question has this interrupt_id. Nothing ran. Follow "
                "thread.instruction."
            )

        def it_runs_the_handler_one_time(repeated):
            ran, _, _ = repeated
            assert ran == [True]

    def when_a_second_answer_overlaps_a_slow_step():
        async def _overlap_of(
            lock: Any, *, second_runs: bool = False
        ) -> tuple[list[bool], Any, Any]:
            gate = Gate()
            ran: list[bool] = []
            answers = itertools.count(1)

            async def hook(thread_id: str, action: ThreadAction) -> Any:
                if action is ThreadAction.ANSWER and next(answers) == 2:
                    gate.second_hook_called.set()
                return config_of(thread_id)

            adapter = adapter_of(
                review_graph(write, gated_ask(gate), recording(ran)),
                thread=hook,
                turn_lock=lock,
            )
            interrupt_id = question_of(await started(adapter))["interrupt_id"]

            def answer(approved: bool) -> Any:
                arguments = {
                    "thread_id": "thread-1",
                    "interrupt_id": interrupt_id,
                    "answer": {"approved": approved},
                }
                return asyncio.create_task(call(adapter, "answer", arguments))

            first = answer(True)
            await gate.entered.wait()
            second = answer(False)
            await gate.second_hook_called.wait()
            if second_runs:
                await gate.entered_again.wait()
            gate.release.set()
            return ran, await first, await second

        async def it_runs_the_handler_one_time():
            ran, _, _ = await _overlap_of(EventLoopTurnLock())
            assert ran == [True]

        async def it_gives_the_second_call_stale_interrupt_id():
            _, first, second = await _overlap_of(EventLoopTurnLock())
            assert (first["outcome"], second["outcome"]) == (
                "ran",
                "stale_interrupt_id",
            )

        def when_the_lock_does_nothing():
            async def it_runs_the_handler_two_times():
                ran, _, _ = await _overlap_of(no_lock, second_runs=True)
                assert sorted(ran) == [False, True]

    def when_no_question_had_the_interrupt_id():
        async def it_gives_stale_interrupt_id():
            adapter = adapter_of(review_graph())
            await started(adapter)
            result = await call(
                adapter,
                "answer",
                {"thread_id": "thread-1", "interrupt_id": "nope", "answer": {}},
            )
            assert result["outcome"] == "stale_interrupt_id"
            assert result["thread"]["phase"]["status"] == "waiting"

    def when_the_thread_is_settled():
        async def it_gives_stale_interrupt_id():
            adapter = adapter_of(review_graph(write))
            await started(adapter)
            result = await call(
                adapter,
                "answer",
                {"thread_id": "thread-1", "interrupt_id": "nope", "answer": {}},
            )
            assert result["outcome"] == "stale_interrupt_id"

    def when_two_questions_are_open():
        async def it_answers_one_and_keeps_the_other():
            @on(StartReview)
            def ask_approval(event: StartReview) -> ApprovalRequested:
                return ApprovalRequested(draft=event.title)

            @on(StartReview)
            def ask_edit(event: StartReview) -> EditRequested:
                return EditRequested(draft=event.title)

            edit = Answer.of(EditRequested, ApprovalSubmitted)
            adapter = adapter_of(
                review_graph(ask_approval, ask_edit, complete),
                answers=[APPROVAL, edit],
            )
            first = await started(adapter)
            questions = first["thread"]["phase"]["questions"]
            result = await call(
                adapter,
                "answer",
                {
                    "thread_id": "thread-1",
                    "interrupt_id": questions[0]["interrupt_id"],
                    "answer": {"approved": True},
                },
            )
            assert result["outcome"] == "ran"
            assert result["thread"]["phase"]["questions"] == questions[1:]

    def when_the_step_failed_after_its_answer():
        @pytest.fixture
        async def failed() -> tuple[list[bool], EventGraph, MCPAdapter, dict[str, Any]]:
            ran: list[bool] = []
            fail = [True]

            def fail_once(event: ApprovalSubmitted) -> list[bool]:
                if fail.pop() if fail else False:
                    raise RuntimeError("the reducer fails one time")
                return [event.approved]

            @on(ApprovalSubmitted)
            def record(event: ApprovalSubmitted) -> ReviewCompleted:
                ran.append(event.approved)
                return ReviewCompleted(approved=event.approved)

            reducer = Reducer[ApprovalSubmitted, bool](
                "approvals", event_type=ApprovalSubmitted, fn=fail_once
            )
            graph = review_graph(write, ask, record, reducers=[reducer])
            adapter = adapter_of(graph)
            interrupt_id = question_of(await started(adapter))["interrupt_id"]
            arguments = {
                "thread_id": "thread-1",
                "interrupt_id": interrupt_id,
                "answer": {"approved": True},
            }
            first = await call(adapter, "answer", arguments)
            assert first["outcome"] == "run_failed"
            return ran, graph, adapter, arguments

        async def it_gives_stale_interrupt_id(failed):
            _, _, adapter, arguments = failed
            result = await call(adapter, "answer", arguments)
            assert result["outcome"] == "stale_interrupt_id"
            assert result["thread"]["phase"]["status"] == "failed"

        async def it_does_not_apply_the_stored_answer(failed):
            ran, graph, adapter, arguments = failed
            n = log_length(graph, "thread-1")
            await call(adapter, "answer", arguments)
            assert ran == []
            assert log_length(graph, "thread-1") == n

    def when_a_parallel_step_failed():
        async def it_gives_answer_refused():
            @on(StartReview)
            def ask_approval(event: StartReview) -> ApprovalRequested:
                return ApprovalRequested(draft=event.title)

            @on(StartReview)
            def fails(event: StartReview) -> DraftWritten:
                raise RuntimeError("the step fails")

            graph = review_graph(ask_approval, fails)
            adapter = adapter_of(graph)
            first = await started(adapter)
            phase: Any = graph.get_phase(config_of("thread-1"))
            result = await call(
                adapter,
                "answer",
                {
                    "thread_id": "thread-1",
                    "interrupt_id": phase.waiting[0].interrupt_id,
                    "answer": {"approved": True},
                },
            )
            assert first["outcome"] == "run_failed"
            assert result["outcome"] == "answer_refused"
            assert result["message"] == (
                "This server takes no answer for this interrupt now. Nothing ran. "
                "Follow thread.instruction."
            )
            assert result["thread"]["phase"] == {"nodes": ["fails"], "status": "failed"}

    def when_the_interrupt_class_has_no_contract():
        async def it_gives_answer_refused():
            @on(StartReview)
            def ask_unlisted(event: StartReview):  # type: ignore[no-untyped-def]
                return Unlisted(draft=event.title)

            graph = review_graph(ask_unlisted)
            adapter = adapter_of(graph, answers=[])
            first = await started(adapter)
            result = await call(
                adapter,
                "answer",
                {
                    "thread_id": "thread-1",
                    "interrupt_id": open_ids(graph, "thread-1")[0],
                    "answer": {},
                },
            )
            assert first["thread"]["phase"]["unanswerable"] == [
                {"type": "Unlisted", "node": "ask_unlisted"}
            ]
            assert result["outcome"] == "answer_refused"

    def when_the_thread_is_stranded():
        async def it_gives_answer_refused_for_a_question_of_another_step():
            @on(StartReview)
            def ask_approval(event: StartReview) -> ApprovalRequested:
                return ApprovalRequested(draft=event.title)

            @on(StartReview)
            def ask_edit(event: StartReview) -> EditRequested:
                return EditRequested(draft=event.title)

            saver = InMemorySaver()
            review_graph(ask_approval, ask_edit, checkpointer=saver).invoke(
                StartReview(title="old"), config=config_of("t")
            )
            graph = review_graph(ask_approval, checkpointer=saver)
            phase: Any = graph.get_phase(config_of("t"))
            result = await call(
                adapter_of(graph),
                "answer",
                {
                    "thread_id": "t",
                    "interrupt_id": phase.waiting[0].interrupt_id,
                    "answer": {"approved": True},
                },
            )
            assert result["outcome"] == "answer_refused"
            assert result["thread"]["phase"]["status"] == "stranded"
            assert log_length(graph, "t") == 1

    def when_the_answer_does_not_fit():
        async def it_gives_invalid_input_and_keeps_the_question_open():
            graph = review_graph()
            adapter = adapter_of(graph)
            first = await started(adapter)
            interrupt_id = question_of(first)["interrupt_id"]
            result = await call(
                adapter,
                "answer",
                {
                    "thread_id": "thread-1",
                    "interrupt_id": interrupt_id,
                    "answer": {"approved": "yes"},
                },
            )
            assert result == {
                "message": "The answer does not fit the answer_schema of the "
                "question. Fix each line of errors, then call again.",
                "errors": ["$.approved: the schema expects a boolean"],
                "outcome": "invalid_input",
            }
            assert open_ids(graph, "thread-1") == [interrupt_id]

    def when_one_event_class_answers_each_interrupt_class():
        @pytest.fixture
        async def two_questions() -> tuple[MCPAdapter, list[dict[str, Any]]]:
            @on(StartReview)
            def ask_approval(event: StartReview) -> ApprovalRequested:
                return ApprovalRequested(draft=f"{event.title} approval")

            @on(StartReview)
            def ask_edit(event: StartReview) -> EditRequested:
                return EditRequested(draft=f"{event.title} edit")

            answers = [
                Answer(
                    ApprovalRequested,
                    ApprovalInput,
                    lambda q, m: Decided(choice=m.verdict, draft=q.draft),
                ),
                Answer(
                    EditRequested,
                    EditInput,
                    lambda q, m: Decided(choice=m.edit, draft=q.draft),
                ),
            ]
            adapter = adapter_of(
                review_graph(ask_approval, ask_edit),
                answers=answers,
                events=[View.of(Decided)],
            )
            first = await started(adapter)
            return adapter, first["thread"]["phase"]["questions"]

        def it_shows_each_question_its_own_schema(two_questions):
            _, questions = two_questions
            assert [sorted(q["answer_schema"]["properties"]) for q in questions] == [
                ["verdict"],
                ["edit"],
            ]

        async def it_builds_the_one_event_class_from_the_member_of_the_question(
            two_questions,
        ):
            adapter, questions = two_questions
            result = await call(
                adapter,
                "answer",
                {
                    "thread_id": "thread-1",
                    "interrupt_id": questions[1]["interrupt_id"],
                    "answer": {"edit": "shorter"},
                },
            )
            assert result["events"]["events"][-1]["data"] == {
                "choice": "shorter",
                "draft": "Q3 plan edit",
            }


def describe_turn_failure():
    def when_a_handler_raises():
        async def it_gives_turn_failed_that_reports_the_thread_as_failed():
            result = await started(adapter_of(review_graph(fails)))
            assert result["outcome"] == "run_failed"
            assert result["thread"]["phase"] == {"nodes": ["fails"], "status": "failed"}

        async def it_shows_no_error_text(caplog):
            result = await started(adapter_of(review_graph(fails)))
            assert "secret detail" not in str(result)
            assert "secret detail" in caplog.text

        def when_the_host_sends_again():
            async def it_gives_send_refused():
                adapter = adapter_of(review_graph(fails))
                first = await started(adapter)
                result = await call(
                    adapter,
                    "send",
                    {
                        "thread_id": "thread-1",
                        "cursor": first["thread"]["cursor"],
                        "input": {"title": "Q4"},
                    },
                )
                assert result["outcome"] == "send_refused"


async def _waiting(graph: EventGraph) -> tuple[MCPAdapter, dict[str, Any]]:
    adapter = adapter_of(graph)
    return adapter, await started(adapter)


async def _stale_interrupt_id(graph: EventGraph) -> dict[str, Any]:
    adapter, _ = await _waiting(graph)
    arguments = {"thread_id": "thread-1", "interrupt_id": "nope", "answer": {}}
    return await call(adapter, "answer", arguments)


async def _stale_cursor_of_send(graph: EventGraph) -> dict[str, Any]:
    adapter = adapter_of(graph)
    await call(
        adapter, "send", {"thread_id": "thread-1", "cursor": 0, "input": {"title": "a"}}
    )
    arguments = {"thread_id": "thread-1", "cursor": 0, "input": {"title": "b"}}
    return await call(adapter, "send", arguments)


async def _stale_cursor_of_status(graph: EventGraph) -> dict[str, Any]:
    adapter, _ = await _waiting(graph)
    return await call(adapter, "status", {"thread_id": "thread-1", "after": 99})


async def _send_refused(graph: EventGraph) -> dict[str, Any]:
    adapter, _ = await _waiting(graph)
    arguments = {"thread_id": "thread-1", "cursor": 2, "input": {"title": "b"}}
    return await call(adapter, "send", arguments)


async def _answer_refused(graph: EventGraph) -> dict[str, Any]:
    adapter = adapter_of(graph, answers=[], events=[])
    await started(adapter)
    arguments = {
        "thread_id": "thread-1",
        "interrupt_id": open_ids(graph, "thread-1")[0],
        "answer": {},
    }
    return await call(adapter, "answer", arguments)


@on(StartReview)
def ask_unlisted(event: StartReview):  # type: ignore[no-untyped-def]
    return Unlisted(draft=event.title)


REFUSALS = [
    pytest.param(_stale_interrupt_id, (write, ask, complete), id="stale_interrupt_id"),
    pytest.param(_stale_cursor_of_send, (write,), id="stale_cursor of send"),
    pytest.param(
        _stale_cursor_of_status, (write, ask, complete), id="stale_cursor of status"
    ),
    pytest.param(_send_refused, (write, ask, complete), id="send_refused"),
    pytest.param(_answer_refused, (ask_unlisted,), id="answer_refused"),
]


def describe_refusals():
    @pytest.mark.parametrize(("refuse", "handlers"), REFUSALS)
    async def it_holds_the_cursor_and_no_events(refuse, handlers):
        graph = review_graph(*handlers)
        result = await refuse(graph)
        assert result["thread"]["cursor"] == log_length(graph, "thread-1")
        assert "events" not in result

    @pytest.mark.parametrize(("refuse", "handlers"), REFUSALS)
    async def it_stores_nothing(refuse, handlers):
        graph = review_graph(*handlers)
        result = await refuse(graph)
        assert log_length(graph, "thread-1") == result["thread"]["cursor"]


def describe_status():
    def when_no_after_is_given():
        async def it_reads_the_thread_and_an_empty_events_page():
            adapter = adapter_of(review_graph(write))
            await started(adapter)
            result = await call(adapter, "status", {"thread_id": "thread-1"})
            assert result["outcome"] == "read"
            assert result["thread"]["cursor"] == 2
            assert result["events"] == {"events": [], "next": 2, "omitted": 0}

        async def it_takes_no_lock():
            @contextlib.asynccontextmanager
            async def failing_lock(config: Any) -> AsyncIterator[None]:
                pytest.fail("status took the turn lock")
                yield

            adapter = adapter_of(review_graph(write), turn_lock=failing_lock)
            result = await call(adapter, "status", {"thread_id": "t"})
            assert result["thread"]["phase"] == {"status": "not_started"}

    def when_after_is_given():
        async def it_gives_the_shown_events_from_that_index():
            adapter = adapter_of(review_graph(write))
            await started(adapter)
            result = await call(
                adapter, "status", {"thread_id": "thread-1", "after": 0}
            )
            assert shown_types(result) == ["DraftWritten"]

    def when_more_events_exist_than_the_limit():
        async def it_gives_next_and_omitted():
            adapter = adapter_of(review_graph(write))
            await started(adapter, "a")
            await call(
                adapter,
                "send",
                {"thread_id": "thread-1", "cursor": 2, "input": {"title": "b"}},
            )
            result = await call(
                adapter, "status", {"thread_id": "thread-1", "after": 0, "limit": 1}
            )
            assert result["events"]["events"][0]["data"] == {"title": "a"}
            assert (result["events"]["next"], result["events"]["omitted"]) == (2, 1)

    def when_after_is_past_the_end():
        async def it_gives_stale_cursor():
            adapter = adapter_of(review_graph(write))
            await started(adapter)
            result = await call(
                adapter, "status", {"thread_id": "thread-1", "after": 3}
            )
            assert result["outcome"] == "stale_cursor"
            assert result["message"] == "The log has 2 events. Read again with after=0."

    def when_after_is_the_end():
        async def it_gives_an_empty_page():
            adapter = adapter_of(review_graph(write))
            await started(adapter)
            result = await call(
                adapter, "status", {"thread_id": "thread-1", "after": 2}
            )
            assert result["events"] == {"events": [], "next": 2, "omitted": 0}

    def when_the_thread_stopped_on_a_deadline():
        async def it_reports_stopped_for_the_reason_deadline():
            graph = review_graph(write)
            graph.invoke(
                StartReview(title="old"),
                config=config_of("t"),
                deadline=time.monotonic() - 1.0,
            )
            result = await call(adapter_of(graph), "status", {"thread_id": "t"})
            assert result["thread"]["phase"] == {
                "reason": "deadline",
                "status": "stopped",
            }

    def when_an_answer_runs_now():
        async def it_still_shows_the_question():
            gate = Gate()
            adapter = adapter_of(review_graph(write, gated_ask(gate), complete))
            first = await started(adapter)
            arguments = {
                "thread_id": "thread-1",
                "interrupt_id": question_of(first)["interrupt_id"],
                "answer": {"approved": True},
            }
            answering = asyncio.create_task(call(adapter, "answer", arguments))
            await gate.entered.wait()
            result = await call(adapter, "status", {"thread_id": "thread-1"})
            gate.release.set()
            await answering
            assert question_of(result) == question_of(first)


def describe_thread_hook():
    def when_the_hook_gives_the_config():
        async def it_gets_start_send_answer_and_read():
            calls: list[tuple[str, ThreadAction]] = []

            async def recording(thread_id: str, action: ThreadAction) -> Any:
                calls.append((thread_id, action))
                return config_of(thread_id)

            adapter = adapter_of(review_graph(), thread=recording)
            first = await started(adapter)
            await call(
                adapter,
                "answer",
                {
                    "thread_id": "thread-1",
                    "interrupt_id": question_of(first)["interrupt_id"],
                    "answer": {"approved": True},
                },
            )
            await call(
                adapter,
                "send",
                {"thread_id": "thread-1", "cursor": 0, "input": {"title": "b"}},
            )
            await call(adapter, "status", {"thread_id": "thread-1"})
            assert calls == [
                ("thread-1", ThreadAction.START),
                ("thread-1", ThreadAction.ANSWER),
                ("thread-1", ThreadAction.SEND),
                ("thread-1", ThreadAction.READ),
            ]

        async def it_runs_before_any_read_of_the_thread():
            order: list[str] = []

            class RecordingSaver(InMemorySaver):
                async def aget_tuple(self, config: Any) -> Any:
                    order.append("read")
                    return await super().aget_tuple(config)

            async def recording(thread_id: str, action: ThreadAction) -> Any:
                order.append("hook")
                return config_of(thread_id)

            graph = review_graph(write, checkpointer=RecordingSaver())
            await call(
                adapter_of(graph, thread=recording), "status", {"thread_id": "thread-1"}
            )
            assert order[0] == "hook"
            assert "read" in order

    def when_the_hook_refuses():
        async def it_gives_thread_refused_that_holds_no_thread_data():
            async def refusing(thread_id: str, action: ThreadAction) -> Any:
                raise ThreadRefusedError("This thread is not available.")

            graph = review_graph(write)
            graph.invoke(StartReview(title="secret"), config=config_of("t"))
            result = await call(
                adapter_of(graph, thread=refusing), "status", {"thread_id": "t"}
            )
            assert result == {
                "message": "This thread is not available.",
                "outcome": "thread_refused",
            }

    def when_the_hook_returns_the_config_of_another_thread():
        async def it_raises_value_error_that_names_both_ids():
            async def other(thread_id: str, action: ThreadAction) -> Any:
                return config_of("other")

            adapter = adapter_of(review_graph(write), thread=other)
            with pytest.raises(
                ValueError,
                match="thread= got the thread id 't' and returned a config for 'other'",
            ):
                await adapter.status("t")

        async def it_reaches_the_host_as_a_tool_error():
            async def other(thread_id: str, action: ThreadAction) -> Any:
                return config_of("other")

            adapter = adapter_of(review_graph(write), thread=other)
            with pytest.raises(ToolError, match="returned a config for 'other'"):
                await call(adapter, "status", {"thread_id": "t"})

    def when_the_hook_returns_a_config_that_names_no_thread_id():
        async def it_raises_value_error():
            async def empty(thread_id: str, action: ThreadAction) -> Any:
                return {"configurable": {}}

            adapter = adapter_of(review_graph(write), thread=empty)
            with pytest.raises(ValueError, match="returned a config for None"):
                await adapter.status("t")

    def when_the_hook_is_not_an_async_function():
        async def it_raises_type_error_that_names_the_argument():
            def sync(thread_id: str, action: ThreadAction) -> Any:
                return config_of(thread_id)

            adapter = adapter_of(review_graph(write), thread=sync)
            with pytest.raises(
                TypeError,
                match=r"^thread= returned dict, not an awaitable\. thread= must be "
                r"an async function\.$",
            ):
                await adapter.status("t")

    def when_the_hook_returns_no_mapping():
        async def it_raises_type_error_that_names_the_argument():
            async def text(thread_id: str, action: ThreadAction) -> Any:
                return thread_id

            adapter = adapter_of(review_graph(write), thread=text)
            with pytest.raises(
                TypeError,
                match=r"^thread= returned str, not a mapping\. Return a config such "
                r"as \{'configurable': \{'thread_id': thread_id\}\}\.$",
            ):
                await adapter.status("t")


def describe_new_thread_id():
    def when_it_is_not_an_async_function():
        async def it_raises_type_error_that_names_the_argument():
            adapter = adapter_of(review_graph(write), new_thread_id=lambda: "t")
            with pytest.raises(
                TypeError,
                match=r"^new_thread_id= returned str, not an awaitable\. "
                r"new_thread_id= must be an async function\.$",
            ):
                await adapter.start({"title": "Q3"})


def describe_turn_lock():
    def when_it_returns_no_async_context_manager():
        async def it_raises_type_error_that_names_the_argument():
            @contextlib.contextmanager
            def sync_lock(config: Any) -> Any:
                yield

            adapter = adapter_of(review_graph(write), turn_lock=sync_lock)
            with pytest.raises(
                TypeError,
                match=r"^turn_lock= returned _GeneratorContextManager, not an async "
                r"context manager\. Return one, for example from a function with "
                r"@contextlib\.asynccontextmanager\.$",
            ):
                await adapter.start({"title": "Q3"})

    def when_the_caller_cancels_a_call_that_holds_the_lock():
        @pytest.fixture
        async def cancelled() -> tuple[list[bool], Any, MCPAdapter]:
            gate = Gate()
            ran: list[bool] = []
            lock = EventLoopTurnLock()

            @on(ApprovalSubmitted)
            async def complete(event: ApprovalSubmitted) -> ReviewCompleted:
                gate.entered.set()
                await gate.release.wait()
                ran.append(event.approved)
                return ReviewCompleted(approved=event.approved)

            adapter = adapter_of(review_graph(write, ask, complete), turn_lock=lock)
            first = await adapter.start({"title": "Q3"})
            question = first.thread.phase.questions[0]  # type: ignore[union-attr]
            answering = asyncio.create_task(
                adapter.answer("thread-1", question.interrupt_id, {"approved": True})
            )
            await gate.entered.wait()
            answering.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await answering
            gate.release.set()
            async with asyncio.timeout(5), lock(config_of("thread-1")):
                pass
            return ran, answering, adapter

        def it_raises_cancelled_error_to_the_caller(cancelled):
            _, answering, _ = cancelled
            assert answering.cancelled()

        async def it_runs_the_turn_to_its_end_one_time(cancelled):
            ran, _, adapter = cancelled
            result = await adapter.status("thread-1")
            assert ran == [True]
            assert to_wire(result)["thread"]["phase"] == {"status": "settled"}


def describe_progress():
    def when_a_progress_function_is_given():
        async def _progress_of(adapter: MCPAdapter) -> list[tuple[float, Any, Any]]:
            seen: list[tuple[float, Any, Any]] = []

            async def handler(progress: float, total: Any, message: Any) -> None:
                seen.append((progress, total, message))

            await call(
                adapter, "start", {"input": {"title": "Q3"}}, progress_handler=handler
            )
            return seen

        async def it_reports_one_step_per_stream_item():
            graph = review_graph(write)
            seen = await _progress_of(adapter_of(graph))
            assert [step for step, _, _ in seen] == [1.0, 2.0]
            assert log_length(graph, "thread-1") == 2

        async def it_names_only_an_event_whose_class_has_a_view():
            seen = await _progress_of(adapter_of(review_graph(write)))
            assert seen == [(1.0, None, None), (2.0, None, "DraftWritten")]

    def when_no_progress_function_is_given():
        async def it_runs_the_turn():
            result = await adapter_of(review_graph(write)).start({"title": "Q3"})
            assert result.outcome == "ran"

    def when_the_progress_function_raises():
        @pytest.fixture
        async def raising() -> tuple[list[float], Any]:
            calls: list[float] = []

            async def progress(step: float, total: Any, message: Any) -> None:
                calls.append(step)
                raise RuntimeError("the progress channel is closed")

            result = await adapter_of(review_graph(write)).start(
                {"title": "Q3"}, progress=progress
            )
            return calls, result

        def it_still_gives_turn_ran(raising):
            _, result = raising
            assert result.outcome == "ran"

        def it_calls_the_function_no_more(raising):
            calls, _ = raising
            assert calls == [1]


def describe_arguments():
    def when_the_arguments_do_not_fit_the_tool():
        @pytest.mark.parametrize(
            ("tool", "arguments", "line"),
            [
                pytest.param(
                    "status",
                    {"thread_id": "t", "zzz": 1},
                    "$.zzz: Extra inputs are not permitted",
                    id="unknown key",
                ),
                pytest.param(
                    "status", {}, "$.thread_id: Field required", id="missing thread_id"
                ),
                pytest.param(
                    "send",
                    {"thread_id": "t", "cursor": "2", "input": {"title": "a"}},
                    "$.cursor: Input should be a valid integer",
                    id="cursor as a string",
                ),
                pytest.param(
                    "send",
                    {"thread_id": "t", "cursor": -1, "input": {"title": "a"}},
                    "$.cursor: Input should be greater than or equal to 0",
                    id="negative cursor",
                ),
                pytest.param(
                    "status",
                    {"thread_id": "t", "limit": 201},
                    "$.limit: Input should be less than or equal to 200",
                    id="limit above the maximum",
                ),
                pytest.param(
                    "status",
                    {"thread_id": "t", "limit": 0},
                    "$.limit: Input should be greater than or equal to 1",
                    id="limit zero",
                ),
                pytest.param(
                    "status",
                    {"thread_id": "t", "after": -1},
                    "$.after: Input should be greater than or equal to 0",
                    id="negative after",
                ),
                pytest.param(
                    "answer",
                    {"thread_id": "t", "interrupt_id": "i", "answer": []},
                    "$.answer: Input should be a valid dictionary",
                    id="answer as a list",
                ),
            ],
        )
        async def it_gives_invalid_input_before_the_thread_hook(tool, arguments, line):
            actions: list[ThreadAction] = []

            async def recording(thread_id: str, action: ThreadAction) -> Any:
                actions.append(action)
                return config_of(thread_id)

            result = await call(
                adapter_of(review_graph(write), thread=recording), tool, arguments
            )
            assert result == {
                "message": "The arguments do not fit the schema of the tool. Fix "
                "each line of errors, then call again.",
                "errors": [line],
                "outcome": "invalid_input",
            }
            assert actions == []

    def when_the_input_holds_many_unknown_keys():
        async def it_gives_twenty_lines_and_the_count_of_the_rest():
            keys = {f"k{n:02}": 1 for n in range(30)}
            result = await call(
                adapter_of(review_graph(write)),
                "send",
                {"thread_id": "t", "cursor": 0, "input": {"title": "a", **keys}},
            )
            assert len(result["errors"]) == 21
            assert result["errors"][19] == "$.k19: the schema names no such key"
            assert result["errors"][20] == "10 more lines are not shown."

    def when_the_input_holds_a_long_key():
        async def it_cuts_the_line():
            result = await call(
                adapter_of(review_graph(write)),
                "send",
                {"thread_id": "t", "cursor": 0, "input": {"title": "a", "k" * 5000: 1}},
            )
            (line,) = result["errors"]
            assert len(line) == 200
            assert line == "$." + "k" * 192 + " (cut)"

    def when_an_error_line_is_a_little_longer_than_the_limit():
        async def it_cuts_the_line():
            result = await call(
                adapter_of(review_graph(write)),
                "send",
                {"thread_id": "t", "cursor": 0, "input": {"title": "a", "k" * 170: 1}},
            )
            (line,) = result["errors"]
            assert len(line) == 200
            assert line.endswith(" (cut)")

    def when_a_string_holds_a_lone_surrogate():
        @pytest.mark.parametrize(
            ("arguments", "line"),
            [
                pytest.param(
                    {"thread_id": "t", "cursor": 0, "input": {"title": "ok\ud800"}},
                    "$.input.title: the string holds a lone surrogate",
                    id="in a value",
                ),
                pytest.param(
                    {"thread_id": "t\ud800", "cursor": 0, "input": {"title": "a"}},
                    "$.thread_id: the string holds a lone surrogate",
                    id="in the thread id",
                ),
            ],
        )
        async def it_gives_invalid_input(arguments, line):
            result = await call(adapter_of(review_graph(write)), "send", arguments)
            assert result["errors"] == [line]

        def when_the_surrogate_is_in_a_key():
            async def it_gives_invalid_input():
                (send,) = [
                    tool
                    for tool in adapter_of(review_graph(write)).tools
                    if tool.name == "review_send"
                ]
                arguments = {"thread_id": "t", "cursor": 0, "input": {"ti\udc00": "a"}}
                result = await send.run(arguments)
                assert result.structured_content["errors"] == [
                    "$.input.ti\\udc00: the key holds a lone surrogate"
                ]


def describe_EventLoopTurnLock():
    async def it_lets_two_threads_run_at_the_same_time():
        lock = EventLoopTurnLock()
        async with lock(config_of("a")):
            async with asyncio.timeout(1):
                async with lock(config_of("b")):
                    pass

    async def it_makes_a_second_call_of_one_thread_wait():
        lock = EventLoopTurnLock()
        entered: list[str] = []

        async def second() -> None:
            async with lock(config_of("a")):
                entered.append("second")

        async with lock(config_of("a")):
            task = asyncio.create_task(second())
            await asyncio.sleep(0.01)
            assert entered == []
        await task
        assert entered == ["second"]


class QueuedTurns:
    """A runner that runs each turn in its own task and yields through a queue."""

    def __init__(self, graph: EventGraph) -> None:
        self.graph = graph

    def astream_events(self, seed: Event, *, config: Any) -> AsyncIterator[object]:
        return self._through_queue(self.graph.astream_events(seed, config=config))

    def astream_resume(
        self, value: Mapping[str, Event], *, config: Any
    ) -> AsyncIterator[object]:
        return self._through_queue(self.graph.astream_resume(value, config=config))

    async def _through_queue(
        self, stream: AsyncIterator[object]
    ) -> AsyncIterator[object]:
        queue: asyncio.Queue[object] = asyncio.Queue()
        done = object()

        async def pump() -> None:
            async for item in stream:
                await queue.put(item)
            await queue.put(done)

        task = asyncio.create_task(pump())
        while (item := await queue.get()) is not done:
            yield item
        await task


def describe_turns():
    def when_the_turn_runs_through_a_queue():
        async def it_gives_the_results_of_the_in_process_path():
            graph = review_graph()
            queued = adapter_of(graph, turns=QueuedTurns(graph))
            direct = adapter_of(review_graph())
            results = []
            for adapter in (queued, direct):
                first = await started(adapter)
                arguments = {
                    "thread_id": "thread-1",
                    "interrupt_id": question_of(first)["interrupt_id"],
                    "answer": {"approved": True},
                }
                second = await call(adapter, "answer", arguments)
                results.append(
                    (first["events"], second["events"], second["thread"]["phase"])
                )
            assert results[0] == results[1]

        async def it_still_gives_stale_interrupt_id_for_a_repeated_answer():
            graph = review_graph()
            adapter = adapter_of(graph, turns=QueuedTurns(graph))
            first = await started(adapter)
            arguments = {
                "thread_id": "thread-1",
                "interrupt_id": question_of(first)["interrupt_id"],
                "answer": {"approved": True},
            }
            await call(adapter, "answer", arguments)
            second = await call(adapter, "answer", arguments)
            assert second["outcome"] == "stale_interrupt_id"

        async def it_still_calls_the_thread_hook():
            actions: list[ThreadAction] = []

            async def recording(thread_id: str, action: ThreadAction) -> Any:
                actions.append(action)
                return config_of(thread_id)

            graph = review_graph(write)
            adapter = adapter_of(graph, turns=QueuedTurns(graph), thread=recording)
            await started(adapter)
            assert actions == [ThreadAction.START]

        async def it_holds_the_turn_lock_while_the_queue_runs_the_turn():
            held: list[bool] = []
            state = {"held": False}

            @contextlib.asynccontextmanager
            async def recording_lock(config: Any) -> AsyncIterator[None]:
                state["held"] = True
                try:
                    yield
                finally:
                    state["held"] = False

            @on(StartReview)
            def draft(event: StartReview) -> DraftWritten:
                held.append(state["held"])
                return DraftWritten(title=event.title)

            graph = review_graph(draft)
            adapter = adapter_of(
                graph, turns=QueuedTurns(graph), turn_lock=recording_lock
            )
            await started(adapter)
            assert held == [True]

    def when_the_runner_records_its_arguments():
        async def it_passes_no_deadline():
            received: list[dict[str, Any]] = []

            class RecordingTurns:
                def __init__(self, graph: EventGraph) -> None:
                    self.graph = graph

                def astream_events(self, seed: Event, **kwargs: Any) -> Any:
                    received.append(kwargs)
                    return self.graph.astream_events(seed, **kwargs)

                def astream_resume(self, value: Any, **kwargs: Any) -> Any:
                    received.append(kwargs)
                    return self.graph.astream_resume(value, **kwargs)

            graph = review_graph()
            adapter = adapter_of(graph, turns=RecordingTurns(graph))
            first = await started(adapter)
            await call(
                adapter,
                "answer",
                {
                    "thread_id": "thread-1",
                    "interrupt_id": question_of(first)["interrupt_id"],
                    "answer": {"approved": True},
                },
            )
            assert received == [
                {"config": config_of("thread-1")},
                {"config": config_of("thread-1")},
            ]

    def when_the_stream_raises_in_the_middle_of_a_run():
        def when_the_runner_waits_for_the_run_to_end():
            async def it_gives_turn_failed_that_reports_the_thread_after_the_run():
                recorded: list[int] = []

                class WaitingThenRaising(QueuedTurns):
                    async def _through_queue(
                        self, stream: AsyncIterator[object]
                    ) -> AsyncIterator[object]:
                        async def drain() -> None:
                            async for _ in stream:
                                await asyncio.sleep(0)

                        task = asyncio.create_task(drain())
                        yield "first item"
                        await task
                        recorded.append(log_length(graph, "thread-1"))
                        raise RuntimeError("the queue closed")

                graph = review_graph()
                adapter = adapter_of(graph, turns=WaitingThenRaising(graph))
                first = await call(
                    adapter_of(graph), "start", {"input": {"title": "Q3"}}
                )
                result = await call(
                    adapter,
                    "answer",
                    {
                        "thread_id": "thread-1",
                        "interrupt_id": question_of(first)["interrupt_id"],
                        "answer": {"approved": True},
                    },
                )
                assert result["outcome"] == "run_failed"
                assert result["thread"]["phase"] == {"status": "settled"}
                assert result["thread"]["cursor"] == recorded[0]


def describe_operations():
    def describe_start():
        def when_no_minter_is_given():
            async def it_raises_runtime_error():
                adapter = adapter_of(review_graph(), new_thread_id=None)
                with pytest.raises(
                    RuntimeError, match="start\\(\\) needs new_thread_id="
                ):
                    await adapter.start({"title": "Q3"})

    def describe_status():
        def when_a_value_is_out_of_range():
            @pytest.mark.parametrize(
                ("after", "limit"), [(-1, 50), (None, 0), (None, 201)]
            )
            async def it_raises_value_error(after, limit):
                adapter = adapter_of(review_graph(write))
                with pytest.raises(ValueError, match="status\\(\\) takes"):
                    await adapter.status("t", after=after, limit=limit)
