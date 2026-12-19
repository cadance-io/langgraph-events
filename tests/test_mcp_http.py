"""Tests for `MCPAdapter` over a real HTTP transport.

Each test serves a real fastmcp server with uvicorn on a free local port, and
calls it with the fastmcp client over streamable HTTP. The server holds the
tools of a real `EventGraph` with a checkpointer.
"""

import asyncio
import contextlib
import itertools
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pytest
import uvicorn
from fastmcp import Client, FastMCP
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.server.auth import StaticTokenVerifier
from fastmcp.server.dependencies import get_access_token
from langgraph.checkpoint.memory import InMemorySaver
from starlette.applications import Starlette
from starlette.routing import Mount

from langgraph_events import (
    EventGraph,
    IntegrationEvent,
    Interrupted,
    Settled,
    Waiting,
    on,
)
from langgraph_events.mcp import (
    Answer,
    Entry,
    EventLoopTurnLock,
    MCPAdapter,
    ThreadAction,
    ThreadRefusedError,
    View,
)
from langgraph_events.serde import NamespaceAwareSerde

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from starlette.types import ASGIApp

# --- The document review domain ------------------------------------------------


class StartReview(IntegrationEvent):
    title: str


class DraftWritten(IntegrationEvent):
    title: str


class ApprovalRequested(Interrupted):
    draft: str = ""


class ApprovalSubmitted(IntegrationEvent):
    approved: bool


class ReviewCompleted(IntegrationEvent):
    approved: bool


@on(StartReview)
def write(event: StartReview) -> DraftWritten:
    return DraftWritten(title=event.title)


@dataclass
class Gate:
    """Signals that make the handler of an answer wait until the test releases it."""

    entered: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)
    release_rejected: asyncio.Event = field(default_factory=asyncio.Event)
    answers: list[bool] = field(default_factory=list)


def gated_complete(gate: Gate) -> Any:
    """A handler of the answer that records the answer, then waits on *gate*.

    An approval waits for `release`. A rejection waits for `release_rejected`.
    """

    @on(ApprovalSubmitted)
    async def complete(event: ApprovalSubmitted) -> ReviewCompleted:
        gate.answers.append(event.approved)
        gate.entered.set()
        await (gate.release if event.approved else gate.release_rejected).wait()
        return ReviewCompleted(approved=event.approved)

    return complete


@on(DraftWritten)
def ask(event: DraftWritten) -> ApprovalRequested:
    return ApprovalRequested(draft=event.title)


NAME = "review"
TOKENS = {
    "token-a": {"client_id": "principal-a", "scopes": []},
    "token-b": {"client_id": "principal-b", "scopes": []},
}

# --- Helpers ---------------------------------------------------------------------


@dataclass
class Owners:
    """A `thread=` hook that scopes each thread to the principal that started it.

    It reads the principal from the access token of the request. A call with no
    access token is refused, because the hook must not make up a principal.
    """

    by_thread: dict[str, str] = field(default_factory=dict)

    async def __call__(self, thread_id: str, action: ThreadAction) -> Any:
        token = get_access_token()
        if token is None:
            raise ThreadRefusedError("The call has no access token.")
        if action is ThreadAction.START:
            self.by_thread[thread_id] = token.client_id
        elif self.by_thread.get(thread_id) != token.client_id:
            raise ThreadRefusedError("No thread with this id.")
        return {"configurable": {"thread_id": thread_id}}


def minter() -> Any:
    counter = itertools.count(1)

    async def new_thread_id() -> str:
        return f"thread-{next(counter)}"

    return new_thread_id


async def any_caller(thread_id: str, action: ThreadAction) -> Any:
    """A `thread=` hook for a test that calls the methods with no request."""
    return {"configurable": {"thread_id": thread_id}}


def adapter_of(gate: Gate, thread: Any = None) -> tuple[MCPAdapter, EventGraph]:
    graph = EventGraph(
        [write, ask, gated_complete(gate)],
        checkpointer=InMemorySaver(serde=NamespaceAwareSerde()),
    )
    adapter = MCPAdapter(
        graph,
        name=NAME,
        entry=Entry.of(StartReview),
        answers=[Answer.of(ApprovalRequested, ApprovalSubmitted)],
        events=[View.of(DraftWritten), View.of(ReviewCompleted)],
        thread=Owners() if thread is None else thread,
        turn_lock=EventLoopTurnLock(),
        new_thread_id=minter(),
    )
    return adapter, graph


def server_of(adapter: MCPAdapter) -> FastMCP:
    return FastMCP(
        "reviews",
        auth=StaticTokenVerifier(TOKENS),
        tools=adapter.tools,
        on_duplicate="error",
    )


def app_of(
    adapter: MCPAdapter, *, stateless: bool, stopping: asyncio.Event | None = None
) -> Starlette:
    """The docs form: the MCP app under a parent app, with the parent lifespan.

    With *stopping*, the parent lifespan sets it at shutdown, then waits for the
    turns of *adapter*.
    """
    mcp_app = server_of(adapter).http_app(path="/", stateless_http=stateless)

    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        async with mcp_app.lifespan(app):
            yield
        if stopping is not None:
            stopping.set()
            await adapter.wait_for_turns()

    return Starlette(routes=[Mount("/mcp", app=mcp_app)], lifespan=lifespan)


@dataclass
class Served:
    url: str
    task: asyncio.Task[None]
    server: uvicorn.Server

    def client(self, principal: str = "a") -> Client[StreamableHttpTransport]:
        """A client that sends the bearer token of *principal*."""
        return Client(StreamableHttpTransport(self.url, auth=f"token-{principal}"))


@contextlib.asynccontextmanager
async def served(app: ASGIApp) -> AsyncIterator[Served]:
    """Serve *app* with uvicorn on a free local port, then stop it."""
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning")
    )
    task = asyncio.create_task(server.serve())
    while not server.started:
        if task.done():
            task.result()
        await asyncio.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        yield Served(f"http://127.0.0.1:{port}/mcp/", task, server)
    finally:
        server.should_exit = True
        await task


async def call(client: Client[Any], tool: str, **arguments: Any) -> dict[str, Any]:
    result = await client.call_tool(f"{NAME}_{tool}", arguments)
    content: dict[str, Any] = result.structured_content
    return content


async def started(client: Client[Any]) -> dict[str, Any]:
    result = await call(client, "start", input={"title": "Q3 plan"})
    thread: dict[str, Any] = result["thread"]
    return thread


async def ended(client: Client[Any], thread_id: str) -> dict[str, Any]:
    """The first `status` result whose phase is not `waiting` or `unfinished`."""
    async with asyncio.timeout(5):
        while True:
            read = await call(client, "status", thread_id=thread_id, after=0)
            if read["thread"]["phase"]["status"] not in ("waiting", "unfinished"):
                return read
            await asyncio.sleep(0.05)


def interrupt_id_of(thread: dict[str, Any]) -> str:
    interrupt_id: str = thread["phase"]["questions"][0]["interrupt_id"]
    return interrupt_id


async def cancelled_answer(client: Client[Any], thread: dict[str, Any]) -> None:
    """Send an answer, and stop the wait for its result with a client timeout."""
    with pytest.raises(Exception, match=r"(?i)timed out"):
        await client.call_tool(
            f"{NAME}_answer",
            {
                "thread_id": thread["thread_id"],
                "interrupt_id": interrupt_id_of(thread),
                "answer": {"approved": True},
            },
            timeout=0.5,
        )


# --- Tests -----------------------------------------------------------------------


@pytest.fixture(params=[True, False], ids=["stateless", "stateful"])
def stateless(request: pytest.FixtureRequest) -> bool:
    mode: bool = request.param
    return mode


def describe_streamable_http():
    def when_the_host_waits_for_each_result():
        async def it_runs_a_start_and_an_answer(stateless: bool):
            gate = Gate()
            gate.release.set()
            adapter, _ = adapter_of(gate)
            async with served(app_of(adapter, stateless=stateless)) as http:
                async with http.client() as client:
                    thread = await started(client)
                    answered = await call(
                        client,
                        "answer",
                        thread_id=thread["thread_id"],
                        interrupt_id=interrupt_id_of(thread),
                        answer={"approved": True},
                    )

            assert thread["phase"]["status"] == "waiting"
            assert answered["outcome"] == "ran"
            assert answered["thread"]["phase"]["status"] == "settled"
            assert [e["type"] for e in answered["events"]["events"]] == [
                "ReviewCompleted"
            ]

        async def it_sends_one_progress_notification_per_event(stateless: bool):
            adapter, _ = adapter_of(Gate())
            notes: list[tuple[float, str | None]] = []

            async def on_progress(
                progress: float, total: float | None, message: str | None
            ) -> None:
                notes.append((progress, message))

            async with served(app_of(adapter, stateless=stateless)) as http:
                async with http.client() as client:
                    await client.call_tool(
                        f"{NAME}_start",
                        {"input": {"title": "Q3 plan"}},
                        progress_handler=on_progress,
                    )

            assert notes == [(1.0, None), (2.0, "DraftWritten")]

    def when_the_host_stops_waiting_for_an_answer():
        async def it_runs_the_turn_to_its_end_one_time(stateless: bool):
            gate = Gate()
            adapter, _ = adapter_of(gate)
            async with served(app_of(adapter, stateless=stateless)) as http:
                async with http.client() as client:
                    thread = await started(client)
                    await cancelled_answer(client, thread)
                    gate.release.set()
                    read = await ended(client, thread["thread_id"])

            assert gate.answers == [True]
            assert read["thread"]["phase"]["status"] == "settled"
            assert [e["type"] for e in read["events"]["events"]] == [
                "DraftWritten",
                "ReviewCompleted",
            ]

        async def it_gives_a_second_answer_stale_interrupt_id(stateless: bool):
            gate = Gate()
            adapter, _ = adapter_of(gate)
            async with served(app_of(adapter, stateless=stateless)) as http:
                async with http.client() as client:
                    thread = await started(client)
                    await cancelled_answer(client, thread)
                    second = asyncio.create_task(
                        call(
                            client,
                            "answer",
                            thread_id=thread["thread_id"],
                            interrupt_id=interrupt_id_of(thread),
                            answer={"approved": False},
                        )
                    )
                    await asyncio.sleep(0.2)
                    gate.release.set()
                    result = await second

            assert result["outcome"] == "stale_interrupt_id"
            assert gate.answers == [True]


def describe_auth():
    def when_two_principals_call():
        async def it_scopes_each_to_its_threads():
            gate = Gate()
            gate.release.set()
            adapter, _ = adapter_of(gate)
            async with served(app_of(adapter, stateless=True)) as http:
                async with http.client("a") as a, http.client("b") as b:
                    of_a = await started(a)
                    of_b = await started(b)
                    read_a = await call(a, "status", thread_id=of_a["thread_id"])
                    read_b = await call(b, "status", thread_id=of_b["thread_id"])

            assert of_a["thread_id"] != of_b["thread_id"]
            assert read_a["outcome"] == "read"
            assert read_b["outcome"] == "read"

    def when_a_principal_names_the_thread_of_another():
        async def it_returns_thread_refused_that_holds_no_thread_data():
            gate = Gate()
            gate.release.set()
            adapter, graph = adapter_of(gate)
            async with served(app_of(adapter, stateless=True)) as http:
                async with http.client("a") as a, http.client("b") as b:
                    thread = await started(a)
                    answered = await call(
                        b,
                        "answer",
                        thread_id=thread["thread_id"],
                        interrupt_id=interrupt_id_of(thread),
                        answer={"approved": True},
                    )

            assert answered == {
                "outcome": "thread_refused",
                "message": "No thread with this id.",
            }
            assert gate.answers == []
            phase = graph.get_phase(
                {"configurable": {"thread_id": thread["thread_id"]}}
            )
            assert isinstance(phase, Waiting)
            assert phase.interrupts[0].interrupt_id == interrupt_id_of(thread)

    def when_the_call_has_no_access_token():
        async def it_returns_thread_refused():
            adapter, _ = adapter_of(Gate())
            async with Client(server_of(adapter)) as client:
                result = await call(client, "start", input={"title": "Q3 plan"})

            assert result == {
                "outcome": "thread_refused",
                "message": "The call has no access token.",
            }


def describe_wait_for_turns():
    def when_no_turn_runs():
        async def it_returns():
            adapter, _ = adapter_of(Gate())

            await asyncio.wait_for(adapter.wait_for_turns(), timeout=1)

    def when_a_cancelled_call_left_its_turn_running():
        async def it_returns_after_the_turn_ends():
            gate = Gate()
            adapter, graph = adapter_of(gate)
            async with served(app_of(adapter, stateless=True)) as http:
                async with http.client() as client:
                    thread = await started(client)
                    await cancelled_answer(client, thread)
                    await gate.entered.wait()
                    waiting = asyncio.create_task(adapter.wait_for_turns())
                    await asyncio.sleep(0.1)
                    still_waiting = not waiting.done()
                    gate.release.set()
                    await waiting

            assert still_waiting
            phase = graph.get_phase(
                {"configurable": {"thread_id": thread["thread_id"]}}
            )
            assert isinstance(phase, Settled)

    def when_a_turn_starts_while_it_waits():
        async def it_waits_for_that_turn_too():
            gate = Gate()
            adapter, _ = adapter_of(gate, thread=any_caller)
            threads = []
            for _ in range(2):
                result: Any = await adapter.start({"title": "Q3 plan"})
                threads.append(result.thread)
            first = asyncio.create_task(
                adapter.answer(
                    threads[0].thread_id,
                    threads[0].phase.questions[0].interrupt_id,
                    {"approved": True},
                )
            )
            await gate.entered.wait()
            waiting = asyncio.create_task(adapter.wait_for_turns())
            await asyncio.sleep(0)
            second = asyncio.create_task(
                adapter.answer(
                    threads[1].thread_id,
                    threads[1].phase.questions[0].interrupt_id,
                    {"approved": False},
                )
            )
            while len(gate.answers) < 2:
                await asyncio.sleep(0.01)
            gate.release.set()
            await first
            await asyncio.sleep(0.1)
            still_waiting = not waiting.done()
            gate.release_rejected.set()
            await second
            await waiting

            assert still_waiting

    def when_the_server_stops_during_a_turn():
        async def it_ends_the_turn_before_the_server_stops():
            gate = Gate()
            stopping = asyncio.Event()
            adapter, graph = adapter_of(gate)
            app = app_of(adapter, stateless=True, stopping=stopping)
            async with served(app) as http:
                async with http.client() as client:
                    thread = await started(client)
                    await cancelled_answer(client, thread)
                http.server.should_exit = True
                await stopping.wait()
                await asyncio.sleep(0.1)
                stopped_early = http.task.done()
                gate.release.set()
                await http.task

            assert not stopped_early
            phase = graph.get_phase(
                {"configurable": {"thread_id": thread["thread_id"]}}
            )
            assert isinstance(phase, Settled)
