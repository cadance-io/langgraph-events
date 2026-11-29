"""Shared fixtures and event classes for the test suite."""

import contextlib
import dataclasses
import uuid
from typing import TYPE_CHECKING, Any, TypeVar
from unittest import mock

import pytest
from langgraph.checkpoint.memory import MemorySaver

from langgraph_events import (
    Command,
    DomainEvent,
    Event,
    EventGraph,
    IntegrationEvent,
    Interrupted,
    Namespace,
    ScalarReducer,
    on,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Iterator

# Registers the ``postgres_store`` fixture for every test module.
pytest_plugins = ("_live_set_fixtures",)

_T = TypeVar("_T")


class LoadCountingSaver(MemorySaver):
    """A ``MemorySaver`` that counts each async checkpoint load."""

    def __init__(self) -> None:
        super().__init__()
        self.loads = 0

    async def aget_tuple(self, config: Any) -> Any:
        self.loads += 1
        return await super().aget_tuple(config)

    async def count_loads(self, run: Awaitable[_T]) -> tuple[_T, int]:
        """Await *run*. Return its result and the number of loads it did."""
        before = self.loads
        result = await run
        return result, self.loads - before


# ---------------------------------------------------------------------------
# Reusable event classes (used across multiple test files)
# ---------------------------------------------------------------------------


class Started(IntegrationEvent):
    data: str = ""


class Processed(IntegrationEvent):
    data: str = ""


class Ended(IntegrationEvent):
    result: str = ""


class MessageReceived(IntegrationEvent):
    text: str = ""


class MessageSent(IntegrationEvent):
    text: str = ""


class Completed(IntegrationEvent):
    result: str = ""


class Counted(IntegrationEvent):
    n: int = 0


class ApprovalRequested(Interrupted):
    draft: str = ""


class ReviewApproved(IntegrationEvent):
    """Resume value that answers an ``ApprovalRequested``."""


@on(Started)
def to_processed(event: Started) -> Processed:
    return Processed(data=event.data)


@on(Counted)
def count_to_twenty(event: Counted) -> Counted | Ended:
    """Run 20 rounds, about 40 supersteps: more than LangGraph's default of 25."""
    if event.n >= 20:
        return Ended(result="counted")
    return Counted(n=event.n + 1)


# Canonical namespace used by test_invariant.py / test_namespace.py /
# test_reducer_namespace.py. The ``current_status`` reducer demonstrates
# the declarative namespace-reducer form — auto-named "current_status",
# auto-scoped to Order, auto-discovered by any EventGraph that has a
# handler subscribed to an Order event.
class Order(Namespace):
    current_status = ScalarReducer[Event, str](
        event_type=Event,
        fn=lambda e: (
            "shipped"
            if type(e).__name__ == "Shipped"
            else "placed"
            if type(e).__name__ == "Placed"
            else "rejected"
            if type(e).__name__ == "Rejected"
            else None
        ),
    )

    class Place(Command):
        customer_id: str = ""

        class Placed(DomainEvent):
            order_id: str = ""

        class Rejected(DomainEvent):
            reason: str = ""

        def place(self) -> Order.Place.Placed | Order.Place.Rejected:
            if self.customer_id == "banned":
                return Order.Place.Rejected(reason="banned")
            return Order.Place.Placed(order_id="o1")

    class Shipped(DomainEvent):
        tracking: str = ""


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def postgres_server() -> Iterator[str]:
    """The URL of a Postgres server in a container, shared by the session.

    Each test that needs it skips when no Docker daemon answers.
    """
    import docker  # a dependency of testcontainers

    try:
        docker.from_env().ping()
    except docker.errors.DockerException as error:
        pytest.skip(f"the Postgres tests need a Docker daemon: {error}")
    from testcontainers.community.postgres import PostgresContainer

    with PostgresContainer("postgres:16-alpine", driver=None) as container:
        yield container.get_connection_url()


@pytest.fixture
def bare_postgres_url(postgres_server: str) -> str:
    """The URL of a new database that holds no table, as before any
    ``setup()`` of a saver."""
    import psycopg

    name = f"lge_{uuid.uuid4().hex}"
    with psycopg.connect(postgres_server, autocommit=True) as conn:
        conn.execute(f"CREATE DATABASE {name}")  # type: ignore[arg-type]
    return f"{postgres_server.rsplit('/', 1)[0]}/{name}"


@pytest.fixture
def postgres_url(bare_postgres_url: str) -> str:
    """The URL of a new empty database that holds the checkpoint tables."""
    from langgraph.checkpoint.postgres import PostgresSaver

    with PostgresSaver.from_conn_string(bare_postgres_url) as saver:
        saver.setup()
    return bare_postgres_url


@pytest.fixture
def linear_chain():
    """A simple Started -> Processed -> Ended three-step EventGraph."""

    @on(Started)
    def step1(event: Started) -> Processed:
        return Processed(data=f"processed:{event.data}")

    @on(Processed)
    def step2(event: Processed) -> Ended:
        return Ended(result=f"done:{event.data}")

    return EventGraph([step1, step2])


def read_payloads(graph: EventGraph, config: dict[str, Any]) -> list[bytes]:
    """The msgpack bytes that a read of the latest checkpoint of the thread
    decodes.

    The read covers the checkpoint, its pending writes, and the step writes
    that hold its append channels.
    """
    from langgraph.channels.delta import DeltaChannel

    saver = graph.compiled.checkpointer
    payloads: list[tuple[str, bytes]] = []
    decode = saver.serde.loads_typed

    def spy(data: tuple[str, bytes]) -> Any:
        payloads.append(data)
        return decode(data)

    tolerate = getattr(saver.serde, "tolerate_unresolved", contextlib.nullcontext)
    with mock.patch.object(saver.serde, "loads_typed", spy), tolerate():
        tup = saver.get_tuple(config)
        assert tup is not None
        absent = [
            name
            for name, channel in graph.compiled.channels.items()
            if isinstance(channel, DeltaChannel)
            and name in tup.checkpoint["channel_versions"]
            and name not in tup.checkpoint["channel_values"]
        ]
        saver.get_delta_channel_history(config=tup.config, channels=absent)
    return [data for kind, data in payloads if kind == "msgpack"]


def read_identities(graph: EventGraph, config: dict[str, Any]) -> set[tuple[str, str]]:
    """Every event identity in :func:`read_payloads`. The identities come
    from the bytes, not from the revived values."""
    from langgraph_events.serde._jsonplus import _scan_identities

    return {
        identity
        for data in read_payloads(graph, config)
        for identity in _scan_identities(data)
    }


def strip_channels(graph: EventGraph, config: dict[str, Any], *channels: str) -> None:
    """Replace the thread with the one checkpoint that a release before
    *channels* existed left as the latest.

    That release stored the full value of each channel in the checkpoint, and
    no step write of *channels*. So the ancestors go, and each remaining
    channel holds its full value. The checkpoint id stays the same, so a
    pending write still belongs to it.
    """
    from langgraph.pregel._checkpoint import channels_from_checkpoint

    saver = graph.compiled.checkpointer
    tup = saver.get_tuple(config)
    assert tup is not None
    hydrated, _managed = channels_from_checkpoint(
        graph.compiled.channels, tup.checkpoint, saver=saver, config=tup.config
    )
    versions = {
        name: version
        for name, version in tup.checkpoint["channel_versions"].items()
        if name not in channels
    }
    checkpoint = dict(tup.checkpoint)
    checkpoint["channel_versions"] = versions
    checkpoint["channel_values"] = {
        name: hydrated[name].get()
        for name in versions
        if name in hydrated and hydrated[name].is_available()
    }
    metadata = {
        key: value
        for key, value in tup.metadata.items()
        if key != "counters_since_delta_snapshot"
    }
    thread_id = config["configurable"]["thread_id"]
    saver.delete_thread(thread_id)
    saver.put(
        {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}},
        checkpoint,
        metadata,
        versions,
    )
    by_task: dict[str, list[tuple[str, Any]]] = {}
    for task_id, channel, value in tup.pending_writes or ():
        by_task.setdefault(task_id, []).append((channel, value))
    for task_id, writes in by_task.items():
        saver.put_writes(tup.config, writes, task_id)


def typed_services(**fields: tuple[Any, object]) -> object:
    """A ``services=`` object whose class declares each keyword as a field.

    Each keyword is ``(declared type, value)``. A factory field is declared
    ``RunScoped[T]``.
    """
    cls = dataclasses.make_dataclass(
        "Services", [(name, declared) for name, (declared, _) in fields.items()]
    )
    return cls(**{name: value for name, (_, value) in fields.items()})


def services_from(services: dict[str, object]) -> object:
    """A typed ``services=`` object for a name-to-value mapping.

    A ``RunScoped`` value is declared ``RunScoped[T]``, with ``T`` the return
    annotation of its factory. Any other value is declared with its class.
    """
    from langgraph_events import RunScoped

    return typed_services(
        **{
            name: (
                RunScoped[value.provided_type(name)]  # type: ignore[name-defined]
                if isinstance(value, RunScoped)
                else type(value),
                value,
            )
            for name, value in services.items()
        }
    )
