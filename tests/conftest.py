"""Shared fixtures and event classes for the test suite."""

import dataclasses
import uuid
from dataclasses import field
from importlib.metadata import version
from typing import TYPE_CHECKING, Any, TypeVar

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde import jsonplus
from langgraph.types import Interrupt
from packaging.version import Version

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

EACH_INTERRUPT_HAS_ITS_OWN_ID = Version(version("langgraph")) >= Version("1.2.20")
"""From LangGraph 1.2.20, a second interrupt of one handler step gets a new id."""

A_DATACLASS_THAT_CANNOT_BE_REBUILT_READS_AS_A_DICT = Version(
    version("langgraph-checkpoint")
) >= Version("4.3.0")
"""With ``langgraph-checkpoint`` 4.3.0 or newer, LangGraph's reader returns a
dataclass that it cannot rebuild as a ``dict`` of its stored fields. With
``langgraph-checkpoint`` older than 4.3.0, it returns ``None``."""


def forget_logged_langgraph_classes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make LangGraph log a class again that it logged before in this process.

    LangGraph logs each warning of its reader one time for each class in each
    process. A test that asserts the log calls this before the read.
    """
    mark_langgraph_classes_as_logged(monkeypatch, 0)


def mark_langgraph_classes_as_logged(
    monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    """Make LangGraph hold *count* other classes as logged in this process.

    Each warning of LangGraph's reader holds its own set of logged classes.
    """
    for name in ("_warned_unregistered_types", "_warned_unreconstructable_types"):
        if hasattr(jsonplus, name):
            monkeypatch.setattr(
                jsonplus, name, {("other_module", f"Other{i}") for i in range(count)}
            )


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
    total: float = 0


class ReviewApproved(IntegrationEvent):
    """Resume value that answers an ``ApprovalRequested``."""


class OrderPlaced(IntegrationEvent):
    total: float = 0
    items: list[str] = field(default_factory=list)


class StockReserved(IntegrationEvent):
    pass


class InvoiceDrafted(IntegrationEvent):
    pass


class Approved(IntegrationEvent):
    by: str = ""


class PaymentTaken(IntegrationEvent):
    reference: str = ""


class ReceiptSent(IntegrationEvent):
    text: str = ""


class AddressGiven(IntegrationEvent):
    street: str


class NoteAdded(IntegrationEvent):
    payload: Any = None


class AddressRequested(Interrupted):
    pass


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


def strip_channels(saver: MemorySaver, config: dict[str, Any], *channels: str) -> None:
    """Rewrite the latest checkpoint of the thread without *channels*.

    Simulates a checkpoint that a release saved before those channels
    existed. The checkpoint id stays the same, so a pending interrupt write
    still belongs to it.
    """
    tup = saver.get_tuple(config)
    assert tup is not None
    checkpoint = dict(tup.checkpoint)
    checkpoint["channel_values"] = {
        name: value
        for name, value in tup.checkpoint["channel_values"].items()
        if name not in channels
    }
    checkpoint["channel_versions"] = {
        name: version
        for name, version in tup.checkpoint["channel_versions"].items()
        if name not in channels
    }
    base = tup.parent_config or {
        "configurable": {
            "thread_id": config["configurable"]["thread_id"],
            "checkpoint_ns": "",
        }
    }
    saver.put(base, checkpoint, tup.metadata, {})


def store_raw_pause(saver: MemorySaver, config: dict[str, Any], value: object) -> None:
    """Replace the one open question of the thread with *value*.

    Simulates a pause that an older release stored for a handler that called
    ``langgraph.types.interrupt(value)``. The library now refuses that call,
    so the test writes the pause through the checkpointer instead. The
    interrupt keeps its id and its task.
    """
    tup = saver.get_tuple(config)
    assert tup is not None
    [(task_id, [pending])] = [
        (task_id, written)
        for task_id, channel, written in tup.pending_writes or []
        if channel == "__interrupt__"
    ]
    raw = Interrupt(value=value, id=pending.id)
    saver.put_writes(tup.config, [("__interrupt__", (raw,))], task_id)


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
