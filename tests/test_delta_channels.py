"""The delta channels store each step's writes, not the full list again."""

import enum
import sqlite3
import sys
from typing import TYPE_CHECKING, Any

import pytest
from _dict_saver import DictSaver
from conftest import Ended, Processed, Started, strip_channels
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from langgraph_events import (
    EventGraph,
    IntegrationEvent,
    Interrupted,
    MessageEvent,
    Reducer,
    message_reducer,
    on,
)
from langgraph_events.serde import NamespaceAwareSerde, migrate_from

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator

    from langgraph.checkpoint.base import BaseCheckpointSaver

TURNS = 20

notes = Reducer[Started, str]("notes", event_type=Started, fn=lambda e: [e.data])


@on(Started)
def _first(event: Started) -> Processed:
    return Processed(data=event.data)


@on(Processed)
def _second(event: Processed) -> Ended:
    return Ended(result=event.data)


class Split(IntegrationEvent):
    """Each ``_fan_*`` handler answers it, so one step holds parallel writes."""


class Branched(IntegrationEvent):
    by: str = ""


def _fan_handler(name: str) -> Any:
    @on(Split)
    def fan(event: Split) -> Branched:
        return Branched(by=name)

    fan.__name__ = fan.__qualname__ = name
    return fan


_FAN = [_fan_handler(f"fan_{index}") for index in range(8)]


class Said(IntegrationEvent, MessageEvent):
    message: HumanMessage = None  # type: ignore[assignment]


class Replied(IntegrationEvent, MessageEvent):
    message: AIMessage = None  # type: ignore[assignment]


@on(Said)
def _reply(event: Said, messages: list[BaseMessage]) -> Replied:
    return Replied(message=AIMessage(content=f"re: {event.message.content}"))


class Asked(IntegrationEvent):
    """The seed of the step that pauses beside a completed handler."""


class Noted(IntegrationEvent):
    """The event of the handler that completes beside the pause."""


class Gate(Interrupted):
    pass


class Answered(IntegrationEvent):
    """The resume value that answers ``Gate``."""


class Level(enum.StrEnum):
    LOW = "low"
    HIGH = "high"


class Rated(IntegrationEvent):
    level: Level = Level.LOW


@on(Started)
def _rate(event: Started) -> Rated:
    return Rated(level=Level.HIGH)


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def saver(request: pytest.FixtureRequest) -> Iterator[BaseCheckpointSaver]:
    """Each saver that the library supports, on a new empty store."""
    if request.param == "memory":
        yield MemorySaver()
    elif request.param == "sqlite":
        from langgraph.checkpoint.sqlite import SqliteSaver

        yield SqliteSaver(sqlite3.connect(":memory:", check_same_thread=False))
    else:
        from langgraph.checkpoint.postgres import PostgresSaver

        with PostgresSaver.from_conn_string(
            request.getfixturevalue("postgres_url")
        ) as postgres:
            yield postgres


@pytest.fixture(params=["memory", "sqlite", "postgres"])
async def async_saver(
    request: pytest.FixtureRequest,
) -> AsyncIterator[BaseCheckpointSaver]:
    """Each async saver that the library supports, on a new empty store."""
    if request.param == "memory":
        yield MemorySaver()
    elif request.param == "sqlite":
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        async with AsyncSqliteSaver.from_conn_string(":memory:") as sqlite:
            yield sqlite
    else:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

        async with AsyncPostgresSaver.from_conn_string(
            request.getfixturevalue("postgres_url")
        ) as postgres:
            yield postgres


def _cfg(tid: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": tid, "checkpoint_ns": ""}}


def _graph(saver: BaseCheckpointSaver) -> EventGraph:
    saver.serde = NamespaceAwareSerde(events=(Started, Processed, Ended))
    return EventGraph([_first, _second], reducers=[notes], checkpointer=saver)


def _run_turns(graph: EventGraph, tid: str, turns: int = TURNS) -> None:
    for turn in range(turns):
        graph.invoke(Started(data=str(turn)), config=_cfg(tid))


def _turn_events(turn: int) -> list[Any]:
    data = str(turn)
    return [Started(data=data), Processed(data=data), Ended(result=data)]


def _stored_channel_bytes(saver: BaseCheckpointSaver, tid: str, channel: str) -> int:
    """The bytes that the checkpoints of *tid* hold for *channel*. The bytes of
    the step writes are not counted."""
    if isinstance(saver, MemorySaver):
        return sum(
            len(blob)
            for (thread, _ns, name, _version), (_type, blob) in saver.blobs.items()
            if thread == tid and name == channel
        )
    if hasattr(saver, "conn") and isinstance(saver.conn, sqlite3.Connection):
        rows = saver.conn.execute(
            "SELECT type, checkpoint FROM checkpoints WHERE thread_id = ?", (tid,)
        ).fetchall()
        stored = [saver.serde.loads_typed(row)["channel_values"] for row in rows]
        return sum(
            len(saver.serde.dumps_typed(values[channel])[1])
            for values in stored
            if channel in values
        )
    with saver._cursor() as cur:
        cur.execute(
            "SELECT coalesce(sum(octet_length(blob)), 0) AS total "
            "FROM checkpoint_blobs WHERE thread_id = %s AND channel = %s",
            (tid, channel),
        )
        return cur.fetchone()["total"]


def _full_list_bytes(
    saver: BaseCheckpointSaver, graph: EventGraph, tid: str, channel: str
) -> int:
    """The bytes that one full copy of *channel* per stored version takes."""
    sizes = {
        len(state.values[channel]): len(
            saver.serde.dumps_typed(state.values[channel])[1]
        )
        for state in graph.compiled.get_state_history(_cfg(tid))
        if state.values.get(channel)
    }
    return sum(sizes.values())


def _releases(saver: BaseCheckpointSaver) -> tuple[Any, Any, Any]:
    """Three releases of one graph over *saver*, each as a function that sets
    the serde and returns the graph.

    The first release stores ``_OldPlaced``. The second release renames the
    class to ``_Placed`` with ``@migrate_from``. The third release retires the
    migration, so it cannot read a stored ``_OldPlaced``.
    """

    class _OldPlaced(IntegrationEvent):
        note: str = ""

    class _Placed(IntegrationEvent):
        note: str = ""

    renamed = migrate_from(_OldPlaced.__qualname__, in_module=_OldPlaced.__module__)

    def release(placed: type[IntegrationEvent]) -> Any:
        @on(Started)
        def place(event: Started) -> placed:  # type: ignore[valid-type]
            return placed(note=event.data)

        @on(Asked)
        def note(event: Asked) -> Noted:
            return Noted()

        @on(Asked)
        def gate(event: Asked) -> Gate:
            return Gate()

        def build() -> EventGraph:
            saver.serde = NamespaceAwareSerde(
                events=(Started, placed, Asked, Noted, Gate, Answered)
            )
            return EventGraph([place, note, gate], checkpointer=saver)

        return build

    class _Retired(IntegrationEvent):
        note: str = ""

    _Retired.__name__ = "_Placed"
    _Retired.__qualname__ = _Placed.__qualname__
    return release(_OldPlaced), release(renamed(_Placed)), release(_Retired)


def _local_merge_build(saver: BaseCheckpointSaver) -> EventGraph:
    """One build of a graph whose ``Reducer`` takes a local merge function.
    Each call makes a new function, as each process of a release does."""

    def merge(left: list[str], right: list[str]) -> list[str]:
        return [*left, *right]

    kept = Reducer[Started, str](
        "kept", event_type=Started, fn=lambda e: [e.data], reducer=merge
    )

    @on(Asked)
    def gate(event: Asked) -> Gate:
        return Gate()

    saver.serde = NamespaceAwareSerde(
        events=(Started, Processed, Ended, Asked, Gate, Answered)
    )
    return EventGraph([_first, _second, gate], reducers=[kept], checkpointer=saver)


def _fan_orders(saver: BaseCheckpointSaver) -> tuple[list[str], list[str]]:
    """One step of eight parallel handlers. Returns the handler of each
    ``Branched`` event in the order of the run, then in the order that a read
    of the store returns."""
    saver.serde = NamespaceAwareSerde(events=(Split, Branched))
    graph = EventGraph(_FAN, checkpointer=saver)
    ran = graph.invoke(Split(), config=_cfg("t"))
    stored = graph.get_state(_cfg("t")).events
    return (
        [event.by for event in ran.filter(Branched)],
        [event.by for event in stored.filter(Branched)],
    )


def _type_names(graph: EventGraph, tid: str) -> list[str]:
    return [type(event).__name__ for event in graph.get_state(_cfg(tid)).events]


def describe_delta_channels():
    def when_a_thread_runs_many_turns():
        def it_reads_back_each_event_in_order(saver: BaseCheckpointSaver):
            graph = _graph(saver)

            _run_turns(graph, "t")

            state = graph.get_state(_cfg("t"))
            assert list(state.events) == [
                event for turn in range(TURNS) for event in _turn_events(turn)
            ]

        def it_reads_back_each_reducer_contribution(saver: BaseCheckpointSaver):
            graph = _graph(saver)

            _run_turns(graph, "t")

            values = graph.compiled.get_state(_cfg("t")).values
            assert values["notes"] == [str(turn) for turn in range(TURNS)]

        @pytest.mark.parametrize("channel", ["events", "causes", "notes"])
        def it_stores_less_than_a_tenth_of_the_full_list_bytes(
            saver: BaseCheckpointSaver, channel: str
        ):
            graph = _graph(saver)

            _run_turns(graph, "t")

            stored = _stored_channel_bytes(saver, "t", channel)
            assert stored * 10 < _full_list_bytes(saver, graph, "t", channel)

    def when_parallel_handlers_write_in_one_step():
        def it_reads_back_the_events_in_the_order_of_the_run(
            saver: BaseCheckpointSaver,
        ):
            ran, stored = _fan_orders(saver)

            assert sorted(ran) == [f"fan_{index}" for index in range(8)]
            assert stored == ran

        def when_a_custom_saver_uses_the_history_walk_of_LangGraph():
            def it_reads_back_the_events_in_the_order_of_the_run():
                ran, stored = _fan_orders(DictSaver())

                assert sorted(ran) == [f"fan_{index}" for index in range(8)]
                assert stored == ran

    def when_a_release_before_the_delta_channels_stored_the_thread():
        def it_keeps_the_stored_events_and_appends_the_new_events(
            saver: BaseCheckpointSaver,
        ):
            graph = _graph(saver)
            _run_turns(graph, "t", turns=2)
            strip_channels(graph, _cfg("t"))
            stored = saver.get_tuple(_cfg("t"))
            assert stored is not None
            assert stored.checkpoint["channel_values"]["events"] == [
                *_turn_events(0),
                *_turn_events(1),
            ]

            graph.invoke(Started(data="2"), config=_cfg("t"))

            state = graph.compiled.get_state(_cfg("t")).values
            assert state["events"] == [
                event for turn in range(3) for event in _turn_events(turn)
            ]
            assert state["notes"] == ["0", "1", "2"]

    def when_a_second_build_gives_a_Reducer_a_new_local_merge_function():
        def it_resumes_the_thread_and_reads_each_contribution(
            saver: BaseCheckpointSaver,
        ):
            first = _local_merge_build(saver)
            first.invoke(Started(data="0"), config=_cfg("t"))
            first.invoke(Asked(), config=_cfg("t"))
            second = _local_merge_build(saver)
            before = second.compiled.get_state(_cfg("t")).values["kept"]

            second.resume(Answered(), config=_cfg("t"))
            second.invoke(Started(data="1"), config=_cfg("t"))

            assert before == ["0"]
            assert second.compiled.get_state(_cfg("t")).values["kept"] == ["0", "1"]

    def when_a_message_reducer_channel_is_read_again():
        def it_keeps_the_id_of_each_message(saver: BaseCheckpointSaver):
            saver.serde = NamespaceAwareSerde(events=(Said, Replied))
            graph = EventGraph(
                [_reply], reducers=[message_reducer()], checkpointer=saver
            )
            graph.invoke(Said(message=HumanMessage("a", id="h0")), config=_cfg("t"))
            graph.invoke(Said(message=HumanMessage("b")), config=_cfg("t"))

            first = graph.compiled.get_state(_cfg("t")).values["messages"]
            again = graph.compiled.get_state(_cfg("t")).values["messages"]

            assert [message.content for message in first] == [
                "a",
                "re: a",
                "b",
                "re: b",
            ]
            assert first[0].id == "h0"
            assert len({message.id for message in first}) == 4
            assert [message.id for message in again] == [
                message.id for message in first
            ]


def describe_rewrite_store():
    def when_a_settled_thread_holds_a_renamed_event():
        def it_reports_the_rename(saver: BaseCheckpointSaver):
            old, migrating, _retired = _releases(saver)
            _run_turns(old(), "t", turns=3)

            report = migrating().event_store.rewrite_store(thread_ids=["t"])

            [thread] = report.threads
            assert thread.status == "rewrite"
            assert [live.rsplit(".", 1)[-1] for _stored, live in thread.migrated] == [
                "_Placed"
            ]

        def it_resets_the_snapshot_counter_of_each_delta_channel(
            saver: BaseCheckpointSaver,
        ):
            old, migrating, _retired = _releases(saver)
            _run_turns(old(), "t", turns=3)
            before = saver.get_tuple(_cfg("t"))
            assert before is not None
            assert set(before.metadata["counters_since_delta_snapshot"]) == {
                "events",
                "causes",
            }

            migrating().event_store.rewrite_store(thread_ids=["t"])

            after = saver.get_tuple(_cfg("t"))
            assert after is not None
            assert "counters_since_delta_snapshot" not in after.metadata

        def when_the_migration_is_retired():
            def it_reads_the_renamed_events(saver: BaseCheckpointSaver):
                old, migrating, retired = _releases(saver)
                _run_turns(old(), "t", turns=3)
                migrating().event_store.rewrite_store(thread_ids=["t"])

                assert _type_names(retired(), "t") == ["Started", "_Placed"] * 3

            def it_runs_one_more_turn(saver: BaseCheckpointSaver):
                old, migrating, retired = _releases(saver)
                _run_turns(old(), "t", turns=3)
                migrating().event_store.rewrite_store(thread_ids=["t"])
                graph = retired()

                graph.invoke(Started(data="after"), config=_cfg("t"))

                assert _type_names(graph, "t") == ["Started", "_Placed"] * 4

        def when_the_rewrite_runs_again():
            def it_reports_the_thread_as_unchanged(saver: BaseCheckpointSaver):
                old, migrating, _retired = _releases(saver)
                _run_turns(old(), "t", turns=3)
                store = migrating().event_store
                store.rewrite_store(thread_ids=["t"])

                report = store.rewrite_store(thread_ids=["t"])

                assert [thread.status for thread in report.threads] == ["unchanged"]

    def when_a_thread_is_paused_beside_a_completed_handler():
        def it_applies_each_pending_write_once(saver: BaseCheckpointSaver):
            old, migrating, retired = _releases(saver)
            graph = old()
            graph.invoke(Started(data="x"), config=_cfg("t"))
            graph.invoke(Asked(), config=_cfg("t"))
            tup = saver.get_tuple(_cfg("t"))
            assert tup is not None
            assert {c for _t, c, _v in tup.pending_writes} > {"__interrupt__", "events"}

            report = migrating().event_store.rewrite_store(thread_ids=["t"])
            graph = retired()
            graph.resume(Answered(), config=_cfg("t"))

            assert [thread.status for thread in report.threads] == ["rewrite"]
            assert sorted(_type_names(graph, "t")) == sorted(
                ["Started", "_Placed", "Asked", "Noted", "Gate", "Resumed", "Answered"]
            )


def _copy_latest(tup: Any, target: BaseCheckpointSaver) -> None:
    """Store the checkpoint tuple *tup* in *target* as a thread with one
    checkpoint, and each pending write of *tup*."""
    target.put(
        _cfg("t"), tup.checkpoint, tup.metadata, tup.checkpoint["channel_versions"]
    )
    by_task: dict[str, list[tuple[str, Any]]] = {}
    for task_id, channel, value in tup.pending_writes:
        by_task.setdefault(task_id, []).append((channel, value))
    for task_id, writes in by_task.items():
        target.put_writes(tup.config, writes, task_id)


def describe_snapshot_checkpoint():
    def when_the_thread_has_no_checkpoint():
        def it_returns_None(saver: BaseCheckpointSaver):
            assert _graph(saver).event_store.snapshot_checkpoint(_cfg("t")) is None

    def when_another_store_holds_only_the_returned_checkpoint():
        def it_reads_each_event_and_each_reducer_contribution(
            saver: BaseCheckpointSaver,
        ):
            graph = _graph(saver)
            _run_turns(graph, "t", turns=3)

            tup = graph.event_store.snapshot_checkpoint(_cfg("t"))

            copy = _graph(MemorySaver())
            _copy_latest(tup, copy.compiled.checkpointer)
            values = copy.compiled.get_state(_cfg("t")).values
            assert values["events"] == [
                event for turn in range(3) for event in _turn_events(turn)
            ]
            assert values["notes"] == ["0", "1", "2"]

        def it_resets_the_snapshot_counter_of_each_delta_channel(
            saver: BaseCheckpointSaver,
        ):
            graph = _graph(saver)
            _run_turns(graph, "t", turns=3)

            tup = graph.event_store.snapshot_checkpoint(_cfg("t"))

            assert tup is not None
            assert "counters_since_delta_snapshot" not in tup.metadata

        def it_leaves_the_source_store_unchanged(saver: BaseCheckpointSaver):
            graph = _graph(saver)
            _run_turns(graph, "t", turns=3)
            before = saver.get_tuple(_cfg("t"))

            graph.event_store.snapshot_checkpoint(_cfg("t"))

            assert saver.get_tuple(_cfg("t")) == before

        def when_the_thread_is_paused_beside_a_completed_handler():
            def it_applies_each_pending_write_once(saver: BaseCheckpointSaver):
                release, _migrating, _retired = _releases(saver)
                graph = release()
                graph.invoke(Started(data="x"), config=_cfg("t"))
                graph.invoke(Asked(), config=_cfg("t"))

                tup = graph.event_store.snapshot_checkpoint(_cfg("t"))

                target = MemorySaver()
                copy = _releases(target)[0]()
                target.serde = saver.serde
                _copy_latest(tup, target)
                copy.resume(Answered(), config=_cfg("t"))
                assert sorted(_type_names(copy, "t")) == sorted(
                    [
                        "Started",
                        "_OldPlaced",
                        "Asked",
                        "Noted",
                        "Gate",
                        "Resumed",
                        "Answered",
                    ]
                )

    def when_the_history_names_a_class_that_the_serde_cannot_revive():
        def it_raises_and_names_the_class(saver: BaseCheckpointSaver):
            old, _migrating, retired = _releases(saver)
            _run_turns(old(), "t", turns=1)

            with pytest.raises(ValueError, match="_OldPlaced"):
                retired().event_store.snapshot_checkpoint(_cfg("t"))

    def when_the_history_holds_a_value_class_that_revives_as_raw_data():
        def it_raises_and_names_the_class(
            saver: BaseCheckpointSaver, monkeypatch: pytest.MonkeyPatch
        ):
            saver.serde = NamespaceAwareSerde(events=(Started, Rated))
            graph = EventGraph([_rate], checkpointer=saver)
            graph.invoke(Started(data="x"), config=_cfg("t"))

            class Narrowed(enum.StrEnum):
                LOW = "low"

            monkeypatch.setattr(sys.modules[__name__], "Level", Narrowed)

            with pytest.raises(ValueError, match="Level in the history of the thread"):
                graph.event_store.snapshot_checkpoint(_cfg("t"))

    def when_the_default_serializer_revives_a_log_entry_as_raw_data():
        def it_raises_and_names_the_channel(
            saver: BaseCheckpointSaver, monkeypatch: pytest.MonkeyPatch
        ):
            graph = EventGraph([_rate], checkpointer=saver)
            graph.invoke(Started(data="x"), config=_cfg("t"))
            monkeypatch.delattr(sys.modules[__name__], "Rated")

            with pytest.raises(ValueError, match="channel 'events' holds 1 entry"):
                graph.event_store.snapshot_checkpoint(_cfg("t"))

    def when_the_caller_uses_the_async_method():
        async def it_reads_each_event_from_a_copy_of_the_result(
            async_saver: BaseCheckpointSaver,
        ):
            graph = _graph(async_saver)
            for turn in range(2):
                await graph.ainvoke(Started(data=str(turn)), config=_cfg("t"))

            tup = await graph.event_store.asnapshot_checkpoint(_cfg("t"))

            copy = _graph(MemorySaver())
            _copy_latest(tup, copy.compiled.checkpointer)
            assert list(copy.get_state(_cfg("t")).events) == [
                *_turn_events(0),
                *_turn_events(1),
            ]
