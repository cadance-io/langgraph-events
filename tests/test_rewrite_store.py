"""EventStore.plan_rewrite() / rewrite_store(): the apply-side migration (#179).

A retired identity stays in the ``events`` channel of a thread's latest
checkpoint until something rewrites the stored bytes. These suites pin
that rewrite at the API boundary: what the plan reports, what the store
holds after the write, and when a thread is refused.

Idiom, shared with ``tests/test_event_graph.py``: a class defined inside
a helper never imports, so a serde swap on the saver simulates "the
class was renamed" or "the class was deleted" against real bytes.
"""

import copy
import threading
import typing
from typing import Any

import pytest
from _dict_saver import DictSaver
from conftest import (
    A_DATACLASS_THAT_CANNOT_BE_REBUILT_READS_AS_A_DICT,
    Ended,
    Started,
)
from langgraph.checkpoint.base.id import uuid6
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    computed_field,
    field_serializer,
    field_validator,
)
from test_event_graph import _AsyncOnlySaver

from langgraph_events import (
    Cause,
    EventGraph,
    IntegrationEvent,
    Interrupted,
    Reducer,
    Resumed,
    RewriteReport,
    SourceDropped,
    ThreadRewrite,
    ValueJudgment,
    on,
)
from langgraph_events._causes import pad_causes
from langgraph_events.serde import NamespaceAwareSerde, backfill, migrate_from
from langgraph_events.serde._jsonplus import scan_identities
from langgraph_events.serde.migrations import Migration, TransformFields

if typing.TYPE_CHECKING:
    from langgraph.checkpoint.base import BaseCheckpointSaver


class _Go(IntegrationEvent):
    pass


class _Spec(BaseModel):
    """A field model whose ``kind`` has no default."""

    kind: typing.Literal["a", "b"]


def _unvalidated_spec(kw: dict[str, typing.Any]) -> dict[str, typing.Any]:
    """Builds the field model with no validation, so ``kind`` stays ``None``."""
    kw.setdefault("spec", _Spec.model_construct(kind=None))
    return kw


class _Aliased(BaseModel):
    """Valid, but its dump uses the field name and its constructor the alias."""

    x: int = Field(alias="X")


class _ForbidComputed(BaseModel):
    """Valid, but its dump holds a computed field that ``extra`` forbids."""

    model_config = ConfigDict(extra="forbid")
    a: int

    @computed_field  # type: ignore[prop-decorator]
    @property
    def b(self) -> int:
        return self.a


class _Serialized(BaseModel):
    """Valid, but its serializer dumps a value its validator refuses."""

    when: int

    @field_serializer("when")
    def _text(self, value: int) -> str:
        return f"{value}s"


class _NeedsContext(BaseModel):
    """Valid, but its validator reads a context the constructor cannot give."""

    a: int

    @field_validator("a")
    @classmethod
    def _context(cls, value: int, info: ValidationInfo) -> int:
        if info.context is None:
            raise ValueError("needs context")
        return value


class _Again(IntegrationEvent):
    pass


class _Inner(IntegrationEvent):
    pass


class _Carrier(IntegrationEvent):
    inner: _Inner | None = None


class _SideDone(IntegrationEvent):
    pass


@on(Started)
def _side_effect(event: Started) -> _SideDone:
    """Fan-out sibling that completes in the superstep another pauses."""
    return _SideDone()


class _AdvancingSaver(MemorySaver):
    """A run lands a newer checkpoint on the thread while the rewrite is
    writing: the put succeeds, but the latest id is no longer the one
    the plan was built from."""

    def put(self, config, checkpoint, metadata, new_versions):  # type: ignore[override]
        result = super().put(config, checkpoint, metadata, new_versions)
        newer = {**checkpoint, "id": str(uuid6())}
        super().put(result, newer, metadata, {})
        return result


class _Hold(Interrupted):
    pass


class _CopyingSaver(MemorySaver):
    """Returns a copy of each pending write value, not the value that the
    serde decoded."""

    def get_tuple(self, config):  # type: ignore[override]
        tup = super().get_tuple(config)
        if tup is None:
            return None
        writes = [(t, c, copy.deepcopy(v)) for t, c, v in tup.pending_writes or ()]
        return tup._replace(pending_writes=writes)


class _CrashingSaver(MemorySaver):
    """Stores no ``__error__`` write, like a process that stopped before it
    saved the error of a failed task."""

    def put_writes(self, config, writes, task_id, task_path=""):  # type: ignore[override]
        kept = [w for w in writes if w[0] != "__error__"]
        if kept:
            super().put_writes(config, kept, task_id, task_path)


@on(_Go)
def _go_ends(event: _Go) -> Ended:
    return Ended(result="went")


@on(Started)
def _completes(event: Started) -> None:
    return None


class _StrayEntrySaver(MemorySaver):
    """Once ``armed``, stores each put with one more ``events`` entry that
    is not an event. The checkpoint id and the channel versions are the
    ones put received."""

    armed = False

    def put(self, config, checkpoint, metadata, new_versions):  # type: ignore[override]
        if not self.armed:
            return super().put(config, checkpoint, metadata, new_versions)
        values = dict(checkpoint["channel_values"])
        values["events"] = [*values["events"], {"stray": 1}]
        stray = {**checkpoint, "channel_values": values}
        return super().put(config, stray, metadata, new_versions)


class _StaleBlobSaver(MemorySaver):
    """Once ``armed``, put() stores the new channel versions, but keeps the
    bytes of the stored checkpoint under each new version."""

    armed = False

    def put(self, config, checkpoint, metadata, new_versions):  # type: ignore[override]
        if not self.armed:
            return super().put(config, checkpoint, metadata, new_versions)
        thread = config["configurable"]["thread_id"]
        ns = config["configurable"].get("checkpoint_ns", "")
        stored, _metadata, _parent = self.storage[thread][ns][checkpoint["id"]]
        old = self.serde.loads_typed(stored)["channel_versions"]
        result = super().put(config, checkpoint, metadata, new_versions)
        for channel, version in new_versions.items():
            self.blobs[(thread, ns, channel, version)] = self.blobs[
                (thread, ns, channel, old[channel])
            ]
        return result


def _class_stage_transform(saver: MemorySaver, transform, value):
    """A settled thread whose ``_Held`` event holds *value*, read back by a
    release whose class-stage transform of ``_Held`` is *transform*.

    Returns that release's graph and the ``_Held`` class.
    """

    class _Held(IntegrationEvent):
        value: typing.Any = None

    @on(Started)
    def make(event: Started) -> _Held:
        return _Held(value=value)

    saver.serde = NamespaceAwareSerde(events=(Started, _Held))
    EventGraph([make], checkpointer=saver).invoke(Started(data="x"), config=_cfg("t1"))
    operation = TransformFields(_Held.__module__, _Held.__qualname__, transform)
    saver.serde = NamespaceAwareSerde(
        events=(Started, _Held), migrations=[Migration(operations=(operation,))]
    )
    return EventGraph([_completes], checkpointer=saver), _Held


def _bump(kw: dict[str, typing.Any]) -> dict[str, typing.Any]:
    """Not idempotent: each read adds one again."""
    kw["value"] += 1
    return kw


def _opaque(kw: dict[str, typing.Any]) -> dict[str, typing.Any]:
    """Builds a value that msgpack cannot encode."""
    kw["value"] = object()
    return kw


def _as_tuple(kw: dict[str, typing.Any]) -> dict[str, typing.Any]:
    """Idempotent: a stored list and a tuple encode as the same bytes."""
    kw["value"] = tuple(kw["value"])
    return kw


def _cfg(tid: str) -> dict[str, typing.Any]:
    return {"configurable": {"thread_id": tid, "checkpoint_ns": ""}}


def _identity(cls: type) -> str:
    return f"{cls.__module__}:{cls.__qualname__}"


def _stored_identities(saver: MemorySaver, tid: str) -> set[tuple[str, str]]:
    """Every event identity in the latest checkpoint blobs of the thread,
    read from the bytes, not through the serde."""
    tup = saver.get_tuple(_cfg(tid))
    assert tup is not None
    found: set[tuple[str, str]] = set()
    for channel, version in tup.checkpoint["channel_versions"].items():
        blob = saver.blobs.get((tid, "", channel, version))
        if blob is None or blob[0] != "msgpack":
            continue
        found.update(scan_identities(blob[1]))
    return found


async def _astored_identities(saver: MemorySaver, tid: str) -> set[tuple[str, str]]:
    """Async sibling of ``_stored_identities``, via ``aget_tuple``."""
    tup = await saver.aget_tuple(_cfg(tid))
    assert tup is not None
    found: set[tuple[str, str]] = set()
    for channel, version in tup.checkpoint["channel_versions"].items():
        blob = saver.blobs.get((tid, "", channel, version))
        if blob is None or blob[0] != "msgpack":
            continue
        found.update(scan_identities(blob[1]))
    return found


def _renamed_history_pair(saver: MemorySaver, tid: str):
    """A settled thread whose history holds an interrupt written under an
    identity that release N+1 renamed with ``@migrate_from``.

    Returns the release N+1 graph, the config, the old class and the new
    class.
    """

    class _OldGate(Interrupted):
        pass

    @on(Started)
    def wait(event: Started) -> _OldGate:
        return _OldGate()

    cfg = _cfg(tid)
    saver.serde = NamespaceAwareSerde(events=(Started, _OldGate))
    graph = EventGraph([wait, _go_ends], checkpointer=saver)
    graph.invoke(Started(data="x"), config=cfg)
    graph.resume(_Go(), config=cfg)
    assert graph.get_state(cfg).events.has(Ended)

    @migrate_from(_OldGate.__qualname__, in_module=_OldGate.__module__)
    class _NewGate(Interrupted):
        pass

    saver.serde = NamespaceAwareSerde(events=(Started, _NewGate))
    return EventGraph([_completes], checkpointer=saver), cfg, _OldGate, _NewGate


def _settled_drop_pair(saver: MemorySaver, tid: str):
    """A settled thread whose history holds an interrupt on a class that is
    still live and about to be retired. Returns the graph, the config and
    the class."""

    class _Retiring(Interrupted):
        pass

    @on(Started)
    def wait(event: Started) -> _Retiring:
        return _Retiring()

    cfg = _cfg(tid)
    saver.serde = NamespaceAwareSerde(events=(Started, _Retiring))
    graph = EventGraph([wait, _go_ends], checkpointer=saver)
    graph.invoke(Started(data="x"), config=cfg)
    graph.resume(_Go(), config=cfg)
    assert graph.get_state(cfg).events.has(Ended)
    return graph, cfg, _Retiring


def _paused_renamed_pair(saver: MemorySaver, tid: str):
    """A thread paused on a live interrupt, whose settled history holds an
    interrupt written under an identity release N+1 renamed.

    Returns the release N+1 graph, the config, and a dict of handler fire
    counts that the graph's handlers update.
    """

    class _OldGate(Interrupted):
        pass

    class _LivePause(Interrupted):
        pass

    fired: dict[str, int] = {"wait_old": 0, "wait_live": 0, "finish": 0}

    @on(Started)
    def wait_old(event: Started) -> _OldGate:
        fired["wait_old"] += 1
        return _OldGate()

    @on(_Go)
    def wait_live(event: _Go) -> _LivePause:
        fired["wait_live"] += 1
        return _LivePause()

    @on(_Again)
    def finish(event: _Again) -> Ended:
        fired["finish"] += 1
        return Ended(result="finished")

    cfg = _cfg(tid)
    saver.serde = NamespaceAwareSerde(events=(Started, _OldGate, _LivePause))
    graph = EventGraph([wait_old, wait_live, finish], checkpointer=saver)
    graph.invoke(Started(data="x"), config=cfg)
    graph.resume(_Go(), config=cfg)
    assert graph.get_state(cfg).is_interrupted
    fired.update(wait_old=0, wait_live=0, finish=0)

    @migrate_from(_OldGate.__qualname__, in_module=_OldGate.__module__)
    class _NewGate(Interrupted):
        pass

    saver.serde = NamespaceAwareSerde(events=(Started, _NewGate, _LivePause))
    return EventGraph([wait_old, wait_live, finish], checkpointer=saver), cfg, fired


def _failed_beside_a_sibling(saver: MemorySaver, tid: str):
    """A root thread whose run failed and left no pending interrupt. A
    sibling task completed in the superstep that failed. Its write holds an
    event whose class release N+1 renamed with ``@migrate_from``. Returns
    the release N+1 graph, the config and the old class."""

    class _OldSide(IntegrationEvent):
        pass

    side_done = threading.Event()

    @on(Started)
    def side(event: Started) -> _OldSide:
        side_done.set()
        return _OldSide()

    @on(Started)
    def explode(event: Started) -> None:
        # The sibling must complete before this task fails, or the
        # superstep holds no completed write to migrate.
        assert side_done.wait(timeout=5)
        raise RuntimeError("boom")

    cfg = _cfg(tid)
    saver.serde = NamespaceAwareSerde(events=(Started, _OldSide))
    with pytest.raises(RuntimeError, match="boom"):
        EventGraph([side, explode], checkpointer=saver).invoke(
            Started(data="x"), config=cfg
        )

    @migrate_from(_OldSide.__qualname__, in_module=_OldSide.__module__)
    class _NewSide(IntegrationEvent):
        pass

    saver.serde = NamespaceAwareSerde(events=(Started, _NewSide))
    return EventGraph([_completes], checkpointer=saver), cfg, _OldSide


def _paused_beside_a_sibling(saver: BaseCheckpointSaver, tid: str, *, emits: bool):
    """A thread paused on a live interrupt, whose settled history holds an
    interrupt written under an identity that release N+1 renamed. A sibling
    task completed in the superstep that paused. It returns ``_SideDone``
    when *emits* is true. Otherwise its write holds only empty values.

    Returns the release N+1 graph, the config, and a dict of handler fire
    counts that the graph's handlers update.
    """

    class _OldGate(Interrupted):
        pass

    class _LivePause(Interrupted):
        pass

    fired: dict[str, int] = {"sibling": 0, "finish": 0}

    @on(Started)
    def wait_old(event: Started) -> _OldGate:
        return _OldGate()

    @on(_Go)
    def wait_live(event: _Go) -> _LivePause:
        return _LivePause()

    @on(_Go)
    def sibling(event: _Go) -> _SideDone | None:
        fired["sibling"] += 1
        return _SideDone() if emits else None

    @on(_Again)
    def finish(event: _Again) -> Ended:
        fired["finish"] += 1
        return Ended(result="finished")

    handlers = [wait_old, wait_live, sibling, finish]
    cfg = _cfg(tid)
    saver.serde = NamespaceAwareSerde(events=(Started, _OldGate, _LivePause))
    graph = EventGraph(handlers, checkpointer=saver)
    graph.invoke(Started(data="x"), config=cfg)
    graph.resume(_Go(), config=cfg)
    tup = saver.get_tuple(cfg)
    assert tup is not None
    assert {c for _t, c, _v in tup.pending_writes} > {"__interrupt__", "events"}
    fired.update(sibling=0, finish=0)

    @migrate_from(_OldGate.__qualname__, in_module=_OldGate.__module__)
    class _NewGate(Interrupted):
        pass

    saver.serde = NamespaceAwareSerde(events=(Started, _NewGate, _LivePause))
    return EventGraph(handlers, checkpointer=saver), cfg, fired


@pytest.fixture(params=["memory", "postgres"])
def any_saver(request: pytest.FixtureRequest):
    """A ``MemorySaver``, then a ``PostgresSaver`` on a new database."""
    if request.param == "memory":
        yield MemorySaver()
        return
    from langgraph.checkpoint.postgres import PostgresSaver

    with PostgresSaver.from_conn_string(
        request.getfixturevalue("postgres_url")
    ) as saver:
        yield saver


def _paused_on_renamed_interrupt(saver: BaseCheckpointSaver, tid: str):
    """A thread paused on an interrupt whose class release N+1 renamed.

    Returns the release N+1 graph and the config.
    """

    class _OldGate(Interrupted):
        pass

    @on(Started)
    def wait(event: Started) -> _OldGate:
        return _OldGate()

    cfg = _cfg(tid)
    saver.serde = NamespaceAwareSerde(events=(Started, _OldGate))
    EventGraph([wait], checkpointer=saver).invoke(Started(data="x"), config=cfg)

    @migrate_from(_OldGate.__qualname__, in_module=_OldGate.__module__)
    class _NewGate(Interrupted):
        pass

    @on(Started)
    def wait_new(event: Started) -> _NewGate:
        return _NewGate()

    saver.serde = NamespaceAwareSerde(events=(Started, _NewGate))
    return EventGraph([wait_new], checkpointer=saver), cfg


def _task_writing(
    saver: BaseCheckpointSaver, cfg: dict[str, typing.Any], channel: str
) -> str:
    """The id of the one task whose pending write is on *channel*."""
    tup = saver.get_tuple(cfg)
    assert tup is not None
    [task] = {t for t, c, _v in tup.pending_writes if c == channel}
    return task


def _checkpoint_id(saver: BaseCheckpointSaver, cfg: dict[str, typing.Any]) -> str:
    tup = saver.get_tuple(cfg)
    assert tup is not None
    return tup.config["configurable"]["checkpoint_id"]


def _dict_identities(saver: DictSaver, cfg: dict[str, typing.Any]) -> set:
    """Every event identity in the stored bytes of the latest checkpoint."""
    thread = cfg["configurable"]["thread_id"]
    rows = saver.rows[(thread, "")]
    checkpoint, _metadata, _parent = rows[max(rows)]
    return set(scan_identities(checkpoint[1]))


async def _arenamed_history_pair(saver: MemorySaver, tid: str):
    """Async sibling of ``_renamed_history_pair``, built through
    ``ainvoke``/``aresume`` so an async-only saver accepts it."""

    class _OldGate(Interrupted):
        pass

    @on(Started)
    def wait(event: Started) -> _OldGate:
        return _OldGate()

    cfg = _cfg(tid)
    saver.serde = NamespaceAwareSerde(events=(Started, _OldGate))
    graph = EventGraph([wait, _go_ends], checkpointer=saver)
    await graph.ainvoke(Started(data="x"), config=cfg)
    await graph.aresume(_Go(), config=cfg)

    @migrate_from(_OldGate.__qualname__, in_module=_OldGate.__module__)
    class _NewGate(Interrupted):
        pass

    saver.serde = NamespaceAwareSerde(events=(Started, _NewGate))
    return EventGraph([_completes], checkpointer=saver), cfg, _OldGate, _NewGate


def describe_plan_rewrite():
    def when_preconditions_fail():
        def it_requires_a_checkpointer():
            with pytest.raises(
                ValueError, match=r"^event_store requires a checkpointer\. "
            ):
                EventGraph([_completes]).event_store.plan_rewrite(thread_ids=[])

        def it_requires_a_namespace_aware_serde():
            graph = EventGraph([_completes], checkpointer=MemorySaver())

            with pytest.raises(ValueError, match=r"plan_rewrite\(\) needs a Namespace"):
                graph.event_store.plan_rewrite(thread_ids=[])

        def it_refuses_legacy_write():
            saver = MemorySaver()
            saver.serde = NamespaceAwareSerde(events=(Started,), legacy_write=True)
            graph = EventGraph([_completes], checkpointer=saver)

            with pytest.raises(ValueError, match=r"legacy_write"):
                graph.event_store.plan_rewrite(thread_ids=[])

        def it_refuses_a_drop_class_the_serde_cannot_revive():
            class _Unknown(IntegrationEvent):
                pass

            saver = MemorySaver()
            saver.serde = NamespaceAwareSerde(events=(Started,))
            graph = EventGraph([_completes], checkpointer=saver)

            with pytest.raises(ValueError, match=r"_Unknown"):
                graph.event_store.plan_rewrite(drop=(_Unknown,), thread_ids=[])

    def when_a_thread_holds_a_renamed_identity():
        def it_reports_the_migrated_pair():
            saver = MemorySaver()
            graph, _config, old, new = _renamed_history_pair(saver, "t1")

            report = graph.event_store.plan_rewrite(thread_ids=["t1"])

            assert report.applied is False
            [thread] = report.threads
            assert thread.thread_id == "t1"
            assert thread.status == "rewrite"
            assert thread.migrated == ((_identity(old), _identity(new)),)
            assert thread.dropped == {}

        def it_writes_nothing():
            saver = MemorySaver()
            graph, cfg, _old, _new = _renamed_history_pair(saver, "t1")
            blobs_before = set(saver.blobs)
            versions_before = saver.get_tuple(cfg).checkpoint["channel_versions"]

            graph.event_store.plan_rewrite(thread_ids=["t1"])

            assert set(saver.blobs) == blobs_before
            after = saver.get_tuple(cfg).checkpoint["channel_versions"]
            assert after == versions_before

    def when_a_thread_holds_no_migrated_identity():
        def it_reports_unchanged():
            saver = MemorySaver()
            saver.serde = NamespaceAwareSerde(events=(Started,))
            graph = EventGraph([_completes], checkpointer=saver)
            graph.invoke(Started(data="x"), config=_cfg("plain"))

            [thread] = graph.event_store.plan_rewrite(thread_ids=["plain"]).threads

            assert thread.status == "unchanged"
            assert thread.migrated == ()
            assert thread.dropped == {}


def describe_rewrite_store():
    def when_a_thread_holds_a_renamed_identity():
        def it_stores_the_live_identity_and_reports_the_rewrite():
            saver = MemorySaver()
            graph, _config, old, new = _renamed_history_pair(saver, "t1")
            assert (old.__module__, old.__qualname__) in _stored_identities(saver, "t1")

            report = graph.event_store.rewrite_store(thread_ids=["t1"])

            assert report.applied is True
            [thread] = report.threads
            assert thread.status == "rewrite"
            assert thread.migrated == ((_identity(old), _identity(new)),)
            stored = _stored_identities(saver, "t1")
            assert (old.__module__, old.__qualname__) not in stored
            assert (new.__module__, new.__qualname__) in stored

    def when_drop_names_a_live_class():
        def it_removes_the_stored_events_and_lowers_the_cursor():
            saver = MemorySaver()
            graph, cfg, retiring = _settled_drop_pair(saver, "t1")

            report = graph.event_store.rewrite_store(
                drop=(retiring,), thread_ids=["t1"]
            )

            [thread] = report.threads
            assert thread.status == "rewrite"
            # The stored event. The Resumed.interrupted back-reference is
            # cleared, not counted: the count matches the log entries.
            assert thread.dropped == {_identity(retiring): 1}
            values = saver.get_tuple(cfg).checkpoint["channel_values"]
            assert not any(isinstance(e, retiring) for e in values["events"])
            assert not any(isinstance(e, retiring) for e in values["_pending"])
            assert values["_cursor"] == len(values["events"])
            [resumed] = [e for e in values["events"] if isinstance(e, Resumed)]
            assert resumed.interrupted is None
            assert resumed.value == _Go()

        def it_leaves_nothing_for_unrevivable_threads_once_the_class_is_gone():
            saver = MemorySaver()
            graph, _config, retiring = _settled_drop_pair(saver, "t1")
            graph.event_store.rewrite_store(drop=(retiring,), thread_ids=["t1"])

            saver.serde = NamespaceAwareSerde(events=(Started,))
            after = EventGraph([_completes], checkpointer=saver)

            assert after.event_store.unrevivable_threads(thread_ids=["t1"]) == {}

        def it_dispatches_the_next_input_on_the_thread():
            saver = MemorySaver()
            graph, cfg, retiring = _settled_drop_pair(saver, "t1")
            graph.event_store.rewrite_store(drop=(retiring,), thread_ids=["t1"])
            fired: list[int] = []

            @on(_Again)
            def again(event: _Again) -> Ended:
                fired.append(1)
                return Ended(result="again")

            log = EventGraph([again], checkpointer=saver).invoke(_Again(), config=cfg)

            assert fired == [1]
            assert log.latest(Ended) == Ended(result="again")

        def it_remaps_each_cause_to_the_kept_events():
            saver = MemorySaver()
            graph, cfg, retiring = _settled_drop_pair(saver, "t1")

            graph.event_store.rewrite_store(drop=(retiring,), thread_ids=["t1"])
            log = graph.get_state(cfg).events

            assert log.cause(log.latest(Ended)) == Cause(source=_Go(), via="_go_ends")
            assert log.cause(log.latest(Ended)).source is log.first(_Go)
            assert log.cause(log.first(_Go)) == SourceDropped(
                via="wait", source_type=retiring.__qualname__
            )

    def when_drop_names_a_base_class():
        def it_leaves_a_subclass_instance_in_place():
            # drop= matches the stored identity, not the class hierarchy,
            # the same rule validate_drop() and the byte scan apply.
            saver = MemorySaver()

            class _Base(Interrupted):
                pass

            class _Sub(_Base):
                pass

            @on(Started)
            def wait(event: Started) -> _Sub:
                return _Sub()

            cfg = _cfg("t1")
            saver.serde = NamespaceAwareSerde(events=(Started, _Base, _Sub))
            graph = EventGraph([wait, _go_ends], checkpointer=saver)
            graph.invoke(Started(data="x"), config=cfg)
            graph.resume(_Go(), config=cfg)

            [thread] = graph.event_store.rewrite_store(
                drop=(_Base,), thread_ids=["t1"]
            ).threads

            assert thread.status == "unchanged"

    def when_a_dropped_event_sits_below_a_paused_handler():
        def _resumed():
            saver = MemorySaver()

            class _Noise(IntegrationEvent):
                pass

            class _Gate(Interrupted):
                pass

            @on(_Noise)
            def promote(event: _Noise) -> Started:
                return Started(data="promoted")

            @on(Started)
            def wait(event: Started) -> _Gate:
                return _Gate()

            cfg = _cfg("t1")
            saver.serde = NamespaceAwareSerde(events=(Started, _Noise, _Gate))
            graph = EventGraph([promote, wait], checkpointer=saver)
            graph.invoke(_Noise(), config=cfg)
            graph.event_store.rewrite_store(drop=(_Noise,), thread_ids=["t1"])
            return graph, graph.resume(_Go(), config=cfg), _Gate

        def it_keeps_the_trigger_of_the_resumed_handler():
            _graph, log, gate = _resumed()

            assert log.cause(log.first(gate)) == Cause(
                source=Started(data="promoted"), via="wait"
            )
            assert log.cause(log.first(gate)).source is log.first(Started)

        def it_shows_the_cause_of_a_dropped_source_as_unknown():
            graph, log, _gate = _resumed()
            started = next(i for i, e in enumerate(log) if e is log.first(Started))

            answer = graph.reflect(log).tool().run(op="cause", index=started)

            assert answer.startswith("unknown, source ")
            assert answer.endswith("_Noise dropped by rewrite_store, via promote")

    def when_a_live_class_carries_a_fill():
        def it_converges_on_the_second_run():
            saver = MemorySaver()

            class _OldGate(Interrupted):
                pass

            @on(Started)
            def wait(event: Started) -> _OldGate:
                return _OldGate()

            cfg = _cfg("t1")
            saver.serde = NamespaceAwareSerde(events=(Started, _OldGate))
            graph = EventGraph([wait, _go_ends], checkpointer=saver)
            graph.invoke(Started(data="x"), config=cfg)
            graph.resume(_Go(), config=cfg)

            @backfill("flag", default=True)
            @migrate_from(_OldGate.__qualname__, in_module=_OldGate.__module__)
            class _NewGate(Interrupted):
                flag: bool

            saver.serde = NamespaceAwareSerde(events=(Started, _NewGate))
            graph = EventGraph([_completes], checkpointer=saver)
            blobs_before = len(saver.blobs)

            [first] = graph.event_store.rewrite_store(thread_ids=["t1"]).threads
            [second] = graph.event_store.rewrite_store(thread_ids=["t1"]).threads

            assert first.status == "rewrite"
            assert second.status == "unchanged"
            assert len(saver.blobs) > blobs_before
            assert (
                graph.event_store.plan_rewrite(thread_ids=["t1"]).threads[0].status
                == "unchanged"
            )

    def when_a_thread_is_paused_on_a_live_interrupt():
        def it_rewrites_the_history_and_the_thread_still_resumes():
            saver = MemorySaver()
            graph, cfg, fired = _paused_renamed_pair(saver, "t1")

            [thread] = graph.event_store.rewrite_store(thread_ids=["t1"]).threads
            log = graph.resume(_Again(), config=cfg)

            assert thread.status == "rewrite"
            assert log.latest(Ended) == Ended(result="finished")
            # The paused handler re-runs once on resume by LangGraph design.
            assert fired == {"wait_old": 0, "wait_live": 1, "finish": 1}

    def when_a_paused_thread_holds_a_completed_sibling_write():
        @pytest.mark.parametrize("emits", [False, True])
        def it_rewrites_the_thread_and_the_resume_applies_the_write(
            any_saver: BaseCheckpointSaver, emits: bool
        ):
            graph, cfg, fired = _paused_beside_a_sibling(any_saver, "t1", emits=emits)

            [thread] = graph.event_store.rewrite_store(thread_ids=["t1"]).threads
            log = graph.resume(_Again(), config=cfg)

            assert thread.status == "rewrite"
            assert log.latest(Ended) == Ended(result="finished")
            assert log.count(_SideDone) == (1 if emits else 0)
            assert fired == {"sibling": 0, "finish": 1}
            assert graph.event_store.plan_rewrite(thread_ids=["t1"]).threads[
                0
            ].status == ("unchanged")

        async def it_rewrites_the_thread_through_the_async_path():
            saver = MemorySaver()
            graph, cfg, fired = _paused_beside_a_sibling(saver, "t1", emits=True)

            [thread] = (
                await graph.event_store.arewrite_store(thread_ids=["t1"])
            ).threads
            log = await graph.aresume(_Again(), config=cfg)

            assert thread.status == "rewrite"
            assert log.count(_SideDone) == 1
            assert fired == {"sibling": 0, "finish": 1}

    def when_a_thread_has_one_checkpoint():
        def it_rewrites_the_thread():
            saver = MemorySaver()
            cfg = _cfg("seeded")

            class _OldGate(Interrupted):
                pass

            saver.serde = NamespaceAwareSerde(events=(Started, _OldGate))
            EventGraph([_completes], checkpointer=saver).compiled.update_state(
                cfg, pad_causes({"events": [_OldGate()]}, None), as_node="__seed__"
            )
            assert saver.get_tuple(cfg).parent_config is None

            @migrate_from(_OldGate.__qualname__, in_module=_OldGate.__module__)
            class _NewGate(Interrupted):
                pass

            saver.serde = NamespaceAwareSerde(events=(Started, _NewGate))
            graph = EventGraph([_completes], checkpointer=saver)

            [thread] = graph.event_store.rewrite_store(thread_ids=["seeded"]).threads

            assert thread.status == "rewrite"
            assert (_NewGate.__module__, _NewGate.__qualname__) in _stored_identities(
                saver, "seeded"
            )

        def it_keeps_the_checkpoint_id_and_reports_unchanged_on_a_second_run():
            saver = MemorySaver()
            graph, cfg, _old, _new = _renamed_history_pair(saver, "t1")
            checkpoint_id = saver.get_tuple(cfg).checkpoint["id"]

            graph.event_store.rewrite_store(thread_ids=["t1"])

            assert saver.get_tuple(cfg).checkpoint["id"] == checkpoint_id
            [thread] = graph.event_store.plan_rewrite(thread_ids=["t1"]).threads
            assert thread.status == "unchanged"

    def when_a_class_stage_transform_returns_bytes_equal_to_the_stored_ones():
        def it_reads_the_thread_as_unchanged():
            saver = MemorySaver()
            graph, _held = _class_stage_transform(saver, _as_tuple, ("a",))

            [thread] = graph.event_store.rewrite_store(thread_ids=["t1"]).threads

            assert thread.status == "unchanged"

        def it_rewrites_a_renamed_thread_once():
            saver = MemorySaver()

            class _OldHeld(IntegrationEvent):
                value: typing.Any = None

            @on(Started)
            def make(event: Started) -> _OldHeld:
                return _OldHeld(value=("a",))

            saver.serde = NamespaceAwareSerde(events=(Started, _OldHeld))
            EventGraph([make], checkpointer=saver).invoke(
                Started(data="x"), config=_cfg("t1")
            )

            @migrate_from(_OldHeld.__qualname__, in_module=_OldHeld.__module__)
            class _Held(IntegrationEvent):
                value: typing.Any = None

            operation = TransformFields(_Held.__module__, _Held.__qualname__, _as_tuple)
            saver.serde = NamespaceAwareSerde(
                events=(Started, _Held), migrations=[Migration(operations=(operation,))]
            )
            graph = EventGraph([_completes], checkpointer=saver)

            [first] = graph.event_store.rewrite_store(thread_ids=["t1"]).threads
            [second] = graph.event_store.plan_rewrite(thread_ids=["t1"]).threads

            assert (first.status, second.status) == ("rewrite", "unchanged")

    def when_a_custom_saver_overwrites_a_checkpoint():
        def it_stores_the_live_identity():
            saver = DictSaver()
            graph, cfg, old, new = _renamed_history_pair(saver, "t1")

            report = graph.event_store.rewrite_store(thread_ids=["t1"])

            assert [t.status for t in report.threads] == ["rewrite"]
            stored = _dict_identities(saver, cfg)
            assert (old.__module__, old.__qualname__) not in stored
            assert (new.__module__, new.__qualname__) in stored


def describe_rewrite_store_refusals():
    # Each refusal names what to do. None writes anything.

    def _only(report):
        [thread] = report.threads
        assert thread.status == "refused", thread
        return thread

    def when_the_log_holds_an_entry_that_is_not_an_event():
        def _langgraph_written(saver: MemorySaver) -> EventGraph:
            """A thread that LangGraph's own serializer wrote. Its class is
            defined inside this helper, so it never imports again."""

            class _Gone(IntegrationEvent):
                note: str = ""

            @on(Started)
            def make(event: Started) -> _Gone:
                return _Gone(note="x")

            saver.serde = JsonPlusSerializer()
            EventGraph([make], checkpointer=saver).invoke(
                Started(data="x"), config=_cfg("t1")
            )
            saver.serde = NamespaceAwareSerde(events=(Started,))
            return EventGraph([_completes], checkpointer=saver)

        def _refused_reason() -> str:
            graph = _langgraph_written(MemorySaver())

            thread = _only(graph.event_store.plan_rewrite(thread_ids=["t1"]))

            assert "delete_thread()" in thread.reason
            assert (
                "A run of the thread stores each entry again without its class. "
                "So a restore revives an entry only if the thread has not run "
                "since the class changed."
            ) in thread.reason
            return thread.reason

        def when_langgraph_checkpoint_is_older_than_4_3_0():
            @pytest.mark.skipif(
                A_DATACLASS_THAT_CANNOT_BE_REBUILT_READS_AS_A_DICT,
                reason="langgraph-checkpoint 4.3.0 or newer returns a dict",
            )
            def it_refuses_the_thread_and_names_NoneType():
                assert _refused_reason().startswith(
                    "channel 'events' holds 1 entry that revives as NoneType, not "
                    "as an event."
                )

        def when_langgraph_checkpoint_is_4_3_0_or_newer():
            @pytest.mark.skipif(
                not A_DATACLASS_THAT_CANNOT_BE_REBUILT_READS_AS_A_DICT,
                reason="langgraph-checkpoint older than 4.3.0 returns None",
            )
            def it_refuses_the_thread_and_names_dict():
                assert _refused_reason().startswith(
                    "channel 'events' holds 1 entry that revives as dict, not as "
                    "an event."
                )

        def when_a_completed_sibling_write_holds_the_entry():
            # The thread paused in its first superstep, so its history
            # holds no record that a migration rewrites.
            def _paused_beside_the_entry(saver: MemorySaver) -> EventGraph:
                class _Gone(IntegrationEvent):
                    pass

                @on(Started)
                def wait(event: Started) -> _Hold:
                    return _Hold()

                @on(Started)
                def make(event: Started) -> _Gone:
                    return _Gone()

                saver.serde = JsonPlusSerializer()
                graph = EventGraph([wait, make], checkpointer=saver)
                graph.invoke(Started(data="x"), config=_cfg("t1"))
                saver.serde = NamespaceAwareSerde(events=(Started, _Hold))
                return graph

            def _refusal() -> tuple[str, str]:
                """The reason of the refusal, and its start up to the
                class name of the entry."""
                saver = MemorySaver()
                graph = _paused_beside_the_entry(saver)

                thread = _only(graph.event_store.rewrite_store(thread_ids=["t1"]))

                start = (
                    f"thread has a completed task write on task "
                    f"{_task_writing(saver, _cfg('t1'), 'events')!r} in channel "
                    f"'events' that holds 1 entry that revives as "
                )
                return thread.reason, start

            def when_langgraph_checkpoint_is_older_than_4_3_0():
                @pytest.mark.skipif(
                    A_DATACLASS_THAT_CANNOT_BE_REBUILT_READS_AS_A_DICT,
                    reason="langgraph-checkpoint 4.3.0 or newer returns a dict",
                )
                def it_names_the_task_the_channel_and_NoneType():
                    reason, start = _refusal()

                    assert reason.startswith(f"{start}NoneType, not as an event. ")
                    assert reason.endswith(
                        "delete_thread() if nobody needs it, then rerun"
                    )

            def when_langgraph_checkpoint_is_4_3_0_or_newer():
                @pytest.mark.skipif(
                    not A_DATACLASS_THAT_CANNOT_BE_REBUILT_READS_AS_A_DICT,
                    reason="langgraph-checkpoint older than 4.3.0 returns None",
                )
                def it_names_the_task_the_channel_and_dict():
                    reason, start = _refusal()

                    assert reason.startswith(f"{start}dict, not as an event. ")
                    assert reason.endswith(
                        "add each class to allowed_msgpack_modules, then rerun"
                    )

            async def it_refuses_the_thread_through_the_async_saver():
                graph = _paused_beside_the_entry(MemorySaver())

                thread = _only(
                    await graph.event_store.arewrite_store(thread_ids=["t1"])
                )

                assert thread.reason.startswith(
                    "thread has a completed task write on task "
                )

        def when_the_allow_list_of_the_serde_blocks_its_class():
            def it_names_the_allow_list():
                saver = MemorySaver(serde=JsonPlusSerializer())

                @on(Started)
                def make(event: Started) -> _Go:
                    return _Go()

                EventGraph([make], checkpointer=saver).invoke(
                    Started(data="x"), config=_cfg("t1")
                )
                saver.serde = NamespaceAwareSerde(
                    events=(Started, _Go), allowed_msgpack_modules=None
                )
                graph = EventGraph([_completes], checkpointer=saver)

                thread = _only(graph.event_store.plan_rewrite(thread_ids=["t1"]))

                assert thread.reason.startswith(
                    "channel 'events' holds 2 entries that revive as dict, not as "
                    "events."
                )
                assert thread.reason.endswith(
                    "Then add each class to allowed_msgpack_modules, then rerun"
                )

        def it_writes_nothing():
            saver = MemorySaver()
            graph = _langgraph_written(saver)
            blobs = dict(saver.blobs)

            graph.event_store.rewrite_store(thread_ids=["t1"])

            assert saver.blobs == blobs

    def when_a_migration_builds_a_value_that_fails_validation():
        def it_refuses_the_thread_and_names_the_class_and_field():
            saver = MemorySaver()

            class _Old(IntegrationEvent):
                note: str = ""

            @on(Started)
            def make(event: Started) -> _Old:
                return _Old(note="x")

            saver.serde = NamespaceAwareSerde(events=(Started, _Old))
            EventGraph([make], checkpointer=saver).invoke(
                Started(data="x"), config=_cfg("t1")
            )

            @migrate_from(
                _Old.__qualname__,
                in_module=_Old.__module__,
                transform=_unvalidated_spec,
            )
            class _New(IntegrationEvent):
                note: str = ""
                spec: _Spec | None = None

            saver.serde = NamespaceAwareSerde(events=(Started, _New))
            graph = EventGraph([_completes], checkpointer=saver)
            blobs = dict(saver.blobs)

            thread = _only(graph.event_store.rewrite_store(thread_ids=["t1"]))

            assert thread.reason.startswith(
                "the rewritten value in channel 'events' holds an invalid _Spec in "
                f"{_New.__qualname__}.spec: 1 validation error for _Spec kind"
            )
            assert saver.blobs == blobs

    def when_a_migration_replaces_a_stored_model():
        def with_a_model_that_fails_validation():
            def it_refuses_the_thread_and_names_the_class_and_field():
                saver = MemorySaver()

                class _Old(IntegrationEvent):
                    spec: object = None

                @on(Started)
                def make(event: Started) -> _Old:
                    return _Old(spec=_Spec(kind="a"))

                saver.serde = NamespaceAwareSerde(events=(Started, _Old))
                EventGraph([make], checkpointer=saver).invoke(
                    Started(data="x"), config=_cfg("t1")
                )

                @migrate_from(
                    _Old.__qualname__,
                    in_module=_Old.__module__,
                    transform=lambda kw: {
                        **kw,
                        "spec": _Spec.model_construct(kind=None),
                    },
                )
                class _New(IntegrationEvent):
                    spec: object = None

                saver.serde = NamespaceAwareSerde(events=(Started, _New))
                graph = EventGraph([_completes], checkpointer=saver)

                thread = _only(graph.event_store.plan_rewrite(thread_ids=["t1"]))

                assert thread.reason.startswith(
                    "the rewritten value in channel 'events' holds an invalid _Spec in "
                    f"{_New.__qualname__}.spec: 1 validation error for _Spec kind"
                )

    def when_a_stored_model_does_not_rebuild_from_its_dump():
        # LangGraph revives such a model with ``model_construct``. No
        # migration built it, so an accepted rewrite stores what the store
        # holds.
        @pytest.mark.parametrize(
            "model",
            [
                _Aliased(X=1),
                _ForbidComputed(a=1),
                _Serialized(when=1),
                _NeedsContext.model_validate({"a": 1}, context={"k": 1}),
            ],
            ids=type,
        )
        @pytest.mark.parametrize("path", ["sync", "async"])
        async def it_rewrites_the_thread(model: BaseModel, path: str):
            saver = MemorySaver()

            class _Old(IntegrationEvent):
                held: object = None

            @on(Started)
            def make(event: Started) -> _Old:
                return _Old(held=model)

            saver.serde = NamespaceAwareSerde(events=(Started, _Old))
            EventGraph([make], checkpointer=saver).invoke(
                Started(data="x"), config=_cfg("t1")
            )

            @migrate_from(_Old.__qualname__, in_module=_Old.__module__)
            class _New(IntegrationEvent):
                held: object = None

            saver.serde = NamespaceAwareSerde(events=(Started, _New))
            graph = EventGraph([_completes], checkpointer=saver)

            async def rewrite(**accept: bool):
                if path == "sync":
                    return graph.event_store.rewrite_store(thread_ids=["t1"], **accept)
                return await graph.event_store.arewrite_store(
                    thread_ids=["t1"], **accept
                )

            refused = await rewrite()
            report = await rewrite(accept_raw_revive=True)

            assert "revives raw" in refused.threads[0].reason
            assert [(t.status, t.reason) for t in report.threads] == [("rewrite", "")]

    def when_a_class_stage_transform_does_not_settle():
        def it_refuses_the_thread_before_the_write():
            saver = MemorySaver()
            graph, held = _class_stage_transform(saver, _bump, 1)
            blobs = dict(saver.blobs)

            thread = _only(graph.event_store.rewrite_store(thread_ids=["t1"]))

            assert thread.reason == (
                f"a migration of {_identity(held)} does not settle: a read of the "
                f"rewritten value in channel 'events' changes it again. Make "
                f"each class-stage transform return its own output unchanged. "
                f"Do not remove a field of the live class. Set it to a value "
                f"instead, then rerun"
            )
            assert saver.blobs == blobs

        async def it_refuses_the_thread_through_the_async_saver():
            saver = MemorySaver()
            graph, held = _class_stage_transform(saver, _bump, 1)

            thread = _only(await graph.event_store.arewrite_store(thread_ids=["t1"]))

            assert thread.reason.startswith(
                f"a migration of {_identity(held)} does not settle: "
            )

    def when_a_class_stage_transform_builds_a_value_that_cannot_be_encoded():
        def it_refuses_the_thread_and_names_the_encode_error():
            saver = MemorySaver()
            graph, _held = _class_stage_transform(saver, _opaque, 1)

            thread = _only(graph.event_store.plan_rewrite(thread_ids=["t1"]))

            assert thread.reason.startswith(
                "cannot encode the value in channel 'events' ("
            )

    def when_the_history_cannot_revive():
        def it_asks_for_a_tombstone_first():
            saver = MemorySaver()

            class _Deleted(Interrupted):
                pass

            @on(Started)
            def wait(event: Started) -> _Deleted:
                return _Deleted()

            cfg = _cfg("t1")
            saver.serde = NamespaceAwareSerde(events=(Started, _Deleted))
            graph = EventGraph([wait, _go_ends], checkpointer=saver)
            graph.invoke(Started(data="x"), config=cfg)
            graph.resume(_Go(), config=cfg)
            saver.serde = NamespaceAwareSerde(events=(Started,))
            with saver.serde.tolerate_unresolved():
                before = saver.get_tuple(cfg).checkpoint["channel_versions"]

            thread = _only(
                EventGraph([_completes], checkpointer=saver).event_store.rewrite_store(
                    thread_ids=["t1"]
                )
            )

            assert "_Deleted" in thread.reason
            assert "tombstone" in thread.reason
            with saver.serde.tolerate_unresolved():
                assert saver.get_tuple(cfg).checkpoint["channel_versions"] == before

    def when_a_completed_sibling_write_holds_a_migrated_record():
        def it_names_the_task_the_channel_and_the_record():
            saver = MemorySaver()

            class _Pause(Interrupted):
                pass

            class _OldSide(IntegrationEvent):
                pass

            @on(Started)
            def wait(event: Started) -> _Pause:
                return _Pause()

            @on(Started)
            def side(event: Started) -> _OldSide:
                return _OldSide()

            cfg = _cfg("t1")
            saver.serde = NamespaceAwareSerde(events=(Started, _Pause, _OldSide))
            EventGraph([wait, side], checkpointer=saver).invoke(
                Started(data="x"), config=cfg
            )

            @migrate_from(_OldSide.__qualname__, in_module=_OldSide.__module__)
            class _NewSide(IntegrationEvent):
                pass

            saver.serde = NamespaceAwareSerde(events=(Started, _Pause, _NewSide))
            graph = EventGraph([wait], checkpointer=saver)

            thread = _only(graph.event_store.rewrite_store(thread_ids=["t1"]))

            assert thread.reason == (
                f"thread has a completed task write on task "
                f"{_task_writing(saver, cfg, 'events')!r} in channel 'events' "
                f"that holds {_identity(_OldSide)}, which a migration rewrites; "
                f"resume or abandon it, then rerun"
            )

    def when_an_unpaused_thread_holds_a_completed_write_to_migrate():
        def it_names_the_abandon_call_that_clears_it():
            saver = _CrashingSaver()
            graph, cfg, old = _failed_beside_a_sibling(saver, "t1")

            thread = _only(graph.event_store.rewrite_store(thread_ids=["t1"]))

            assert thread.reason == (
                f"thread has a completed task write on task "
                f"{_task_writing(saver, cfg, 'events')!r} in channel 'events' "
                f"that holds {_identity(old)}, which a migration rewrites; "
                f"abandon it with abandon(config, require_interrupt=False), "
                f"then rerun"
            )

        def when_the_thread_is_abandoned_as_the_reason_says():
            def it_leaves_nothing_to_refuse():
                saver = _CrashingSaver()
                graph, cfg, _old = _failed_beside_a_sibling(saver, "t1")
                graph.event_store.abandon(cfg, require_interrupt=False)

                [thread] = graph.event_store.rewrite_store(thread_ids=["t1"]).threads

                assert thread.status == "unchanged"

    def when_the_saver_returns_a_write_that_the_serde_did_not_decode():
        def it_refuses_the_write_it_cannot_read():
            saver = _CopyingSaver()
            graph, cfg, _fired = _paused_beside_a_sibling(saver, "t1", emits=False)

            thread = _only(graph.event_store.rewrite_store(thread_ids=["t1"]))

            assert thread.reason.startswith(
                f"thread has a completed task write on task "
                f"{_task_writing(saver, cfg, 'events')!r} in channel "
            )
            assert thread.reason.endswith(
                " that get_tuple() of the checkpointer returns as another object "
                "than the one that its serde decoded, for example as a copy, so "
                "the rewrite cannot read it; resume or abandon it, then rerun. "
                "To let the rewrite read such a write, make get_tuple() return "
                "the write values that the serde decoded"
            )

    def when_a_completed_sibling_write_holds_a_dropped_class():
        def it_names_the_task_the_channel_and_the_class():
            saver = MemorySaver()
            graph, cfg, _fired = _paused_beside_a_sibling(saver, "t1", emits=True)

            thread = _only(
                graph.event_store.rewrite_store(drop=(_SideDone,), thread_ids=["t1"])
            )

            assert thread.reason == (
                f"thread has a completed task write on task "
                f"{_task_writing(saver, cfg, 'events')!r} in channel 'events' "
                f"that holds {_identity(_SideDone)}, a class in drop; resume or "
                f"abandon it, then rerun"
            )

    def when_a_completed_sibling_write_holds_a_position_that_the_drop_moves():
        def it_names_the_task_and_the_channel():
            saver = MemorySaver()
            graph, cfg, _fired = _paused_beside_a_sibling(saver, "t1", emits=True)

            thread = _only(
                graph.event_store.rewrite_store(drop=(Started,), thread_ids=["t1"])
            )

            assert thread.reason == (
                f"thread has a completed task write on task "
                f"{_task_writing(saver, cfg, 'causes')!r} in channel 'causes' "
                f"that holds an index into channel 'events', and drop removes an "
                f"event from that channel, so the index would point to another "
                f"event; resume or abandon it, then rerun"
            )

    def when_the_pending_interrupt_is_a_dropped_class():
        def it_asks_to_abandon_first():
            saver = MemorySaver()

            class _Retiring(Interrupted):
                pass

            @on(Started)
            def wait(event: Started) -> _Retiring:
                return _Retiring()

            cfg = _cfg("t1")
            saver.serde = NamespaceAwareSerde(events=(Started, _Retiring))
            graph = EventGraph([wait], checkpointer=saver)
            graph.invoke(Started(data="x"), config=cfg)

            thread = _only(
                graph.event_store.rewrite_store(drop=(_Retiring,), thread_ids=["t1"])
            )

            assert "paused on" in thread.reason
            assert "abandon" in thread.reason

    def when_a_dropped_event_is_pending_dispatch_on_a_paused_thread():
        def it_asks_to_resume_or_abandon_first():
            saver = MemorySaver()

            class _Retiring(Interrupted):
                pass

            class _LivePause(Interrupted):
                pass

            @on(Started)
            def wait(event: Started) -> _Retiring:
                return _Retiring()

            @on(_Retiring)
            def after(event: _Retiring) -> _LivePause:
                return _LivePause()

            cfg = _cfg("t1")
            saver.serde = NamespaceAwareSerde(events=(Started, _Retiring, _LivePause))
            graph = EventGraph([wait, after], checkpointer=saver)
            graph.invoke(Started(data="x"), config=cfg)
            graph.resume(_Go(), config=cfg)
            pending = saver.get_tuple(cfg).checkpoint["channel_values"]["_pending"]
            assert any(isinstance(e, _Retiring) for e in pending)

            thread = _only(
                graph.event_store.rewrite_store(drop=(_Retiring,), thread_ids=["t1"])
            )

            assert "pending dispatch" in thread.reason
            assert "resume or abandon" in thread.reason

    def when_a_dropped_event_sits_in_a_reducer_value():
        def it_refuses_naming_the_channel():
            saver = MemorySaver()

            class _Retiring(Interrupted):
                pass

            @on(Started)
            def wait(event: Started) -> _Retiring:
                return _Retiring()

            gates = Reducer[_Retiring, Any](
                "gates", event_type=_Retiring, fn=lambda e: [e]
            )
            cfg = _cfg("t1")
            saver.serde = NamespaceAwareSerde(events=(Started, _Retiring))
            graph = EventGraph([wait, _go_ends], reducers=[gates], checkpointer=saver)
            graph.invoke(Started(data="x"), config=cfg)
            graph.resume(_Go(), config=cfg)
            values = saver.get_tuple(cfg).checkpoint["channel_values"]
            assert any(isinstance(e, _Retiring) for e in values["gates"])

            thread = _only(
                graph.event_store.rewrite_store(drop=(_Retiring,), thread_ids=["t1"])
            )

            assert " remains in channel 'gates' after the drop; " in thread.reason
            assert thread.reason.endswith("leave the class in place")

    def when_a_dropped_event_is_nested_in_a_field():
        def it_refuses_naming_the_channel():
            saver = MemorySaver()

            @on(Started)
            def carry(event: Started) -> _Carrier:
                return _Carrier(inner=_Inner())

            cfg = _cfg("t1")
            saver.serde = NamespaceAwareSerde(events=(Started, _Carrier, _Inner))
            graph = EventGraph([carry], checkpointer=saver)
            graph.invoke(Started(data="x"), config=cfg)

            thread = _only(
                graph.event_store.rewrite_store(drop=(_Inner,), thread_ids=["t1"])
            )

            assert thread.reason.startswith(
                "_Inner remains in channel 'events' after the drop; "
            )

    def when_a_thread_id_has_no_checkpoint():
        def it_reports_the_id_so_a_typo_is_visible():
            saver = MemorySaver()
            graph, _config, _old, _new = _renamed_history_pair(saver, "t1")

            report = graph.event_store.plan_rewrite(thread_ids=["t1", "t-typo"])

            assert [(t.thread_id, t.status) for t in report.threads] == [
                ("t1", "rewrite"),
                ("t-typo", "refused"),
            ]
            assert report.threads[1].reason == "no checkpoint for this thread id"

        def it_does_not_judge_its_values():
            saver = MemorySaver()
            graph, _config, _old, _new = _renamed_history_pair(saver, "t1")

            report = graph.event_store.plan_rewrite(thread_ids=["t1", "t-typo"])

            assert report.threads[0].values == ValueJudgment()
            assert report.threads[1].values is None

        async def it_reports_the_id_through_the_async_saver():
            saver = _AsyncOnlySaver()
            graph, _config, _old, _new = await _arenamed_history_pair(saver, "t1")

            report = await graph.event_store.aplan_rewrite(thread_ids=["t1", "t-typo"])

            assert [(t.thread_id, t.status) for t in report.threads] == [
                ("t1", "rewrite"),
                ("t-typo", "refused"),
            ]
            assert report.threads[1].reason == "no checkpoint for this thread id"

    def when_a_failed_task_left_an_error_write():
        def it_asks_to_run_or_abandon_the_thread():
            saver = MemorySaver()

            class _OldGate(Interrupted):
                pass

            @on(Started)
            def wait(event: Started) -> _OldGate:
                return _OldGate()

            @on(_Go)
            def explode(event: _Go) -> Ended:
                raise RuntimeError("boom")

            cfg = _cfg("t1")
            saver.serde = NamespaceAwareSerde(events=(Started, _OldGate))
            graph = EventGraph([wait, explode], checkpointer=saver)
            graph.invoke(Started(data="x"), config=cfg)
            with pytest.raises(RuntimeError, match="boom"):
                graph.resume(_Go(), config=cfg)
            channels = {c for _t, c, _v in saver.get_tuple(cfg).pending_writes}
            assert "__error__" in channels

            @migrate_from(_OldGate.__qualname__, in_module=_OldGate.__module__)
            class _NewGate(Interrupted):
                pass

            saver.serde = NamespaceAwareSerde(events=(Started, _NewGate))
            graph = EventGraph([wait, explode], checkpointer=saver)

            thread = _only(graph.event_store.rewrite_store(thread_ids=["t1"]))

            assert thread.reason == (
                "thread has a pending __error__ write from a failed task; run "
                "it again, or abandon it with abandon(config, "
                "require_interrupt=False), then rerun"
            )

        def when_the_thread_is_abandoned_as_the_reason_says():
            def it_leaves_nothing_to_refuse():
                saver = MemorySaver()
                graph, cfg, _old = _failed_beside_a_sibling(saver, "t1")
                channels = {c for _t, c, _v in saver.get_tuple(cfg).pending_writes}
                assert "__error__" in channels
                graph.event_store.abandon(cfg, require_interrupt=False)

                [thread] = graph.event_store.rewrite_store(thread_ids=["t1"]).threads

                assert thread.status == "unchanged"

    def when_a_value_cannot_be_encoded():
        def it_refuses_the_thread_instead_of_aborting_the_walk():
            from langgraph_events._rewrite import _verify_value

            serde = NamespaceAwareSerde(events=(Started,))

            problem, _identities = _verify_value(
                serde,
                [Started(), object()],
                "events",
                set(),
                set(),
                frozenset(),
            )

            assert problem is not None
            assert problem.startswith("cannot encode the value")

    def when_the_thread_advances_during_the_write():
        def it_reports_the_thread_and_asks_for_a_rerun():
            saver = _AdvancingSaver()
            graph, _config, _old, _new = _renamed_history_pair(saver, "t1")

            thread = _only(graph.event_store.rewrite_store(thread_ids=["t1"]))

            assert thread.reason == "thread advanced during the rewrite; rerun"

    def when_the_saver_does_not_overwrite_a_checkpoint():
        def it_refuses_the_thread_and_names_the_saver_behaviour():
            saver = DictSaver(put_overwrites=False)
            graph, cfg, old, _new = _renamed_history_pair(saver, "t1")
            checkpoint_id = _checkpoint_id(saver, cfg)

            thread = _only(graph.event_store.rewrite_store(thread_ids=["t1"]))

            assert thread.reason.startswith(
                f"the saver did not overwrite checkpoint {checkpoint_id}; "
            )
            assert (old.__module__, old.__qualname__) in _dict_identities(saver, cfg)

        async def it_refuses_the_thread_through_the_async_saver():
            saver = DictSaver(put_overwrites=False)
            graph, cfg, _old, _new = await _arenamed_history_pair(saver, "t1")
            checkpoint_id = _checkpoint_id(saver, cfg)

            thread = _only(await graph.event_store.arewrite_store(thread_ids=["t1"]))

            assert thread.reason.startswith(
                f"the saver did not overwrite checkpoint {checkpoint_id}; "
            )

    def when_the_saver_does_not_overwrite_an_interrupt_write():
        def it_refuses_the_paused_thread():
            saver = DictSaver(writes_overwrite=False)
            graph, cfg = _paused_on_renamed_interrupt(saver, "t1")
            checkpoint_id = _checkpoint_id(saver, cfg)

            thread = _only(graph.event_store.rewrite_store(thread_ids=["t1"]))

            assert thread.reason == (
                f"the saver did not store the bytes written to checkpoint "
                f"{checkpoint_id}: they read unchanged before the write, but a "
                f"read of the store still migrates them. put_writes() of the "
                f"saver must replace an __interrupt__ write of the same task. "
                f"Fix the saver, then rerun. See 'Checkpointers' in "
                f"docs/migration-gate.md"
            )

    def when_the_saver_keeps_the_old_bytes_under_the_new_versions():
        def it_names_the_put_rule():
            saver = _StaleBlobSaver()
            graph, cfg, _old, _new = _renamed_history_pair(saver, "t1")
            saver.armed = True
            checkpoint_id = _checkpoint_id(saver, cfg)

            thread = _only(graph.event_store.rewrite_store(thread_ids=["t1"]))

            assert thread.reason == (
                f"the saver did not store the bytes written to checkpoint "
                f"{checkpoint_id}: they read unchanged before the write, but a "
                f"read of the store still migrates them. put() of the saver "
                f"must store each channel value it receives under its new "
                f"version. Fix the saver, then rerun. See 'Checkpointers' in "
                f"docs/migration-gate.md"
            )

    def when_the_read_after_the_write_refuses_the_thread():
        def it_reports_the_reason_of_that_read():
            saver = _StrayEntrySaver()
            graph, _config, _old, _new = _renamed_history_pair(saver, "t1")
            saver.armed = True

            thread = _only(graph.event_store.rewrite_store(thread_ids=["t1"]))

            assert thread.reason.startswith(
                "the rewrite is stored, but the read after the write refuses the "
                "thread: channel 'events' holds 1 entry that revives as dict, "
            )

        async def it_reports_the_reason_through_the_async_saver():
            saver = _StrayEntrySaver()
            graph, _config, _old, _new = await _arenamed_history_pair(saver, "t1")
            saver.armed = True

            thread = _only(await graph.event_store.arewrite_store(thread_ids=["t1"]))

            assert thread.reason.startswith(
                "the rewrite is stored, but the read after the write refuses the "
                "thread: channel 'events' holds 1 entry that revives as dict, "
            )


def describe_rewrite_report():
    def describe_a_thread():
        def when_its_values_are_not_given():
            def it_raises():
                with pytest.raises(TypeError, match="values"):
                    ThreadRewrite("t1", "rewrite")  # type: ignore[call-arg]

        def when_values_is_passed_by_position():
            def it_raises():
                with pytest.raises(TypeError, match="positional"):
                    ThreadRewrite("t1", "rewrite", (), {}, "", None)  # type: ignore[call-arg, misc]

    def it_is_exported_at_the_top_level():
        saver = MemorySaver()
        graph, _config, _old, _new = _renamed_history_pair(saver, "t1")

        report = graph.event_store.plan_rewrite(thread_ids=["t1"])

        assert isinstance(report, RewriteReport)
        assert all(isinstance(t, ThreadRewrite) for t in report.threads)

    def it_reads_only_the_listed_threads():
        saver = MemorySaver()
        _renamed_history_pair(saver, "t1")
        graph, _config, _old, _new = _renamed_history_pair(saver, "t2")

        report = graph.event_store.plan_rewrite(thread_ids=["t2"])

        assert [t.thread_id for t in report.threads] == ["t2"]

    def it_prints_a_summary_line_then_each_refused_thread():
        saver = MemorySaver()
        _settled_drop_pair(saver, "gone-a")
        _renamed_history_pair(saver, "gone-b")
        saver.serde = NamespaceAwareSerde(events=(Started,))
        graph = EventGraph([_completes], checkpointer=saver)
        graph.invoke(Started(data="x"), config=_cfg("plain"))

        report = graph.event_store.plan_rewrite(
            thread_ids=["gone-a", "gone-b", "plain"]
        )

        lines = str(report).splitlines()
        assert lines[0] == "plan: 3 threads, 0 rewrite, 1 unchanged, 2 refused"
        assert [t.thread_id for t in report.refused] == ["gone-a", "gone-b"]
        assert lines[1].startswith("  gone-a: refused, history names")
        assert lines[2].startswith("  gone-b: refused, history names")

    def it_says_rewritten_once_applied():
        saver = MemorySaver()
        graph, _config, _old, _new = _renamed_history_pair(saver, "t1")

        report = graph.event_store.rewrite_store(thread_ids=["t1"])

        assert str(report) == "applied: 1 thread, 1 rewrite, 0 unchanged, 0 refused"

    def it_names_each_event_that_a_plan_drops():
        saver = MemorySaver()
        graph, _cfg, retiring = _settled_drop_pair(saver, "t1")

        report = graph.event_store.plan_rewrite(drop=(retiring,), thread_ids=["t1"])

        assert str(report) == (
            "plan: 1 thread, 1 rewrite, 0 unchanged, 0 refused\n"
            "  t1: drops 1 event of "
            "test_rewrite_store:_settled_drop_pair.<locals>._Retiring"
        )


def describe_async_twins():
    # The consumer's AsyncPostgresSaver refuses a sync checkpointer call
    # from the running loop. Every read and write must go through the
    # async API.

    def when_a_root_thread_holds_a_renamed_identity():
        async def it_plans_through_the_async_saver():
            saver = _AsyncOnlySaver()
            graph, _config, old, new = await _arenamed_history_pair(saver, "t1")

            report = await graph.event_store.aplan_rewrite(thread_ids=["t1"])

            assert report.applied is False
            [thread] = report.threads
            assert thread.migrated == ((_identity(old), _identity(new)),)

        async def it_rewrites_through_the_async_saver():
            saver = _AsyncOnlySaver()
            graph, _config, old, new = await _arenamed_history_pair(saver, "t1")

            report = await graph.event_store.arewrite_store(thread_ids=["t1"])

            assert report.applied is True
            [thread] = report.threads
            assert thread.status == "rewrite"
            stored = await _astored_identities(saver, "t1")
            assert (old.__module__, old.__qualname__) not in stored
            assert (new.__module__, new.__qualname__) in stored
            [again] = (await graph.event_store.aplan_rewrite(thread_ids=["t1"])).threads
            assert again.status == "unchanged"


def describe_documented_retirement_sequence():
    # The sequence under "Retiring an Interrupted subclass" in
    # docs/event-migrations.md, run verbatim against a store that holds
    # one thread paused on the class and one that already answered it.

    def it_retires_the_class_end_to_end():
        saver = MemorySaver()

        class EventClass(Interrupted):
            pass

        @on(Started)
        def wait(event: Started) -> EventClass:
            return EventClass()

        saver.serde = NamespaceAwareSerde(events=(Started, EventClass))
        graph = EventGraph([wait, _go_ends], checkpointer=saver)
        graph.invoke(Started(data="x"), config=_cfg("paused"))
        graph.invoke(Started(data="x"), config=_cfg("answered"))
        graph.resume(_Go(), config=_cfg("answered"))

        # 1. The server-side query returns every thread id in the store.
        thread_ids = ["paused", "answered"]
        assert thread_ids, "the query returned no thread ids"
        # 2. and 3.
        for config in graph.event_store.threads_paused_on(
            EventClass, thread_ids=thread_ids
        ):
            graph.event_store.abandon(config, reason="retiring EventClass")
        assert (
            graph.event_store.threads_paused_on(EventClass, thread_ids=thread_ids) == []
        )
        # 4.
        report = graph.event_store.plan_rewrite(
            drop=(EventClass,), thread_ids=thread_ids
        )
        assert not report.refused
        assert {t.thread_id for t in report.threads} == {"paused", "answered"}
        # 5.
        report = graph.event_store.rewrite_store(
            drop=(EventClass,), thread_ids=thread_ids
        )
        assert not report.refused
        # 6. The class is deleted: a serde that no longer reaches it.
        saver.serde = NamespaceAwareSerde(events=(Started,))
        graph = EventGraph([_completes], checkpointer=saver)
        # 7.
        assert graph.event_store.unrevivable_threads(thread_ids=thread_ids) == {}
