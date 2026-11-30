"""A value class keeps its name and reshapes its stored fields on read."""

import base64
import contextlib
import enum
import json
import os
import subprocess
import sys
import types
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple, TypedDict

import ormsgpack
import pydantic
import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import _option

from langgraph_events import EventGraph, IntegrationEvent, on
from langgraph_events.serde import (
    NamespaceAwareSerde,
    UnreachableMigrationWarning,
    transform_fields,
)
from langgraph_events.serde.migrations import (
    Invocation,
    Migration,
    MigrationTarget,
    MoveValue,
    SurvivedRelease,
    UnrevivableValue,
    check,
    rewrite_live_set,
    update_baseline,
)
from langgraph_events.serde.migrations._baseline import Baseline

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from langgraph.checkpoint.base import BaseCheckpointSaver

_HERE = __name__


def legacy_place(fields: dict[str, Any]) -> dict[str, Any]:
    """The old bool ``replaces_current`` becomes ``place``."""
    if "replaces_current" in fields:
        fields["place"] = "after" if fields.pop("replaces_current") else None
    return fields


@transform_fields(legacy_place)
class Change(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid")

    amendment: str
    place: str | None
    resume_id: uuid.UUID | None = None


def legacy_request(fields: dict[str, Any]) -> dict[str, Any]:
    """The dump of a request holds each change as a plain dict."""
    if isinstance(fields.get("change"), dict):
        fields["change"] = legacy_place(fields["change"])
    fields["earlier"] = [legacy_place(c) for c in fields.get("earlier") or []]
    return fields


@transform_fields(legacy_request)
class Request(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid")

    change: Change
    earlier: list[Change] = []


def legacy_total(fields: dict[str, Any]) -> dict[str, Any]:
    """The old ``count`` becomes ``total``."""
    if "count" in fields:
        fields["total"] = fields.pop("count")
    return fields


def refuse_total(fields: dict[str, Any]) -> dict[str, Any]:
    raise KeyError("total")


@transform_fields(legacy_total)
@dataclass(frozen=True)
class Tally:
    total: int


@transform_fields(legacy_total)
class Pair(NamedTuple):
    total: int
    label: str = ""


@dataclass
class Plain:
    total: int


@dataclass
class Stranger:
    total: int


@transform_fields(legacy_total)
class Leaf(pydantic.BaseModel):
    total: int


class Branch(pydantic.BaseModel):
    leaf: Leaf


def legacy_root(fields: dict[str, Any]) -> dict[str, Any]:
    """Two levels: the root calls the leaf transform on ``branch.leaf``."""
    branch = fields.get("branch")
    if isinstance(branch, dict) and isinstance(branch.get("leaf"), dict):
        branch["leaf"] = legacy_total(branch["leaf"])
    return fields


@transform_fields(legacy_root)
class Root(pydantic.BaseModel):
    branch: Branch


def legacy_node(fields: dict[str, Any]) -> dict[str, Any]:
    """A recursive model: the transform recurses into its own children."""
    fields = legacy_total(fields)
    fields["children"] = [legacy_node(c) for c in fields.get("children") or []]
    return fields


@transform_fields(legacy_node)
class Node(pydantic.BaseModel):
    total: int
    children: list[Node] = []


def keep_fields(fields: dict[str, Any]) -> dict[str, Any]:
    """Changes nothing, but rebuilds the dict in another key order."""
    return dict(reversed(fields.items()))


@transform_fields(keep_fields)
class Tagged(pydantic.BaseModel):
    name: str
    tags: set[str] = set()


def legacy_note(fields: dict[str, Any]) -> dict[str, Any]:
    if "text" in fields:
        fields["body"] = fields.pop("text")
    return fields


class Noted(IntegrationEvent):
    body: str = ""


@transform_fields(legacy_note)
@dataclass
class Envelope:
    body: str
    event: Noted | None = None


class Asked(IntegrationEvent):
    change: Change | None = None
    request: Request | None = None
    tally: Tally | None = None
    pair: Pair | None = None
    plain: Plain | None = None


class Retold(IntegrationEvent):
    request: Request | None = None


class Grown(IntegrationEvent):
    root: Root | None = None
    node: Node | None = None
    tagged: Tagged | None = None
    envelope: Envelope | None = None


_RESUME = uuid.UUID(int=7)


def _serde(**kwargs: Any) -> NamespaceAwareSerde:
    return NamespaceAwareSerde(events=[Asked, Retold, Grown], **kwargs)


def _ext(code: int, name: str, fields: dict[str, Any]) -> ormsgpack.Ext:
    """A stored record of the value class *name* of this module."""
    payload: list[object] = [_HERE, name, fields]
    if code == 5:
        payload.append("model_validate_json")
    return ormsgpack.Ext(code, ormsgpack.packb(payload, option=_option))


def _event(name: str, **fields: object) -> tuple[str, bytes]:
    """A stored event of this module, as an earlier release wrote it."""
    record = ormsgpack.packb([_HERE, name, fields], option=_option)
    return "msgpack", ormsgpack.packb(ormsgpack.Ext(100, record), option=_option)


_OLD_CHANGE = {"amendment": "a", "replaces_current": True, "resume_id": None}
_OLD_REQUEST = {
    "change": {"amendment": "b", "replaces_current": False, "resume_id": None},
    "earlier": [{"amendment": "c", "replaces_current": True, "resume_id": None}],
}
_NEW_REQUEST = Request(
    change=Change(amendment="b", place=None),
    earlier=[Change(amendment="c", place="after")],
)


def describe_a_transformed_value():
    def when_an_event_field_holds_the_old_shape():
        def it_revives_the_new_fields():
            data = _event("Asked", change=_ext(5, "Change", _OLD_CHANGE))

            assert _serde().loads_typed(data).change == Change(
                amendment="a", place="after"
            )

    def when_two_events_hold_the_old_shape_in_another_value():
        @pytest.mark.parametrize("event", ["Asked", "Retold"])
        def it_revives_the_inner_fields(event: str):
            data = _event(event, request=_ext(5, "Request", _OLD_REQUEST))

            assert _serde().loads_typed(data).request == _NEW_REQUEST

    def when_the_value_has_the_new_shape():
        def it_revives_it_unchanged():
            new = Asked(change=Change(amendment="a", place="after", resume_id=_RESUME))

            assert _serde().loads_typed(_serde().dumps_typed(new)) == new

    def when_a_dump_holds_a_dump():
        def it_runs_the_transform_of_the_named_record():
            root = {"branch": {"leaf": {"count": 3}}}
            data = _event("Grown", root=_ext(5, "Root", root))

            revived = _serde().loads_typed(data).root

            assert revived == Root(branch=Branch(leaf=Leaf(total=3)))

    def when_the_model_holds_itself():
        def it_reshapes_each_level():
            node = {"count": 1, "children": [{"count": 2, "children": []}]}
            data = _event("Grown", node=_ext(5, "Node", node))

            revived = _serde().loads_typed(data).node

            assert revived == Node(total=1, children=[Node(total=2)])

    def when_the_value_is_a_dataclass():
        def it_revives_the_new_fields():
            data = _event("Asked", tally=_ext(2, "Tally", {"count": 3}))

            assert _serde().loads_typed(data).tally == Tally(total=3)

    def when_the_value_is_a_named_tuple():
        def it_revives_the_new_fields():
            data = _event("Asked", pair=_ext(2, "Pair", {"count": 4, "label": "x"}))

            assert _serde().loads_typed(data).pair == Pair(total=4, label="x")

    def when_the_value_holds_an_event():
        def it_keeps_the_event_after_the_transform():
            envelope = {"text": "t", "event": _ext(2, "Noted", {"body": "n"})}
            data = _event("Grown", envelope=_ext(2, "Envelope", envelope))

            revived = _serde().loads_typed(data).envelope

            assert revived == Envelope(body="t", event=Noted(body="n"))


def _untouched(data: tuple[str, bytes]) -> bool:
    serde = _serde()
    with serde._record_reads() as reads:
        serde.loads_typed(data)
    return not any(read.touched for read in reads)


def _written_in_a_fresh_process(seed: int) -> bytes:
    code = (
        "import base64, sys, test_value_transforms as t\n"
        "e = t.Grown(tagged=t.Tagged(name='n', tags={f'tag{i}' for i in range(8)}))\n"
        "sys.stdout.write(base64.b64encode(t._serde().dumps_typed(e)[1]).decode())\n"
    )
    env = {**os.environ, "PYTHONHASHSEED": str(seed)}
    out = subprocess.run(  # noqa: S603 - fixed argv, no shell
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=env,
        cwd=os.path.dirname(__file__),
    )
    return base64.b64decode(out.stdout)


def describe_an_unchanged_value():
    def when_the_transform_reorders_the_keys():
        def it_is_untouched():
            data = _serde().dumps_typed(Grown(tagged=Tagged(name="n")))

            assert _untouched(data)

    def when_a_set_was_written_in_another_order():
        def it_is_untouched():
            first, second = (
                _written_in_a_fresh_process(1),
                _written_in_a_fresh_process(2),
            )
            assert first != second

            assert _untouched(("msgpack", first))
            assert _untouched(("msgpack", second))


@on(Asked)
def _on_asked(event: Asked) -> None:
    return None


def _graph(saver: BaseCheckpointSaver[Any]) -> EventGraph:
    saver.serde = _serde()
    return EventGraph([_on_asked], checkpointer=saver)


def _cfg(thread_id: str) -> dict[str, dict[str, str]]:
    return {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}


@contextlib.contextmanager
def _old_classes() -> Iterator[Any]:
    """``Change`` and ``Request`` as an earlier release stored them: the same
    names in the same module, with ``replaces_current: bool``."""

    class OldChange(pydantic.BaseModel):
        amendment: str
        replaces_current: bool
        resume_id: uuid.UUID | None = None

    class OldRequest(pydantic.BaseModel):
        change: OldChange
        earlier: list[OldChange] = []

    for cls, name in ((OldChange, "Change"), (OldRequest, "Request")):
        cls.__module__ = _HERE
        cls.__name__ = name
    yield OldChange, OldRequest


def _seed_old(saver: BaseCheckpointSaver[Any]) -> None:
    """A real run of an earlier release, which stored the old shape."""
    with _old_classes() as (old_change, old_request):
        request = old_request(
            change=old_change(amendment="b", replaces_current=False),
            earlier=[old_change(amendment="c", replaces_current=True)],
        )
        event = Asked(request=request)  # type: ignore[arg-type]
    _graph(saver).invoke(event, config=_cfg("t1"))


class _Spy(NamespaceAwareSerde):
    """Keeps the bytes of each read, so a test sees what the saver stores."""

    def __init__(self) -> None:
        super().__init__(events=[Asked, Retold, Grown])
        self.read: list[bytes] = []

    def loads_typed(self, data: tuple[str, bytes]) -> Any:
        self.read.append(data[1])
        return super().loads_typed(data)


def _stored(saver: BaseCheckpointSaver[Any]) -> bytes:
    spy = saver.serde = _Spy()
    saver.get_tuple(_cfg("t1"))
    return b"".join(spy.read)


def _target(saver: BaseCheckpointSaver[Any], tmp_path: Path) -> MigrationTarget:
    return MigrationTarget(
        graph=_graph,
        baseline=tmp_path / "b.json",
        store=lambda: contextlib.nullcontext(saver),
    )


def _rewrite(target: MigrationTarget) -> Any:
    expect = target.snapshot().migrations.fingerprint
    return rewrite_live_set(target, expect=expect, apply=True, log=sys.stderr)


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def any_saver(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Any]:
    if request.param == "memory":
        yield MemorySaver()
    elif request.param == "sqlite":
        from langgraph.checkpoint.sqlite import SqliteSaver

        with SqliteSaver.from_conn_string(str(tmp_path / "s.db")) as saver:
            yield saver
    else:
        from langgraph.checkpoint.postgres import PostgresSaver

        url = request.getfixturevalue("postgres_url")
        with PostgresSaver.from_conn_string(url) as saver:
            yield saver


def describe_the_rewrite():
    def when_the_store_holds_the_old_shape():
        def it_writes_the_new_fields_back(any_saver: Any, tmp_path: Path):
            _seed_old(any_saver)
            assert b"replaces_current" in _stored(any_saver)

            outcome = _rewrite(_target(any_saver, tmp_path))

            assert [t.status for t in outcome.final.threads] == ["unchanged"]
            assert b"replaces_current" not in _stored(any_saver)
            any_saver.serde = _serde()
            tup = any_saver.get_tuple(_cfg("t1"))
            assert tup is not None
            assert tup.checkpoint["channel_values"]["events"][-1].request == (
                _NEW_REQUEST
            )

    def when_the_transform_raises():
        def it_refuses_the_thread(tmp_path: Path):
            saver = MemorySaver()
            _graph(saver).invoke(Asked(plain=Plain(total=1)), config=_cfg("t1"))
            raising = [Migration.transform_fields(target=Plain, transform=refuse_total)]

            def graph(saver: BaseCheckpointSaver[Any]) -> EventGraph:
                saver.serde = NamespaceAwareSerde(raising, events=[Asked])
                return EventGraph([_on_asked], checkpointer=saver)

            target = MigrationTarget(
                graph=graph,
                baseline=tmp_path / "b.json",
                store=lambda: contextlib.nullcontext(saver),
            )
            store = target.build(saver).store

            report = store.plan_rewrite(thread_ids=["t1"])

            assert [t.status for t in report.threads] == ["refused"]
            assert "history names Plain" in report.threads[0].reason


def describe_a_read_that_fails():
    def it_names_the_value_and_the_guide():
        serde = NamespaceAwareSerde(
            [Migration.transform_fields(target=Plain, transform=refuse_total)],
            events=[Asked],
            values=[Plain],
        )
        data = serde.dumps_typed({"events": [Plain(total=1)]})

        with pytest.raises(
            ValueError, match=f"value {_HERE}:Plain.*Reshaping the fields"
        ):
            serde.loads_typed(data)


def describe_a_hand_authored_transform():
    def when_it_names_a_value_class_stored_by_name():
        def it_reshapes_the_stored_fields():
            serde = NamespaceAwareSerde(
                [Migration.transform_fields(target=Plain, transform=legacy_total)],
                values=[Plain],
            )
            stored = ("msgpack", ormsgpack.packb(_ext(2, "Plain", {"count": 2})))

            assert serde.loads_typed(stored) == Plain(total=2)

    def when_it_names_neither_an_event_nor_a_value_class():
        def it_refuses_the_serde():
            migration = Migration.transform_fields(
                target=Stranger, transform=legacy_total
            )

            with pytest.raises(ValueError, match="neither an event nor a value"):
                NamespaceAwareSerde([migration], events=[Asked])

    def when_it_names_a_class_that_only_a_dump_holds():
        def it_refuses_the_serde():
            migration = Migration.transform_fields(target=Branch, transform=keep_fields)

            with pytest.raises(ValueError, match="only a pydantic dump holds"):
                NamespaceAwareSerde([migration], events=[Grown])

    def when_it_names_the_old_identity_of_a_move():
        def it_refuses_the_serde():
            move = Migration((MoveValue("gone.module", "Change", Change),))
            migration = Migration.transform_fields(
                module="gone.module", qualname="Change", transform=legacy_place
            )

            with pytest.raises(ValueError, match="neither resolves"):
                NamespaceAwareSerde([move, migration], events=[Asked])


@pytest.fixture
def temp_module() -> Iterator[types.ModuleType]:
    """A module that binds classes under a test-owned name."""
    module = types.ModuleType("temp_value_transform_module")
    sys.modules[module.__name__] = module
    yield module
    del sys.modules[module.__name__]


def _bind(module: types.ModuleType, *classes: type) -> None:
    for cls in classes:
        cls.__module__ = module.__name__
        setattr(module, cls.__name__, cls)


def describe_refused_value_transforms():
    def when_legacy_write_is_on():
        def it_refuses_the_serde():
            with pytest.raises(ValueError, match="on an event or on a value class"):
                _serde(legacy_write=True)

    def when_the_class_is_an_enum():
        def it_refuses_the_serde(temp_module: types.ModuleType):
            @transform_fields(legacy_total)
            class Tone(enum.Enum):
                LOW = 1

            _bind(temp_module, Tone)

            with pytest.raises(ValueError, match="is an enum"):
                NamespaceAwareSerde(values=[Tone])

    def when_the_class_is_a_typed_dict():
        def it_refuses_the_serde(temp_module: types.ModuleType):
            @transform_fields(legacy_total)
            class Slot(TypedDict):
                total: int

            @dataclass
            class Holder:
                slot: Slot

            _bind(temp_module, Slot, Holder)

            with pytest.raises(ValueError, match="TypedDict as a plain dict"):
                NamespaceAwareSerde(values=[Holder])

    def when_a_dump_holds_it_and_the_record_has_no_transform():
        def it_names_the_record_and_the_field(temp_module: types.ModuleType):
            class Bare(pydantic.BaseModel):
                change: Change

            _bind(temp_module, Bare)

            with pytest.raises(
                ValueError, match=r"Decorate \S*Bare with.*fields\['change'\]"
            ):
                NamespaceAwareSerde(values=[Bare])

    def when_a_dump_holds_it_two_levels_down():
        def it_names_the_path(temp_module: types.ModuleType):
            class Top(pydantic.BaseModel):
                branch: Branch

            _bind(temp_module, Top)

            with pytest.raises(
                ValueError, match=r"Decorate \S*Top with.*fields\['branch'\]\['leaf'\]"
            ):
                NamespaceAwareSerde(values=[Top])

    def when_two_models_hold_each_other():
        def it_refuses_the_serde(temp_module: types.ModuleType):
            class Ping(pydantic.BaseModel):
                pong: Pong | None = None
                leaf: Leaf | None = None

            class Pong(pydantic.BaseModel):
                ping: Ping | None = None

            _bind(temp_module, Ping, Pong)
            Ping.model_rebuild()
            Pong.model_rebuild()

            with pytest.raises(ValueError, match=r"Decorate \S*Ping with"):
                NamespaceAwareSerde(values=[Ping])


def describe_an_unreached_value_transform():
    def it_is_a_coverage_finding(tmp_path: Path, temp_module: types.ModuleType):
        @dataclass
        class Reached:
            total: int

        @transform_fields(legacy_total)
        @dataclass
        class Lonely:
            total: int

        _bind(temp_module, Reached, Lonely)

        def graph(saver: BaseCheckpointSaver[Any]) -> EventGraph:
            saver.serde = _serde(values=[Reached])
            return EventGraph([_on_asked], checkpointer=saver)

        with pytest.warns(UnreachableMigrationWarning, match="Lonely"):
            target = MigrationTarget(graph=graph, baseline=tmp_path / "b.json")
            update_baseline(target)
            report = check(target)

        assert [(f.code, f.subject) for f in report.findings] == [
            ("value-transform-out-of-scope", f"{temp_module.__name__}:Lonely")
        ]


def _labels(path: Path) -> list[str]:
    return [entry["label"] for entry in json.loads(path.read_text())["migrations"]]


def describe_the_gate():
    def when_the_baseline_is_updated():
        def it_records_the_transform_label(tmp_path: Path):
            path = tmp_path / "b.json"

            update_baseline(MigrationTarget(graph=_graph, baseline=path))

            assert f"transform {_HERE}:Change via {_HERE}:legacy_place" in (
                _labels(path)
            )

        def it_records_the_fields_of_each_value(tmp_path: Path):
            path = tmp_path / "b.json"

            update_baseline(MigrationTarget(graph=_graph, baseline=path))

            values = json.loads(path.read_text())["values"]
            change = next(v for v in values if v["name"] == "Change")
            assert change["fields"] == ["amendment", "place", "resume_id"]
            assert change["live"] == ["amendment", "place", "resume_id"]

        def it_passes_the_gate(tmp_path: Path):
            target = MigrationTarget(graph=_graph, baseline=tmp_path / "b.json")
            update_baseline(target)

            assert check(target).passed

    def when_a_shipped_transform_survives_a_release():
        def it_reports_survived_release(tmp_path: Path):
            path, previous = tmp_path / "b.json", tmp_path / "previous.json"
            target = MigrationTarget(graph=_graph, baseline=path)
            update_baseline(target)
            previous.write_text(path.read_text())

            report = check(target, previous=previous)

            assert all(isinstance(f, SurvivedRelease) for f in report.findings)
            assert f"transform {_HERE}:Change via {_HERE}:legacy_place" in [
                f.subject for f in report.findings
            ]


def _recorded(path: Path, name: str, fields: list[str]) -> None:
    """The baseline of an earlier release, which stored *fields*."""
    raw = json.loads(path.read_text())
    for entry in raw["values"]:
        if entry["name"] == name:
            entry["fields"] = sorted({*entry["fields"], *fields})
    path.write_text(json.dumps(raw))


def describe_the_gate_on_value_fields():
    def when_a_field_was_dropped():
        def without_a_transform():
            def it_reports_unrevivable_value(
                tmp_path: Path, temp_module: types.ModuleType
            ):
                @dataclass
                class Slip:
                    total: int

                _bind(temp_module, Slip)

                def graph(saver: BaseCheckpointSaver[Any]) -> EventGraph:
                    saver.serde = NamespaceAwareSerde(events=[Asked], values=[Slip])
                    return EventGraph([_on_asked], checkpointer=saver)

                path = tmp_path / "b.json"
                target = MigrationTarget(graph=graph, baseline=path)
                update_baseline(target)
                _recorded(path, "Slip", ["count"])

                report = check(target)

                findings = [
                    f for f in report.findings if isinstance(f, UnrevivableValue)
                ]
                assert [f.subject for f in findings] == [f"{temp_module.__name__}:Slip"]
                assert "['count']" in findings[0].error

    def when_the_transform_covers_the_dropped_field():
        def it_passes(tmp_path: Path):
            path = tmp_path / "b.json"
            target = MigrationTarget(graph=_graph, baseline=path)
            update_baseline(target)
            _recorded(path, "Change", ["replaces_current"])

            assert check(target).passed

    def when_the_transform_is_not_idempotent():
        def it_reports_unrevivable_value(tmp_path: Path, temp_module: types.ModuleType):
            def pop_total(fields: dict[str, Any]) -> dict[str, Any]:
                fields["total"] = fields.pop("count")
                return fields

            @transform_fields(pop_total)
            @dataclass
            class Once:
                total: int

            _bind(temp_module, Once)

            def graph(saver: BaseCheckpointSaver[Any]) -> EventGraph:
                saver.serde = NamespaceAwareSerde(events=[Asked], values=[Once])
                return EventGraph([_on_asked], checkpointer=saver)

            path = tmp_path / "b.json"
            target = MigrationTarget(graph=graph, baseline=path)
            update_baseline(target)

            report = check(target)

            findings = [f for f in report.findings if isinstance(f, UnrevivableValue)]
            assert "the current release writes" in findings[0].error

    def when_the_baseline_is_version_5():
        def it_reports_a_stale_baseline(tmp_path: Path):
            path = tmp_path / "b.json"
            target = MigrationTarget(graph=_graph, baseline=path)
            update_baseline(target)
            raw = json.loads(path.read_text())
            raw["version"] = 5
            raw["values"] = [
                {"module": v["module"], "name": v["name"]} for v in raw["values"]
            ]
            path.write_text(json.dumps(raw))

            report = check(target)

            lines = report.findings[0].lines(Invocation("app:target"))
            assert "  ~ version 5 -> 6" in lines

        def it_keeps_its_own_content(tmp_path: Path):
            path = tmp_path / "b.json"
            raw = {"events": [], "retired": [], "handlers": [], "migrations": []}
            values = [{"module": "app.money", "name": "Price"}]
            path.write_text(json.dumps({"version": 5, **raw, "values": values}))

            assert json.loads(json.dumps(Baseline.read(path)._payload())) == {
                "version": 5,
                **raw,
                "values": values,
            }

    def when_a_shipped_transform_left_the_code():
        def it_resets_the_fields_to_the_live_fields(tmp_path: Path):
            path, previous = tmp_path / "b.json", tmp_path / "previous.json"
            target = MigrationTarget(graph=_graph, baseline=path)
            update_baseline(target)
            _recorded(path, "Change", ["replaces_current"])
            previous.write_text(path.read_text())
            raw = json.loads(path.read_text())
            raw["migrations"] = [
                m for m in raw["migrations"] if "legacy_place" not in m["label"]
            ]
            path.write_text(json.dumps(raw))
            previous_raw = json.loads(previous.read_text())
            previous_raw["migrations"].append(
                {"label": f"transform {_HERE}:Change via {_HERE}:gone_place"}
            )
            previous.write_text(json.dumps(previous_raw))

            update_baseline(target, previous=previous)

            values = json.loads(path.read_text())["values"]
            change = next(v for v in values if v["name"] == "Change")
            assert change["fields"] == ["amendment", "place", "resume_id"]
