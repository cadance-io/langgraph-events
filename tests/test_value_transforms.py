"""A value class keeps its name and reshapes its stored fields on read."""

import contextlib
import enum
import json
import sys
import types
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

import pydantic
import pytest
from langgraph.checkpoint.memory import MemorySaver

from langgraph_events import EventGraph, IntegrationEvent, on
from langgraph_events.serde import (
    NamespaceAwareSerde,
    UnreachableMigrationWarning,
    transform_fields,
)
from langgraph_events.serde.migrations import (
    Migration,
    MigrationTarget,
    MoveValue,
    SurvivedRelease,
    check,
    rewrite_live_set,
    update_baseline,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from langgraph.checkpoint.base import BaseCheckpointSaver

_HERE = __name__


def legacy_place(kwargs: dict[str, Any]) -> dict[str, Any]:
    """The old bool ``replaces_current`` becomes ``place``."""
    if "replaces_current" in kwargs:
        kwargs["place"] = "after" if kwargs.pop("replaces_current") else None
    return kwargs


@transform_fields(legacy_place)
class Change(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid")

    amendment: str
    place: str | None
    resume_id: uuid.UUID | None = None


class Request(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid")

    change: Change
    earlier: list[Change] = []


def legacy_total(kwargs: dict[str, Any]) -> dict[str, Any]:
    """The old ``count`` becomes ``total``."""
    if "count" in kwargs:
        kwargs["total"] = kwargs.pop("count")
    return kwargs


def refuse_total(kwargs: dict[str, Any]) -> dict[str, Any]:
    raise KeyError("total")


@transform_fields(legacy_total)
@dataclass(frozen=True)
class Tally:
    total: int


@dataclass
class Plain:
    total: int


@dataclass
class Stranger:
    total: int


class Asked(IntegrationEvent):
    change: Change | None = None
    request: Request | None = None
    tally: Tally | None = None


_RESUME = uuid.UUID(int=7)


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


def _old_event() -> Asked:
    with _old_classes() as (old_change, old_request):
        change = old_change(amendment="a", replaces_current=True, resume_id=_RESUME)
        nested = old_request(
            change=old_change(amendment="b", replaces_current=False),
            earlier=[old_change(amendment="c", replaces_current=True)],
        )
        return Asked(change=change, request=nested)  # type: ignore[arg-type]


def _serde() -> NamespaceAwareSerde:
    return NamespaceAwareSerde(events=[Asked])


def describe_transform_fields_on_a_value_class():
    def when_an_event_field_holds_the_old_shape():
        def it_revives_the_new_fields():
            data = _serde().dumps_typed(_old_event())

            event = _serde().loads_typed(data)

            assert event.change == Change(
                amendment="a", place="after", resume_id=_RESUME
            )

    def when_another_value_holds_the_old_shape():
        def it_revives_the_new_nested_fields():
            data = _serde().dumps_typed(_old_event())

            event = _serde().loads_typed(data)

            assert event.request == Request(
                change=Change(amendment="b", place=None),
                earlier=[Change(amendment="c", place="after")],
            )

    def when_the_value_has_the_new_shape():
        def it_revives_it_unchanged():
            new = Asked(change=Change(amendment="a", place="after"))

            assert _serde().loads_typed(_serde().dumps_typed(new)) == new


@on(Asked)
def _on_asked(event: Asked) -> None:
    return None


def _graph(saver: BaseCheckpointSaver[Any]) -> EventGraph:
    saver.serde = _serde()
    return EventGraph([_on_asked], checkpointer=saver)


def _cfg(thread_id: str) -> dict[str, dict[str, str]]:
    return {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}


def describe_the_migration_tools():
    def when_the_baseline_is_updated():
        def it_records_the_transform_label(tmp_path: Path):
            path = tmp_path / "b.json"

            update_baseline(MigrationTarget(graph=_graph, baseline=path))

            entries = json.loads(path.read_text())["migrations"]
            labels = [entry["label"] for entry in entries]
            assert f"transform {_HERE}:Change via {_HERE}:legacy_place" in labels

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
            assert [f.subject for f in report.findings] == [
                f"transform {_HERE}:Change via {_HERE}:legacy_place",
                f"transform {_HERE}:Tally via {_HERE}:legacy_total",
            ]

    def when_the_store_is_rewritten():
        def it_writes_the_new_fields_back(any_saver: Any, tmp_path: Path):
            _graph(any_saver).invoke(_old_event(), config=_cfg("t1"))
            assert b"replaces_current" in b"".join(_stored(any_saver))
            target = MigrationTarget(
                graph=_graph,
                baseline=tmp_path / "b.json",
                store=lambda: contextlib.nullcontext(any_saver),
            )
            expect = target.snapshot().migrations.fingerprint

            rewrite_live_set(target, expect=expect, apply=True, log=sys.stderr)

            assert b"replaces_current" not in b"".join(_stored(any_saver))
            assert _stored_event(any_saver).change == Change(
                amendment="a", place="after", resume_id=_RESUME
            )


class _Spy(NamespaceAwareSerde):
    """Keeps the bytes of each read, so a test sees what the saver stores."""

    def __init__(self) -> None:
        super().__init__(events=[Asked])
        self.read: list[bytes] = []

    def loads_typed(self, data: tuple[str, bytes]) -> Any:
        self.read.append(data[1])
        return super().loads_typed(data)


def _stored(saver: BaseCheckpointSaver[Any]) -> list[bytes]:
    spy = saver.serde = _Spy()
    saver.get_tuple(_cfg("t1"))
    return spy.read


def _stored_event(saver: BaseCheckpointSaver[Any]) -> Asked:
    saver.serde = _serde()
    tup = saver.get_tuple(_cfg("t1"))
    assert tup is not None
    return tup.checkpoint["channel_values"]["events"][-1]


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


def describe_a_dataclass_value():
    def when_an_event_field_holds_the_old_shape():
        def it_revives_the_new_fields():
            stored = _serde().dumps_typed(Asked(tally=Tally(total=3)))
            old = stored[1].replace(b"\xa5total", b"\xa5count")

            assert _serde().loads_typed((stored[0], old)).tally == Tally(total=3)


def describe_a_transform_that_raises():
    def it_names_the_value_and_the_transform():
        serde = NamespaceAwareSerde(
            [Migration.transform_fields(target=Plain, transform=refuse_total)],
            events=[Asked],
            values=[Plain],
        )
        data = serde.dumps_typed({"events": [Asked(), Plain(total=1)]})

        with pytest.raises(ValueError, match=f"value {_HERE}:Plain.*refuse_total"):
            serde.loads_typed(data)


def describe_a_hand_authored_transform():
    def when_it_names_a_reached_value_class():
        def it_reshapes_the_stored_fields():
            serde = NamespaceAwareSerde(
                [Migration.transform_fields(target=Plain, transform=legacy_total)],
                events=[Asked],
                values=[Plain],
            )
            stored = serde.dumps_typed(Plain(total=2))
            old = stored[1].replace(b"\xa5total", b"\xa5count")

            assert serde.loads_typed((stored[0], old)) == Plain(total=2)

    def when_it_names_neither_an_event_nor_a_value_class():
        def it_refuses_the_serde():
            migration = Migration.transform_fields(
                target=Stranger, transform=legacy_total
            )

            with pytest.raises(ValueError, match="neither an event nor a value"):
                NamespaceAwareSerde([migration], events=[Asked])


def describe_refused_value_transforms():
    def when_legacy_write_is_on():
        def it_refuses_the_serde():
            with pytest.raises(ValueError, match="TransformFields"):
                NamespaceAwareSerde(events=[Asked], legacy_write=True)

    def when_the_class_stores_no_field_names():
        def it_refuses_an_enum(temp_module: types.ModuleType):
            @transform_fields(legacy_total)
            class Tone(enum.Enum):
                LOW = 1

            _bind(temp_module, Tone)

            with pytest.raises(ValueError, match="stores no field names"):
                NamespaceAwareSerde(values=[Tone])

        def it_refuses_a_named_tuple(temp_module: types.ModuleType):
            @transform_fields(legacy_total)
            class Pair(NamedTuple):
                total: int

            _bind(temp_module, Pair)

            with pytest.raises(ValueError, match="stores no field names"):
                NamespaceAwareSerde(values=[Pair])

    def when_a_dump_holds_the_class_under_a_mapping():
        def it_refuses_the_serde(temp_module: types.ModuleType):
            class ByKey(pydantic.BaseModel):
                changes: dict[str, Change]

            _bind(temp_module, ByKey)

            with pytest.raises(ValueError, match=r"ByKey\.changes"):
                NamespaceAwareSerde(values=[ByKey])

    def when_a_dump_holds_the_class_in_a_union_of_models():
        def it_refuses_the_serde(temp_module: types.ModuleType):
            class Note(pydantic.BaseModel):
                text: str

            class Either(pydantic.BaseModel):
                item: Change | Note

            _bind(temp_module, Note, Either)

            with pytest.raises(ValueError, match=r"Either\.item"):
                NamespaceAwareSerde(values=[Either])

    def when_a_dump_holds_a_transformed_dataclass():
        def it_refuses_the_serde(temp_module: types.ModuleType):
            class Holder(pydantic.BaseModel):
                tally: Tally

            _bind(temp_module, Holder)

            with pytest.raises(ValueError, match=r"Holder\.tally"):
                NamespaceAwareSerde(values=[Holder])

    def when_a_dump_holds_a_fixed_tuple():
        def it_refuses_the_serde(temp_module: types.ModuleType):
            class Note(pydantic.BaseModel):
                text: str

            class Pair(pydantic.BaseModel):
                pair: tuple[Change, Note]

            _bind(temp_module, Note, Pair)

            with pytest.raises(ValueError, match=r"Pair\.pair"):
                NamespaceAwareSerde(values=[Pair])

    def when_a_dump_holds_a_dataclass_that_holds_the_class():
        def it_refuses_the_serde(temp_module: types.ModuleType):
            @dataclass
            class Wrap:
                change: Change

            class Outer(pydantic.BaseModel):
                wrap: Wrap

            _bind(temp_module, Wrap, Outer)

            with pytest.raises(ValueError, match=r"Outer\.wrap"):
                NamespaceAwareSerde(values=[Outer])

    def when_the_transform_names_the_old_identity_of_a_move():
        def it_refuses_the_serde():
            migration = Migration.transform_fields(
                module="gone.module", qualname="Change", transform=legacy_place
            )

            move = Migration((MoveValue("gone.module", "Change", Change),))

            with pytest.raises(ValueError, match="neither resolves"):
                NamespaceAwareSerde([move, migration], events=[Asked])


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
            saver.serde = NamespaceAwareSerde(events=[Asked], values=[Reached])
            return EventGraph([_on_asked], checkpointer=saver)

        with pytest.warns(UnreachableMigrationWarning, match="Lonely"):
            target = MigrationTarget(graph=graph, baseline=tmp_path / "b.json")
            update_baseline(target)
            report = check(target)

        assert [(f.code, f.subject) for f in report.findings] == [
            ("value-transform-out-of-scope", f"{temp_module.__name__}:Lonely")
        ]
