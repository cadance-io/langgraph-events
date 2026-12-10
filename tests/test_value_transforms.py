"""A value class keeps its name and reshapes its stored fields on read."""

import asyncio
import base64
import contextlib
import enum
import json
import os
import subprocess
import sys
import types
import uuid
import warnings
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Literal,
    NamedTuple,
    NewType,
    TypedDict,
)

import ormsgpack
import pydantic
import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer, _option

from langgraph_events import (
    EventGraph,
    IntegrationEvent,
    RevivedRaw,
    UnjudgedLoss,
    ValidationFailed,
    ValidationIssue,
    ValueJudgment,
    on,
)
from langgraph_events.serde import (
    NamespaceAwareSerde,
    UnreachableMigrationWarning,
    backfill,
    split_event,
    transform_fields,
)
from langgraph_events.serde._values import ExtRead
from langgraph_events.serde.migrations import (
    Invocation,
    Migration,
    MigrationTarget,
    MoveValue,
    NoValueChangeRefusedError,
    SurvivedRelease,
    UnrevivableValue,
    ValueFieldsUnrecordedError,
    Verdict,
    check,
    rewrite_live_set,
    update_baseline,
)
from langgraph_events.serde.migrations.__main__ import main
from langgraph_events.serde.migrations._baseline import Baseline
from langgraph_events.serde.migrations._core import PROGRAM
from langgraph_events.serde.migrations._value_shapes import LiveShape, ValueShape

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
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
    inner: Inner | None = None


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


_CHANGE = {"amendment": None, "place": None, "resume_id": None}
_OLD_CHANGE_SHAPE = {"amendment": None, "replaces_current": None, "resume_id": None}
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
    with serde.record_reads() as reads:
        serde.loads_typed(data)
    return not any(read.touched for read in reads if not isinstance(read, ExtRead))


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

    def when_the_transform_reorders_a_dict_that_holds_nan():
        def it_is_untouched():
            def reorder(value: dict[str, float]) -> dict[str, float]:
                return dict(reversed(value.items()))

            stored = {"nan": float("nan"), "one": 1.0}

            assert not _retyped_read_is_touched(reorder, stored)

    def when_a_float_keeps_its_value_but_changes_its_bits():
        def it_is_touched():
            assert -0.0 == 0.0

            assert _retyped_read_is_touched(lambda value: -value, 0.0)


def _retyped_read_is_touched(retype: Callable[[Any], Any], stored: object) -> bool:
    """A read of a stored ``Retyped(stored)``, under a transform that applies
    *retype* to its value, counts as touched."""

    def apply(fields: dict[str, Any]) -> dict[str, Any]:
        return {"value": retype(fields["value"])}

    serde = NamespaceAwareSerde(
        [Migration.transform_fields(target=Retyped, transform=apply)],
        events=[Asked],
        values=[Retyped],
    )
    with serde.record_reads() as reads:
        serde.loads_typed(serde.dumps_typed(Retyped(stored)))
    return any(read.touched for read in reads if not isinstance(read, ExtRead))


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


def amount_as_text(fields: dict[str, Any]) -> dict[str, Any]:
    if "total" in fields:
        fields["amount"] = f"{fields.pop('total')} units"
    return fields


class _Opaque:
    pass


def to_opaque(fields: dict[str, Any]) -> dict[str, Any]:
    return {"total": _Opaque()}


class Color(enum.StrEnum):
    RED = "red"


@dataclass
class Retyped:
    value: Any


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
            assert "TransformFields raised KeyError: 'total'" in (
                report.threads[0].reason
            )

    def when_a_value_does_not_fit_its_live_class():
        def it_names_the_value(tmp_path: Path):
            saver = MemorySaver()

            class OldInner(pydantic.BaseModel):
                total: int

            OldInner.__module__, OldInner.__name__ = _HERE, "Inner"
            event = Asked(inner=OldInner(total=1))  # type: ignore[arg-type]
            _graph(saver).invoke(event, config=_cfg("t1"))
            store = _target(saver, tmp_path).build(saver).store

            report = store.plan_rewrite(thread_ids=["t1"])

            assert report.threads[0].status == "refused"
            assert report.threads[0].values.raw == (
                RevivedRaw(
                    f"{_HERE}:Inner",
                    ValidationFailed((ValidationIssue(("amount",), "missing"),)),
                ),
            )
            assert (
                f"  t1: refused, {_HERE}:Inner: amount: missing revives raw. "
            ) in str(report)

    def when_the_current_release_wrote_the_value():
        def it_reads_it_as_fit(tmp_path: Path):
            saver = MemorySaver()
            _graph(saver).invoke(Asked(inner=Inner(amount=1)), config=_cfg("t1"))
            store = _target(saver, tmp_path).build(saver).store

            report = store.plan_rewrite(thread_ids=["t1"])

            assert [(t.status, t.values.raw) for t in report.threads] == [
                ("unchanged", ())
            ]

    def when_a_migrated_value_does_not_fit_its_live_class():
        def it_refuses_the_thread_and_writes_nothing(tmp_path: Path):
            saver = MemorySaver()

            class OldInner(pydantic.BaseModel):
                total: int

            OldInner.__module__, OldInner.__name__ = _HERE, "Inner"
            event = Asked(inner=OldInner(total=1))  # type: ignore[arg-type]
            _graph(saver).invoke(event, config=_cfg("t1"))
            text = Migration.transform_fields(target=Inner, transform=amount_as_text)

            def graph(saver: BaseCheckpointSaver[Any]) -> EventGraph:
                saver.serde = _serde(migrations=[text])
                return EventGraph([_on_asked], checkpointer=saver)

            target = MigrationTarget(
                graph=graph,
                baseline=tmp_path / "b.json",
                store=lambda: contextlib.nullcontext(saver),
            )

            outcome = _rewrite(target)

            assert outcome.verdict is Verdict.REFUSED
            assert outcome.passes == ()
            assert "Run:" not in outcome.render(Invocation("app:target"), "fp")
            assert b"total" in _stored(saver)


def describe_a_read_that_fails():
    def when_the_transform_raises():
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

    def when_the_result_does_not_encode():
        _unencodable = [Migration.transform_fields(target=Plain, transform=to_opaque)]

        def it_names_the_value_and_the_transform():
            serde = NamespaceAwareSerde(_unencodable, events=[Asked])
            data = serde.dumps_typed(Asked(plain=Plain(total=1)))

            with pytest.raises(ValueError, match=f"value {_HERE}:Plain.*to_opaque"):
                serde.loads_typed(data)

        def it_refuses_the_thread_of_a_rewrite(tmp_path: Path):
            saver = MemorySaver()
            _graph(saver).invoke(Asked(plain=Plain(total=1)), config=_cfg("t1"))

            def graph(saver: BaseCheckpointSaver[Any]) -> EventGraph:
                saver.serde = NamespaceAwareSerde(_unencodable, events=[Asked])
                return EventGraph([_on_asked], checkpointer=saver)

            target = MigrationTarget(graph=graph, baseline=tmp_path / "b.json")
            report = target.build(saver).store.plan_rewrite(thread_ids=["t1"])

            assert [t.status for t in report.threads] == ["refused"]
            assert "history names Plain" in report.threads[0].reason

    def when_the_record_holds_no_dict_of_fields():
        def it_names_the_value_and_the_stored_form():
            data = _event("Asked", tally=_ext(2, "Tally", [3]))  # type: ignore[arg-type]

            with pytest.raises(ValueError) as raised:
                _serde().loads_typed(data)

            assert (
                f"{_HERE}:Tally: the stored record holds a list, not a dict of "
                f"fields, so the transform cannot run. To remove the value, see "
                f"'Removing a damaged value on purpose' in docs/event-migrations.md"
            ) in str(raised.value)
            assert "TransformFields raised" not in str(raised.value)

        def when_the_record_is_a_pydantic_dump():
            def it_raises_and_returns_no_list():
                data = _event("Asked", request=_ext(5, "Request", [3]))  # type: ignore[arg-type]

                with pytest.raises(ValueError, match="holds a list, not a dict"):
                    _serde().loads_typed(data)

        def when_a_dataclass_holds_the_record():
            def it_names_the_value_and_the_stored_form(temp_module: types.ModuleType):
                @dataclass
                class Case:
                    tally: Tally

                _bind(temp_module, Case)
                case = _ext(2, "Tally", [3])  # type: ignore[arg-type]
                record = ormsgpack.packb(
                    [temp_module.__name__, "Case", {"tally": case}], option=_option
                )
                data = ormsgpack.packb(ormsgpack.Ext(2, record), option=_option)

                with pytest.raises(ValueError, match="holds a list, not a dict"):
                    NamespaceAwareSerde(values=[Case]).loads_typed(("msgpack", data))

    def when_another_dataclass_holds_the_value():
        def it_raises(temp_module: types.ModuleType):
            @dataclass
            class Case:
                plain: Plain

            _bind(temp_module, Case)
            serde = NamespaceAwareSerde(
                [
                    Migration.transform_fields(target=Plain, transform=refuse_total),
                    Migration.transform_fields(target=Retyped, transform=keep_fields),
                ],
                events=[Asked],
                values=[Case, Retyped],
            )
            data = serde.dumps_typed([Retyped(Case(Plain(1)))])

            with pytest.raises(ValueError, match=f"value {_HERE}:Plain.*refuse_total"):
                serde.loads_typed(data)


def describe_a_transform_that_only_retypes_a_field():
    @pytest.mark.parametrize(
        ("stored", "retype", "expected"),
        [("red", Color, Color.RED), (1, bool, True), (2, float, 2.0)],
    )
    def it_is_applied_and_touched(stored: object, retype: Any, expected: object):
        def apply(fields: dict[str, Any]) -> dict[str, Any]:
            return {"value": retype(fields["value"])}

        serde = NamespaceAwareSerde(
            [Migration.transform_fields(target=Retyped, transform=apply)],
            events=[Asked],
            values=[Retyped],
        )
        data = serde.dumps_typed(Retyped(stored))

        with serde.record_reads() as reads:
            value = serde.loads_typed(data).value

        assert (type(value), value) == (type(expected), expected)
        assert any(read.touched for read in reads if not isinstance(read, ExtRead))


class Flagged(IntegrationEvent):
    flag: Any = None


def to_bool(fields: dict[str, Any]) -> dict[str, Any]:
    return {"flag": bool(fields["flag"])}


def describe_an_event_transform_that_only_retypes_a_field():
    def it_is_applied_and_touched_as_for_a_value():
        serde = NamespaceAwareSerde(
            [Migration.transform_fields(target=Flagged, transform=to_bool)],
            events=[Flagged],
        )

        with serde.record_reads() as reads:
            flag = serde.loads_typed(_event("Flagged", flag=1)).flag

        assert flag is True
        assert any(read.touched for read in reads)


class Holds(IntegrationEvent):
    value: Any = None


@on(Holds)
def _on_holds(event: Holds) -> None:
    return None


def _plan_value(
    module: types.ModuleType,
    stored: pydantic.BaseModel,
    live: type | None = None,
    *,
    accept_raw_revive: bool = False,
    allowed: Any = True,
    apply: Literal["sync", "async"] | None = None,
) -> Any:
    """Store *stored* through a real run, put *live* under its name, and
    plan the thread with *allowed* as the allowlist. With *apply*, the
    serde reaches *live*, and the function rewrites the thread through the
    sync or async walk and returns the report."""
    saver = MemorySaver()
    saver.serde = NamespaceAwareSerde(events=[Holds])
    EventGraph([_on_holds], checkpointer=saver).invoke(
        Holds(value=stored), config=_cfg("t1")
    )
    if live is not None:
        live.__name__ = type(stored).__name__
        _bind(module, live)
    saver.serde = NamespaceAwareSerde(
        events=[Holds],
        values=[live] if apply and live is not None else [],
        allowed_msgpack_modules=allowed,
    )
    graph = EventGraph([_on_holds], checkpointer=saver)
    if apply == "async":
        return asyncio.run(
            graph.event_store.arewrite_store(
                thread_ids=["t1"], accept_raw_revive=accept_raw_revive
            )
        )
    if apply == "sync":
        return graph.event_store.rewrite_store(
            thread_ids=["t1"], accept_raw_revive=accept_raw_revive
        )
    report = graph.event_store.plan_rewrite(
        thread_ids=["t1"], accept_raw_revive=accept_raw_revive
    )
    return report.threads[0]


class _SlowSaver(MemorySaver):
    """A saver whose async read and write yield to the event loop first."""

    async def aget_tuple(self, config: Any) -> Any:
        await asyncio.sleep(0.01)
        return self.get_tuple(config)

    async def aput(self, *args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(0.01)
        return self.put(*args, **kwargs)


def _constructed(
    monkeypatch: pytest.MonkeyPatch, module: types.ModuleType, stored: Any
) -> list[str]:
    """The class names that LangGraph's own read builds with
    ``model_construct`` for the stored *stored*."""
    built: list[str] = []
    for cls in {type(stored), getattr(module, type(stored).__name__)}:
        original = cls.model_construct

        def spy(cls: Any, *args: Any, _original: Any = original, **kw: Any) -> Any:
            built.append(cls.__name__)
            return _original(*args, **kw)

        monkeypatch.setattr(cls, "model_construct", classmethod(spy))
    serde = JsonPlusSerializer()
    serde.loads_typed(serde.dumps_typed(stored))
    return built


class _StrictTuple(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(strict=True)

    t: tuple[int, int]


class _RefusesEveryRead(pydantic.BaseModel):
    amount: int

    @pydantic.field_validator("amount", mode="before")
    @classmethod
    def _refuse(cls, amount: object) -> object:
        raise TypeError(amount)


class _RefusesACall(type(pydantic.BaseModel)):  # type: ignore[misc]
    def __call__(cls, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(kwargs)


class _RefusesInACall(pydantic.BaseModel, metaclass=_RefusesACall):
    """A call of the class refuses, and ``model_validate`` does not call
    it. So LangGraph builds it with ``model_construct`` only when its reader
    calls the class, not ``model_validate``."""

    amount: int


class _Formatted(pydantic.BaseModel):
    amount: int

    @pydantic.field_serializer("amount")
    def _commas(self, amount: int) -> str:
        return f"{amount:,}"


_SPIED: list[int] = []


class _Spied(pydantic.BaseModel):
    """A class that records each run of its validator."""

    total: int

    @pydantic.field_validator("total", mode="before")
    @classmethod
    def _spy(cls, total: int) -> int:
        _SPIED.append(total)
        return total


@pytest.fixture(autouse=True)
def _no_spied_builds() -> Iterator[None]:
    _SPIED.clear()
    yield
    _Spied.__name__ = "_Spied"


CLI_TARGET: MigrationTarget | None = None


def _cleared(fields: dict[str, Any]) -> dict[str, Any]:
    return {**fields, "value": None}


def _remove_lazily(module: types.ModuleType) -> None:
    """Remove ``V`` from *module*, whose ``__getattr__`` then raises
    ``ImportError``, as a lazy import that fails."""
    del module.V

    def __getattr__(name: str) -> object:  # noqa: N807
        raise ImportError(name)

    module.__getattr__ = __getattr__  # type: ignore[method-assign]


def describe_a_plan_of_a_pydantic_value():
    def when_valid_data_revives_raw_by_the_design_of_its_class():
        _cases = pytest.mark.parametrize(
            ("stored", "cause"),
            [
                (_StrictTuple(t=(1, 2)), "t: tuple_type"),
                (_Formatted(amount=1000), "amount: int_parsing"),
                (
                    _RefusesInACall.model_validate({"amount": 1}),
                    "the constructor raised RuntimeError",
                ),
            ],
            ids=type,
        )

        @_cases
        def it_is_a_value_that_langgraph_builds_by_model_construct(
            temp_module: types.ModuleType,
            monkeypatch: pytest.MonkeyPatch,
            stored: pydantic.BaseModel,
            cause: str,
        ):
            _bind(temp_module, type(stored))

            built = _constructed(monkeypatch, temp_module, stored)

            assert built == [type(stored).__name__]

        @_cases
        def it_refuses_the_thread_and_names_the_cause(
            temp_module: types.ModuleType, stored: pydantic.BaseModel, cause: str
        ):
            _bind(temp_module, type(stored))

            thread = _plan_value(temp_module, stored)

            label = f"{temp_module.__name__}:{type(stored).__name__}"
            assert thread.status == "refused"
            assert thread.reason == (
                f"{label}: {cause} revives raw. See 'A checkpoint that a plan "
                f"refuses' in docs/migration-gate.md"
            )

        def with_an_accepted_raw_revive():
            def it_plans_the_thread_and_names_the_value(
                temp_module: types.ModuleType,
            ):
                _bind(temp_module, _StrictTuple)

                thread = _plan_value(
                    temp_module, _StrictTuple(t=(1, 2)), accept_raw_revive=True
                )

                label = f"{temp_module.__name__}:_StrictTuple"
                assert thread.status == "unchanged"
                assert thread.value_lines == (
                    f"  t1: revives raw, accepted: {label}: t: tuple_type",
                )

            def when_a_later_plan_runs():
                def without_the_flag():
                    def it_refuses_the_thread_again(temp_module: types.ModuleType):
                        _bind(temp_module, _StrictTuple)
                        saver = MemorySaver()
                        saver.serde = NamespaceAwareSerde(events=[Holds])
                        graph = EventGraph([_on_holds], checkpointer=saver)
                        graph.invoke(
                            Holds(value=_StrictTuple(t=(1, 2))), config=_cfg("t1")
                        )
                        graph.event_store.rewrite_store(
                            thread_ids=["t1"], accept_raw_revive=True
                        )

                        later = graph.event_store.plan_rewrite(thread_ids=["t1"])

                        assert later.threads[0].status == "refused"

            def it_still_refuses_a_value_that_no_write_can_store(
                temp_module: types.ModuleType,
            ):
                _bind(temp_module, _Formatted)

                thread = _plan_value(
                    temp_module, _Formatted(amount=1000), accept_raw_revive=True
                )

                assert thread.reason.startswith("no rule can tell whether a write")
                assert thread.values.unjudged == (
                    UnjudgedLoss(
                        (f"{temp_module.__name__}:_Formatted",),
                        "a write of the revived value raises TypeError",
                    ),
                )
                assert thread.value_lines == (
                    f"  t1: not verified: {temp_module.__name__}:_Formatted: a "
                    f"write of the revived value raises TypeError",
                )

    def when_a_stale_value_breaks_a_constraint():
        @pytest.mark.parametrize(
            ("stored", "field", "cause"),
            [
                (0, (int, pydantic.Field(gt=0)), "greater_than"),
                (
                    "ab",
                    (str, pydantic.Field(pattern="^[A-Z]+$")),
                    "string_pattern_mismatch",
                ),
                ("a", (str, pydantic.Field(min_length=2)), "string_too_short"),
            ],
            ids=["gt", "pattern", "min_length"],
        )
        def it_refuses_the_thread(
            temp_module: types.ModuleType, stored: object, field: Any, cause: str
        ):
            old = pydantic.create_model("V", amount=(object, ...))
            _bind(temp_module, old)
            live = pydantic.create_model("Live", amount=field)

            thread = _plan_value(temp_module, old(amount=stored), live)

            assert thread.status == "refused"
            assert f"V: amount: {cause} revives raw" in thread.reason

    def when_the_constructor_raises_an_error_that_is_not_a_validation_error():
        def it_names_the_error_as_raised_by_the_constructor(
            temp_module: types.ModuleType,
        ):
            old = pydantic.create_model("V", amount=(object, ...))
            _bind(temp_module, old)

            thread = _plan_value(temp_module, old(amount=1), _RefusesEveryRead)

            assert thread.status == "refused"
            assert "V: the constructor raised TypeError revives raw" in thread.reason

    def when_a_valid_value_meets_a_constraint():
        @pytest.mark.parametrize(
            ("stored", "field"),
            [
                (1, (int, pydantic.Field(gt=0))),
                ("AB", (str, pydantic.Field(pattern="^[A-Z]+$"))),
            ],
            ids=["gt", "pattern"],
        )
        def it_plans_unchanged(
            temp_module: types.ModuleType, stored: object, field: Any
        ):
            live = pydantic.create_model("V", amount=field)
            _bind(temp_module, live)

            thread = _plan_value(temp_module, live(amount=stored))

            assert (thread.status, thread.values.raw) == ("unchanged", ())

    def when_a_before_validator_converts_the_old_fields():
        class V(pydantic.BaseModel):
            count: int

        class Live(pydantic.BaseModel):
            total: int

            @pydantic.model_validator(mode="before")
            @classmethod
            def _rename(cls, data: Any) -> Any:
                return {"total": data["count"]} if "count" in data else data

        def it_is_what_langgraph_builds(temp_module: types.ModuleType):
            _bind(temp_module, V)
            stored = JsonPlusSerializer().dumps_typed(V(count=3))
            Live.__name__ = "V"
            _bind(temp_module, Live)

            assert JsonPlusSerializer().loads_typed(stored) == Live(total=3)

        def it_plans_unchanged(temp_module: types.ModuleType):
            _bind(temp_module, V)

            thread = _plan_value(temp_module, V(count=3), Live)

            assert (thread.status, thread.values.raw) == ("unchanged", ())

    def when_no_sample_covers_a_field_of_the_live_class():
        @pytest.mark.parametrize(
            "field",
            [(Any, None), (pydantic.HttpUrl, "https://example.com")],
            ids=["Any", "HttpUrl"],
        )
        def it_judges_the_stored_fields(temp_module: types.ModuleType, field: Any):
            old = pydantic.create_model("V", total=(int, ...))
            _bind(temp_module, old)
            live = pydantic.create_model("Live", amount=(int, ...), extra=field)

            thread = _plan_value(temp_module, old(total=1), live)

            assert thread.status == "refused"
            assert "V: amount: missing revives raw" in thread.reason

    def when_the_allowlist_blocks_a_stale_class():
        def it_names_the_raw_data_and_no_raw_revive(temp_module: types.ModuleType):
            old = pydantic.create_model("V", total=(int, ...))
            _bind(temp_module, old)
            live = pydantic.create_model("Live", amount=(int, ...))

            thread = _plan_value(temp_module, old(total=1), live, allowed=None)

            label = f"{temp_module.__name__}:V"
            assert (thread.values.raw, thread.values.lost) == ((), (label,))

        def it_runs_no_validator_of_the_blocked_class(temp_module: types.ModuleType):
            old = pydantic.create_model("V", total=(int, ...))
            _bind(temp_module, old)

            _plan_value(temp_module, old(total=1), _Spied, allowed=None)

            assert _SPIED == []

        def it_is_a_class_that_langgraph_does_not_build(temp_module: types.ModuleType):
            old = pydantic.create_model("V", total=(int, ...))
            _bind(temp_module, old)
            stored = JsonPlusSerializer().dumps_typed(old(total=1))
            _Spied.__name__ = "V"
            _bind(temp_module, _Spied)

            read = JsonPlusSerializer(allowed_msgpack_modules=None).loads_typed(stored)

            assert (read, _SPIED) == ({"total": 1}, [])

    def when_the_value_fits_its_class():
        def it_builds_the_value_once_more_than_a_read(temp_module: types.ModuleType):
            old = pydantic.create_model("V", total=(int, ...))
            _bind(temp_module, old)

            _plan_value(temp_module, old(total=1), _Spied)

            # One build for the read of the store, one for the judgment.
            assert _SPIED == [1, 1]

    def when_a_module_getattr_raises_for_the_stored_name():
        def it_names_the_raw_data(temp_module: types.ModuleType):
            old = pydantic.create_model("V", total=(int, ...))
            _bind(temp_module, old)

            saver = MemorySaver()
            saver.serde = NamespaceAwareSerde(events=[Holds])
            graph = EventGraph([_on_holds], checkpointer=saver)
            graph.invoke(Holds(value=old(total=1)), config=_cfg("t1"))
            _remove_lazily(temp_module)

            thread = graph.event_store.plan_rewrite(thread_ids=["t1"]).threads[0]

            label = f"{temp_module.__name__}:V"
            assert (thread.status, thread.values.lost) == ("unchanged", (label,))

        def it_is_raw_data_for_langgraph(temp_module: types.ModuleType):
            old = pydantic.create_model("V", total=(int, ...))
            _bind(temp_module, old)
            stored = JsonPlusSerializer().dumps_typed(old(total=1))
            _remove_lazily(temp_module)

            assert JsonPlusSerializer().loads_typed(stored) == {"total": 1}

    def when_an_event_transform_discards_the_field_that_holds_it():
        def _plan(saver: MemorySaver, *, accept_raw_revive: bool) -> Any:
            saver.serde = NamespaceAwareSerde(
                [Migration.transform_fields(target=Holds, transform=_cleared)],
                events=[Holds],
            )
            graph = EventGraph([_on_holds], checkpointer=saver)
            return graph.event_store.rewrite_store(
                thread_ids=["t1"], accept_raw_revive=accept_raw_revive
            ).threads[0]

        def _seeded(module: types.ModuleType) -> MemorySaver:
            old = pydantic.create_model("V", total=(int, ...))
            _bind(module, old)
            saver = MemorySaver()
            saver.serde = NamespaceAwareSerde(events=[Holds])
            EventGraph([_on_holds], checkpointer=saver).invoke(
                Holds(value=old(total=1)), config=_cfg("t1")
            )
            live = pydantic.create_model("V", amount=(int, ...))
            _bind(module, live)
            return saver

        def it_still_refuses_the_thread(temp_module: types.ModuleType):
            thread = _plan(_seeded(temp_module), accept_raw_revive=False)

            assert thread.status == "refused"
            assert "V: amount: missing revives raw" in thread.reason

        def with_an_accepted_raw_revive():
            def it_writes_no_raw_value(temp_module: types.ModuleType):
                saver = _seeded(temp_module)

                thread = _plan(saver, accept_raw_revive=True)

                saver.serde = NamespaceAwareSerde(events=[Holds])
                graph = EventGraph([_on_holds], checkpointer=saver)
                after = graph.event_store.plan_rewrite(thread_ids=["t1"]).threads[0]
                assert (thread.status, after.status) == ("rewrite", "unchanged")
                assert after.values == ValueJudgment()

    def when_a_write_of_the_raw_value_warns():
        def it_prints_no_stored_value(temp_module: types.ModuleType):
            old = pydantic.create_model("V", note=(dict[str, str], ...))
            _bind(temp_module, old)
            inner = pydantic.create_model("Inner", code=(int, ...))
            live = pydantic.create_model("Live", note=(inner, ...))

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                thread = _plan_value(temp_module, old(note={"code": "s3cr3t"}), live)

            assert "V: note.code: int_parsing revives raw" in thread.reason
            assert not [w for w in caught if "s3cr3t" in str(w.message)]

        def with_an_accepted_raw_revive_that_the_rewrite_writes():
            @pytest.mark.parametrize("apply", ["sync", "async"])
            def it_prints_no_stored_value(temp_module: types.ModuleType, apply: str):
                old = pydantic.create_model(
                    "V", a=(int, ...), note=(dict[str, str], ...)
                )
                _bind(temp_module, old)
                inner = pydantic.create_model("Inner", code=(int, ...))

                def renamed(fields: dict[str, Any]) -> dict[str, Any]:
                    return {"b": fields.pop("a", fields.get("b")), **fields}

                live = transform_fields(renamed)(
                    pydantic.create_model("Live", b=(int, ...), note=(inner, ...))
                )

                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    report = _plan_value(
                        temp_module,
                        old(a=1, note={"code": "s3cr3t"}),
                        live,
                        accept_raw_revive=True,
                        apply=apply,
                    )

                assert report.applied
                assert report.threads[0].status == "rewrite"
                assert not [w for w in caught if "s3cr3t" in str(w.message)]

        def with_two_accepted_rewrites_that_run_at_the_same_time():
            def _rewrite_two(module: types.ModuleType) -> list[str]:
                """Store two threads, then rewrite them in two concurrent
                ``arewrite_store`` calls whose saver yields at each read
                and write. Then warn as an app does. Return the text of
                each warning that was shown."""
                old = pydantic.create_model("V", a=(int, ...), note=(str, ...))
                _bind(module, old)
                saver = _SlowSaver()
                saver.serde = NamespaceAwareSerde(events=[Holds])
                for tid in ("t1", "t2"):
                    EventGraph([_on_holds], checkpointer=saver).invoke(
                        Holds(value=old(a=1, note=f"s3cr3t-{tid}")), config=_cfg(tid)
                    )

                def renamed(fields: dict[str, Any]) -> dict[str, Any]:
                    return {"b": fields.pop("a", fields.get("b")), **fields}

                live = transform_fields(renamed)(
                    pydantic.create_model("V", b=(int, ...), note=(int, ...))
                )
                _bind(module, live)
                saver.serde = NamespaceAwareSerde(events=[Holds], values=[live])
                store = EventGraph([_on_holds], checkpointer=saver).event_store

                async def both() -> None:
                    await asyncio.gather(
                        *(
                            store.arewrite_store(
                                thread_ids=[tid], accept_raw_revive=True
                            )
                            for tid in ("t1", "t2")
                        )
                    )

                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    asyncio.run(both())
                    warnings.warn(
                        "Pydantic serializer warnings: app", UserWarning, stacklevel=1
                    )
                return [str(w.message) for w in caught]

            def it_prints_no_stored_value(temp_module: types.ModuleType):
                shown = _rewrite_two(temp_module)

                assert not [text for text in shown if "s3cr3t" in text]

            def it_leaves_no_filter_that_hides_a_later_warning(
                temp_module: types.ModuleType,
            ):
                shown = _rewrite_two(temp_module)

                assert shown[-1:] == ["Pydantic serializer warnings: app"]

        def it_is_a_write_that_pydantic_warns_on():
            inner = pydantic.create_model("Inner", code=(int, ...))
            live = pydantic.create_model("Live", note=(inner, ...))
            raw = live.model_construct(note={"code": "s3cr3t"})

            with pytest.warns(UserWarning, match="s3cr3t"):
                raw.model_dump()

        def when_a_run_of_the_app_writes_it():
            def it_shows_the_warning():
                live = pydantic.create_model("Live", code=(int, ...))
                saver = MemorySaver()
                saver.serde = NamespaceAwareSerde(events=[Holds])
                graph = EventGraph([_on_holds], checkpointer=saver)

                with pytest.warns(UserWarning, match="Pydantic serializer"):
                    graph.invoke(
                        Holds(value=live.model_construct(code="x")), config=_cfg("t1")
                    )

    def when_an_error_message_holds_a_stored_value():
        class V(pydantic.BaseModel):
            kind: str

        class Live(pydantic.BaseModel):
            kind: str

            @pydantic.field_validator("kind")
            @classmethod
            def _known(cls, kind: str) -> str:
                raise ValueError(f"unknown kind {kind}")

        def it_names_the_place_and_the_type_only(temp_module: types.ModuleType):
            _bind(temp_module, V)

            thread = _plan_value(temp_module, V(kind="secret-tag"), Live)

            assert "V: kind: value_error revives raw" in thread.reason
            assert "secret-tag" not in thread.reason


class Scored(IntegrationEvent):
    score: float = 0.0


@on(Scored)
def _on_scored(event: Scored) -> None:
    return None


def describe_an_event_that_holds_nan():
    def when_no_migration_applies():
        def it_plans_unchanged():
            saver = MemorySaver()
            saver.serde = NamespaceAwareSerde(events=[Scored])
            graph = EventGraph([_on_scored], checkpointer=saver)
            graph.invoke(Scored(score=float("nan")), config=_cfg("t1"))

            report = graph.event_store.plan_rewrite(thread_ids=["t1"])

            assert [t.status for t in report.threads] == ["unchanged"]


def describe_an_event_migration_on_a_value_class():
    @pytest.mark.parametrize(
        ("decorator", "name"),
        [
            (backfill("total", default=1), "@backfill"),
            (split_event(lambda kw: None, targets=(Noted,)), "@split_event"),
        ],
    )
    def it_refuses_the_decorator(
        decorator: Any, name: str, temp_module: types.ModuleType
    ):
        @dataclass
        class Decorated:
            total: int

        _bind(temp_module, decorator(Decorated))

        with pytest.raises(ValueError, match=f"has {name}.*Use @transform_fields"):
            NamespaceAwareSerde(values=[Decorated])

    @pytest.mark.parametrize(
        "migration",
        [
            Migration.add_field(target=Plain, field="total", default=1),
            Migration.split_event(
                source=Plain, select=lambda kw: None, targets=(Noted,)
            ),
        ],
    )
    def it_refuses_the_operation(migration: Migration):
        with pytest.raises(ValueError, match=r"not an event.*use @transform_fields"):
            NamespaceAwareSerde([migration], events=[Asked])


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
        cls.__qualname__ = cls.__name__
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

    def when_the_class_is_a_root_model():
        def it_refuses_the_serde(temp_module: types.ModuleType):
            @transform_fields(legacy_total)
            class Totals(pydantic.RootModel[list[int]]):
                pass

            _bind(temp_module, Totals)

            with pytest.raises(ValueError, match="is a pydantic root model"):
                NamespaceAwareSerde(values=[Totals])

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

    def when_a_root_model_holds_it():
        def it_names_the_root_model(temp_module: types.ModuleType):
            class Leaves(pydantic.RootModel[list[Leaf]]):
                pass

            _bind(temp_module, Leaves)

            with pytest.raises(
                ValueError,
                match=r"Leaves holds Leaf.*cannot sit inside a pydantic root model",
            ):
                NamespaceAwareSerde(values=[Leaves])

    def when_a_dump_holds_a_named_tuple():
        def with_a_transform():
            def it_names_the_list_of_its_items(temp_module: types.ModuleType):
                class Bare(pydantic.BaseModel):
                    pair: Pair

                _bind(temp_module, Bare)

                with pytest.raises(
                    ValueError, match=r"holds Pair as a list of its items.*_fields"
                ):
                    NamespaceAwareSerde(values=[Bare])

    def when_a_framework_named_tuple_has_a_transform():
        def it_names_the_named_tuple_and_values(temp_module: types.ModuleType):
            @transform_fields(legacy_total)
            class Span(NamedTuple):
                total: int

            Span.__module__ = "json.spans"

            @dataclass
            class Holder:
                span: Span

            _bind(temp_module, Holder)

            with pytest.raises(
                ValueError, match=r"Span has @transform_fields.*NamedTuple.*values="
            ):
                NamespaceAwareSerde(values=[Holder])

    def when_the_serde_has_two_refusals():
        def it_raises_the_refusal_of_the_migration_table_first(
            temp_module: types.ModuleType,
        ):
            @transform_fields(legacy_total)
            class Tone(enum.Enum):
                LOW = 1

            _bind(temp_module, Tone)
            stranger = Migration.transform_fields(
                target=Stranger, transform=legacy_total
            )

            with pytest.raises(ValueError, match="neither an event nor a value"):
                NamespaceAwareSerde([stranger], values=[Tone])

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

        def it_records_the_shape_of_each_value(tmp_path: Path):
            path = tmp_path / "b.json"

            update_baseline(MigrationTarget(graph=_graph, baseline=path))

            values = json.loads(path.read_text())["values"]
            change = next(v for v in values if v["name"] == "Change")
            assert change["live"] == _CHANGE
            request = next(v for v in values if v["name"] == "Request")
            assert request["live"] == {"change": _CHANGE, "earlier": [_CHANGE]}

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


def check_live(tmp_path: Path, value: type) -> Any:
    target = _values_target(tmp_path / "b.json", value)
    update_baseline(target)
    return check(target)


def _values_target(path: Path, value: type) -> MigrationTarget:
    def graph(saver: BaseCheckpointSaver[Any]) -> EventGraph:
        saver.serde = NamespaceAwareSerde(events=[Holds], values=[value])
        return EventGraph([_on_holds], checkpointer=saver)

    return MigrationTarget(graph=graph, baseline=path)


def _recorded(path: Path, name: str, shape: dict[str, Any]) -> None:
    """The baseline of an earlier release, which stored *shape*."""
    raw = json.loads(path.read_text())
    for entry in raw["values"]:
        if entry["name"] == name:
            entry["earlier"] = [shape]
    path.write_text(json.dumps(raw))


def _count_to_total(data: Any) -> Any:
    if isinstance(data, dict) and "count" in data:
        data = {**data, "total": data["count"]}
        del data["count"]
    return data


class _ConvertedByValidator(pydantic.BaseModel):
    total: int | None

    @pydantic.model_validator(mode="before")
    @classmethod
    def _old_count(cls, data: Any) -> Any:
        return _count_to_total(data)


class _ConvertedByAlias(pydantic.BaseModel):
    total: int | None = pydantic.Field(
        validation_alias=pydantic.AliasChoices("total", "count")
    )


_CONVERSION = (
    "has a validator or an alias that can convert these fields: {problem}. The "
    "gate cannot run a validator. Add @transform_fields to {name} that converts "
    "them, so the rewrite migrates the stored data."
)


def describe_the_gate_on_value_fields():
    def when_the_class_converts_its_own_old_fields():
        @pytest.mark.parametrize("cls", [_ConvertedByValidator, _ConvertedByAlias])
        def it_reports_unrevivable_value_and_asks_for_a_transform(
            tmp_path: Path, temp_module: types.ModuleType, cls: type
        ):
            _bind(temp_module, cls)

            report = _check_value(tmp_path, cls, {"count": None})

            name = cls.__qualname__
            problem = f"{name} does not accept the stored fields ['count']"
            assert f"{name} {_CONVERSION.format(name=name, problem=problem)}" in (
                _error(report)
            )
            assert "Make the transform of" not in _error(report)

        @pytest.mark.parametrize("cls", [_ConvertedByValidator, _ConvertedByAlias])
        def it_is_what_the_constructor_that_langgraph_calls_builds(cls: type):
            assert cls(count=3).total == 3  # type: ignore[attr-defined]

        def with_a_transform_that_converts_them():
            def it_passes(tmp_path: Path, temp_module: types.ModuleType):
                @transform_fields(_count_to_total)
                class Counted(pydantic.BaseModel):
                    total: int | None

                    @pydantic.model_validator(mode="before")
                    @classmethod
                    def _old_count(cls, data: Any) -> Any:
                        return _count_to_total(data)

                _bind(temp_module, Counted)

                report = _check_value(tmp_path, Counted, {"count": None})

                assert report.passed

        def when_a_class_above_it_holds_its_old_shape():
            def it_names_the_class_that_converts(
                tmp_path: Path, temp_module: types.ModuleType
            ):
                class Holder(pydantic.BaseModel):
                    item: _ConvertedByValidator

                _bind(temp_module, _ConvertedByValidator, Holder)

                report = _check_value(tmp_path, Holder, {"item": {"count": None}})

                problem = (
                    "_ConvertedByValidator at item does not accept the stored "
                    "fields ['count']"
                )
                conversion = _CONVERSION.format(name="Holder", problem=problem)
                assert f"_ConvertedByValidator {conversion}" in _error(report)

            def with_a_class_that_does_not_convert_beside_it():
                def it_names_only_the_problems_of_the_class_that_converts(
                    tmp_path: Path, temp_module: types.ModuleType
                ):
                    class Other(pydantic.BaseModel):
                        new: int | None

                    class Holder(pydantic.BaseModel):
                        item: _ConvertedByValidator
                        other: Other

                    _bind(temp_module, _ConvertedByValidator, Other, Holder)
                    stored = {"item": {"count": None}, "other": {"old": None}}

                    report = _check_value(tmp_path, Holder, stored)

                    converts = _error(report).split("can convert these fields: ")[1]
                    assert converts.startswith(
                        "_ConvertedByValidator at item does not accept the stored "
                        "fields ['count']. The gate cannot run a validator."
                    )

        def when_the_stored_names_fit():
            def it_prints_nothing(tmp_path: Path, temp_module: types.ModuleType):
                _bind(temp_module, _ConvertedByValidator)

                report = _check_value(tmp_path, _ConvertedByValidator, {"total": None})

                assert report.passed
                assert "not verified" not in report.render(Invocation("app:target"))

        def when_the_stored_shape_holds_a_field_that_it_does_not_read():
            def it_reports_unrevivable_value(
                tmp_path: Path, temp_module: types.ModuleType
            ):
                _bind(temp_module, _ConvertedByValidator)

                report = _check_value(
                    tmp_path, _ConvertedByValidator, {"total": None, "note": None}
                )

                assert "does not accept the stored fields ['note']" in _error(report)

            def it_is_a_field_that_langgraph_drops():
                built = _ConvertedByValidator(total=1, note=1)  # type: ignore[call-arg]

                assert built.model_dump() == {"total": 1}

        def when_the_stored_shape_lost_a_field_that_it_does_not_fill():
            def it_reports_unrevivable_value(
                tmp_path: Path, temp_module: types.ModuleType
            ):
                class Labelled(pydantic.BaseModel):
                    total: int | None
                    label: str

                    @pydantic.model_validator(mode="before")
                    @classmethod
                    def _old_count(cls, data: Any) -> Any:
                        return _count_to_total(data)

                _bind(temp_module, Labelled)

                report = _check_value(tmp_path, Labelled, {"count": None})

                assert "requires the fields ['label', 'total']" in _error(report)

        def when_only_a_new_required_field_is_not_stored():
            def it_does_not_say_that_the_class_can_convert_it(
                tmp_path: Path, temp_module: types.ModuleType
            ):
                class Located(pydantic.BaseModel):
                    total: int | None
                    country: str

                    @pydantic.model_validator(mode="before")
                    @classmethod
                    def _old_count(cls, data: Any) -> Any:
                        return _count_to_total(data)

                _bind(temp_module, Located)

                report = _check_value(tmp_path, Located, {"total": None})

                assert "requires the fields ['country']" in _error(report)
                assert "validator or an alias" not in _error(report)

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
                _recorded(path, "Slip", {"count": None, "total": None})

                report = check(target)

                findings = [
                    f for f in report.findings if isinstance(f, UnrevivableValue)
                ]
                assert [f.subject for f in findings] == [f"{temp_module.__name__}:Slip"]
                assert "['count']" in findings[0].error
                assert "Add @transform_fields to Slip" in findings[0].error
                assert "Make the transform of" not in findings[0].error
                assert "LangGraph cannot build Slip from these fields" in (
                    findings[0].error
                )
                assert "Could not reconstruct" in findings[0].error

            def it_is_a_record_that_langgraph_does_not_build(
                temp_module: types.ModuleType,
            ):
                @dataclass
                class Slip:
                    total: int

                _bind(temp_module, Slip)
                record = ormsgpack.packb(
                    [temp_module.__name__, "Slip", {"count": 1, "total": 1}],
                    option=_option,
                )
                data = ormsgpack.packb(ormsgpack.Ext(2, record), option=_option)

                read = NamespaceAwareSerde(values=[Slip]).loads_typed(("msgpack", data))

                assert not isinstance(read, Slip)

    def when_the_transform_covers_the_dropped_field():
        def it_passes(tmp_path: Path):
            path = tmp_path / "b.json"
            target = MigrationTarget(graph=_graph, baseline=path)
            update_baseline(target)
            _recorded(path, "Change", _OLD_CHANGE_SHAPE)

            assert check(target).passed

    def when_the_transform_needs_a_field_that_the_release_does_not_write():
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
            assert "the current release writes raised" in findings[0].error

    def when_the_transform_raises_on_a_none_of_an_earlier_shape():
        def it_asks_to_accept_none(tmp_path: Path, temp_module: types.ModuleType):
            def add_to_count(fields: dict[str, Any]) -> dict[str, Any]:
                if "count" in fields:
                    fields["total"] = fields.pop("count") + 1
                return fields

            @transform_fields(add_to_count)
            @dataclass
            class Score:
                total: int

            _bind(temp_module, Score)

            report = _check_value(tmp_path, Score, {"count": None})

            assert "raised TypeError" in _error(report)
            assert "so a transform must accept None" in _error(report)

    def when_the_transform_raises_on_a_payload_that_holds_no_none():
        def it_does_not_ask_to_accept_none(
            tmp_path: Path, temp_module: types.ModuleType
        ):
            @transform_fields(refuse_total)
            @dataclass
            class Mark:
                kind: Literal["mark"]

            _bind(temp_module, Mark)

            report = _check_value(tmp_path, Mark, {"kind": "mark"})

            assert "raised KeyError" in _error(report)
            assert "must accept None" not in _error(report)

    def when_the_transform_overwrites_a_value_of_the_live_shape():
        def it_passes_because_the_gate_does_not_check_a_live_read(
            tmp_path: Path, temp_module: types.ModuleType
        ):
            def reset_unit(fields: dict[str, Any]) -> dict[str, Any]:
                fields["unit"] = "percent"
                return fields

            @transform_fields(reset_unit)
            class Money(pydantic.BaseModel):
                value: int
                unit: str

            _bind(temp_module, Money)

            assert _error(check_live(tmp_path, Money)) == ""

    def when_the_transform_raises_a_value_that_breaks_a_constraint():
        def it_passes(tmp_path: Path, temp_module: types.ModuleType):
            def legacy_coupon(fields: dict[str, Any]) -> dict[str, Any]:
                if fields.get("pct") == 0:
                    fields["pct"] = 1
                return fields

            @transform_fields(legacy_coupon)
            class Coupon(pydantic.BaseModel):
                code: str
                pct: int = pydantic.Field(gt=0)

            _bind(temp_module, Coupon)

            assert _error(check_live(tmp_path, Coupon)) == ""

    def when_the_transform_fills_only_a_missing_value():
        def it_passes(tmp_path: Path, temp_module: types.ModuleType):
            def default_unit(fields: dict[str, Any]) -> dict[str, Any]:
                if fields.get("unit") is None:
                    fields["unit"] = "kg"
                return fields

            @transform_fields(default_unit)
            class Weight(pydantic.BaseModel):
                value: int
                unit: str

            _bind(temp_module, Weight)

            report = _check_value(tmp_path, Weight, {"value": None})

            assert _error(report) == ""

    def when_a_recorded_shape_does_not_fit():
        def it_names_the_transform_and_the_check_command(
            tmp_path: Path, temp_module: types.ModuleType
        ):
            report = _check_class(tmp_path, temp_module, lambda cls: cls)

            finding = next(
                f for f in report.findings if isinstance(f, UnrevivableValue)
            )
            assert finding.lines(Invocation("app:target"))[-1] == (
                "Add or fix @transform_fields on Box, then run: "
                "python -m langgraph_events.serde.migrations check app:target"
            )

    def when_the_transform_changes_its_own_output():
        def it_reports_unrevivable_value(tmp_path: Path, temp_module: types.ModuleType):
            def bump(fields: dict[str, Any]) -> dict[str, Any]:
                fields["n"] = (fields.get("n") or 0) + 1
                return fields

            @transform_fields(bump)
            class Count(pydantic.BaseModel):
                n: int

            _bind(temp_module, Count)

            report = _check_value(tmp_path, Count, {"n": None})

            assert "Count must return its input unchanged" in _error(report)

    def when_the_live_shape_returns_to_an_earlier_shape():
        def it_names_the_live_shape_change(
            tmp_path: Path, temp_module: types.ModuleType
        ):
            path = tmp_path / "b.json"
            for fields in ({"a": (int, ...)}, {"a": (int, ...), "b": (int, 0)}):
                _bind(temp_module, pydantic.create_model("V", **fields))
                update_baseline(_values_target(path, temp_module.V))
            _bind(temp_module, pydantic.create_model("V", a=(int, ...)))
            target = _values_target(path, temp_module.V)

            changes = update_baseline(target)

            assert changes == (
                f'~ value {temp_module.__name__}:V live {{"a": null, "b": null}} '
                f'-> {{"a": null}}',
            )
            stale = check(target).render(Invocation("app:target"))
            assert "baseline-stale" not in stale

    def when_the_live_shape_changes_to_a_new_shape():
        def it_names_the_change_in_one_line(
            tmp_path: Path, temp_module: types.ModuleType
        ):
            path = tmp_path / "b.json"
            _bind(temp_module, pydantic.create_model("V", a=(int, ...)))
            update_baseline(_values_target(path, temp_module.V))
            _bind(temp_module, pydantic.create_model("V", b=(int, ...)))

            changes = update_baseline(_values_target(path, temp_module.V))

            assert changes == (
                f'~ value {temp_module.__name__}:V live {{"a": null}} -> {{"b": null}}',
            )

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
            assert lines[-1] == (
                "Run: python -m langgraph_events.serde.migrations baseline update "
                "app:target --no-value-change"
            )
            assert "update_baseline(target, no_value_change=True)" in lines[-2]

        def with_the_flag():
            def it_prints_each_live_shape_that_it_records(
                tmp_path: Path, temp_module: types.ModuleType
            ):
                path = tmp_path / "b.json"
                _bind(temp_module, pydantic.create_model("V", a=(int, ...)))
                values = [{"module": temp_module.__name__, "name": "V"}]
                raw = {"events": [], "migrations": [], "values": values}
                path.write_text(json.dumps({"version": 5, **raw}))

                changes = update_baseline(
                    _values_target(path, temp_module.V), no_value_change=True
                )

                assert f'+ value {temp_module.__name__}:V shape {{"a": null}}' in (
                    changes
                )

        def without_the_flag():
            def it_refuses_an_update(tmp_path: Path):
                path = tmp_path / "b.json"
                raw = {"events": [], "migrations": [], "values": []}
                path.write_text(json.dumps({"version": 5, **raw}))

                with pytest.raises(ValueFieldsUnrecordedError) as raised:
                    update_baseline(MigrationTarget(graph=_graph, baseline=path))

                assert raised.value.version == 5
                assert json.loads(path.read_text())["version"] == 5

        def when_the_update_adds_a_value_migration():
            def it_refuses_the_flag(tmp_path: Path):
                path = tmp_path / "b.json"
                raw = {"events": [], "migrations": [], "values": []}
                path.write_text(json.dumps({"version": 5, **raw}))
                target = MigrationTarget(graph=_graph, baseline=path)

                with pytest.raises(
                    NoValueChangeRefusedError, match="--no-value-change"
                ) as raised:
                    update_baseline(target, no_value_change=True)

                assert f"transform {_HERE}:Change via {_HERE}:legacy_place" in str(
                    raised.value
                )
                assert json.loads(path.read_text())["version"] == 5

            def it_prints_the_refusal_as_the_other_baseline_errors(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
            ):
                path = tmp_path / "b.json"
                raw = {"events": [], "migrations": [], "values": []}
                path.write_text(json.dumps({"version": 5, **raw}))
                monkeypatch.setattr(
                    sys.modules[__name__],
                    "CLI_TARGET",
                    MigrationTarget(graph=_graph, baseline=path),
                )
                spec = f"{__name__}:CLI_TARGET"

                code = main(["baseline", "update", spec, "--no-value-change"])

                err = capsys.readouterr().err
                assert code == 2
                assert err.startswith("error: --no-value-change states that")
                assert f"Run: {PROGRAM} baseline update {spec} --no-value-change" in (
                    err
                )

    def when_the_baseline_records_no_migration():
        def with_a_value_migration_in_the_code():
            def it_refuses_the_flag_and_says_why(tmp_path: Path):
                path = tmp_path / "b.json"
                path.write_text(json.dumps({"version": 3, "events": []}))
                target = MigrationTarget(graph=_graph, baseline=path)

                with pytest.raises(
                    NoValueChangeRefusedError, match="--no-value-change"
                ) as raised:
                    update_baseline(target, no_value_change=True)

                assert "version 3 records no migration" in str(raised.value)
                assert "the update adds" not in str(raised.value)
                assert json.loads(path.read_text())["version"] == 3

    def when_the_baseline_is_an_older_version():
        @pytest.mark.parametrize(
            ("version", "raw"),
            [(1, {"events": []}), (4, {"events": [], "migrations": []})],
        )
        def it_refuses_an_update_and_names_both_forms(
            tmp_path: Path, version: int, raw: dict[str, Any]
        ):
            path = tmp_path / "b.json"
            path.write_text(json.dumps({"version": version, **raw}))

            with pytest.raises(ValueFieldsUnrecordedError) as raised:
                update_baseline(MigrationTarget(graph=_graph, baseline=path))

            assert raised.value.version == version
            assert "baseline update <module:attr of the MigrationTarget> " in str(
                raised.value
            )
            assert "update_baseline(target, no_value_change=True)" in str(raised.value)
            assert "the commit before the value change" in str(raised.value)
            assert json.loads(path.read_text())["version"] == version

            def plain(saver: BaseCheckpointSaver[Any]) -> EventGraph:
                saver.serde = NamespaceAwareSerde(events=[Holds])
                return EventGraph([_on_holds], checkpointer=saver)

            target = MigrationTarget(graph=plain, baseline=path)
            update_baseline(target, no_value_change=True)

            assert json.loads(path.read_text())["version"] == 6

    def when_a_shape_is_not_an_object():
        def it_refuses_the_file(tmp_path: Path):
            path = tmp_path / "b.json"
            value = {"module": "app.money", "name": "Price", "live": ["amount"]}
            raw = {"events": [], "migrations": [], "values": [value]}
            path.write_text(json.dumps({"version": 6, **raw}))

            with pytest.raises(ValueError, match=r"malformed.*not an object"):
                Baseline.read(path)

    def when_a_version_5_file_is_written_again():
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
        def it_resets_the_shapes_to_the_live_shape(tmp_path: Path):
            path, previous = tmp_path / "b.json", tmp_path / "previous.json"
            target = MigrationTarget(graph=_graph, baseline=path)
            update_baseline(target)
            _recorded(path, "Change", _OLD_CHANGE_SHAPE)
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
            assert change["live"] == _CHANGE
            assert "earlier" not in change

    def when_a_required_field_was_added():
        def without_a_transform():
            def it_reports_unrevivable_value(
                tmp_path: Path, temp_module: types.ModuleType
            ):
                report = _check_class(tmp_path, temp_module, lambda cls: cls)

                findings = [
                    f for f in report.findings if isinstance(f, UnrevivableValue)
                ]
                assert "requires the fields ['extra']" in findings[0].error

        def when_a_transform_adds_it():
            def it_passes(tmp_path: Path, temp_module: types.ModuleType):
                report = _check_class(
                    tmp_path, temp_module, transform_fields(add_extra)
                )

                assert report.passed


def add_extra(fields: dict[str, Any]) -> dict[str, Any]:
    fields.setdefault("extra", 0)
    return fields


def _check_class(tmp_path: Path, module: types.ModuleType, decorate: Any) -> Any:
    """The gate on release 2 of ``Box``, which requires ``extra``. Release 1
    stored ``total`` only, and the baseline update of release 2 ran."""

    @decorate
    @dataclass
    class Box:
        total: int
        extra: int

    _bind(module, Box)
    return _check_value(tmp_path, Box, {"total": None})


def _check_value(tmp_path: Path, value: type, earlier: dict[str, Any]) -> Any:
    def graph(saver: BaseCheckpointSaver[Any]) -> EventGraph:
        saver.serde = _serde(values=[value])
        return EventGraph([_on_asked], checkpointer=saver)

    path = tmp_path / "b.json"
    target = MigrationTarget(graph=graph, baseline=path)
    update_baseline(target)
    _recorded(path, value.__name__, earlier)
    return check(target)


def _error(report: Any) -> str:
    findings = [f for f in report.findings if isinstance(f, UnrevivableValue)]
    return findings[0].error if findings else ""


def forget_change(fields: dict[str, Any]) -> dict[str, Any]:
    fields.pop("note", None)
    return fields


def forget_earlier(fields: dict[str, Any]) -> dict[str, Any]:
    fields["change"] = legacy_place(fields["change"])
    return fields


class Inner(pydantic.BaseModel):
    amount: int


class Plainer(pydantic.BaseModel):
    note: str = ""


class Said(pydantic.BaseModel):
    kind: Literal["said"] = "said"
    text: str


class Done(pydantic.BaseModel):
    kind: Literal["done"] = "done"
    count: int


type Answer[S: (Said, Plainer), D: (Done, Plainer)] = Annotated[
    Annotated[S, pydantic.Tag("said")] | Annotated[D, pydantic.Tag("done")],
    pydantic.Discriminator(lambda v: v.get("kind") if isinstance(v, dict) else v.kind),
]
type Boxed[T: (Inner, Plainer)] = T


class Answers[S: (Said, Plainer), D: (Done, Plainer)](pydantic.BaseModel):
    given: list[Answer[S, D]] = []


class Bound(Answers[Said, Done]):
    boxed: Boxed[Inner]


class Product(pydantic.BaseModel):
    kind: Literal["product"] = "product"
    sku: str
    quantity: int


class Gift(pydantic.BaseModel):
    kind: Literal["gift"] = "gift"
    sku: str
    quantity: int
    message: str


class Discount(pydantic.BaseModel):
    kind: Literal["discount"] = "discount"
    amount: int


def _lines_holder(module: types.ModuleType, other: type) -> type:
    """``Basket`` with ``lines: list[Product | other]``, tagged by ``kind``."""
    line = Annotated[Product | other, pydantic.Discriminator("kind")]  # type: ignore[valid-type]
    holder = pydantic.create_model("Basket", lines=(list[line], ...))  # type: ignore[valid-type]
    _bind(module, holder)
    return holder


def describe_the_gate_on_a_pydantic_dump():
    def when_a_class_that_only_the_dump_holds_changed():
        def it_reports_the_place(tmp_path: Path, temp_module: types.ModuleType):
            class Holder(pydantic.BaseModel):
                inner: Inner

            _bind(temp_module, Holder)

            report = _check_value(tmp_path, Holder, {"inner": {"total": None}})

            assert "Inner at inner does not accept the stored fields ['total']" in (
                _error(report)
            )
            assert "Pydantic ignores an unknown field" in _error(report)

    def when_the_transform_of_the_record_misses_a_place():
        @pytest.mark.parametrize(
            ("transform", "place"),
            [(forget_change, "change"), (forget_earlier, "earlier[]")],
        )
        def it_reports_the_place(
            transform: Any, place: str, tmp_path: Path, temp_module: types.ModuleType
        ):
            @transform_fields(transform)
            class Ask(pydantic.BaseModel):
                change: Change
                earlier: list[Change] = []

            _bind(temp_module, Ask)
            old = {"change": _OLD_CHANGE_SHAPE, "earlier": [_OLD_CHANGE_SHAPE]}

            report = _check_value(tmp_path, Ask, old)

            assert f"Change at {place} does not accept" in _error(report)

    def when_the_transform_of_the_record_calls_the_inner_one():
        def it_passes(tmp_path: Path):
            old = {"change": _OLD_CHANGE_SHAPE, "earlier": [_OLD_CHANGE_SHAPE]}

            assert _check_value(tmp_path, Request, old).passed

    def when_the_model_holds_itself():
        def it_passes(tmp_path: Path):
            old = {"count": None, "children": [{"count": None, "children": []}]}

            assert _check_value(tmp_path, Node, old).passed

    def when_one_class_became_a_list():
        def it_reports_the_place(tmp_path: Path, temp_module: types.ModuleType):
            class Many(pydantic.BaseModel):
                inner: list[Inner]

            _bind(temp_module, Many)

            report = _check_value(tmp_path, Many, {"inner": {"amount": None}})

            assert "inner holds a mapping" in _error(report)

    def when_a_container_holds_the_class():
        @pytest.mark.parametrize(
            ("annotation", "old", "place"),
            [
                (dict[str, Inner], {"": {"total": None}}, "held{}"),
                (tuple[Inner, int], [{"total": None}, None], "held[0]"),
                (Inner | None, {"|": [{"total": None}, None]}, "held"),
                (list[Inner | Plainer], [{"total": None}], "held[]"),
            ],
        )
        def it_reports_the_place(
            annotation: Any,
            old: Any,
            place: str,
            tmp_path: Path,
            temp_module: types.ModuleType,
        ):
            holder = pydantic.create_model("Holder", held=(annotation, ...))
            _bind(temp_module, holder)

            report = _check_value(tmp_path, holder, {"held": old})

            assert f"at {place} does not accept" in _error(report)

        def it_records_each_option_of_a_union(
            tmp_path: Path, temp_module: types.ModuleType
        ):
            holder = pydantic.create_model("Holder", held=(Inner | Plainer | None, ...))
            _bind(temp_module, holder)

            _check_value(tmp_path, holder, {"held": None})

            values = json.loads((tmp_path / "b.json").read_text())["values"]
            entry = next(v for v in values if v["name"] == "Holder")
            options = [{"amount": None}, {"note": None}, None]
            assert entry["live"] == {"held": {"|": options}}

        def it_records_the_options_in_one_order_for_each_order_of_the_union():
            first = pydantic.create_model("Holder", held=(Inner | Plainer, ...))
            second = pydantic.create_model("Holder", held=(Plainer | Inner, ...))
            options = [{"note": None}, {"amount": None}]

            assert LiveShape.of(first).shape == LiveShape.of(second).shape
            assert ValueShape.read({"held": {"|": options}}) == (
                LiveShape.of(first).shape
            )

    def when_two_options_of_a_recorded_union_do_not_fit():
        def it_reports_each_payload_that_it_sent(
            tmp_path: Path, temp_module: types.ModuleType
        ):
            holder = pydantic.create_model("Holder", held=(Inner | Plainer, ...))
            _bind(temp_module, holder)
            old = {"held": {"|": [{"total": None}, {"words": None}]}}

            error = _error(_check_value(tmp_path, holder, old))

            assert 'a stored value {"held": {"total": null}} does not fit' in error
            assert 'a stored value {"held": {"words": null}} does not fit' in error
            assert '"|"' not in error

        def it_reports_one_cause_once(tmp_path: Path, temp_module: types.ModuleType):
            holder = transform_fields(refuse_total)(
                pydantic.create_model("Holder", held=(Inner | Plainer, ...))
            )
            _bind(temp_module, holder)
            old = {"held": {"|": [{"total": None}, {"words": None}]}}

            error = _error(_check_value(tmp_path, holder, old))

            assert len(error.splitlines()) == 1
            assert "raised ValueError" in error

    def when_a_tuple_holds_another_count_of_items():
        def it_reports_the_count(tmp_path: Path, temp_module: types.ModuleType):
            holder = pydantic.create_model("Holder", held=(tuple[Inner, int], ...))
            _bind(temp_module, holder)

            report = _check_value(
                tmp_path, holder, {"held": [{"amount": None}, None, None]}
            )

            assert "held holds 3 items, and its annotation holds 2" in _error(report)

    def when_a_new_type_holds_the_class():
        def it_reports_the_place(tmp_path: Path, temp_module: types.ModuleType):
            inner_id = NewType("inner_id", Inner)
            holder = pydantic.create_model("Holder", inner=(inner_id, ...))
            _bind(temp_module, holder)

            report = _check_value(tmp_path, holder, {"inner": {"total": None}})

            assert "Inner at inner does not accept the stored fields ['total']" in (
                _error(report)
            )

        def when_a_dataclass_field_holds_it():
            def it_reaches_the_class(temp_module: types.ModuleType):
                plain_id = NewType("plain_id", Plain)

                @dataclass
                class Holder:
                    plain: plain_id  # type: ignore[valid-type]

                _bind(temp_module, Holder)

                serde = NamespaceAwareSerde(values=[Holder])

                labels = {identity.label for identity in serde.value_identities()}
                assert f"{_HERE}:Plain" in labels

    def when_options_of_a_union_share_field_names():
        def when_the_tagged_option_gained_a_required_field():
            def it_reports_the_tagged_option(
                tmp_path: Path, temp_module: types.ModuleType
            ):
                holder = _lines_holder(temp_module, Gift)
                gift = {"kind": "gift", "sku": None, "quantity": None}

                report = _check_value(tmp_path, holder, {"lines": [gift]})

                assert "Gift at lines[] requires the fields ['message']" in (
                    _error(report)
                )

        def when_the_tagged_option_renamed_a_field():
            def it_names_the_tagged_option_only(
                tmp_path: Path, temp_module: types.ModuleType
            ):
                holder = _lines_holder(temp_module, Discount)
                discount = {"kind": "discount", "percent": None}

                report = _check_value(tmp_path, holder, {"lines": [discount]})

                assert (
                    "Discount at lines[] does not accept the stored fields "
                    "['percent']. Discount at lines[] requires the fields "
                    "['amount'], which are not stored"
                ) in _error(report)
                assert "Product" not in _error(report)

    def when_a_stored_tag_names_no_option():
        def it_reports_the_tag(tmp_path: Path, temp_module: types.ModuleType):
            holder = _lines_holder(temp_module, Discount)
            gone = {"kind": "voucher", "amount": None}

            report = _check_value(tmp_path, holder, {"lines": [gone]})

            assert "lines[]: no option accepts the tag 'voucher'" in _error(report)

        def it_is_a_value_that_pydantic_refuses(temp_module: types.ModuleType):
            holder = _lines_holder(temp_module, Discount)

            with pytest.raises(pydantic.ValidationError):
                holder.model_validate({"lines": [{"kind": "voucher", "amount": 1}]})

        def with_an_option_whose_tag_field_holds_any_str():
            class Tagged(pydantic.BaseModel):
                kind: Literal["a"] = "a"
                x: int

            class Open(pydantic.BaseModel):
                kind: str
                y: int

            def it_passes_the_unchanged_code(
                tmp_path: Path, temp_module: types.ModuleType
            ):
                holder = pydantic.create_model("Holder", item=(Tagged | Open, ...))
                _bind(temp_module, Tagged, Open, holder)

                def graph(saver: BaseCheckpointSaver[Any]) -> EventGraph:
                    saver.serde = _serde(values=[holder])
                    return EventGraph([_on_asked], checkpointer=saver)

                target = MigrationTarget(graph=graph, baseline=tmp_path / "b.json")
                update_baseline(target)

                assert _error(check(target)) == ""

            def it_is_a_value_that_pydantic_accepts():
                holder = pydantic.create_model("Holder", item=(Tagged | Open, ...))

                held = holder.model_validate({"item": {"kind": "custom", "y": 1}})

                assert held.item == Open(kind="custom", y=1)

    def when_a_stored_tag_differs_from_the_tag_of_its_class():
        def it_reports_the_tag(tmp_path: Path, temp_module: types.ModuleType):
            holder = pydantic.create_model("Holder", line=(Discount, ...))
            _bind(temp_module, holder)
            other = {"kind": "voucher", "amount": None}

            report = _check_value(tmp_path, holder, {"line": other})

            assert (
                "line.kind holds the tag 'voucher', and its annotation accepts only "
                "'discount'"
            ) in _error(report)

        def it_is_a_value_that_pydantic_refuses():
            with pytest.raises(pydantic.ValidationError):
                Discount.model_validate({"kind": "voucher", "amount": 1})

    def when_the_place_cannot_be_judged():
        def it_names_the_place(tmp_path: Path, temp_module: types.ModuleType):
            @transform_fields(keep_fields)
            class Outer(pydantic.BaseModel):
                pair: Pair

            _bind(temp_module, Outer)

            report = _check_value(tmp_path, Outer, {"pair": None})

            assert report.passed
            assert report.unverified == (f"{temp_module.__name__}:Outer at pair",)
            assert "not verified" in report.render(Invocation("app:target"))

        def when_two_options_of_a_union_hold_it():
            def it_names_the_place_once():
                first = pydantic.create_model("First", pair=(Pair, ...))
                second = pydantic.create_model("Second", pair=(Pair, ...))
                holder = pydantic.create_model("Holder", held=(first | second, ...))

                assert LiveShape.of(holder).unverified == ("held.pair",)

    def when_a_wide_model_is_too_large():
        def it_names_each_place_it_cut(tmp_path: Path, temp_module: types.ModuleType):
            wide = pydantic.create_model(
                "Wide", **{f"f{i}": (int, 0) for i in range(60)}
            )
            mid = pydantic.create_model(
                "Mid", **{f"w{i}": (wide, ...) for i in range(60)}
            )
            top = pydantic.create_model("Top", mid=(mid, ...))
            _bind(temp_module, wide, mid, top)

            report = _check_value(
                tmp_path, top, {"mid": {f"w{i}": None for i in range(60)}}
            )

            assert report.passed
            assert f"{temp_module.__name__}:Top at mid.w0" in report.unverified

    def when_a_transform_branches_on_a_tag():
        def it_passes(tmp_path: Path, temp_module: types.ModuleType):
            class OldRef(pydantic.BaseModel):
                kind: Literal["ref"] = "ref"
                ref_id: int

            class Ref(pydantic.BaseModel):
                kind: Literal["ref"] = "ref"
                id: int

            class Text(pydantic.BaseModel):
                kind: Literal["text"] = "text"
                text: str

            def rename_ref_id(fields: dict[str, Any]) -> dict[str, Any]:
                held = fields.get("held")
                if isinstance(held, dict) and held.get("kind") == "ref":
                    if "ref_id" in held:
                        held["id"] = held.pop("ref_id")
                return fields

            old = pydantic.create_model(
                "Marked",
                held=(Annotated[OldRef | Text, pydantic.Discriminator("kind")], ...),
            )
            new = transform_fields(rename_ref_id)(
                pydantic.create_model(
                    "Marked",
                    held=(Annotated[Ref | Text, pydantic.Discriminator("kind")], ...),
                )
            )
            _bind(temp_module, OldRef, Ref, Text, new)

            report = _check_value(tmp_path, new, LiveShape.of(old).shape.template)

            assert _error(report) == ""

    def when_a_transform_branches_on_the_tag_of_a_dataclass():
        def it_passes(tmp_path: Path, temp_module: types.ModuleType):
            @dataclass
            class Word:
                kind: Literal["word"]

            def add_size(fields: dict[str, Any]) -> dict[str, Any]:
                if fields.get("kind") == "word":
                    fields.setdefault("size", 0)
                return fields

            @transform_fields(add_size)
            @dataclass
            class Sized:
                kind: Literal["word"]
                size: int

            Sized.__name__ = "Word"
            _bind(temp_module, Sized)

            report = _check_value(tmp_path, Sized, LiveShape.of(Word).shape.template)

            assert _error(report) == ""

    def when_the_value_is_a_root_model():
        def it_names_it_as_not_verified(tmp_path: Path, temp_module: types.ModuleType):
            class Totals(pydantic.RootModel[list[Inner]]):
                pass

            _bind(temp_module, Totals)

            report = _check_value(tmp_path, Totals, {})

            assert report.passed
            assert report.unverified == (f"{temp_module.__name__}:Totals at root",)

    def when_a_field_holds_a_subscripted_generic_alias():
        def it_holds_the_fields_of_each_class_the_alias_binds():
            shape, unverified = LiveShape.of(Bound)[:2]

            options = [{"kind": "done", "count": None}, {"kind": "said", "text": None}]
            assert shape.template == {
                "boxed": {"amount": None},
                "given": [{"|": options}],
            }
            assert unverified == ()

        def it_reports_a_changed_inner_class(
            tmp_path: Path, temp_module: types.ModuleType
        ):
            _bind(temp_module, Bound)
            old = {
                "boxed": {"amount": None},
                "given": [{"kind": "said", "words": None}],
            }

            report = _check_value(tmp_path, Bound, old)

            assert "Said at given[] does not accept the stored fields ['words']" in (
                _error(report)
            )
