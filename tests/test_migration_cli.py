"""Tests for the migration CLI: ``python -m langgraph_events.serde.migrations``."""

import contextlib
import dataclasses
import json
import subprocess
import sys
import uuid
from typing import TYPE_CHECKING, Any

from _dict_saver import DictSaver
from _live_set_fixtures import (
    _cfg,
    _copy_to_namespace,
    _Counted,
    _no_store,
    _noop,
    _PostgresRows,
    _PostgresStore,
    _releases,
    _unsettling,
)
from _migration_fixtures import (
    _CLI,
    _MODULE,
    _TRIMMED,
    Shop,
    Trimmed,
    _baselined,
    _deleted_transform,
    _read,
    _target,
)
from conftest import Started
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, ConfigDict

from langgraph_events import (
    DomainEvent,
    Event,
    EventGraph,
    EventTopology,
    IntegrationEvent,
    Interrupted,
    Namespace,
    on,
)
from langgraph_events.serde import NamespaceAwareSerde
from langgraph_events.serde.migrations import (
    MigrationTarget,
    list_thread_ids,
)
from langgraph_events.serde.migrations.__main__ import main

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import pytest
    from langgraph.checkpoint.base import BaseCheckpointSaver
    from langgraph.checkpoint.memory import MemorySaver


_PLACED_RENAME = (
    "_live_set_fixtures:_releases.<locals>._OldPlaced to "
    "_live_set_fixtures:_releases.<locals>._Placed"
)


CLI_TARGET: MigrationTarget | None = None


def _install(monkeypatch: pytest.MonkeyPatch, target: MigrationTarget) -> str:
    monkeypatch.setattr(sys.modules[__name__], "CLI_TARGET", target)
    return f"{__name__}:CLI_TARGET"


class _Gone(IntegrationEvent):
    """A tombstone: the event class that ``retired=`` lists in the
    ``drop=`` tests."""


class _Hold(Interrupted):
    """A tombstone that pauses the thread that holds it."""


class _Retiring(Namespace):
    class Gone(DomainEvent):
        """A tombstone nested in a namespace."""


@on(Started)
def _emit_gone(event: Started) -> _Gone:
    return _Gone()


@on(Started)
def _pause_on_hold(event: Started) -> _Hold:
    return _Hold()


@on(Started)
def _emit_nested_gone(event: Started) -> _Retiring.Gone:
    return _Retiring.Gone()


def _unimportable() -> type[Event]:
    """A tombstone that no import reaches: a function defines it."""

    class _Unimportable(IntegrationEvent):
        pass

    return _Unimportable


def _own_serde(
    *events: type[Event], retired: type[Event] = _Gone
) -> Callable[[BaseCheckpointSaver[Any]], EventGraph]:
    """A graph factory that lists *retired* in ``retired=`` and sets a serde
    that reads only *events*."""

    def build(saver: BaseCheckpointSaver[Any]) -> EventGraph:
        saver.serde = NamespaceAwareSerde(events=events)
        return EventGraph([_noop], checkpointer=saver, retired=[retired])

    return build


def _seeded(seed: Callable[..., Any]) -> MemorySaver:
    """A store whose thread ``t1`` ran *seed* on one ``Started``."""
    from langgraph.checkpoint.memory import MemorySaver

    saver = MemorySaver()
    saver.serde = EventTopology([seed]).serde()
    EventGraph([seed], checkpointer=saver).invoke(Started(data="t1"), config=_cfg("t1"))
    return saver


def _retired_target(
    tmp_path: Path,
    *,
    drop: tuple[type[Event], ...] = (),
    seed: Callable[..., Any] = _emit_gone,
    retired: type[Event] = _Gone,
    graph: Callable[[BaseCheckpointSaver[Any]], EventGraph] | None = None,
) -> tuple[MigrationTarget, MemorySaver]:
    """A target with *drop*, whose topology lists *retired* in
    ``retired=``, over a store whose thread ``t1`` ran *seed*. *graph*
    replaces the graph factory of that topology."""
    saver = _seeded(seed)
    topology = EventTopology([_noop], retired=[retired])

    def current(s: BaseCheckpointSaver[Any]) -> EventGraph:
        s.serde = topology.serde()
        return EventGraph.of(topology, checkpointer=s)

    target = MigrationTarget(
        graph=graph or current,
        baseline=tmp_path / "baseline.json",
        store=lambda: contextlib.nullcontext(saver),
        drop=drop,
    )
    return target, saver


def _applied_clean(dropped: str) -> str:
    """The output of an apply that drops *dropped* from thread
    ``t1`` in one pass, then reads the thread clean."""
    return (
        "pass 1: applied: 1 thread, 1 rewrite, 0 unchanged, 0 refused\n"
        f"  t1: dropped {dropped}\n"
        "lge rewrite: clean (last plan: 1 thread, 0 rewrite, "
        "1 unchanged, 0 refused)\n"
    )


def _check_error(
    target: MigrationTarget,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> tuple[int, str]:
    """The exit code and the stderr of ``check`` on *target*."""
    code = main(["check", _install(monkeypatch, target)])
    return code, capsys.readouterr().err


def _rewrite(
    target: MigrationTarget, monkeypatch: pytest.MonkeyPatch, *flags: str
) -> int:
    """The exit code of ``rewrite`` with *flags* on *target*, under the
    fingerprint of its code."""
    expect = target.snapshot().migrations.fingerprint
    spec = _install(monkeypatch, target)
    return main(["rewrite", spec, "--expect", expect, *flags])


def _stored_types(saver: MemorySaver, tid: str) -> list[type]:
    graph = EventGraph([_noop], checkpointer=saver)
    return [type(event) for event in graph.get_state(_cfg(tid)).events]


def _on_postgres(tmp_path: Path, url: str) -> MigrationTarget:
    """The current release of :func:`_releases` over the Postgres store at
    *url*."""
    from langgraph.checkpoint.postgres import PostgresSaver

    return dataclasses.replace(
        _releases(tmp_path).current, store=lambda: PostgresSaver.from_conn_string(url)
    )


def _on_sqlite(tmp_path: Path) -> tuple[MigrationTarget, Path]:
    """The current release of :func:`_releases` over a new ``SqliteSaver``
    file, and the path of that file."""
    from langgraph.checkpoint.sqlite import SqliteSaver

    path = tmp_path / "store.db"
    target = dataclasses.replace(
        _releases(tmp_path).current,
        store=lambda: SqliteSaver.from_conn_string(str(path)),
    )
    return target, path


def _reader(url: str, *grants: str) -> str:
    """The URL of *url* as a new role that holds no privilege but *grants*."""
    rows = _PostgresRows(url)
    role = f"reader_{uuid.uuid4().hex[:8]}"
    password = "reader"  # noqa: S105  # pragma: allowlist secret
    rows.execute(f"CREATE ROLE {role} LOGIN PASSWORD '{password}'")
    for grant in grants:
        rows.execute(grant.format(role=role))
    host = url.split("://", 1)[1].partition("@")[2]
    return f"postgresql://{role}:{password}@{host}"


def _hidden_schema(url: str) -> str:
    """The URL of *url* as a role that can read each table of the schema
    ``public``, but has no USAGE privilege on that schema."""
    _PostgresRows(url).execute("REVOKE ALL ON SCHEMA public FROM PUBLIC")
    return _reader(url, "GRANT SELECT ON ALL TABLES IN SCHEMA public TO {role}")


def _unreachable_error(schema: str) -> str:
    return (
        f"error: A checkpoints table is in the schema {schema}, and the "
        f"connection cannot reach it. The schema is not on the search_path of "
        f"the connection, or the role has no USAGE privilege on it.\n"
    )


_HIDDEN_SCHEMA_ERROR = _unreachable_error("public")


def _no_live_tables_error(fingerprint: str) -> str:
    return (
        f"error: The store holds the backup {fingerprint}, and no checkpoints "
        f"table. Nothing changed. Create the checkpoint tables with setup() of "
        f"the saver, or point the store at the database of the backup.\n"
    )


def _held_backup_tables(url: str, fingerprint: str) -> list[str]:
    """Create the two tables of a backup of *fingerprint* at *url*. Return
    their names, sorted."""
    suffix = fingerprint.replace("-", "_")
    names = [f"checkpoint_writes_bak_{suffix}", f"checkpoints_bak_{suffix}"]
    for name in names:
        _PostgresRows(url).execute(f"CREATE TABLE {name} (x int)")
    return names


def _tables(url: str) -> list[str]:
    """The name of each table in the current schema of *url*, sorted."""
    return [
        row[0]
        for row in _PostgresRows(url).execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = current_schema() "
            "ORDER BY 1"
        )
    ]


def describe_gate_commands():
    def describe_check():
        def when_the_gate_passes():
            def it_exits_zero(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
            ):
                spec = _install(monkeypatch, _baselined(_target(tmp_path, Shop)))

                assert main(["check", spec]) == 0
                assert capsys.readouterr().out.startswith("lge migration gate: passed")

        def when_the_gate_finds_a_problem():
            def it_exits_one_and_prints_the_callers_command(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
            ):
                spec = _install(monkeypatch, _target(tmp_path, Shop))

                assert main(["check", spec]) == 1
                assert f"Run: {_CLI} baseline update {spec}" in capsys.readouterr().out

        def when_the_target_does_not_import():
            def it_exits_two(capsys: pytest.CaptureFixture[str]):
                assert main(["check", "no_such_module:target"]) == 2
                assert "does not import" in capsys.readouterr().err

        def when_the_attribute_is_not_a_target():
            def it_exits_two(capsys: pytest.CaptureFixture[str]):
                assert main(["check", "_migration_fixtures:_target"]) == 2
                assert "not a MigrationTarget" in capsys.readouterr().err

    def describe_baseline_update():
        def when_the_target_imports():
            def it_writes_the_baseline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
                target = _target(tmp_path, Shop)
                spec = _install(monkeypatch, target)

                assert main(["baseline", "update", spec]) == 0
                assert _read(target.baseline)["version"] == 6

            def it_prints_each_change(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
            ):
                target = _target(tmp_path, Shop)
                spec = _install(monkeypatch, target)

                main(["baseline", "update", spec])

                out = capsys.readouterr().out
                assert out.startswith(f"lge baseline: updated {target.baseline}\n")
                assert f"  + event {_MODULE}:Shop.Place.Placed\n" in out

            def when_the_file_already_matches_the_code():
                def it_says_so(
                    tmp_path: Path,
                    monkeypatch: pytest.MonkeyPatch,
                    capsys: pytest.CaptureFixture[str],
                ):
                    target = _target(tmp_path, Shop)
                    spec = _install(monkeypatch, target)
                    main(["baseline", "update", spec])
                    capsys.readouterr()

                    main(["baseline", "update", spec])

                    assert capsys.readouterr().out == (
                        f"lge baseline: {target.baseline} matches the code\n"
                    )

        def when_the_committed_file_records_no_value_field():
            def it_exits_two_and_names_the_flag(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
            ):
                target = _target(tmp_path, Shop)
                target.baseline.write_text(
                    json.dumps({"version": 5, "events": [], "values": []})
                )
                spec = _install(monkeypatch, target)

                assert main(["baseline", "update", spec]) == 2
                assert (
                    f"Run: {_CLI} baseline update {spec} --no-value-change"
                    in capsys.readouterr().err
                )
                assert _read(target.baseline)["version"] == 5

            def with_the_flag():
                def it_writes_version_6(
                    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
                ):
                    target = _target(tmp_path, Shop)
                    target.baseline.write_text(
                        json.dumps({"version": 5, "events": [], "values": []})
                    )
                    spec = _install(monkeypatch, target)

                    code = main(["baseline", "update", spec, "--no-value-change"])

                    assert code == 0
                    assert _read(target.baseline)["version"] == 6

        def when_a_shipped_migration_left_the_code():
            def it_exits_two_and_prints_the_callers_command(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
            ):
                target, _ = _deleted_transform(tmp_path)
                spec = _install(monkeypatch, target)

                assert main(["baseline", "update", spec]) == 2
                assert (
                    f"Run: {_CLI} baseline update {spec} --previous <baseline file "
                    f"of the previous release>" in capsys.readouterr().err
                )

        def when_the_previous_file_is_missing():
            def it_exits_two(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
            ):
                spec = _install(monkeypatch, _target(tmp_path, Shop))

                code = main(
                    ["baseline", "update", spec, "--previous", str(tmp_path / "x.json")]
                )

                assert code == 2
                assert "No previous baseline at" in capsys.readouterr().err

    def describe_baseline_hold():
        def when_every_argument_is_given():
            def it_writes_the_hold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
                target = _baselined(_target(tmp_path, Trimmed))
                previous = tmp_path / "prev.json"
                previous.write_text(target.baseline.read_text())
                label = _TRIMMED
                spec = _install(monkeypatch, target)

                code = main(
                    [
                        "baseline",
                        "hold",
                        spec,
                        label,
                        "--reason",
                        "subgraph",
                        "--previous",
                        str(previous),
                    ]
                )

                assert code == 0
                assert (
                    _read(target.baseline)["migrations"][0]["hold"]["reason"]
                    == "subgraph"
                )

        def when_the_reason_is_missing():
            def it_exits_two(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
                spec = _install(monkeypatch, _target(tmp_path, Trimmed))

                assert main(["baseline", "hold", spec, "rename m:X"]) == 2

    def describe_fingerprint():
        def when_the_file_records_migrations():
            def it_prints_the_fingerprint_of_the_file(
                tmp_path: Path, capsys: pytest.CaptureFixture[str]
            ):
                baseline = tmp_path / "baseline.json"
                baseline.write_text(
                    json.dumps(
                        {
                            "version": 4,
                            "events": [],
                            "migrations": [{"label": "rename m:Old"}],
                        }
                    )
                )

                assert main(["fingerprint", str(baseline)]) == 0
                assert capsys.readouterr().out == "lge-m1-dbc7afada42b30d1\n"

        def when_the_file_predates_v4():
            def it_exits_two(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
                baseline = tmp_path / "baseline.json"
                baseline.write_text(json.dumps({"version": 3, "events": []}))

                assert main(["fingerprint", str(baseline)]) == 2
                assert "records no migrations" in capsys.readouterr().err

    def when_the_removed_positional_form_is_used():
        def it_exits_two_and_prints_the_new_command(
            capsys: pytest.CaptureFixture[str],
        ):
            assert main(["myapp.graph:build", "baseline.json"]) == 2
            assert (
                f"{_CLI} check <module:attr of the MigrationTarget>"
                in capsys.readouterr().err
            )

    def when_invoked_as_a_module():
        def it_advertises_the_working_entrypoint():
            result = subprocess.run(  # noqa: S603 - fixed argv, no shell
                [sys.executable, "-m", "langgraph_events.serde.migrations"],
                capture_output=True,
                check=False,
            )

            assert result.returncode == 2
            assert (
                b"usage: python -m langgraph_events.serde.migrations" in result.stderr
            )


def describe_rewrite_command():
    def describe_rewrite():
        def when_the_apply_reads_clean():
            def it_exits_zero_and_logs_each_pass(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
            ):
                releases = _releases(tmp_path)
                releases.seed("t1")
                spec = _install(monkeypatch, releases.current)

                code = main(["rewrite", spec, "--expect", releases.expect, "--apply"])

                out, err = capsys.readouterr()
                assert code == 0
                assert out == (
                    "pass 1: applied: 1 thread, 1 rewrite, 0 unchanged, 0 refused\n"
                    "lge rewrite: clean (last plan: 1 thread, 0 rewrite, "
                    "1 unchanged, 0 refused)\n"
                )
                assert err == ""

        def when_a_plan_finds_a_thread_to_rewrite():
            def it_exits_one_and_names_the_apply_command(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
            ):
                releases = _releases(tmp_path)
                releases.seed("t1")
                spec = _install(monkeypatch, releases.current)

                code = main(["rewrite", spec, "--expect", releases.expect])

                assert code == 1
                assert capsys.readouterr().out == (
                    "lge rewrite: not clean (last plan: 1 thread, 1 rewrite, "
                    "0 unchanged, 0 refused)\n"
                    f"  t1: needs a rewrite, migrates {_PLACED_RENAME}\n"
                    f"  Run: {_CLI} rewrite {spec} --apply --expect {releases.expect}\n"
                )

        def when_the_plan_also_refuses_a_thread():
            def it_says_that_the_rewrite_skips_the_refused_thread(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
            ):
                releases = _releases(tmp_path)
                releases.seed("t1")
                target = MigrationTarget(
                    graph=releases.current.graph,
                    baseline=releases.current.baseline,
                    store=releases.current.store,
                    threads=lambda saver: ["t1", "ghost"],
                )
                spec = _install(monkeypatch, target)

                main(["rewrite", spec, "--expect", releases.expect])

                assert capsys.readouterr().out.endswith(
                    f"  Run: {_CLI} rewrite {spec} --apply --expect {releases.expect}\n"
                    "  The rewrite skips each refused thread. Do the action that "
                    "its reason names, then run the rewrite again.\n"
                )

        def when_the_last_plan_refuses_a_thread():
            def it_prints_the_reason_and_no_apply_command(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
            ):
                releases = _releases(tmp_path)
                target = MigrationTarget(
                    graph=releases.current.graph,
                    baseline=releases.current.baseline,
                    store=releases.current.store,
                    threads=lambda saver: ["ghost"],
                )
                spec = _install(monkeypatch, target)

                code = main(["rewrite", spec, "--expect", releases.expect, "--apply"])

                out = capsys.readouterr().out
                assert code == 1
                assert out.endswith(
                    "  ghost: refused, no checkpoint for this thread id\n"
                )

        def when_the_store_is_a_sqlite_saver():
            def it_rewrites_each_root_thread_and_exits_zero(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
            ):
                from langgraph.checkpoint.sqlite import SqliteSaver

                path = str(tmp_path / "store.db")
                with SqliteSaver.from_conn_string(path) as saver:
                    releases = _releases(tmp_path, saver)
                    releases.seed("t1", "t2")
                    _copy_to_namespace(saver, "t1", "child:1")
                target = dataclasses.replace(
                    releases.current, store=lambda: SqliteSaver.from_conn_string(path)
                )
                spec = _install(monkeypatch, target)

                code = main(["rewrite", spec, "--expect", releases.expect, "--apply"])

                out = capsys.readouterr().out
                assert code == 0
                assert out.startswith(
                    "pass 1: applied: 2 threads, 2 rewrite, 0 unchanged, 0 refused\n"
                    "lge rewrite: clean"
                )

        def when_the_store_is_a_custom_saver():
            def when_the_target_lists_its_threads():
                def with_list_thread_ids():
                    def it_rewrites_each_root_thread_and_exits_zero(
                        tmp_path: Path,
                        monkeypatch: pytest.MonkeyPatch,
                        capsys: pytest.CaptureFixture[str],
                    ):
                        releases = _releases(tmp_path, DictSaver())
                        releases.seed("t1")
                        _copy_to_namespace(releases.saver, "t1", "child:1")
                        target = dataclasses.replace(
                            releases.current, threads=list_thread_ids
                        )
                        spec = _install(monkeypatch, target)

                        code = main(
                            ["rewrite", spec, "--expect", releases.expect, "--apply"]
                        )

                        assert code == 0
                        assert capsys.readouterr().out.startswith(
                            "pass 1: applied: 1 thread, 1 rewrite, 0 unchanged, "
                            "0 refused\n"
                        )

            def when_the_saver_does_not_overwrite_a_checkpoint():
                def it_exits_one_and_names_the_saver_behaviour(
                    tmp_path: Path,
                    monkeypatch: pytest.MonkeyPatch,
                    capsys: pytest.CaptureFixture[str],
                ):
                    releases = _releases(tmp_path, DictSaver(put_overwrites=False))
                    releases.seed("t1")
                    tup = releases.saver.get_tuple(_cfg("t1"))
                    assert tup is not None
                    checkpoint_id = tup.config["configurable"]["checkpoint_id"]
                    target = dataclasses.replace(
                        releases.current, threads=list_thread_ids
                    )
                    spec = _install(monkeypatch, target)

                    code = main(
                        ["rewrite", spec, "--expect", releases.expect, "--apply"]
                    )

                    out = capsys.readouterr().out.splitlines()
                    start = next(
                        i for i, line in enumerate(out) if line.startswith("lge ")
                    )
                    report = out[start:]
                    assert code == 1
                    assert report[1].startswith(
                        f"  t1: needs a rewrite, migrates {_PLACED_RENAME}, the "
                        f"last pass refused it: the "
                        f"saver did not overwrite checkpoint {checkpoint_id}; "
                    )

        def when_the_store_has_no_checkpoint_table():
            def when_the_store_is_a_postgres_saver():
                def it_plans_no_thread_exits_zero_and_creates_no_table(
                    tmp_path: Path,
                    monkeypatch: pytest.MonkeyPatch,
                    capsys: pytest.CaptureFixture[str],
                    bare_postgres_url: str,
                ):
                    target = _on_postgres(tmp_path, bare_postgres_url)
                    expect = target.snapshot().migrations.fingerprint
                    spec = _install(monkeypatch, target)

                    code = main(["rewrite", spec, "--expect", expect])

                    out, err = capsys.readouterr()
                    assert code == 0
                    assert out == (
                        "lge rewrite: clean (last plan: 0 threads, "
                        "0 rewrite, 0 unchanged, 0 refused)\n"
                    )
                    assert err == ""
                    assert _tables(bare_postgres_url) == []

            def when_the_store_is_a_sqlite_saver():
                def it_exits_zero_and_creates_no_table(
                    tmp_path: Path,
                    monkeypatch: pytest.MonkeyPatch,
                    capsys: pytest.CaptureFixture[str],
                ):
                    import sqlite3

                    target, path = _on_sqlite(tmp_path)
                    expect = target.snapshot().migrations.fingerprint
                    spec = _install(monkeypatch, target)

                    code = main(["rewrite", spec, "--expect", expect])

                    assert code == 0
                    assert capsys.readouterr().out == (
                        "lge rewrite: clean (last plan: 0 threads, "
                        "0 rewrite, 0 unchanged, 0 refused)\n"
                    )
                    with contextlib.closing(sqlite3.connect(path)) as conn:
                        tables = conn.execute(
                            "SELECT name FROM sqlite_master WHERE type = 'table'"
                        ).fetchall()
                    assert tables == []

        def when_the_sqlite_file_is_not_a_database():
            def it_exits_two_and_names_the_database_error_only(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
            ):
                target, path = _on_sqlite(tmp_path)
                path.write_bytes(b"not a database" * 100)
                expect = target.snapshot().migrations.fingerprint
                spec = _install(monkeypatch, target)

                code = main(["rewrite", spec, "--expect", expect])

                err = capsys.readouterr().err
                assert code == 2
                assert err == (
                    "error: The store refused the thread listing "
                    "(DatabaseError: file is not a database).\n"
                )

        def when_the_database_refuses_the_thread_listing():
            def it_exits_two_and_names_the_database_error_only(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
                postgres_url: str,
            ):
                target = _on_postgres(tmp_path, _reader(postgres_url))
                expect = target.snapshot().migrations.fingerprint
                spec = _install(monkeypatch, target)

                code = main(["rewrite", spec, "--expect", expect])

                out, err = capsys.readouterr()
                assert code == 2
                assert out == ""
                assert err == (
                    "error: The store refused the thread listing "
                    "(InsufficientPrivilege: permission denied for table "
                    "checkpoints).\n"
                )

        def when_the_role_cannot_use_the_schema_of_the_table():
            def it_exits_two_and_names_the_schema(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
                postgres_store: _PostgresStore,
            ):
                url = _hidden_schema(postgres_store.rows.url)
                spec = _install(monkeypatch, _on_postgres(tmp_path, url))

                code = main(["rewrite", spec, "--expect", postgres_store.fingerprint])

                out, err = capsys.readouterr()
                assert code == 2
                assert out == ""
                assert err == _HIDDEN_SCHEMA_ERROR

        def when_the_table_is_in_a_schema_off_the_search_path():
            def it_exits_two_and_names_the_schema(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
                bare_postgres_url: str,
            ):
                rows = _PostgresRows(bare_postgres_url)
                rows.execute("CREATE SCHEMA app")
                rows.execute("CREATE TABLE app.checkpoints (x int)")
                target = _on_postgres(tmp_path, bare_postgres_url)
                expect = target.snapshot().migrations.fingerprint
                spec = _install(monkeypatch, target)

                code = main(["rewrite", spec, "--expect", expect])

                out, err = capsys.readouterr()
                assert code == 2
                assert out == ""
                assert err == _unreachable_error("app")

        def when_a_class_stage_transform_does_not_settle():
            def it_exits_one_and_names_the_migration(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
            ):
                target = _unsettling(tmp_path)
                expect = target.snapshot().migrations.fingerprint
                spec = _install(monkeypatch, target)

                code = main(["rewrite", spec, "--expect", expect, "--apply"])

                out = capsys.readouterr().out.splitlines()
                assert code == 1
                assert out[1] == (
                    f"  t1: refused, a migration of {_Counted.__module__}:"
                    f"{_Counted.__qualname__} does not settle: a read of the "
                    f"rewritten value in channel 'events' changes it again. "
                    f"Make each class-stage transform return its own output "
                    f"unchanged. Do not remove a field of the live class. Set it "
                    f"to a value instead, then rerun"
                )

        def when_the_running_release_is_not_the_expected_one():
            def it_exits_three_and_names_both_fingerprints(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
            ):
                releases = _releases(tmp_path)
                spec = _install(monkeypatch, releases.previous)
                running = releases.previous.snapshot().migrations.fingerprint

                code = main(["rewrite", spec, "--expect", releases.expect, "--apply"])

                assert code == 3
                assert capsys.readouterr().err == (
                    f"lge rewrite: wrong release. The running code holds the "
                    f"migrations {running}, not {releases.expect}.\n"
                    "  running migrations: none\n"
                    f"  Run the command in the release whose baseline gives "
                    f"{releases.expect}: {_CLI} rewrite {spec} --apply --expect "
                    f"{releases.expect}\n"
                )

            def with_accept_flags():
                def it_keeps_each_accept_word_in_the_command(
                    tmp_path: Path,
                    monkeypatch: pytest.MonkeyPatch,
                    capsys: pytest.CaptureFixture[str],
                ):
                    releases = _releases(tmp_path)
                    spec = _install(monkeypatch, releases.previous)
                    flags = ["--accept", "rewrite", "--accept", "raw-revive"]

                    code = main(["rewrite", spec, "--expect", releases.expect, *flags])

                    assert code == 3
                    assert (
                        capsys.readouterr()
                        .err.splitlines()[-1]
                        .endswith(
                            f"{_CLI} rewrite {spec} --expect {releases.expect} "
                            f"--accept rewrite --accept raw-revive"
                        )
                    )


def describe_rewrite_drop():
    def when_the_target_drops_a_retired_event():
        def when_apply_is_given():
            def it_drops_each_stored_instance(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
            ):
                target, saver = _retired_target(tmp_path, drop=(_Gone,))

                code = _rewrite(target, monkeypatch, "--apply")

                assert code == 0
                assert capsys.readouterr().out == _applied_clean(
                    "1 event of test_migration_cli:_Gone"
                )
                assert _stored_types(saver, "t1") == [Started]

        def when_apply_is_not_given():
            def it_plans_the_drop_and_writes_nothing(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
            ):
                target, saver = _retired_target(tmp_path, drop=(_Gone,))
                expect = target.snapshot().migrations.fingerprint
                spec = _install(monkeypatch, target)

                code = main(["rewrite", spec, "--expect", expect])

                assert code == 1
                assert capsys.readouterr().out == (
                    "lge rewrite: not clean (last plan: 1 thread, 1 rewrite, "
                    "0 unchanged, 0 refused)\n"
                    "  t1: needs a rewrite, drops 1 event of "
                    "test_migration_cli:_Gone\n"
                    f"  Run: {_CLI} rewrite {spec} --apply --expect {expect}\n"
                )
                assert _stored_types(saver, "t1") == [Started, _Gone]

    def when_drop_holds_a_value_that_is_not_an_event_class():
        def it_exits_two_and_names_the_value(
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
            capsys: pytest.CaptureFixture[str],
        ):
            target, _ = _retired_target(tmp_path, drop=("test_migration_cli:_Gone",))

            assert _check_error(target, monkeypatch, capsys) == (
                2,
                "error: MigrationTarget(drop=...) takes Event classes, got "
                "'test_migration_cli:_Gone'. Pass the class whose stored instances "
                "must leave the log.\n",
            )

    def when_retired_does_not_list_a_class_in_drop():
        def _not_retired(label: str) -> str:
            return (
                f"error: MigrationTarget(drop=...) names {label}, which retired= "
                f"of the graph does not list. drop deletes stored events, so it "
                f"takes only a retired tombstone. List the class in retired=, or "
                f"remove it from drop.\n"
            )

        def when_the_class_is_another_tombstone():
            def when_the_command_is_check():
                def it_exits_two_and_names_the_class(
                    tmp_path: Path,
                    monkeypatch: pytest.MonkeyPatch,
                    capsys: pytest.CaptureFixture[str],
                ):
                    target, _ = _retired_target(tmp_path, drop=(_Hold,))

                    assert _check_error(target, monkeypatch, capsys) == (
                        2,
                        _not_retired("test_migration_cli:_Hold"),
                    )

            def when_the_command_is_rewrite():
                def it_exits_two_before_it_opens_the_store(
                    tmp_path: Path,
                    monkeypatch: pytest.MonkeyPatch,
                    capsys: pytest.CaptureFixture[str],
                ):
                    target, saver = _retired_target(tmp_path, drop=(_Hold,))
                    opened: list[MemorySaver] = []

                    def store() -> contextlib.nullcontext[MemorySaver]:
                        opened.append(saver)
                        return contextlib.nullcontext(saver)

                    target = dataclasses.replace(target, store=store)
                    spec = _install(monkeypatch, target)

                    code = main(["rewrite", spec, "--expect", "any", "--apply"])

                    assert code == 2
                    assert capsys.readouterr() == (
                        "",
                        _not_retired("test_migration_cli:_Hold"),
                    )
                    assert opened == []

        def when_the_class_is_live():
            def it_exits_two_and_names_the_class(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
            ):
                target, _ = _retired_target(tmp_path, drop=(Started,))

                assert _check_error(target, monkeypatch, capsys) == (
                    2,
                    _not_retired("conftest:Started"),
                )

    def when_the_graph_factory_builds_its_own_serde():
        def when_the_serde_reads_the_class():
            def it_drops_each_stored_instance(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
            ):
                target, saver = _retired_target(
                    tmp_path, drop=(_Gone,), graph=_own_serde(Started, _Gone)
                )

                code = _rewrite(target, monkeypatch, "--apply")

                assert code == 0
                assert capsys.readouterr().out == _applied_clean(
                    "1 event of test_migration_cli:_Gone"
                )
                assert _stored_types(saver, "t1") == [Started]

        def when_the_serde_does_not_read_the_class():
            def it_exits_two_and_names_the_class(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
            ):
                unimportable = _unimportable()
                target, _ = _retired_target(
                    tmp_path,
                    drop=(unimportable,),
                    graph=_own_serde(Started, retired=unimportable),
                )

                assert _check_error(target, monkeypatch, capsys) == (
                    2,
                    "error: MigrationTarget(drop=...) names test_migration_cli:"
                    "_unimportable.<locals>._Unimportable, which the serde of the "
                    "graph does not revive to that class, so the rewrite cannot "
                    "find its stored instances. Build the serde of the checkpointer "
                    "with topology.serde(), which reads each class of retired=. "
                    "Cause: MigrationTarget() cannot drop "
                    "_unimportable.<locals>._Unimportable: the checkpointer's serde "
                    "does not revive that identity to this class. Pass it via "
                    "events= or nest it inside a namespace passed via namespaces=, "
                    "so the walk can recognise its stored instances.\n",
                )

    def when_the_dropped_class_is_nested_in_a_namespace():
        def it_drops_each_stored_instance(
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
            capsys: pytest.CaptureFixture[str],
        ):
            target, saver = _retired_target(
                tmp_path,
                drop=(_Retiring.Gone,),
                seed=_emit_nested_gone,
                retired=_Retiring.Gone,
            )

            code = _rewrite(target, monkeypatch, "--apply")

            assert code == 0
            assert capsys.readouterr().out == _applied_clean(
                "1 event of test_migration_cli:_Retiring.Gone"
            )
            assert _stored_types(saver, "t1") == [Started]

    def when_a_thread_is_paused_on_a_dropped_class():
        def it_exits_one_under_accept_rewrite_and_names_the_thread(
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
            capsys: pytest.CaptureFixture[str],
        ):
            target, _ = _retired_target(
                tmp_path, drop=(_Hold,), seed=_pause_on_hold, retired=_Hold
            )

            code = _rewrite(target, monkeypatch, "--accept", "rewrite")

            assert code == 1
            assert capsys.readouterr().out == (
                "lge rewrite: not clean (last plan: 1 thread, 0 rewrite, "
                "0 unchanged, 1 refused)\n"
                "  t1: refused, thread is paused on _Hold, a dropped class; "
                "abandon it first\n"
            )

    def when_the_target_drops_nothing():
        def it_keeps_each_stored_retired_event(
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
            capsys: pytest.CaptureFixture[str],
        ):
            target, saver = _retired_target(tmp_path)

            code = _rewrite(target, monkeypatch, "--apply")

            assert code == 0
            assert capsys.readouterr().out == (
                "lge rewrite: clean (last plan: 1 thread, 0 rewrite, "
                "1 unchanged, 0 refused)\n"
            )
            assert _stored_types(saver, "t1") == [Started, _Gone]


def describe_rewrite_accept():
    def when_a_plan_finds_a_thread_to_rewrite():
        def when_accept_is_rewrite():
            def it_exits_zero(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
            ):
                releases = _releases(tmp_path)
                releases.seed("t1")
                spec = _install(monkeypatch, releases.current)

                code = main(
                    [
                        "rewrite",
                        spec,
                        "--expect",
                        releases.expect,
                        "--accept",
                        "rewrite",
                    ]
                )

                assert code == 0
                assert capsys.readouterr().out == (
                    "lge rewrite: accepted, rewrite (--accept rewrite; last plan: "
                    "1 thread, 1 rewrite, 0 unchanged, 0 refused)\n"
                    f"  t1: needs a rewrite, migrates {_PLACED_RENAME}\n"
                )

    def when_the_last_plan_refuses_a_thread():
        def _refusing(tmp_path: Path) -> tuple[MigrationTarget, str]:
            releases = _releases(tmp_path)
            target = dataclasses.replace(
                releases.current, threads=lambda saver: ["ghost"]
            )
            return target, releases.expect

        def when_accept_is_rewrite():
            def it_exits_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
                target, expect = _refusing(tmp_path)
                spec = _install(monkeypatch, target)

                code = main(
                    ["rewrite", spec, "--expect", expect, "--accept", "rewrite"]
                )

                assert code == 1

        def when_accept_is_refused():
            def it_exits_zero(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
            ):
                target, expect = _refusing(tmp_path)
                spec = _install(monkeypatch, target)

                code = main(
                    [
                        "rewrite",
                        spec,
                        "--expect",
                        expect,
                        "--apply",
                        "--accept",
                        "refused",
                    ]
                )

                assert code == 0
                assert capsys.readouterr().out.endswith(
                    "  ghost: refused, no checkpoint for this thread id\n"
                )

    def when_accept_is_refused():
        def when_the_store_does_not_settle_after_every_pass():
            def it_exits_zero_and_names_the_next_command(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
            ):
                releases = _releases(tmp_path, DictSaver(put_overwrites=False))
                releases.seed("t1")
                target = dataclasses.replace(releases.current, threads=list_thread_ids)
                spec = _install(monkeypatch, target)

                code = main(
                    [
                        "rewrite",
                        spec,
                        "--expect",
                        releases.expect,
                        "--apply",
                        "--accept",
                        "refused",
                    ]
                )

                out = capsys.readouterr().out.splitlines()
                assert code == 0
                assert out[-2:] == [
                    "  The store did not settle after 3 passes.",
                    f"  Run: {_CLI} rewrite {spec} --apply --expect "
                    f"{releases.expect} --accept refused",
                ]

    def when_a_value_revives_raw():
        def _raw_target(tmp_path: Path) -> MigrationTarget:
            saver = InMemorySaver()
            graph = _raw_graph(saver)
            graph.invoke(HoldsPair(pair=_StrictPair(t=(1, 2))), config=_cfg("t1"))
            return MigrationTarget(
                graph=_raw_graph,
                baseline=tmp_path / "b.json",
                store=lambda: contextlib.nullcontext(saver),
                threads=lambda saver: ["t1"],
            )

        def it_exits_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
            code = _rewrite(_raw_target(tmp_path), monkeypatch, "--accept", "rewrite")

            assert code == 1

        def when_accept_also_names_raw_revive():
            def it_exits_zero_and_names_the_value(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
            ):
                target = _raw_target(tmp_path)
                flags = ("--accept", "rewrite", "--accept", "raw-revive")

                code = _rewrite(target, monkeypatch, *flags)

                assert code == 0
                assert capsys.readouterr().out == (
                    "lge rewrite: accepted, clean (--accept rewrite --accept "
                    "raw-revive; last plan: 1 thread, 0 rewrite, 1 unchanged, "
                    "0 refused)\n"
                    f"  t1: revives raw, accepted: {__name__}:_StrictPair: "
                    f"t: tuple_type\n"
                    "  Each later plan refuses these values again while the store "
                    "holds them, unless it gets --accept raw-revive too.\n"
                )

    def when_accept_names_two_verdicts():
        def it_exits_two(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
            argv = ["--accept", "rewrite", "--accept", "refused"]

            code = main(["rewrite", "m:t", "--expect", "x", *argv])

            assert code == 2
            assert capsys.readouterr().err == (
                "error: --accept takes one verdict, and it got rewrite, refused. "
                "Give the worst verdict of the last plan that still exits 0.\n"
            )

    def when_accept_is_not_a_state():
        def it_exits_two(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
            code = main(["rewrite", "m:t", "--expect", "x", "--accept", "dirty"])

            assert code == 2
            assert "invalid choice: 'dirty'" in capsys.readouterr().err


class _StrictPair(BaseModel):
    model_config = ConfigDict(strict=True)

    t: tuple[int, int]


class HoldsPair(IntegrationEvent):
    pair: _StrictPair | None = None


@on(HoldsPair)
def _on_pair(event: HoldsPair) -> None:
    return None


def _raw_graph(saver: BaseCheckpointSaver[Any]) -> EventGraph:
    saver.serde = NamespaceAwareSerde(events=[HoldsPair])
    return EventGraph([_on_pair], checkpointer=saver)


def describe_backup_command():
    def when_the_store_is_postgres():
        def it_exits_zero_and_prints_the_rows_it_kept_and_added(
            monkeypatch: pytest.MonkeyPatch,
            capsys: pytest.CaptureFixture[str],
            postgres_store: _PostgresStore,
        ):
            target = postgres_store.releases.current
            expect = postgres_store.fingerprint
            rows = postgres_store.rows
            spec = _install(monkeypatch, target)

            code = main(["backup", spec])

            out, err = capsys.readouterr()
            assert code == 0
            assert out == (
                f"lge backup: {expect} kept 0 checkpoints and 0 writes, added 1 "
                f"checkpoint and 1 write.\n"
            )
            assert err == ""
            assert rows.checkpoint(
                "t1", postgres_store.backup_table()
            ) == rows.checkpoint("t1")

        def when_it_runs_again():
            def it_keeps_the_rows(
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
                postgres_store: _PostgresStore,
            ):
                target = postgres_store.releases.current
                expect = postgres_store.fingerprint
                spec = _install(monkeypatch, target)
                main(["backup", spec])
                capsys.readouterr()

                code = main(["backup", spec])

                assert code == 0
                assert capsys.readouterr().out == (
                    f"lge backup: {expect} kept 1 checkpoint and 1 write, added 0 "
                    f"checkpoints and 0 writes.\n"
                )

        def when_the_backup_fails():
            def it_exits_two_and_writes_nothing(
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
                postgres_store: _PostgresStore,
            ):
                target = postgres_store.releases.current
                rows = postgres_store.rows
                rows.execute(f"CREATE TABLE {postgres_store.backup_table()} (x int)")
                spec = _install(monkeypatch, target)

                code = main(["backup", spec])

                out, err = capsys.readouterr()
                assert code == 2
                assert out == ""
                assert err.startswith("error: The backup failed and changed nothing: ")
                assert rows.backup_tables() == [postgres_store.backup_table()]

    def when_the_role_cannot_use_the_schema_of_the_table():
        def it_exits_two_and_creates_no_table(
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
            capsys: pytest.CaptureFixture[str],
            postgres_store: _PostgresStore,
        ):
            url = _hidden_schema(postgres_store.rows.url)
            spec = _install(monkeypatch, _on_postgres(tmp_path, url))

            code = main(["backup", spec])

            assert code == 2
            assert capsys.readouterr().err == _HIDDEN_SCHEMA_ERROR
            assert postgres_store.rows.backup_tables() == []

    def when_the_store_has_no_checkpoint_table():
        def when_the_store_holds_no_backup():
            def it_exits_zero_backs_up_nothing_and_creates_no_table(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
                bare_postgres_url: str,
            ):
                target = _on_postgres(tmp_path, bare_postgres_url)
                expect = target.snapshot().migrations.fingerprint
                spec = _install(monkeypatch, target)

                code = main(["backup", spec])

                out, err = capsys.readouterr()
                assert code == 0
                assert out == (
                    f"lge backup: {expect} kept 0 checkpoints and 0 writes, added 0 "
                    f"checkpoints and 0 writes.\n"
                )
                assert err == ""
                assert _tables(bare_postgres_url) == []

        def when_the_store_holds_a_backup():
            def it_exits_two_and_changes_nothing(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
                bare_postgres_url: str,
            ):
                target = _on_postgres(tmp_path, bare_postgres_url)
                expect = target.snapshot().migrations.fingerprint
                tables = _held_backup_tables(bare_postgres_url, expect)
                spec = _install(monkeypatch, target)

                code = main(["backup", spec])

                out, err = capsys.readouterr()
                assert code == 2
                assert out == ""
                assert err == _no_live_tables_error(expect)
                assert _tables(bare_postgres_url) == tables

    def when_the_store_is_not_postgres():
        def it_exits_two(
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
            capsys: pytest.CaptureFixture[str],
        ):
            spec = _install(monkeypatch, _releases(tmp_path).current)

            assert main(["backup", spec]) == 2
            assert capsys.readouterr().err == (
                "error: The backup needs a PostgresSaver, and the saver of the "
                "store is InMemorySaver. Back up the store with the tools of its "
                "database.\n"
            )

    def when_the_target_sets_threads():
        def it_exits_two_before_it_opens_the_store(
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
            capsys: pytest.CaptureFixture[str],
        ):
            target = dataclasses.replace(
                _releases(tmp_path).current, store=_no_store, threads=list_thread_ids
            )
            spec = _install(monkeypatch, target)

            assert main(["backup", spec]) == 2
            assert capsys.readouterr().err.startswith(
                "error: The backup acts on the whole store, and the target sets "
                "threads=, "
            )


def describe_restore_command():
    def when_the_store_holds_the_backup_of_the_running_code():
        def it_exits_zero_and_prints_the_counts(
            monkeypatch: pytest.MonkeyPatch,
            capsys: pytest.CaptureFixture[str],
            postgres_store: _PostgresStore,
        ):
            target = postgres_store.releases.current
            expect = postgres_store.fingerprint
            rows = postgres_store.rows
            before = rows.checkpoint("t1")
            spec = _install(monkeypatch, target)
            main(["backup", spec])
            main(["rewrite", spec, "--expect", expect, "--apply"])
            capsys.readouterr()

            code = main(["restore", spec])

            assert code == 0
            assert capsys.readouterr().out == (
                f"lge restore: {expect} put back 1 checkpoint and 1 write, and "
                f"removed 0 writes that the backup does not hold.\n"
            )
            assert rows.checkpoint("t1") == before

    def when_the_store_holds_no_backup_of_the_running_code():
        def it_exits_two_and_changes_nothing(
            monkeypatch: pytest.MonkeyPatch,
            capsys: pytest.CaptureFixture[str],
            postgres_store: _PostgresStore,
        ):
            target = postgres_store.releases.current
            expect = postgres_store.fingerprint
            rows = postgres_store.rows
            before = rows.checkpoint("t1")
            spec = _install(monkeypatch, target)

            code = main(["restore", spec])

            out, err = capsys.readouterr()
            assert code == 2
            assert out == ""
            assert err == (
                f"error: The store holds no backup {expect}, the migration "
                f"fingerprint of the running code. The store holds no backup. "
                f"Nothing changed. Run restore in a container of the release "
                f"that took the backup.\n"
            )
            assert rows.checkpoint("t1") == before

    def when_the_role_cannot_use_the_schema_of_the_backup():
        def it_exits_two_and_changes_nothing(
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
            capsys: pytest.CaptureFixture[str],
            postgres_store: _PostgresStore,
        ):
            target = postgres_store.releases.current
            rows = postgres_store.rows
            main(["backup", _install(monkeypatch, target)])
            postgres_store.rewrite()
            before = rows.checkpoint("t1")
            url = _hidden_schema(rows.url)
            spec = _install(monkeypatch, _on_postgres(tmp_path, url))
            capsys.readouterr()

            code = main(["restore", spec])

            assert code == 2
            assert capsys.readouterr().err == _HIDDEN_SCHEMA_ERROR
            assert rows.checkpoint("t1") == before

    def when_the_store_has_no_checkpoint_table():
        def when_the_store_holds_no_backup():
            def it_exits_zero_and_puts_back_nothing(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
                bare_postgres_url: str,
            ):
                target = _on_postgres(tmp_path, bare_postgres_url)
                expect = target.snapshot().migrations.fingerprint
                spec = _install(monkeypatch, target)
                main(["backup", spec])
                capsys.readouterr()

                code = main(["restore", spec])

                out, err = capsys.readouterr()
                assert code == 0
                assert out == (
                    f"lge restore: {expect} put back 0 checkpoints and 0 writes, and "
                    f"removed 0 writes that the backup does not hold.\n"
                )
                assert err == ""
                assert _tables(bare_postgres_url) == []

        def when_the_store_holds_the_backup_of_the_running_code():
            def it_exits_two_and_changes_nothing(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
                bare_postgres_url: str,
            ):
                target = _on_postgres(tmp_path, bare_postgres_url)
                expect = target.snapshot().migrations.fingerprint
                tables = _held_backup_tables(bare_postgres_url, expect)
                spec = _install(monkeypatch, target)

                code = main(["restore", spec])

                out, err = capsys.readouterr()
                assert code == 2
                assert out == ""
                assert err == _no_live_tables_error(expect)
                assert _tables(bare_postgres_url) == tables

        def when_the_store_holds_a_backup_of_another_release():
            def it_exits_two_and_names_the_backup(
                tmp_path: Path,
                monkeypatch: pytest.MonkeyPatch,
                capsys: pytest.CaptureFixture[str],
                bare_postgres_url: str,
            ):
                target = _on_postgres(tmp_path, bare_postgres_url)
                expect = target.snapshot().migrations.fingerprint
                other = "lge-m1-0000000000000000"
                tables = _held_backup_tables(bare_postgres_url, other)
                spec = _install(monkeypatch, target)

                code = main(["restore", spec])

                out, err = capsys.readouterr()
                assert code == 2
                assert out == ""
                assert err == (
                    f"error: The store holds no backup {expect}, the migration "
                    f"fingerprint of the running code. The store holds the backup "
                    f"{other}. Nothing changed. Run restore in a container of the "
                    f"release that took the backup.\n"
                )
                assert _tables(bare_postgres_url) == tables

    def when_the_store_is_not_postgres():
        def it_exits_two(
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
            capsys: pytest.CaptureFixture[str],
        ):
            spec = _install(monkeypatch, _releases(tmp_path).current)

            assert main(["restore", spec]) == 2
            assert capsys.readouterr().err.startswith(
                "error: The restore needs a PostgresSaver"
            )


def describe_drop_backups_command():
    def when_the_store_holds_a_backup_of_another_release():
        def it_exits_zero_and_names_each_dropped_backup(
            monkeypatch: pytest.MonkeyPatch,
            capsys: pytest.CaptureFixture[str],
            postgres_store: _PostgresStore,
        ):
            target = postgres_store.releases.current
            rows = postgres_store.rows
            rows.execute("CREATE TABLE checkpoints_bak_lge_m1_0000000000000000 (x int)")
            spec = _install(monkeypatch, target)
            main(["backup", spec])
            capsys.readouterr()

            code = main(["drop-backups", spec])

            assert code == 0
            assert capsys.readouterr().out == (
                "lge drop-backups: dropped lge-m1-0000000000000000.\n"
            )
            assert postgres_store.backup_table() in rows.backup_tables()

    def when_the_store_holds_only_the_backup_of_the_running_code():
        def it_exits_zero_and_says_so(
            monkeypatch: pytest.MonkeyPatch,
            capsys: pytest.CaptureFixture[str],
            postgres_store: _PostgresStore,
        ):
            target = postgres_store.releases.current
            spec = _install(monkeypatch, target)

            code = main(["drop-backups", spec])

            assert code == 0
            assert capsys.readouterr().out == "lge drop-backups: nothing to drop.\n"

    def when_the_store_is_not_postgres():
        def it_exits_two(
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
            capsys: pytest.CaptureFixture[str],
        ):
            spec = _install(monkeypatch, _releases(tmp_path).current)

            assert main(["drop-backups", spec]) == 2
            assert capsys.readouterr().err.startswith(
                "error: The drop-backups needs a PostgresSaver"
            )


def describe_target_errors():
    def when_the_graph_factory_raises():
        def it_exits_two_and_names_the_error(
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
            capsys: pytest.CaptureFixture[str],
        ):
            def build(saver: object) -> EventGraph:
                raise KeyError("DATABASE_URL")

            spec = _install(
                monkeypatch, MigrationTarget(graph=build, baseline=tmp_path / "b.json")
            )

            assert main(["check", spec]) == 2
            assert capsys.readouterr().err == "error: KeyError: 'DATABASE_URL'\n"

    def when_the_graph_factory_takes_no_checkpointer():
        def it_exits_two_and_names_the_factory_signature(
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
            capsys: pytest.CaptureFixture[str],
        ):
            def build() -> EventGraph:
                raise AssertionError("the factory ran")

            target = MigrationTarget(graph=build, baseline=tmp_path / "b.json")  # type: ignore[arg-type]
            spec = _install(monkeypatch, target)

            assert main(["check", spec]) == 2
            assert capsys.readouterr().err == (
                "error: The graph factory of the target cannot take a "
                "checkpointer: too many positional arguments. Write it as "
                "def build(checkpointer) -> EventGraph | EventStore, and build "
                "it on that checkpointer.\n"
            )

    def when_the_store_opens_an_async_saver():
        def it_exits_two_and_names_the_sync_saver(
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
            capsys: pytest.CaptureFixture[str],
        ):
            from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

            releases = _releases(tmp_path)
            target = dataclasses.replace(
                releases.current,
                store=lambda: AsyncSqliteSaver.from_conn_string(str(tmp_path / "s.db")),
            )
            spec = _install(monkeypatch, target)

            code = main(["rewrite", spec, "--expect", releases.expect, "--apply"])

            assert code == 2
            assert capsys.readouterr().err == (
                "error: The store= function of the target returned an async "
                "context manager. The command needs a sync checkpointer. "
                "Return the sync saver of the same database, for example "
                "SqliteSaver.from_conn_string(path) for an AsyncSqliteSaver, or "
                "PostgresSaver.from_conn_string(url) for an AsyncPostgresSaver.\n"
            )

    def when_the_store_does_not_open():
        def it_exits_two_and_prints_the_error_on_one_line(
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
            capsys: pytest.CaptureFixture[str],
        ):
            releases = _releases(tmp_path)

            def no_store() -> contextlib.AbstractContextManager[MemorySaver]:
                raise ConnectionError("connection refused\n\tIs the server running?")

            target = MigrationTarget(
                graph=releases.current.graph,
                baseline=releases.current.baseline,
                store=no_store,
            )
            spec = _install(monkeypatch, target)

            code = main(["rewrite", spec, "--expect", releases.expect, "--apply"])

            assert code == 2
            assert capsys.readouterr().err == (
                "error: ConnectionError: connection refused Is the server running?\n"
            )
