"""Event-identity migrations for ``NamespaceAwareSerde``.

Re-export of the public surface from :mod:`langgraph_events.serde.migrations`'s
implementation modules. Authors write::

    from langgraph_events.serde.migrations import (
        AddField,
        Migration,
        RenameEvent,
        migrate_from,
    )

Decorator-driven migrations (``@migrate_from``) are picked up
automatically — :class:`NamespaceAwareSerde` walks the namespace
registry at construction. Hand-written :class:`Migration` lists for
cross-module renames or composite operations flow through the serde's
``migrations=`` kwarg.
"""

from langgraph_events.serde.migrations._core import (
    AddField,
    Migration,
    MigrationKey,
    MigrationSet,
    MoveValue,
    RenameEvent,
    SplitEvent,
    TransformFields,
    backfill,
    migrate_from,
    migrate_value_from,
    replay_reducer,
    split_event,
    transform_fields,
)
from langgraph_events.serde.migrations._gate import (
    AnonymousCallable,
    BaselineStale,
    Finding,
    GateError,
    GateReport,
    HandlerMissing,
    Invocation,
    MigrationOutOfScope,
    NoValueChangeRefusedError,
    PreviousRequiredError,
    SurvivedRelease,
    Uncovered,
    UncoveredValue,
    Unrevivable,
    UnrevivableValue,
    ValueFieldsUnrecordedError,
    ValueMoveOutOfScope,
    ValueTransformOutOfScope,
    check,
    hold_migration,
    update_baseline,
)
from langgraph_events.serde.migrations._live_set import (
    Accept,
    LiveSetOutcome,
    Verdict,
    WrongRelease,
    rewrite_live_set,
)
from langgraph_events.serde.migrations._postgres import (
    BackupOutcome,
    BackupRows,
    RestoreOutcome,
    backup_live_set,
    drop_backups,
    restore_live_set,
)
from langgraph_events.serde.migrations._target import (
    MigrationTarget,
    TargetError,
    list_thread_ids,
)
from langgraph_events.serde.migrations.testing import (
    assert_migration_gate,
    assert_resume_recovers,
    synthesize_legacy_payload,
)

__all__ = [
    "Accept",
    "AddField",
    "AnonymousCallable",
    "BackupOutcome",
    "BackupRows",
    "BaselineStale",
    "Finding",
    "GateError",
    "GateReport",
    "HandlerMissing",
    "Invocation",
    "LiveSetOutcome",
    "Migration",
    "MigrationKey",
    "MigrationOutOfScope",
    "MigrationSet",
    "MigrationTarget",
    "MoveValue",
    "NoValueChangeRefusedError",
    "PreviousRequiredError",
    "RenameEvent",
    "RestoreOutcome",
    "SplitEvent",
    "SurvivedRelease",
    "TargetError",
    "TransformFields",
    "Uncovered",
    "UncoveredValue",
    "Unrevivable",
    "UnrevivableValue",
    "ValueFieldsUnrecordedError",
    "ValueMoveOutOfScope",
    "ValueTransformOutOfScope",
    "Verdict",
    "WrongRelease",
    "assert_migration_gate",
    "assert_resume_recovers",
    "backfill",
    "backup_live_set",
    "check",
    "drop_backups",
    "hold_migration",
    "list_thread_ids",
    "migrate_from",
    "migrate_value_from",
    "replay_reducer",
    "restore_live_set",
    "rewrite_live_set",
    "split_event",
    "synthesize_legacy_payload",
    "transform_fields",
    "update_baseline",
]
