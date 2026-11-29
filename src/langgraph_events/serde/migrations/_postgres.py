"""The SQL and the private API of ``PostgresSaver`` that the commands use:
the thread listing, the backup of the live set, its restore, and the drop
of old backups.

The saver and psycopg are optional dependencies, so their imports are
local. Each operation reads the store through ``PostgresSaver._cursor()``,
which is private to the saver package, so a release of that package can
change it. It takes the lock of the saver, and a connection of its pool
when the saver holds a pool.

The live set is the latest checkpoint of each thread in each checkpoint
namespace, and the pending writes of that checkpoint. The rewrite
overwrites only these rows. It stores each changed channel under a new
blob version and keeps the old version, so the blobs need no copy. It
leaves the step writes of the ancestors, which hold the append channels,
so they need no copy.

A backup through ``get_tuple()`` cannot work: the serde migrates each
record on read. So the backup, the restore and the drop read and write
the stored rows, in SQL, through the connection of the saver, in one
transaction.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from langgraph_events.serde.migrations._target import TargetError, _one_line

if TYPE_CHECKING:
    from collections.abc import Callable

    from langgraph.checkpoint.base import BaseCheckpointSaver
    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg import Cursor, sql
    from psycopg.rows import DictRow

    from langgraph_events.serde.migrations._target import MigrationTarget


_THREAD_IDS_QUERY = (
    "SELECT DISTINCT thread_id FROM checkpoints WHERE checkpoint_ns = ''"
)

# ``to_regclass`` resolves the name as the unqualified SQL of the saver
# does. ``pg_class`` shows each table to each role, so ``elsewhere`` names
# each schema that holds a table the connection cannot reach.
_HAS_CHECKPOINTS_SQL = r"""
SELECT to_regclass('checkpoints') IS NOT NULL AS present, ARRAY(
    SELECT n.nspname FROM pg_class AS c
    JOIN pg_namespace AS n ON n.oid = c.relnamespace
    WHERE c.relname = 'checkpoints'
      AND c.relkind IN ('r', 'p')
      AND n.nspname NOT LIKE 'pg\_%'
      AND n.nspname <> 'information_schema'
    ORDER BY n.nspname
) AS elsewhere
"""

_BACKUP_TABLES_SQL = r"""
SELECT relname FROM pg_class
WHERE relkind = 'r'
  AND relnamespace = (SELECT oid FROM pg_namespace WHERE nspname = current_schema())
  AND relname ~ '^checkpoint(s|_writes)_bak_lge_m[0-9]+_[0-9a-f]{16}$'
ORDER BY relname
"""

_SHARED_COLUMNS_SQL = """
SELECT b.attname FROM pg_attribute AS b
JOIN pg_attribute AS l
  ON l.attrelid = %(live)s::regclass AND l.attname = b.attname
  AND l.attnum > 0 AND NOT l.attisdropped
WHERE b.attrelid = %(backup)s::regclass AND b.attnum > 0 AND NOT b.attisdropped
ORDER BY b.attnum
"""

_COPY_SQL = """
WITH added AS (
    INSERT INTO {checkpoints} ({c_columns})
    SELECT {c_columns} FROM (
        SELECT DISTINCT ON (thread_id) * FROM checkpoints
        WHERE checkpoint_ns = ''
        ORDER BY thread_id, checkpoint_id DESC
    ) AS latest
    ON CONFLICT DO NOTHING
    RETURNING thread_id, checkpoint_ns, checkpoint_id
), copied AS (
    INSERT INTO {writes} ({w_columns})
    SELECT {w_columns} FROM checkpoint_writes AS w
    WHERE EXISTS (
        SELECT 1 FROM added AS a
        WHERE (a.thread_id, a.checkpoint_ns, a.checkpoint_id)
            = (w.thread_id, w.checkpoint_ns, w.checkpoint_id)
    ) OR EXISTS (
        SELECT 1 FROM {checkpoints} AS b
        WHERE (b.thread_id, b.checkpoint_ns, b.checkpoint_id)
            = (w.thread_id, w.checkpoint_ns, w.checkpoint_id)
    )
    ON CONFLICT DO NOTHING
    RETURNING 1
)
SELECT (SELECT count(*) FROM {checkpoints}) AS kept_checkpoints,
       (SELECT count(*) FROM {writes}) AS kept_writes,
       (SELECT count(*) FROM added) AS added_checkpoints,
       (SELECT count(*) FROM copied) AS added_writes
"""

# A checkpoint names a version of each channel, but PostgresSaver stores a
# blob only for a channel that is absent from ``channel_values``, or that
# holds the ``true`` marker of a delta snapshot. A primitive value stays
# inline, and a consumed channel has no value. So the check covers each
# version that the restore changes and that needs a blob.
#
# An append channel with no snapshot at the checkpoint is also absent, and
# it has no blob: the step writes of the ancestors hold its value. LangGraph
# counts the steps of such a channel since its last snapshot in the
# ``counters_since_delta_snapshot`` metadata of the checkpoint. So an absent
# channel with a counter needs no blob. A checkpoint that a release before
# the append channels stored has no counter, so its blob stays checked.
_MISSING_BLOBS_SQL = """
SELECT count(*) AS missing FROM (
    SELECT DISTINCT b.thread_id, b.checkpoint_ns, v.channel, v.version
    FROM {checkpoints} AS b
    JOIN checkpoints AS t
      ON (t.thread_id, t.checkpoint_ns, t.checkpoint_id)
       = (b.thread_id, b.checkpoint_ns, b.checkpoint_id)
    CROSS JOIN LATERAL jsonb_each_text(b.checkpoint -> 'channel_versions')
      AS v(channel, version)
    WHERE v.version IS DISTINCT FROM t.checkpoint -> 'channel_versions' ->> v.channel
      AND (
        b.checkpoint -> 'channel_values' -> v.channel = 'true'::jsonb
        OR (
          b.checkpoint -> 'channel_values' -> v.channel IS NULL
          AND b.metadata -> 'counters_since_delta_snapshot' -> v.channel IS NULL
        )
      )
) AS needed
WHERE NOT EXISTS (
    SELECT 1 FROM checkpoint_blobs AS bl
    WHERE (bl.thread_id, bl.checkpoint_ns, bl.channel, bl.version)
        = (needed.thread_id, needed.checkpoint_ns, needed.channel, needed.version)
)
"""

_RESTORE_SQL = """
WITH restored_checkpoints AS (
    UPDATE checkpoints AS t SET checkpoint = b.checkpoint, metadata = b.metadata
    FROM {checkpoints} AS b
    WHERE (t.thread_id, t.checkpoint_ns, t.checkpoint_id)
        = (b.thread_id, b.checkpoint_ns, b.checkpoint_id)
    RETURNING 1
), restored_writes AS (
    UPDATE checkpoint_writes AS t SET channel = b.channel, type = b.type, blob = b.blob
    FROM {writes} AS b
    WHERE (t.thread_id, t.checkpoint_ns, t.checkpoint_id, t.task_id, t.idx)
        = (b.thread_id, b.checkpoint_ns, b.checkpoint_id, b.task_id, b.idx)
    RETURNING 1
), removed_writes AS (
    DELETE FROM checkpoint_writes AS t
    USING {checkpoints} AS b
    WHERE (t.thread_id, t.checkpoint_ns, t.checkpoint_id)
        = (b.thread_id, b.checkpoint_ns, b.checkpoint_id)
      AND NOT EXISTS (
        SELECT 1 FROM {writes} AS w
        WHERE (w.thread_id, w.checkpoint_ns, w.checkpoint_id, w.task_id, w.idx)
            = (t.thread_id, t.checkpoint_ns, t.checkpoint_id, t.task_id, t.idx)
      )
    RETURNING 1
)
SELECT (SELECT count(*) FROM restored_checkpoints) AS checkpoints,
       (SELECT count(*) FROM restored_writes) AS writes,
       (SELECT count(*) FROM removed_writes) AS removed_writes
"""


@dataclass(frozen=True)
class _Action:
    """A command that acts on the whole store, and the remedy that its
    refusal names."""

    name: str
    remedy: str


_BACKUP = _Action("backup", "Back up the store with the tools of its database.")
_RESTORE = _Action("restore", "Restore the store with the tools of its database.")
_DROP = _Action("drop-backups", "Drop the tables with the tools of its database.")


@dataclass(frozen=True)
class BackupRows:
    """A count of checkpoint rows and of pending-write rows of a backup."""

    checkpoints: int
    writes: int

    def __str__(self) -> str:
        """``1 checkpoint and 2 writes``."""
        checkpoints = "checkpoint" if self.checkpoints == 1 else "checkpoints"
        writes = "write" if self.writes == 1 else "writes"
        return f"{self.checkpoints} {checkpoints} and {self.writes} {writes}"


_NO_ROWS = BackupRows(checkpoints=0, writes=0)


@dataclass(frozen=True)
class BackupOutcome:
    """What :func:`backup_live_set` did to the backup of ``fingerprint``.

    ``kept`` holds the rows that the backup held before the run. A backup
    keeps each of them. ``added`` holds the rows that the run copied.
    """

    fingerprint: str
    kept: BackupRows
    added: BackupRows


@dataclass(frozen=True)
class RestoreOutcome:
    """What :func:`restore_live_set` did to the store.

    ``restored`` holds the rows of the backup of ``fingerprint`` that the
    restore put back. ``removed_writes`` counts the pending writes that
    the restore deleted: each write that a run added to a backed-up
    checkpoint after the backup.
    """

    fingerprint: str
    restored: BackupRows
    removed_writes: int


@dataclass(frozen=True)
class _Backup:
    """The two backup tables of one fingerprint, in the current schema."""

    fingerprint: str

    @classmethod
    def of_table(cls, name: str) -> _Backup:
        """The backup that the backup table *name* belongs to."""
        return cls(name.split("_bak_", 1)[1].replace("_", "-"))

    @property
    def checkpoints(self) -> str:
        return f"checkpoints_bak_{self._suffix}"

    @property
    def writes(self) -> str:
        return f"checkpoint_writes_bak_{self._suffix}"

    @property
    def _suffix(self) -> str:
        return self.fingerprint.replace("-", "_")

    def take(self, cursor: Cursor[DictRow]) -> BackupOutcome:
        """Copy the live set into the two tables."""
        held = _held_backups(cursor)
        if not _has_checkpoints(cursor):
            if held:
                raise TargetError(_no_live_tables(held))
            return BackupOutcome(self.fingerprint, kept=_NO_ROWS, added=_NO_ROWS)
        cursor.execute(
            self._sql(
                "CREATE TABLE IF NOT EXISTS {checkpoints} "
                "(LIKE checkpoints INCLUDING ALL)"
            )
        )
        cursor.execute(
            self._sql(
                "CREATE TABLE IF NOT EXISTS {writes} "
                "(LIKE checkpoint_writes INCLUDING ALL)"
            )
        )
        # Each statement sees one snapshot, so the counts of the backup
        # tables are the counts from before the copy.
        cursor.execute(
            self._sql(
                _COPY_SQL,
                checkpoints=_shared_columns(cursor, "checkpoints", self.checkpoints),
                writes=_shared_columns(cursor, "checkpoint_writes", self.writes),
            )
        )
        row = _one(cursor)
        return BackupOutcome(
            self.fingerprint,
            kept=BackupRows(row["kept_checkpoints"], row["kept_writes"]),
            added=BackupRows(row["added_checkpoints"], row["added_writes"]),
        )

    def restore(self, cursor: Cursor[DictRow]) -> RestoreOutcome:
        """Put back the rows of the backup, after the checks that refuse a
        missing backup and a missing blob version."""
        held = _held_backups(cursor)
        live = _has_checkpoints(cursor)
        if not live and not held:
            return RestoreOutcome(self.fingerprint, _NO_ROWS, removed_writes=0)
        if self not in held:
            raise TargetError(self._missing(held))
        if not live:
            raise TargetError(_no_live_tables(held))
        # A row lock on a blob does not stop a prune whose snapshot is older
        # than the restore. The table lock waits for a running prune, and
        # holds back a new one until the restore commits.
        cursor.execute("LOCK TABLE checkpoint_blobs IN SHARE MODE")
        cursor.execute(self._sql(_MISSING_BLOBS_SQL))
        missing = _one(cursor)["missing"]
        if missing:
            versions = "version" if missing == 1 else "versions"
            raise TargetError(
                f"The backup {self.fingerprint} names {missing} blob {versions} "
                f"that checkpoint_blobs no longer holds, so the restore would "
                f"lose a channel. A prune of old blob versions deletes such "
                f"versions. Nothing changed. {_RESTORE.remedy}"
            )
        cursor.execute(self._sql(_RESTORE_SQL))
        row = _one(cursor)
        restored = BackupRows(row["checkpoints"], row["writes"])
        return RestoreOutcome(self.fingerprint, restored, row["removed_writes"])

    def drop_others(self, cursor: Cursor[DictRow]) -> tuple[str, ...]:
        """Drop each backup of another fingerprint. Return the fingerprint of
        each dropped backup, sorted."""
        from psycopg import sql  # noqa: PLC0415

        dropped: set[str] = set()
        for name in _backup_tables(cursor):
            backup = _Backup.of_table(name)
            if backup != self:
                cursor.execute(sql.SQL("DROP TABLE {}").format(sql.Identifier(name)))
                dropped.add(backup.fingerprint)
        return tuple(sorted(dropped))

    def _missing(self, held: tuple[_Backup, ...]) -> str:
        """The message of a restore that finds no backup of the running
        code. It names each backup that the store holds."""
        names = ", ".join(backup.fingerprint for backup in held)
        holds = (
            f"The store holds the backup {names}"
            if held
            else "The store holds no backup"
        )
        return (
            f"The store holds no backup {self.fingerprint}, the migration "
            f"fingerprint of the running code. {holds}. Nothing changed. Run "
            f"restore in a container of the release that took the backup."
        )

    def _sql(
        self,
        template: str,
        *,
        checkpoints: list[str] | None = None,
        writes: list[str] | None = None,
    ) -> sql.Composed:
        """*template* with the two table names, and with the column lists
        ``{c_columns}`` and ``{w_columns}``."""
        from psycopg import sql  # noqa: PLC0415

        def columns(names: list[str] | None) -> sql.Composed:
            return sql.SQL(", ").join(sql.Identifier(n) for n in names or [])

        return sql.SQL(template).format(
            checkpoints=sql.Identifier(self.checkpoints),
            writes=sql.Identifier(self.writes),
            c_columns=columns(checkpoints),
            w_columns=columns(writes),
        )


def thread_ids(saver: BaseCheckpointSaver[Any]) -> list[str] | None:
    """The id of each thread with a root checkpoint in a ``PostgresSaver``,
    or ``None`` for another saver.

    Raises:
        TargetError: when the database refuses a statement.
    """
    postgres = _postgres_saver(saver)
    if postgres is None:
        return None
    import psycopg  # noqa: PLC0415

    try:
        with postgres._cursor() as cursor:
            if not _has_checkpoints(cursor):
                return []
            cursor.execute(_THREAD_IDS_QUERY)
            rows = cursor.fetchall()
    except psycopg.Error as error:
        raise TargetError.refused_listing(error) from error
    return [r["thread_id"] for r in rows]


def backup_live_set(target: MigrationTarget) -> BackupOutcome:
    """Back up the live set of the ``PostgresSaver`` store of *target*.

    The backup is named after the migration fingerprint of the running
    code: ``checkpoints_bak_<fp>`` holds the latest root checkpoint row of
    each thread, and ``checkpoint_writes_bak_<fp>`` holds the
    pending writes of those rows. ``<fp>`` is the fingerprint with ``_``
    for each ``-``. The copy runs in one transaction, and names the
    columns that each backup table and its live table share.

    A rerun under the same fingerprint keeps each row that the backup
    holds. It adds the latest row of each thread that appeared or changed
    since, and each pending write of a backed-up checkpoint that a run
    added since. The function drops no table.

    Raises:
        TargetError: when *target* sets ``threads``, when the saver is not
            a ``PostgresSaver``, or when the backup fails. A failed backup
            writes nothing.
    """
    return _on_store(target, _BACKUP, _Backup.take)


def restore_live_set(target: MigrationTarget) -> RestoreOutcome:
    """Put back the backup of the running code into the store of *target*.

    The backup is the one named after the migration fingerprint of the
    running code. The restore runs in one transaction. It overwrites each
    checkpoint row and each pending write that the backup holds and the
    store still holds under the same key. It deletes each pending write
    of a backed-up checkpoint that the backup does not hold: a run added
    it after the last backup. A checkpoint that a run wrote after the
    backup has a new key, so the restore leaves it.

    Before it writes, the restore checks each blob version that it puts
    back: each channel version of a backed-up checkpoint that differs
    from the version of the live row and that needs a blob. The rewrite
    keeps the old version, but a prune of old blob versions can delete
    it. The restore locks ``checkpoint_blobs`` against writes until the
    end of the transaction, so a prune waits for it.

    Raises:
        TargetError: when *target* sets ``threads``, when the saver is not
            a ``PostgresSaver``, when the store holds no backup of the
            running code (the message names each backup that the store
            holds), when a blob version that the restore puts back is
            missing, or when the restore fails. Then nothing changed.
    """
    return _on_store(target, _RESTORE, _Backup.restore)


def drop_backups(target: MigrationTarget) -> tuple[str, ...]:
    """Drop each backup of the store of *target* except the backup of the
    running code, in one transaction. Return the fingerprint of each
    dropped backup.

    The function drops only the tables in the current schema of the store
    whose name is the backup name of a fingerprint.

    Raises:
        TargetError: when *target* sets ``threads``, when the saver is not
            a ``PostgresSaver``, or when the drop fails. A failed drop
            drops nothing.
    """
    return _on_store(target, _DROP, _Backup.drop_others)


def _on_store[T](
    target: MigrationTarget,
    action: _Action,
    work: Callable[[_Backup, Cursor[DictRow]], T],
) -> T:
    """*work* on the backup of the running code and a cursor of the store
    of *target*, inside one transaction.

    A target that sets ``threads`` declares a store that other graphs can
    share, so the function refuses it before it opens the store.

    Raises:
        TargetError: when *target* sets ``threads``, when the saver is not
            a ``PostgresSaver``, or when the database refuses a statement.
            The transaction then writes nothing.
    """
    if target.threads is not None:
        raise TargetError(
            f"The {action.name} acts on the whole store, and the target sets "
            f"threads=, so other graphs can share the store. The {action.name} "
            f"needs a store that one graph owns. {action.remedy}"
        )
    backup = _Backup(target.snapshot().migrations.fingerprint)
    with target.open_store() as saver:
        postgres = _postgres_saver(saver)
        if postgres is None:
            raise TargetError(
                f"The {action.name} needs a PostgresSaver, and the saver of the "
                f"store is {type(saver).__name__}. {action.remedy}"
            )
        import psycopg  # noqa: PLC0415

        try:
            with postgres._cursor() as cursor, cursor.connection.transaction():
                return work(backup, cursor)
        except psycopg.Error as error:
            raise TargetError(
                f"The {action.name} failed and changed nothing: {_one_line(error)}"
            ) from error


def _has_checkpoints(cursor: Cursor[DictRow]) -> bool:
    """Whether the connection reaches a ``checkpoints`` table. A store
    before the first ``setup()`` of the saver has none, so it holds no
    checkpoint.

    Raises:
        TargetError: when the database holds a ``checkpoints`` table that
            the connection cannot reach.
    """
    cursor.execute(_HAS_CHECKPOINTS_SQL)
    row = _one(cursor)
    if row["present"]:
        return True
    if row["elsewhere"]:
        schemas = "schema" if len(row["elsewhere"]) == 1 else "schemas"
        raise TargetError(
            f"A checkpoints table is in the {schemas} "
            f"{', '.join(row['elsewhere'])}, and the connection cannot reach "
            f"it. The schema is not on the search_path of the connection, or "
            f"the role has no USAGE privilege on it."
        )
    return False


def _no_live_tables(held: tuple[_Backup, ...]) -> str:
    """The message of a store that holds the backups *held* and no
    ``checkpoints`` table."""
    names = ", ".join(backup.fingerprint for backup in held)
    return (
        f"The store holds the backup {names}, and no checkpoints table. "
        f"Nothing changed. Create the checkpoint tables with setup() of the "
        f"saver, or point the store at the database of the backup."
    )


def _backup_tables(cursor: Cursor[DictRow]) -> list[str]:
    """The name of each backup table in the current schema, sorted."""
    cursor.execute(_BACKUP_TABLES_SQL)
    return [row["relname"] for row in cursor.fetchall()]


def _held_backups(cursor: Cursor[DictRow]) -> tuple[_Backup, ...]:
    """Each backup whose two tables the current schema holds."""
    names = _backup_tables(cursor)
    backups = dict.fromkeys(_Backup.of_table(name) for name in names)
    return tuple(
        backup
        for backup in backups
        if backup.checkpoints in names and backup.writes in names
    )


def _shared_columns(cursor: Cursor[DictRow], live: str, backup: str) -> list[str]:
    """The columns that the table *backup* and the table *live* share, in
    the order of *backup*. A copy that names them still runs after an
    upgrade of the saver adds a column to *live*."""
    cursor.execute(_SHARED_COLUMNS_SQL, {"live": live, "backup": backup})
    return [row["attname"] for row in cursor.fetchall()]


def _one(cursor: Cursor[DictRow]) -> DictRow:
    row = cursor.fetchone()
    assert row is not None  # noqa: S101 - a SELECT of counts returns one row
    return row


def _postgres_saver(saver: BaseCheckpointSaver[Any]) -> PostgresSaver | None:
    """*saver* when it is a ``PostgresSaver``, else ``None``."""
    try:
        from langgraph.checkpoint.postgres import PostgresSaver  # noqa: PLC0415
    except ImportError:
        return None
    return saver if isinstance(saver, PostgresSaver) else None
