"""The graph, the baseline file and the store that every command reads."""

import annotationlib
import contextlib
import inspect
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from langgraph.checkpoint.memory import MemorySaver

from langgraph_events._event import Event
from langgraph_events._identity import Identity
from langgraph_events._rewrite import validate_drop
from langgraph_events.serde.migrations._core import (
    _declares_migration,
    _init_fields,
    _serde_event_classes,
)
from langgraph_events.serde.migrations._value_shapes import LiveShape

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from contextlib import AbstractContextManager
    from pathlib import Path

    from langgraph.checkpoint.base import BaseCheckpointSaver

    from langgraph_events import EventGraph, EventStore
    from langgraph_events.serde._jsonplus import NamespaceAwareSerde
    from langgraph_events.serde.migrations._core import MigrationSet, ValueIdentity


class TargetError(Exception):
    """The target cannot give what a command needs from it."""

    @classmethod
    def refused_listing(cls, error: BaseException) -> TargetError:
        """The error of a store that refuses the thread listing with
        *error*."""
        return cls(f"The store refused the thread listing ({_one_line(error)}).")


@dataclass(frozen=True)
class MigrationTarget:
    """One graph, its committed baseline and its store.

    ``graph`` builds the graph on the checkpointer it receives. It can
    return an :class:`~langgraph_events.EventGraph`, whose
    :attr:`~langgraph_events.EventGraph.event_store` the commands use, or an
    :class:`~langgraph_events.EventStore` when the commands must not build
    the services of a run. The target sets the serde of the topology on
    the checkpointer of such a store, see :meth:`build`. The gate passes an
    empty in-memory saver, so building reads no store.
    ``baseline`` is the path of the committed baseline file. ``store``
    returns a context manager that opens the real sync checkpointer. The
    ``backup``, ``rewrite``, ``restore`` and ``drop-backups`` commands use
    it. ``threads`` lists the ids of the threads
    in the store. It is needed only for a saver other than ``PostgresSaver``,
    ``SqliteSaver`` or ``MemorySaver``, or for a store that more than one
    graph shares. :func:`list_thread_ids` lists the threads of any saver
    through its public ``list()``, for a small store. A target with
    ``threads`` declares a store that other graphs can share, so
    :func:`backup_live_set`, :func:`restore_live_set` and
    :func:`drop_backups`, which act on the whole store, refuse it.
    ``drop`` names the event classes whose stored instances the
    ``rewrite`` command drops. Each plan and each pass passes them as
    ``drop=`` to :meth:`~langgraph_events.EventStore.plan_rewrite` and
    :meth:`~langgraph_events.EventStore.rewrite_store`. Each class in
    ``drop`` must be in ``retired=`` of the graph, because ``drop`` deletes
    stored events. So a live class or a wrong class fails. The serde of
    the graph must also revive each class to that same class, the rule of
    ``plan_rewrite``. See :meth:`build`.
    """

    graph: Callable[[BaseCheckpointSaver[Any]], EventGraph | EventStore]
    baseline: Path
    store: Callable[[], AbstractContextManager[BaseCheckpointSaver[Any]]] | None = None
    threads: Callable[[BaseCheckpointSaver[Any]], Iterable[str]] | None = None
    drop: tuple[type[Event], ...] = ()

    def thread_ids(self, saver: BaseCheckpointSaver[Any]) -> tuple[str, ...]:
        """The id of every thread with a root checkpoint in *saver*, sorted.

        Raises:
            TargetError: when the target has no ``threads`` and the saver
                is not a ``PostgresSaver``, a ``SqliteSaver`` or a
                ``MemorySaver``, when the built-in listing of the saver
                fails, or when the store refuses the listing.
        """
        if self.threads is not None:
            return tuple(sorted(set(self.threads(saver))))
        if isinstance(saver, MemorySaver):
            return tuple(
                sorted(
                    thread_id
                    for thread_id, namespaces in saver.storage.items()
                    if namespaces.get("")
                )
            )
        # ``_postgres`` imports this module, so the import is local.
        from langgraph_events.serde.migrations import (  # noqa: PLC0415
            _postgres,
            _sqlite,
        )

        try:
            rows = _postgres.thread_ids(saver)
            if rows is None:
                rows = _sqlite.thread_ids(saver)
        except TargetError:
            raise
        except Exception as error:
            # The listing reads an internal method of the saver package,
            # which a release of that package can change.
            failure = f" ({type(error).__name__}: {error})"
            raise TargetError(_no_thread_listing(saver, failure)) from error
        if rows is not None:
            return tuple(sorted(rows))
        raise TargetError(_no_thread_listing(saver, ""))

    def open_store(self) -> AbstractContextManager[BaseCheckpointSaver[Any]]:
        """The context manager that ``store`` returns.

        Raises:
            TargetError: when the target has no ``store``, or when
                ``store`` returns an async context manager.
        """
        if self.store is None:
            raise TargetError(
                "The target has no store. Set store= on the MigrationTarget to "
                "a function that opens the checkpointer, for example "
                "lambda: PostgresSaver.from_conn_string(url)."
            )
        opened = self.store()
        if not hasattr(opened, "__enter__") and hasattr(opened, "__aenter__"):
            raise TargetError(
                "The store= function of the target returned an async context "
                "manager. The command needs a sync checkpointer. Return "
                "the sync saver of the same database, for example "
                "SqliteSaver.from_conn_string(path) for an AsyncSqliteSaver, or "
                "PostgresSaver.from_conn_string(url) for an AsyncPostgresSaver."
            )
        return opened

    def snapshot(self) -> Snapshot:
        """What the code holds, built once for every rule on an empty
        in-memory saver.

        Raises:
            TargetError: see :meth:`build`.
        """
        return self.build(MemorySaver())

    def build(self, saver: BaseCheckpointSaver[Any]) -> Snapshot:
        """The store of the graph on *saver*, its serde and its client
        migrations.

        When ``graph`` returns an :class:`~langgraph_events.EventStore`
        whose checkpointer holds LangGraph's default serde, the target sets
        ``topology.serde()`` on that checkpointer.

        Raises:
            TargetError: when ``graph`` cannot take a checkpointer, when the
                graph has no ``NamespaceAwareSerde``, when a client
                migration has no valid key, when ``drop`` names a class
                that ``retired=`` of the graph does not list, or when
                ``drop`` names a class that the serde of the graph does not
                revive.
        """
        try:
            inspect.signature(
                self.graph, annotation_format=annotationlib.Format.FORWARDREF
            ).bind(saver)
        except TypeError as error:
            raise TargetError(
                f"The graph factory of the target cannot take a checkpointer: "
                f"{error}. Write it as def build(checkpointer) -> EventGraph | "
                f"EventStore, and build it on that checkpointer."
            ) from error
        from langgraph_events._graph import _is_default_serde  # noqa: PLC0415
        from langgraph_events._store import EventStore as _Store  # noqa: PLC0415

        built = self.graph(saver)
        if isinstance(built, _Store) and _is_default_serde(
            getattr(built._checkpointer, "serde", None)
        ):
            built._checkpointer.serde = built.topology.serde()
        try:
            store = built if isinstance(built, _Store) else built.event_store
        except ValueError as error:
            raise TargetError(
                "MigrationTarget.graph returned a graph with no checkpointer. "
                "Build the graph on the checkpointer that the factory receives."
            ) from error
        try:
            serde = store._require_namespace_aware_serde("MigrationTarget.graph")
        except ValueError as error:
            raise TargetError(str(error)) from error
        try:
            migrations = serde.client_migrations()
        except ValueError as error:
            raise TargetError(
                f"A client migration has no valid key: {error}"
            ) from error
        self._check_drop(store, serde)
        return Snapshot(store, serde, migrations)

    def _check_drop(self, store: EventStore, serde: NamespaceAwareSerde) -> None:
        """Each entry of ``drop`` must be an ``Event`` class. Each class must
        be in ``retired=`` of the topology of *store*, and *serde* must
        revive it to that same class. The rules run in this order, so each
        wrong entry gets its own message.
        """
        retired = store.topology.retired_events
        for cls in self.drop:
            if not (isinstance(cls, type) and issubclass(cls, Event)):
                raise TargetError(
                    f"MigrationTarget(drop=...) takes Event classes, got {cls!r}. "
                    f"Pass the class whose stored instances must leave the log."
                )
            label = Identity(cls.__module__, cls.__qualname__).label
            if cls not in retired:
                raise TargetError(
                    f"MigrationTarget(drop=...) names {label}, which retired= of "
                    f"the graph does not list. drop deletes stored events, so it "
                    f"takes only a retired tombstone. List the class in retired=, "
                    f"or remove it from drop."
                )
            try:
                validate_drop(serde, (cls,), "MigrationTarget")
            except ValueError as error:
                raise TargetError(
                    f"MigrationTarget(drop=...) names {label}, which the serde of "
                    f"the graph does not revive to that class, so the rewrite "
                    f"cannot find its stored instances. Build the serde of the "
                    f"checkpointer with topology.serde(), which reads each class "
                    f"of retired=. Cause: {error}"
                ) from error


def list_thread_ids(saver: BaseCheckpointSaver[Any]) -> list[str]:
    """The id of every thread with a root checkpoint in *saver*, sorted,
    read through the public ``saver.list(None)``.

    Set ``threads=list_thread_ids`` on a :class:`MigrationTarget` whose
    saver the target cannot list. A checkpoint that names a class the
    serde cannot revive still lists its thread, so the plan can report it.

    WARNING: ``list(None)`` reads and decodes every checkpoint of the
    store, older checkpoints included. On a large store this costs time in
    proportion to the whole store, and memory when the saver loads all
    rows at once. For a large store, write a ``threads`` function that
    asks the store for each distinct thread id of a root checkpoint.
    """
    from langgraph_events.serde._jsonplus import (  # noqa: PLC0415
        NamespaceAwareSerde,
    )

    serde = getattr(saver, "serde", None)
    tolerant = (
        serde.tolerate_unresolved()
        if isinstance(serde, NamespaceAwareSerde)
        else contextlib.nullcontext()
    )
    with tolerant:
        ids = {
            tup.config["configurable"]["thread_id"]
            for tup in saver.list(None)
            if not tup.config["configurable"].get("checkpoint_ns")
        }
    return sorted(ids)


def _one_line(error: BaseException) -> str:
    """*error* and its type on one line."""
    return f"{type(error).__name__}: {' '.join(str(error).split())}"


def _no_thread_listing(saver: BaseCheckpointSaver[Any], failure: str) -> str:
    """The message of a target that cannot list the threads of *saver*.
    *failure* names the error of the built-in listing, or is empty."""
    return (
        f"The target cannot list the threads of a {type(saver).__name__}"
        f"{failure}. Set threads= on the MigrationTarget to a function that "
        f"takes the saver and returns the id of each thread. For a small "
        f"store, set threads=list_thread_ids. "
        f"It reads every checkpoint through saver.list(None), so its time "
        f"grows with the whole store."
    )


@dataclass(frozen=True)
class Snapshot:
    """The store of the graph, its serde and its client migrations.

    The event classes of the snapshot are the classes the serde reads and
    the classes the graph can store. A graph class outside the serde
    revives by import, so it is live too.
    """

    store: EventStore
    serde: NamespaceAwareSerde
    migrations: MigrationSet
    _live_shapes: dict[type, LiveShape] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def live_shape(self, value: type) -> LiveShape:
        """The shape that the code stores for the value class *value*.
        Each class is computed once per snapshot."""
        if value not in self._live_shapes:
            self._live_shapes[value] = LiveShape.of(value)
        return self._live_shapes[value]

    def value_shapes(self) -> dict[ValueIdentity, LiveShape]:
        """The live shape of each value class that the serde reaches."""
        return {
            identity: self.live_shape(cls)
            for identity, cls in self.serde._value_scope.classes.items()
        }

    def live_fields(self) -> dict[Identity, frozenset[str]]:
        """The init fields of every live event class of the snapshot."""
        fields = self.serde.live_fields()
        for cls in self._graph_classes():
            fields.setdefault(
                Identity(cls.__module__, cls.__qualname__), _init_fields(cls)
            )
        return fields

    def revivable_identities(self) -> frozenset[Identity]:
        """Every identity the serde revives, by a live class or a rename."""
        return self.serde.revivable_identities() | self.live_fields().keys()

    def migrations_out_of_scope(self) -> tuple[Identity, ...]:
        """Each graph class with a read-time migration that the serde does
        not read, so that the serde never collects the migration."""
        read = self.serde.live_fields().keys()
        return tuple(
            sorted(
                identity
                for cls in self._graph_classes()
                if _declares_migration(cls)
                and (identity := Identity(cls.__module__, cls.__qualname__)) not in read
            )
        )

    def _graph_classes(self) -> list[type]:
        return _serde_event_classes(*self.store.topology._serde_scope())
