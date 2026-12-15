"""Write values into a stored thread, for a test."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping

    from langchain_core.runnables import RunnableConfig
    from langgraph.types import StateSnapshot

    from langgraph_events._graph import EventGraph


def pre_seed(graph: EventGraph, config: RunnableConfig, values: dict[str, Any]) -> None:
    """Write the reducer values of *values* into the stored thread of *config*.

    Each name of *values* is a stored reducer. Its value goes into the thread
    with no event::

        pre_seed(graph, config, {"totals": [40]})
        graph.invoke(StartEvent(), config=config)

    Inside another LangChain run, a config with no ``thread_id`` writes the
    thread of that run. Inside a LangGraph node, the inherited config has a
    ``checkpoint_ns``, so the call is refused.

    Raises ``ValueError`` for ``events`` in *values*: events of a test go
    into ``TestThread.start(history=...)``. Raises it for a graph with no
    checkpointer, and for a name that is not a stored reducer. Raises it when
    the config names no thread: no ``thread_id`` and no surrounding run, or a
    ``checkpoint_ns``. Raises it when the config names a ``checkpoint_id``.
    Raises it when LangGraph still has a step to run on the thread, as after a
    failed run. Raises ``ThreadPausedError`` when the thread has an open
    interrupt, before the check of a step to run.
    """
    _refuse_call(graph, config, values, "pre_seed")
    checked = graph.refuse_paused(config)
    snapshot = _writable(checked, config, "pre_seed")
    graph.compiled.update_state(snapshot.config, dict(values), as_node="__seed__")


async def apre_seed(
    graph: EventGraph, config: RunnableConfig, values: dict[str, Any]
) -> None:
    """Async version of :func:`pre_seed`."""
    _refuse_call(graph, config, values, "apre_seed")
    checked = await graph.arefuse_paused(config)
    snapshot = _writable(checked, config, "apre_seed")
    await graph.compiled.aupdate_state(
        snapshot.config, dict(values), as_node="__seed__"
    )


def _refuse_call(
    graph: EventGraph,
    config: RunnableConfig,
    values: Mapping[str, Any],
    method: str,
) -> None:
    if "events" in values:
        raise ValueError(
            f"{method}() writes only reducer values, and values holds events. "
            f"To start a test after events that already happened, pass them to "
            f"TestThread.start(graph, history=[...])."
        )
    graph.require_checkpointer(method)
    thread = graph.stored_thread_config(config)
    if thread is not None and thread["configurable"].get("checkpoint_id"):
        raise ValueError(
            f"{method}() writes only at the head of the thread, and the config "
            f"names a checkpoint_id. Drop checkpoint_id from the config: "
            f"{{'configurable': {{'thread_id': ...}}}}."
        )
    valid = list(graph.topology.reducers)
    refused = sorted(set(values) - set(valid))
    if not refused:
        return
    message = f"{method}() cannot write {refused}. The valid names are {valid}."
    if set(refused) & graph.topology.derived.keys():
        message += (
            " The checkpoint does not store a Derived, so write its input reducers."
        )
    raise ValueError(message)


def _writable(
    snapshot: StateSnapshot | None, config: RunnableConfig, method: str
) -> StateSnapshot:
    """*snapshot*, when *method* can write into its thread."""
    if snapshot is None:
        raise ValueError(
            f"{method}() found no thread to write in {config!r}. Pass a config "
            f"with a thread_id and no checkpoint_ns: "
            f"{{'configurable': {{'thread_id': ...}}}}."
        )
    if snapshot.created_at is None:
        return snapshot
    thread_id = snapshot.config["configurable"]["thread_id"]
    if snapshot.next:
        raise ValueError(
            f"{method}() cannot write into the thread {thread_id!r}, because "
            f"LangGraph still has a step to run on it: {snapshot.next!r}. A "
            f"failed run leaves such a step. Call graph.event_store.abandon("
            f"config, require_interrupt=False) first. The log then keeps the "
            f"events of the failed run."
        )
    return snapshot
