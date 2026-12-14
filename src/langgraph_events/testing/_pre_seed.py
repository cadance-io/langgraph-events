"""Write values into a stored thread, for a test."""

from typing import TYPE_CHECKING, Any

from langgraph_events._causes import pad_causes
from langgraph_events._internal import make_seed_node

if TYPE_CHECKING:
    from collections.abc import Mapping

    from langchain_core.runnables import RunnableConfig
    from langgraph.types import StateSnapshot

    from langgraph_events._graph import EventGraph
    from langgraph_events._types import StateDict


def pre_seed(graph: EventGraph, config: RunnableConfig, values: dict[str, Any]) -> None:
    """Write *values* into the stored thread of *config*.

    ``values["events"]`` holds events that already happened. They join the
    log of a new thread with a ``None`` cause, and the reducers fold them. No
    handler runs for them, and the next run does not dispatch them. A reducer
    name writes its value with no event::

        pre_seed(graph, config, {"events": [OrderPlaced()], "totals": [40]})
        graph.invoke(StartEvent(), config=config)

    When *values* holds both ``events`` and a reducer name, the value of the
    reducer name is written, and the fold of that reducer is not.

    Inside another LangChain run, a config with no ``thread_id`` writes the
    thread of that run. Inside a LangGraph node, the inherited config has a
    ``checkpoint_ns``, so the call is refused.

    Raises ``ValueError`` for a graph with no checkpointer, and for a name
    that is neither ``events`` nor a stored reducer. Raises it when the config
    names no thread: no ``thread_id`` and no surrounding run, or a
    ``checkpoint_ns``. Raises it when the config names a ``checkpoint_id``.
    Raises it when LangGraph still has a step to run on the thread, as after a
    failed run. Raises it for ``events`` when the checkpointer holds a
    checkpoint of the thread. Raises ``ThreadPausedError`` when the thread has
    an open interrupt, before the check of a step to run and of ``events``.
    """
    _refuse_call(graph, config, values, "pre_seed")
    checked = graph.refuse_paused(config)
    snapshot = _writable(checked, config, values, "pre_seed")
    graph.compiled.update_state(
        snapshot.config, _update(graph, values), as_node="__seed__"
    )


async def apre_seed(
    graph: EventGraph, config: RunnableConfig, values: dict[str, Any]
) -> None:
    """Async version of :func:`pre_seed`."""
    _refuse_call(graph, config, values, "apre_seed")
    checked = await graph.arefuse_paused(config)
    snapshot = _writable(checked, config, values, "apre_seed")
    await graph.compiled.aupdate_state(
        snapshot.config, _update(graph, values), as_node="__seed__"
    )


def _refuse_call(
    graph: EventGraph,
    config: RunnableConfig,
    values: Mapping[str, Any],
    method: str,
) -> None:
    graph.require_checkpointer(method)
    thread = graph.stored_thread_config(config)
    if thread is not None and thread["configurable"].get("checkpoint_id"):
        raise ValueError(
            f"{method}() writes only at the head of the thread, and the config "
            f"names a checkpoint_id. Drop checkpoint_id from the config: "
            f"{{'configurable': {{'thread_id': ...}}}}."
        )
    valid = ["events", *graph.topology.reducers]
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
    snapshot: StateSnapshot | None,
    config: RunnableConfig,
    values: Mapping[str, Any],
    method: str,
) -> StateSnapshot:
    """*snapshot*, when *method* can write *values* into its thread."""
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
    if "events" in values:
        raise ValueError(
            f"{method}() writes events only into a new thread, and the "
            f"checkpointer holds a checkpoint of the thread {thread_id!r}. Pass "
            f"a new thread_id, or send the events through a run, so that the "
            f"handlers see them."
        )
    return snapshot


def _update(graph: EventGraph, values: Mapping[str, Any]) -> StateDict:
    """The channel update that writes *values* into its thread.

    The seed node folds the events of ``values["events"]`` into the reducers,
    with no handler run, and leaves no event to dispatch. The update sets
    ``_pending`` to an empty list, so that LangGraph schedules no step. Each
    event gets a ``None`` cause. A reducer name in *values* writes its value
    in place of the fold of that reducer. Without ``"events"``, the update is
    *values*.
    """
    if "events" not in values:
        return dict(values)
    events = list(values["events"])
    folded = make_seed_node(dict(graph.topology.reducers))({"events": events})
    return pad_causes({**folded, "_pending": [], **values, "events": events}, None)
