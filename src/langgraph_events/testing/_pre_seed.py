"""Write values into a stored thread, for a test."""

from typing import TYPE_CHECKING, Any

from langgraph_events._internal import pre_seed_update

if TYPE_CHECKING:
    from collections.abc import Mapping

    from langchain_core.runnables import RunnableConfig

    from langgraph_events._graph import EventGraph


def pre_seed(graph: EventGraph, config: RunnableConfig, values: dict[str, Any]) -> None:
    """Write *values* into the stored thread of *config*.

    ``values["events"]`` holds events that already happened. They join the
    log with a ``None`` cause, and the reducers fold them. No handler runs for
    them, and the next run does not dispatch them. A reducer name writes its
    value with no event::

        pre_seed(graph, config, {"events": [OrderPlaced()], "totals": [40]})
        graph.invoke(StartEvent(), config=config)

    When *values* holds both ``events`` and a reducer name, the value of the
    reducer name is written, and the fold of that reducer is not.

    Raises ``ValueError`` for a graph with no checkpointer, for a config with
    no ``thread_id``, for a name that is neither ``events`` nor a stored
    reducer, and for ``events`` on a thread that ``MaxRoundsExceeded`` halted.
    Raises ``ThreadPausedError`` when the thread has an open interrupt.
    """
    _refuse_call(graph, config, values, "pre_seed")
    snapshot = graph.refuse_paused(config) or graph.compiled.get_state(config)
    stored = snapshot.values
    update = pre_seed_update(dict(graph.topology.reducers), stored, values)
    graph.compiled.update_state(config, update, as_node="__seed__")


async def apre_seed(
    graph: EventGraph, config: RunnableConfig, values: dict[str, Any]
) -> None:
    """Async version of :func:`pre_seed`."""
    _refuse_call(graph, config, values, "apre_seed")
    snapshot = await graph.arefuse_paused(config) or (
        await graph.compiled.aget_state(config)
    )
    stored = snapshot.values
    update = pre_seed_update(dict(graph.topology.reducers), stored, values)
    await graph.compiled.aupdate_state(config, update, as_node="__seed__")


def _refuse_call(
    graph: EventGraph, config: RunnableConfig, values: Mapping[str, Any], method: str
) -> None:
    graph.require_checkpointer(method)
    if not (config.get("configurable") or {}).get("thread_id"):
        raise ValueError(
            f"{method}() needs a config with a thread_id, got {config!r}. Pass "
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
