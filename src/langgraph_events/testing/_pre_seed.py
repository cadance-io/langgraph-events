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

    A config with no ``thread_id``, inside another LangChain run, writes the
    thread of that run.

    Raises ``ValueError`` for a graph with no checkpointer, and for a name
    that is neither ``events`` nor a stored reducer. Raises it when the config
    names no thread: no ``thread_id`` and no surrounding run, or a
    ``checkpoint_ns``. Raises it for ``events`` on a thread that holds events
    that no run dispatched, after a ``MaxRoundsExceeded`` halt or a failed
    run. After a halt, write the events into a new thread. After a failed
    run, call ``graph.event_store.abandon(config, require_interrupt=False)``
    first. Raises ``ThreadPausedError`` when the thread has an open interrupt.
    """
    _refuse_call(graph, values, "pre_seed")
    snapshot = graph.refuse_paused(config)
    if snapshot is None:
        raise _no_thread("pre_seed", config)
    reducers = dict(graph.topology.reducers)
    update = pre_seed_update(reducers, snapshot.values, values, "pre_seed")
    graph.compiled.update_state(snapshot.config, update, as_node="__seed__")


async def apre_seed(
    graph: EventGraph, config: RunnableConfig, values: dict[str, Any]
) -> None:
    """Async version of :func:`pre_seed`."""
    _refuse_call(graph, values, "apre_seed")
    snapshot = await graph.arefuse_paused(config)
    if snapshot is None:
        raise _no_thread("apre_seed", config)
    reducers = dict(graph.topology.reducers)
    update = pre_seed_update(reducers, snapshot.values, values, "apre_seed")
    await graph.compiled.aupdate_state(snapshot.config, update, as_node="__seed__")


def _refuse_call(graph: EventGraph, values: Mapping[str, Any], method: str) -> None:
    graph.require_checkpointer(method)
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


def _no_thread(method: str, config: RunnableConfig) -> ValueError:
    return ValueError(
        f"{method}() found no thread to write in {config!r}. Pass a config with "
        f"a thread_id and no checkpoint_ns: {{'configurable': {{'thread_id': ...}}}}."
    )
