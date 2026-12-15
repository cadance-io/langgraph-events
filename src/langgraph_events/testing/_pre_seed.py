"""Write values into a stored thread, for a test."""

from typing import TYPE_CHECKING, Any

from langgraph_events._graph import (
    refuse_paused,
    require_checkpointer,
    stored_thread_config,
)
from langgraph_events._reducer import ScalarReducer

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

    On a thread that already ran, the merge of each reducer applies. A list
    ``Reducer`` adds the written value to the stored one. It does not replace
    it.

    Inside another LangChain run, a config with no ``thread_id`` writes the
    thread of that run. Inside a LangGraph node, the inherited config has a
    ``checkpoint_ns``, so the call is refused.

    Raises ``ValueError`` for ``events`` in *values*: events of a test go
    into ``TestThread.start(history=...)``. Raises it for a graph with no
    checkpointer, and for a name that is not a stored reducer. Raises it for
    ``None`` as the value of a ``ScalarReducer`` whose default is not
    ``None``, because the next run reads the default. Raises it when
    the config names no thread: no ``thread_id`` and no surrounding run, or a
    ``checkpoint_ns``. Raises it when the config names a ``checkpoint_id``.
    Raises it when LangGraph still has a step to run on the thread, as after a
    failed run. Raises ``ThreadPausedError`` when the thread has an open
    interrupt, before the check of a step to run.
    """
    thread = _thread(graph, config, values, "pre_seed")
    snapshot = graph.compiled.get_state(thread)
    _refuse_write(thread, snapshot, "pre_seed")
    graph.compiled.update_state(snapshot.config, dict(values), as_node="__seed__")


async def apre_seed(
    graph: EventGraph, config: RunnableConfig, values: dict[str, Any]
) -> None:
    """Async version of :func:`pre_seed`."""
    thread = _thread(graph, config, values, "apre_seed")
    snapshot = await graph.compiled.aget_state(thread)
    _refuse_write(thread, snapshot, "apre_seed")
    await graph.compiled.aupdate_state(
        snapshot.config, dict(values), as_node="__seed__"
    )


def _thread(
    graph: EventGraph,
    config: RunnableConfig,
    values: Mapping[str, Any],
    method: str,
) -> RunnableConfig:
    """The config of the stored thread that *method* writes *values* into.

    Raises ``ValueError`` for each call that :func:`pre_seed` refuses before
    it loads the thread.
    """
    if "events" in values:
        raise ValueError(
            f"{method}() writes only reducer values, and values holds events. "
            f"To start a test after events that already happened, pass them to "
            f"TestThread.start(graph, history=[...])."
        )
    require_checkpointer(graph, method)
    thread = stored_thread_config(graph, config)
    if thread is not None and thread["configurable"].get("checkpoint_id"):
        raise ValueError(
            f"{method}() writes only at the head of the thread, and the config "
            f"names a checkpoint_id. Drop checkpoint_id from the config: "
            f"{{'configurable': {{'thread_id': ...}}}}."
        )
    _refuse_values(graph, values, method)
    if thread is None:
        raise ValueError(
            f"{method}() found no thread to write in {config!r}. Pass a config "
            f"with a thread_id and no checkpoint_ns: "
            f"{{'configurable': {{'thread_id': ...}}}}."
        )
    return thread


def _refuse_values(graph: EventGraph, values: Mapping[str, Any], method: str) -> None:
    reducers = graph.topology.reducers
    valid = list(reducers)
    refused = sorted(set(values) - set(valid))
    if refused:
        message = f"{method}() cannot write {refused}. The valid names are {valid}."
        if set(refused) & graph.topology.derived.keys():
            message += (
                " The checkpoint does not store a Derived, so write its input reducers."
            )
        raise ValueError(message)
    for name, value in values.items():
        reducer = reducers[name]
        if (
            value is None
            and isinstance(reducer, ScalarReducer)
            and reducer.default is not None
        ):
            raise ValueError(
                f"{method}() cannot write None into the ScalarReducer {name!r}, "
                f"because its default is {reducer.default!r}. The next run reads "
                f"the default in place of None. Write a value that is not None."
            )


def _refuse_write(thread: RunnableConfig, snapshot: StateSnapshot, method: str) -> None:
    """Raise when *method* cannot write into the thread of *snapshot*."""
    refuse_paused(thread, snapshot)
    if snapshot.next:
        thread_id = thread["configurable"]["thread_id"]
        raise ValueError(
            f"{method}() cannot write into the thread {thread_id!r}, because "
            f"LangGraph still has a step to run on it: {snapshot.next!r}. A "
            f"failed run leaves such a step. Call graph.event_store.abandon("
            f"config, require_interrupt=False) first. The log then keeps the "
            f"events of the failed run."
        )
