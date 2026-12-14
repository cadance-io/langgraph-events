"""Write channel values into a stored thread."""

from typing import TYPE_CHECKING, Any

from langgraph_events._causes import pad_causes

if TYPE_CHECKING:
    from collections.abc import Mapping

    from langchain_core.runnables import RunnableConfig

    from langgraph_events._graph import EventGraph


def pre_seed(graph: EventGraph, config: RunnableConfig, values: dict[str, Any]) -> None:
    """Write *values* into the reducer channels of the thread of *config*.

    Use it for a state that no event of the graph gives::

        pre_seed(graph, config, {"my_reducer": value})
        graph.invoke(StartEvent(), config=config)

    Each event in ``values["events"]`` gets a ``None`` cause.

    The graph needs a checkpointer. Raises ``ValueError`` for a name that is
    neither ``events`` nor a stored reducer, so for a ``Derived`` too. Raises
    ``ThreadPausedError`` when the thread has an open interrupt.
    """
    graph.require_checkpointer("pre_seed")
    _refuse_names(graph, values, "pre_seed")
    graph.refuse_paused(config)
    graph.compiled.update_state(config, pad_causes(values, None), as_node="__seed__")


async def apre_seed(
    graph: EventGraph, config: RunnableConfig, values: dict[str, Any]
) -> None:
    """Async version of :func:`pre_seed`."""
    graph.require_checkpointer("apre_seed")
    _refuse_names(graph, values, "apre_seed")
    await graph.arefuse_paused(config, None)
    await graph.compiled.aupdate_state(
        config, pad_causes(values, None), as_node="__seed__"
    )


def _refuse_names(graph: EventGraph, values: Mapping[str, Any], method: str) -> None:
    valid = ["events", *graph.topology.reducers]
    refused = sorted(set(values) - set(valid))
    if refused:
        raise ValueError(
            f"{method}() cannot write {refused}. The valid names are {valid}. The "
            f"checkpoint does not store a Derived, so write its input reducers."
        )
