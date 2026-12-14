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

    The graph needs a checkpointer. Raises ``ValueError`` for the name of a
    ``Derived``, because the checkpoint does not store it. Raises
    ``ThreadPausedError`` when the thread has an open interrupt.
    """
    graph._require_checkpointer("pre_seed")
    _refuse_derived(graph, values)
    graph._refuse_paused(config)
    graph.compiled.update_state(config, pad_causes(values, None), as_node="__seed__")


async def apre_seed(
    graph: EventGraph, config: RunnableConfig, values: dict[str, Any]
) -> None:
    """Async version of :func:`pre_seed`."""
    graph._require_checkpointer("apre_seed")
    _refuse_derived(graph, values)
    await graph._arefuse_paused(config, None)
    await graph.compiled.aupdate_state(
        config, pad_causes(values, None), as_node="__seed__"
    )


def _refuse_derived(graph: EventGraph, values: Mapping[str, Any]) -> None:
    derived = sorted(set(values) & graph.topology.derived.keys())
    if derived:
        raise ValueError(
            f"pre_seed() got the Derived name(s) {derived}. The checkpoint "
            f"does not store a Derived value. Seed its input reducers instead."
        )
