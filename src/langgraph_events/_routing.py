"""The seed node, the router node and the dispatch edge of an EventGraph.

Each of them runs user code under a :class:`RawInterruptGuard`: the reducers
of the seed events, the ``pause_on=`` and ``stop_on=`` signals through their
latch, and the field values that an ``@on()`` field matcher compares.
"""

from collections.abc import Awaitable, Callable  # noqa: TC003
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from langchain_core.runnables import RunnableLambda

    from langgraph_events._handler import HandlerMeta
    from langgraph_events._reducer import BaseReducer

from langchain_core.runnables import (
    RunnableConfig,  # noqa: TC002 - LangChain reads the node signatures at run time
)
from langgraph.graph import END
from langgraph.types import Send  # noqa: TC002

from langgraph_events._causes import FRAMEWORK, NOT_RECORDED, pad_causes, resolve
from langgraph_events._event import (
    Event,
    Halted,
    HandlerAbandonedOnSignal,
    HandlerCutOnSignal,
    MaxRoundsExceeded,
    Resumed,
)
from langgraph_events._handler_call import RawInterruptGuard
from langgraph_events._pause import _pause_budget
from langgraph_events._reducer import FoldReducer
from langgraph_events._stop import STOPPED_HANDLERS, cancelled_on_signal, stop_is_set
from langgraph_events._types import StateDict  # noqa: TC001

# ---------------------------------------------------------------------------
# Node factories
# ---------------------------------------------------------------------------


def leaf_node(
    func: Callable[[StateDict], StateDict]
    | Callable[[StateDict, RunnableConfig], StateDict],
    afunc: Callable[[StateDict], Awaitable[StateDict]]
    | Callable[[StateDict, RunnableConfig], Awaitable[StateDict]],
    name: str,
) -> RunnableLambda:
    """Wrap a node whose source LangGraph need not read.

    LangGraph reads a node function's source to find nested graphs. No
    EventGraph node holds one, so the read is pure cost, paid again by every
    new EventGraph over the same handlers. A node that declares no
    dependencies skips it.
    """
    from langchain_core.runnables import RunnableLambda  # noqa: PLC0415

    class _LeafNode(RunnableLambda):
        @property
        def deps(self) -> list[Any]:
            return []

    return _LeafNode(func=func, afunc=afunc, name=name)


def make_seed_node(
    reducers: dict[str, BaseReducer] | None = None,
) -> Callable[[StateDict], StateDict]:
    """Create the seed node that initialises cursor and pending from input."""
    reds = reducers or {}

    def seed(state: StateDict) -> StateDict:
        prev_cursor = state.get("_cursor", 0)
        all_events = state["events"]
        # The router stores MaxRoundsExceeded at the cursor, and the seeds of
        # the next run follow it. The seed skips the halt only when its cause
        # states that the router wrote it. A seed or a handler writes another
        # cause. The halt of a thread saved before causes existed has no
        # recorded cause, and only the router leaves the cursor on an old event.
        at_cursor = all_events[prev_cursor : prev_cursor + 1]
        if at_cursor and isinstance(at_cursor[0], MaxRoundsExceeded):
            causes, _ = resolve(all_events, state.get("causes"))
            if causes[prev_cursor] in (FRAMEWORK, NOT_RECORDED):
                prev_cursor += 1
        new_events = all_events[prev_cursor:]

        result: dict[str, Any] = {
            "_cursor": len(all_events),
            "_pending": new_events,
            "_round": 0,
            "_run_paused_emitted": False,
            STOPPED_HANDLERS: None,
        }
        if reds:
            if prev_cursor == 0:
                for name, r in reds.items():
                    if isinstance(r, FoldReducer):
                        # The channel starts at ``default_factory()``, or at a
                        # pre-seeded state, and the merge folds into it. The
                        # write is unconditional, so the checkpoint stores the
                        # initial state on the first run.
                        result[name] = r.collect(new_events)
                        continue
                    existing = state.get(name)
                    # Channel defaults: [] for a list channel, None for a
                    # scalar channel. Anything else means pre-seeded via
                    # update_state / pre_seed().
                    if existing is not None and existing != []:
                        # Channel already has data — only apply seed
                        # contributions so the channel reducer merges
                        # them with the existing value.
                        collected = r.collect(new_events)
                        if r.has_contributions(collected):
                            result[name] = collected
                    else:
                        # True first run — initialize from default +
                        # seed events.
                        result[name] = r.seed(new_events)
            elif new_events:
                # Subsequent run (checkpointer) — only process new events
                for name, r in reds.items():
                    collected = r.collect(new_events)
                    if r.has_contributions(collected):
                        result[name] = collected
        return result

    return seed


def make_seed_leaf(reducers: dict[str, BaseReducer]) -> RunnableLambda:
    """The seed node of a graph. Its reducers run under a :class:`RawInterruptGuard`."""
    seed_node = make_seed_node(reducers=reducers)

    def seed(state: StateDict, config: RunnableConfig) -> StateDict:
        guard = RawInterruptGuard.of_library("The fn= of a reducer of the seed events")
        with guard.scope(config):
            return seed_node(state)

    async def aseed(state: StateDict, config: RunnableConfig) -> StateDict:
        return seed(state, config)

    return leaf_node(seed, aseed, "__seed__")


def make_router_node(
    max_rounds: int,
) -> Callable[[StateDict, RunnableConfig], StateDict]:
    """Create the router node that collects new events and advances the cursor."""

    def router(state: StateDict, config: RunnableConfig) -> StateDict:
        events = state["events"]
        new_events = events[state["_cursor"] :]
        has_resume = any(isinstance(e, Resumed) for e in new_events)
        current_round = 1 if has_resume else state.get("_round", 0) + 1

        stopped = state.get(STOPPED_HANDLERS) or []
        cancelled = (
            cancelled_on_signal(stopped, new_events) if stop_is_set(config) else None
        )

        def route(
            pending: list[Event], cursor: int, stored: Event | None = None
        ) -> StateDict:
            update: StateDict = {
                "_cursor": cursor,
                "_pending": pending,
                "_round": current_round,
                STOPPED_HANDLERS: None,
            }
            if stored is not None:
                update["events"] = [stored]
            return pad_causes(update, FRAMEWORK)

        # A new run on the same thread reads its new events from the cursor.
        # The cursor moves past a stop or a pause. It stays on
        # MaxRoundsExceeded, and the seed of the next run skips that halt.
        end = len(events)
        if cancelled is not None:
            return route([cancelled], end + 1, cancelled)
        if current_round > max_rounds:
            halted = MaxRoundsExceeded(rounds=max_rounds)
            return route([halted], end, halted)
        # The resume round always dispatches, like the seed round. A pause
        # here would store the resume value and never dispatch it.
        paused = None if has_resume else _pause_budget(config).pause_now()
        if paused is not None:
            if state.get("_run_paused_emitted"):
                # Late fan-ins past the pause drain without
                # re-emitting; in-flight events persist via
                # operator.add. See #88.
                return route([], end)
            return {**route([paused], end + 1, paused), "_run_paused_emitted": True}
        return route(new_events, end)

    return router


_RECORDS_ONLY = (HandlerAbandonedOnSignal, HandlerCutOnSignal)


def router_dispatches(event: Event) -> bool:
    """Whether a router round can give *event* to a handler.

    A ``Halted`` sends the round to END. A ``HandlerAbandonedOnSignal`` and a
    ``HandlerCutOnSignal`` stay in the log only. Only the seed round gives
    these two to a handler.
    """
    return not isinstance(event, (Halted, *_RECORDS_ONLY))


def dispatchable(state: StateDict) -> list[tuple[int, Event]]:
    """The pending events that a handler can take, each with its log index.

    The pending events sit at [_cursor - len(_pending), _cursor) in events on
    every path that dispatches a handler: the seed, the router and RunPaused.
    MaxRoundsExceeded leaves _cursor on the halted event, and the seed of the
    next run skips it. Dispatch sends a Halted event to END, so no handler
    reads it.

    A router round never dispatches a ``HandlerAbandonedOnSignal``. Its run
    pauses over it. When a sibling handler interrupts in the same superstep,
    the run ends before the router reads the signal, and the resume round
    must skip the give-up too. The seed round dispatches every seed.
    """
    pending = state.get("_pending", [])
    base = state["_cursor"] - len(pending)
    routed = state.get("_round", 0) > 0
    return [
        (base + k, e)
        for k, e in enumerate(pending)
        if not routed or router_dispatches(e)
    ]


_FIELD_MATCH = "The comparison of an event field with an @on() field matcher"


def make_dispatch(
    handler_metas: list[HandlerMeta],
) -> Callable[[StateDict], list[str | Send] | str]:
    """Create the dispatch conditional edge function.

    Uses isinstance to match pending event types to handler subscriptions.
    ``handler.event_types`` is a tuple so ``isinstance(e, meta.event_types)``
    matches any subscribed type.
    Returns handler node names (list for parallel) or END.
    """

    def dispatch(state: StateDict) -> list[str | Send] | str:
        pending = state.get("_pending", [])
        if not pending:
            return END

        # Check for Halted
        if any(isinstance(e, Halted) for e in pending):
            return END

        # Find handlers whose event_types match any pending event. Route by
        # ``node_name`` (the registered graph node), which for inline command
        # handlers is the command qualname rather than the method name.
        matched: list[str] = []
        seen: set[str] = set()
        events = [e for _, e in dispatchable(state)]
        with RawInterruptGuard.of_library(_FIELD_MATCH).refusing():
            for meta in handler_metas:
                if meta.node_name not in seen and any(meta.matches(e) for e in events):
                    seen.add(meta.node_name)
                    matched.append(meta.node_name)

        if not matched:
            return END

        return matched if len(matched) > 1 else matched[0]  # type: ignore[return-value]

    return dispatch
