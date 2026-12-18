"""The call of a user handler from a handler node, and the refusal of a raw pause."""

import asyncio
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Coroutine

    from langgraph.errors import GraphInterrupt

    from langgraph_events._event import Event
    from langgraph_events._handler import HandlerMeta
    from langgraph_events._types import HandlerReturn


class RawInterruptError(TypeError):
    """A handler paused with a raw ``langgraph.types.interrupt()`` call.

    The call can be in the handler body, in a function that it calls, or in a
    tool or a LangGraph graph that it runs. The handler node raises this error
    before LangGraph stores the pause. So the step fails, and the thread opens
    no question.
    """

    def __init__(self, handler: str, exc: GraphInterrupt) -> None:
        values = [i.value for i in exc.args[0]] if exc.args else []
        super().__init__(
            f"Handler {handler!r} paused with a raw langgraph.types.interrupt() "
            f"call, with the value(s) {values!r}. The call can be in a function, "
            "a tool or a graph that the handler runs. The library refuses it, "
            "because its answer goes back to the call and not into the event "
            "log. Return an Interrupted subclass from the handler instead. Its "
            "answer comes back as an event."
        )


def check_sync_invocation_of_async(meta: HandlerMeta) -> None:
    """Raise if an async handler is invoked from within a running event loop.

    This check is framework-level (not a domain error) and must run *outside*
    the ``try/except meta.raises`` boundary, otherwise a user who declares
    ``raises=RuntimeError`` would silently swallow the diagnostic.
    """
    if not meta.is_async:
        return
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    raise RuntimeError(
        f"Handler {meta.name!r} is async but invoke() was called "
        "from within a running event loop (e.g. Jupyter, FastAPI). "
        "Use ainvoke() instead."
    )


def invoke_sync_path(
    meta: HandlerMeta, event: Event, call_inject: dict[str, Any]
) -> HandlerReturn:
    """Invoke a handler from the sync dispatch path.

    The async-in-loop precondition is checked by
    :func:`check_sync_invocation_of_async` at the top of the handler node.
    """
    if meta.is_async:
        coro = cast(
            "Coroutine[Any, Any, HandlerReturn]",
            meta.fn(event, **call_inject),
        )
        return asyncio.run(coro)
    return meta.fn(event, **call_inject)


async def invoke_async_path(
    meta: HandlerMeta, event: Event, call_inject: dict[str, Any]
) -> HandlerReturn:
    """Invoke a handler from the async dispatch path."""
    if meta.is_async:
        coro = cast(
            "Coroutine[Any, Any, HandlerReturn]",
            meta.fn(event, **call_inject),
        )
        return await coro
    return meta.fn(event, **call_inject)
