"""The call of user code from a graph node, and the refusal of a raw pause in it."""

import asyncio
import dataclasses
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, NoReturn, cast

from langchain_core.runnables.config import var_child_runnable_config
from langgraph._internal._constants import CONFIG_KEY_SCRATCHPAD
from langgraph.errors import GraphInterrupt
from langgraph.types import interrupt

if TYPE_CHECKING:
    from collections.abc import Coroutine, Iterator

    from langchain_core.runnables import RunnableConfig

    from langgraph_events._event import Event
    from langgraph_events._handler import HandlerMeta
    from langgraph_events._types import HandlerReturn


class RawInterruptError(TypeError):
    """User code that the library runs called a raw ``langgraph.types.interrupt()``.

    In a handler step, the call can be in the handler body, an invariant,
    the ``fn=`` of a reducer, a ``Derived``, a service factory or a LangChain
    callback handler, or in a function, a tool or a graph that one of them
    runs in the ``EventGraph`` thread. A callback handler fires in the step
    when it reports a run in the step, such as ``on_tool_start()`` of a tool
    that the handler runs. Outside a handler step, the call can be in the
    ``fn=`` of a reducer of the seed events, in the ``is_set()`` of a
    ``pause_on=`` or ``stop_on=`` signal, or in a field value that an
    ``@on()`` field matcher compares. The call raises this error where it is
    made. It takes no answer, and the thread opens no question. When a
    LangChain callback handler keeps the default ``raise_error = False``,
    LangChain logs this error, and the run goes on with no pause. A
    ``GraphInterrupt`` that user code raises itself, such as the deprecated
    ``NodeInterrupt``, gets this error too.

    Two places get no such error. A callback handler at the boundary of a
    node, such as ``on_chain_start()`` of the handler node, runs outside the
    handler step, and its call can store a raw pause. The ``fold=`` of a
    ``FoldReducer`` and the ``reducer=`` merge of a reducer run in the channel
    update of LangGraph, outside each node. Their call raises the
    ``RuntimeError`` of LangGraph, and stores no pause. LangGraph stores the
    pending writes of the failed step. Each later run, ``get_state()`` and
    ``event_store.abandon(config)`` on the thread then raise the same error.
    To recover, remove the call. Then read ``get_state(config)``, and call
    ``event_store.abandon(config, require_interrupt=False)`` before the next
    event.
    """

    def __init__(self, caller: str, call: str, next_step: str) -> None:
        super().__init__(
            f"{caller} {call}. The library refuses a raw pause, because only an "
            f"Interrupted puts a question and its answer into the event log. "
            f"{next_step}"
        )


_IN_A_HANDLER = (
    "The call can be in the handler body, an invariant, the fn= of a reducer, a "
    "Derived, a service factory or a LangChain callback handler, or in a "
    "function, a tool or a graph that one of them runs in the EventGraph thread. "
    "Remove the call. To ask a question, return an Interrupted subclass from "
    "the handler instead. Its answer comes back as an event."
)
_IN_THE_LIBRARY = (
    "Remove the call. To ask a question, return an Interrupted subclass from a "
    "handler. Its answer comes back as an event."
)


class RawInterruptGuard:
    """The one owner of the refusal of a raw pause in user code.

    ``langgraph.types.interrupt()`` reads the pause state of the step from
    the config of the running node. In :meth:`scope` and :meth:`refusing`,
    user code reads a copy of that config. In the copy, each read of the
    pause state raises :class:`RawInterruptError`. So a raw call takes no
    answer and moves no counter of LangGraph. :meth:`pause` asks the question
    of the library with the real state.
    """

    def __init__(self, caller: str, next_step: str) -> None:
        self._caller = caller
        self._next_step = next_step
        self._real: RunnableConfig | None = None
        self._own: GraphInterrupt | None = None

    @classmethod
    def of_handler(cls, name: str) -> RawInterruptGuard:
        """The guard of the step of handler *name*."""
        return cls(f"Handler {name!r}", _IN_A_HANDLER)

    @classmethod
    def of_library(cls, caller: str) -> RawInterruptGuard:
        """The guard of user code that a library node or edge runs."""
        return cls(caller, _IN_THE_LIBRARY)

    def _refuse(self, *_: object) -> NoReturn:
        raise RawInterruptError(
            self._caller, "called langgraph.types.interrupt()", self._next_step
        )

    def _guarded(self, config: RunnableConfig) -> RunnableConfig:
        """A copy of *config* whose pause state refuses each raw call."""
        configurable = config["configurable"]
        refusing = dataclasses.replace(
            configurable[CONFIG_KEY_SCRATCHPAD],
            interrupt_counter=self._refuse,
            get_null_resume=self._refuse,
        )
        return {
            **config,
            "configurable": {**configurable, CONFIG_KEY_SCRATCHPAD: refusing},
        }

    @contextmanager
    def scope(self, config: RunnableConfig) -> Iterator[RunnableConfig]:
        """Run the body of a node with a guarded config.

        *config* is the config that the node receives. The scope yields its
        guarded copy, for the user code that reads the config.

        Raises:
            RawInterruptError: User code raised a ``GraphInterrupt`` itself.
        """
        real = var_child_runnable_config.get()
        if real is None:
            raise RuntimeError(
                f"{self._caller} ran outside a LangGraph node. This is a framework bug."
            )
        self._real = real
        with self._refusing(real):
            yield self._guarded(config)

    @contextmanager
    def refusing(self) -> Iterator[None]:
        """Run a block of user code that does not read the config.

        Outside a LangGraph step, the block runs as it is. A call outside a
        node, and a branch that ``update_state()`` runs, have no pause state.
        There, ``interrupt()`` raises an error of LangGraph, so it cannot pause.

        Raises:
            RawInterruptError: User code raised a ``GraphInterrupt`` itself.
        """
        real = var_child_runnable_config.get()
        if real is None or CONFIG_KEY_SCRATCHPAD not in real.get("configurable", {}):
            yield
            return
        with self._refusing(real):
            yield

    @contextmanager
    def _refusing(self, real: RunnableConfig) -> Iterator[None]:
        token = var_child_runnable_config.set(self._guarded(real))
        try:
            yield
        except GraphInterrupt as exc:
            if exc is self._own:
                raise
            raise RawInterruptError(
                self._caller, f"raised {type(exc).__name__}", self._next_step
            ) from None
        finally:
            var_child_runnable_config.reset(token)

    def pause(self, question: Event) -> object:
        """Ask *question* with the real pause state, and return its answer."""
        token = var_child_runnable_config.set(self._real)
        try:
            return interrupt(question)
        except GraphInterrupt as exc:
            self._own = exc
            raise
        finally:
            var_child_runnable_config.reset(token)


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
