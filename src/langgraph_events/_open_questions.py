"""The open questions of a thread: each pending interrupt, read as an ``Interrupted``.

A handler pauses only by returning an :class:`Interrupted`, so each question
of a thread is one. Stored data can still hold another value, and so can a
raw ``interrupt()`` call in a LangChain callback handler at the boundary
of a node. Each reader of
a pending interrupt takes it through :func:`read_questions`, which refuses
such a value.
"""

from typing import TYPE_CHECKING, NamedTuple

from langgraph_events._event import Interrupted

if TYPE_CHECKING:
    from collections.abc import Iterable

    from langgraph.types import Interrupt


class InterruptFrame(NamedTuple):
    """An interrupt that the run left pending.

    The async stream yields one frame for each pending interrupt, after the
    run ends, in checkpoint task order. Only the stream with
    ``include_llm_tokens`` or ``include_custom_events`` yields it. The other
    stream paths keep their item types, so a consumer of those paths gets no
    new item type.

    ``value`` is the :class:`Interrupted` event that the handler returned.
    With one pending interrupt, the frame holds the value of the run. With two
    or more, the stream reads the values from the checkpoint, and raises
    :class:`UnreadableInterruptError` for a value that does not read as an
    ``Interrupted``.

    ``interrupt_id`` is the LangGraph id of the interrupt. With LangGraph
    older than 1.2.20, LangGraph derives it from the paused handler step
    only. So a second interrupt of the same step gets the same id. From
    LangGraph 1.2.20, each interrupt of a step gets its own id.
    """

    value: Interrupted
    interrupt_id: str


class UnreadableInterruptError(ValueError):
    """A thread waits on an interrupt whose value does not read as an ``Interrupted``.

    Stored data gives such a value: a class that the serde of the
    checkpointer cannot rebuild, a migration that maps a stored
    ``Interrupted`` onto a class that is not one, or a pause that an older
    release stored for a raw ``langgraph.types.interrupt()`` call. In this
    release, a raw call in a LangChain callback handler at the boundary of a
    node also gives one.
    """

    def __init__(self, unreadable: list[Interrupt]) -> None:
        self.interrupts = unreadable
        """Each interrupt whose value is not an ``Interrupted``."""
        super().__init__(
            f"The thread waits on {len(unreadable)} interrupt(s) whose value does "
            "not read as an Interrupted, with the value type(s) "
            f"{[type(i.value).__name__ for i in unreadable]!r} and the id(s) "
            f"{[i.id for i in unreadable]!r}. The serde cannot rebuild the "
            "stored class, a migration maps it onto a class that is not an "
            "Interrupted, an older release stored a raw "
            "langgraph.types.interrupt() call, or a LangChain callback handler "
            "at the boundary of a node made one. For a class, make it importable "
            "again, or make the target of the migration an Interrupted. For a "
            "callback handler, remove the call. To drop the question, end the "
            "pause with graph.event_store.abandon(config). "
            "A resume by interrupt id answers a raw call only in some cases. See "
            "'A pending interrupt that is not an Interrupted' in "
            "docs/control-flow.md."
        )


def read_questions(interrupts: Iterable[Interrupt]) -> list[InterruptFrame]:
    """One frame for each of *interrupts*, in the same order.

    Raises:
        UnreadableInterruptError: The value of an interrupt is not an
            :class:`Interrupted`. It names each such interrupt.
    """
    pending = list(interrupts)
    unreadable = [i for i in pending if not isinstance(i.value, Interrupted)]
    if unreadable:
        raise UnreadableInterruptError(unreadable)
    return [InterruptFrame(value=i.value, interrupt_id=i.id) for i in pending]
