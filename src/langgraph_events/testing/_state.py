"""What a test reads from a thread, and the channels that hold it."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from langgraph._internal._typing import MISSING

from langgraph_events._causes import pad_causes
from langgraph_events._event import Interrupted
from langgraph_events._internal import make_seed_node

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from langgraph.channels.base import BaseChannel

    from langgraph_events._event import Event
    from langgraph_events._graph import EventGraph
    from langgraph_events._types import StateDict


@dataclass(frozen=True)
class ThreadState:
    """The channel values of a thread, and the payload of each open interrupt."""

    values: Mapping[str, Any]
    questions: Sequence[object] = ()

    @property
    def open_question(self) -> Interrupted | None:
        if not self.questions:
            return None
        if len(self.questions) > 1:
            raise NotImplementedError(
                f"{len(self.questions)} questions are open: {list(self.questions)!r}. "
                f"A TestThread supports one open question. Build the graph with one "
                f"of the handlers that ask, or run EventGraph.resume() with a "
                f"mapping of interrupt ids to answers."
            )
        (question,) = self.questions
        if not isinstance(question, Interrupted):
            raise NotImplementedError(
                f"A handler called langgraph.types.interrupt() with {question!r}. A "
                f"TestThread supports only an Interrupted event as a question. "
                f"Return an Interrupted from the handler, or run "
                f"EventGraph.resume()."
            )
        return question

    def refuse_send(self, event: Event) -> None:
        """Raise ``RuntimeError`` for a sent *event* while a question is open."""
        if self.open_question is not None:
            raise RuntimeError(
                f"send() got {event!r}, but a question is open: "
                f"{self.open_question!r}. Call answer() first."
            )


def history_update(graph: EventGraph, history: Sequence[Event]) -> StateDict:
    """The channel update after which *history* has happened.

    It is the update of the seed node for *history*, with no event left to
    dispatch.
    """
    events = list(history)
    seeded = make_seed_node(dict(graph.topology.reducers))({"events": events})
    return pad_causes({**seeded, "events": events, "_pending": []}, None)


class Channels:
    """The state channels of one thread."""

    def __init__(self, channels: Mapping[str, BaseChannel]) -> None:
        self._channels = channels

    @classmethod
    def new(cls, graph: EventGraph, values: StateDict) -> Channels:
        """The channels that each node of *graph* reads. A channel with no value
        in *values* is empty."""
        channels = graph.topology.channels
        return cls(
            {n: c.from_checkpoint(values.get(n, MISSING)) for n, c in channels.items()}
        )

    def values(self) -> StateDict:
        return {n: c.get() for n, c in self._channels.items() if c.is_available()}

    def write(self, *updates: StateDict) -> None:
        for name, channel in self._channels.items():
            channel.update([u[name] for u in updates if name in u])

    def copy(self) -> Channels:
        return Channels({name: c.copy() for name, c in self._channels.items()})
