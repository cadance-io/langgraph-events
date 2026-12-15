"""EventGraph — the main entry point for building event-driven graphs."""

import dataclasses
import functools
import inspect
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast

from langchain_core.runnables import ensure_config
from langchain_core.runnables.config import merge_configs
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.pregel import Pregel

from langgraph_events._causes import pad_causes
from langgraph_events._custom_event import STATE_SNAPSHOT_EVENT_NAME
from langgraph_events._event import (
    Abandoned,
    Event,
    Interrupted,
    Namespace,
    SeededAnswer,
    Unresumable,
)
from langgraph_events._event_log import EventLog
from langgraph_events._reducer_registry import ReducerSelection, StreamState
from langgraph_events._rewrite import (
    _INTERRUPT_CHANNEL,
)
from langgraph_events._run_signals import _RunSignals
from langgraph_events._services import Services
from langgraph_events._stop import ResumeValue, resume_command
from langgraph_events._store import EventStore
from langgraph_events._topology import EventTopology, namespace_handlers
from langgraph_events._warn import warn_user

if TYPE_CHECKING:
    from collections.abc import (
        AsyncIterator,
        Callable,
        Iterator,
        Sequence,
    )

    from langchain_core.runnables import RunnableConfig
    from langgraph.graph.state import CompiledStateGraph
    from langgraph.store.base import BaseStore
    from langgraph.types import Checkpointer, Interrupt, StateSnapshot
    from langgraph.types import Command as LGCommand

    from langgraph_events._causes import CauseEntry
    from langgraph_events._namespace import NamespaceModel
    from langgraph_events._reducer import BaseReducer, Derived
    from langgraph_events._reflection import Reflection
    from langgraph_events._types import PauseSignal

    _GraphInput = dict[str, Any] | LGCommand


class UnresumableError(RuntimeError):
    """Raised by ``resume()`` when the thread is not awaiting input.

    Default behavior of ``EventGraph(on_unresumable="raise")``: the paused
    handler was renamed/removed, the thread already completed, or it was
    resumed twice — in every case the resume would have been a silent no-op.
    Declare ``@on(previously=...)`` to recover a renamed handler, or set
    ``on_unresumable="halt"``/``"warn"`` to handle it non-fatally.
    """


class ThreadPausedError(RuntimeError):
    """A new event or a ``pre_seed()`` came to a thread with an open interrupt.

    The call would drop the open question, and the events of each handler that
    finished in the paused round. It is refused before it writes anything.
    """

    def __init__(self, thread_id: object, interrupts: list[Interrupt]) -> None:
        questions = ", ".join(
            f"{type(i.value).__qualname__} (id {i.id!r})" for i in interrupts
        )
        super().__init__(
            f"Thread {thread_id!r} is paused on: {questions}. This call would "
            "drop each open interrupt. Go on with resume({id: answer}), or end "
            "the pause without an answer with graph.event_store.abandon(config). "
            "Then make the call again."
        )


class GraphState(NamedTuple):
    """Event-focused snapshot of a checkpointed thread.

    ``interrupted`` is the question that the thread waits on. When two or more
    questions are open, it is the first in checkpoint task order.
    ``compiled.get_state(config).interrupts`` holds each one with its id. It is
    ``None`` on a paused thread when each open interrupt holds a value that is
    not an :class:`Interrupted`, for example after
    ``langgraph.types.interrupt("text")``.

    It can be an answered question in three cases. LangGraph older than 1.2.13
    reports each question of a step until the step completes. With a
    ``checkpoint_id`` in the config, LangGraph reports each question of that
    checkpoint, also after its answer. A resume can fail after LangGraph stored
    the answer. A later ``resume()`` then applies the stored answer and ignores
    its own value, a :class:`Dismissed` too.
    """

    events: EventLog
    is_interrupted: bool
    interrupted: Interrupted | None


class StreamFrame(NamedTuple):
    """A yielded frame from ``stream_events()`` when ``include_reducers`` is enabled.

    Contains the event and a snapshot of all requested reducer values at
    the point the event was produced.
    """

    event: Event
    reducers: dict[str, list[Any]]
    changed_reducers: frozenset[str] | None = None


class LLMToken(NamedTuple):
    """A text delta from an LLM invocation during handler execution."""

    run_id: str
    content: str


class LLMStreamEnd(NamedTuple):
    """Signals an LLM stream completed."""

    run_id: str
    message_id: str | None  # LangChain AIMessage.id for dedup


class LLMToolCallChunk(NamedTuple):
    """A tool-call chunk from an LLM stream.

    First chunk for a given ``call_index`` carries ``tool_call_id`` and
    ``name``; subsequent chunks may have those as empty strings and only
    carry ``args_delta`` (a partial JSON string). ``call_index`` is
    LangChain's ``tool_call_chunks[i].index`` — it groups chunks that
    belong to the same call when the LLM emits multiple in parallel.
    """

    run_id: str
    call_index: int
    tool_call_id: str
    name: str
    args_delta: str


class CustomEventFrame(NamedTuple):
    """A custom event frame emitted from LangGraph's v2 stream API."""

    name: str
    data: Any


class InterruptFrame(NamedTuple):
    """An interrupt that the run left pending.

    The async stream yields one frame for each pending interrupt, after the
    run ends, in checkpoint task order. Only the stream with
    ``include_llm_tokens`` or ``include_custom_events`` yields it. The other
    stream paths keep their item types, so a consumer of those paths gets no
    new item type.

    ``value`` is the payload of the interrupt. For a handler that returns an
    :class:`Interrupted` event, the value is that event. ``interrupt_id`` is
    the LangGraph id of the interrupt. LangGraph derives it from the paused
    handler step, so a second interrupt of the same step gets the same id.
    """

    value: Any
    interrupt_id: str


class StateSnapshotFrame(NamedTuple):
    """A typed state snapshot custom frame emitted from v2 stream events."""

    data: dict[str, Any]


StreamItem = (
    Event
    | StreamFrame
    | LLMToken
    | LLMStreamEnd
    | LLMToolCallChunk
    | CustomEventFrame
    | StateSnapshotFrame
    | InterruptFrame
)


# The keyword arguments that a run call forwards to LangGraph. Read from the
# signature of ``Pregel.stream``, which every run call ends in.
_RUN_KWARGS = frozenset(inspect.signature(Pregel.stream).parameters) - {
    "self",
    "input",
    "kwargs",
}


def _is_default_serde(serde: object) -> bool:
    """Whether *serde* is LangGraph's untouched default ``JsonPlusSerializer``.

    It is when its type is exactly ``JsonPlusSerializer`` and each plain
    attribute equals the one of a fresh ``JsonPlusSerializer()``. A callable
    attribute is skipped: LangGraph builds it from the plain ones. Any other
    serde, for example an ``EncryptedSerializer``, is not the default.
    """
    from langgraph.checkpoint.serde.jsonplus import (  # noqa: PLC0415
        JsonPlusSerializer,
    )

    if type(serde) is not JsonPlusSerializer:
        return False

    def plain(s: object) -> dict[str, object]:
        return {k: v for k, v in vars(s).items() if not callable(v)}

    return plain(serde) == plain(JsonPlusSerializer())


def _snapshot_interrupts(snapshot: StateSnapshot) -> list[Interrupt]:
    """Every interrupt that *snapshot* holds pending, in checkpoint task order.

    Reads ``StateSnapshot.tasks[].interrupts``. A task with no interrupt
    holds an empty tuple.
    """
    return [i for task in snapshot.tasks for i in task.interrupts]


def _coerce_snapshot_data(data: object) -> dict[str, Any]:
    if isinstance(data, dict):
        return cast("dict[str, Any]", data)
    return {}


def _validate_on_unresumable(value: str) -> None:
    """Reject an unknown ``on_unresumable`` policy at construction.

    The value set intentionally diverges from ``AGUIAdapter(on_unmapped=...)``:
    the default is ``"raise"`` (not ``"warn"``) because a non-resumable resume
    is a real bug worth failing on, and the third option is ``"halt"`` (emit a
    terminal event) rather than ``"ignore"`` (silently drop) — there is no
    silent option here on purpose.
    """
    if value not in ("raise", "halt", "warn"):
        raise ValueError(
            f"on_unresumable must be 'raise', 'halt', or 'warn', got {value!r}"
        )


class EventGraph:
    """Build and run an event-driven graph from ``@on`` handlers.

    Topology is auto-derived from handler subscriptions.  Internally builds
    a LangGraph ``StateGraph`` with a hub-and-spoke reactive loop.

    Accepts a single seed event or a list of seed events::

        graph = EventGraph([classify, route, review])

        # Single seed event
        log = graph.invoke(DocumentReceived(doc_id="1", content="..."))

        # Multiple seed events (e.g. system prompt + user message)
        log = graph.invoke([
            SystemPromptSet.from_str("You are helpful"),
            UserMessageReceived(message=HumanMessage(content="Hi")),
        ])

    ``EventGraph(handlers, ...)`` builds the same graph as
    ``EventGraph.of(EventTopology(handlers, reducers=...), ...)``. It refuses
    a bad ``services=`` before it builds the topology. See
    :class:`EventTopology` and :class:`EventStore`.
    """

    def __init__(
        self,
        handlers: list[Callable[..., Any]],
        *,
        max_rounds: int = 100,
        reducers: Sequence[BaseReducer | Derived] | None = None,
        services: object = None,
        checkpointer: Checkpointer = None,
        store: BaseStore | None = None,
        recursion_limit: int | None = None,
        on_unresumable: Literal["raise", "halt", "warn"] = "raise",
        context_schema: type | None = None,
        retired: Sequence[type[Event]] = (),
    ) -> None:
        _validate_on_unresumable(on_unresumable)
        parsed = Services.parse(services)
        self._init(
            EventTopology(
                handlers,
                reducers=reducers,
                context_schema=context_schema,
                retired=retired,
            ),
            max_rounds=max_rounds,
            services=parsed,
            checkpointer=checkpointer,
            store=store,
            recursion_limit=recursion_limit,
            on_unresumable=on_unresumable,
            entry="EventGraph(services=)",
        )

    @classmethod
    def of(
        cls,
        topology: EventTopology,
        *,
        max_rounds: int = 100,
        services: object = None,
        checkpointer: Checkpointer = None,
        store: BaseStore | None = None,
        recursion_limit: int | None = None,
        on_unresumable: Literal["raise", "halt", "warn"] = "raise",
    ) -> EventGraph:
        """Build a graph that runs *topology* with *services*.

        Takes the same keyword arguments as ``EventGraph(...)``, except
        ``reducers``: the topology holds them. Each entry of
        :attr:`EventTopology.requirements` must match a service, else this
        raises ``TypeError``. One topology can bind several graphs.
        """
        _validate_on_unresumable(on_unresumable)
        graph = cls.__new__(cls)
        graph._init(
            topology,
            max_rounds=max_rounds,
            services=Services.parse(services),
            checkpointer=checkpointer,
            store=store,
            recursion_limit=recursion_limit,
            on_unresumable=on_unresumable,
            entry="EventGraph.of(..., services=)",
        )
        return graph

    def _init(
        self,
        topology: EventTopology,
        *,
        max_rounds: int,
        services: Services,
        checkpointer: Checkpointer,
        store: BaseStore | None,
        recursion_limit: int | None,
        on_unresumable: Literal["raise", "halt", "warn"],
        entry: str,
    ) -> None:
        """Bind *services* to the handlers of *topology*: run every
        construction check that needs a service. *entry* is the public call
        that received ``services=``, for the error."""
        self._topology = topology
        self._max_rounds = max_rounds
        self._recursion_limit = recursion_limit
        self._on_unresumable = on_unresumable
        self._checkpointer = checkpointer
        self._base_store = store
        self._services = services.bind_factories(
            topology._registry.readables, topology.context_schema
        )
        self._handlers = topology._bind(self._services, entry=entry)

    @property
    def topology(self) -> EventTopology:
        """The topology that this graph runs."""
        return self._topology

    @functools.cached_property
    def event_store(self) -> EventStore:
        """The :class:`EventStore` of the threads of this graph.

        It finds, abandons and rewrites stored threads. Raises
        ``ValueError`` when the graph has no checkpointer.
        """
        if not isinstance(self._checkpointer, BaseCheckpointSaver):
            raise ValueError(
                "event_store requires a checkpointer. Pass checkpointer= to "
                "EventGraph(...), or use EventStore(topology, saver)."
            )
        return EventStore(self._topology, self._checkpointer)

    def _require_checkpointer(self, method: str) -> BaseCheckpointSaver:
        if not isinstance(self._checkpointer, BaseCheckpointSaver):
            raise ValueError(f"{method}() requires a checkpointer")
        return self._checkpointer

    def namespaces(self) -> NamespaceModel:
        """Return the :class:`NamespaceModel` of the topology, with each
        ``RunScoped`` service of this graph and its inputs. See
        :meth:`EventTopology.namespaces`."""
        return self._namespace_model

    @functools.cached_property
    def _namespace_model(self) -> NamespaceModel:
        from langgraph_events._namespace import NamespaceModel  # noqa: PLC0415

        return dataclasses.replace(
            self._topology.namespaces(),
            run_scoped=tuple(
                NamespaceModel.RunScoped.of(f)
                for f in self._services.factories.values()
            ),
        )

    def reflect(self, log: EventLog) -> Reflection:
        """Return a :class:`Reflection` — deterministic query surface over *log*.

        Bundles the log with this graph's namespace model and reducers so an
        agent (or code) can query facts about a run: listings, field dumps,
        static topology, reducer projections, and verdict-free evidence joins.
        """
        from langgraph_events._reflection import Reflection  # noqa: PLC0415

        return Reflection(
            log,
            model=self.namespaces(),
            reducers=self._topology._registry.readables,
        )

    @property
    def reducer_names(self) -> frozenset[str]:
        """See :attr:`EventTopology.reducer_names`."""
        return self._topology.reducer_names

    @property
    def handler_names(self) -> frozenset[str]:
        """See :attr:`EventTopology.handler_names`."""
        return self._topology.handler_names

    @property
    def resumable_node_names(self) -> frozenset[str]:
        """See :attr:`EventTopology.resumable_node_names`."""
        return self._topology.resumable_node_names

    @functools.cached_property
    def compiled(self) -> CompiledStateGraph:
        """The underlying LangGraph ``CompiledStateGraph``.

        This is the bridge to full LangGraph when you need features
        beyond the EventGraph API: custom streaming modes, direct state
        access, or advanced checkpointer workflows. It runs only at the root
        of a thread. A nested run raises ``NotImplementedError``.

        The instance is compiled lazily on first access and cached.

        Warning: the ``causes`` channel must stay aligned with ``events``. A
        direct ``update_state`` that writes ``events`` without one ``causes``
        entry per event shifts every older cause, and no check can detect it.
        Write events through :meth:`pre_seed`, or write a ``None`` cause for
        each event in the same update.
        """
        return self._topology._compile(
            self._handlers,
            model_provider=self.namespaces,
            max_rounds=self._max_rounds,
            recursion_limit=self._recursion_limit,
            checkpointer=self._checkpointer,
            store=self._base_store,
        )

    @staticmethod
    def _prepare_input(seed: Event | list[Event]) -> dict[str, Any]:
        """Build the input dict from a seed event or list of events.

        The input writes a ``None`` cause for each seed, so ``causes`` stays
        aligned with ``events`` with no guess, also on a checkpoint saved
        before causes existed.
        """
        seeds = seed if isinstance(seed, list) else [seed]
        return {"events": seeds, "causes": [None] * len(seeds)}

    def _check_run(self, kwargs: dict[str, Any]) -> None:
        """Check the keyword arguments and the context of one run.

        Raises ``TypeError`` for a keyword that LangGraph's ``Pregel.stream``
        does not take, so a typo such as ``contxt=`` does not pass silently.
        A resume calls it before the ``on_unresumable`` policy, so the policy
        never hides a bad run call.
        """
        unknown = sorted(set(kwargs) - _RUN_KWARGS)
        if unknown:
            raise TypeError(
                f"Unexpected keyword argument(s) {unknown}. A run call takes "
                f"context= and the keyword arguments of LangGraph's run: "
                f"{sorted(_RUN_KWARGS)}."
            )
        kwargs["context"] = self._topology.require_context(kwargs.get("context"))

    def _run(self, inp: _GraphInput, signals: _RunSignals, **kwargs: Any) -> EventLog:
        kwargs["config"] = signals.apply(kwargs.get("config"))
        result = self.compiled.invoke(inp, **kwargs)
        return EventLog._from_state(result["events"], result.get("causes"))

    async def _arun(
        self, inp: _GraphInput, signals: _RunSignals, **kwargs: Any
    ) -> EventLog:
        kwargs["config"] = signals.apply(kwargs.get("config"))
        result = await self.compiled.ainvoke(inp, **kwargs)
        return EventLog._from_state(result["events"], result.get("causes"))

    @classmethod
    def from_namespaces(
        cls,
        *domains: type[Namespace],
        handlers: list[Callable[..., Any]] | None = None,
        **kwargs: Any,
    ) -> EventGraph:
        """Build an ``EventGraph`` from domains' inline command handlers.

        Walks each domain's class namespace and registers every ``Command``
        that defines an inline handler. Commands without one are silently
        skipped — register those via the ``handlers=`` kwarg or
        ``EventGraph([...])`` directly, which errors on missing handlers.

        The ``handlers=`` kwarg is appended as-is — useful for reaction
        handlers subscribed to ``DomainEvent``s, ``HandlerRaised``,
        ``InvariantViolated``, etc.

        Example::

            graph = EventGraph.from_namespaces(Order, Customer,
                                            handlers=[react])
        """
        collected = namespace_handlers(domains, handlers)

        # Auto-wire migration-aware deserialization: the user only writes
        # @migrate_from on the class. We have both the domains and the
        # checkpointer here, so scope a NamespaceAwareSerde to these
        # namespaces. A user-supplied NamespaceAwareSerde (possibly
        # carrying hand-authored migrations=) is left untouched — that is
        # the opt-out. The serde still owns coverage; we own construction.
        graph = cls(collected, **kwargs)

        # Wired after construction, not before: the events that live outside
        # every namespace — module-level IntegrationEvents, framework
        # SystemEvents — are only knowable once the graph has parsed its
        # handlers' subscriptions and return types. Without them those
        # identities resolve by import and are shared between engine
        # lifetimes of one module. ``compiled`` is lazy, so the serde is in
        # place well before anything reads it.
        checkpointer = kwargs.get("checkpointer")
        if checkpointer is not None:
            from langgraph_events.serde import NamespaceAwareSerde  # noqa: PLC0415

            serde = getattr(checkpointer, "serde", None)
            if serde is not None and not isinstance(serde, NamespaceAwareSerde):
                if not _is_default_serde(serde):
                    raise TypeError(
                        f"from_namespaces(checkpointer=...) replaces only "
                        f"LangGraph's default serde, but the checkpointer holds a "
                        f"{type(serde).__name__} that is not the default. Build "
                        f"the graph with EventGraph.of(EventTopology."
                        f"from_namespaces(...), checkpointer=saver). Set "
                        f"saver.serde = topology.serde() first, or wrap it, for "
                        f"example EncryptedSerializer(cipher, "
                        f"serde=topology.serde())."
                    )
                # Not ``domains``: a namespace can reach the graph through
                # ``handlers=`` alone, and its events would then keep
                # resolving by import — the bleed #155 exists to close.
                # The topology holds the full set.
                checkpointer.serde = graph.topology.serde()

        return graph

    def invoke(
        self,
        seed: Event | list[Event],
        *,
        deadline: float | None = None,
        pause_on: PauseSignal | None = None,
        context: object | None = None,
        **kwargs: Any,
    ) -> EventLog:
        """Run the graph synchronously with one or more seed events.

        Args:
            seed: A single event or list of events to start the graph.
            deadline: A ``time.monotonic()`` instant. At the first round
                boundary past it, the router emits ``RunPausedOnDeadline``
                and the run ends cleanly. ``None`` (default) disables.
            pause_on: An object with ``is_set()``, for example an
                ``asyncio.Event``. At the first round boundary where
                ``is_set()`` returns ``True``, the router emits
                ``RunPausedOnSignal`` and the run ends cleanly. ``None``
                (default) disables.

        Returns an ``EventLog`` containing all events produced during the run.

        Raises:
            TypeError: *pause_on* is a class, or has no callable ``is_set``.
            ThreadPausedError: The thread has an open interrupt.
        """
        kwargs["context"] = context
        signals = _RunSignals(deadline=deadline, pause_on=pause_on, stop_on=None)
        self._check_run(kwargs)
        self._refuse_paused(kwargs.get("config"))
        return self._run(self._prepare_input(seed), signals, **kwargs)

    async def ainvoke(
        self,
        seed: Event | list[Event],
        *,
        deadline: float | None = None,
        pause_on: PauseSignal | None = None,
        stop_on: PauseSignal | None = None,
        context: object | None = None,
        **kwargs: Any,
    ) -> EventLog:
        """Run the graph asynchronously with one or more seed events.

        Takes the same arguments as :meth:`invoke`, plus *stop_on*.

        Args:
            stop_on: An object with ``is_set()``, for example an
                ``asyncio.Event``. When ``is_set()`` returns ``True``, the
                run cancels its running async handler and ends on
                ``CancelledOnSignal``. For the cleanup grace period, see
                ``docs/control-flow.md``, "Stop on a signal". ``None``
                (default) disables.

        Raises:
            TypeError: *pause_on* or *stop_on* is a class, or has no callable
                ``is_set``.
            ThreadPausedError: The thread has an open interrupt.
        """
        kwargs["context"] = context
        signals = _RunSignals(deadline=deadline, pause_on=pause_on, stop_on=stop_on)
        self._check_run(kwargs)
        await self._arefuse_paused(kwargs.get("config"), None)
        return await self._arun(self._prepare_input(seed), signals, **kwargs)

    def pre_seed(self, config: RunnableConfig, values: dict[str, Any]) -> None:
        """Inject external state into reducer channels before the first run.

        Use this to hydrate reducers from an external source (e.g. a database
        migration or test fixture) when modelling the data as seed events isn't
        practical.  Call it once before ``invoke``/``ainvoke``::

            graph.pre_seed(config, {"my_reducer": existing_value})
            graph.invoke(StartEvent(), config=config)

        Each event in ``values["events"]`` gets a ``None`` cause.

        Requires a checkpointer. Raises ``ValueError`` for the name of a
        :class:`Derived`, because the checkpoint does not store it. Raises
        :class:`ThreadPausedError` when the thread has an open interrupt.
        """
        self._require_checkpointer("pre_seed")
        self._refuse_derived_seed(values)
        self._refuse_paused(config)
        self.compiled.update_state(config, pad_causes(values, None), as_node="__seed__")

    async def apre_seed(self, config: RunnableConfig, values: dict[str, Any]) -> None:
        """Async version of :meth:`pre_seed`."""
        self._require_checkpointer("apre_seed")
        self._refuse_derived_seed(values)
        await self._arefuse_paused(config, None)
        await self.compiled.aupdate_state(
            config, pad_causes(values, None), as_node="__seed__"
        )

    def seed_target(self, value: ResumeValue, snapshot: StateSnapshot) -> str | None:
        """The open interrupt whose answer carries the ``seeds=`` of a resume.

        It is the first answered interrupt, in checkpoint task order, whose
        handler paused by returning it. ``None`` when each answered interrupt
        comes from a ``langgraph.types.interrupt()`` call in a handler body.
        Such a call receives the resume value as it is, so it cannot unwrap
        the seeds.

        Raises:
            ValueError: *value* answers no open interrupt of *snapshot*.
        """
        answered = [
            (task.name, pending)
            for task in snapshot.tasks
            for pending in task.interrupts
            if isinstance(value, Event) or pending.id in value
        ]
        if not answered:
            raise ValueError(
                "The resume answers no open interrupt, so no handler can take "
                f"its seeds=. The open interrupt ids are "
                f"{[i.id for i in _snapshot_interrupts(snapshot)]!r}."
            )
        return next(
            (
                pending.id
                for name, pending in answered
                if self._topology.returns_interrupt(name, pending.value)
            ),
            None,
        )

    def _with_seeds(
        self, value: ResumeValue, seeds: list[Event], snapshot: StateSnapshot | None
    ) -> ResumeValue:
        """*value*, with *seeds* in the answer of :meth:`seed_target`."""
        if not seeds:
            return value
        target = None if snapshot is None else self.seed_target(value, snapshot)
        if target is None:
            raise ValueError(
                "resume() got seeds=, but each answered interrupt comes from a "
                "raw langgraph.types.interrupt() call in a handler body, which "
                "cannot take them. Return the Interrupted from the handler, or "
                "resume without seeds=."
            )
        if isinstance(value, Event):
            return SeededAnswer(answer=value, seeds=tuple(seeds))
        return {**value, target: SeededAnswer(answer=value[target], seeds=tuple(seeds))}

    def _refuse_derived_seed(self, values: Mapping[str, Any]) -> None:
        derived = sorted(set(values) & self._topology.derived.keys())
        if derived:
            raise ValueError(
                f"pre_seed() got the Derived name(s) {derived}. The checkpoint "
                f"does not store a Derived value. Seed its input reducers instead."
            )

    @staticmethod
    def _awaits_resume(snapshot: StateSnapshot) -> bool:
        """Whether *snapshot* has work to resume into.

        A resume is awaited when the checkpoint's ``next`` is set, or when a
        task holds a pending interrupt. With neither, nothing is scheduled.
        Then ``resume()`` does nothing: the paused handler is gone, the thread
        finished, or the thread was resumed twice.

        ``next`` is read because a failed run leaves a scheduled node and no
        interrupt. A Phase-1 ``@on(previously=...)`` alias keeps the node
        live, so a declared rename still reports ``True``.

        The interrupts are read because LangGraph before 1.2.13 drops from
        ``next`` a task that holds a saved resume write. A handler that pauses
        a second time in one run is such a task. See :meth:`_is_interrupted`.
        """
        return bool(snapshot.next) or EventGraph._is_interrupted(snapshot)

    def _resume_snapshot(self, kwargs: dict[str, Any]) -> StateSnapshot | None:
        config = kwargs.get("config")
        if config is None:
            return None
        return self.compiled.get_state(config)

    def _run_thread(self, config: RunnableConfig | None) -> RunnableConfig | None:
        """The config of the stored root thread that a run with *config* uses.

        A call inside another LangChain run inherits the config of that run.
        ``None`` with no checkpointer. ``None`` also for a config that the run
        refuses with its own error: one with no ``thread_id``, or with a
        ``checkpoint_ns``.
        """
        if not isinstance(self._checkpointer, BaseCheckpointSaver):
            return None
        thread = ensure_config(config)
        if "thread_id" not in thread["configurable"]:
            # The configurable of config replaced the inherited one. Recent
            # LangGraph versions merge the two when config names no thread and
            # no checkpoint key.
            thread = merge_configs(ensure_config(), config)
        configurable = thread["configurable"]
        if "thread_id" not in configurable or configurable.get("checkpoint_ns"):
            return None
        return thread

    def _refuse_paused(self, config: RunnableConfig | None) -> None:
        """Raise :class:`ThreadPausedError` if the thread has an open interrupt.

        See :meth:`_check_not_paused`.
        """
        thread = self._run_thread(config)
        if thread is not None:
            self._check_not_paused(thread, self.compiled.get_state(thread))

    async def _arefuse_paused(
        self, config: RunnableConfig | None, snapshot: StateSnapshot | None
    ) -> StateSnapshot | None:
        """Async version of :meth:`_refuse_paused`.

        Checks *snapshot* when the caller already loaded it. Otherwise loads
        it with ``aget_state``, so an async run never drives an async-only
        checkpointer synchronously from the running event loop. Returns the
        checked snapshot, or ``None`` when the run has no stored thread.
        """
        thread = self._run_thread(config)
        if thread is None:
            return None
        if snapshot is None:
            snapshot = await self.compiled.aget_state(thread)
        self._check_not_paused(thread, snapshot)
        return snapshot

    @staticmethod
    def _check_not_paused(thread: RunnableConfig, snapshot: StateSnapshot) -> None:
        """Raise :class:`ThreadPausedError` if *snapshot* has an open interrupt.

        A thread that a failure or a cancel stopped has none, also when its
        ``next`` is set. A handler that this graph no longer registers shows
        none either. See :meth:`_is_interrupted`.

        A call that names a ``checkpoint_id`` is not refused. It starts from
        that checkpoint on purpose, and an old checkpoint keeps its interrupt
        after the thread answered it.
        """
        configurable = thread["configurable"]
        interrupts = _snapshot_interrupts(snapshot)
        if interrupts and not configurable.get("checkpoint_id"):
            raise ThreadPausedError(configurable["thread_id"], interrupts)

    def _resume_is_pending(self, snapshot: StateSnapshot | None) -> bool:
        """Whether *snapshot* has work to resume into.

        See :meth:`_awaits_resume`. With no ``config``, *snapshot* is
        ``None``: assume pending and let the normal path surface any error.
        """
        return snapshot is None or self._awaits_resume(snapshot)

    async def _aresume_snapshot(
        self, kwargs: dict[str, Any], snapshot: StateSnapshot | None
    ) -> StateSnapshot | None:
        """The checkpoint of ``kwargs["config"]`` for an async resume.

        Returns *snapshot* when the caller already loaded it. Otherwise loads
        it with ``aget_state``, so an async resume never drives an async-only
        checkpointer synchronously from the running event loop. Returns
        ``None`` if no ``config`` was passed.
        """
        if snapshot is not None:
            return snapshot
        config = kwargs.get("config")
        if config is None:
            return None
        return await self.compiled.aget_state(config)

    def _unresumable_message(
        self, log: EventLog | None = None, config: RunnableConfig | None = None
    ) -> str:
        """Diagnostic for a ``resume()`` that would be a no-op.

        Keys the abandoned diagnosis on the *last* event, not
        ``log.latest(Halted)`` (a whole-log search): a thread reused
        after :meth:`abandon` must fall back to the generic message once
        ``Abandoned`` is no longer latest.
        """
        if log and isinstance(log[-1], Abandoned):
            abandoned = log[-1]
            thread_id = (config or {}).get("configurable", {}).get("thread_id")
            detail = ""
            if abandoned.reason:
                detail += f" reason={abandoned.reason!r}."
            if abandoned.discarded:
                detail += f" discarded={abandoned.discarded!r}."
            return (
                f"resume() called on thread {thread_id!r}, which was "
                f"abandoned via abandon()/aabandon().{detail} The thread was "
                "deliberately settled without an answer and is terminal; it "
                "cannot be resumed."
            )
        return (
            "resume() called on a thread that is not awaiting input. The paused "
            "handler may have been renamed/removed, or the thread already "
            "completed. Declare @on(previously=...) to recover a renamed "
            "handler, or set EventGraph(on_unresumable='halt'|'warn')."
        )

    def _unresumable_short_circuits(
        self, log: EventLog | None = None, config: RunnableConfig | None = None
    ) -> bool:
        """Apply ``on_unresumable``'s ``raise``/``warn`` arm. ``False``
        means append a terminal event (``halt``). ``True`` means return
        the log unchanged (``warn``). ``raise`` raises.

        Caller supplies the state read. The async path must ``await
        aget_state``: an async-only checkpointer rejects a sync read
        from the running loop.
        """
        if self._on_unresumable == "raise":
            raise UnresumableError(self._unresumable_message(log, config))
        if self._on_unresumable == "warn":
            warn_user(self._unresumable_message(log, config))
            return True
        return False

    def _apply_unresumable_policy(
        self, value: ResumeValue, kwargs: dict[str, Any]
    ) -> EventLog:
        """Sync ``on_unresumable`` for a resume that would be a no-op.

        Runs only when :meth:`_resume_is_pending` is ``False``, so no
        completed sibling write can be lost on this path.
        """
        config = kwargs["config"]
        log = self.get_state(config).events
        if self._unresumable_short_circuits(log, config):
            return log
        return self.event_store._settle(config, self._unresumable_event(value))

    async def _aapply_unresumable_policy(
        self, value: ResumeValue, kwargs: dict[str, Any]
    ) -> EventLog:
        """Async sibling of :meth:`_apply_unresumable_policy`."""
        config = kwargs["config"]
        log = (await self.aget_state(config)).events
        if self._unresumable_short_circuits(log, config):
            return log
        return await self.event_store._asettle(config, self._unresumable_event(value))

    @staticmethod
    def _unresumable_event(value: ResumeValue) -> Unresumable:
        answers = [value] if isinstance(value, Event) else list(value.values())
        return Unresumable(
            resume_value=", ".join(type(answer).__name__ for answer in answers)
        )

    @staticmethod
    def _require_resume_event(value: object) -> None:
        """Raise ``TypeError`` if *value* is not an ``Event`` or answers by id.

        The check runs before the graph runs. LangGraph saves a resume value
        in the checkpoint before the paused handler reads it. A rerun then
        reads the saved value again, so a bad value strands the thread.
        """
        if isinstance(value, Event):
            return
        if isinstance(value, Mapping) and value:
            bad = [type(a).__name__ for a in value.values() if not isinstance(a, Event)]
            if not bad:
                return
            raise TypeError(f"resume() requires an Event for each id, got {bad}")
        got = type(value).__name__
        raise TypeError(
            "resume() requires an Event instance, or a non-empty mapping of "
            f"interrupt ids to Event instances, got {got}"
        )

    def resume(
        self,
        value: ResumeValue,
        *,
        deadline: float | None = None,
        pause_on: PauseSignal | None = None,
        context: object | None = None,
        **kwargs: Any,
    ) -> EventLog:
        """Resume an interrupted graph with a domain event.

        The event is auto-dispatched (handlers subscribed to its type fire),
        then a ``Resumed`` event is created alongside it. If the thread is not
        awaiting input, the ``on_unresumable`` policy applies (default raise).
        The resume round always dispatches. A pause can start at the next
        round.

        Args:
            value: The domain event to resume with, or a mapping of open
                interrupt ids to answers. A key that names no open interrupt
                raises ``ValueError`` before the graph runs.
            deadline: A ``time.monotonic()`` instant. At the first round
                boundary past it, the router emits ``RunPausedOnDeadline``
                and the run ends cleanly. ``None`` (default) disables.
            pause_on: An object with ``is_set()``, for example an
                ``asyncio.Event``. At the first round boundary where
                ``is_set()`` returns ``True``, the router emits
                ``RunPausedOnSignal`` and the run ends cleanly. ``None``
                (default) disables.

        Raises:
            TypeError: *pause_on* is a class, or has no callable ``is_set``.
        """
        kwargs["context"] = context
        self._require_checkpointer("resume")
        self._require_resume_event(value)
        self._check_run(kwargs)
        snapshot = self._resume_snapshot(kwargs)
        if not self._resume_is_pending(snapshot):
            return self._apply_unresumable_policy(value, kwargs)
        return self._run(
            resume_command(value, snapshot),
            _RunSignals(deadline=deadline, pause_on=pause_on, stop_on=None),
            **kwargs,
        )

    async def aresume(
        self,
        value: ResumeValue,
        *,
        deadline: float | None = None,
        pause_on: PauseSignal | None = None,
        stop_on: PauseSignal | None = None,
        context: object | None = None,
        **kwargs: Any,
    ) -> EventLog:
        """Async version of resume().

        The event is auto-dispatched (handlers subscribed to its type fire),
        then a ``Resumed`` event is created alongside it. If the thread is not
        awaiting input, the ``on_unresumable`` policy applies (default raise).
        Takes the same arguments as :meth:`resume`, plus *stop_on*, as
        :meth:`ainvoke` describes it.
        """
        kwargs["context"] = context
        self._require_checkpointer("aresume")
        self._require_resume_event(value)
        signals = _RunSignals(deadline=deadline, pause_on=pause_on, stop_on=stop_on)
        signals.refuse_set_stop(kwargs.get("config"))
        self._check_run(kwargs)
        snapshot = await self._aresume_snapshot(kwargs, None)
        if not self._resume_is_pending(snapshot):
            return await self._aapply_unresumable_policy(value, kwargs)
        return await self._arun(
            resume_command(value, snapshot), signals.for_resume(snapshot), **kwargs
        )

    @staticmethod
    def _is_interrupted(snapshot: StateSnapshot) -> bool:
        """Whether *snapshot* is currently paused at a real interrupt.

        Reads ``snapshot.tasks[*].interrupts``, not ``snapshot.next``. A
        cancelled or crashed graph also leaves ``next`` set. Before LangGraph
        1.2.13, ``next`` also drops a task that holds a ``__resume__`` write,
        for example a handler that pauses a second time in one run.

        Topology-dependent: ``snapshot.tasks`` only reports a task the
        graph that produced *snapshot* can still schedule, so a thread
        paused on a handler this graph no longer registers looks
        uninterrupted here. Used only by :meth:`_graph_state`, reached
        through a caller's own working graph. Everywhere else
        (discovery, ``abandon()``) reads the checkpoint's raw pending
        writes instead — see :meth:`EventStore._pending_interrupt_writes`.
        """
        return bool(_snapshot_interrupts(snapshot))

    def _graph_state(self, snapshot: StateSnapshot) -> GraphState:
        """Build a :class:`GraphState` from a checkpoint snapshot.

        Shared by the sync :meth:`get_state` and async :meth:`aget_state` so
        the snapshot-to-state logic stays in one place across both paths.

        Deliberately a pure function of *snapshot*: no checkpointer read
        happens here, which keeps ``is_interrupted``/``interrupted``
        topology-dependent (see :meth:`_is_interrupted`). A caller
        holding a ``GraphState`` reached it through its own working
        graph, unlike discovery (:meth:`EventStore.threads_paused_on`) or
        ``abandon()``, which read the checkpoint directly.
        """
        # An Interrupted joins the log only with its answer, so the log never
        # holds the open question.
        questions = (i.value for i in _snapshot_interrupts(snapshot))
        return GraphState(
            events=EventStore._events(snapshot),
            is_interrupted=self._is_interrupted(snapshot),
            interrupted=next(
                (q for q in questions if isinstance(q, Interrupted)), None
            ),
        )

    def get_state(self, config: RunnableConfig) -> GraphState:
        """Get event-level state of a checkpointed thread."""
        self._require_checkpointer("get_state")
        return self._graph_state(self.compiled.get_state(config))

    async def aget_state(self, config: RunnableConfig) -> GraphState:
        """Async version of :meth:`get_state`.

        Reads the checkpoint via ``aget_state`` so async-only checkpointers
        (e.g. ``AsyncPostgresSaver``) aren't driven synchronously from the
        running event loop.
        """
        self._require_checkpointer("aget_state")
        return self._graph_state(await self.compiled.aget_state(config))

    # --- LLM token helpers ---

    @staticmethod
    def _extract_text_content(chunk: object) -> str:
        """Extract text from a LangChain chat model stream chunk."""
        content = getattr(chunk, "content", None)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and item.get("type") == "text":
                    text = item.get("text")
                    if isinstance(text, str):
                        parts.append(text)
            return "".join(parts)
        return ""

    # --- High-level event streaming ---

    @staticmethod
    def _events_from_chunk(chunk: object, seen: set[int]) -> list[Event]:
        """Extract unseen events from an updates-mode stream chunk."""
        return [event for event, _ in EventGraph._entries_from_chunk(chunk, seen)]

    @staticmethod
    def _entries_from_chunk(
        chunk: object, seen: set[int]
    ) -> list[tuple[Event, CauseEntry]]:
        """Extract each unseen event, with its stored cause, from an
        updates-mode stream chunk.

        Each writer to ``events`` writes one ``causes`` entry per event, in
        the same order. A chunk marked ``cached`` replays the saved writes of
        a task that finished before a pause. The run that wrote them
        streamed them, and the checkpoint already holds them, so they are
        not new events. LangGraph also marks a node cache hit ``cached``, but
        ``compiled`` sets no node cache, so here the marker means only that
        replay.
        """
        entries: list[tuple[Event, CauseEntry]] = []
        if isinstance(chunk, dict) and not chunk.get("__metadata__", {}).get("cached"):
            for node_output in chunk.values():
                if isinstance(node_output, dict):
                    events = node_output.get("events", [])
                    causes = node_output.get("causes", [])
                    for event, cause in zip(events, causes, strict=True):
                        eid = id(event)
                        if eid not in seen:
                            seen.add(eid)
                            entries.append((event, cause))
        return entries

    def _frames_from_values(
        self,
        state: dict[str, Any],
        prev_count: int,
        selection: ReducerSelection,
    ) -> tuple[int, list[StreamFrame]]:
        """Extract new events and reducer snapshots from a values-mode state."""
        all_events: list[Event] = state.get("events", [])
        new_events = all_events[prev_count:]
        if not new_events:
            return prev_count, []
        reducers = selection.values(state)
        return len(all_events), [
            StreamFrame(event=e, reducers=reducers, changed_reducers=None)
            for e in new_events
        ]

    async def _astream_v2(  # noqa: PLR0912, PLR0915
        self,
        inp: _GraphInput,
        seeds: list[Event],
        *,
        snapshot: StateSnapshot | None,
        selection: ReducerSelection,
        include_llm_tokens: bool,
        include_custom_events: bool,
        **kwargs: Any,
    ) -> AsyncIterator[StreamItem]:
        """Stream events using LangGraph's v2 event API with LLM token support.

        *snapshot* is the checkpoint of the thread before the run, or ``None``
        when the caller did not load one.
        """
        compiled = self.compiled

        # The shadow state follows what a shown value reads. It starts from
        # the checkpoint, when one exists, so that it matches what the
        # compiled graph restored. The seeds then layer on top. On a resume,
        # the resume command writes them.
        checkpoint_values = None if snapshot is None else snapshot.values or None
        shadow = StreamState.start(selection, checkpoint_values)

        for s in seeds:
            if selection.names:
                changed = shadow.apply(s, None)
                yield StreamFrame(
                    event=s, reducers=shadow.values(), changed_reducers=changed
                )
            else:
                yield s

        seen: set[int] = set()
        interrupts: list[Interrupt] = []

        # Runnable.astream_events fills LangGraph's default recursion_limit
        # before Pregel merges compiled.config, so the default would win.
        kwargs["config"] = {**(compiled.config or {}), **(kwargs.get("config") or {})}
        async for raw in compiled.astream_events(
            inp,
            version="v2",
            stream_mode="updates",
            **kwargs,
        ):
            raw_event = raw.get("event")

            if raw_event == "on_chat_model_stream":
                if not include_llm_tokens:
                    continue
                run_id = raw.get("run_id", "")
                chunk = raw.get("data", {}).get("chunk")
                if chunk is None or not run_id:
                    continue
                delta = self._extract_text_content(chunk)
                if delta:
                    yield LLMToken(run_id=run_id, content=delta)
                for tc_chunk in getattr(chunk, "tool_call_chunks", None) or ():
                    index = tc_chunk.get("index")
                    if index is None:
                        raise ValueError(
                            f"LLM tool_call_chunk missing 'index' "
                            f"(run_id={run_id!r}, chunk={tc_chunk!r}). "
                            "LangChain normalizes this — a missing index "
                            "indicates a non-conformant provider or a bug "
                            "upstream."
                        )
                    yield LLMToolCallChunk(
                        run_id=run_id,
                        call_index=index,
                        tool_call_id=tc_chunk.get("id") or "",
                        name=tc_chunk.get("name") or "",
                        args_delta=tc_chunk.get("args") or "",
                    )
                continue

            if raw_event == "on_chat_model_end":
                if not include_llm_tokens:
                    continue
                run_id = raw.get("run_id", "")
                if run_id:
                    output = raw.get("data", {}).get("output")
                    message_id = getattr(output, "id", None)
                    yield LLMStreamEnd(run_id=run_id, message_id=message_id)
                continue

            if raw_event == "on_custom_event":
                if not include_custom_events:
                    continue
                if raw.get("name", "") == STATE_SNAPSHOT_EVENT_NAME:
                    yield StateSnapshotFrame(
                        data=_coerce_snapshot_data(raw.get("data")),
                    )
                else:
                    yield CustomEventFrame(
                        name=raw.get("name", ""),
                        data=raw.get("data"),
                    )
                continue

            if raw_event != "on_chain_stream" or raw.get("name") != "LangGraph":
                continue

            chunk = raw.get("data", {}).get("chunk")
            if isinstance(chunk, dict):
                interrupts.extend(chunk.get(_INTERRUPT_CHANNEL, ()))
            for event, cause in self._entries_from_chunk(chunk, seen):
                if selection.names:
                    changed = shadow.apply(event, cause)
                    yield StreamFrame(
                        event=event, reducers=shadow.values(), changed_reducers=changed
                    )
                else:
                    yield event

        for frame in await self._apending_interrupt_frames(
            interrupts, kwargs.get("config")
        ):
            yield frame

    async def _apending_interrupt_frames(
        self, streamed: list[Interrupt], config: RunnableConfig | None
    ) -> list[InterruptFrame]:
        """One frame for each interrupt that the run left pending.

        *streamed* holds the interrupts in the order that the run streamed
        them. Handlers that pause in one step finish in any order. So for
        more than one interrupt, the checkpoint is loaded again, because it
        holds the interrupts in task order.
        """
        interrupts = streamed
        if len(streamed) > 1 and config is not None:
            after = await self.compiled.aget_state(config)
            interrupts = _snapshot_interrupts(after)
        return [
            InterruptFrame(value=i.value, interrupt_id=i.id)
            for i in interrupts
            if i.value is not None
        ]

    def _stream_sync(
        self,
        inp: _GraphInput,
        seeds: list[Event],
        selection: ReducerSelection,
        signals: _RunSignals,
        **kwargs: Any,
    ) -> Iterator[Event | StreamFrame]:
        """Shared sync streaming core for stream_events/stream_resume."""
        kwargs["config"] = signals.apply(kwargs.get("config"))
        compiled = self.compiled
        if not selection.names:
            yield from seeds
            seen: set[int] = set()
            for chunk in compiled.stream(inp, stream_mode="updates", **kwargs):
                yield from self._events_from_chunk(chunk, seen)
        else:
            prev_count = 0
            first = True
            for state in compiled.stream(inp, stream_mode="values", **kwargs):
                if first:
                    first = False
                    continue
                prev_count, frames = self._frames_from_values(
                    state, prev_count, selection
                )
                yield from frames

    async def _astream_core(
        self,
        inp: _GraphInput,
        seeds: list[Event],
        selection: ReducerSelection,
        **kwargs: Any,
    ) -> AsyncIterator[Event | StreamFrame]:
        """Shared async streaming core for astream_events/astream_resume."""
        compiled = self.compiled
        if not selection.names:
            for s in seeds:
                yield s
            seen: set[int] = set()
            async for chunk in compiled.astream(inp, stream_mode="updates", **kwargs):
                for event in self._events_from_chunk(chunk, seen):
                    yield event
        else:
            prev_count = 0
            first = True
            async for state in compiled.astream(inp, stream_mode="values", **kwargs):
                if first:
                    first = False
                    continue
                prev_count, frames = self._frames_from_values(
                    state, prev_count, selection
                )
                for frame in frames:
                    yield frame

    def stream_events(
        self,
        seed: Event | list[Event],
        *,
        include_reducers: bool | list[str] = False,
        deadline: float | None = None,
        pause_on: PauseSignal | None = None,
        context: object | None = None,
        **kwargs: Any,
    ) -> Iterator[Event | StreamFrame]:
        """Yield individual events as they are produced during graph execution.

        Higher-level alternative to ``compiled.stream()`` — yields ``Event``
        objects directly instead of raw LangGraph state dicts.  Seed events
        are yielded first, followed by events produced by handlers.

        Args:
            seed: A single event or list of events to start the graph.
            include_reducers: When truthy, yields ``StreamFrame`` tuples
                instead of bare events.  Pass ``True`` for all reducers or
                a list of reducer names for selective inclusion.
            deadline: A ``time.monotonic()`` instant. At the first round
                boundary past it, the router emits ``RunPausedOnDeadline``
                and the run ends cleanly. ``None`` (default) disables.
            pause_on: An object with ``is_set()``, for example an
                ``asyncio.Event``. At the first round boundary where
                ``is_set()`` returns ``True``, the router emits
                ``RunPausedOnSignal`` and the run ends cleanly. ``None``
                (default) disables.

        Raises:
            TypeError: *pause_on* is a class, or has no callable ``is_set``,
                or *include_reducers* is a ``str``, or an element of
                *include_reducers* is not a ``str``.
            ValueError: A name in *include_reducers* is not a reducer or a
                ``Derived`` of the graph. It comes before the paused-thread check.
            ThreadPausedError: The thread has an open interrupt.
        """
        kwargs["context"] = context
        signals = _RunSignals(deadline=deadline, pause_on=pause_on, stop_on=None)
        self._check_run(kwargs)
        selection = self._topology.select_reducers(include_reducers)
        self._refuse_paused(kwargs.get("config"))
        inp = self._prepare_input(seed)
        kwargs.pop("stream_mode", None)
        yield from self._stream_sync(inp, inp["events"], selection, signals, **kwargs)

    def stream_resume(
        self,
        value: ResumeValue,
        *,
        seeds: list[Event] | None = None,
        include_reducers: bool | list[str] = False,
        deadline: float | None = None,
        pause_on: PauseSignal | None = None,
        context: object | None = None,
        **kwargs: Any,
    ) -> Iterator[Event | StreamFrame]:
        """Yield events produced when resuming an interrupted graph.

        Streaming equivalent of ``resume()`` — accepts a domain ``Event``,
        yields events as they are produced.  The ``Command(resume=value)``
        stays internal, exactly like ``resume()``.

        Args:
            value: The domain event to resume with, or a mapping of open
                interrupt ids to answers. A key that names no open interrupt
                raises ``ValueError`` before the graph runs.
            seeds: Optional events that ride in the answer. The paused
                handler stores them, before the answer, when it applies the
                answer, and the next round dispatches them. A stop that cuts
                the replay stores neither. A handler that pauses again stores
                them when it finishes. Used by ``AGUIAdapter`` to route
                ``FrontendStateMutated`` on resume. A paused handler that
                called ``langgraph.types.interrupt()`` in its body cannot take
                them: ``ValueError``. A resume that answers no open interrupt
                cannot take them: ``ValueError``.
            include_reducers: When truthy, yields ``StreamFrame`` tuples
                instead of bare events.  Pass ``True`` for all reducers or
                a list of reducer names for selective inclusion.
            deadline: A ``time.monotonic()`` instant. At the first round
                boundary past it, the router emits ``RunPausedOnDeadline``
                and the run ends cleanly. ``None`` (default) disables.
            pause_on: An object with ``is_set()``, for example an
                ``asyncio.Event``. At the first round boundary where
                ``is_set()`` returns ``True``, the router emits
                ``RunPausedOnSignal`` and the run ends cleanly. ``None``
                (default) disables.

        Raises:
            TypeError: *pause_on* is a class, or has no callable ``is_set``,
                or *include_reducers* is a ``str``, or an element of
                *include_reducers* is not a ``str``.
            ValueError: A name in *include_reducers* is not a reducer or a
                ``Derived`` of the graph. It comes before the check that the
                thread is paused, and before the ``on_unresumable`` policy.
        """
        kwargs["context"] = context
        self._require_checkpointer("stream_resume")
        self._require_resume_event(value)
        self._check_run(kwargs)
        selection = self._topology.select_reducers(include_reducers)
        snapshot = self._resume_snapshot(kwargs)
        if not self._resume_is_pending(snapshot):
            log = self._apply_unresumable_policy(value, kwargs)  # raises for raise
            if self._on_unresumable == "halt":
                latest = log.latest(Unresumable)
                if latest is not None:
                    yield latest
            return
        kwargs.pop("stream_mode", None)
        yield from self._stream_sync(
            resume_command(self._with_seeds(value, seeds or [], snapshot), snapshot),
            [],
            selection,
            _RunSignals(deadline=deadline, pause_on=pause_on, stop_on=None),
            **kwargs,
        )

    async def _astream_entry(
        self,
        inp: _GraphInput,
        seeds: list[Event],
        *,
        selection: ReducerSelection,
        include_llm_tokens: bool,
        include_custom_events: bool,
        snapshot: StateSnapshot | None,
        signals: _RunSignals,
        **kwargs: Any,
    ) -> AsyncIterator[StreamItem]:
        """Shared async-stream dispatcher — picks v2 vs core based on flags.

        Only the v2 path uses *snapshot*, to seed its reducer state.
        """
        kwargs.pop("stream_mode", None)
        kwargs["config"] = signals.apply(kwargs.get("config"))
        delegate = (
            self._astream_v2(
                inp,
                seeds,
                snapshot=snapshot,
                selection=selection,
                include_llm_tokens=include_llm_tokens,
                include_custom_events=include_custom_events,
                **kwargs,
            )
            if include_llm_tokens or include_custom_events
            else self._astream_core(inp, seeds, selection, **kwargs)
        )
        async for item in delegate:
            yield item

    async def astream_resume(
        self,
        value: ResumeValue,
        *,
        seeds: list[Event] | None = None,
        include_reducers: bool | list[str] = False,
        include_llm_tokens: bool = False,
        include_custom_events: bool = False,
        _snapshot: StateSnapshot | None = None,
        deadline: float | None = None,
        pause_on: PauseSignal | None = None,
        stop_on: PauseSignal | None = None,
        context: object | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamItem]:
        """Async version of ``stream_resume()``.

        Streaming equivalent of ``aresume()`` — accepts a domain ``Event``,
        yields events as they are produced.

        Args:
            value: The domain event to resume with, or a mapping of open
                interrupt ids to answers. A key that names no open interrupt
                raises ``ValueError`` before the graph runs.
            seeds: Optional events that ride in the answer. The paused
                handler stores them, before the answer, when it applies the
                answer, and the next round dispatches them. A stop that cuts
                the replay stores neither. A handler that pauses again stores
                them when it finishes. Used by ``AGUIAdapter`` to route
                ``FrontendStateMutated`` on resume. A paused handler that
                called ``langgraph.types.interrupt()`` in its body cannot take
                them: ``ValueError``. A resume that answers no open interrupt
                cannot take them: ``ValueError``.
            include_reducers: When truthy, yields ``StreamFrame`` tuples
                instead of bare events.  Pass ``True`` for all reducers or
                a list of reducer names for selective inclusion.
            include_llm_tokens: When True, yields ``LLMToken`` and
                ``LLMStreamEnd`` frames for LLM token-level streaming.
            include_custom_events: When True, yields ``CustomEventFrame``
                and ``StateSnapshotFrame`` frames for ``on_custom_event`` payloads
                from LangGraph.
            _snapshot: Private to ``AGUIAdapter``. Do not pass it. It is the
                checkpoint of ``config`` that the adapter loaded for the turn.
                The pending check uses it, so it does not load the checkpoint
                again. With ``include_llm_tokens`` or ``include_custom_events``,
                the reducer seed uses it too.
            deadline: A ``time.monotonic()`` instant. At the first round
                boundary past it, the router emits ``RunPausedOnDeadline``
                and the run ends cleanly. ``None`` (default) disables.
            pause_on: An object with ``is_set()``, for example an
                ``asyncio.Event``. At the first round boundary where
                ``is_set()`` returns ``True``, the router emits
                ``RunPausedOnSignal`` and the run ends cleanly. ``None``
                (default) disables.
            stop_on: An object with ``is_set()``, as :meth:`ainvoke`
                describes it. ``None`` (default) disables.

        Raises:
            TypeError: *pause_on* or *stop_on* is a class, or has no callable
                ``is_set``, or *include_reducers* is a ``str``, or an element
                of *include_reducers* is not a ``str``.
            ValueError: A name in *include_reducers* is not a reducer or a
                ``Derived`` of the graph. It comes before the check that the
                thread is paused, and before the ``on_unresumable`` policy.
        """
        kwargs["context"] = context
        self._require_checkpointer("astream_resume")
        self._require_resume_event(value)
        signals = _RunSignals(deadline=deadline, pause_on=pause_on, stop_on=stop_on)
        signals.refuse_set_stop(kwargs.get("config"))
        self._check_run(kwargs)
        selection = self._topology.select_reducers(include_reducers)
        snapshot = await self._aresume_snapshot(kwargs, _snapshot)
        if not self._resume_is_pending(snapshot):
            # raises for the 'raise' policy; warn/halt return a log to adapt
            log = await self._aapply_unresumable_policy(value, kwargs)
            if self._on_unresumable == "halt":
                latest = log.latest(Unresumable)
                if latest is not None:
                    yield latest
            return
        async for item in self._astream_entry(
            resume_command(self._with_seeds(value, seeds or [], snapshot), snapshot),
            [],
            selection=selection,
            include_llm_tokens=include_llm_tokens,
            include_custom_events=include_custom_events,
            snapshot=snapshot,
            signals=signals.for_resume(snapshot),
            **kwargs,
        ):
            yield item

    async def astream_events(
        self,
        seed: Event | list[Event],
        *,
        include_reducers: bool | list[str] = False,
        include_llm_tokens: bool = False,
        include_custom_events: bool = False,
        _snapshot: StateSnapshot | None = None,
        deadline: float | None = None,
        pause_on: PauseSignal | None = None,
        stop_on: PauseSignal | None = None,
        context: object | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamItem]:
        """Async version of ``stream_events()``.

        Args:
            seed: A single event or list of events to start the graph.
            include_reducers: When truthy, yields ``StreamFrame`` tuples
                instead of bare events.  Pass ``True`` for all reducers or
                a list of reducer names for selective inclusion.
            include_llm_tokens: When True, yields ``LLMToken`` and
                ``LLMStreamEnd`` frames for LLM token-level streaming.
            include_custom_events: When True, yields ``CustomEventFrame``
                and ``StateSnapshotFrame`` frames for ``on_custom_event`` payloads
                from LangGraph.
            _snapshot: Private to ``AGUIAdapter``. Do not pass it. It is the
                checkpoint of ``config`` that the adapter loaded for the turn.
                The check for an open interrupt uses it, so it does not load
                the checkpoint again. With ``include_llm_tokens`` or
                ``include_custom_events``, the reducer seed uses it too.
            deadline: A ``time.monotonic()`` instant. At the first round
                boundary past it, the router emits ``RunPausedOnDeadline``
                and the run ends cleanly. ``None`` (default) disables.
            pause_on: An object with ``is_set()``, for example an
                ``asyncio.Event``. At the first round boundary where
                ``is_set()`` returns ``True``, the router emits
                ``RunPausedOnSignal`` and the run ends cleanly. ``None``
                (default) disables.
            stop_on: An object with ``is_set()``, as :meth:`ainvoke`
                describes it. ``None`` (default) disables.

        Raises:
            TypeError: *pause_on* or *stop_on* is a class, or has no callable
                ``is_set``, or *include_reducers* is a ``str``, or an element
                of *include_reducers* is not a ``str``.
            ValueError: A name in *include_reducers* is not a reducer or a
                ``Derived`` of the graph. It comes before the paused-thread check.
            ThreadPausedError: The thread has an open interrupt.
        """
        kwargs["context"] = context
        signals = _RunSignals(deadline=deadline, pause_on=pause_on, stop_on=stop_on)
        self._check_run(kwargs)
        selection = self._topology.select_reducers(include_reducers)
        snapshot = await self._arefuse_paused(kwargs.get("config"), _snapshot)
        inp = self._prepare_input(seed)
        async for item in self._astream_entry(
            inp,
            inp["events"],
            selection=selection,
            include_llm_tokens=include_llm_tokens,
            include_custom_events=include_custom_events,
            snapshot=snapshot,
            signals=signals,
            **kwargs,
        ):
            yield item
