"""`NamespaceModel` dataclasses, builder, and shared rendering helpers."""

import json as _json
import re
import typing
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

from langgraph_events._event import (
    OUTCOMES_ATTR,
    DomainEvent,
    Event,
    Halted,
    HandlerRaised,
    HandlerRetried,
    IntegrationEvent,
    Interrupted,
    InvariantViolated,
    Resumed,
    SystemEvent,
)
from langgraph_events._event import (
    Command as CommandBase,
)
from langgraph_events._event import (
    Invariant as InvariantBase,
)
from langgraph_events._namespace._smells import (
    emit_command_chain_warnings,
    emit_domain_pattern_warnings,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from langgraph_events._handler import HandlerMeta
    from langgraph_events._inputs import BoundFactory, InputKind
    from langgraph_events._reducer import BaseReducer
    from langgraph_events._reducer import Derived as DerivedValue
    from langgraph_events._retry import RetryPolicy
    from langgraph_events._topology import ReturnInfo


View = Literal["structure", "choreography"]

_NODE_KINDS = frozenset({"reducer", "derived", "run_scoped"})
"""The kinds of input that the mermaid diagram draws as a node."""

_NAMED_KINDS = _NODE_KINDS | {"service"}
"""The kinds of input that a parameter name names."""

# Framework-emitted classes: users don't seed these — the framework writes
# them into the log in response to handler outcomes (exceptions, interrupts,
# invariant violations). They can appear as ``sources`` of flow edges (when a
# reactor subscribes to them and produces something), but they should never
# be classified as seeds.
_FRAMEWORK_EMITTED: tuple[type[Event], ...] = (
    Halted,
    Interrupted,
    Resumed,
    HandlerRaised,
    HandlerRetried,
    InvariantViolated,
)


def _event_label(cls: type) -> str:
    """Short display name for event types in text and choreography diagrams.

    Uses ``cls.__name__`` to match the current mermaid() / describe() output
    and to stay readable in flow diagrams where node identity is already
    anchored by the edge label (the handler name).
    """
    return cls.__name__


def _event_node_id(cls: type) -> str:
    """Mermaid-safe qualname-based node identifier.

    Used by ``_build_node_id_map`` to disambiguate classes whose ``__name__``
    collides across namespaces (e.g. ``Foo.Make.Created`` vs ``Bar.Spawn.Created``)
    — without this, mermaid's flat node-ID space would collapse them into a
    single node.
    """
    return cls.__qualname__.replace("<locals>.", "").replace(".", "_")


def _reducer_node_id(name: str) -> str:
    """Mermaid-safe node ID of a reducer, apart from every event node ID."""
    return "_reducer_" + re.sub(r"\W", "_", name)


def _service_node_id(name: str) -> str:
    """Mermaid-safe node ID of a ``RunScoped`` service."""
    return "_service_" + re.sub(r"\W", "_", name)


def _build_node_id_map(d: NamespaceModel) -> dict[type, str]:
    """Map every renderable class to a mermaid-safe node ID.

    Classes whose ``__name__`` is unique across the model keep that bare
    name as their node ID — preserving terse, readable mermaid output for
    the common case. Classes whose leaf name is shared by 2+ classes
    escalate to ``_event_node_id(cls)`` (qualname-derived, e.g.
    ``Foo_Make_Created``) so mermaid renders them as distinct nodes.

    Display labels are not affected — callers continue to pass
    ``_event_label(cls)`` (the short leaf name) as the node label, since
    the surrounding subgraph cluster already conveys namespace context.

    NOTE: this is qualname-only — two classes in different modules whose
    qualnames also coincide (e.g. two test modules each declaring
    ``_Foo.Build.Created``) would still collide. Use
    ``NamespaceAwareSerde`` if cross-module identity matters at runtime;
    for the diagram, the same-module qualname space has been sufficient
    in practice.
    """
    classes: set[type] = set()

    for e in d.edges:
        classes.add(e.source)
        classes.add(e.target)

    for r in d.reactions:
        if isinstance(r, NamespaceModel.CommandHandler):
            classes.update(r.commands)
        else:
            classes.update(r.subscribes)
        classes.update(r.produces)
        classes.update(r.scatters)

    for ns in d.namespaces.values():
        for cmd in ns.commands.values():
            classes.add(cmd.cls)
            classes.update(cmd.outcomes)
        classes.update(ns.events)

    classes.update(d.integration_events)
    classes.update(d.system_events)

    for inv in d.invariants:
        classes.add(inv.cls)
        classes.update(inv.commands)

    by_name: dict[str, list[type]] = {}
    for cls in classes:
        by_name.setdefault(cls.__name__, []).append(cls)

    return {
        cls: cls.__name__ if len(group) == 1 else _event_node_id(cls)
        for group in by_name.values()
        for cls in group
    }


def _matcher_repr(matcher: object, is_type: bool) -> str:
    if is_type and isinstance(matcher, type):
        return matcher.__name__
    return repr(matcher)


# Short classDef key for the choreography flowchart. Drives both the node
# shape and the fill/stroke palette. Halted nested under a domain gets the
# same amber fill as SystemEvent but a dashed double-outline stroke so
# terminals are visually distinct without stealing red from error flow.
_NODE_CLASS_BASES: tuple[tuple[type, str], ...] = (
    (CommandBase, "cmd"),
    (DomainEvent, "devt"),
    (IntegrationEvent, "intg"),
    (Halted, "halt"),
)


def _node_class(cls: type) -> str:
    """Return the classDef key (``cmd``/``devt``/``intg``/``syst``/``halt``)."""
    for base, cls_key in _NODE_CLASS_BASES:
        if issubclass(cls, base):
            return cls_key
    return "syst"


@dataclass(frozen=True)
class NamespaceModel:
    """Code-derived snapshot of an ``EventGraph``'s namespace model.

    Two lenses:

    - ``view="structure"`` — the **taxonomy** (namespaces → commands → outcomes,
      free-standing DomainEvents, integration and system events). No handlers,
      no edges.
    - ``view="choreography"`` — the **full picture**: taxonomy + command
      handlers + policies + event-to-event edges + seed events. Default.

    "Choreography" is the event-storming term for event-driven flow without
    a central orchestrator — exactly what this library models.

    Rendering::

        d = graph.namespaces()
        d.text()                      # human-readable tree
        d.text(view="structure")      # taxonomy only — no handlers
        d.mermaid()                   # graph LR choreography
        d.json()                      # serializable snapshot

    Data access::

        d.namespaces              # dict[str, NamespaceModel.Namespace]
        d.command_handlers     # tuple[NamespaceModel.CommandHandler, ...]
        d.policies             # tuple[NamespaceModel.Policy, ...]
        d.reactions            # command_handlers + policies
        d.edges                # tuple[NamespaceModel.Edge, ...]
        d.seeds                # tuple[type[Event], ...]
        d.integration_events   # tuple[type[IntegrationEvent], ...]
        d.system_events        # tuple[type[SystemEvent], ...]
        d.reducers             # tuple[NamespaceModel.Reducer, ...]
    """

    # ---- nested types (class-level, not fields) ----

    @dataclass(frozen=True)
    class Namespace:
        """A domain — the grouping for its nested commands and events.

        ``events`` holds any ``Event`` nested in the domain that is not an
        outcome of one of its commands — typically free-standing DomainEvents,
        but also ``Halted`` subtypes nested in the domain for locality.

        ``cls`` is the Namespace class itself, carried so consumers can walk
        the real class body for nested events no handler references. ``None``
        for a namespace reconstructed without one. Deliberately absent from
        ``to_dict()`` / ``json()`` — a class object has no place in a JSON
        snapshot.
        """

        name: str
        commands: dict[str, NamespaceModel.Command]
        events: tuple[type[Event], ...]
        cls: type | None = None

    @dataclass(frozen=True)
    class Command:
        """A command class, plus its outcomes and the handlers that execute it."""

        cls: type[CommandBase]
        outcomes: tuple[type[DomainEvent], ...]
        handlers: tuple[str, ...]

    @dataclass(frozen=True)
    class CommandHandler:
        """A handler that executes a command.

        A handler is classified as a ``CommandHandler`` if any of its
        subscribed event types is a ``Command`` subclass. See the module
        docstring for mixed-subscription semantics.
        """

        name: str
        commands: tuple[type[CommandBase], ...]
        produces: tuple[type[Event], ...]
        scatters: tuple[type[Event], ...]
        raises: tuple[type[Exception], ...]
        invariants: tuple[type[InvariantBase], ...]
        field_matchers: tuple[tuple[str, str], ...]
        retry: RetryPolicy | None
        inline: bool
        side_effect: bool
        has_annotation: bool

    @dataclass(frozen=True)
    class Policy:
        """A handler that reacts to a domain/integration/system event."""

        name: str
        subscribes: tuple[type[Event], ...]
        produces: tuple[type[Event], ...]
        scatters: tuple[type[Event], ...]
        raises: tuple[type[Exception], ...]
        invariants: tuple[type[InvariantBase], ...]
        field_matchers: tuple[tuple[str, str], ...]
        retry: RetryPolicy | None
        side_effect: bool
        has_annotation: bool

    @dataclass(frozen=True)
    class Edge:
        """A directed causal edge: ``source`` → (via reaction) → ``target``."""

        source: type[Event]
        via: str
        target: type[Event]
        kind: Literal["solid", "scatter", "raises", "retry", "framework"]
        causation: Literal["intent", "react", "orchestrate", "chain"] | None = None

    @dataclass(frozen=True)
    class Invariant:
        """An invariant declared by at least one handler.

        Rolled up across the graph: ``commands`` lists every command whose
        handler declares this invariant; ``declared_by`` and ``reactors`` are
        handler names. A reactor is a handler subscribed to
        ``InvariantViolated`` with a pinned ``invariant=`` field matcher.
        """

        cls: type[InvariantBase]
        commands: tuple[type[CommandBase], ...]
        declared_by: tuple[str, ...]
        reactors: tuple[str, ...]

    @dataclass(frozen=True)
    class Reducer:
        """A reducer registered on the graph, and the events it folds.

        ``subscribes`` holds the concrete event classes of this model that the
        reducer folds, resolved from ``event_type``: a base class or a tuple
        resolves to those classes. ``Policy.subscribes`` holds the declared
        types instead. ``subscribes`` is ``None`` when the folds are unknown:
        a ``runtime_checkable`` Protocol with data members can only be matched
        against an event, not a class. ``namespace`` is the name of the
        declaring namespace, or ``None`` for a reducer passed to
        ``EventGraph(reducers=...)``.
        """

        name: str
        subscribes: tuple[type[Event], ...] | None
        namespace: str | None

    @dataclass(frozen=True)
    class Derived:
        """A ``Derived`` registered on the graph, and the inputs it reads.

        A ``Derived`` is not a stored reducer. Its value is computed from
        its inputs. ``inputs`` names each input reducer and each input
        ``Derived``, in the order of its function. ``reads_log`` is ``True``
        when a parameter is annotated with ``EventLog``. ``namespace`` is the
        name of the declaring namespace, or ``None`` for a ``Derived`` passed
        to ``EventGraph(reducers=...)``.
        """

        name: str
        inputs: tuple[str, ...]
        namespace: str | None
        reads_log: bool = False

    @dataclass(frozen=True)
    class Input:
        """One parameter of a ``RunScoped`` factory, and the kind of its input.

        ``kind`` is ``"config"``, ``"context"``, ``"store"``, ``"log"``,
        ``"reflection"``, ``"reducer"``, ``"derived"``, ``"service"`` for a
        plain service, or ``"run_scoped"`` for another ``RunScoped`` service.
        """

        name: str
        kind: InputKind

        @property
        def label(self) -> str:
            """The parameter name for an input that a name names, else the
            kind."""
            return self.name if self.kind in _NAMED_KINDS else self.kind

    @dataclass(frozen=True)
    class RunScoped:
        """A ``RunScoped`` service of an ``EventGraph``, and the inputs that
        its factory reads, in signature order.

        A topology has no services, so only ``EventGraph.namespaces()``
        lists them.
        """

        name: str
        inputs: tuple[NamespaceModel.Input, ...]

        @property
        def reads(self) -> tuple[str, ...]:
            """The names of the stored reducers, the ``Derived`` values and
            the other ``RunScoped`` services that the factory reads."""
            return tuple(i.name for i in self.inputs if i.kind in _NODE_KINDS)

        @classmethod
        def of(cls, factory: BoundFactory) -> NamespaceModel.RunScoped:
            return cls(
                factory.name,
                tuple(NamespaceModel.Input(p.name, p.kind) for p in factory.params),
            )

    @dataclass(frozen=True)
    class Focus:
        """The part of the model that ``mermaid(focus=...)`` draws.

        Each field names items of one kind: namespaces, reactions (handler
        names), reducers or nodes. A node is an event, command or invariant
        qualname. ``nodes`` is the last field, so the positional order of
        earlier releases stays valid. A field can take one string or any
        iterable of strings. The diagram draws the selected items, every edge
        that touches one, and the nodes at both ends of those edges. A node
        that is not selected is drawn as context.
        """

        namespaces: tuple[str, ...] = ()
        reactions: tuple[str, ...] = ()
        reducers: tuple[str, ...] = ()
        nodes: tuple[str, ...] = ()

        def __post_init__(self) -> None:
            for kind in ("namespaces", "reactions", "reducers", "nodes"):
                names = getattr(self, kind)
                if isinstance(names, str):
                    names = (names,)
                if (
                    names is None
                    or isinstance(names, (bytes, bytearray))
                    or not all(isinstance(name, str) for name in names)
                ):
                    raise TypeError(
                        f"Focus {kind} names must be str, got {names!r}. Pass one "
                        f"name or an iterable of names."
                    )
                object.__setattr__(self, kind, tuple(sorted(set(names))))
            if not (self.namespaces or self.nodes or self.reactions or self.reducers):
                raise ValueError(
                    "Focus selects nothing. Name at least one namespace, "
                    "node, reaction or reducer."
                )

    # ---- fields ----

    namespaces: dict[str, NamespaceModel.Namespace]
    integration_events: tuple[type[IntegrationEvent], ...]
    system_events: tuple[type[SystemEvent], ...]
    command_handlers: tuple[NamespaceModel.CommandHandler, ...]
    policies: tuple[NamespaceModel.Policy, ...]
    edges: tuple[NamespaceModel.Edge, ...]
    seeds: tuple[type[Event], ...]
    invariants: tuple[NamespaceModel.Invariant, ...]
    reducers: tuple[NamespaceModel.Reducer, ...] = ()
    derived: tuple[NamespaceModel.Derived, ...] = ()
    run_scoped: tuple[NamespaceModel.RunScoped, ...] = ()

    # ---- derived accessors ----

    @property
    def reactions(self) -> tuple[Reaction, ...]:
        """``command_handlers`` + ``policies``, in registration order."""
        return (*self.command_handlers, *self.policies)

    # ---- builder (internal) ----

    @classmethod
    def _build(
        cls,
        handler_metas: list[HandlerMeta],
        return_info: dict[str, ReturnInfo],
        reducers: Iterable[BaseReducer] = (),
        derived: Iterable[DerivedValue[Any]] = (),
    ) -> NamespaceModel:
        model = _build_domain_model(handler_metas, return_info)
        return replace(
            model,
            reducers=_model_reducers(model, reducers),
            derived=tuple(
                NamespaceModel.Derived(
                    name=d.name,
                    inputs=d.inputs,
                    namespace=getattr(d.namespace, "__namespace_name__", None),
                    reads_log=d.reads_log,
                )
                for d in derived
            ),
        )

    # ---- renderers ----

    def text(self, view: View = "choreography") -> str:
        """Render a human-readable tree."""
        from langgraph_events._namespace._text import (  # noqa: PLC0415
            render_text_choreography,
            render_text_structure,
        )

        if view == "structure":
            return render_text_structure(self)
        if view == "choreography":
            return render_text_choreography(self)
        raise ValueError(
            f"Unknown view {view!r}; expected 'structure' or 'choreography'"
        )

    def mermaid(
        self,
        *,
        namespace_order: Literal["affinity", "alphabetical"] = "affinity",
        reactor_hub_min: int | None = None,
        focus: NamespaceModel.Focus | Mapping[str, Any] | None = None,
        show_raises: bool = True,
        notes: Mapping[str, object] | None = None,
        muted: Iterable[str] = (),
    ) -> str:
        """Render the unified choreography mermaid diagram.

        Shows handler-driven flow edges plus dashed ownership arrows for
        any command→outcome pair that isn't already linked by flow — so
        declared outcomes always appear connected to their command, even
        when produced indirectly via a policy reacting to an intermediate
        event.

        ``namespace_order`` controls how subgraph clusters are sequenced:

        - ``"affinity"`` (default) — cluster heavily-connected namespaces
          adjacent using a greedy nearest-neighbor walk. Reduces long
          cross-cluster arrow crossings in graphs with many namespaces.
        - ``"alphabetical"`` — preserve the original alphabetical order.
          Use when stable byte-for-byte output matters (e.g. snapshot
          tests pinned before the affinity default landed).

        ``reactor_hub_min`` opts in to **hub-style fanout rendering**.

        - ``None`` (default) — flat fanout: each ``(source, handler) →
          target`` becomes its own labelled edge.
        - ``int N`` — when a single ``(source, handler)`` pair produces
          ``≥ N`` solid-or-scatter targets, replace the flat fanout with a
          hub: emit one labelled hub node per qualifying pair (label = the
          handler name, shape = small circle, ``classDef hub``) inside the
          source's subgraph; route ``Source --> Hub`` (solid, no label) and
          ``Hub --> Target`` for each target, preserving the original
          per-target arrow style (solid or scatter). Useful for tracing in
          large graphs: the handler name appears once at the dispatch
          point instead of repeated on every fanout edge. Invariant-gated
          reactors and ``raises`` edges are not hubbed (the invariant
          chain already concentrates dispatch and ``raises`` is a single
          error path).

        ``focus`` opts in to a **partial diagram**. Pass a
        :class:`NamespaceModel.Focus`, or a mapping of its fields such as
        JSON gives, that names namespaces, nodes, reactions or reducers.
        Valid names are ``list(model.namespaces)``, event, command or
        invariant qualnames, ``[r.name for r in model.reactions]`` and
        ``[r.name for r in model.reducers]``. A node is an event, command or
        invariant qualname: a selected command draws the edges of its inline
        handler, which has no node of its own. A reducer name or an inline handler
        name in ``nodes`` raises ``ValueError`` that gives the key to use.
        A focus on an event or a command lists its side-effect handlers in
        the footer. The diagram draws:

        - every node of a selected namespace, each selected node and each
          selected reducer
        - every edge that has one end selected, or that a selected
          reaction draws. The solid edges of a selected reaction, and of
          the inline handler of a selected command, are thick arrows
        - the nodes at both ends of those edges, dimmed as context
        - every other edge between two drawn nodes, except a ``folds`` or
          ``raises`` edge whose two ends are context
        - with ``reactor_hub_min``, the other half of a hub edge that has
          one end selected, or that a selected reaction draws: every edge
          out of a hub that such an edge enters, and the edge into a hub
          that such an edge leaves. An edge added this way adds no further
          edge, so a focus on one target of a hub draws the edge into the
          hub but not its other targets

        A box is titled "(context)" when it holds no selected node. A focused
        diagram draws no entry arrows: an entry point is a fact about the
        whole graph, not about one part of it. An unknown name raises
        ``ValueError`` that gives the nearest valid name. An empty
        ``Focus()`` raises too: an empty drawing would state nothing.

        ``show_raises=False`` hides the ``(raises)`` edges, and any node that
        only those edges reach. A node that stays drawn says that its raises
        edges are hidden.

        ``notes`` adds lines under a label, one per line of the note. A key
        is an event qualname, as in :meth:`json`, a reducer name, or a
        reaction name: a reaction's note goes under the label of each of its
        edges. Every ``Cause.via`` of an event log is a valid key: a policy
        by its reaction name, an inline command handler by its command
        qualname. A note can be any value, written as text. The renderer
        writes each Mermaid-special character as an entity code. A key that
        names nothing raises ``ValueError`` that lists the valid keys.
        A reducer or a ``Derived`` whose name is the qualname of a node of
        the model raises ``ValueError``, whatever the focus.

        ``muted`` fades the nodes and the reaction edges it names, with the
        same keys as ``notes``. A client can mark a part of the graph that it
        does not use.

        A reducer whose ``subscribes`` is ``None`` draws with the line
        "folds: unknown" and no ``folds`` edge.
        """
        from langgraph_events._namespace._mermaid import (  # noqa: PLC0415
            render_mermaid_choreography,
        )

        return render_mermaid_choreography(
            self,
            namespace_order=namespace_order,
            reactor_hub_min=reactor_hub_min,
            focus=self.Focus(**focus) if isinstance(focus, Mapping) else focus,
            show_raises=show_raises,
            notes=notes,
            muted=muted,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict representation.

        Event/Exception/Command classes are encoded as their qualnames.
        """
        from langgraph_events._namespace._json import encode_model  # noqa: PLC0415

        return encode_model(self)

    def json(self, *, indent: int | None = 2) -> str:
        """Return a JSON string of the model."""
        return _json.dumps(self.to_dict(), indent=indent)


type Reaction = NamespaceModel.CommandHandler | NamespaceModel.Policy
"""A ``CommandHandler`` or ``Policy`` — the two shapes returned by
``NamespaceModel.reactions``."""


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------


def _namespace_entry(
    namespaces: dict[str, dict[str, Any]], name: str, event_type: type
) -> dict[str, Any]:
    """Bucket for *name*, recording the owning Namespace class on first sight.

    The class comes off the event's ``__namespace_cls__`` stamp rather than a
    global lookup, so a model built from one graph's handlers never resolves a
    same-named namespace belonging to another (#148).
    """
    entry = namespaces.setdefault(name, {"commands": {}, "events": [], "cls": None})
    if entry["cls"] is None:
        entry["cls"] = getattr(event_type, "__namespace_cls__", None)
    return entry


def _classify_event_bucket(  # noqa: PLR0911, PLR0912
    event_type: type[Event],
    namespaces: dict[str, dict[str, Any]],
    integration: list[type[IntegrationEvent]],
    system: list[type[SystemEvent]],
    seen: set[type[Event]],
) -> None:
    """Sort *event_type* into domain / integration / system buckets.

    Rule: if ``__namespace__`` is set, namespace membership wins regardless of
    whether the event inherits ``DomainEvent``, ``Halted``, or any other
    branch. This lets users nest e.g. ``class Blocked(Halted)`` inside a
    namespace for locality without having it drift into the system bucket.

    ``namespaces`` is a mutable intermediate dict keyed by namespace name; each
    value is ``{"commands": {cmd_name: {"type": cls, "outcomes": [...]}},
    "events": [Event, ...]}``.
    """
    if event_type in seen:
        return
    seen.add(event_type)
    if not isinstance(event_type, type):
        return

    if issubclass(event_type, CommandBase):
        namespace_name = getattr(event_type, "__namespace__", None)
        if namespace_name is None:
            return
        entry = _namespace_entry(namespaces, namespace_name, event_type)
        cmd_entry = entry["commands"].setdefault(
            event_type.__name__, {"type": event_type, "outcomes": []}
        )
        cmd_entry["type"] = event_type
        outcomes_union = getattr(event_type, OUTCOMES_ATTR, None)
        if outcomes_union is not None:
            args = typing.get_args(outcomes_union) or (outcomes_union,)
            for t in args:
                if (
                    isinstance(t, type)
                    and issubclass(t, Event)
                    and t not in cmd_entry["outcomes"]
                ):
                    cmd_entry["outcomes"].append(t)
        return

    if issubclass(event_type, DomainEvent):
        namespace_name = getattr(event_type, "__namespace__", None)
        if namespace_name is None:
            return
        entry = _namespace_entry(namespaces, namespace_name, event_type)
        cmd = getattr(event_type, "__command__", None)
        if cmd is not None:
            cmd_entry = entry["commands"].setdefault(
                cmd.__name__, {"type": cmd, "outcomes": []}
            )
            if event_type not in cmd_entry["outcomes"]:
                cmd_entry["outcomes"].append(event_type)
        elif event_type not in entry["events"]:
            entry["events"].append(event_type)
        return

    # Non-DomainEvent event nested in a Namespace (e.g. Halted subtype): domain
    # membership beats IntegrationEvent/SystemEvent classification.
    namespace_name = getattr(event_type, "__namespace__", None)
    if namespace_name is not None:
        entry = _namespace_entry(namespaces, namespace_name, event_type)
        if event_type not in entry["events"]:
            entry["events"].append(event_type)
        return

    if issubclass(event_type, IntegrationEvent):
        if event_type not in integration:
            integration.append(event_type)
        return

    if issubclass(event_type, SystemEvent):
        if event_type not in system:
            system.append(event_type)


def _edge_causation(
    is_inline: bool, target: type[Event]
) -> Literal["intent", "react", "orchestrate", "chain"] | None:
    """Causal role of a solid/scatter edge.

    Only the domain axis is classified: a ``Command`` or ``DomainEvent``
    target. Boundary-crossing targets (``IntegrationEvent`` / ``SystemEvent``)
    carry no domain causation and stay ``None`` — same as raises/framework
    edges, which never call this.
    """
    is_cmd = isinstance(target, type) and issubclass(target, CommandBase)
    is_devt = isinstance(target, type) and issubclass(target, DomainEvent)
    if is_inline:
        if is_cmd:
            return "chain"
        if is_devt:
            return "intent"
    else:
        if is_cmd:
            return "orchestrate"
        if is_devt:
            return "react"
    return None


def _build_domain_model(  # noqa: PLR0912
    handler_metas: list[HandlerMeta],
    return_info: dict[str, ReturnInfo],
) -> NamespaceModel:
    namespace_raw: dict[str, dict[str, Any]] = {}
    integration: list[type[IntegrationEvent]] = []
    system: list[type[SystemEvent]] = []
    seen: set[type[Event]] = set()

    command_handlers: list[NamespaceModel.CommandHandler] = []
    policies: list[NamespaceModel.Policy] = []
    edges: list[NamespaceModel.Edge] = []

    command_to_handler_names: dict[type[CommandBase], list[str]] = {}

    any_produces_interrupted = False
    any_subscribes_resumed = False

    for meta in handler_metas:
        info = return_info[meta.name]

        # Classify all subscribed events into taxonomy buckets.
        for et in meta.event_types:
            _classify_event_bucket(et, namespace_raw, integration, system, seen)
        for et in info.event_types:
            _classify_event_bucket(et, namespace_raw, integration, system, seen)
        for et in info.scatter_types:
            _classify_event_bucket(et, namespace_raw, integration, system, seen)

        if info.has_interrupted:
            any_produces_interrupted = True
        if any(issubclass(t, Resumed) for t in meta.event_types):
            any_subscribes_resumed = True

        is_command_handler = any(
            isinstance(t, type) and issubclass(t, CommandBase) for t in meta.event_types
        )
        side_effect = not info.event_types and not info.scatter_types
        invariants = tuple(cls for cls, _fn in meta.invariants)
        field_matchers = tuple(
            (fname, _matcher_repr(matcher, is_type))
            for fname, matcher, is_type in meta.field_matchers
        )

        if is_command_handler:
            cmds = tuple(
                t
                for t in meta.event_types
                if isinstance(t, type) and issubclass(t, CommandBase)
            )
            ch = NamespaceModel.CommandHandler(
                name=meta.name,
                commands=cmds,
                produces=tuple(info.event_types),
                scatters=tuple(info.scatter_types),
                raises=tuple(meta.raises),
                invariants=invariants,
                field_matchers=field_matchers,
                retry=meta.retry,
                inline=getattr(meta.fn, "_inline_command", None) is not None,
                side_effect=side_effect,
                has_annotation=info.has_annotation,
            )
            command_handlers.append(ch)
            # Inline handler names carry no value on the command
            # back-reference: the command IS the handler's identity, and
            # the positional dedup suffix (handle_2, …) only churns. The
            # fact that the command has an inline handler stays recoverable
            # from ``command_handlers`` (inline=True). External handler
            # names are real information and are listed. See #108.
            if not ch.inline:
                for cmd in cmds:
                    command_to_handler_names.setdefault(cmd, []).append(meta.name)
        else:
            policy = NamespaceModel.Policy(
                name=meta.name,
                subscribes=tuple(meta.event_types),
                produces=tuple(info.event_types),
                scatters=tuple(info.scatter_types),
                raises=tuple(meta.raises),
                invariants=invariants,
                field_matchers=field_matchers,
                retry=meta.retry,
                side_effect=side_effect,
                has_annotation=info.has_annotation,
            )
            policies.append(policy)

        edges.extend(_reaction_edges(meta, info))

    # Framework Interrupted → Resumed edge (exists iff both halves appear).
    if any_produces_interrupted and any_subscribes_resumed:
        edges.append(
            NamespaceModel.Edge(
                source=Interrupted, via="framework", target=Resumed, kind="framework"
            )
        )

    # Freeze domains into nested dataclass form, attaching handler names.
    namespaces: dict[str, NamespaceModel.Namespace] = {}
    for namespace_name, raw in namespace_raw.items():
        commands: dict[str, NamespaceModel.Command] = {}
        for cmd_name, cmd_raw in raw["commands"].items():
            cmd_type = cmd_raw["type"]
            commands[cmd_name] = NamespaceModel.Command(
                cls=cmd_type,
                outcomes=tuple(cmd_raw["outcomes"]),
                handlers=tuple(command_to_handler_names.get(cmd_type, [])),
            )
        namespaces[namespace_name] = NamespaceModel.Namespace(
            name=namespace_name,
            commands=commands,
            events=tuple(raw["events"]),
            cls=raw["cls"],
        )

    # Seed events: sources that never appear as targets, excluding
    # framework-emitted classes (users don't seed InvariantViolated etc.).
    sources = {e.source for e in edges}
    targets = {e.target for e in edges}
    seeds = tuple(
        sorted(
            (s for s in sources - targets if not issubclass(s, _FRAMEWORK_EMITTED)),
            key=_event_label,
        )
    )

    invariants_rolled = _rollup_invariants(command_handlers, policies)

    model = NamespaceModel(
        namespaces=namespaces,
        integration_events=tuple(integration),
        system_events=tuple(system),
        command_handlers=tuple(command_handlers),
        policies=tuple(policies),
        edges=tuple(edges),
        seeds=seeds,
        invariants=invariants_rolled,
    )

    emit_domain_pattern_warnings(model)
    emit_command_chain_warnings(model)

    return model


def _reaction_edges(meta: HandlerMeta, info: ReturnInfo) -> list[NamespaceModel.Edge]:
    """Every edge one reaction contributes, from each event it subscribes to.

    Solid for declared returns, scatter for ``Scatter[X]``, a ``raises`` edge
    to ``HandlerRaised``, and — when the handler declares a retry policy that
    emits — a ``retry`` edge to ``HandlerRetried``. Owning all four here is
    what lets text, json, and mermaid render them without any per-renderer
    special-casing.

    ``meta.fn`` is the producing handler, so the inline/reactor split for
    causation needs no name map.
    """
    is_inline = getattr(meta.fn, "_inline_command", None) is not None

    # Two families, differing only in whether the edge carries a causal role.
    # What the handler *returns* does; the framework signals it can *trigger*
    # do not — nobody chose to produce a HandlerRaised. One raises edge per
    # declared exception (renderers dedupe); at most one retry edge.
    produced: list[tuple[type[Event], Literal["solid", "scatter"]]] = [
        *((tgt, "solid") for tgt in info.event_types),
        *((tgt, "scatter") for tgt in info.scatter_types),
    ]
    signals: list[tuple[type[Event], Literal["raises", "retry"]]] = [
        (HandlerRaised, "raises") for _exc in meta.raises
    ]
    # A retry policy that emits puts ``HandlerRetried`` in the log, so the
    # model owes it a producer — otherwise a reactor on ``HandlerRetried``
    # renders as a source with no inbound edge (#132). ``observe="log"`` /
    # ``"silent"`` never reach the log, so they get no edge: the diagram
    # tracks what the log will actually contain, not what was merely
    # declared. The cost of that choice is a diagram that shifts with an
    # observability setting.
    if meta.retry is not None and meta.retry.observe == "emit":
        signals.append((HandlerRetried, "retry"))

    out: list[NamespaceModel.Edge] = []
    for src_type in meta.event_types:
        for tgt, produced_kind in produced:
            out.append(
                NamespaceModel.Edge(
                    source=src_type,
                    via=meta.name,
                    target=tgt,
                    kind=produced_kind,
                    causation=_edge_causation(is_inline, tgt),
                )
            )
        for tgt, signal_kind in signals:
            out.append(
                NamespaceModel.Edge(
                    source=src_type, via=meta.name, target=tgt, kind=signal_kind
                )
            )
    return out


def _rollup_invariants(
    command_handlers: list[NamespaceModel.CommandHandler],
    policies: list[NamespaceModel.Policy],
) -> tuple[NamespaceModel.Invariant, ...]:
    """Roll per-handler invariant declarations into first-class nodes.

    One entry per unique ``Invariant`` subclass. Declaration order follows
    the first handler that declared each class. Reactors are policies
    subscribed to ``InvariantViolated`` with a pinned ``invariant=`` type
    matcher; the matcher string was normalised by ``_matcher_repr`` to the
    matcher class's ``__name__`` — we match on that.
    """
    commands_by_cls: dict[type[InvariantBase], list[type[CommandBase]]] = {}
    declared_by_cls: dict[type[InvariantBase], list[str]] = {}
    order: list[type[InvariantBase]] = []

    for ch in command_handlers:
        for inv_cls in ch.invariants:
            if inv_cls not in declared_by_cls:
                order.append(inv_cls)
                declared_by_cls[inv_cls] = []
                commands_by_cls[inv_cls] = []
            if ch.name not in declared_by_cls[inv_cls]:
                declared_by_cls[inv_cls].append(ch.name)
            for cmd in ch.commands:
                if cmd not in commands_by_cls[inv_cls]:
                    commands_by_cls[inv_cls].append(cmd)

    reactors_by_name: dict[str, list[str]] = {}
    for p in policies:
        if not any(
            isinstance(sub, type) and issubclass(sub, InvariantViolated)
            for sub in p.subscribes
        ):
            continue
        for fname, repr_ in p.field_matchers:
            if fname == "invariant":
                reactors_by_name.setdefault(repr_, []).append(p.name)

    return tuple(
        NamespaceModel.Invariant(
            cls=inv_cls,
            commands=tuple(commands_by_cls[inv_cls]),
            declared_by=tuple(declared_by_cls[inv_cls]),
            reactors=tuple(reactors_by_name.get(inv_cls.__name__, ())),
        )
        for inv_cls in order
    )


def _folded(
    reducer: BaseReducer, classes: Iterable[type]
) -> tuple[type[Event], ...] | None:
    """The classes of *classes* that *reducer* folds, or ``None`` if unknown.

    A ``runtime_checkable`` Protocol with data members cannot be checked
    with ``issubclass``, only with an event. Its folds are then unknown.
    """
    owner = reducer.namespace
    folded = []
    for cls in classes:
        try:
            matches = issubclass(cls, reducer.event_type)
        except TypeError:
            return None
        if matches and (
            owner is None or getattr(cls, "__namespace_cls__", None) is owner
        ):
            folded.append(cls)
    return tuple(folded)


def _model_reducers(
    model: NamespaceModel, reducers: Iterable[BaseReducer]
) -> tuple[NamespaceModel.Reducer, ...]:
    classes = sorted(_build_node_id_map(model), key=lambda c: c.__qualname__)
    return tuple(
        NamespaceModel.Reducer(
            name=r.name,
            subscribes=_folded(r, classes),
            namespace=getattr(r.namespace, "__namespace_name__", None),
        )
        for r in reducers
    )
