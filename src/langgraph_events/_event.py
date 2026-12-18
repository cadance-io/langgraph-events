"""Event base class and built-in special events."""

import annotationlib
import dataclasses
import functools
import inspect
import operator
import types
import typing
import weakref
from dataclasses import fields as dc_fields
from typing import TYPE_CHECKING, Any, ClassVar, dataclass_transform

if TYPE_CHECKING:
    from collections.abc import Callable

    from langchain_core.messages import BaseMessage, SystemMessage


OUTCOMES_ATTR = "Outcomes"
"""Public attribute name attached to ``Command`` subclasses by
``_attach_command_outcomes`` — the union (or single class) of nested
``DomainEvent`` outcomes. Referenced wherever we need to skip this alias
during ``__dict__`` walks (it shares a class object with a directly-nested
DomainEvent for single-outcome Commands) or look it up by attribute access."""


@dataclass_transform(frozen_default=True)
class Event:
    """Internal base class for all events.

    Not intended for direct subclassing — use ``DomainEvent``,
    ``IntegrationEvent`` or ``Command``, and compose with ``MessageEvent``
    when needed.  Direct subclassing raises ``TypeError``.

    Valid as a type annotation (``event: Event``) and as a reducer
    filter (``event_type=Event`` catches all events).
    """

    def __init_subclass__(
        cls, *, _event_base: bool = False, _abstract: bool = False, **kwargs: Any
    ) -> None:
        super().__init_subclass__(**kwargs)
        setattr(cls, _ABSTRACT_ATTR, _abstract)
        if "__dataclass_fields__" not in cls.__dict__:
            dataclasses.dataclass(frozen=True)(cls)
        if Event in cls.__bases__ and not _event_base:
            raise TypeError(
                f"{cls.__name__!r} subclasses Event directly. Use one of: "
                f"DomainEvent (inside Namespace/Command), IntegrationEvent "
                f"(cross-boundary facts), Command (inside Namespace), or "
                f"compose with MessageEvent."
            )

    def __new__(cls, *args: object, **kwargs: object) -> Event:
        if is_abstract_event(cls):
            raise TypeError(_abstract_message(cls))
        return super().__new__(cls)

    def _collect_into(
        self,
        new_events: list[Event],
        interrupt_fn: Callable[[Event], object],
    ) -> None:
        """Append this result to *new_events*.

        Framework-internal — overridden by ``Interrupted`` and ``Scatter``.
        """
        new_events.append(self)


_ABSTRACT_ATTR = "__lge_abstract__"
"""Set on every ``Event`` subclass by ``Event.__init_subclass__``, from its
``_abstract=`` class keyword. Read via ``__dict__`` so a subclass never
inherits it: a class is abstract only when it declares ``_abstract=True``."""

setattr(Event, _ABSTRACT_ATTR, True)


def is_abstract_event(cls: type) -> bool:
    """``True`` when *cls* names no concrete event, so it cannot be built.

    An abstract event class can still be matched, subscribed to, and used
    in a plain return annotation. Code builds one of its concrete
    subclasses instead. ``Scatter[...]`` refuses it at graph build.
    """
    return bool(cls.__dict__.get(_ABSTRACT_ATTR, False))


def _concrete_subclasses(cls: type) -> list[type]:
    """The nearest concrete descendants of *cls*, in definition order."""
    found: list[type] = []
    for sub in cls.__subclasses__():
        if is_abstract_event(sub):
            found.extend(c for c in _concrete_subclasses(sub) if c not in found)
        elif sub not in found:
            found.append(sub)
    return found


def _abstract_message(cls: type) -> str:
    names = [c.__qualname__ for c in _concrete_subclasses(cls)]
    shown = ", ".join(names[:5]) + (", ..." if len(names) > 5 else "")
    return (
        f"{cls.__qualname__} is abstract. Build one of its concrete "
        f"subclasses: {shown or 'none is defined yet'}."
    )


_FINALIZED_ATTR = "__lge_namespace_finalized__"
"""Marker set on a Namespace at the point ``__init_subclass__`` reaches the
stamping passes — the same point the old process-global registry recorded the
class, so ``on_namespace_finalize`` fires immediately from exactly where it
always did. Not a claim that stamping has finished: it has not. Read via
``__dict__`` so subclasses never inherit it."""


_NAMESPACE_FINALIZE_CALLBACKS: weakref.WeakKeyDictionary[
    type, list[Callable[[type, type], None]]
] = weakref.WeakKeyDictionary()
"""Per-class queues of callbacks to fire when the enclosing Namespace's
``__init_subclass__`` finishes. Populated by ``on_namespace_finalize`` and
drained inside ``Namespace.__init_subclass__``."""


def on_namespace_finalize(cls: type, callback: Callable[[type, type], None]) -> None:
    """Schedule *callback* to fire once *cls*'s enclosing Namespace finalizes.

    Useful for class decorators that need post-body work — e.g. calling
    ``typing.get_type_hints()`` on annotations that reference siblings inside
    the same Namespace body. Forward references to siblings can't resolve
    while the enclosing class body is still being evaluated; this hook lets
    decorators defer that work until the Namespace's ``__init_subclass__``
    completes (after ``_stamp_nested_namespace`` and
    ``_attach_command_outcomes``).

    The callback is invoked as ``callback(cls, namespace_cls)`` — the second
    arg is the enclosing Namespace class, so decorators can resolve sibling
    references via ``vars(namespace_cls)`` without touching private state.
    Multiple callbacks for the same class fire in registration order.

    "Already finalized" is read from a marker set inside
    ``Namespace.__init_subclass__`` via ``__dict__`` rather than ``getattr``,
    so a child Namespace mid-definition does not inherit its parent's marker
    and fire callbacks early.

    If the enclosing Namespace has *already* finalized when this hook is
    called (e.g. a decorator applied post-hoc to an existing class), the
    callback fires immediately rather than queueing into a slot that will
    never drain.
    """
    namespace_cls = getattr(cls, "__namespace_cls__", None)
    if namespace_cls is not None and namespace_cls.__dict__.get(_FINALIZED_ATTR):
        callback(cls, namespace_cls)
        return
    _NAMESPACE_FINALIZE_CALLBACKS.setdefault(cls, []).append(callback)


def _stamp_namespace(cls: type, namespace_cls: type) -> None:
    """Record the owning namespace on *cls*, as both a name and a class.

    The two stamps are always written together and never separately: the name
    is what renderers and the model group by, the class is what reducer
    discovery and reflection resolve through. Letting them drift would make a
    graph silently attribute an event to a different namespace of the same
    name.
    """
    cls.__namespace__ = namespace_cls.__name__  # type: ignore[attr-defined]
    cls.__namespace_cls__ = namespace_cls  # type: ignore[attr-defined]


def _iter_nested_events(container: type, *, recurse_commands: bool) -> list[type]:
    """Every ``Event`` subclass nested directly under *container*, in
    declaration order.

    The framework's single notion of "events nested under a namespace":
    callers that walk a Namespace/Command body for nested events go through
    here so they stay in sync. Skips the ``Outcomes`` alias on Commands —
    for single-outcome Commands it points at the same class object as a
    directly-nested DomainEvent, so yielding it would re-visit. With
    ``recurse_commands`` the walk descends into nested Commands so
    DomainEvents declared inside a Command are reached.
    """
    out: list[type] = []
    for name, attr in container.__dict__.items():
        if name == OUTCOMES_ATTR:
            continue
        if not isinstance(attr, type) or not issubclass(attr, Event):
            continue
        out.append(attr)
        if recurse_commands and issubclass(attr, Command):
            out.extend(_iter_nested_events(attr, recurse_commands=True))
    return out


def _drain_namespace_finalize(container: type, namespace_cls: type) -> None:
    """Fire callbacks queued for any nested ``Event`` class under *container*.

    Walks every ``Event`` subclass (Commands and DomainEvents), descending
    into Commands so callbacks registered on DomainEvents nested inside a
    Command fire after the enclosing Namespace finalizes. ``namespace_cls``
    stays fixed across recursion — it is always the outermost Namespace
    whose ``__init_subclass__`` triggered the drain.
    """
    for attr in _iter_nested_events(container, recurse_commands=True):
        callbacks = _NAMESPACE_FINALIZE_CALLBACKS.pop(attr, None)
        if callbacks:
            for cb in callbacks:
                cb(attr, namespace_cls)


def _iter_nested_outcomes(cmd: type) -> list[type[DomainEvent]]:
    """``DomainEvent`` classes directly nested under *cmd*.

    Excludes the synthesized or user-declared ``Outcomes`` alias — for
    single-outcome Commands it shares the same class object as the real
    nested outcome, and for unions it is a ``UnionType`` not a class.
    Single source of truth for outcome enumeration.
    """
    return [
        t
        for t in _iter_nested_events(cmd, recurse_commands=False)
        if issubclass(t, DomainEvent)
    ]


class Namespace:
    """Namespace for a group of related commands and events.

    Subclasses act as namespaces for nested ``Command`` and ``DomainEvent``
    classes. The class name becomes the domain's identifier, used by
    introspection and for stamping ``__namespace__`` on nested commands and
    events.

    Example::

        class Order(Namespace):
            class Place(Command):
                customer_id: str

                class Placed(DomainEvent):
                    order_id: str
    """

    __namespace_name__: ClassVar[str]
    __reducers__: ClassVar[tuple[Any, ...]]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # Subclassing one Namespace from another was never a designed
        # capability — it fell out of the MRO walk that collects declarative
        # reducers, and only reducers ever inherited. Nested commands and
        # events did not, which left a child namespace quietly incomplete:
        # its inherited commands skipped by ``EventGraph.from_namespaces``
        # and its inherited events outside a serde's scope, reviving by
        # import and so bleeding across engine lifetimes (#148, #150).
        # Deprecated in 0.27.0, removed here. A non-Namespace mixin is
        # unaffected — that is composition, not a second namespace.
        inherited = [
            base
            for base in cls.__bases__
            if base is not Namespace
            and isinstance(base, type)
            and issubclass(base, Namespace)
        ]
        if inherited:
            names = ", ".join(b.__name__ for b in inherited)
            raise TypeError(
                f"Namespace subclassing is not supported: {cls.__name__!r} "
                f"inherits from {names}. Only reducers ever inherited, which "
                f"left the child incomplete for graph building and serde "
                f"scoping. Declare each namespace independently; to share a "
                f"reducer, declare it free-standing (no owning namespace) "
                f"and pass it via `reducers=[...]`."
            )
        cls.__namespace_name__ = cls.__name__
        cls.__reducers__ = _collect_namespace_reducers(cls)
        # Marks the point from which ``on_namespace_finalize`` fires callbacks
        # immediately instead of queueing them. Set before the stamping passes
        # below, matching the sequence callers have always observed.
        setattr(cls, _FINALIZED_ATTR, True)
        # Second-pass stamp: DomainEvents nested inside a Command have their
        # __namespace__ left as None by the metaclass (Command.__namespace__ isn't
        # known at that point). Fill them in now.
        _stamp_nested_namespace(cls, cls)
        _attach_command_outcomes(cls)
        _drain_namespace_finalize(cls, cls)


def _collect_namespace_reducers(cls: type) -> tuple[Any, ...]:
    """Walk the MRO and collect declarative reducers and ``Derived`` values
    from class bodies.

    Namespaces cannot inherit from one another, so the walk only ever reaches
    *cls* itself and any non-Namespace mixins it composes. Dedup by name.
    Runtime import of ``BaseReducer`` to avoid module-level circular
    dependency with ``_reducer``.
    """
    from langgraph_events._reducer import BaseReducer, Derived  # noqa: PLC0415

    collected: list[Any] = []
    seen_names: set[str] = set()
    for klass in cls.__mro__[:-1]:
        for attr in klass.__dict__.values():
            if isinstance(attr, (BaseReducer, Derived)) and attr.name not in seen_names:
                collected.append(attr)
                seen_names.add(attr.name)
    return tuple(collected)


def _attach_command_outcomes(namespace_cls: type) -> None:
    """For each nested ``Command``, expose ``cmd.Outcomes`` — the union of
    its nested ``DomainEvent`` classes.

    - Zero outcomes: no attribute added.
    - One outcome: ``Outcomes`` is that class.
    - Multiple outcomes: ``Outcomes`` is a ``types.UnionType`` (``A | B | ...``).
    - User already declared ``Outcomes`` in the class body: validated for drift
      against the nested outcomes; left in place if consistent.
    """
    for cmd in namespace_cls.__dict__.values():
        if not (isinstance(cmd, type) and issubclass(cmd, Command)):
            continue
        outcomes = _iter_nested_outcomes(cmd)
        if not outcomes:
            continue

        declared = cmd.__dict__.get(OUTCOMES_ATTR)
        if declared is not None:
            declared_set = set(typing.get_args(declared)) or {declared}
            if declared_set != set(outcomes):
                raise TypeError(
                    f"Command {cmd.__qualname__!r}: declared Outcomes "
                    f"{sorted(t.__name__ for t in declared_set)} does not match "
                    f"nested DomainEvents "
                    f"{sorted(t.__name__ for t in outcomes)}. Keep them in sync."
                )
            # User-declared matches; leave as-is (mypy-visible).
            continue

        cmd.Outcomes = (  # type: ignore[attr-defined]
            outcomes[0]
            if len(outcomes) == 1
            else functools.reduce(operator.or_, outcomes)
        )


def _stamp_nested_namespace(container: type, namespace_cls: type) -> None:
    """Walk ``container`` and stamp the owning namespace on any nested
    ``Event`` subclass that doesn't have one yet.

    Covers DomainEvents nested inside a Command (their metaclass runs before
    the Command's ``__namespace__`` is known), and non-DomainEvent events
    nested in a Namespace for locality (e.g. ``class Blocked(Halted)`` under
    ``class Content(Namespace)``) — the metaclass only fires for Command /
    DomainEvent, so those would otherwise never be stamped.
    """
    for attr in container.__dict__.values():
        if not isinstance(attr, type):
            continue
        if not issubclass(attr, Event):
            continue
        if getattr(attr, "__namespace__", None) is None:
            _stamp_namespace(attr, namespace_cls)
        if issubclass(attr, Command):
            _stamp_nested_namespace(attr, namespace_cls)


def _is_nested_in_class(cls: type) -> bool:
    """Return True if *cls* appears to be defined inside another class.

    Detects nesting via ``__qualname__``.  Function-local classes use
    ``<locals>`` markers; we count segments after the last ``<locals>`` (or
    from the start of the qualname when none is present).  Two or more
    segments means the class is nested inside another class.
    """
    parts = cls.__qualname__.split(".")
    try:
        last_locals = len(parts) - 1 - parts[::-1].index("<locals>")
        relevant = parts[last_locals + 1 :]
    except ValueError:
        relevant = parts
    return len(relevant) >= 2


class _NestedEventMeta(type):
    """Metaclass that validates domain-nesting when a nested class is
    assigned to its enclosing class.

    ``Command`` and ``DomainEvent`` are referenced by name below; at class
    definition time for these base classes themselves, ``__set_name__`` is
    never called (module-level classes aren't assigned as attributes). By
    the time user code triggers ``__set_name__``, both names resolve via
    module globals.
    """

    def __set_name__(cls, owner: type, name: str) -> None:
        if issubclass(cls, Command):
            if not (isinstance(owner, type) and issubclass(owner, Namespace)):
                raise TypeError(
                    f"Command {cls.__name__!r} must be nested inside a "
                    f"Namespace subclass, got owner {owner.__name__!r}"
                )
            _stamp_namespace(cls, owner)
        elif issubclass(cls, DomainEvent):
            if isinstance(owner, type) and issubclass(owner, Namespace):
                _stamp_namespace(cls, owner)
                cls.__command__ = None
            elif isinstance(owner, type) and issubclass(owner, Command):
                cls.__command__ = owner
                # __namespace__ filled in by Namespace.__init_subclass__ — at this
                # point Command.__namespace__ isn't known yet.
            else:
                raise TypeError(
                    f"DomainEvent {cls.__name__!r} must be nested inside a "
                    f"Namespace or Command, got owner {owner.__name__!r}"
                )
        elif issubclass(cls, IntegrationEvent):
            if isinstance(owner, type) and issubclass(owner, (Namespace, Command)):
                raise TypeError(
                    f"IntegrationEvent {cls.__name__!r} must live at module "
                    f"level — it crosses a context boundary by definition. "
                    f"Move it out of {owner.__name__!r}."
                )


def _inherits_namespace(cls: type) -> bool:
    """True if any base of *cls* (other than itself) already has a stamped
    ``__namespace__`` — meaning it inherits from an already-validated event.

    Only ``DomainEvent`` uses this: refining an existing event (``class
    FastPlaced(Order.Place.Placed)``) keeps the base's namespace and command,
    so the nesting rule has nothing left to check. ``Command`` has no such
    case — a concrete Command may not be subclassed at all.
    """
    return any(
        getattr(base, "__namespace__", None) is not None for base in cls.__mro__[1:]
    )


def _validate_handle_signature(
    cls: type,
    handle: Callable[..., object] | staticmethod[Any, Any] | classmethod[Any, Any, Any],
) -> None:
    """Check that the inline handler takes ``self`` as its first parameter.

    Reducer / log / config / store params are validated later at graph
    construction, where the reducer names are known.
    """
    name = getattr(handle, "__name__", "handler")
    if isinstance(handle, (staticmethod, classmethod)):
        raise TypeError(
            f"Command {cls.__name__!r}: inline handler {name!r} must be a "
            f"regular method (no @staticmethod / @classmethod)."
        )
    try:
        # STRING, not FORWARDREF: this runs at class creation. FORWARDREF
        # tries the value format first, and Python caches a value that
        # resolves. On a module reload, a name of the enclosing namespace
        # still holds the previous class here, so the stale class stays.
        sig = inspect.signature(handle, annotation_format=annotationlib.Format.STRING)
    except TypeError, ValueError:
        return  # built-ins / C-implemented — skip silently
    params = list(sig.parameters.values())
    if not params or params[0].name != "self":
        raise TypeError(
            f"Command {cls.__name__!r}: inline handler {name!r} must take "
            f"`self` as its first parameter."
        )


_RESERVED_MODIFIERS = ("previously", "raises", "invariants", "retry")
"""Class-level modifier names on ``Command`` that must never become
dataclass fields — they configure the framework, not the event payload."""


def _reserved_modifier_error(cls: type, name: str) -> TypeError:
    return TypeError(
        f"Command {cls.__qualname__!r}: {name!r} is a reserved "
        f"class-level modifier, not an event field. Annotate it as "
        f"ClassVar ({name}: ClassVar = ...) or drop the annotation."
    )


def _reject_command_subclassing(cls: type) -> None:
    """Reject *cls* if any of its bases is an already-declared ``Command``.

    ``class Ask(Command)`` declares a Command; ``class Child(Ask)`` would be
    a second intent wearing the first one's identity — one handler, one node
    name, one set of outcomes, two classes. Bases suffice: a base that is not
    a ``Command`` subclass cannot have one deeper in its own MRO.
    """
    for base in cls.__bases__:
        if base is not Command and issubclass(base, Command):
            raise TypeError(
                f"Command {cls.__qualname__!r} subclasses Command "
                f"{base.__qualname__!r}. A concrete Command may not be "
                f"subclassed — one Command is one intent, with its own "
                f"handler, outcomes and node identity. Declare "
                f"{cls.__name__!r} as its own Command nested in a Namespace, "
                f"and share whatever the two have in common through a helper "
                f"function."
            )


class Command(Event, _event_base=True, metaclass=_NestedEventMeta):
    """Imperative intent. Must be nested inside a ``Namespace`` subclass.

    Use imperative naming (``Place``, ``Ship``, ``Cancel``).  Outcomes of
    a command are typically nested ``DomainEvent`` subclasses.

    Subclassing ``Command`` declares a command; subclassing a *declared*
    command raises ``TypeError`` — one Command is one intent, with its own
    handler, outcomes and node identity. Share behaviour between two
    commands with a helper function, not a base class.

    Example::

        class Order(Namespace):
            class Place(Command):
                customer_id: str

                class Placed(DomainEvent):
                    order_id: str

                class Rejected(DomainEvent):
                    reason: str
    """

    __namespace__: ClassVar[str | None] = None
    __namespace_cls__: ClassVar[type | None] = None
    __command_handler__: ClassVar[Any] = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        # Checked first: the shape is wrong regardless of what the body
        # declares.
        _reject_command_subclassing(cls)
        own_annotations: dict[str, Any] = annotationlib.get_annotations(
            cls, format=annotationlib.Format.FORWARDREF
        )
        # Real (non-string) annotations can be judged directly and rejected
        # before any dataclass processing. PEP 563 string annotations and
        # unresolved forward references are deliberately NOT judged here —
        # dataclasses resolves them through the module globals (handling
        # e.g. module-level ClassVar aliases),
        # and a framework-side heuristic would risk rejecting spellings
        # dataclasses correctly accepts; those fall through to the
        # translation / dc_fields checks below, where dataclasses' own
        # verdict decides.
        for name in _RESERVED_MODIFIERS:
            ann = own_annotations.get(name)
            if ann is None or isinstance(ann, (str, annotationlib.ForwardRef)):
                continue
            if ann is ClassVar or typing.get_origin(ann) is ClassVar:
                continue
            raise _reserved_modifier_error(cls, name)
        try:
            super().__init_subclass__(**kwargs)
        except ValueError as exc:
            # ``Event.__init_subclass__`` applies ``dataclass(frozen=True)``,
            # so an annotated reserved modifier with a mutable default (e.g.
            # ``invariants: dict = {...}``) dies in there — before the
            # dc_fields guard below could run — with stdlib advice ("use
            # default_factory") that would silently disable the modifier
            # (factory fields have no class attribute to read). Translate
            # when the error provably concerns a reserved name; otherwise
            # re-raise untouched. ``from None``: chaining would display the
            # very default_factory advice the guard exists to override.
            for name in _RESERVED_MODIFIERS:
                if name in own_annotations and f"field {name} " in str(exc):
                    raise _reserved_modifier_error(cls, name) from None
            raise
        # ``previously``/``raises``/``invariants``/``retry`` are reserved
        # class-level modifiers. An annotated non-ClassVar would silently
        # become a frozen dataclass field serialized into every checkpoint
        # payload while the modifier still appears to work — reject it at
        # class creation. dc_fields reflects dataclasses' own ClassVar
        # verdict, so legitimate spellings (incl. module-level ClassVar
        # aliases under PEP 563) never trip this.
        for name in _RESERVED_MODIFIERS:
            if any(f.name == name for f in dc_fields(cls)):
                raise _reserved_modifier_error(cls, name)
        if not _is_nested_in_class(cls):
            raise TypeError(
                f"Command {cls.__name__!r} must be nested inside a Namespace "
                f"subclass, e.g. "
                f"class Order(Namespace): class {cls.__name__}(Command): ..."
            )
        # A Command represents one intent and gets one handler. The handler
        # method may be named anything meaningful (``handle``, ``place``,
        # ``buy``, ...); the framework picks up the sole public method in
        # the class body. Helpers must be underscore-prefixed; dunders,
        # nested DomainEvent classes, and properties don't count.
        # ``staticmethod`` / ``classmethod`` count toward the limit so they
        # still trigger the same rejection as before via
        # ``_validate_handle_signature``.
        public_methods = [
            (name, attr)
            for name, attr in cls.__dict__.items()
            if not name.startswith("_")
            and (
                inspect.isfunction(attr)
                or isinstance(attr, (staticmethod, classmethod))
            )
        ]
        if len(public_methods) > 1:
            names = ", ".join(sorted(name for name, _ in public_methods))
            raise TypeError(
                f"Command {cls.__qualname__!r} declares more than one public "
                f"method ({names}). A Command represents a single intent and "
                f"may have at most one public method (its handler). Make "
                f"helpers private with a leading underscore, or move them to "
                f"a separate utility class."
            )
        if public_methods:
            _, handle = public_methods[0]
            _validate_handle_signature(cls, handle)
            cls.__command_handler__ = handle


class DomainEvent(Event, _event_base=True, _abstract=True, metaclass=_NestedEventMeta):
    """Fact within the bounded context. Past-participle naming.

    Must be nested inside a ``Namespace`` (a free-standing event under the
    domain) or a ``Command`` (an outcome of that command).

    Example::

        class Order(Namespace):
            class Shipped(DomainEvent):
                tracking: str
    """

    __namespace__: ClassVar[str | None] = None
    __namespace_cls__: ClassVar[type | None] = None
    __command__: ClassVar[type | None] = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if _inherits_namespace(cls):
            return
        if not _is_nested_in_class(cls):
            raise TypeError(
                f"DomainEvent {cls.__name__!r} must be nested inside a "
                f"Namespace or Command"
            )


class IntegrationEvent(
    Event, _event_base=True, _abstract=True, metaclass=_NestedEventMeta
):
    """Fact that crosses a context or system boundary. Past-participle.

    Must live at module level — an integration event crosses a boundary by
    definition, so nesting it inside a ``Namespace`` or ``Command`` is a
    category error (rejected at class creation). Typically serializable,
    intended to be published to or consumed from external systems.

    Example::

        class PaymentConfirmed(IntegrationEvent):
            transaction_id: str
    """


class SystemEvent(Event, _event_base=True, _abstract=True):
    """Framework-emitted fact. Past-participle.

    Reserved for events generated by the graph runtime itself
    (``Halted``, ``Interrupted``, ``HandlerRaised`` etc.).  Lives at
    module level.
    """


class MessageEvent:
    """Mixin for events that wrap LangChain messages.

    Compose with an Event branch (``DomainEvent``, ``IntegrationEvent``,
    etc.) — this class is a behavioural mixin, not an ``Event`` subclass.

    Convention:
    - ``message`` field (single BaseMessage) → ``[self.message]``
    - ``messages`` field (tuple of BaseMessage) → ``list(self.messages)``
    - Override ``as_messages()`` for custom behavior.

    Example::

        class UserMessageReceived(IntegrationEvent, MessageEvent):
            message: HumanMessage
    """

    _event_mixin: ClassVar[bool] = True

    def as_messages(self) -> list[BaseMessage]:
        msg = getattr(self, "message", None)
        if msg is not None:
            return [msg]
        msgs = getattr(self, "messages", None)
        if msgs is not None:
            return list(msgs)
        raise NotImplementedError(
            f"{type(self).__name__} must declare a 'message' or 'messages' field, "
            f"or override as_messages()"
        )


class Halted(SystemEvent):
    """Special event that ends the current run.

    No handler takes a ``Halted`` event. The next run on the same thread
    dispatches its own seeds.

    Subclass with domain-specific fields instead of generic payloads::

        class ContentBlocked(Halted):
            category: str

        class BudgetExceeded(Halted):
            spent: float
            limit: float
    """


class MaxRoundsExceeded(Halted):
    """Graph exceeded the configured ``max_rounds`` limit."""

    rounds: int = 0


class Cancelled(Halted):
    """Handler execution was cancelled (e.g. task timeout).

    When multiple handlers run in parallel, cancellation only discards
    the cancelled handler's partial events — sibling handler results
    that already committed to state will persist.
    """


class CancelledOnSignal(Cancelled):
    """The run's ``stop_on=`` signal ended the run.

    ``discarded`` names each handler whose step the stop cut, as
    :attr:`HandlerRaised.handler` names it, joined with ``", "``. It is
    ``""`` when no step was cut. A plain :class:`Cancelled` is the cancel of
    the run task. See ``docs/control-flow.md``, "Stop on a signal".
    """

    discarded: str = ""


class Abandoned(Halted):
    """A thread that ``abandon()``/``aabandon()`` settled without
    dispatching the ``Interrupted`` it was paused on. Recorded, not
    dispatched: ``@on(Abandoned)`` never fires. The ``Halted`` gate
    routes straight to ``END`` before any handler match. See
    :meth:`EventStore.abandon`.

    ``discarded`` is the discarded interrupt's **qualname**, not the
    instance. A revived instance would leave a non-event in the log once
    the class is deleted. Always the qualname, e.g. ``"Order.
    ApprovalRequested"`` for a class nested in a ``Namespace``, never the
    bare ``"ApprovalRequested"``. The qualname stays unambiguous under
    nesting. It is what a checkpoint records, so it stays the same
    whether the class still imports or was already deleted. ``""`` when
    there was no pending interrupt, including a pause that an older release
    stored for a raw ``langgraph.types.interrupt(...)`` call, which has no
    identity to record.

    Joined with ``", "`` and deduped across a fanned-out dispatch. Two
    tasks paused on the same type add one name, not two. A single-value
    equality check stops matching once a second task is pending. Use
    ``in`` or split on ``", "`` instead.
    """

    reason: str = ""
    discarded: str = ""


class Unresumable(Halted):
    """A ``resume()`` arrived for a thread that was not awaiting input.

    Emitted (terminally) when ``EventGraph(on_unresumable="halt")`` handles a
    resume that would otherwise be a silent no-op — the paused handler was
    renamed/removed, the thread already completed, or it was resumed twice.
    ``resume_value`` is the type name of the event the caller tried to resume
    with, for diagnostics.
    """

    resume_value: str = ""


class RunPaused(SystemEvent, _abstract=True):
    """Soft pause emitted by the router between dispatch rounds.

    ``RunPaused`` is the base class. It names no cause, so it cannot be built
    directly. The router emits a subclass that names the cause, such as
    :class:`RunPausedOnDeadline`. Catch ``RunPaused`` to see every pause.

    Distinct from :class:`Halted` — a handler can take a ``RunPaused``.  The
    router advances the cursor past this event, as past a ``Halted`` event,
    so a fresh ``/run`` on the same ``thread_id`` continues normally:
    LangGraph's checkpointer replays from the last completed node and the
    graph picks up from the new seeds.

    Distinct from :class:`Interrupted` — no pending interrupt task is
    written to the checkpoint; resume is implicit via fresh ``/run`` and
    *not* via ``Command(resume=...)``.  Use :class:`Interrupted` (or
    :class:`agui.InterruptedWithPayload`) for HITL pauses that need a
    typed resume value.

    In-flight events from the current dispatch round that hadn't been
    dispatched at the time the pause fired are persisted in the event
    log but not dispatched — same semantic as :class:`MaxRoundsExceeded`.

    AG-UI wire format: ``RunPaused`` intentionally does **not** implement
    the ``AGUISerializable`` protocol, so :class:`agui.FallbackMapper`
    suppresses it (one-time warning, same as any non-serializable event).
    Apps that want a wire signal register a custom ``EventMapper`` via
    ``AGUIAdapter(mappers=[…])`` and choose the event name / payload that
    fits their frontend — there is no default mapping, by design (#88).
    """

    elapsed_seconds: float = 0.0


class RunPausedOnDeadline(RunPaused):
    """Soft pause emitted by the router when the run's ``deadline=`` expired."""


class RunPausedOnSignal(RunPaused):
    """Soft pause emitted by the router when the run's ``pause_on=`` signal is set.

    The caller passes ``pause_on=`` with an object that has ``is_set()``,
    for example an ``asyncio.Event`` or a ``threading.Event``. The router
    calls ``is_set()`` between dispatch rounds. When it returns ``True``,
    the router emits this event and the run ends cleanly. A signal pause
    has the same resume semantics as a deadline pause. See
    :class:`RunPaused`.

    When the deadline has also expired, the router emits this event, not
    :class:`RunPausedOnDeadline`. ``elapsed_seconds`` counts from the start
    of the run.
    """


class Interrupted(SystemEvent):
    """Special event that pauses the graph for human input.

    Subclass with domain-specific fields instead of generic payloads::

        class ApprovalRequested(Interrupted):
            draft: str
            revision: int

    When a handler returns an ``Interrupted`` subclass, the framework
    calls LangGraph's ``interrupt()`` and the graph pauses.  Resume with
    ``graph.resume(event)`` to continue — the event is auto-dispatched
    and a ``Resumed`` event is created alongside it.
    """

    def _collect_into(
        self,
        new_events: list[Event],
        interrupt_fn: Callable[[Event], object],
    ) -> None:
        """Record the interrupt, pause, and create a Resumed event."""
        new_events.append(self)
        resume_value = interrupt_fn(self)
        if not isinstance(resume_value, Event):
            got = type(resume_value).__name__
            raise TypeError(f"resume() requires an Event instance, got {got}")
        new_events.append(resume_value)
        new_events.append(Resumed(value=resume_value, interrupted=self))


class Resumed(SystemEvent):
    """Created by the framework when a graph resumes from an interrupt.

    Contains the resume event and a reference to the original
    ``Interrupted`` event.
    """

    value: Event | None = None
    interrupted: Interrupted | None = None


class SeededAnswer(SystemEvent):
    """The answer to one interrupt, with the seeds of the resume that sent it.

    Internal. ``astream_resume(seeds=...)`` sends it as the resume value, so
    LangGraph stores the seeds in the same write as the answer. The paused
    handler stores the seeds when it applies the answer. A stop that cuts the
    replay then stores neither, and a second pause of the handler keeps both.
    """

    answer: Event
    seeds: tuple[Event, ...] = ()


class Dismissed(SystemEvent):
    """The answer to an interrupt that a person dismissed without an answer.

    Resume an interrupt with it in place of a domain answer. The run
    dispatches it like an answer. Subscribe with
    ``@on(Dismissed, interrupted=ApprovalRequested)`` to react to one question.
    """

    interrupted: Interrupted


class HandlerRaised(SystemEvent):
    """Emitted when a handler raises an exception declared in its ``raises=`` clause.

    Subscribe via ``@on(HandlerRaised, exception=SomeError)`` for a specific
    exception type, or ``@on(HandlerRaised)`` to catch any declared raise::

        @on(HandlerRaised, exception=RateLimitError)
        def backoff(event: HandlerRaised, exception: RateLimitError):
            exception.retry_after  # typed via field injection

    Fields (framework-populated at emit time):

    - ``handler``: name of the handler that raised.
    - ``source_event``: the event the raising handler was processing.
    - ``exception``: the caught exception instance, traceback intact.

    An exhausted attempt budget, an exception outside the policy's ``on=``,
    and a handler with no policy each emit a plain ``HandlerRaised``. A
    ``RetryPolicy`` that gives up with attempts left emits a
    :class:`HandlerAbandoned` subclass that names the cause. Use
    ``isinstance(e, HandlerAbandonedOnDeadline)`` to tell "ran out of time"
    from "ran out of tries".

    This is the *terminal* failure, so it keeps its traceback — the framework
    retains exactly one live traceback per failing invocation, and this is it.
    The :class:`HandlerRetried` breadcrumbs leading up to it do not.

    ``source_event`` is named as such (rather than ``event``) to keep the
    handler's own ``event`` parameter free when this field is used as a
    field matcher — ``@on(HandlerRaised, source_event=SomeType)`` injects
    ``source_event`` as a typed kwarg.
    """

    handler: str = ""
    source_event: Event | None = None
    exception: Exception | None = None


class HandlerAbandoned(HandlerRaised, _abstract=True):
    """A ``RetryPolicy`` gave up while it still had attempts left.

    The policy refused the next backoff wait. Each subclass names the
    cause. Catch ``HandlerAbandoned`` to see every early give-up, or catch
    a subclass to see one cause only. A ``HandlerRaised`` catcher also sees
    an exhausted attempt budget.
    """


class HandlerAbandonedOnDeadline(HandlerAbandoned):
    """The next backoff wait would land on or past the run's ``deadline=``.

    The run continues to the router, so every ``HandlerRaised`` catcher runs.
    """


class HandlerAbandonedOnSignal(HandlerAbandoned):
    """The run's ``pause_on=`` signal was set before the next backoff wait.

    The run pauses at the next round, so a backoff wait only delays the
    pause, and the retry loop gives up instead of starting it. The router
    then emits :class:`RunPausedOnSignal` instead of dispatching this event,
    so no catcher runs on it. The event stays in the log.
    ``@on(HandlerRaised, exception=X)`` and ``log.latest(HandlerRaised)``
    still match it.

    A thread can store this event with no :class:`RunPausedOnSignal`. A
    sibling handler that interrupts in the same round ends the run before
    the router reads the signal, and the resume round skips this event. A
    give-up in the last round that ``max_rounds`` allows halts the run with
    :class:`MaxRoundsExceeded`. Only a seeded event reaches a catcher.
    """


class HandlerCutOnSignal(SystemEvent):
    """The run's ``stop_on=`` signal cut the step of ``handler``, and the run
    ended on the interrupt of a sibling handler.

    The resume command stores this event before the paused handler runs
    again. No handler runs on it.
    """

    handler: str = ""


class HandlerRetried(SystemEvent):
    """Emitted before each backoff wait when a ``RetryPolicy`` re-invokes a handler.

    One per *retry*, not per attempt: a policy with ``max_attempts=3`` that
    fails twice then succeeds emits two ``HandlerRetried`` events and no
    ``HandlerRaised``.  Exhausting the budget emits the final ``HandlerRaised``
    instead of a third ``HandlerRetried``.

    Fields (framework-populated at emit time):

    - ``handler``: name of the handler that raised.
    - ``source_event``: the event the raising handler was processing.
    - ``exception``: the caught exception instance for this attempt, with its
      traceback detached.
    - ``attempt``: 1-based index of the attempt that just failed.
    - ``delay_seconds``: the backoff about to be slept.

    The exception instance itself is live — matchers and field injection work
    on it — but its ``__traceback__`` (and that of its ``__cause__`` /
    ``__context__`` chain and any group members) is cleared, so a breadcrumb
    never pins the failed attempt's frame for the lifetime of the run.  The
    terminal :class:`HandlerRaised` keeps its traceback.

    Suppress it with ``RetryPolicy(observe="log")`` or ``observe="silent"``.
    ``source_event`` is named as on :class:`HandlerRaised`, for the same
    field-matcher reason.
    """

    handler: str = ""
    source_event: Event | None = None
    exception: Exception | None = None
    attempt: int = 0
    delay_seconds: float = 0.0


class Invariant:
    """Marker base for typed invariants.

    Subclass to declare one. An instance is emitted inside
    ``InvariantViolated.invariant`` when the predicate returns False;
    the subclass identity (not its instance state) is what matchers compare.

    Subclasses must be zero-arg instantiable — the framework calls ``Cls()``
    at emission time purely to satisfy ``isinstance`` matching.

    Example::

        class CustomerNotBanned(Invariant):
            '''Customer must not be banned.'''

        @on(Order.Place, invariants={CustomerNotBanned: lambda log: ...})
        def place(event: Order.Place) -> Order.Place.Placed: ...

        @on(InvariantViolated, invariant=CustomerNotBanned)
        def explain(event: InvariantViolated) -> ...: ...

    Nesting under a ``Namespace`` / ``Command`` is encouraged for locality but
    not enforced.
    """


class InvariantViolated(SystemEvent):
    """Emitted when an invariant predicate declared on a handler returns False.

    Two phases. The framework evaluates each handler's ``invariants=`` predicates:

    - **Pre-check** — before the handler body runs, against the current log. On
      false, the handler is skipped and ``InvariantViolated`` is emitted. The
      ``would_emit`` field is empty (the handler never ran).
    - **Post-check** — after the handler returns, against ``log + emitted events``.
      On false, the emitted events are dropped and ``InvariantViolated`` is
      committed in their place. The ``would_emit`` field carries the rolled-back
      events for diagnostics.

    Either phase short-circuits on the first failing invariant.  Predicate
    exceptions propagate — they are NOT turned into violations.  Predicates
    should be pure functions of ``log`` since the same predicate runs in both
    phases.

    Subscribe via ``@on(InvariantViolated)`` for all violations, or pin to a
    specific invariant via the ``invariant=`` field matcher::

        @on(InvariantViolated, invariant=CustomerNotBanned)
        def handle_banned(event: InvariantViolated) -> ...: ...

    See ``HandlerRaised`` for the ``source_event`` naming rationale.
    """

    invariant: Invariant | None = None
    handler: str = ""
    source_event: Event | None = None
    would_emit: tuple[Event, ...] = ()


# The framework events that signal something went wrong or interrupted the
# run — the canonical "anomaly" set, declared next to the classes so a new
# anomaly event is added here (and only here). Consumed by the reflection
# surface (overview/context anomaly listings). Deliberately distinct from
# ``_namespace/_model._FRAMEWORK_EMITTED`` (which classifies *emission*
# sources for the static model, e.g. includes ``Resumed``).
_ANOMALY_EVENT_TYPES: tuple[type[SystemEvent], ...] = (
    HandlerRaised,
    HandlerRetried,
    InvariantViolated,
    Halted,
    Interrupted,
    RunPaused,
)


class SystemPromptSet(IntegrationEvent, MessageEvent):
    """Built-in event for setting the system prompt as a first-class citizen.

    Wraps a ``SystemMessage`` so that the system prompt appears in the event
    log and is queryable via ``EventLog``.

    Categorized as ``IntegrationEvent`` — it crosses the user↔graph boundary
    (user code constructs it, the graph ingests it); ``SystemEvent`` is
    reserved for framework-emitted facts like ``Halted`` or ``Interrupted``.

    Pairs naturally with ``message_reducer()`` — the system message is
    automatically included in the accumulated message history via
    ``as_messages()``.

    Example::

        from langchain_core.messages import SystemMessage
        from langgraph_events import SystemPromptSet, EventGraph

        log = graph.invoke([
            SystemPromptSet(message=SystemMessage(content="You are helpful")),
            UserMessageReceived(message=HumanMessage(content="Hi")),
        ])

    Or as a convenience with a plain string::

        log = graph.invoke([
            SystemPromptSet.from_str("You are helpful"),
            UserMessageReceived(message=HumanMessage(content="Hi")),
        ])
    """

    message: SystemMessage = None  # type: ignore[assignment]

    @classmethod
    def from_str(cls, content: str) -> SystemPromptSet:
        """Create from a plain string, wrapping it in a ``SystemMessage``."""
        from langchain_core.messages import SystemMessage as SysMsg  # noqa: PLC0415

        return cls(message=SysMsg(content=content))


class Scatter:
    """Special return type for map-reduce fan-out.

    When a handler returns ``Scatter([event1, event2, ...])``, the framework
    expands them into multiple pending events for the next dispatch round.
    All matched handlers run before the router collects results.

    Example::

        @on(BatchReceived)
        def split(event: BatchReceived) -> Scatter[ItemToProcess]:
            return Scatter([ItemToProcess(item=i) for i in event.items])
    """

    __slots__ = ("events",)

    def __class_getitem__(cls, params: object) -> types.GenericAlias:
        """Support ``Scatter[EventType]`` in type annotations."""
        if not isinstance(params, tuple):
            params = (params,)
        return types.GenericAlias(cls, params)

    def __init__(self, events: list[Event]) -> None:
        if not events:
            raise ValueError("Scatter requires at least one event")
        validated: list[Event] = []
        for e in events:
            if not isinstance(e, Event):
                raise TypeError(
                    f"Scatter events must be Event instances, got {type(e).__name__}"
                )
            validated.append(e)
        self.events = validated

    def _collect_into(
        self,
        new_events: list[Event],
        interrupt_fn: Callable[[Event], object],
    ) -> None:
        """Expand scatter events into the collection list."""
        new_events.extend(self.events)
