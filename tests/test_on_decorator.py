"""Tests for the @on decorator and handler metadata extraction."""

import asyncio
import functools
import warnings
from typing import Any

import pytest
from conftest import typed_services

from langgraph_events import (
    Command,
    DomainEvent,
    Event,
    EventGraph,
    EventLog,
    EventTopology,
    HandlerRaised,
    IntegrationEvent,
    Invariant,
    Namespace,
    Reducer,
    RetryPolicy,
    ScalarReducer,
    on,
)
from langgraph_events._event import Interrupted, Resumed
from langgraph_events._handler import HandlerMeta, stamp_command_handler
from langgraph_events._hints import _resolve_each_annotation
from langgraph_events._inputs import ValueInput


class _DomainError(Exception):
    pass


class _OtherError(Exception):
    pass


class SampleEvent(IntegrationEvent):
    x: int = 0


class MustBeTrue(Invariant):
    pass


_MESSAGES = ScalarReducer[SampleEvent, Any](
    name="messages", event_type=SampleEvent, fn=lambda e: e.x
)


# Declared before ``LateService`` on purpose. Bare @on resolves hints at
# decoration, when the name does not exist yet. Resolution must be retried at
# graph build, when it does. See issue #183 review.
@on
def _forward_ref_handler(event: SampleEvent, dep: LateService) -> None:
    return None


class LateService:
    pass


class _MethodHandlerHost:
    @on(SampleEvent)
    def react(self, event: SampleEvent) -> None:
        return None


class RuleOne(Invariant):
    pass


class RuleTwo(Invariant):
    pass


class Rule(Invariant):
    pass


class EventA(IntegrationEvent):
    a: str = ""


class EventB(IntegrationEvent):
    b: str = ""


class Seen(IntegrationEvent):
    pass


class ApprovalRequested(Interrupted):
    draft: str = ""


class OtherInterrupted(Interrupted):
    reason: str = ""


class _DecoratedInlineDomain(Namespace):
    class Place(Command):
        class Placed(DomainEvent):
            pass

        @on(EventA, a="x", node_name="custom")
        def handle(self) -> _DecoratedInlineDomain.Place.Placed:
            return _DecoratedInlineDomain.Place.Placed()


class _PlainInlineDomain(Namespace):
    class Place(Command):
        class Placed(DomainEvent):
            pass

        def handle(self) -> _PlainInlineDomain.Place.Placed:
            return _PlainInlineDomain.Place.Placed()


def describe_on_decorator():

    def when_single_event_type():

        def it_attaches_event_type_tuple():
            @on(SampleEvent)
            async def handler(event: SampleEvent):
                pass

            assert handler._event_types == (SampleEvent,)

    def when_multiple_event_types():

        def it_attaches_all_event_types():
            @on(EventA, EventB)
            async def handler(event: Event):
                pass

            assert handler._event_types == (EventA, EventB)

    def when_no_arguments_and_handler_lacks_annotation():

        def it_raises_type_error():
            with pytest.raises(TypeError, match="no annotation"):

                @on()
                async def handler(event):  # type: ignore[no-untyped-def]
                    pass

    def when_non_event_class():

        def it_raises_type_error():
            with pytest.raises(TypeError, match="Event subclass"):

                @on(str)  # type: ignore
                async def handler(event):
                    pass

    def when_mixed_valid_and_invalid():

        def it_raises_type_error():
            with pytest.raises(TypeError, match="Event subclasses"):

                @on(EventA, str)  # type: ignore
                async def handler(event):
                    pass

    def when_field_matcher_provided():

        def it_attaches_field_matchers():
            @on(Resumed, interrupted=ApprovalRequested)
            def handler(event: Resumed, interrupted: ApprovalRequested):
                pass

            assert handler._field_matchers == {"interrupted": ApprovalRequested}

        def it_attaches_event_types_alongside():
            @on(Resumed, interrupted=ApprovalRequested)
            def handler(event: Resumed, interrupted: ApprovalRequested):
                pass

            assert handler._event_types == (Resumed,)

    def when_field_matcher_references_nonexistent_field():

        def it_raises_type_error():
            with pytest.raises(TypeError, match=r"no field.*bogus"):

                @on(Resumed, bogus=ApprovalRequested)
                def handler(event: Resumed):
                    pass

    def when_field_matcher_value_is_not_event_subclass():

        def it_raises_type_error():
            with pytest.raises(TypeError, match="Event, Exception, or Invariant"):

                @on(Resumed, interrupted=str)  # type: ignore
                def handler(event: Resumed):
                    pass

    def when_field_matcher_value_is_exception_subclass():

        def it_accepts_it():
            @on(HandlerRaised, exception=_DomainError)
            def handler(event: HandlerRaised):
                pass

            assert handler._field_matchers == {"exception": _DomainError}

    def when_field_matcher_value_is_baseexception():

        def it_rejects_baseexception():
            with pytest.raises(TypeError, match="Event, Exception, or Invariant"):

                @on(HandlerRaised, exception=BaseException)  # type: ignore
                def handler(event: HandlerRaised):
                    pass

        def it_rejects_keyboard_interrupt():
            with pytest.raises(TypeError, match="Event, Exception, or Invariant"):

                @on(HandlerRaised, exception=KeyboardInterrupt)  # type: ignore
                def handler(event: HandlerRaised):
                    pass

        def it_rejects_system_exit():
            with pytest.raises(TypeError, match="Event, Exception, or Invariant"):

                @on(HandlerRaised, exception=SystemExit)  # type: ignore
                def handler(event: HandlerRaised):
                    pass

        def it_rejects_cancelled_error():
            with pytest.raises(TypeError, match="Event, Exception, or Invariant"):

                @on(HandlerRaised, exception=asyncio.CancelledError)  # type: ignore
                def handler(event: HandlerRaised):
                    pass

    def when_raises_single_exception_class():

        def it_accepts_and_normalises_to_tuple():
            @on(Resumed, raises=_DomainError)
            def handler(event: Resumed):
                raise _DomainError

            assert handler._raises == (_DomainError,)

    def when_raises_tuple():

        def it_accepts_multiple_exceptions():
            @on(Resumed, raises=(_DomainError, _OtherError))
            def handler(event: Resumed):
                pass

            assert handler._raises == (_DomainError, _OtherError)

    def when_raises_empty_tuple():

        def it_accepts_and_stores_empty_tuple():
            @on(Resumed, raises=())
            def handler(event: Resumed):
                pass

            assert getattr(handler, "_raises", ()) == ()

    def when_raises_omitted():

        def it_defaults_to_empty_tuple():
            @on(Resumed)
            def handler(event: Resumed):
                pass

            assert getattr(handler, "_raises", ()) == ()

    def when_raises_is_not_a_type():

        def it_raises_type_error():
            with pytest.raises(TypeError, match="Exception"):

                @on(Resumed, raises=42)  # type: ignore
                def handler(event: Resumed):
                    pass

    def when_raises_is_baseexception():

        def it_rejects_baseexception():
            with pytest.raises(TypeError, match="Exception"):

                @on(Resumed, raises=BaseException)  # type: ignore
                def handler(event: Resumed):
                    pass

        def it_rejects_keyboard_interrupt():
            with pytest.raises(TypeError, match="Exception"):

                @on(Resumed, raises=KeyboardInterrupt)  # type: ignore
                def handler(event: Resumed):
                    pass

        def it_rejects_system_exit():
            with pytest.raises(TypeError, match="Exception"):

                @on(Resumed, raises=SystemExit)  # type: ignore
                def handler(event: Resumed):
                    pass

        def it_rejects_cancelled_error():
            with pytest.raises(TypeError, match="Exception"):

                @on(Resumed, raises=asyncio.CancelledError)  # type: ignore
                def handler(event: Resumed):
                    pass

        def it_rejects_generator_exit():
            with pytest.raises(TypeError, match="Exception"):

                @on(Resumed, raises=GeneratorExit)  # type: ignore
                def handler(event: Resumed):
                    pass

    def when_raises_is_plain_non_exception_class():

        def it_raises_type_error():
            class Plain:
                pass

            with pytest.raises(TypeError, match="Exception"):

                @on(Resumed, raises=Plain)  # type: ignore
                def handler(event: Resumed):
                    pass

    def when_raises_is_event_subclass_but_not_exception():

        def it_raises_type_error():
            with pytest.raises(TypeError, match="Exception"):

                @on(Resumed, raises=EventA)  # type: ignore
                def handler(event: Resumed):
                    pass

    def when_invariants_single_entry_in_dict():

        def it_accepts_and_stores_pair():
            @on(SampleEvent, invariants={MustBeTrue: lambda log: True})
            def handler(event: SampleEvent):
                pass

            assert len(handler._invariants) == 1
            inv_cls, pred = handler._invariants[0]
            assert inv_cls is MustBeTrue
            assert callable(pred)

    def when_invariants_multiple_entries_in_dict():

        def it_accepts_all_in_insertion_order():
            @on(
                SampleEvent,
                invariants={
                    RuleOne: lambda log: True,
                    RuleTwo: lambda log: False,
                },
            )
            def handler(event: SampleEvent):
                pass

            assert len(handler._invariants) == 2
            assert handler._invariants[0][0] is RuleOne
            assert handler._invariants[1][0] is RuleTwo

    def when_invariants_empty_dict():

        def it_accepts_and_stores_empty():
            @on(SampleEvent, invariants={})
            def handler(event: SampleEvent):
                pass

            assert getattr(handler, "_invariants", ()) == ()

    def when_invariants_omitted():

        def it_defaults_to_empty():
            @on(SampleEvent)
            def handler(event: SampleEvent):
                pass

            assert getattr(handler, "_invariants", ()) == ()

    def when_invariants_not_a_dict():

        def it_rejects():
            with pytest.raises(TypeError, match="dict"):

                @on(SampleEvent, invariants=[(MustBeTrue, lambda log: True)])  # type: ignore
                def handler(event: SampleEvent):
                    pass

    def when_invariants_key_is_str():

        def it_rejects():
            with pytest.raises(TypeError, match="Invariant subclass"):

                @on(SampleEvent, invariants={"must be true": lambda log: True})  # type: ignore
                def handler(event: SampleEvent):
                    pass

    def when_invariants_key_is_not_a_class():

        def it_rejects():
            with pytest.raises(TypeError, match="Invariant subclass"):

                @on(SampleEvent, invariants={42: lambda log: True})  # type: ignore
                def handler(event: SampleEvent):
                    pass

    def when_invariants_predicate_not_callable():

        def it_rejects():
            with pytest.raises(TypeError, match="callable"):

                @on(SampleEvent, invariants={Rule: "not callable"})  # type: ignore
                def handler(event: SampleEvent):
                    pass

    def when_invariants_predicate_is_async():

        def it_rejects():
            async def async_pred(log):
                return True

            with pytest.raises(TypeError, match="sync"):

                @on(SampleEvent, invariants={Rule: async_pred})
                def handler(event: SampleEvent):
                    pass


def describe_on_annotation_inference():

    def describe_bare_form():

        def when_first_parameter_annotated():

            def it_infers_event_type_from_annotation():
                @on
                def handler(event: SampleEvent) -> None:
                    return None

                assert handler._event_types == (SampleEvent,)

            def it_runs_end_to_end():
                @on
                def handler(event: SampleEvent) -> EventA:
                    return EventA(a=f"x={event.x}")

                graph = EventGraph([handler])
                log = graph.invoke(SampleEvent(x=1))
                assert log.latest(EventA).a == "x=1"

            def it_supports_async_functions():
                @on
                async def handler(event: SampleEvent) -> EventA:
                    await asyncio.sleep(0)
                    return EventA(a="ok")

                assert handler._event_types == (SampleEvent,)

        def when_first_parameter_unannotated():

            def it_rejects():
                with pytest.raises(TypeError, match="no annotation"):

                    @on
                    def handler(event) -> None:  # type: ignore[no-untyped-def]
                        return None

        def when_annotation_not_event_subclass():

            def it_rejects():
                with pytest.raises(TypeError, match="Event subclass"):

                    @on
                    def handler(event: int) -> None:  # type: ignore[misc]
                        return None

        def when_annotation_is_a_union():

            def it_rejects_and_points_to_explicit_form():
                with pytest.raises(TypeError, match="multi-event"):

                    @on
                    def handler(event: EventA | EventB) -> None:  # type: ignore[misc]
                        return None

    def describe_modifiers_only_form():
        # "Modifiers only" means no positional event type — @on(kwargs=...).
        # The event type is inferred from the handler's first-param annotation.

        def when_invariants_kwarg():

            def it_is_applied_to_inferred_event_type():
                @on(invariants={MustBeTrue: lambda log: True})
                def handler(event: SampleEvent) -> None:
                    return None

                assert handler._event_types == (SampleEvent,)
                assert handler._invariants[0][0] is MustBeTrue

        def when_raises_kwarg():

            def it_is_applied_to_inferred_event_type():
                @on(raises=_DomainError)
                def handler(event: SampleEvent) -> None:
                    return None

                assert handler._event_types == (SampleEvent,)
                assert handler._raises == (_DomainError,)

        def when_field_matcher_kwarg():

            def it_is_applied_to_inferred_event_type():
                @on(interrupted=ApprovalRequested)
                def handler(event: Resumed) -> None:
                    return None

                assert handler._event_types == (Resumed,)
                assert handler._field_matchers == {"interrupted": ApprovalRequested}


def _list_reducers(*names: str) -> dict[str, Reducer]:
    return {
        name: Reducer[SampleEvent, Any](
            name=name, event_type=SampleEvent, fn=lambda e: []
        )
        for name in names
    }


def _names_of_kind(meta: HandlerMeta, kind: str) -> list[str]:
    return [p.name for p in meta.params if p.kind == kind]


def describe_HandlerMeta_of():

    def when_basic_handler():

        def it_extracts_event_types_and_name():
            @on(SampleEvent)
            async def my_handler(event: SampleEvent):
                pass

            meta = HandlerMeta.of(my_handler, readables={})
            assert meta.event_types == (SampleEvent,)
            assert "my_handler" in meta.name

        def it_detects_async_handlers():
            @on(SampleEvent)
            async def handler(event: SampleEvent):
                pass

            meta = HandlerMeta.of(handler, readables={})
            assert meta.is_async is True

        def it_detects_sync_handlers():
            @on(SampleEvent)
            def handler(event: SampleEvent):
                pass

            meta = HandlerMeta.of(handler, readables={})
            assert meta.is_async is False

    def when_handler_wants_log():

        def it_sets_the_log_param():
            @on(SampleEvent)
            async def handler(event: SampleEvent, log: EventLog):
                pass

            meta = HandlerMeta.of(handler, readables={})
            assert _names_of_kind(meta, "log") == ["log"]

    def when_handler_has_no_log():

        def it_sets_no_log_param():
            @on(SampleEvent)
            async def handler(event: SampleEvent):
                pass

            meta = HandlerMeta.of(handler, readables={})
            assert _names_of_kind(meta, "log") == []

    def when_function_not_decorated():

        def it_raises_value_error():
            def plain_fn(event):
                pass

            with pytest.raises(ValueError, match="not decorated"):
                HandlerMeta.of(plain_fn, readables={})

    def when_reducer_params():

        def it_detects_matching_param_names():
            @on(SampleEvent)
            def handler(event: SampleEvent, messages: list[Any], history: list[Any]):
                pass

            meta = HandlerMeta.of(
                handler, readables=_list_reducers("messages", "history")
            )
            assert _names_of_kind(meta, "reducer") == ["messages", "history"]

        def it_ignores_non_reducer_params():
            @on(SampleEvent)
            def handler(event: SampleEvent, messages: list[Any], other: str):
                pass

            meta = HandlerMeta.of(handler, readables=_list_reducers("messages"))
            assert _names_of_kind(meta, "reducer") == ["messages"]

    def when_misspelled_reducer_param():

        def it_warns_about_typo():
            @on(SampleEvent)
            def handler(event: SampleEvent, mesages: list):
                pass

            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                with pytest.raises(TypeError, match="mesages"):
                    EventGraph([handler], reducers=[_MESSAGES])

            assert len(w) == 1
            assert "mesages" in str(w[0].message)
            assert "messages" in str(w[0].message)
            assert "Typo?" in str(w[0].message)

        def it_does_not_warn_on_correct_name():
            @on(SampleEvent)
            def handler(event: SampleEvent, messages: Any):
                pass

            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                EventGraph([handler], reducers=[_MESSAGES])

            assert len(w) == 0

        def it_does_not_warn_for_empty_reducer_set():
            @on(SampleEvent)
            def handler(event: SampleEvent, whatever: str):
                pass

            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                with pytest.raises(TypeError, match="whatever"):
                    EventGraph([handler])

            assert len(w) == 0

    def when_multi_subscription_meta():

        def it_extracts_multiple_event_types_and_log():
            @on(EventA, EventB)
            async def handler(event: Event, log: EventLog):
                pass

            meta = HandlerMeta.of(handler, readables={})
            assert meta.event_types == (EventA, EventB)
            assert _names_of_kind(meta, "log") == ["log"]

    def when_field_matchers_in_meta():

        def it_extracts_field_matchers():
            @on(Resumed, interrupted=ApprovalRequested)
            def handler(event: Resumed, interrupted: ApprovalRequested):
                pass

            meta = HandlerMeta.of(handler, readables={})
            assert meta.field_matchers == (("interrupted", ApprovalRequested, True),)

        def it_identifies_field_inject_params_from_signature():
            @on(Resumed, interrupted=ApprovalRequested)
            def handler(event: Resumed, interrupted: ApprovalRequested):
                pass

            meta = HandlerMeta.of(handler, readables={})
            assert meta.field_inject_params == frozenset({"interrupted"})

        def when_field_param_not_in_signature():

            def it_omits_field_inject():
                @on(Resumed, interrupted=ApprovalRequested)
                def handler(event: Resumed):
                    pass

                meta = HandlerMeta.of(handler, readables={})
                assert meta.field_inject_params == frozenset()

        def it_does_not_warn_about_field_inject_params():
            @on(Resumed, interrupted=ApprovalRequested)
            def handler(event: Resumed, interrupted: ApprovalRequested):
                pass

            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                EventGraph([handler], reducers=[_MESSAGES])

            typo_warnings = [x for x in w if "Typo?" in str(x.message)]
            assert len(typo_warnings) == 0

    def when_raises_declared():

        def it_extracts_raises_tuple():
            @on(SampleEvent, raises=(_DomainError, _OtherError))
            def handler(event: SampleEvent):
                pass

            meta = HandlerMeta.of(handler, readables={})
            assert meta.raises == (_DomainError, _OtherError)

        def it_extracts_single_as_tuple():
            @on(SampleEvent, raises=_DomainError)
            def handler(event: SampleEvent):
                pass

            meta = HandlerMeta.of(handler, readables={})
            assert meta.raises == (_DomainError,)

    def when_raises_omitted_from_decorator():

        def it_defaults_raises_to_empty_tuple():
            @on(SampleEvent)
            def handler(event: SampleEvent):
                pass

            meta = HandlerMeta.of(handler, readables={})
            assert meta.raises == ()

    def when_type_hints_cannot_be_resolved():

        def it_raises_for_the_event_parameter_too():
            @on(SampleEvent)
            def handler(event: SampleEvent) -> None:
                pass

            handler.__annotations__["event"] = "MissingEvent"

            with pytest.raises(
                TypeError,
                match=r"parameter 'event' does not resolve \(NameError: .*"
                r"MissingEvent",
            ):
                HandlerMeta.of(handler, readables={})


def describe_handler_identity():
    # @on(node_name=) gives a handler a stable node identity decoupled from the
    # Python function name; @on(previously=) records historic node names so a
    # rename keeps old interrupted checkpoints resumable via an alias node.

    def when_node_name_is_explicit():
        def it_overrides_the_function_name():
            @on(SampleEvent, node_name="submit")
            async def place(event: SampleEvent):
                pass

            assert HandlerMeta.of(place, readables={}).name == "submit"

    def when_node_name_is_omitted():
        def it_defaults_to_the_function_name():
            @on(SampleEvent)
            async def place(event: SampleEvent):
                pass

            assert HandlerMeta.of(place, readables={}).name == "place"

    def when_previously_is_a_single_name():
        def it_records_one_alias():
            @on(SampleEvent, previously="old_place")
            async def place(event: SampleEvent):
                pass

            assert HandlerMeta.of(place, readables={}).previous_names == ("old_place",)

    def when_previously_is_a_tuple():
        def it_records_all_aliases():
            @on(SampleEvent, previously=("a", "b"))
            async def place(event: SampleEvent):
                pass

            assert HandlerMeta.of(place, readables={}).previous_names == (
                "a",
                "b",
            )

    def when_previously_is_omitted():
        def it_defaults_to_empty():
            @on(SampleEvent)
            async def place(event: SampleEvent):
                pass

            assert HandlerMeta.of(place, readables={}).previous_names == ()

    def when_previously_contains_a_non_string():
        def it_raises_TypeError_at_decoration():
            # Without the guard a non-str alias flows into LangGraph's
            # add_node and dies there with a baffling message.
            with pytest.raises(TypeError, match="previously"):
                on(SampleEvent, previously=(SampleEvent,))

    def when_previously_is_not_iterable():
        def it_raises_TypeError_at_decoration():
            with pytest.raises(TypeError, match="previously"):
                on(SampleEvent, previously=123)

    def when_previously_contains_an_empty_string():
        def it_raises_TypeError_at_decoration():
            with pytest.raises(TypeError, match="previously"):
                on(SampleEvent, previously=("",))

    def when_previously_contains_a_whitespace_string():
        def it_raises_TypeError_at_decoration():
            with pytest.raises(TypeError, match="previously"):
                on(SampleEvent, previously=("   ",))

    def when_previously_is_a_generator():
        def it_raises_TypeError_at_decoration():
            # A generator would be exhausted on the first read and silently
            # yield no aliases on any later one — only reorderable,
            # re-readable sequences are accepted.
            with pytest.raises(TypeError, match="previously"):
                on(SampleEvent, previously=(name for name in ("old",)))

    def when_previously_is_a_dict():
        def it_raises_TypeError_at_decoration():
            with pytest.raises(TypeError, match="previously"):
                on(SampleEvent, previously={"old": "oops"})


def describe_partial_hint_resolution():
    # One unresolvable annotation must not discard the resolvable ones.
    # See issue #183: a TYPE_CHECKING-only import made every hint vanish, so
    # a valid ``RunnableConfig`` param looked unclaimed and the error named it.

    def when_one_parameter_annotation_does_not_resolve():

        def it_names_the_failing_parameter_in_the_unclaimed_error():
            @on(SampleEvent)
            def handler(event: SampleEvent, log: EventLog, dep: EventLog) -> None:
                pass

            handler.__annotations__["dep"] = "MissingDep"

            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                with pytest.raises(TypeError) as exc:
                    EventGraph([handler])

            message = str(exc.value)
            assert "'dep'" in message
            assert "MissingDep" in message
            assert "'log'" not in message

        def when_the_annotation_is_evaluated_lazily():
            # This module has no ``from __future__ import annotations``. A
            # read of ``__annotations__`` evaluates every annotation, so one
            # undefined name raised NameError for the whole handler.

            def it_names_the_failing_parameter_in_the_unclaimed_error():
                @on(SampleEvent)
                def handler(
                    event: SampleEvent,
                    log: EventLog,
                    dep: MissingDep,  # type: ignore[name-defined] # noqa: F821
                ) -> None:
                    pass

                with warnings.catch_warnings(record=True):
                    warnings.simplefilter("always")
                    with pytest.raises(TypeError) as exc:
                        EventGraph([handler])

                message = str(exc.value)
                assert "'dep'" in message
                assert "MissingDep" in message
                assert "'log'" not in message

            def it_infers_the_event_type_from_the_first_parameter():
                def undecorated(
                    event: SampleEvent,
                    dep: MissingDep,  # type: ignore[name-defined] # noqa: F821
                ) -> None:
                    pass

                handler = on(undecorated)

                assert handler._event_types == (SampleEvent,)  # type: ignore[attr-defined]

    def when_a_name_is_declared_after_the_handler():
        # A failed resolution must not be cached. The name exists by the time
        # the graph is built, so the annotation resolves then.

        def it_resolves_the_annotation_at_graph_build():
            dep = LateService()
            graph = EventGraph(
                [_forward_ref_handler],
                services=typed_services(dep=(LateService, dep)),
            )

            (bound,) = graph._handlers
            assert [(p.name, p.source) for p in bound.services] == [
                ("dep", ValueInput(dep))
            ]

    def when_the_handler_declares_a_pep_695_type_parameter():
        # ``get_type_hints`` puts ``fn.__type_params__`` in scope. The
        # per-annotation fallback must do the same, or a valid generic
        # annotation is recorded as a failure.

        def it_resolves_the_type_parameter():
            # The quotes stand for a client module with
            # ``from __future__ import annotations``.
            def gen[T](
                event: SampleEvent,
                item: "T",  # noqa: UP037
                bad: "Missing",  # type: ignore[name-defined] # noqa: F821, UP037
            ) -> "T": ...  # noqa: UP037

            hints, errors = _resolve_each_annotation(gen)

            assert hints["item"] is hints["return"]
            assert set(errors) == {"bad"}

    def when_the_handler_is_a_bound_method():

        def it_builds_the_graph():
            graph = EventGraph([_MethodHandlerHost().react])

            assert graph._topology._handler_metas[0].event_types == (SampleEvent,)

    def when_the_event_annotation_resolves_but_another_does_not():

        def without_an_explicit_event_type_argument():

            def it_infers_the_event_type_from_the_first_parameter():
                # The bad annotation must be present when @on runs. @on caches
                # resolved hints on the function, so mutating them afterwards
                # would never reach _infer_event_type.
                def undecorated(event, dep):
                    pass

                undecorated.__annotations__ = {
                    "event": SampleEvent,
                    "dep": "MissingDep",
                    "return": None,
                }

                handler = on(undecorated)

                assert handler._event_types == (SampleEvent,)  # type: ignore[attr-defined]


def describe_unresolvable_return_annotation():
    # A handler must construct the events it returns, so the classes are
    # already importable at run time. An unresolvable return annotation is
    # always a defect. Raise instead of drawing a silent "?" edge.

    def when_the_return_annotation_does_not_resolve():

        def it_raises_naming_the_annotation():
            @on(SampleEvent)
            def handler(event: SampleEvent) -> SampleEvent:
                return SampleEvent()

            handler.__annotations__["return"] = "MissingReturnEvent"

            with pytest.raises(TypeError) as exc:
                EventGraph([handler])

            message = str(exc.value)
            assert "handler" in message
            assert "MissingReturnEvent" in message


class _CardMixin:
    _event_mixin = True


def describe_return_annotation_that_is_not_an_event():
    # The return annotation builds the topology. A class that is not an Event
    # draws no edge, so the handler looked like a side effect and its events
    # were never routed.

    def when_the_return_annotation_is_an_event_mixin():

        def it_raises_naming_the_handler_and_the_class():
            @on(SampleEvent)
            def handler(event: SampleEvent) -> _CardMixin:
                return _CardMixin()

            with pytest.raises(TypeError) as exc:
                EventGraph([handler])

            message = str(exc.value)
            assert "handler" in message
            assert "_CardMixin" in message

    def when_a_union_member_is_not_an_event():

        def it_raises_naming_that_member():
            @on(SampleEvent)
            def handler(event: SampleEvent) -> SampleEvent | int | None:
                return None

            with pytest.raises(TypeError, match="int"):
                EventGraph([handler])


def describe_stacked_on_decorators():

    def when_combining_event_types_in_one_decorator():

        def it_runs_the_single_decorator_multi_event_form_on_each_event():
            @on(EventA, EventB)
            def h(event: EventA | EventB) -> Seen:
                return Seen()

            graph = EventGraph([h])
            assert graph.invoke(EventA()).latest(Seen) == Seen()
            assert graph.invoke(EventB()).latest(Seen) == Seen()

    def when_stacking_explicit_decorators():

        def it_raises_naming_handler_existing_subscription_and_multi_event_form():
            with pytest.raises(ValueError) as exc:

                @on(EventA)
                @on(EventB)
                def h(event: EventA | EventB) -> Seen:
                    return Seen()

            msg = str(exc.value)
            assert "h" in msg
            assert "already subscribes to EventB via @on" in msg
            assert (
                "Combine event types and modifiers in one @on(A, B, ...) decorator."
                in msg
            )

        def it_raises_for_identical_event_types():
            with pytest.raises(ValueError, match="EventA"):

                @on(EventA)
                @on(EventA)
                def h(event: EventA) -> None:
                    return None

    def when_stacking_bare_on():

        def it_raises_value_error_above_explicit_on_for_union_annotation():
            with pytest.raises(ValueError, match="EventB"):

                @on
                @on(EventB)
                def h(event: EventA | EventB) -> None:
                    return None

        def it_raises_value_error_above_explicit_on_for_single_annotation():
            with pytest.raises(ValueError, match="EventB"):

                @on
                @on(EventB)
                def h(event: EventA) -> None:
                    return None

        def it_raises_value_error_below_explicit_on():
            with pytest.raises(ValueError, match="EventB"):

                @on(EventA)
                @on
                def h(event: EventB) -> None:
                    return None

    def when_stacking_modifiers_only_on():

        def it_raises_value_error_above_explicit_on_for_union_annotation():
            with pytest.raises(ValueError, match="EventB"):

                @on(raises=_DomainError)
                @on(EventB)
                def h(event: EventA | EventB) -> None:
                    return None

        def it_raises_value_error_below_explicit_on():
            with pytest.raises(ValueError, match="EventB"):

                @on(EventA)
                @on(raises=_DomainError)
                def h(event: EventB) -> None:
                    return None

    def when_stacking_distinct_field_matchers():

        def it_raises_pointing_to_separate_handlers():
            with pytest.raises(ValueError) as exc:

                @on(Resumed, interrupted=ApprovalRequested)
                @on(Resumed, interrupted=OtherInterrupted)
                def h(event: Resumed) -> None:
                    return None

            msg = str(exc.value)
            assert "already subscribes to Resumed via @on" in msg
            assert "@on(Resumed)" not in msg
            assert "separate field matchers" in msg
            assert "separate handlers" in msg

    def when_stacking_across_a_wrapper():

        def it_raises_through_functools_wraps_empty_updated():
            def passthrough(fn):
                @functools.wraps(fn, updated=())
                def wrapped(*args, **kwargs):
                    return fn(*args, **kwargs)

                return wrapped

            with pytest.raises(ValueError, match="EventB"):

                @on(EventA)
                @passthrough
                @on(EventB)
                def h(event: EventA | EventB) -> None:
                    return None

    def when_decorating_an_inline_command_handler():

        def it_raises_at_topology_build_for_decorated_inline_method():
            with pytest.raises(ValueError) as exc:
                EventTopology([_DecoratedInlineDomain.Place])

            msg = str(exc.value)
            assert "_DecoratedInlineDomain.Place" in msg
            assert "Remove @on" in msg
            assert "class attributes" in msg

        def it_raises_at_decoration_for_built_inline_command_handler():
            EventTopology([_PlainInlineDomain.Place])
            EventTopology([_PlainInlineDomain.Place])

            with pytest.raises(ValueError) as exc:
                on(EventA)(_PlainInlineDomain.Place.__command_handler__)

            msg = str(exc.value)
            assert "_PlainInlineDomain.Place" in msg
            assert "Remove @on" in msg

    def when_wrapping_another_command_handler():

        def it_raises_type_error_for_already_bound_command():
            EventTopology([_PlainInlineDomain.Place])
            built = _PlainInlineDomain.Place.__command_handler__
            assert built is not None

            @functools.wraps(built, updated=())
            def wrapped(self):
                return built(self)

            class _WrappedDomain(Namespace):
                class Other(Command):
                    handle = wrapped

            with pytest.raises(TypeError, match="already bound"):
                EventTopology([_WrappedDomain.Other])

    def when_stamping_a_command_handler_directly():

        def it_is_idempotent_for_the_same_command():
            def handle(self) -> None:
                return None

            first = stamp_command_handler(handle, _PlainInlineDomain.Place)
            second = stamp_command_handler(handle, _PlainInlineDomain.Place)

            assert first is handle
            assert second is handle
            assert handle._event_types == (_PlainInlineDomain.Place,)  # type: ignore[attr-defined]
            assert handle._inline_command is _PlainInlineDomain.Place  # type: ignore[attr-defined]

        def it_is_idempotent_for_a_wrapper_around_the_same_command_handler():
            cmd = _PlainInlineDomain.Place
            EventTopology([cmd])
            built = cmd.__command_handler__
            assert built is not None

            @functools.wraps(built, updated=())
            def wrapped(self):
                return built(self)

            stamped = stamp_command_handler(wrapped, cmd)

            assert stamped is wrapped
            assert wrapped._event_types == (cmd,)  # type: ignore[attr-defined]
            assert wrapped._inline_command is cmd  # type: ignore[attr-defined]

    def when_a_second_decorator_fails():

        def it_keeps_all_inner_attributes_and_dispatch_intact():
            def pred(log: EventLog) -> bool:
                return True

            def other_pred(log: EventLog) -> bool:
                return False

            policy = RetryPolicy(max_attempts=2)

            @on(
                Resumed,
                raises=_DomainError,
                interrupted=OtherInterrupted,
                node_name="inner_node",
                previously="old_node",
                invariants={MustBeTrue: pred},
                retry=policy,
            )
            def h(event: Resumed) -> Seen:
                return Seen()

            with pytest.raises(ValueError):
                on(
                    Resumed,
                    raises=_OtherError,
                    interrupted=ApprovalRequested,
                    node_name="outer_node",
                    previously="other_old",
                    invariants={Rule: other_pred},
                    retry=RetryPolicy(max_attempts=5),
                )(h)

            assert h._event_types == (Resumed,)  # type: ignore[attr-defined]
            assert h._raises == (_DomainError,)  # type: ignore[attr-defined]
            assert h._field_matchers == {"interrupted": OtherInterrupted}  # type: ignore[attr-defined]
            assert h._node_name == "inner_node"  # type: ignore[attr-defined]
            assert h._previous_names == ("old_node",)  # type: ignore[attr-defined]
            assert h._invariants == ((MustBeTrue, pred),)  # type: ignore[attr-defined]
            assert h._retry == policy  # type: ignore[attr-defined]

            meta = HandlerMeta.of(h, readables={})
            assert meta.event_types == (Resumed,)
            assert meta.node_name == "inner_node"
            assert meta.previous_names == ("old_node",)
            assert meta.raises == (_DomainError,)
            assert meta.invariants == ((MustBeTrue, pred),)
            assert meta.retry == policy
            assert meta.field_matchers == (("interrupted", OtherInterrupted, True),)

            @on(HandlerRaised, exception=_DomainError)
            def catch(event: HandlerRaised) -> None:
                return None

            graph = EventGraph([h, catch])
            assert (
                graph.invoke(Resumed(interrupted=OtherInterrupted())).latest(Seen)
                == Seen()
            )
            assert (
                graph.invoke(Resumed(interrupted=ApprovalRequested())).latest(Seen)
                is None
            )
