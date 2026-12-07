"""Tests for declared handler exceptions via ``raises=`` + ``HandlerRaised``."""

import asyncio
from typing import Any, ClassVar

import pytest
from conftest import ApprovalRequested, Ended, Started
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt as lg_interrupt

from langgraph_events import (
    Cancelled,
    Command,
    DomainEvent,
    EventGraph,
    EventTopology,
    HandlerRaised,
    IntegrationEvent,
    Namespace,
    RetryPolicy,
    emit_custom,
    on,
)

# Module-level exception + event classes so LangGraph/typing can resolve them.


class DomainError(Exception):
    """A domain exception declared on handlers."""


class ChildError(DomainError):
    """Specialisation of DomainError for MRO matching tests."""


class OtherError(Exception):
    """A second unrelated exception used for multi-raise tests."""


class RecoveryRequested(IntegrationEvent):
    handler: str = ""


class FallbackRan(IntegrationEvent):
    reason: str = ""


class SiblingRan(IntegrationEvent):
    pass


@on(Started)
def _undeclared_raiser(event: Started) -> Ended:
    raise OtherError("undeclared")


@on(Started)
def _sibling(event: Started) -> SiblingRan:
    return SiblingRan()


@on(HandlerRaised)
def _catch_all(event: HandlerRaised) -> FallbackRan:
    return FallbackRan(reason=type(event.exception).__name__)


class _UncoveredInline(Namespace):
    class Sync(Command):
        raises: ClassVar = (DomainError,)

        class Synced(DomainEvent):
            pass

        def handle(self) -> _UncoveredInline.Sync.Synced:
            raise DomainError("boom")


def describe_raises():

    def describe_compile_time_coverage():

        def when_declared_raise():

            def with_no_catcher():

                def it_rejects():
                    @on(Started, raises=DomainError)
                    def raiser(event: Started) -> Ended:
                        raise DomainError("boom")

                    with pytest.raises(TypeError, match=r"DomainError.*no handler"):
                        EventGraph([raiser])

            def with_no_catcher_for_an_inline_command():

                def it_names_the_command_not_the_method():
                    # An inline handler is named by its command, not its
                    # method (`handle`/positional `handle_2`). The coverage
                    # error must identify the claimant the user can find. #108
                    with pytest.raises(TypeError) as excinfo:
                        EventGraph([_UncoveredInline.Sync])
                    assert str(excinfo.value).startswith(
                        "Handler 'test_raises._UncoveredInline.Sync.handle' "
                        "(node '_UncoveredInline.Sync') declares raises=(DomainError)"
                    )

            def with_matching_catcher():

                def it_accepts():
                    @on(Started, raises=DomainError)
                    def raiser(event: Started) -> Ended:
                        raise DomainError("boom")

                    @on(HandlerRaised, exception=DomainError)
                    def catcher(event: HandlerRaised) -> FallbackRan:
                        return FallbackRan(reason="caught")

                    EventGraph([raiser, catcher])  # must not raise

            def with_universal_catcher():

                def it_accepts():
                    @on(Started, raises=DomainError)
                    def raiser(event: Started) -> Ended:
                        raise DomainError("boom")

                    @on(HandlerRaised)
                    def catcher(event: HandlerRaised) -> FallbackRan:
                        return FallbackRan(reason="caught any")

                    EventGraph([raiser, catcher])

        def when_child_declared():

            def with_parent_catcher():

                def it_accepts():
                    @on(Started, raises=ChildError)
                    def raiser(event: Started) -> Ended:
                        raise ChildError("boom")

                    @on(HandlerRaised, exception=DomainError)
                    def catcher(event: HandlerRaised) -> FallbackRan:
                        return FallbackRan(reason="caught by parent")

                    EventGraph([raiser, catcher])

        def when_parent_declared():

            def with_child_catcher():

                def it_rejects():
                    @on(Started, raises=DomainError)
                    def raiser(event: Started) -> Ended:
                        raise DomainError("boom")

                    @on(HandlerRaised, exception=ChildError)
                    def catcher(event: HandlerRaised) -> FallbackRan:
                        return FallbackRan(reason="too narrow")

                    with pytest.raises(TypeError, match=r"DomainError.*no handler"):
                        EventGraph([raiser, catcher])

        def when_catcher_has_non_exception_field_matcher():

            def it_does_not_count_as_coverage():
                # A catcher that filters on a non-`exception` field (here
                # `event=`) only fires for a subset of HandlerRaised events.
                # The coverage check must not treat it as a universal catcher,
                # otherwise the compile passes but the raise silently drops
                # at runtime.
                class OtherStart(IntegrationEvent):
                    pass

                @on(Started, raises=DomainError)
                def raiser(event: Started) -> Ended:
                    raise DomainError("boom")

                @on(HandlerRaised, source_event=OtherStart)
                def narrow_catcher(event: HandlerRaised) -> FallbackRan:
                    return FallbackRan(reason="never")

                with pytest.raises(TypeError, match=r"DomainError.*no handler"):
                    EventGraph([raiser, narrow_catcher])

            def it_still_counts_exception_matcher_alongside_other_matchers():
                # A catcher with BOTH an exception filter AND another filter
                # should still count — the exception filter is what determines
                # coverage semantics; additional filters just narrow further.
                # (This test documents the intent — the current implementation
                # treats this as uncovered because we conservatively skip
                # catchers with any non-exception matcher. If this assertion
                # fails, decide whether to relax the check or keep the
                # conservative behaviour.)
                class OtherStart(IntegrationEvent):
                    pass

                @on(Started, raises=DomainError)
                def raiser(event: Started) -> Ended:
                    raise DomainError("boom")

                @on(HandlerRaised, exception=DomainError, source_event=OtherStart)
                def partial_catcher(event: HandlerRaised) -> FallbackRan:
                    return FallbackRan(reason="never")

                # Conservative: this is NOT treated as covering, because the
                # `source_event=OtherStart` filter can silently exclude
                # legitimate raises from `Started`. The user must drop the
                # extra filter or add a broader catcher.
                with pytest.raises(TypeError, match=r"DomainError.*no handler"):
                    EventGraph([raiser, partial_catcher])

        def when_chained_raise_across_catchers():

            def it_covers_each_link_independently():
                @on(Started, raises=DomainError)
                def raiser(event: Started) -> Ended:
                    raise DomainError("boom")

                @on(HandlerRaised, exception=DomainError, raises=OtherError)
                def intermediate(event: HandlerRaised) -> FallbackRan:
                    raise OtherError("chained")

                @on(HandlerRaised, exception=OtherError)
                def final(event: HandlerRaised) -> FallbackRan:
                    return FallbackRan(reason="final caught")

                EventGraph([raiser, intermediate, final])

    def describe_runtime_sync():

        def it_emits_handler_raised_and_routes_to_catcher():
            @on(Started, raises=DomainError)
            def raiser(event: Started) -> Ended:
                raise DomainError("boom")

            @on(HandlerRaised, exception=DomainError)
            def catcher(event: HandlerRaised) -> FallbackRan:
                return FallbackRan(reason=str(event.exception))

            graph = EventGraph([raiser, catcher])
            log = graph.invoke(Started(data="hi"))
            assert log.latest(FallbackRan) == FallbackRan(reason="boom")
            hr = log.latest(HandlerRaised)
            assert hr is not None
            assert hr.handler == "raiser"
            assert isinstance(hr.exception, DomainError)

        def it_source_event_field_matcher_and_injection_work_together():
            # Prior to the rename, writing `event=SomeType` would have
            # collided with the handler's positional `event` parameter at
            # dispatch (`TypeError: got multiple values for argument 'event'`).
            # After renaming the HandlerRaised field to `source_event`, the
            # field matcher + injection works cleanly.
            captured: list[Started] = []

            @on(Started, raises=DomainError)
            def raiser(event: Started) -> Ended:
                raise DomainError("boom")

            # Broad catcher to satisfy coverage — the `source_event`-filtered
            # catcher is conservatively ignored by the coverage check.
            @on(HandlerRaised, exception=DomainError)
            def fallback(event: HandlerRaised) -> FallbackRan:
                return FallbackRan(reason="fallback")

            @on(HandlerRaised, source_event=Started)
            def narrow(event: HandlerRaised, source_event: Started) -> None:
                captured.append(source_event)

            graph = EventGraph([raiser, fallback, narrow])
            graph.invoke(Started(data="hi"))
            assert len(captured) == 1
            assert isinstance(captured[0], Started)
            assert captured[0].data == "hi"

        def it_injects_typed_exception_into_catcher_parameter():
            captured: list[Exception] = []

            @on(Started, raises=DomainError)
            def raiser(event: Started) -> Ended:
                raise DomainError("msg")

            @on(HandlerRaised, exception=DomainError)
            def catcher(event: HandlerRaised, exception: DomainError) -> FallbackRan:
                captured.append(exception)
                return FallbackRan(reason="ok")

            graph = EventGraph([raiser, catcher])
            graph.invoke(Started(data="hi"))
            assert len(captured) == 1
            assert isinstance(captured[0], DomainError)

        def it_routes_third_party_exception():
            @on(Started, raises=TimeoutError)
            def raiser(event: Started) -> Ended:
                raise TimeoutError("slow")

            @on(HandlerRaised, exception=TimeoutError)
            def catcher(event: HandlerRaised) -> FallbackRan:
                return FallbackRan(reason="timed out")

            graph = EventGraph([raiser, catcher])
            log = graph.invoke(Started(data="hi"))
            assert log.latest(FallbackRan).reason == "timed out"

        def it_routes_each_exception_in_tuple_to_correct_catcher():
            @on(Started, raises=(DomainError, OtherError))
            def raiser(event: Started) -> Ended:
                raise OtherError("second")

            @on(HandlerRaised, exception=DomainError)
            def catch_domain(event: HandlerRaised) -> FallbackRan:
                return FallbackRan(reason="domain")

            @on(HandlerRaised, exception=OtherError)
            def catch_other(event: HandlerRaised) -> FallbackRan:
                return FallbackRan(reason="other")

            graph = EventGraph([raiser, catch_domain, catch_other])
            log = graph.invoke(Started(data="hi"))
            assert log.latest(FallbackRan).reason == "other"

        def it_universal_handler_raised_catches_any():
            @on(Started, raises=DomainError)
            def raiser(event: Started) -> Ended:
                raise DomainError("boom")

            @on(HandlerRaised)
            def catcher(event: HandlerRaised) -> FallbackRan:
                return FallbackRan(reason="universal")

            graph = EventGraph([raiser, catcher])
            log = graph.invoke(Started(data="hi"))
            assert log.latest(FallbackRan).reason == "universal"

    def describe_runtime_async():

        async def it_emits_handler_raised_from_async_handler():
            @on(Started, raises=DomainError)
            async def raiser(event: Started) -> Ended:
                raise DomainError("async boom")

            @on(HandlerRaised, exception=DomainError)
            async def catcher(event: HandlerRaised) -> FallbackRan:
                return FallbackRan(reason=str(event.exception))

            graph = EventGraph([raiser, catcher])
            log = await graph.ainvoke(Started(data="hi"))
            assert log.latest(FallbackRan) == FallbackRan(reason="async boom")

    def describe_undeclared_raise():

        def when_not_in_raises_clause():

            def it_bubbles_up():
                @on(Started)
                def raiser(event: Started) -> Ended:
                    raise DomainError("undeclared")

                graph = EventGraph([raiser])
                with pytest.raises(DomainError, match="undeclared"):
                    graph.invoke(Started(data="hi"))

        def when_raised_type_differs_from_declaration():

            def it_bubbles_up():
                @on(Started, raises=DomainError)
                def raiser(event: Started) -> Ended:
                    raise OtherError("different")

                @on(HandlerRaised, exception=DomainError)
                def catcher(event: HandlerRaised) -> FallbackRan:
                    return FallbackRan(reason="never")

                graph = EventGraph([raiser, catcher])
                with pytest.raises(OtherError, match="different"):
                    graph.invoke(Started(data="hi"))

    def describe_framework_errors_are_not_swallowed():

        def it_does_not_wrap_sync_async_mismatch_error():
            # A handler declaring raises=RuntimeError must NOT capture the
            # framework's sync/async-mismatch diagnostic — that's a programmer
            # error, not a domain error, and must propagate.
            @on(Started, raises=RuntimeError)
            async def async_handler(event: Started) -> Ended:
                return Ended(result="never")

            @on(HandlerRaised, exception=RuntimeError)
            def catcher(event: HandlerRaised) -> FallbackRan:
                return FallbackRan(reason="swallowed")

            graph = EventGraph([async_handler, catcher])

            async def outer() -> None:
                graph.invoke(Started(data="hi"))

            with pytest.raises(RuntimeError, match=r"async but invoke\(\) was called"):
                asyncio.run(outer())

    def describe_cancellation_regression():

        async def it_still_produces_cancelled_for_asyncio_cancel():
            @on(Started)
            async def slow(event: Started) -> Ended:
                await asyncio.sleep(10)
                return Ended(result="never")

            graph = EventGraph([slow])
            task = asyncio.create_task(graph.ainvoke(Started(data="hi")))
            await asyncio.sleep(0.01)
            task.cancel()
            try:
                log = await task
            except asyncio.CancelledError:
                return  # acceptable: framework surfaced cancel as-is
            assert log.latest(Cancelled) is not None

    def describe_emit_custom_before_raise():

        def when_handler_raises():

            async def it_still_delivers_custom_event():
                from langgraph_events.stream import CustomEventFrame

                @on(Started, raises=DomainError)
                def raiser(event: Started) -> Ended:
                    emit_custom("tool.progress", {"pct": 50})
                    raise DomainError("after emit")

                @on(HandlerRaised, exception=DomainError)
                def catcher(event: HandlerRaised) -> FallbackRan:
                    return FallbackRan(reason="caught")

                graph = EventGraph([raiser, catcher])
                items = [
                    item
                    async for item in graph.astream_events(
                        Started(data="hi"),
                        include_custom_events=True,
                    )
                ]
                custom = [i for i in items if isinstance(i, CustomEventFrame)]
                assert len(custom) == 1
                assert custom[0].name == "tool.progress"


def describe_on_undeclared_raise():

    def when_the_value_is_unknown():

        def it_refuses_the_graph():
            with pytest.raises(ValueError, match="on_undeclared_raise must be"):
                EventGraph([_sibling], on_undeclared_raise="ignore")  # type: ignore[arg-type]

    def when_raise():

        def it_is_the_default_and_the_error_propagates():
            graph = EventGraph([_undeclared_raiser, _sibling, _catch_all])
            with pytest.raises(OtherError, match="undeclared"):
                graph.invoke(Started(data="hi"))

    def when_emit():

        def with_no_catcher():

            def it_refuses_the_graph():
                with pytest.raises(TypeError, match="no handler catches Exception"):
                    EventGraph([_undeclared_raiser], on_undeclared_raise="emit")

        def with_only_a_narrow_catcher():

            def it_refuses_the_graph():
                @on(HandlerRaised, exception=DomainError)
                def narrow(event: HandlerRaised) -> FallbackRan:
                    return FallbackRan(reason="narrow")

                with pytest.raises(TypeError, match="no handler catches Exception"):
                    EventGraph([_sibling, narrow], on_undeclared_raise="emit")

        def with_a_catcher_filtered_on_another_field():

            def it_refuses_the_graph():
                @on(HandlerRaised, source_event=Started)
                def filtered(event: HandlerRaised) -> FallbackRan:
                    return FallbackRan(reason="filtered")

                with pytest.raises(TypeError, match="no handler catches Exception"):
                    EventGraph([_sibling, filtered], on_undeclared_raise="emit")

        def with_a_catcher_for_exception():

            def it_accepts_the_graph():
                @on(HandlerRaised, exception=Exception)
                def broad(event: HandlerRaised) -> FallbackRan:
                    return FallbackRan(reason="broad")

                EventGraph([_sibling, broad], on_undeclared_raise="emit")

        def with_a_topology():

            def with_no_catcher():

                def it_refuses_the_graph():
                    topology = EventTopology([_undeclared_raiser])
                    with pytest.raises(TypeError, match="no handler catches Exception"):
                        EventGraph.of(topology, on_undeclared_raise="emit")

            def with_a_catch_all():

                def it_emits_handler_raised():
                    topology = EventTopology([_undeclared_raiser, _catch_all])
                    graph = EventGraph.of(topology, on_undeclared_raise="emit")
                    log = graph.invoke(Started(data="hi"))
                    assert log.latest(FallbackRan) == FallbackRan(reason="OtherError")

        def with_an_undeclared_raise():

            def it_emits_handler_raised_to_the_catcher():
                graph = EventGraph(
                    [_undeclared_raiser, _catch_all], on_undeclared_raise="emit"
                )
                log = graph.invoke(Started(data="hi"))
                raised = log.latest(HandlerRaised)
                assert raised is not None
                assert raised.handler == "_undeclared_raiser"
                assert isinstance(raised.exception, OtherError)
                assert log.latest(FallbackRan) == FallbackRan(reason="OtherError")

            def it_keeps_the_events_of_the_sibling_handler():
                graph = EventGraph(
                    [_undeclared_raiser, _sibling, _catch_all],
                    on_undeclared_raise="emit",
                )
                log = graph.invoke(Started(data="hi"))
                assert log.latest(SiblingRan) is not None

            async def it_emits_handler_raised_from_an_async_handler():
                @on(Started)
                async def raiser(event: Started) -> Ended:
                    raise OtherError("async undeclared")

                graph = EventGraph(
                    [raiser, _sibling, _catch_all], on_undeclared_raise="emit"
                )
                log = await graph.ainvoke(Started(data="hi"))
                assert log.latest(FallbackRan) == FallbackRan(reason="OtherError")
                assert log.latest(SiblingRan) is not None

        def with_a_declared_raise():

            def it_routes_to_the_specific_catcher_as_before():
                @on(Started, raises=DomainError)
                def raiser(event: Started) -> Ended:
                    raise DomainError("declared")

                @on(HandlerRaised, exception=DomainError)
                def specific(event: HandlerRaised) -> SiblingRan:
                    return SiblingRan()

                graph = EventGraph(
                    [raiser, specific, _catch_all], on_undeclared_raise="emit"
                )
                log = graph.invoke(Started(data="hi"))
                assert log.latest(SiblingRan) is not None
                assert log.latest(FallbackRan) == FallbackRan(reason="DomainError")

        def with_a_retry_policy():

            def it_retries_in_scope_then_emits_handler_raised():
                attempts: list[int] = []

                @on(
                    Started,
                    raises=ConnectionError,
                    retry=RetryPolicy(max_attempts=3, base_delay=0, jitter=False),
                )
                def raiser(event: Started) -> Ended:
                    attempts.append(1)
                    raise ConnectionError("flaky")

                graph = EventGraph([raiser, _catch_all], on_undeclared_raise="emit")
                log = graph.invoke(Started(data="hi"))
                assert len(attempts) == 3
                assert log.latest(FallbackRan) == FallbackRan(reason="ConnectionError")

            def it_does_not_retry_an_undeclared_raise():
                attempts: list[int] = []

                @on(
                    Started,
                    raises=ConnectionError,
                    retry=RetryPolicy(max_attempts=3, base_delay=0, jitter=False),
                )
                def raiser(event: Started) -> Ended:
                    attempts.append(1)
                    raise OtherError("not transient")

                graph = EventGraph([raiser, _catch_all], on_undeclared_raise="emit")
                log = graph.invoke(Started(data="hi"))
                assert len(attempts) == 1
                assert log.latest(FallbackRan) == FallbackRan(reason="OtherError")

        def with_a_catcher_that_raises():

            def it_propagates_the_error_of_the_catcher():
                calls: list[int] = []

                @on(HandlerRaised)
                def failing(event: HandlerRaised) -> FallbackRan:
                    calls.append(1)
                    raise DomainError("catcher bug")

                graph = EventGraph(
                    [_undeclared_raiser, failing], on_undeclared_raise="emit"
                )
                with pytest.raises(DomainError, match="catcher bug"):
                    graph.invoke(Started(data="hi"))
                assert calls == [1]

        def with_a_handler_that_reacts_to_a_catcher():

            def it_propagates_the_error_of_the_handler():
                calls: list[int] = []

                @on(HandlerRaised)
                def compensating(event: HandlerRaised) -> RecoveryRequested:
                    return RecoveryRequested(handler=event.handler)

                @on(RecoveryRequested)
                def recover(event: RecoveryRequested) -> FallbackRan:
                    calls.append(1)
                    raise DomainError("recovery bug")

                graph = EventGraph(
                    [_undeclared_raiser, compensating, recover],
                    on_undeclared_raise="emit",
                )
                with pytest.raises(DomainError, match="recovery bug"):
                    graph.invoke(Started(data="hi"))
                assert calls == [1]

        def with_a_raw_langgraph_interrupt():

            def it_pauses_the_run_and_emits_no_handler_raised():
                @on(Started)
                def ask(event: Started) -> Ended:
                    lg_interrupt(ApprovalRequested(draft="raw"))
                    return Ended(result="never")

                graph = EventGraph(
                    [ask, _catch_all],
                    on_undeclared_raise="emit",
                    checkpointer=InMemorySaver(),
                )
                config: Any = {"configurable": {"thread_id": "raw"}}
                log = graph.invoke(Started(data="hi"), config=config)
                assert log.latest(HandlerRaised) is None
                assert graph.compiled.get_state(config).interrupts

        def with_a_framework_diagnostic():

            def it_propagates_the_diagnostic():
                @on(Started)
                async def async_handler(event: Started) -> Ended:
                    return Ended(result="never")

                graph = EventGraph(
                    [async_handler, _catch_all], on_undeclared_raise="emit"
                )

                async def outer() -> None:
                    graph.invoke(Started(data="hi"))

                with pytest.raises(
                    RuntimeError, match=r"async but invoke\(\) was called"
                ):
                    asyncio.run(outer())
