"""EventGraph.get_phase(): which questions of a thread are open now.

A client that answers the questions of a thread reads the phase, not
``get_state()``. These suites pin each phase on real checkpoints.
"""

import asyncio
import sys
import threading
import time
import uuid
from importlib.metadata import version
from typing import Any

import pytest
from conftest import EACH_INTERRUPT_HAS_ITS_OWN_ID, store_raw_pause
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Interrupt

from langgraph_events import (
    Abandoned,
    Cancelled,
    CancelledOnSignal,
    EventGraph,
    Failed,
    Halted,
    IntegrationEvent,
    Interrupted,
    MaxRoundsExceeded,
    NotStarted,
    OpenInterrupt,
    Reducer,
    RunPausedOnDeadline,
    RunPausedOnSignal,
    Scatter,
    Settled,
    Stopped,
    Stranded,
    ThreadPausedError,
    Unfinished,
    UnreadableInterruptError,
    Unresumable,
    UnresumableError,
    Waiting,
    on,
)
from langgraph_events.serde import NamespaceAwareSerde

_OLDER = pytest.mark.skipif(
    EACH_INTERRUPT_HAS_ITS_OWN_ID,
    reason="get_phase() reads the phase on LangGraph 1.2.20 or newer",
)
_NEWER = pytest.mark.skipif(
    not EACH_INTERRUPT_HAS_ITS_OWN_ID,
    reason="get_phase() refuses a LangGraph older than 1.2.20",
)


class Start(IntegrationEvent):
    pass


class Done(IntegrationEvent):
    pass


class Answer(IntegrationEvent):
    text: str = ""


class Question(Interrupted):
    pass


class OtherQuestion(Interrupted):
    pass


class Item(IntegrationEvent):
    name: str = ""


class ItemQuestion(Interrupted):
    name: str = ""


class Next(IntegrationEvent):
    pass


class Loop(IntegrationEvent):
    pass


class Ping(IntegrationEvent):
    pass


class Pong(IntegrationEvent):
    pass


class Refused(Halted):
    pass


class Vanishing(IntegrationEvent):
    pass


class ThirdQuestion(Interrupted):
    pass


class Extra(IntegrationEvent):
    pass


def _cfg(thread_id: str) -> Any:
    return {"configurable": {"thread_id": thread_id}}


@on(Start)
def finish(event: Start) -> Done:
    return Done()


@on(Start)
def ask(event: Start) -> Question:
    return Question()


@on(Answer)
def after(event: Answer) -> Done:
    return Done()


@on(Start)
def ask_other(event: Start) -> OtherQuestion:
    return OtherQuestion()


@on(Start)
def two_items(event: Start) -> Scatter[Item]:
    return Scatter([Item(name="first"), Item(name="second")])


@on(Item)
def ask_each(event: Item) -> ItemQuestion:
    """With the two items of ``two_items``, one step asks two questions."""
    return ItemQuestion(name=event.name)


@on(Start)
def to_next(event: Start) -> Next:
    return Next()


@on(Next)
def next_stops(event: Next) -> Done:
    raise KeyboardInterrupt


@on(Next)
def next_done(event: Next) -> Done:
    return Done()


@on(Next)
def next_refuses(event: Next) -> Refused:
    return Refused()


@on(Next)
def next_stores_extra(event: Next) -> Extra:
    """LangGraph stores the output of this step after the output of
    ``next_refuses``, in the order of the node names."""
    return Extra()


@on(Start)
def ask_third(event: Start) -> ThirdQuestion:
    return ThirdQuestion()


@on(Start, Loop)
def spin(event: Start | Loop) -> Loop:
    return Loop()


@on(Ping)
def pong(event: Ping) -> Pong:
    return Pong()


@on(Start)
def emit_vanishing(event: Start) -> Vanishing:
    return Vanishing()


def _fails_once(error: BaseException) -> Reducer[Answer, str]:
    """A reducer that raises *error* on its first call only."""
    calls: list[Answer] = []

    def seen(event: Answer) -> list[str]:
        calls.append(event)
        if len(calls) == 1:
            raise error
        return [event.text]

    return Reducer[Answer, str]("seen", event_type=Answer, fn=seen)


def _next_raises_once(error: BaseException, calls: list[Next]) -> Any:
    """A handler of `Next` that raises *error* on its first call only."""

    @on(Next)
    def next_raises_once(event: Next) -> Done:
        calls.append(event)
        if len(calls) == 1:
            raise error
        return Done()

    return next_raises_once


def _answers(log: Any) -> list[Answer]:
    return [event for event in log if isinstance(event, Answer)]


def _waiting(graph: EventGraph, thread_id: str) -> Waiting:
    graph.invoke(Start(), config=_cfg(thread_id))
    phase = graph.get_phase(_cfg(thread_id))
    assert isinstance(phase, Waiting)
    return phase


def _question_failed_after_answer(thread_id: str) -> EventGraph:
    """A graph whose question step failed after it read `Answer(text="first")`."""
    graph = EventGraph(
        [ask],
        reducers=[_fails_once(RuntimeError("reducer fails"))],
        checkpointer=InMemorySaver(),
    )
    [question] = _waiting(graph, thread_id).interrupts
    with pytest.raises(RuntimeError, match="reducer fails"):
        graph.resume(
            {question.interrupt_id: Answer(text="first")}, config=_cfg(thread_id)
        )
    return graph


def _failed_after_answer(thread_id: str) -> Failed:
    phase = _question_failed_after_answer(thread_id).get_phase(_cfg(thread_id))
    assert isinstance(phase, Failed)
    return phase


def _failing_next_to_a_question() -> EventGraph:
    """A graph that asks two parallel questions. The first answer fails `ask`."""
    return EventGraph(
        [ask, ask_other, after],
        reducers=[_fails_once(RuntimeError("reducer fails"))],
        checkpointer=InMemorySaver(),
    )


def _ask_id(phase: Waiting) -> str:
    [question] = [i for i in phase.interrupts if i.node == "ask"]
    return question.interrupt_id


def _failed_next_to_a_question(thread_id: str) -> EventGraph:
    """A graph whose step `ask` failed after its answer, next to `ask_other`.

    Both questions are stored in the first run, so the failure of the second
    run cannot come before the question of `ask_other`.
    """
    graph = _failing_next_to_a_question()
    ask_id = _ask_id(_waiting(graph, thread_id))
    with pytest.raises(RuntimeError, match="reducer fails"):
        graph.resume({ask_id: Answer(text="first")}, config=_cfg(thread_id))
    return graph


def _paused_on_two_handlers(saver: InMemorySaver, thread_id: str) -> None:
    EventGraph([ask, ask_other, after], checkpointer=saver).invoke(
        Start(), config=_cfg(thread_id)
    )


def _stranded(handlers: list[Any], **options: Any) -> EventGraph:
    """A graph of *handlers* on thread "t", paused on `ask` and `ask_other`."""
    saver = InMemorySaver()
    _paused_on_two_handlers(saver, "t")
    return EventGraph(handlers, checkpointer=saver, **options)


def _stranded_waiting(graph: EventGraph) -> tuple[OpenInterrupt, ...]:
    phase = graph.get_phase(_cfg("t"))
    assert isinstance(phase, Stranded)
    return phase.waiting


def _stranded_failed(*, third: bool) -> EventGraph:
    """A graph on thread "t" whose step `ask` failed after its answer.

    The thread paused on `ask`, `ask_other` and, with *third*, `ask_third`.
    The graph does not register `ask_other`, so its question is stranded.
    """
    first = [ask, ask_other, ask_third] if third else [ask, ask_other]
    saver = InMemorySaver()
    EventGraph([*first, after], checkpointer=saver).invoke(Start(), config=_cfg("t"))
    graph = EventGraph(
        [ask, after, pong, *([ask_third] if third else [])],
        checkpointer=saver,
        reducers=[_fails_once(RuntimeError("reducer fails"))],
    )
    [question] = [i for i in _stranded_waiting(graph) if i.node == "ask"]
    with pytest.raises(RuntimeError, match="reducer fails"):
        graph.resume({question.interrupt_id: Answer(text="first")}, config=_cfg("t"))
    return graph


def _stranded_failed_on_a_plain_step(calls: list[Start]) -> EventGraph:
    """A graph on thread "t" with a stranded question and a failed step that
    asks no question.

    In a real run the failed step raises next to a step that asks. Its error
    can then cancel that step before LangGraph stores the question. The test
    writes the stranded question through the checkpointer instead, as an
    interrupt write of a task that the graph does not schedule.
    """

    @on(Start)
    def start_raises_once(event: Start) -> Done:
        calls.append(event)
        if len(calls) == 1:
            raise RuntimeError("fails")
        return Done()

    saver = InMemorySaver()
    graph = EventGraph([start_raises_once, pong], checkpointer=saver)
    with pytest.raises(RuntimeError, match="fails"):
        graph.invoke(Start(), config=_cfg("t"))
    stored = saver.get_tuple(_cfg("t"))
    assert stored is not None
    question = Interrupt(value=OtherQuestion(), id=uuid.uuid4().hex)
    saver.put_writes(stored.config, [("__interrupt__", (question,))], str(uuid.uuid4()))
    return graph


def _dispatches_ping(graph: EventGraph, thread_id: str) -> bool:
    return graph.invoke(Ping(), config=_cfg(thread_id)).has(Pong)


async def _adispatches_ping(graph: EventGraph, thread_id: str) -> bool:
    return (await graph.ainvoke(Ping(), config=_cfg(thread_id))).has(Pong)


def _spun(thread_id: str) -> EventGraph:
    """A graph whose run on *thread_id* exceeded `max_rounds=3`."""
    graph = EventGraph([spin, pong], checkpointer=InMemorySaver(), max_rounds=3)
    graph.invoke(Start(), config=_cfg(thread_id))
    return graph


def _unfinished(calls: list[Next]) -> EventGraph:
    """A graph whose step `next_raises_once` stopped with no stored error."""
    graph = EventGraph(
        [to_next, _next_raises_once(KeyboardInterrupt(), calls), pong],
        checkpointer=InMemorySaver(),
    )
    with pytest.raises(KeyboardInterrupt):
        graph.invoke(Start(), config=_cfg("t"))
    return graph


def _slow_until_stop(stop: asyncio.Event) -> Any:
    @on(Start)
    async def slow(event: Start) -> Done:
        stop.set()
        await asyncio.sleep(100)
        return Done()

    return slow


def _slow_until_ready(ready: asyncio.Event) -> Any:
    @on(Start)
    async def slow(event: Start) -> Done:
        ready.set()
        await asyncio.sleep(100)
        return Done()

    return slow


class _ForgetsEachCheckpointId(InMemorySaver):
    """A saver that gives no checkpoint for a config that names a checkpoint id."""

    def get_tuple(self, config: Any) -> Any:
        if "checkpoint_id" in config["configurable"]:
            return None
        return super().get_tuple(config)


def _refusal_for(installed: str) -> str:
    return (
        f"get_phase() needs langgraph>=1.2.20. The installed version is "
        f"{installed}. Run: pip install 'langgraph>=1.2.20'"
    )


def describe_get_phase():
    def when_langgraph_is_older_than_1_2_20():
        @_OLDER
        def it_raises_runtime_error_that_names_the_install_command():
            graph = EventGraph([finish], checkpointer=InMemorySaver())

            with pytest.raises(RuntimeError) as raised:
                graph.get_phase(_cfg("t"))

            assert str(raised.value) == _refusal_for(version("langgraph"))

    def when_langgraph_reports_1_2_19():
        def it_raises_runtime_error_that_names_the_install_command(
            monkeypatch: pytest.MonkeyPatch,
        ):
            monkeypatch.setattr("importlib.metadata.version", lambda name: "1.2.19")
            graph = EventGraph([finish], checkpointer=InMemorySaver())

            with pytest.raises(RuntimeError) as raised:
                graph.get_phase(_cfg("t"))

            assert str(raised.value) == _refusal_for("1.2.19")

    def when_the_langgraph_version_is_not_readable():
        def it_raises_runtime_error_that_names_the_install_command(
            monkeypatch: pytest.MonkeyPatch,
        ):
            monkeypatch.setattr("importlib.metadata.version", lambda name: "main")
            graph = EventGraph([finish], checkpointer=InMemorySaver())

            with pytest.raises(RuntimeError) as raised:
                graph.get_phase(_cfg("t"))

            assert str(raised.value) == (
                "get_phase() cannot read the langgraph version 'main'. It needs "
                "langgraph>=1.2.20. Run: pip install 'langgraph>=1.2.20'"
            )

    def when_the_graph_has_no_checkpointer():
        def it_raises_value_error_that_names_get_phase():
            graph = EventGraph([finish])

            with pytest.raises(ValueError) as raised:
                graph.get_phase(_cfg("t"))

            assert str(raised.value) == (
                "get_phase() requires a checkpointer. Build the graph with "
                "EventGraph(..., checkpointer=InMemorySaver())."
            )

    def when_langgraph_is_1_2_20_or_newer():
        def when_the_thread_holds_no_event():
            @_NEWER
            def it_is_not_started():
                graph = EventGraph([finish], checkpointer=InMemorySaver())

                assert graph.get_phase(_cfg("t")) == NotStarted()

        def when_the_run_ended():
            @_NEWER
            def it_is_settled():
                graph = EventGraph([finish], checkpointer=InMemorySaver())
                graph.invoke(Start(), config=_cfg("t"))

                assert graph.get_phase(_cfg("t")) == Settled()

        def when_one_question_is_open():
            @_NEWER
            def it_holds_one_open_interrupt():
                graph = EventGraph([ask, after], checkpointer=InMemorySaver())

                [interrupt] = _waiting(graph, "t").interrupts

                assert interrupt == OpenInterrupt(
                    Question(), interrupt.interrupt_id, "ask"
                )

            @_NEWER
            def it_gives_the_id_that_resume_takes():
                graph = EventGraph([ask, after], checkpointer=InMemorySaver())
                [question] = _waiting(graph, "t").interrupts

                graph.resume({question.interrupt_id: Answer()}, config=_cfg("t"))

                assert graph.get_phase(_cfg("t")) == Settled()

        def when_two_handlers_wait_in_parallel():
            @_NEWER
            def it_gives_each_interrupt_its_own_id():
                graph = EventGraph(
                    [ask, ask_other, after], checkpointer=InMemorySaver()
                )

                first, second = _waiting(graph, "t").interrupts

                assert (first.node, second.node) == ("ask", "ask_other")
                assert first.interrupt_id != second.interrupt_id

            def when_one_is_answered():
                @_NEWER
                def it_holds_only_the_other():
                    graph = EventGraph(
                        [ask, ask_other, after], checkpointer=InMemorySaver()
                    )
                    first, second = _waiting(graph, "t").interrupts

                    graph.resume({first.interrupt_id: Answer()}, config=_cfg("t"))

                    assert graph.get_phase(_cfg("t")) == Waiting((second,))

        def when_one_step_asks_two_times():
            @_NEWER
            def it_gives_the_second_question_a_new_id():
                graph = EventGraph([two_items, ask_each], checkpointer=InMemorySaver())
                [first] = _waiting(graph, "t").interrupts
                graph.resume({first.interrupt_id: Answer()}, config=_cfg("t"))

                phase = graph.get_phase(_cfg("t"))

                assert isinstance(phase, Waiting)
                [second] = phase.interrupts
                assert second.interrupt_id != first.interrupt_id
                assert second == OpenInterrupt(
                    ItemQuestion(name="second"), second.interrupt_id, "ask_each"
                )

        def when_the_step_of_the_question_failed_after_its_answer():
            @_NEWER
            def it_is_failed_and_names_the_node():
                phase = _failed_after_answer("t")

                assert phase.nodes == ("ask",)

            @_NEWER
            def it_holds_no_waiting_interrupt():
                phase = _failed_after_answer("t")

                assert phase.waiting == ()

            def when_another_answer_is_sent():
                @_NEWER
                def it_applies_the_stored_answer():
                    graph = _question_failed_after_answer("t")

                    log = graph.resume(Answer(text="second"), config=_cfg("t"))

                    assert _answers(log) == [Answer(text="first")]

        def when_a_step_failed_next_to_a_waiting_step():
            @_NEWER
            def it_is_failed_and_holds_the_waiting_interrupt():
                graph = _failed_next_to_a_question("t")

                phase = graph.get_phase(_cfg("t"))

                assert isinstance(phase, Failed)
                assert phase.nodes == ("ask",)
                [waiting] = phase.waiting
                assert (waiting.node, waiting.value) == ("ask_other", OtherQuestion())

            def when_the_waiting_interrupt_is_answered():
                @_NEWER
                def it_runs_the_failed_step_again():
                    graph = _failed_next_to_a_question("t")
                    phase = graph.get_phase(_cfg("t"))
                    assert isinstance(phase, Failed)
                    [waiting] = phase.waiting

                    log = graph.resume(
                        {waiting.interrupt_id: Answer(text="second")},
                        config=_cfg("t"),
                    )

                    assert _answers(log) == [
                        Answer(text="first"),
                        Answer(text="second"),
                    ]

        def when_a_step_failed_and_no_interrupt_is_open():
            @_NEWER
            def it_holds_no_waiting_interrupt():
                calls: list[Next] = []
                graph = EventGraph(
                    [to_next, _next_raises_once(RuntimeError("fails"), calls)],
                    checkpointer=InMemorySaver(),
                )
                with pytest.raises(RuntimeError, match="fails"):
                    graph.invoke(Start(), config=_cfg("t"))

                assert graph.get_phase(_cfg("t")) == Failed(("next_raises_once",), ())

            def when_a_new_event_follows():
                @_NEWER
                def it_drops_the_failed_step_silently():
                    calls: list[Next] = []
                    graph = EventGraph(
                        [
                            to_next,
                            _next_raises_once(RuntimeError("fails"), calls),
                            pong,
                        ],
                        checkpointer=InMemorySaver(),
                    )
                    with pytest.raises(RuntimeError, match="fails"):
                        graph.invoke(Start(), config=_cfg("t"))

                    log = graph.invoke(Ping(), config=_cfg("t"))

                    assert [type(event) for event in log] == [Start, Next, Ping, Pong]
                    assert len(calls) == 1

            def when_the_thread_is_resumed():
                @_NEWER
                def it_runs_the_failed_step_again():
                    calls: list[Next] = []
                    graph = EventGraph(
                        [to_next, _next_raises_once(RuntimeError("fails"), calls)],
                        checkpointer=InMemorySaver(),
                    )
                    with pytest.raises(RuntimeError, match="fails"):
                        graph.invoke(Start(), config=_cfg("t"))

                    log = graph.resume(Ping(), config=_cfg("t"))

                    assert [type(event) for event in log] == [Start, Next, Done]
                    assert len(calls) == 2

            def when_the_thread_is_abandoned():
                @_NEWER
                def it_is_stopped_and_dispatches_a_new_event():
                    calls: list[Next] = []
                    graph = EventGraph(
                        [
                            to_next,
                            _next_raises_once(RuntimeError("fails"), calls),
                            pong,
                        ],
                        checkpointer=InMemorySaver(),
                    )
                    with pytest.raises(RuntimeError, match="fails"):
                        graph.invoke(Start(), config=_cfg("t"))

                    graph.event_store.abandon(_cfg("t"), require_interrupt=False)

                    assert graph.get_phase(_cfg("t")) == Stopped(Abandoned())
                    assert _dispatches_ping(graph, "t")
                    assert len(calls) == 1

        def when_a_step_stopped():
            def without_a_stored_error():
                @_NEWER
                def it_is_unfinished():
                    graph = EventGraph(
                        [to_next, next_stops], checkpointer=InMemorySaver()
                    )
                    with pytest.raises(KeyboardInterrupt):
                        graph.invoke(Start(), config=_cfg("t"))

                    assert graph.get_phase(_cfg("t")) == Unfinished(("next_stops",))

                def when_the_thread_is_resumed():
                    @_NEWER
                    def it_runs_the_steps_that_are_left():
                        calls: list[Next] = []
                        graph = _unfinished(calls)

                        log = graph.resume(Ping(), config=_cfg("t"))

                        assert len(calls) == 2
                        assert log.has(Done)

                    @_NEWER
                    def it_does_not_store_the_resume_event():
                        graph = _unfinished([])

                        log = graph.resume(Ping(), config=_cfg("t"))

                        assert not log.has(Ping)

                def when_a_new_event_follows():
                    @_NEWER
                    def it_drops_the_steps_that_are_left_silently():
                        calls: list[Next] = []
                        graph = _unfinished(calls)

                        log = graph.invoke(Ping(), config=_cfg("t"))

                        assert [type(event) for event in log] == [
                            Start,
                            Next,
                            Ping,
                            Pong,
                        ]
                        assert len(calls) == 1

                def when_the_thread_is_abandoned():
                    @_NEWER
                    def it_is_stopped_on_abandoned():
                        graph = _unfinished([])

                        graph.event_store.abandon(_cfg("t"), require_interrupt=False)

                        assert graph.get_phase(_cfg("t")) == Stopped(Abandoned())

            def when_it_read_an_answer():
                @_NEWER
                def it_keeps_the_question_open_under_the_same_id():
                    graph = EventGraph(
                        [ask],
                        reducers=[_fails_once(KeyboardInterrupt())],
                        checkpointer=InMemorySaver(),
                    )
                    [before] = _waiting(graph, "t").interrupts
                    with pytest.raises(KeyboardInterrupt):
                        graph.resume({before.interrupt_id: Answer()}, config=_cfg("t"))

                    phase = graph.get_phase(_cfg("t"))

                    assert phase == Waiting((before,))

                def when_the_question_is_answered_again():
                    @_NEWER
                    def it_keeps_only_the_second_answer():
                        graph = EventGraph(
                            [ask],
                            reducers=[_fails_once(KeyboardInterrupt())],
                            checkpointer=InMemorySaver(),
                        )
                        [question] = _waiting(graph, "t").interrupts
                        answer_by_id = question.interrupt_id
                        with pytest.raises(KeyboardInterrupt):
                            graph.resume(
                                {answer_by_id: Answer(text="first")}, config=_cfg("t")
                            )

                        log = graph.resume(
                            {answer_by_id: Answer(text="second")}, config=_cfg("t")
                        )

                        assert _answers(log) == [Answer(text="second")]

        def when_the_run_stopped_on_a_deadline():
            def _paused(thread_id: str) -> EventGraph:
                graph = EventGraph(
                    [to_next, next_done, pong], checkpointer=InMemorySaver()
                )
                graph.invoke(
                    Start(), config=_cfg(thread_id), deadline=time.monotonic() - 1.0
                )
                return graph

            @_NEWER
            def it_is_stopped_on_the_deadline_event():
                phase = _paused("t").get_phase(_cfg("t"))

                assert isinstance(phase, Stopped)
                assert isinstance(phase.event, RunPausedOnDeadline)

            def when_a_new_event_follows():
                @_NEWER
                def it_dispatches_the_event():
                    assert _dispatches_ping(_paused("t"), "t")

        def when_the_run_paused_on_a_signal():
            def _paused(thread_id: str) -> EventGraph:
                signal = threading.Event()
                signal.set()
                graph = EventGraph(
                    [to_next, next_done, pong], checkpointer=InMemorySaver()
                )
                graph.invoke(Start(), config=_cfg(thread_id), pause_on=signal)
                return graph

            @_NEWER
            def it_is_stopped_on_the_signal_event():
                phase = _paused("t").get_phase(_cfg("t"))

                assert isinstance(phase, Stopped)
                assert isinstance(phase.event, RunPausedOnSignal)

            def when_a_new_event_follows():
                @_NEWER
                def it_dispatches_the_event():
                    assert _dispatches_ping(_paused("t"), "t")

        def when_a_handler_returned_a_halted_event():
            def _refused(thread_id: str) -> EventGraph:
                graph = EventGraph(
                    [to_next, next_refuses, pong], checkpointer=InMemorySaver()
                )
                graph.invoke(Start(), config=_cfg(thread_id))
                return graph

            @_NEWER
            def it_is_stopped_on_that_event():
                assert _refused("t").get_phase(_cfg("t")) == Stopped(Refused())

            def when_a_new_event_follows():
                @_NEWER
                def it_dispatches_the_event():
                    assert _dispatches_ping(_refused("t"), "t")

            def when_a_parallel_step_stored_an_event_after_it():
                @_NEWER
                def it_is_settled():
                    graph = EventGraph(
                        [to_next, next_refuses, next_stores_extra],
                        checkpointer=InMemorySaver(),
                    )

                    log = graph.invoke(Start(), config=_cfg("t"))

                    assert [type(event) for event in log] == [
                        Start,
                        Next,
                        Refused,
                        Extra,
                    ]
                    assert graph.get_phase(_cfg("t")) == Settled()

        def when_the_pause_was_abandoned():
            def _abandoned(thread_id: str) -> EventGraph:
                graph = EventGraph([ask, after, pong], checkpointer=InMemorySaver())
                graph.invoke(Start(), config=_cfg(thread_id))
                graph.event_store.abandon(_cfg(thread_id))
                return graph

            @_NEWER
            def it_is_stopped_on_abandoned():
                phase = _abandoned("t").get_phase(_cfg("t"))

                assert phase == Stopped(Abandoned(discarded="Question"))

            def when_a_new_event_follows():
                @_NEWER
                def it_dispatches_the_event():
                    assert _dispatches_ping(_abandoned("t"), "t")

        def when_a_resume_found_no_open_question():
            def _unresumable(thread_id: str) -> EventGraph:
                graph = EventGraph(
                    [finish, pong],
                    checkpointer=InMemorySaver(),
                    on_unresumable="halt",
                )
                graph.invoke(Start(), config=_cfg(thread_id))
                graph.resume(Answer(), config=_cfg(thread_id))
                return graph

            @_NEWER
            def it_is_stopped_on_unresumable():
                phase = _unresumable("t").get_phase(_cfg("t"))

                assert phase == Stopped(Unresumable(resume_value="Answer"))

            def when_a_new_event_follows():
                @_NEWER
                def it_dispatches_the_event():
                    assert _dispatches_ping(_unresumable("t"), "t")

        def when_the_run_exceeded_max_rounds():
            @_NEWER
            def it_is_stopped_on_the_max_rounds_event():
                phase = _spun("t").get_phase(_cfg("t"))

                assert phase == Stopped(MaxRoundsExceeded(rounds=3))

            def when_a_new_event_follows():
                @_NEWER
                def it_dispatches_the_event():
                    assert _dispatches_ping(_spun("t"), "t")

                @_NEWER
                def it_is_settled():
                    graph = _spun("t")
                    graph.invoke(Ping(), config=_cfg("t"))

                    assert graph.get_phase(_cfg("t")) == Settled()

        def when_the_graph_does_not_register_the_paused_handler():
            @_NEWER
            def it_holds_the_question_as_stranded():
                phase = _stranded([after]).get_phase(_cfg("t"))

                assert isinstance(phase, Stranded)
                assert sorted(map(repr, phase.values)) == [
                    "OtherQuestion()",
                    "Question()",
                ]

            @_NEWER
            def it_holds_no_waiting_interrupt():
                phase = _stranded([after]).get_phase(_cfg("t"))

                assert isinstance(phase, Stranded)
                assert phase.waiting == ()

            def when_the_thread_is_resumed():
                @_NEWER
                def it_raises_unresumable_error():
                    graph = _stranded([after])

                    with pytest.raises(UnresumableError):
                        graph.resume(Answer(), config=_cfg("t"))

                def with_on_unresumable_halt():
                    @_NEWER
                    def it_is_stopped_on_unresumable():
                        graph = _stranded([after], on_unresumable="halt")
                        graph.resume(Answer(), config=_cfg("t"))

                        phase = graph.get_phase(_cfg("t"))

                        assert phase == Stopped(Unresumable(resume_value="Answer"))

                def with_on_unresumable_warn():
                    @_NEWER
                    def it_stores_nothing():
                        graph = _stranded([after], on_unresumable="warn")
                        before = graph.get_phase(_cfg("t"))

                        with pytest.warns(UserWarning):
                            graph.resume(Answer(), config=_cfg("t"))

                        assert graph.get_phase(_cfg("t")) == before

            def when_a_new_event_follows():
                @_NEWER
                def it_drops_the_questions_silently():
                    graph = _stranded([after, pong])

                    log = graph.invoke(Ping(), config=_cfg("t"))

                    assert [type(event) for event in log] == [Start, Ping, Pong]

            def when_the_thread_is_abandoned():
                @_NEWER
                def it_is_stopped_on_abandoned():
                    graph = _stranded([after])

                    graph.event_store.abandon(_cfg("t"))

                    phase = graph.get_phase(_cfg("t"))
                    assert isinstance(phase, Stopped)
                    assert isinstance(phase.event, Abandoned)

        def when_the_graph_registers_one_of_two_paused_handlers():
            @_NEWER
            def it_holds_the_other_question_as_stranded():
                phase = _stranded([ask, after]).get_phase(_cfg("t"))

                assert isinstance(phase, Stranded)
                assert phase.values == (OtherQuestion(),)

            @_NEWER
            def it_holds_the_registered_question_as_waiting():
                phase = _stranded([ask, after]).get_phase(_cfg("t"))

                assert isinstance(phase, Stranded)
                [waiting] = phase.waiting
                assert waiting == OpenInterrupt(Question(), waiting.interrupt_id, "ask")

            def when_the_registered_question_is_answered_by_id():
                @_NEWER
                def it_runs_the_answer():
                    graph = _stranded([ask, after])
                    [waiting] = _stranded_waiting(graph)

                    log = graph.resume(
                        {waiting.interrupt_id: Answer()}, config=_cfg("t")
                    )

                    assert log.has(Done)

                @_NEWER
                def it_drops_the_stranded_question_silently():
                    graph = _stranded([ask, after])
                    [waiting] = _stranded_waiting(graph)

                    graph.resume({waiting.interrupt_id: Answer()}, config=_cfg("t"))

                    assert graph.get_phase(_cfg("t")) == Settled()

            def when_the_thread_is_resumed_by_one_event():
                @_NEWER
                def it_raises_the_runtime_error_of_langgraph():
                    graph = _stranded([ask, after])

                    with pytest.raises(
                        RuntimeError, match="multiple pending interrupts"
                    ):
                        graph.resume(Answer(), config=_cfg("t"))

            def when_a_new_event_follows():
                @_NEWER
                def it_raises_thread_paused_error():
                    graph = _stranded([ask, after])

                    with pytest.raises(ThreadPausedError):
                        graph.invoke(Ping(), config=_cfg("t"))

            def when_the_thread_is_abandoned():
                @_NEWER
                def it_is_stopped_and_dispatches_a_new_event():
                    graph = _stranded([ask, after, pong])

                    graph.event_store.abandon(_cfg("t"))

                    phase = graph.get_phase(_cfg("t"))
                    assert phase == Stopped(
                        Abandoned(discarded="Question, OtherQuestion")
                    )
                    assert _dispatches_ping(graph, "t")

        def when_a_registered_step_of_a_stranded_thread_failed():
            def with_no_waiting_interrupt():
                @_NEWER
                def it_names_the_failed_step():
                    phase = _stranded_failed(third=False).get_phase(_cfg("t"))

                    assert phase == Stranded((OtherQuestion(),), ("ask",), ())

                @_NEWER
                def it_lists_the_question_of_the_failed_step_as_open():
                    graph = _stranded_failed(third=False)

                    state = graph.get_state(_cfg("t"))
                    assert (state.is_interrupted, state.interrupted) == (
                        True,
                        Question(),
                    )

                def when_the_thread_is_resumed_by_one_event():
                    @_NEWER
                    def it_raises_the_runtime_error_of_langgraph():
                        graph = _stranded_failed(third=False)

                        with pytest.raises(
                            RuntimeError, match="multiple pending interrupts"
                        ):
                            graph.resume(Answer(text="second"), config=_cfg("t"))

                def when_a_new_event_follows():
                    @_NEWER
                    def it_raises_thread_paused_error():
                        graph = _stranded_failed(third=False)

                        with pytest.raises(ThreadPausedError):
                            graph.invoke(Ping(), config=_cfg("t"))

                def when_the_thread_is_abandoned():
                    @_NEWER
                    def it_is_stopped_and_dispatches_a_new_event():
                        graph = _stranded_failed(third=False)

                        graph.event_store.abandon(_cfg("t"))

                        assert graph.get_phase(_cfg("t")) == Stopped(
                            Abandoned(discarded="Question, OtherQuestion")
                        )
                        assert _dispatches_ping(graph, "t")

                    def with_require_interrupt_false():
                        @_NEWER
                        def it_is_stopped_on_abandoned():
                            graph = _stranded_failed(third=False)

                            graph.event_store.abandon(
                                _cfg("t"), require_interrupt=False
                            )

                            assert graph.get_phase(_cfg("t")) == Stopped(
                                Abandoned(discarded="Question, OtherQuestion")
                            )

            def with_a_waiting_interrupt():
                @_NEWER
                def it_names_the_failed_step_and_holds_the_waiting_interrupt():
                    phase = _stranded_failed(third=True).get_phase(_cfg("t"))

                    assert isinstance(phase, Stranded)
                    assert (phase.values, phase.failed) == (
                        (OtherQuestion(),),
                        ("ask",),
                    )
                    [waiting] = phase.waiting
                    assert (waiting.node, waiting.value) == (
                        "ask_third",
                        ThirdQuestion(),
                    )

                def when_the_waiting_interrupt_is_answered():
                    @_NEWER
                    def it_runs_the_failed_step_again():
                        graph = _stranded_failed(third=True)
                        [waiting] = _stranded_waiting(graph)

                        log = graph.resume(
                            {waiting.interrupt_id: Answer(text="second")},
                            config=_cfg("t"),
                        )

                        assert _answers(log) == [
                            Answer(text="first"),
                            Answer(text="second"),
                        ]

                    @_NEWER
                    def it_drops_the_stranded_question_silently():
                        graph = _stranded_failed(third=True)
                        [waiting] = _stranded_waiting(graph)

                        graph.resume(
                            {waiting.interrupt_id: Answer(text="second")},
                            config=_cfg("t"),
                        )

                        assert graph.get_phase(_cfg("t")) == Settled()

            def with_no_question_in_the_failed_step():
                @_NEWER
                def it_names_the_failed_step():
                    graph = _stranded_failed_on_a_plain_step([])

                    assert graph.get_phase(_cfg("t")) == Stranded(
                        (OtherQuestion(),), ("start_raises_once",), ()
                    )

                @_NEWER
                def it_lists_no_open_question():
                    graph = _stranded_failed_on_a_plain_step([])

                    assert not graph.get_state(_cfg("t")).is_interrupted

                def when_the_thread_is_resumed():
                    @_NEWER
                    def it_runs_the_failed_step_again_and_drops_the_question():
                        calls: list[Start] = []
                        graph = _stranded_failed_on_a_plain_step(calls)

                        log = graph.resume(Answer(), config=_cfg("t"))

                        assert [type(event) for event in log] == [Start, Done]
                        assert len(calls) == 2
                        assert graph.get_phase(_cfg("t")) == Settled()

                def when_a_new_event_follows():
                    @_NEWER
                    def it_drops_the_failed_step_and_the_question_silently():
                        calls: list[Start] = []
                        graph = _stranded_failed_on_a_plain_step(calls)

                        log = graph.invoke(Ping(), config=_cfg("t"))

                        assert [type(event) for event in log] == [Start, Ping, Pong]
                        assert len(calls) == 1

        def when_an_open_question_is_not_an_interrupted():
            @_NEWER
            def it_raises_unreadable_interrupt_error():
                saver = InMemorySaver()
                graph = EventGraph([ask, after], checkpointer=saver)
                graph.invoke(Start(), config=_cfg("t"))
                store_raw_pause(saver, _cfg("t"), {"raw": "value"})

                with pytest.raises(UnreadableInterruptError, match=r"\['dict'\]"):
                    graph.get_phase(_cfg("t"))

            def when_the_graph_does_not_register_its_handler():
                @_NEWER
                def it_raises_unreadable_interrupt_error():
                    saver = InMemorySaver()
                    EventGraph([ask, after], checkpointer=saver).invoke(
                        Start(), config=_cfg("t")
                    )
                    store_raw_pause(saver, _cfg("t"), {"raw": "value"})
                    graph = EventGraph([after], checkpointer=saver)

                    with pytest.raises(UnreadableInterruptError, match=r"\['dict'\]"):
                        graph.get_phase(_cfg("t"))

        def when_a_stranded_write_holds_no_langgraph_interrupt():
            @_NEWER
            def it_raises_value_error_that_names_abandon():
                saver = InMemorySaver()
                EventGraph([ask, after], checkpointer=saver).invoke(
                    Start(), config=_cfg("t")
                )
                stored = saver.get_tuple(_cfg("t"))
                assert stored is not None
                [task_id] = [
                    task_id
                    for task_id, channel, _ in stored.pending_writes or []
                    if channel == "__interrupt__"
                ]
                saver.put_writes(stored.config, [("__interrupt__", ("raw",))], task_id)
                graph = EventGraph([after], checkpointer=saver)

                with pytest.raises(ValueError) as raised:
                    graph.get_phase(_cfg("t"))

                assert str(raised.value) == (
                    "The checkpoint holds an interrupt write of a step that this "
                    "graph cannot schedule, with an entry that is not a LangGraph "
                    "Interrupt, of the type(s) ['str']. LangGraph did not write it. "
                    "To drop the question, end the pause with "
                    "graph.event_store.abandon(config)."
                )

        def when_a_stored_event_class_no_longer_imports():
            @_NEWER
            def it_raises_the_error_that_get_state_raises(
                monkeypatch: pytest.MonkeyPatch,
            ):
                graph = EventGraph(
                    [emit_vanishing],
                    checkpointer=InMemorySaver(serde=NamespaceAwareSerde()),
                )
                graph.invoke(Start(), config=_cfg("t"))
                monkeypatch.delattr(sys.modules[__name__], "Vanishing")
                with pytest.raises(ValueError, match="Cannot revive") as from_state:
                    graph.get_state(_cfg("t"))

                with pytest.raises(ValueError) as from_phase:
                    graph.get_phase(_cfg("t"))

                assert str(from_phase.value) == str(from_state.value)

        def when_the_config_names_a_checkpoint_id():
            @_NEWER
            def it_raises_value_error():
                graph = EventGraph([ask, after], checkpointer=InMemorySaver())
                _waiting(graph, "t")
                pinned = graph.compiled.get_state(_cfg("t")).config

                with pytest.raises(
                    ValueError, match="Remove checkpoint_id from the config"
                ):
                    graph.get_phase(pinned)

        def when_the_checkpointer_gives_no_checkpoint_for_the_snapshot():
            @_NEWER
            def it_raises_runtime_error_that_names_the_checkpoint_id():
                graph = EventGraph([finish], checkpointer=_ForgetsEachCheckpointId())
                graph.invoke(Start(), config=_cfg("t-gone"))
                snapshot = graph.compiled.get_state(_cfg("t-gone"))
                checkpoint_id = snapshot.config["configurable"]["checkpoint_id"]

                with pytest.raises(RuntimeError) as raised:
                    graph.get_phase(_cfg("t-gone"))

                assert str(raised.value) == (
                    f"get_phase() read the checkpoint '{checkpoint_id}' of thread "
                    "'t-gone', and the checkpointer then gave no checkpoint for "
                    "that id. Call get_phase() again."
                )


def describe_aget_phase():
    def when_langgraph_is_older_than_1_2_20():
        @_OLDER
        async def it_raises_runtime_error_that_names_the_install_command():
            graph = EventGraph([finish], checkpointer=InMemorySaver())

            with pytest.raises(RuntimeError) as raised:
                await graph.aget_phase(_cfg("t"))

            assert str(raised.value) == (
                f"aget_phase() needs langgraph>=1.2.20. The installed version is "
                f"{version('langgraph')}. Run: pip install 'langgraph>=1.2.20'"
            )

    def when_the_graph_has_no_checkpointer():
        async def it_raises_value_error_that_names_aget_phase():
            graph = EventGraph([finish])

            with pytest.raises(ValueError) as raised:
                await graph.aget_phase(_cfg("t"))

            assert str(raised.value) == (
                "aget_phase() requires a checkpointer. Build the graph with "
                "EventGraph(..., checkpointer=InMemorySaver())."
            )

    def when_langgraph_is_1_2_20_or_newer():
        def when_the_thread_holds_no_event():
            @_NEWER
            async def it_is_not_started():
                graph = EventGraph([finish], checkpointer=InMemorySaver())

                assert await graph.aget_phase(_cfg("t")) == NotStarted()

        def when_one_question_is_open():
            @_NEWER
            async def it_holds_one_open_interrupt():
                graph = EventGraph([ask, after], checkpointer=InMemorySaver())
                await graph.ainvoke(Start(), config=_cfg("t"))

                phase = await graph.aget_phase(_cfg("t"))

                assert isinstance(phase, Waiting)
                [interrupt] = phase.interrupts
                assert interrupt == OpenInterrupt(
                    Question(), interrupt.interrupt_id, "ask"
                )

        def when_a_step_failed_next_to_a_waiting_step():
            @_NEWER
            async def it_is_failed_and_holds_the_waiting_interrupt():
                graph = _failing_next_to_a_question()
                await graph.ainvoke(Start(), config=_cfg("t"))
                paused = await graph.aget_phase(_cfg("t"))
                assert isinstance(paused, Waiting)
                with pytest.raises(RuntimeError, match="reducer fails"):
                    await graph.aresume(
                        {_ask_id(paused): Answer(text="first")}, config=_cfg("t")
                    )

                phase = await graph.aget_phase(_cfg("t"))

                assert isinstance(phase, Failed)
                assert phase.nodes == ("ask",)
                [waiting] = phase.waiting
                assert (waiting.node, waiting.value) == ("ask_other", OtherQuestion())

        def when_the_signal_stopped_the_run():
            async def _stopped(thread_id: str) -> EventGraph:
                stop = asyncio.Event()
                graph = EventGraph(
                    [_slow_until_stop(stop), pong], checkpointer=InMemorySaver()
                )
                await graph.ainvoke(Start(), config=_cfg(thread_id), stop_on=stop)
                return graph

            @_NEWER
            async def it_is_stopped_on_cancelled_on_signal(
                monkeypatch: pytest.MonkeyPatch,
            ):
                monkeypatch.setattr("langgraph_events._stop._STOP_GRACE_SECONDS", 0.1)
                graph = await _stopped("t")

                phase = await graph.aget_phase(_cfg("t"))

                assert phase == Stopped(CancelledOnSignal(discarded="slow"))

            def when_a_new_event_follows():
                @_NEWER
                async def it_dispatches_the_event(monkeypatch: pytest.MonkeyPatch):
                    monkeypatch.setattr(
                        "langgraph_events._stop._STOP_GRACE_SECONDS", 0.1
                    )
                    graph = await _stopped("t")

                    assert await _adispatches_ping(graph, "t")

        def when_the_run_task_was_cancelled():
            async def _cancelled(thread_id: str) -> EventGraph:
                ready = asyncio.Event()
                graph = EventGraph(
                    [_slow_until_ready(ready), pong], checkpointer=InMemorySaver()
                )
                task = asyncio.ensure_future(
                    graph.ainvoke(Start(), config=_cfg(thread_id))
                )
                await ready.wait()
                task.cancel()
                await task
                return graph

            @_NEWER
            async def it_is_stopped_on_cancelled():
                graph = await _cancelled("t")

                assert await graph.aget_phase(_cfg("t")) == Stopped(Cancelled())

            def when_a_new_event_follows():
                @_NEWER
                async def it_dispatches_the_event():
                    graph = await _cancelled("t")

                    assert await _adispatches_ping(graph, "t")

        def when_the_graph_does_not_register_the_paused_handler():
            @_NEWER
            async def it_holds_the_question_as_stranded():
                saver = InMemorySaver()
                await EventGraph([ask_other, after], checkpointer=saver).ainvoke(
                    Start(), config=_cfg("t")
                )
                later = EventGraph([after], checkpointer=saver)

                phase = await later.aget_phase(_cfg("t"))

                assert phase == Stranded((OtherQuestion(),), (), ())
