"""EventGraph.get_phase(): which questions of a thread are open now.

A client that answers the questions of a thread reads the phase, not
``get_state()``. These suites pin each phase on real checkpoints.
"""

import time
from importlib.metadata import version
from typing import Any

import pytest
from conftest import EACH_INTERRUPT_HAS_ITS_OWN_ID, store_raw_pause
from langgraph.checkpoint.memory import InMemorySaver

from langgraph_events import (
    EventGraph,
    Failed,
    Halted,
    IntegrationEvent,
    Interrupted,
    NotStarted,
    OpenInterrupt,
    Reducer,
    RunPausedOnDeadline,
    Scatter,
    Settled,
    Stopped,
    Stranded,
    Unfinished,
    UnreadableInterruptError,
    Waiting,
    on,
)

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


class Blocked(Halted):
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


@on(Start)
def start_fails(event: Start) -> Done:
    raise RuntimeError("parallel step fails")


@on(Next)
def next_stops(event: Next) -> Done:
    raise KeyboardInterrupt


@on(Next)
def next_done(event: Next) -> Done:
    return Done()


@on(Next)
def next_blocks(event: Next) -> Blocked:
    return Blocked()


def _fails_once(error: BaseException) -> Reducer[Answer, str]:
    """A reducer that raises *error* on its first call only."""
    calls: list[Answer] = []

    def seen(event: Answer) -> list[str]:
        calls.append(event)
        if len(calls) == 1:
            raise error
        return [event.text]

    return Reducer[Answer, str]("seen", event_type=Answer, fn=seen)


def _waiting(graph: EventGraph, thread_id: str) -> Waiting:
    graph.invoke(Start(), config=_cfg(thread_id))
    phase = graph.get_phase(_cfg(thread_id))
    assert isinstance(phase, Waiting)
    return phase


def _failed_after_answer(thread_id: str) -> Failed:
    graph = EventGraph(
        [ask],
        reducers=[_fails_once(RuntimeError("reducer fails"))],
        checkpointer=InMemorySaver(),
    )
    [question] = _waiting(graph, thread_id).interrupts
    with pytest.raises(RuntimeError, match="reducer fails"):
        graph.resume({question.interrupt_id: Answer()}, config=_cfg(thread_id))
    phase = graph.get_phase(_cfg(thread_id))
    assert isinstance(phase, Failed)
    return phase


def _paused_on_two_handlers(saver: InMemorySaver, thread_id: str) -> None:
    EventGraph([ask, ask_other, after], checkpointer=saver).invoke(
        Start(), config=_cfg(thread_id)
    )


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
        def it_raises_value_error():
            graph = EventGraph([finish])

            with pytest.raises(ValueError, match="event_store requires a checkpointer"):
                graph.get_phase(_cfg("t"))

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
                    interrupt.interrupt_id, "ask", Question()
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
                    second.interrupt_id, "ask_each", ItemQuestion(name="second")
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

        def when_a_step_failed_next_to_a_waiting_step():
            @_NEWER
            def it_is_failed_and_holds_the_waiting_interrupt():
                graph = EventGraph([ask, start_fails], checkpointer=InMemorySaver())
                with pytest.raises(RuntimeError, match="parallel step fails"):
                    graph.invoke(Start(), config=_cfg("t"))

                phase = graph.get_phase(_cfg("t"))

                assert isinstance(phase, Failed)
                assert phase.nodes == ("start_fails",)
                [waiting] = phase.waiting
                assert (waiting.node, waiting.value) == ("ask", Question())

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

        def when_the_run_stopped_on_a_deadline():
            @_NEWER
            def it_is_stopped_on_the_deadline_event():
                graph = EventGraph([to_next, next_done], checkpointer=InMemorySaver())
                graph.invoke(Start(), config=_cfg("t"), deadline=time.monotonic() - 1.0)

                phase = graph.get_phase(_cfg("t"))

                assert isinstance(phase, Stopped)
                assert isinstance(phase.event, RunPausedOnDeadline)

        def when_a_handler_returned_a_halted_event():
            @_NEWER
            def it_is_stopped_on_that_event():
                graph = EventGraph([to_next, next_blocks], checkpointer=InMemorySaver())
                graph.invoke(Start(), config=_cfg("t"))

                assert graph.get_phase(_cfg("t")) == Stopped(Blocked())

        def when_the_graph_does_not_register_the_paused_handler():
            @_NEWER
            def it_holds_the_question_as_stranded():
                saver = InMemorySaver()
                _paused_on_two_handlers(saver, "t")
                graph = EventGraph([after], checkpointer=saver)

                phase = graph.get_phase(_cfg("t"))

                assert isinstance(phase, Stranded)
                assert sorted(map(repr, phase.values)) == [
                    "OtherQuestion()",
                    "Question()",
                ]

        def when_the_graph_registers_one_of_two_paused_handlers():
            @_NEWER
            def it_holds_the_other_question_as_stranded():
                saver = InMemorySaver()
                _paused_on_two_handlers(saver, "t")
                graph = EventGraph([ask, after], checkpointer=saver)

                assert graph.get_phase(_cfg("t")) == Stranded((OtherQuestion(),))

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

    def when_langgraph_is_1_2_20_or_newer():
        def when_the_graph_does_not_register_the_paused_handler():
            @_NEWER
            async def it_holds_the_question_as_stranded():
                saver = InMemorySaver()
                await EventGraph([ask_other, after], checkpointer=saver).ainvoke(
                    Start(), config=_cfg("t")
                )
                later = EventGraph([after], checkpointer=saver)

                phase = await later.aget_phase(_cfg("t"))

                assert phase == Stranded((OtherQuestion(),))
