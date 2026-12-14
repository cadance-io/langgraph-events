"""Tests for the engines of ``langgraph_events.testing``, its docs page and its
imports.
"""

import re
import subprocess
import sys
from inspect import signature
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

import pytest
from _testing_fixtures import (
    COMPARED,
    ApprovalRequested,
    Engine,
    ItemNoted,
    NoteAdded,
    NoteRequested,
    OrderPlaced,
    PaymentTaken,
    Plain,
    ReceiptSent,
    StockReserved,
    ask_approval,
    echo_note,
    graph_of,
    names,
    on_each_engine,
    send_receipt,
    sending,
    shop,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.types import interrupt

from langgraph_events import (
    Event,
    EventGraph,
    FoldReducer,
    Reducer,
    ScalarReducer,
    on,
)
from langgraph_events.testing import InProcess, OnLangGraph, TestThread

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable


def describe_InProcess():
    def describe_save_check():
        def _unsaved() -> Any:
            return lambda: None

        async def _returned(engine: Engine) -> None:
            @on(OrderPlaced)
            def note(event: OrderPlaced) -> NoteAdded:
                return NoteAdded(payload=_unsaved())

            await TestThread(graph_of(note), engine=engine).send(OrderPlaced())

        async def _sent(engine: Engine) -> None:
            thread = TestThread(graph_of(echo_note), engine=engine)
            await thread.send(NoteAdded(payload=_unsaved()))

        async def _asked(engine: Engine) -> None:
            @on(OrderPlaced)
            def ask(event: OrderPlaced) -> NoteRequested:
                return NoteRequested(payload=_unsaved())

            await TestThread(graph_of(ask), engine=engine).send(OrderPlaced())

        async def _answered(engine: Engine) -> None:
            thread = TestThread(graph_of(ask_approval), engine=engine)
            await thread.send(OrderPlaced())
            await thread.answer(NoteAdded(payload=_unsaved()))

        async def _in_history(engine: Engine) -> None:
            history = [NoteAdded(payload=_unsaved())]
            TestThread(graph_of(echo_note), engine=engine, history=history)

        async def _returned_by_a_finished_sibling(engine: Engine) -> None:
            @on(OrderPlaced)
            def note(event: OrderPlaced) -> NoteAdded:
                return NoteAdded(payload=_unsaved())

            graph = graph_of(ask_approval, note)
            await TestThread(graph, engine=engine).send(OrderPlaced())

        async def _answered_a_direct_interrupt(engine: Engine) -> None:
            @on(OrderPlaced)
            def ask(event: OrderPlaced) -> StockReserved:
                interrupt(ApprovalRequested())
                return StockReserved()

            thread = TestThread(graph_of(ask), engine=engine)
            await thread.send(OrderPlaced())
            await thread.answer(NoteAdded(payload=_unsaved()))

        flows = [
            _returned,
            _sent,
            _asked,
            _answered,
            _answered_a_direct_interrupt,
            _in_history,
            _returned_by_a_finished_sibling,
        ]

        @pytest.mark.parametrize("flow", flows)
        @pytest.mark.parametrize("engine", COMPARED, ids=repr)
        async def it_refuses_an_event_that_the_serde_cannot_save(
            flow: Callable[[Engine], Awaitable[None]], engine: Engine
        ):
            with pytest.raises(TypeError, match="serializable"):
                await flow(engine)

        @pytest.mark.parametrize("engine", COMPARED, ids=repr)
        async def it_refuses_the_event_before_the_next_handler_runs(engine: Engine):
            received: list[Event] = []

            @on(OrderPlaced)
            def note(event: OrderPlaced) -> NoteAdded:
                return NoteAdded(payload=_unsaved())

            @on(NoteAdded)
            def receive(event: NoteAdded) -> None:
                received.append(event)

            thread = TestThread(graph_of(note, receive), engine=engine)

            with pytest.raises(TypeError, match="serializable"):
                await thread.send(OrderPlaced())
            assert received == []
            assert names(thread) == ["OrderPlaced"]

        async def it_names_the_handler_that_gave_the_value():
            with pytest.raises(TypeError) as refused:
                await _returned(InProcess())

            assert "'note'" in "".join(refused.value.__notes__)

        def describe_a_reducer():
            def _reducing(reducer: Any) -> Callable[[], EventGraph]:
                return lambda: graph_of(send_receipt, reducers=[reducer])

            replaced = ScalarReducer[PaymentTaken | ReceiptSent, Any](
                name="last",
                event_type=PaymentTaken | ReceiptSent,
                fn=lambda e: _unsaved() if isinstance(e, PaymentTaken) else "paid",
            )
            folded = FoldReducer[Any, ReceiptSent](
                name="fold",
                event_type=ReceiptSent,
                default_factory=lambda: None,
                fold=lambda state, event: _unsaved(),
            )

            @pytest.mark.parametrize(
                "reducer", [replaced, folded], ids=["last", "fold"]
            )
            @pytest.mark.parametrize("engine", COMPARED, ids=repr)
            async def it_refuses_a_value_that_the_serde_cannot_save(
                reducer: Any, engine: Engine
            ):
                thread = TestThread(_reducing(reducer)(), engine=engine)

                with pytest.raises(TypeError, match="serializable"):
                    await thread.send(PaymentTaken())

            async def it_shows_what_the_seed_merged_after_the_refusal():
                """The seed finished, and the save of the merge failed."""
                shown: list[bool] = []

                async def flow(thread: TestThread) -> None:
                    with pytest.raises(TypeError, match="serializable"):
                        await thread.send(ReceiptSent())
                    shown.append(callable(thread.state["fold"]))

                for engine in COMPARED:
                    await flow(TestThread(_reducing(folded)(), engine=engine))

                assert shown == [True, True]

        async def it_shows_loaded_copies_to_the_test_and_to_a_resumed_handler():
            """The default serde loads an exception as its text."""
            seen: list[Any] = []

            @on(NoteAdded)
            def ask(event: NoteAdded) -> NoteRequested:
                seen.append(type(event.payload))
                return NoteRequested(payload=ValueError("asked"))

            @on(NoteAdded)
            def reply(event: NoteAdded) -> ItemNoted:
                return ItemNoted(payload=ValueError("replied"))

            notes = Reducer[ItemNoted, Any](
                name="notes", event_type=ItemNoted, fn=lambda e: [e.payload]
            )

            async def flow(thread: TestThread) -> None:
                seen.clear()
                await thread.send(NoteAdded(payload=ValueError("sent")))
                assert thread.open_question == NoteRequested(
                    payload="ValueError('asked')"
                )
                assert thread.state == {"notes": ["ValueError('replied')"]}
                await thread.answer(ItemNoted(payload=ValueError("answered")))
                assert seen == [ValueError, str]

            thread = await on_each_engine(
                lambda: graph_of(ask, reply, reducers=[notes]), flow
            )

            assert thread.log.first(NoteAdded) == NoteAdded(
                payload="ValueError('sent')"
            )
            assert [e.payload for e in thread.log.filter(ItemNoted)] == [
                "ValueError('answered')",
                "ValueError('replied')",
            ]
            assert thread.state == {
                "notes": ["ValueError('answered')", "ValueError('replied')"]
            }

        @pytest.mark.parametrize("flow", flows)
        async def it_takes_such_an_event_after_an_opt_out(
            flow: Callable[[Engine], Awaitable[None]],
        ):
            await flow(InProcess(save_check=False))

        async def it_uses_the_serde_of_the_checkpointer():
            def pickling() -> EventGraph:
                serde = JsonPlusSerializer(pickle_fallback=True)
                return graph_of(echo_note, checkpointer=InMemorySaver(serde=serde))

            thread = await on_each_engine(pickling, sending(NoteAdded(payload=Plain())))

            assert thread.log.latest(NoteAdded) == NoteAdded(payload=Plain())

        async def it_falls_back_to_the_serde_of_the_topology():
            thread = TestThread(EventGraph([echo_note]))

            await thread.send(NoteAdded(payload="text"))
            assert thread.log.latest(ReceiptSent) == ReceiptSent(text="noted")

            with pytest.raises(TypeError, match="serializable"):
                await thread.send(NoteAdded(payload=Plain()))

    def describe_recursion_limit():
        async def it_refuses_a_graph_that_sets_one():
            with pytest.raises(ValueError, match="OnLangGraph"):
                TestThread(shop(recursion_limit=9))


def describe_OnLangGraph():
    def when_the_graph_has_no_checkpointer():
        def it_refuses_at_construction():
            with pytest.raises(ValueError, match="InMemorySaver"):
                TestThread(EventGraph([send_receipt]), engine=OnLangGraph())


def describe_the_docs_page():
    async def it_holds_tests_that_pass(monkeypatch: pytest.MonkeyPatch):
        page = Path(__file__).parents[1] / "docs" / "testing.md"
        fences = re.findall(r"```python\n(.*?)```", page.read_text(), re.DOTALL)
        module = ModuleType("docs_testing_page")
        monkeypatch.setitem(sys.modules, module.__name__, module)

        exec("\n".join(fences), module.__dict__)  # noqa: S102 - the code of the page

        tests = [v for k, v in vars(module).items() if k.startswith("test_")]
        assert len(tests) >= 4
        for test in tests:
            for engine in [InProcess(), OnLangGraph()]:
                await (test(engine) if signature(test).parameters else test())


def describe_the_package():
    @pytest.mark.parametrize(
        ("imported", "absent"),
        [
            ("langgraph_events", "langgraph_events.testing"),
            ("langgraph_events.testing", "pytest"),
        ],
    )
    def it_is_imported_by_no_other_part_and_imports_no_pytest(
        imported: str, absent: str
    ):
        code = f"import sys, {imported}; sys.exit({absent!r} in sys.modules)"

        result = subprocess.run([sys.executable, "-c", code], check=False)  # noqa: S603

        assert result.returncode == 0

    def it_gives_pytest_no_class_to_collect():
        assert TestThread.__test__ is False
