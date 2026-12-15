"""Tests for the checkpointer and the start of a ``TestThread``, the docs page of
``langgraph_events.testing`` and its imports.
"""

import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from _testing_fixtures import (
    Plain,
    echo_note,
    graph_of,
    send_receipt,
)
from conftest import NoteAdded
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from langgraph_events import (
    EventGraph,
    IntegrationEvent,
    Interrupted,
    Reducer,
    on,
)
from langgraph_events.testing import TestThread


class ItemNoted(IntegrationEvent):
    payload: Any = None


class NoteRequested(Interrupted):
    payload: Any = None


def describe_TestThread():
    def describe_the_serde_of_the_checkpointer():
        async def it_refuses_a_value_of_history_that_the_serde_cannot_save():
            history = [NoteAdded(payload=lambda: None)]

            with pytest.raises(TypeError, match="serializable"):
                await TestThread.start(graph_of(send_receipt), history=history)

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
            thread = await TestThread.start(graph_of(ask, reply, reducers=[notes]))

            await thread.send(NoteAdded(payload=ValueError("sent")))
            assert thread.open_questions == {
                "ask": NoteRequested(payload="ValueError('asked')")
            }
            assert thread.state == {"notes": ["ValueError('replied')"]}
            await thread.answer(ItemNoted(payload=ValueError("answered")))

            assert seen == [ValueError, str]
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

        async def it_uses_the_serde_of_the_checkpointer():
            serde = JsonPlusSerializer(pickle_fallback=True)
            graph = graph_of(echo_note, checkpointer=InMemorySaver(serde=serde))
            thread = await TestThread.start(graph)

            await thread.send(NoteAdded(payload=Plain()))

            assert thread.log.latest(NoteAdded) == NoteAdded(payload=Plain())

    def when_the_graph_has_no_checkpointer():
        async def it_refuses_the_start():
            with pytest.raises(ValueError, match="InMemorySaver"):
                await TestThread.start(EventGraph([send_receipt]))

    def when_a_test_calls_the_constructor():
        def it_refuses_and_names_the_start():
            graph = graph_of(send_receipt)

            with pytest.raises(TypeError, match=r"await TestThread\.start\(graph\)"):
                TestThread(graph)


def describe_the_docs_page():
    async def it_holds_tests_that_pass(monkeypatch: pytest.MonkeyPatch):
        page = Path(__file__).parents[1] / "docs" / "testing.md"
        fences = re.findall(r"```python\n(.*?)```", page.read_text(), re.DOTALL)
        module = ModuleType("docs_testing_page")
        monkeypatch.setitem(sys.modules, module.__name__, module)

        exec("\n".join(fences), module.__dict__)  # noqa: S102 - the code of the page

        tests = [v for k, v in vars(module).items() if k.startswith("test_")]
        assert len(tests) >= 3
        for test in tests:
            await test()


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
