"""Tests for ``pre_seed()`` and ``apre_seed()`` of ``langgraph_events.testing``.

``test_new_event_on_paused_thread.py`` covers a thread with an open question.
"""

import asyncio
from typing import Any

import pytest
from _testing_fixtures import PaymentTaken, graph_of, send_receipt

from langgraph_events import EventGraph, Reducer
from langgraph_events.testing import apre_seed, pre_seed

_CONFIG: Any = {"configurable": {"thread_id": "order-1"}}


def _sync(graph: EventGraph, values: dict[str, Any]) -> None:
    pre_seed(graph, _CONFIG, values)


def _async(graph: EventGraph, values: dict[str, Any]) -> None:
    asyncio.run(apre_seed(graph, _CONFIG, values))


@pytest.mark.parametrize(
    ("seed", "call"),
    [(_sync, "pre_seed()"), (_async, "apre_seed()")],
    ids=["pre_seed", "apre_seed"],
)
def describe_pre_seed():
    def when_a_name_is_no_stored_reducer():
        @pytest.mark.parametrize("name", ["referencs", "causes", "_cursor"])
        def it_refuses_the_call_and_names_the_valid_names(seed, call, name):
            references = Reducer[PaymentTaken, str](
                name="references", event_type=PaymentTaken, fn=lambda e: [e.reference]
            )
            graph = graph_of(send_receipt, reducers=[references])

            with pytest.raises(ValueError, match=name) as excinfo:
                seed(graph, {"references": ["pay-0"], name: []})

            assert str(excinfo.value).startswith(call)
            assert "['events', 'references']" in str(excinfo.value)
            assert not graph.compiled.get_state(_CONFIG).values

    def when_the_graph_has_no_checkpointer():
        def it_refuses_the_call(seed, call):
            graph = EventGraph([send_receipt])

            with pytest.raises(ValueError, match="checkpointer") as excinfo:
                seed(graph, {"events": [PaymentTaken()]})

            assert str(excinfo.value).startswith(call)
