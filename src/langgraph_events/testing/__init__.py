"""Run the behaviour of an ``EventGraph`` in a test, on LangGraph.

Import it as ``langgraph_events.testing``. No other part of the library imports
it. See ``docs/testing.md``.
"""

from langgraph_events.testing._thread import TestThread

__all__ = ["TestThread"]
