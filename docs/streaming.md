# Streaming

All methods have async variants: `ainvoke()`, `astream_events()`, `aresume()`, `astream_resume()`. `stream_resume()` / `astream_resume()` are the streaming equivalents of `resume()`.

A resume stream yields only the events that the resumed run writes. A step can hold a handler that finished and a handler that paused. The resume stream does not yield the finished handler's events again.

```python
...  # QueryReceived, ReplyProduced and graph come from your app
from langgraph_events import emit_custom, emit_state_snapshot, on
from langgraph_events.stream import (
    CustomEventFrame,
    LLMStreamEnd,
    LLMToken,
    LLMToolCallChunk,
    StateSnapshotFrame,
    StreamItem,
)


@on(QueryReceived)
def step(event: QueryReceived) -> ReplyProduced:
    emit_state_snapshot({"messages": [], "step": "draft"})
    emit_custom("tool.progress", {"pct": 50})
    return ReplyProduced(...)


async for item in graph.astream_events(
    QueryReceived(...),
    include_llm_tokens=True,
    include_custom_events=True,
):
    if isinstance(item, LLMToken):
        print(item.content, end="")
    elif isinstance(item, LLMStreamEnd):
        print("\n[done]", item.message_id)
    elif isinstance(item, StateSnapshotFrame):
        print("snapshot:", item.data)
    elif isinstance(item, CustomEventFrame):
        print("custom:", item.name, item.data)
    else:
        print(item)
```

`StreamItem` is the union of every yielded type. `LLMToken`, `LLMStreamEnd` and `LLMToolCallChunk` are also exported from `langgraph_events`.

## Stream Options

| Flag | Enables | Frame types |
|---|---|---|
| `include_reducers=True` | Reducer snapshots alongside events | `StreamFrame(event, reducers, changed_reducers)` |
| `include_llm_tokens=True` | Real-time LLM token and tool-call deltas | `LLMToken(run_id, content)`, `LLMStreamEnd(run_id, message_id)`, `LLMToolCallChunk(run_id, call_index, tool_call_id, name, args_delta)` |
| `include_custom_events=True` | Custom event passthrough | `CustomEventFrame(name, data)`, `StateSnapshotFrame(data)` |
| `include_llm_tokens=True` or `include_custom_events=True` | The interrupts that the run leaves pending, after the run, in checkpoint task order. `value` is the `Interrupted` that the handler returned | `InterruptFrame(value, interrupt_id)` |

A run that leaves two or more interrupts pending reads their values from the checkpoint after the run. A value that does not read as an `Interrupted` then makes the stream raise `UnreadableInterruptError`. With one pending interrupt, the frame holds the value of the run, so the stream does not raise for a class that the serde cannot rebuild. `get_state()` raises for it. See [A pending interrupt that is not an `Interrupted`](control-flow.md#a-pending-interrupt-that-is-not-an-interrupted).

In a list for `include_reducers`, an unknown name raises `ValueError`, and an element that is not a `str` raises `TypeError`. A bare `str`, for example `include_reducers="data_items"`, raises `TypeError`. Pass a list, for example `["data_items"]`.

## Emission Helpers

Emit telemetry from a handler without importing the LangGraph callback APIs. The helpers are exported from `langgraph_events`.

| Function | Use case |
|---|---|
| `emit_custom(name, data)` / `aemit_custom(...)` | Arbitrary stream-only telemetry |
| `emit_state_snapshot(data)` / `aemit_state_snapshot(...)` | Typed state snapshot for a UI |
| `STATE_SNAPSHOT_EVENT_NAME` | The protocol name of a snapshot event (`"intermediate_state"`) |

## Reducer Deltas

With `include_reducers=True`, `StreamFrame.changed_reducers: frozenset[str] | None` carries the names of the reducers this event updated. Use it to skip re-emitting unchanged state. `None` means delta metadata is unavailable.

See [AG-UI Adapter](agui.md) for streaming to AG-UI frontends.
