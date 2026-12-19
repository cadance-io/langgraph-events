# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Breaking

Each row is one breaking change.

| Before | Now | Fix |
|---|---|---|
| A handler could pause with a raw `langgraph.types.interrupt()` call, also in a function, a tool or a LangGraph graph that it runs. The answer came back into the handler body. With `raises=Exception` on the handler, the call became `HandlerRaised(GraphInterrupt)`, and the thread did not pause | A call of `interrupt()` in user code that the library runs raises `RawInterruptError`, a `TypeError`, where it is made. User code is a handler body, an invariant, the `fn=` of a reducer, a `Derived`, a service factory or a LangChain callback handler that fires in the handler step, and each function, tool or graph that one of them runs in the `EventGraph` thread. The `is_set()` of a `pause_on=` or `stop_on=` signal, and a field value that an `@on()` field matcher compares, are user code too. The call takes no answer, and the thread opens no question. Each new run on the thread raises again until the code is fixed. With the default `raise_error = False` on a LangChain callback handler, LangChain logs the error, and the run goes on with no pause. `raises=` does not catch the error. A handler that catches the error itself goes on, and an `Interrupted` that it then returns gets the next answer. A `GraphInterrupt` that user code raises itself, such as `NodeInterrupt`, gets the same error. The refusal protects the `EventGraph` thread. A graph that a handler runs with its own checkpointer and its own thread id pauses in its own thread, and returns LangGraph's result to the handler. The library does not see that pause, does not show it as a question, and does not support it. A callback handler at the boundary of a node, such as `on_chain_start()` of the handler node, is not refused. A call in the `fold=` of a `FoldReducer` or in a `reducer=` merge raises the `RuntimeError` of LangGraph, and stores no pause. LangGraph stores the pending writes of the failed step. Each later run, `get_state()` and `graph.event_store.abandon(config)` on the thread then raise the same error. To recover, remove the call, then follow the steps for a merge function that raises | Return an `Interrupted` subclass from the handler, and take its answer as an event in another handler. For two questions, return one `Interrupted` from each of two handler calls, for example one for each event. A subgraph, a prebuilt agent or a tool that pauses in the `EventGraph` thread, a question that is not an event, and `interrupt(..., response_schema=)` have no replacement. See [A raw `interrupt()` in a handler](docs/control-flow.md#a-raw-interrupt-in-a-handler). See #289 |
| A pending interrupt whose value is not an `Interrupted` gave `get_state().interrupted == None`. The `InterruptFrame` of a stream left out `None` and passed a `dict` on. An AG-UI reconnect reported no interrupt for `None`, and `Interrupt(reason="dict")` for a `dict`. A resume list entry for such a value ended with `RUN_ERROR` code `unanswerable_interrupt`. A new message on a thread paused by `interrupt(None)` ended with `RUN_ERROR` with no code. Stored data gives such a value: a class that the serde cannot rebuild, a migration that maps a stored `Interrupted` onto a class that is not one, or a pause that an older release stored for a raw call. In this release, a raw call in a LangChain callback handler at the boundary of a node also gives one | `get_state()`, `aget_state()` and a resume with `seeds=` raise `UnreadableInterruptError`, a `ValueError`. The `InterruptFrame` of a stream raises it after a run that leaves two or more interrupts pending. With one pending interrupt, the frame holds the value of the run. Each AG-UI run and each `connect()` on such a thread ends with `RUN_ERROR` code `unreadable_interrupt`. The `message` of that `RUN_ERROR` holds no detail of the thread. The adapter logs the detail at `WARNING`, with the thread id. The message of the error names the type and the id of each such interrupt | For a class, make it importable again before the thread runs again. For a migration, make its target class an `Interrupted`. For a callback handler, remove the call. For a stored raw pause, it is recommended to answer it on the older release before you deploy. A `resume({id: answer})` after the deploy answers it only in the cases that the linked section states. To drop the question, call `graph.event_store.abandon(config)`. See [A pending interrupt that is not an `Interrupted`](docs/control-flow.md#a-pending-interrupt-that-is-not-an-interrupted) |
| `AGUIAdapter.stream()` refused client state for a handler that named `langgraph.types.interrupt` with `RUN_ERROR` code `raw_interrupt_takes_no_client_state` | No run gives this code. A thread paused on a raw call by an older release ends with `RUN_ERROR` code `unreadable_interrupt` | Remove a client branch on `raw_interrupt_takes_no_client_state`. Handle `unreadable_interrupt` |
| `InterruptFrame.value` was typed `Any` | It is typed `Interrupted` | Remove the checks for a value of another type |
| `EventTopology.returns_interrupt(node_name, value)` told whether a handler paused by returning *value* | The method is removed | Remove the call. Each pending interrupt that reads as an `Interrupted` comes from its handler, unless an older release stored a raw call that passed an `Interrupted` |
| `EventGraph.seed_target()` returned `None` when each answered interrupt came from a raw call | It returns the id of the first answered interrupt, as a `str`. It raises `UnreadableInterruptError` when the value of an answered interrupt is not an `Interrupted`. A resume with `seeds=` raises the same error, not `ValueError` | Remove the test for `None`. Catch `UnreadableInterruptError` |
| `TestThread.open_questions` was a `Mapping[str, Interrupted]` keyed by the node name of the handler that asked. `TestThread.answer()` took `asked_by=` with a node name. Two open questions of one handler node raised `NotImplementedError` | `TestThread.open_questions` is a `tuple[Interrupted, ...]` in LangGraph order. `TestThread.answer()` takes `to=` (an `Interrupted` subclass, matched with `isinstance`) and optional `where=` (a synchronous predicate on that question), and `asked_by=` is removed. Two or more equal open questions raise `NotImplementedError`. Two distinct open questions are supported, for example from two handlers that ask in one round. A handler node has one open question at a time. The refusal of two open questions of one handler node is removed. `answer()` raises `ValueError` for `where=` without `to=`, or when zero or two or more open questions match, whatever the `on_unresumable` policy is. `answer()` raises `TypeError` when `to=` is not an `Interrupted` subclass, or when `where=` is not a synchronous callable or returns an awaitable. See #287 | Assert on `thread.open_questions` as a tuple of question events, for example `(ApprovalRequested(total=40),)`. Tuple equality checks order, which follows handler registration order. When order does not matter and each question is hashable, compare `set(thread.open_questions)`. Replace `answer(event, asked_by=...)` with `answer(event, to=QuestionClass)`, and add `where=lambda q: ...` when two open questions match that class. Where two handlers open equal questions, give each question its own `Interrupted` subclass or a field that sets them apart, or call `EventGraph.resume()` by interrupt id. See [Two open questions](docs/testing.md#two-open-questions) |
| A `TestThread` run that opened a question that is not an `Interrupted` raised `NotImplementedError`. Its message stated a call of `langgraph.types.interrupt()`, also for a class that the serde cannot rebuild. Each later `send()` and `answer()` raised it again before it ran | It raises `UnreadableInterruptError`. The message names the type and the id of each such interrupt, and the next step. `open_questions` keeps the tuple of the read before that run. Each later `send()` and `answer()` raises it again before it runs | Expect `UnreadableInterruptError` |
| Stacking two `@on` decorators on one function replaced the inner subscription and modifiers with no error. An inner event type outside the outer subscription did not run the handler. Bare `@on` or modifier-only `@on(...)` above `@on(...)` on a union annotation raised `TypeError`. `@on(Type, ...)` on an inline `Command` method was overwritten at topology construction. Its field matchers and `node_name` stayed on the handler | A second `@on` decorator on one function raises `ValueError` at decoration time for bare `@on`, modifiers-only `@on(...)` and explicit `@on(Type, ...)`. The inner subscription and its modifiers stay unchanged. The message names the handler, its subscribed event types, combining event types and modifiers in `@on(A, B, ...)`, and separate handlers for separate field matchers. `@on(Type, ...)` on an inline `Command` method raises `ValueError` at topology construction. `@on` on a built inline `Command` handler raises `ValueError` at decoration time. See #294 | Combine event types and modifiers in one `@on(A, B, ...)` decorator. For separate field matchers, write separate handlers. Remove `@on` from an inline `Command` method. Declare `raises`, `invariants`, `previously` and `retry` as class attributes on the `Command`. See [Handler Subscription](docs/api.md#handler-subscription) |
| After a run stopped on `MaxRoundsExceeded`, the next run on the thread gave that stored halt to each reducer and each `fold=` over `Halted` or `MaxRoundsExceeded`. The reducer collected the halt a second time | The next run does not give the halt that the router stored to a reducer or a `fold=`. A `MaxRoundsExceeded` that the next run seeds is collected. See #295 | To read the halt of an earlier run, read it from the event log: `graph.get_state(config).events.latest(MaxRoundsExceeded)` |
| The package required `langgraph>=0.2.0` and `langgraph-checkpoint>=4.0.3`. With LangGraph older than 1.2.20, a second interrupt of one handler step got the id of the first. With `langgraph-checkpoint` older than 4.3.0, a stored dataclass that LangGraph cannot rebuild read as `None` | The package requires `langgraph>=1.2.20` and `langgraph-checkpoint>=4.3.0`. Each interrupt of a handler step gets its own id. A second question of a handler step that LangGraph older than 1.2.20 stored keeps the id of the first question after the upgrade. A stored dataclass that LangGraph cannot rebuild reads as a `dict` of its stored fields. See [A class that LangGraph cannot rebuild](docs/event-migrations.md#a-class-that-langgraph-cannot-rebuild) | Upgrade LangGraph to 1.2.20 or newer. LangGraph 1.2.20 installs `langgraph-checkpoint` 4.3.0 or newer. See #285 |

### Changed

- The `pending_interrupts` value of the AG-UI `CheckpointState` is typed `list[Interrupted]`. Before, it was `list[Any]`, and it left out a `None` value.
- A resume with `seeds=` and no `config` raises `ValueError` that asks for the config of the paused thread. Before, the error named a raw `langgraph.types.interrupt()` call.

### Added

- **`RawInterruptError`** and **`UnreadableInterruptError`** are exported from `langgraph_events`. `UnreadableInterruptError.interrupts` holds each LangGraph `Interrupt` whose value is not an `Interrupted`. See #289.
- **`EventGraph.get_phase(config)` and `aget_phase(config)` read the phase of a thread.** The result is one of `NotStarted`, `Settled`, `Stopped`, `Waiting`, `Failed`, `Unfinished` or `Stranded`. See [The phase of a thread](docs/control-flow.md#the-phase-of-a-thread). See #284.
  - `Waiting.interrupts` holds each open question as an `OpenInterrupt`: the `Interrupted` event, its LangGraph `interrupt_id` and the node name. `interrupt_id` is the key of `resume({interrupt_id: answer})`. Each question that LangGraph 1.2.20 or newer stores has its own id, also the second question of one step. A second question of a handler step that LangGraph older than 1.2.20 stored keeps the id of the first question after the upgrade.
  - `Stopped.event` is the last event of the log when it is a `Halted` or a `RunPaused`: a deadline, a signal, a cancel, `MaxRoundsExceeded`, `abandon()`, a refused resume or a returned `Halted`. The next event is dispatched. When a parallel step stores an event after a returned `Halted`, the phase is `Settled`.
  - `Failed` holds the node name of each step with a stored error. `Failed.waiting` holds each open question of a step that did not fail. A question of a failed step is not in it, also when LangGraph holds a stored answer for it (issue 277).
  - `Unfinished` means that a step is left to run with no error and no interrupt. The checkpoint cannot tell a live run from a run whose process stopped.
  - `Stranded` means that the checkpoint holds an interrupt of a step that this graph cannot schedule, for example a handler that the graph no longer registers. `Stranded.values` holds the `Interrupted` event of each such interrupt. `Stranded.failed` names each step that this graph schedules and that holds a stored error, as `Failed.nodes` does. `Stranded.waiting` holds each open question of a step that this graph schedules and that did not fail.
  - A config that names a `checkpoint_id` raises `ValueError`. A graph with no checkpointer raises `ValueError`. A pending interrupt whose value is not an `Interrupted` raises `UnreadableInterruptError`, as `get_state()` does.
  - `GraphState` is not changed. `is_interrupted` stays `True` on a thread whose phase is `Failed` with a stored answer.
- `EventGraph.checkpointer` gives the checkpoint saver of the graph, or `None`. `EventTopology.interrupt_types` gives each `Interrupted` class that a handler return annotation names. See #284.
- **`langgraph_events.mcp` is a new optional package with the wire contracts for a Model Context Protocol server.** Install it with `pip install "langgraph-events[mcp]"`. The extra installs `fastmcp>=3.4.10,<5`, `pydantic` and `jsonschema`. See [MCP Adapter and Wire Contracts](docs/mcp.md). See #284.
  - `Entry(model, build)` states how a tool argument becomes an event. `Answer(question_type, model, build)` states how a host answers one interrupt class. `View(event_type, model, render)` states how an event becomes wire data. `Answer` and `View` are each for one exact class. They do not cover a subclass.
  - `Entry.of(EventClass)`, `Answer.of(InterruptClass, EventClass)` and `View.of(EventClass)` use the event dataclass as the wire model.
  - `Entry.schema()` and `Answer.schema()` return a copy of the input schema: the validation schema of pydantic, with `additionalProperties: false` on each class node that states none. A class with `extra="allow"` stays open.
  - A contract raises `ContractError` when it is built for a class that is not an `Event`, for a parameterized class such as `Box[int]`, for an abstract event class, or for a question type that is not a subclass of `Interrupted`. It raises `ContractError` when `build` or `render` is not callable. It also raises `ContractError` when pydantic has no JSON Schema for the model, when the schema is not an object, or when the model of a view has no `isinstance` check, for example a `TypedDict`.
  - `parse()` first checks the arguments against the input schema with `jsonschema`. One `InvalidArgumentsError` holds each problem that the schema finds, one line per problem with its path: an unknown key, a missing key and a wrong type together. A line names a numeric bound, and a missing or unknown tag of a discriminated union names the allowed tags. Arguments that nest too deep for the schema check give one line. When the schema finds no problem, pydantic validates the arguments as strict JSON, and its errors come in their own `InvalidArgumentsError`.
  - A contract does not prove at build time that each key that the schema accepts reaches the model. An open shape behaves as in pydantic, for example `Model | dict[str, int]`, `Json[Model]`, a schema written by hand or `dict[UUID, int]`. A dataclass field with `init=False`, and a model with `validate_by_alias=False`, can lose a key that the schema accepts. See [Limits](docs/mcp.md#limits).
  - `parse()` raises `TypeError` when `build` returns a value that is not an `Event`. A `TypeError` from the constructor of the model is raised as is. `parse()` does not catch an exception from `build`. `build` can raise `InvalidArgumentsError` with a list of lines. `View.dump()` raises `TypeError` when `render` returns no instance of the model. `View.dump()` writes each key by its alias.
  - `Answer.host_advice` holds the advice of the contract on who answers a question: `HostAdvice.ASK_PERSON`, the default, or `HostAdvice.HOST_CAN_DECIDE`. The library cannot check who decided an answer.
  - An import of `langgraph_events.mcp` without the extra raises `ModuleNotFoundError` that names the install command.
  - A host reads a thread as one `ThreadReport`: the thread id, the `cursor` (the count of events), the phase, an optional state object and one instruction. The phase is one of `not_started`, `settled`, `stopped`, `waiting`, `failed`, `unfinished` or `stranded`. A `waiting` phase lists each question with its `interrupt_id`, its data, its `answer_schema` and its `host_advice`. An interrupt with no answer contract is listed as `unanswerable`, with no id. A `failed` phase holds only node names, and a `stranded` phase holds only type names. A type name is the qualified name of the class, for example `Billing.Approval`. See [What a host reads](docs/mcp.md#what-a-host-reads).
  - Each tool call gives one result type: `TurnRan`, `TurnFailed`, `ThreadRead`, `StaleInterruptId`, `StaleCursor`, `SendRefused`, `AnswerRefused`, `InvalidInput` or `ThreadRefused`. `to_wire()` gives its JSON object, tagged by `outcome`.
  - A result that ran or read holds an `EventsPage`: the shown events from one index up to a limit, the index `next` for the rest, and the count `omitted`. A refusal holds no events. `stale_cursor`, `send_refused`, `stale_interrupt_id` and `answer_refused` hold the report. `invalid_input` and `thread_refused` hold no report. Only an event whose exact class has a `View` is shown.
  - `MCPAdapter` gives one `EventGraph` four tools for a host model: `<name>_start`, `<name>_send`, `<name>_answer` and `<name>_status`. `MCPAdapter.tools` holds them as fastmcp tools for `FastMCP(..., tools=adapter.tools)`, and the methods `start`, `send`, `answer` and `status` give the same operations. A write tool returns after its turn ends. The adapter passes no deadline. The text part of each result is the JSON of the structured result.
  - A turn runs in its own task, from the lock to its release. A cancel or a timeout of the call raises `CancelledError` to fastmcp, and the turn runs to its end. So an answer runs one time, and a later `status` shows the phase after the turn. Tests over streamable HTTP, stateless and stateful, show the same result.
  - `MCPAdapter.wait_for_turns()` returns when each turn that runs now has ended. Call it in the shutdown of the server. Without it, a stop of the server process does not wait for the turn of a cancelled call, and the thread can then read `unfinished`.
  - The adapter raises `ContractError` at build when `entry=` is an `Answer` or a `View`. It also raises `ContractError` when an interrupt class or a viewed class is nested in a class, and the serde of the checkpointer is not a `NamespaceAwareSerde`. LangGraph's default serde cannot read such a class back. It raises `ContractError` for such a class defined in a function body, because no serde can read it back. It raises `TypeError` when `turn_lock=` is not callable, or is a class that is not an async context manager.
  - Each tool checks its arguments against a closed schema before it calls `thread=`, and gives `invalid_input` for a problem. `errors` holds 20 lines at most, each 200 characters at most. A string or a key with a lone surrogate is refused.
  - `thread=` is a required async function `(thread_id, ThreadAction) -> Awaitable[RunnableConfig]`. It runs before each read of the thread. A `thread=` or a `new_thread_id=` that is not an async function raises `TypeError` that names it, and so does a `thread=` result that is not a mapping. It raises `ThreadRefusedError` to refuse a call. A config for another thread id raises `ValueError` with both ids. The library holds no auth model and mints no thread id: `<name>_start` needs `new_thread_id=`.
  - `turn_lock=` is a required hook `(RunnableConfig) -> AbstractAsyncContextManager[None]`. A result that is not an async context manager raises `TypeError` that names it. `start`, `send` and `answer` hold it from before the read of the phase until after the read of the report. With `turns=None` the run ends inside that time, so one turn at most runs on a thread. `EventLoopTurnLock` is correct for one event loop only. A server with two or more worker processes, or two event loops, must pass a lock on a shared store. Without a shared lock, two answers to one question can both run for the whole time of the step.
  - `answer` takes the `interrupt_id` of one open question. An id that no open question has gives `StaleInterruptId`. The id of a question of a failed step is such an id. An id of an open interrupt with no contract, of a thread with a failed step, or of a stranded thread gives `AnswerRefused`. `send` takes the `cursor` of the thread. Another cursor gives `StaleCursor`.
  - `send` runs on a thread that is not started, settled or stopped. On a waiting, failed, unfinished or stranded thread it gives `SendRefused`. `SendRefused.message` is one fixed text, and `thread.instruction` gives the next step.
  - The page of a turn holds 50 shown events at most (`EVENT_LIMIT_DEFAULT`). `<name>_status` takes `limit` from 1 to 200 (`EVENT_LIMIT_MAX`).
  - `turns=` takes an object with `astream_events` and `astream_resume` for an application that runs turns in another process. Each check, the lock and each report stay in use. The adapter holds `turn_lock=` only while a method of that object runs. So each method must not return, raise, or finish a cancel before the run has stopped writing to the thread. A runner that cannot give that must hold its own lock for the life of the run, inside `turn_lock=`. The library does not check this.

### Fixed

- After a run stops on `MaxRoundsExceeded`, the next event on the thread is dispatched. Before, the library stored that event and ran no handler, with no error, and the event was lost. This also holds for a thread that halted before this fix. The events of the halted round that were not dispatched stay not dispatched. A reducer or a `fold=` over `Halted` does not collect the stored `MaxRoundsExceeded` in the next run. Before, the next run collected it. See #295.
- The docstring of `InterruptFrame` and the `id` row of the AG-UI `Interrupt` table state that each interrupt of a handler step gets its own id. Before, both texts stated that a second interrupt of one handler step gets the same id. See #285.
- [A class that LangGraph cannot rebuild](docs/event-migrations.md#a-class-that-langgraph-cannot-rebuild) states what LangGraph's reader returns for a stored dataclass that it cannot rebuild. It returns a plain `dict` of the stored fields. The fields are kept, but the module and the class name are lost. The section also states these facts:
  - A restore of the class revives the event only before the thread runs again.
  - A plan finds such a thread, and a graph with `NamespaceAwareSerde` prevents the damage.
  - A pending interrupt of such a class is refused. See the `UnreadableInterruptError` row of the Breaking table.

  The testing page, the rows of the change table, the reducer table, the note on framework migrations and two sections of the migration gate page link to it. Before, these texts stated that the reader returns `None`. See #285.
- The reason of a plan that refuses an entry that is not an event states that a restore of the class revives the entry only if the thread has not run since the class changed. Before, the reason told you to restore the class with no condition. See #285.
- The lock file holds LangGraph 1.2.25 and `langgraph-checkpoint` 4.4.1. Before, it held LangGraph 1.2.14 and `langgraph-checkpoint` 4.1.1. The lock holds `meteorjson` in place of `orjson`. `meteorjson` is a fork of `orjson` with the fixes of PYSEC-2026-4403, PYSEC-2026-4405 and PYSEC-2026-4406. See #285.

## [0.61.0] - 2026-12-15

### Breaking

Each row is one breaking change.

| Before | Now | Fix |
|---|---|---|
| On a thread that answered a question and paused again, `get_state().interrupted` was the last answered question | It is the open question. It is `None` when each open interrupt holds a value that is not an `Interrupted`, for example after `langgraph.types.interrupt("text")` | To read the last answered question, call `state.events.latest(Interrupted)` |
| `invoke()`, `ainvoke()`, `stream_events()` or `astream_events()` with a new event on a thread with an open interrupt ran the event. The open question left the thread, and the events of each handler that finished in the paused round left the log, with no error | The call raises `ThreadPausedError`, a `RuntimeError`, before it writes anything | Answer with `resume({id: answer})`, dismiss with `resume({id: Dismissed(interrupted=...)})`, or call `graph.event_store.abandon(config)`. Then send the event. See [A new event on a paused thread](docs/control-flow.md#a-new-event-on-a-paused-thread). See #271 |
| `EventGraph.pre_seed()` and `EventGraph.apre_seed()` wrote reducer values into a thread with no event | Both methods are removed. `langgraph_events.testing` has `pre_seed()` and `apre_seed()`. They write reducer values only. They raise `ValueError` for `events`, for a name that is not a stored reducer, and for `None` as the value of a `ScalarReducer` whose default is not `None` | In a test, import them and pass the graph first: `pre_seed(graph, config, values)`. To start a test after events that already happened, pass the events to `TestThread.start(graph, history=[...])`. A test that wrote `events` into a raw graph thread now writes, with `pre_seed()`, the reducer values that those events give. Or it starts a `TestThread` with `history=` instead. In an application, send an event that the reducer folds. See [A state that no event gives](docs/testing.md#a-state-that-no-event-gives) |
| `langgraph_events.testing.pre_seed()` or `langgraph_events.testing.apre_seed()` on a thread with a step left to run, for example after a failed run, wrote the values and kept that step | The call raises `ValueError` before it writes anything | Call `graph.event_store.abandon(config, require_interrupt=False)` first. The log keeps the events of the failed run |
| `langgraph_events.testing.pre_seed()` or `langgraph_events.testing.apre_seed()` with a config that names a `checkpoint_id` that the thread does not hold wrote a new head of the thread, with no earlier event. A known `checkpoint_id` of the thread raised `KeyError` | The call raises `ValueError` before it writes anything | Drop `checkpoint_id` from the config |
| `langgraph_events.testing.pre_seed()` or `langgraph_events.testing.apre_seed()` on a thread with an open interrupt wrote the values. The open question no longer showed, the events of each handler that finished in the paused round left the log, and a later `resume()` ran those handlers again | The call raises `ThreadPausedError` before it writes anything | Close the question first. To add events to the answer of a resume, pass `seeds=` to `stream_resume()` or `astream_resume()` |
| When the merge function (`reducer=`) of a reducer raised on the events of a finished round, the next `invoke()`, `ainvoke()`, `stream_events()`, `astream_events()`, `langgraph_events.testing.pre_seed()` or `langgraph_events.testing.apre_seed()` ran, and dropped those events with no error | The call raises the error of the reducer, as `get_state()` already did, and the thread keeps the events. A run with `durability="exit"` gives no such guarantee. When `fn=` raises, the handler fails and its result is lost, as before | Correct the reducer, then read `get_state(config)`. If a question is open, answer it. If no question is open, call `graph.event_store.abandon(config, require_interrupt=False)` to keep the events. See [A new event on a paused thread](docs/control-flow.md#a-new-event-on-a-paused-thread) |
| `AGUIAdapter.stream()` with a new message on a thread paused by `langgraph.types.interrupt(None)` ran the seed and dropped the pause | The run ends with `RUN_ERROR` | Pause with an `Interrupted` subclass. To free a thread that is already paused, call `graph.event_store.abandon(config)` |
| An `include_reducers=` list with a name that is not a reducer or a `Derived` of the graph gave a `UserWarning`. The stream and the AG-UI state snapshots left out the name with no error | `AGUIAdapter(include_reducers=...)` raises `ValueError` at construction. `stream_events()`, `astream_events()`, `stream_resume()` and `astream_resume()` raise it before the first frame and before any write to the thread. A resume on a thread that is not paused raises it too, whatever the `on_unresumable` policy. The message names each unknown name, the nearest valid name when one is close, and the valid names. On a paused thread, `ValueError` now comes before `ThreadPausedError`. An element that is not a `str` raises `TypeError` that names the element and its type. A bare `str`, for example `include_reducers="data_items"`, raises `TypeError` and asks for a list. Before, the stream read each character as a name, and `""` selected nothing with no error | Correct the name, or register a reducer or a `Derived` of that name |

### Changed

- `invoke()`, `ainvoke()`, `stream_events()`, `astream_events()`, `langgraph_events.testing.pre_seed()` and `langgraph_events.testing.apre_seed()` load the checkpoint of the thread one more time, before they write. One exception: `astream_events()` with `include_reducers` together with `include_llm_tokens` or `include_custom_events` already loaded it, so it loads as many checkpoints as before. An AG-UI turn loads no more checkpoints than before either.

### Added

- **`langgraph_events.testing` runs one behaviour of a graph in a test.** See [Testing](docs/testing.md). See #272.
  - `await TestThread.start(graph)` makes a new thread. `thread_id=` sets the id that a handler reads from its config. A graph with no checkpointer is refused.
  - `send()` sends an event and runs `ainvoke()` until the thread waits for an answer or ends. `answer()` runs `aresume()`. Both pass `deadline=`, `pause_on=` and `stop_on=` unchanged.
  - `open_questions` is a read-only mapping of each open `Interrupted`, by the node name of the handler that asked. It is empty when no question is open. `answer(event, asked_by=name)` answers the question of that handler by its interrupt id. A name that is not a key of `open_questions` raises `ValueError`, and the message names the open keys. Two open questions of one handler node raise `NotImplementedError`.
  - Where the library has a rule, its error reaches the test with a note that names the next step: `ThreadPausedError` for `send()` while a question is open, the `RuntimeError` of LangGraph for `answer()` with no `asked_by=` while two or more questions are open, and the `on_unresumable` policy for `answer()` with no open question.
  - It runs the graph on LangGraph, with the checkpointer of the graph, so a value that the serde cannot save fails the test.
  - `history=` starts a thread after events that already happened. It takes only events that no handler of the graph takes. An `Interrupted`, a `Resumed`, a `Halted` or an event that a handler takes raises `ValueError` before the start writes. `start()` writes the history with no handler run, and then reads the thread from LangGraph.
- **`EventTopology.handlers_taking(event)` gives the graph-node name of each handler that a router round gives the event to.** It matches as dispatch does, field matchers included. A `Halted`, a `HandlerAbandonedOnSignal` and a `HandlerCutOnSignal` give an empty tuple, because a router round gives them to no handler. A seed of the last two still reaches a handler.

### Fixed

- **`get_state().interrupted` and `aget_state().interrupted` give the open question at each pause.** Before, they read the event log first. A question joins the log only with its answer. So from the second pause on, they gave a question that already had its answer. The same occurred when a resume by interrupt id answered one of two open questions. For that case, the fix needs LangGraph 1.2.13 or later, because an older version still reports the answered question. When two or more questions are open, the value is the first in checkpoint task order, as before on a first pause. The docs now state this. See [Reading the open question](docs/control-flow.md#reading-the-open-question). See #270.

## [0.60.0] - 2026-12-10

### Breaking

Each row is one breaking change.

| Before | Now | Fix |
|---|---|---|
| `baseline update` wrote version 6 over a file of version 1 to 5 with no question. The update recorded the value shapes of the code as the shapes that a release stored. So a value field that the same change changed was never judged | `baseline update` exits 2, and `update_baseline()` raises `ValueFieldsUnrecordedError`. The message names the command with `--no-value-change` and the call `update_baseline(target, no_value_change=True)`. The `baseline-stale` finding names both too | Run `baseline update --no-value-change` on code that moves no value class and changes no value field, or `update_baseline(target, no_value_change=True)`. Commit that baseline before you change a value field. The 0.59.0 entry for the version 6 baseline says `baseline update`. Under this release, that first update needs `--no-value-change` |
| `NamespaceAwareSerde.value_shapes()` and `NamespaceAwareSerde.unverified_value_places()` returned the value shapes of the serde and each place that the gate cannot judge | Both methods are removed. No code of the library called them | Read `GateReport.unverified` from `check()`. The baseline file holds the shapes under `values` |
| `UnrevivedIdentity` held `module` and `qualname` | It also holds a required `cause`, the error of the read. A call with two arguments or an unpacking into two names raises | Pass the cause, and unpack three names. A reason that names the causes gives the first line of each, cut to 200 characters |
| A `rewrite` plan read a thread as `clean` or `rewrite` when it held a pydantic value whose class refuses its stored fields. LangGraph builds such a value with `model_construct`, with no validation, and logs nothing | The plan refuses the thread, and `rewrite` exits 1. The plan calls the class on the real stored fields, as LangGraph's reader does. This also refuses a class that refuses valid data by its own design, for example a strict tuple field, a field serializer whose output the field does not accept, or a validator that needs a context. The reason is `<module>:<name>: <place>: <error type> revives raw`. The `rewrite` command prints the remedy once, after the threads | If the stored shape is old, add or fix `@transform_fields` on the class. If a stored value breaks a constraint of the class, make the transform convert the value, or relax the constraint. If the class revives raw by its own design, fix the class, or pass `--accept raw-revive` to `rewrite`, or `accept_raw_revive=True` to `plan_rewrite()`, `rewrite_store()` or `rewrite_live_set()` |
| `ThreadRewrite.lost_values` named each value class that reads as raw data. A thread that the plan did not judge also held `()` | `ThreadRewrite.values` holds a `ValueJudgment` with `lost`, `raw` and `unjudged`. It is `None` when the plan did not judge the stored values, for example for a thread with no checkpoint, or a thread that its history refuses. `values` is required and keyword-only, so a construction with no `values` or with `values` by position raises `TypeError` | Read `thread.values.lost`. Test `thread.values is None` before you read it. Build a `ThreadRewrite` with `values=ValueJudgment(lost=...)`, or with `values=None` for a thread that the plan did not judge |
| Under 0.59, a read of a stored pydantic record whose fields are a list, not a dict, returned the list, also for a class with a transform. The transform did not run | For a class with a transform, the read raises `ValueError`: `Cannot revive the value <module>:<name>: the stored record holds a list, not a dict of fields, so the transform cannot run`. A rewrite plan refuses the thread | Remove the value. See 'Removing a damaged value on purpose' in `docs/event-migrations.md` |
| Under 0.59, an event transform that only changed the type of a value, such as `1` to `True`, `1` to `1.0` or `"red"` to a `StrEnum` member, left the stored bytes | A plan reads such a thread as `needs a rewrite`. So after an upgrade, a plan-only `rewrite --expect` step exits 1 on a store that 0.59 rewrote | Run `rewrite --apply` once under this release, or run the plan step with `--accept rewrite` |

### Added

- `baseline update` prints each difference that it writes, or says that the file matches the code. `update_baseline()` returns those lines. The update writes the file only when its text changes. A file with the same content in another layout gives the line `~ the layout of the file`.
- `ValueJudgment.raw` holds each pydantic value that LangGraph builds with no validation, as a `RevivedRaw` with its label and its cause. The cause names the place and the pydantic error type of each error, or the type of another error that the constructor raised. It holds no error message, because a message can hold a stored value. A place inside a dict holds the stored key. To judge a value, the plan builds it once more with its class, so its validators run again.
- `rewrite --accept raw-revive` and `accept_raw_revive=True` accept such a value. Then the value does not refuse its thread, and the output names it with `revives raw, accepted`. Give `--accept` twice to also accept a verdict, for example `--accept rewrite --accept raw-revive`. `rewrite` exits 2 when `--accept` names two verdicts, for example `--accept rewrite --accept refused`. The `accepted` head and the next `Run:` command name each `--accept` word that the run got. When the last plan holds an accepted raw value, the head reads `accepted, clean (--accept raw-revive; ...)` also for a clean plan, and a line says that each later plan refuses the value again while the store holds it, unless it gets `--accept raw-revive` too. The remedy of a refused raw value says the same. `Accept` holds the two words.
- A `rewrite` plan refuses a thread that holds a value whose write raises, because no rule can tell whether the write keeps its class names. The reason starts with `no rule can tell whether a write keeps the class names of`, and the output adds `not verified: <class>: <reason>`. `ValueJudgment.unjudged` holds these values. Before, the plan reported each class of such a value as `reads as raw data`.
- A `rewrite` plan names each class that a migration rewrites, for example `t1: needs a rewrite, migrates myapp.order:Shipping`. `ThreadRewrite.migrated_label` holds the text.
- When a plan refuses a thread and rewrites another, the output says that the rewrite skips the refused thread.
- `langgraph_events` exports `RevivedRaw`, `ValidationFailed`, `ValidationIssue`, `ConstructorRaised` and `UnjudgedLoss`, the types that `ValueJudgment` holds. `langgraph_events.serde.migrations` exports `NoValueChangeRefusedError`, which `update_baseline()` raises.
- `UnrevivedIdentity.cause` holds the error of the read. A refused thread whose history names such an identity gives the error in its reason.

### Changed

- The docs state the rule for a value transform: it must return its input unchanged when the input already has the live shape. When a transform changes a value of the live shape, such as with `fields["unit"] = "percent"`, `check` passes. A rewrite plan reads each thread that holds such a value as `needs a rewrite`, also a value that the current release wrote. Nothing tells it apart from a needed migration. Before, the docs said only that a transform must be idempotent. See 'What the gate does not verify' in `docs/event-migrations.md`.

### Fixed

- The `wrong release` output of `rewrite` keeps each `--accept` word in its `Run:` command. Before, the command dropped them. `WrongRelease.render()` takes `accept=`.
- `baseline update --no-value-change` on a file of version 1 to 5 prints `+ value <class> shape <shape>` for each live shape that it records. Before, it printed no line for these shapes, so the output did not show what the update recorded.
- `baseline update` prints one line for a changed live shape of a value class: `~ value <class> live <old shape> -> <new shape>`. Before, it also printed `+ value <class> shape <new shape>`, which reads as a new class.
- A `rewrite --apply` pass line names the refused threads that the pass skips, for example `pass 1 (skips 2 refused threads): ...`. Before, the line said `0 refused` while threads stayed refused.
- When a rewrite writes an accepted raw value, pydantic can print a serializer warning that holds the stored value, as the app does when it writes such a value at runtime.
- An `unrevivable-value` finding for a pydantic class with a `before` or `wrap` model validator, or with a `validation_alias`, says `<class> has a validator or an alias that can convert these fields: <problems>. The gate cannot run a validator.`. The `<problems>` name only the stored fields or tags that the class does not accept. A finding whose only problem is a required field that is not stored gets no such sentence. The finding asks to add `@transform_fields` that converts them, so the rewrite migrates the stored data. The field names still decide, as for each other class. Before, the finding said that pydantic ignores an unknown field.
- `baseline update` prints `~ value <class> live <old shape> -> <new shape>` when only the live shape of a value class changed, and `check` names it under `baseline-stale`. Before, the update said `the same content, in the layout that the update writes`, and the `baseline-stale` finding listed no difference.
- `baseline update --no-value-change` exits 2 when the update adds a value transform or a value move, and `update_baseline(target, no_value_change=True)` raises `NoValueChangeRefusedError`, a `ValueError`. Such a migration proves that the code changes a value. Before, the update recorded the changed shapes as shapes that a release stored, so the gate did not judge the change. A committed baseline of version 1 to 3 records no migration, so when the code holds a value migration, the refusal says that the update cannot tell whether it is new. The output starts with `error:` and names the two commands, as for the other baseline errors.
- An `unrevivable-value` finding for a class with no transform asks to add `@transform_fields`. Before, it asked to fix the transform of the class.
- A union of an option with a `Literal` tag field and an option whose field of the same name is a plain `str` passes `check`. Before, the `revive` rule failed unchanged code with `no option accepts the tag`.
- The value shape of a pydantic model now holds the fields of each class at a field whose annotation is a subscripted generic alias, such as `list[Answer[Said, Done]]` for `type Answer[S, D] = ...`. The shape binds each type parameter of the alias to its argument. Before, `check` printed the place as `not verified`, and the gate did not see a changed field of a class that the alias holds.
- A rewrite stores an event again when a transform changed the type of a value, for example `1` to `True`, as for a value class. Before, an event transform that only retyped a field left the stored bytes, so the transform had to stay in the code.
- A class with a transform inside a pydantic root model gets its own refusal: `a class with a transform cannot sit inside a pydantic root model`. Before, the message asked to decorate the root model, which a second refusal then refused.
- `@transform_fields` on a `NamedTuple` of a standard-library or framework module gets a refusal that names the `NamedTuple` and `values=`. Before, the message said that the class was a `TypedDict`.
- The refusal for a `NamedTuple` with a transform inside a pydantic dump says that the dump holds it as a list of its items. Before, it said a plain dict.
- A stored record of a value class with a transform that holds no dict of fields fails the read with `the stored record holds a list, not a dict of fields`, and names 'Removing a damaged value on purpose'. Before, the read skipped the transform with no error, and LangGraph returned `None`.
- The docs no longer say that an allowlist stops the `Deserializing unregistered type` log. Only `LANGGRAPH_STRICT_MSGPACK=true` changes it. `docs/migration-gate.md` says that `check` gives this log for each value class, and that the log is not a finding.
- `docs/api.md` names `context=` and the LangGraph keywords, such as `config=`, on `EventGraph.invoke()`.
- The `rewrite` output says `last plan: 1 thread, ...`. Before, it said `last plan: plan: 1 thread, ...`. `RewriteReport.summary` holds the counts.
- `abandon()` on a thread whose history names an identity that does not revive also asks to fix the transform or the split that raised, and gives the error. Before, it asked only for a tombstone.
- `check` prints each `not verified` place once. Before, it printed a place once for each option of a union that holds it.
- The `revive` rule judges the fields at a place against each option of a union that has their tag. A tag is the value of a `Literal` field with one value, such as `kind`. Before, fields that fit any option passed. So a changed option could pass `check`, and a message could name another option. Fields whose tag no option has fail with `no option accepts the tag`, and a tag field that holds another value than its `Literal` fails too. Pydantic refuses both, so LangGraph builds such a value with no validation.
- An `unrevivable-value` finding for a shape that does not fit asks to add or fix `@transform_fields` on the live class, then to run `check`. Before, it asked to fix the class or the allowlist, then to run `baseline update`.
- An `unrevivable-value` finding says that a transform must accept `None` only when the gate sent `None`.
- The serde reaches a value class under a `NewType`, and the `revive` rule judges its place in a pydantic dump. Before, the gate did not judge the place and did not print it as `not verified`.
- An `unrevivable-value` finding for a dataclass or a `NamedTuple` says that LangGraph cannot build the class, and names the `Could not reconstruct` log. Before, it said that LangGraph drops an unknown field, which is true for a pydantic model only.
- An `unrevivable-value` finding gives one line for each cause, with the stored value that the rule sent. Before, it gave the first failure only, and it printed the recorded template with its `"|"` union key.
- A tuple with another count of items gives `<place> holds 3 items, and its annotation holds 2`. Before, the message said that the annotation does not accept a list.
- A value shape holds the options of a union in one order. So a new order of the union in the annotation does not give `baseline-stale`. A read of a baseline file puts the options in that order too.

## [0.59.0] - 2026-12-10

### Breaking

`@transform_fields` and `TransformFields` now reshape the stored fields of a value class, and the baseline records the fields of each value class. Before, a transform ran on an event only, and on any other class it did nothing with no error.

| Before | Now | Fix |
|---|---|---|
| The baseline was version 5 and recorded each value class by name | The baseline is version 6. Each `values` entry adds `live`, the stored shape of the current class, and `earlier`, each other shape that a release stored. The shape of a pydantic model includes the fields of each class that its dump holds, at each place. A read accepts versions 1 to 6. The first `check` after the upgrade reports `baseline-stale` | Run `baseline update` once, on code that moves no value class and changes no value field. Commit that baseline before you change a value field. A version 5 baseline records no value shape, so the gate cannot see a field change made in the same change |
| The gate ignored the fields of a value class | The `revive` rule sends each recorded shape through the real read path and judges the field names at each place. A dropped field, a new required field, a place that the transform of a record misses, or a value transform that is not idempotent fails `check` with `unrevivable-value`. The rule reads each payload that it sends a second time, and a change fails. A change that depends on a stored value, such as a counter, is not detected. The rule sends the value of each field whose annotation is a `Literal` with one `str`, `int` or `bool` value, so a transform can branch on a tag. It sends `None` for each other plain value, an enum member included. A place that the gate cannot judge passes, and `check` prints it as `not verified` | Add `@transform_fields` to the value class, or make its transform accept the fields of every era at each place |
| `@transform_fields` on a dataclass or a pydantic value class did nothing, and the baseline did not record it | The transform runs on read, and the baseline records its key `transform <module>:<name> via <callable>` | Run `baseline update`. If the transform was not meant to run, remove it |
| A hand-authored `TransformFields` keyed on a class that is neither an event nor a value class stored by name was accepted and did nothing | `NamespaceAwareSerde` raises `ValueError` at construction | Remove the transform, or reach the class from an event field or a channel type, or pass it in `values=` |
| `@transform_fields` on an enum, a `TypedDict` or a pydantic root model did nothing | `NamespaceAwareSerde` raises `ValueError` at construction | Remove the decorator. For a `TypedDict`, put the transform on the class that holds it |
| `@backfill` and `@split_event` on a value class, and `AddField` and `SplitEvent` keyed on a class that is not an event, did nothing | `NamespaceAwareSerde` raises `ValueError` at construction | Use `@transform_fields` |
| A value class with `@transform_fields` that the serde does not reach passed `check` | The serde warns with `UnreachableMigrationWarning`, and `check` reports `value-transform-out-of-scope` | Pass the class in `values=` |

### Added

- `@transform_fields` on a dataclass, a `NamedTuple` or a pydantic model reshapes the stored fields of the value before LangGraph builds it: in an event field, in a channel and in a field of a dataclass. The class keeps its name. The transform receives the stored fields with each stored value revived. A changed order of keys or of set members is not a change, and a changed type is one.
- A pydantic dump stores a nested class as a plain dict, so the transform of the record that holds the dump calls the transform of the nested class. `NamespaceAwareSerde` refuses a dump that holds a class with a transform when its record has none, and the message names the field path. See "Reshaping the fields of a value class" in the event migrations guide.
- `rewrite --apply` writes the new fields back, and the release rule then asks you to delete the transform. A value transform that raises during a rewrite plan refuses the thread.
- `ValueTransformOutOfScope` (`value-transform-out-of-scope`) is a new `coverage` finding.
- `NamespaceAwareSerde.value_shapes()` returns the stored shape of each value class that the serde reaches. `NamespaceAwareSerde.unverified_value_places()` returns each place that the gate cannot judge, and `GateReport.unverified` holds them.
- A value transform that raises, or returns a value that LangGraph cannot encode, fails the read with `Cannot revive the value <module>:<name>` and a link to the guide.

### Fixed

- A rewrite plan that refuses a thread because a stored identity does not revive now also names a transform or a split that raised as a cause. Before, it asked only for a tombstone.
- The error of an unreadable thread checkpoint says `could not read the checkpoint of thread 't9'`, not `thread 't9''s checkpoint`.

## [0.58.0] - 2026-12-09

### Breaking

`mermaid()` refuses a reducer or a `Derived` whose name equals the qualname of a node.

| Before | Now | Fix |
|---|---|---|
| A reducer or a `Derived` could share its name with the qualname of an event, a command or an invariant. The reducer key hid the event key in `notes` and `muted`, and `Focus(nodes=...)` refused the event as a reducer name | `mermaid()` raises `ValueError` when a reducer or a `Derived` name equals the qualname of an event, a command or an invariant of the model. The check covers the whole model, whatever the focus. The error names the clash and the declared kind | Rename the reducer or the `Derived`. A reducer rename also renames its state channel and the handler parameter that reads it, so a stored checkpoint that holds the old channel needs a migration. Renaming the event class instead is the alternative |

### Added

- `Focus(nodes=...)` selects an event, a command or an invariant node by its qualname. A
  reducer name in `nodes` raises `ValueError` that says to use `reducers=`. An inline handler
  name in `nodes` raises `ValueError` that gives the command key. `None` as a `Focus` field
  raises `TypeError`.
  The diagram draws the node, every edge into or out of it, and the node at the other end
  dimmed as context. A focus on a command draws the edges of its inline handler. The
  positional name of an inline handler (`handle_2`) changes when a handler is added, and the
  qualname does not. A wrong name raises `ValueError` with the nearest valid name.
  `nodes` is the last `Focus` field, so positional `Focus` calls of earlier releases keep
  their meaning.
- A focus on an event or a command lists its side-effect handlers in the diagram footer.
- `mermaid(focus=...)` takes a mapping of the `Focus` fields, such as a JSON object. An unknown
  field raises `TypeError`.
- With `reactor_hub_min`, a focused diagram draws every edge out of a hub when it keeps the edge
  into the hub on its own. It also draws the one edge into a hub when it keeps an edge out of the
  hub on its own. An edge is kept on its own when one end is selected or when the focus names its
  reaction. An edge that only completes a hub does not complete a second hub. So a
  focus on one target of a hub draws the edge into the hub, but not the other targets of the
  hub. A focus on a node selects a hub only through its edges.

### Changed

- A focused diagram draws the solid edges of the inline handler of a selected command as thick
  `==>` arrows, the same as the edges of a selected reaction.
- Visible change: a focused diagram no longer draws a `folds` edge or a `(raises)` edge whose two
  ends are context nodes. Before, it drew every edge between two drawn nodes. An edge that
  touches a selected node, or that a selected reaction draws, stays. The `reads` edge into a
  `Derived` or a `RunScoped` service shares the `folds` style and follows the same rule. Other
  edge kinds between two context nodes are unchanged.

### Fixed

- With `reactor_hub_min`, a focused diagram draws the edge into each hub that it draws an edge
  out of. Before, a focus on the target of a hub outside the focus drew the hub with no source,
  and Mermaid drew the hub as a plain box outside its namespace.

## [0.57.0] - 2026-11-24

### Breaking

A value class is now a stored identity. The baseline records it, and the serde refuses a reached class that LangGraph cannot revive.

| Before | Now | Fix |
|---|---|---|
| The baseline was version 4 and recorded events, handlers and migrations | The baseline is version 5 and adds a cumulative `values` list. A read accepts versions 1 to 5. The first `check` after the upgrade reports `baseline-stale` | Run `baseline update` once, on code that moves no value class. Commit that baseline before you move a value class. A version 4 baseline records no value class, so the gate cannot see a move made in the same change |
| `NamespaceAwareSerde` refused only a pydantic model in an event field that its module does not bind under `__name__` | It also refuses an enum, a dataclass or a `NamedTuple`, in an event field, inside another value, or in a reducer channel. The read of such a class returned raw data. An enum below a pydantic model that its module does not bind is not refused and not recorded. On `langgraph-checkpoint` 4.1.1 it reads as `None`, so the model cannot rebuild it | Move the class to module scope |
| The gate ignored value classes | The gate reports `uncovered-value`, `unrevivable-value` and `value-move-out-of-scope`. A strict `allowed_msgpack_modules` that omits a reached class now fails `check`. A dataclass whose constructor does not accept exactly its stored fields also fails, because LangGraph cannot rebuild it | Declare the move, add the class to the allowlist, or make the constructor accept the stored fields |
| A rewrite could remove a class name from a stored channel | A rewrite refuses to remove the name of a value that does not revive alone, for any class, even when an unrelated migration causes the write. A `datetime` subclass is not judged, because LangGraph reads it only as an ISO string. A healthy value that a model coerces can lose its class name. A stored value is damaged when its record does not revive alone and a re-encode removes its class name or changes its stored payload. The check runs before any event migration, so a migration that deletes, replaces, copies or wraps a damaged value is refused while the class or member stays deleted. A refused thread makes the `rewrite` plan exit 1, so the deploy step stops unless it passes `--accept refused`. A thread that needs no write stays `unchanged`, and the report names each damaged value. The verdict `clean` does not cover a damaged value in a channel that the rewrite does not write. A saver that stores the checkpoint in one blob, such as `SqliteSaver`, writes every channel of a thread that the rewrite writes. A thread that needs no write is not checked. It stays `unchanged`, and the report names the damaged value under `reads as raw data`. Known limit, unchanged from earlier releases: a normal run or resume of a thread stores a damaged value as `None` or as raw data | Fix the class or add its live module to the allowlist, then rerun. To remove the value, bring back the class or member for one release and transform the value away. See "Removing a damaged value on purpose" in the event migrations guide |
| A rollback needed no step for a value class | An older release cannot import the new module that a rewrite of a value move stored, so it reads the value as raw data or `None`, with no error | WARNING: run `restore` before you roll back a release that rewrote a value move |

### Added

- `@migrate_value_from` and `MoveValue` declare that a value class moved. The read relabels the old identity at any depth before LangGraph's allowlist runs. LangGraph keeps every constructor. With no move declared, the fingerprint is unchanged and a read takes the same path as before.
- `rewrite --apply` writes the new module back, also into a channel that holds a value and no event. The release rule then asks you to delete the decorator.
- `NamespaceAwareSerde(values=...)` and `topology.serde(values=...)` name a value class behind a field typed `Any` or `object`.

## [0.56.0] - 2026-11-22

### Breaking

`FoldReducer.event_type` is now typed against the event type `E`, as on `Reducer` and
`ScalarReducer`. mypy checks a class or a tuple, not the members of an `A | B` spec. A
`FoldReducer` with the default fold refuses at construction an event class that has no
`fold` method.

| Before | Now | Fix |
|---|---|---|
| `FoldReducer.event_type` accepted any event class, and 0.55.0 had no `E`. A `FoldReducer[S]` could name events that carry no `fold` method | `event_type` is `type[E] \| tuple[type[E], ...] \| types.UnionType`, and `E` defaults to `Foldable`. mypy checks a class or a tuple `event_type` against `E`, but not the members of an `A \| B` spec. Where `E` stays `Foldable`, mypy refuses a class or a tuple with an event that has no `fold` method, for example in a subclass `class Done(FoldReducer[S])` or an annotation `FoldReducer[S]`. A `FoldReducer` with no `fold=` raises `TypeError` at construction, and after `dataclasses.replace`, when a class of `event_type` has no `fold` method. This also covers the call `FoldReducer[S](...)`, where mypy 1.19 infers `E` from the arguments | Name the event type: `FoldReducer[S, A \| B](...)`, with an explicit `fold=` for events that carry no `fold` method. Or give the base class a `fold(self, state)` method that the subclasses override: construction refuses a base class without `fold`, even when every subclass has one |

### Added

- `FoldReducer` takes an optional second type argument, the event type `E`, as
  `FoldReducer[S, E]`. An explicit `fold=` can then annotate its event as the real event
  union, for example `def fold(done: list[UUID], event: A | B) -> list[UUID]`, and mypy
  accepts it. Before, `fold` had to take `Foldable` or `Any`. `E` defaults to `Foldable`.
  `S` stays the stored type that a handler annotates.

## [0.55.0] - 2026-11-21

### Breaking

A `Reducer` channel now always starts empty. A non-empty starting state is the job of a
`FoldReducer`, whose channel starts at `default_factory()` on every thread.

| Before | Now | Fix |
|---|---|---|
| `Reducer` had a `default=` field. A non-empty value was the starting state of a new thread. An empty `pre_seed` list could not clear it, and a thread stored before the reducer existed never got it | The `default=` field is removed, and a `Reducer` channel starts empty. `Reducer(..., default=...)` raises `TypeError` for an unexpected keyword argument | Remove `default=[]`. For a non-empty start, use `FoldReducer[list[T]](name=..., event_type=..., default_factory=lambda: [...], fold=lambda state, event: reducer(state, fn(event)))`, where `reducer` is the old `reducer=` (default `operator.add`). Or send the starting items as seed events. A thread stored before this release keeps the starting items that its checkpoint already holds |
| `message_reducer(default)` took a list of starting messages, for example a `SystemMessage` | The `default` parameter is removed. `message_reducer()` takes only `name=` | Send the system prompt as a seed event, for example `SystemPromptSet.from_str(...)` |

### Fixed

- A `FoldReducer` added to a graph now folds the writes of a thread that a checkpoint
  stored before the reducer existed. Releases 0.54.2 and older have this defect. The checkpoint holds no value for the new channel,
  and only the first run of a thread wrote the initial fold state. So the first write
  stored the private wrapper of the fold events as the state, each reader got that
  wrapper, and the next write raised `TypeError` in the fold. The channel now starts at
  `default_factory()`, so each write folds into it, on every path that writes: a run, a
  handler, a resume. A `Derived` that reads the channel now gets the folded state too. A
  `ScalarReducer` did not have this defect. Until the first write on such a thread, each
  load calls `default_factory()`, so it must return an equal new value on each call.
- A thread that this defect already damaged heals on load. Its checkpoint stores the
  private wrapper as the fold state. The load now folds that wrapper into
  `default_factory()`, and the next write folds into the result.
- A `FoldReducer` that `pre_seed` sets to `[]` or `None` keeps that state on the first run,
  and the first run folds into it. Before, the first run replaced it with
  `default_factory()`.

## [0.54.2] - 2026-11-19

### Fixed

- **A type checker accepts a seed factory that takes only the run input.** `AGUIAdapter` types
  `seed_factory` as `SeedFactory | InputSeedFactory`. The new `InputSeedFactory` protocol takes
  only `input_data`, so a bound method `def seed(self, input_data, /)` needs no unused
  `checkpoint_state` parameter. The adapter already called such a factory with the input only.

## [0.54.1] - 2026-11-18

### Fixed

- **`AGUIAdapter.stream()` drops an answer to a thread that is not paused, and ends with
  `RUN_FINISHED`.** In 0.54.0, such a run with client state ended with `RUN_ERROR` code
  `raw_interrupt_takes_no_client_state`, which named the wrong cause. A double submit, two
  views that answer one question, and a thread that `abandon()` closed reach this case. A
  thread is paused while its checkpoint has a scheduled node or an open interrupt, as for
  `astream_resume()`. The rule is the same for a resume list and for the `resume_factory`:
  - The adapter drops the answer with a `WARNING` that names the thread.
  - The adapter does not call the `seed_factory`.
  - The client state applies as on a fresh run. Without client state, the adapter replays
    the checkpoint.
  - The adapter does not call `astream_resume()` for such a run, so `on_unresumable` does
    not apply to it.

  A thread with a scheduled node but no open interrupt still resumes. With client state,
  that run now ends with `RUN_ERROR` code `pending_run_takes_no_client_state`. The
  `raw_interrupt_takes_no_client_state` refusal stays for an open interrupt that a raw
  `langgraph.types.interrupt()` raised. See [Run outcomes](docs/agui.md#run-outcomes). See
  #256.
- `astream_resume()` and `stream_resume()` with `seeds=` that answer no open interrupt raise
  a `ValueError` that names this cause. Before, the error named a raw
  `langgraph.types.interrupt()` call. `EventGraph.seed_target()` raises the same error. See
  #256.

## [0.54.0] - 2026-11-18

### Added

- `resume()`, `aresume()`, `stream_resume()` and `astream_resume()` accept a mapping of
  LangGraph interrupt ids to answers. One resume then answers parallel interrupts. An open
  interrupt that the mapping does not name stays open. A key that names no open interrupt
  raises `ValueError` before the graph runs. See
  [Answers by interrupt id](docs/control-flow.md#answers-by-interrupt-id). See #237.
- `Dismissed(interrupted=...)` answers a question that a person dismissed without an
  answer. It is dispatched, so `@on(Dismissed, interrupted=X)` reacts to one question.
  Unlike `abandon()`, the thread goes on. WARNING: a release older than this one cannot
  read a stored `Dismissed`. Before a rollback, check that no thread stores one. See #237.
- `langgraph_events.agui.AGUIAnswerable`, the `agui_answer(payload)` protocol of an
  `Interrupted` subclass that reads its AG-UI 1.0 answer. See #237.

### Changed

- **BREAKING: `AGUIAdapter` ends a paused run with the AG-UI 1.0 interrupt outcome.** Before,
  `RUN_FINISHED` had no outcome, and an AG-UI 1.0 client read the run as a success. Now
  `RUN_FINISHED` carries `RunFinishedInterruptOutcome`, with one `Interrupt` for each open
  interrupt. This applies to `stream()`, to its replay of a paused thread, and to `connect()`.
  `snapshot()` keeps no outcome. A `FrontendToolCallRequested` is not in the outcome. The
  `interrupted` custom event stays on the wire. Migration: a client that reads `outcome` must
  accept the interrupt outcome. A client that treats any `outcome` as the cancelled outcome
  must check `outcome.type`. See [Run outcomes](docs/agui.md#run-outcomes). See #237.
- **BREAKING: a resume turn of `AGUIAdapter.stream()` whose `stop_on=` is already set ends
  with `RUN_FINISHED` and `RunFinishedCancelledOutcome`.** Before, it ended with `RUN_ERROR`.
  It still runs no handler, and the thread keeps its question. Migration: a client that
  waits for `RUN_ERROR` on this case must read the cancelled outcome. See #237.
- **BREAKING: a stop before a resume applies its answers raises `ResumeStoppedError`.**
  `aresume()` and `astream_resume()` raise it when `stop_on=` is set at the call, where they
  raised `ValueError` before. They also raise it when the signal is set during the replay of
  a paused handler. Before, that stop lost the question and the answer, and the run stored
  `CancelledOnSignal`. Now the replay step fails, so LangGraph commits no checkpoint, and each
  cut question stays open with the same interrupt id. A replay that ended before the stop
  keeps its answer. A stopped resume stores no seed, so a stopped AG-UI turn stores no client
  state. The `HandlerCutOnSignal` records stay, because they state a fact of the paused round.
  `AGUIAdapter.stream()` ends both cases with `RUN_FINISHED` and the cancelled outcome.
  Migration: catch `ResumeStoppedError` in place of `ValueError`, and resume again to answer
  the question. See [Stop on a signal](docs/control-flow.md#stop-on-a-signal-cancelledonsignal).
  See #237.
- **BREAKING: `AGUIAdapter.stream()` answers a non-empty `RunAgentInput.resume` list itself,
  and does not call the `resume_factory` for it.** A `resolved` entry gives the
  `agui_answer(payload)` of its interrupt. A `cancelled` entry gives `Dismissed`. An entry
  that names no open interrupt is dropped with a `WARNING`. An open interrupt that no entry
  names stays open, and the run ends with the interrupt outcome. Two entries for one
  interrupt end with `RUN_ERROR` code `duplicate_resume_entry`. An entry that its interrupt
  cannot take ends with `RUN_ERROR` code `unanswerable_interrupt`. Migration: implement
  `agui_answer()` on each `Interrupted` subclass that an AG-UI 1.0 client answers. A
  `resume_factory` that read `RunAgentInput.resume` must move that code to `agui_answer()`.
  Beside a list, the `resume_factory` still runs. Its event answers the one open
  `FrontendToolCallRequested`, as the tool message of the input does in AG-UI 1.0. The
  `forwarded_props.command.resume` path and `extract_resume_input()` stay as they were,
  for the clients that send it. See [Resume list](docs/agui.md#resume-list). See #237.
- **BREAKING: the `seeds=` of `astream_resume()` and `stream_resume()` ride in the answer.**
  The paused handler stores them, before the answer, when it applies the answer. Before, the
  AG-UI adapter wrote `FrontendStateMutated` with `apre_seed()` first. That write made a new
  checkpoint, so the open interrupts got new ids, and a resume by id failed. Now:
  - A seed reaches its handlers: an `@on(FrontendStateMutated)` handler fires once on an
    AG-UI resume, where it did not fire before.
  - The client state reaches the handlers when the paused handler finishes. A handler that
    pauses again in the resume stores the client state of each resume when it finishes. The
    re-run of the paused handler does not see it.
  - A stopped resume stores no seed.
  - A resume with seeds for a handler whose code names `langgraph.types.interrupt` raises
    `ValueError`. A call in a helper function of the handler is not seen. `AGUIAdapter.stream()` refuses it with `RUN_ERROR` code
    `raw_interrupt_takes_no_client_state`, and the thread keeps its questions.

  Migration: a handler that must not run on a resume checks `Resumed` in the log. A handler
  that reads client state while it re-runs must read it in the answer handlers. A handler
  that pauses with `interrupt()` in its body and gets client state must return the
  `Interrupted` instead.

  WARNING: a checkpoint can now store the internal type `SeededAnswer`, in the answer of a
  resume with client state that leaves the thread paused. That happens when the handler
  pauses a second time, and when a resume by id answers the seeded question while another
  question stays open. A release older than this one cannot read it. Before a rollback,
  resume or abandon each thread that is paused after a resume with client state. See #237.
- **BREAKING: `InterruptFrame` has a second field, `interrupt_id`.** It holds the LangGraph id
  of the interrupt. Migration: code that unpacks the frame as `(value,)` must unpack
  `(value, interrupt_id)` or read `frame.value`. See #237.

## [0.53.0] - 2026-11-18

### Added

- **`stop_on=` ends a run at once.** `ainvoke()`, `aresume()`, `astream_events()`,
  `astream_resume()` and `AGUIAdapter.stream()` accept it. The run stores `CancelledOnSignal`.
  When a sibling handler interrupts in the same round, the resume stores `HandlerCutOnSignal`
  for each cut handler. `AGUIAdapter.stream()` ends a stopped run on `RUN_FINISHED` with
  `RunFinishedCancelledOutcome`. A resume raises `ValueError` when its `stop_on=` is already
  set. See [Stop on a signal](docs/control-flow.md#stop-on-a-signal-cancelledonsignal).

## [0.52.0] - 2026-11-17

### Changed

- **BREAKING: the library requires Python 3.14 or later.** Python 3.11, 3.12 and 3.13
  are no longer supported. CI tests on Python 3.14 only. See #251.
- The public `CauseValue` is now a `type` alias, a `typing.TypeAliasType`. Before, its value
  was a string. Read its members through `CauseValue.__value__`. See #251.

### Fixed

- A handler, a `RunScoped` factory or an event class in a module without
  `from __future__ import annotations` now gets the same result per annotation as one with
  it. Python 3.14 evaluates such annotations lazily. A read of `__annotations__` or of
  `inspect.signature` then raised `NameError` on one undefined name. The error report per
  parameter of #183 and the check of event fields for nested pydantic models now read each
  annotation on its own. An inline `Command.handle` whose annotation names its enclosing
  `Namespace` no longer raises `NameError` at class creation. The check of that `handle` no
  longer evaluates its annotations, so a module reload does not keep the previous class in
  them. A `RunScoped` factory wrapped
  in `functools.cache` keeps its return annotation. See #251.
- The graph build no longer emits a `DeprecationWarning` for
  `asyncio.iscoroutinefunction` on Python 3.14. The library calls
  `inspect.iscoroutinefunction` instead.

## [0.51.1] - 2026-11-17

### Changed

- **BREAKING: a rollback to 0.51.0 or older reads a pending `FoldReducer` write of this
  release as `None`.** The older serde does not know the new ext code. The fold then
  replaces its state with `None`, with no error. No encoding can fix the older reader.
  Before a rollback, resume or abandon each thread paused with a pending `FoldReducer`
  write. See [Rolling back to an older release](https://cadance-io.github.io/langgraph-events/event-migrations/#rolling-back-to-an-older-release).

### Fixed

- A `FoldReducer` write that a checkpoint stores as a pending write now revives a nested
  event. A pending write is the write of a task that completed in a superstep where a
  sibling task interrupted or failed. `NamespaceAwareSerde` encoded the wrapper of the fold
  events through the LangGraph dataclass path, which stores each event by `__name__`. An
  event nested in a `Namespace` then revived as `None` or a `dict`, and the fold raised
  `AttributeError` on resume. The serde now stores the wrapper under its own ext code, and
  revives each event by qualname, with the migrations of the serde. A `Reducer` list and a
  `ScalarReducer` value did not have this defect.
- A pending `FoldReducer` write that 0.51.0 or older stored now revives as a fold write in
  the LangGraph strict msgpack mode too. Before, the strict mode revived it as a `dict`, and
  the fold took that `dict` as its state, with no error. A module-level event in it revives
  when the LangGraph allowlist allows its class. A nested event in it still does not
  revive, because the old bytes hold only `__name__`. It revives as `None`, or as a `dict`
  in the strict mode, so the fold fails on resume as before. Abandon such a thread.

## [0.51.0] - 2026-11-17

### Breaking

A handler parameter, a `RunScoped` factory parameter and a `Derived` parameter now bind by
one rule. Each parameter must have an annotation that resolves. A default is the value when
the input is unset. A parameter that matches nothing raises `TypeError`. Each source
declares its type, and the annotation must name that type exactly, after the normalization
rule table of [Declared types](https://cadance-io.github.io/langgraph-events/concepts/#declared-types).
Each row is one change that can refuse a graph that built on 0.50, or change a value. Each
error message names the fix of its row.

| Before | Now | Fix |
|---|---|---|
| A handler parameter could have no annotation, for example a name-keyed service `def h(event, mailer)` | A handler, factory or `Derived` parameter with no annotation raises `TypeError` that names the function and the parameter. The event parameter, a field-matcher parameter and a `*args` or `**kwargs` catcher need none | Annotate the parameter with the type of its input |
| A handler annotation that did not resolve emitted a `UserWarning`, and the parameter bound by its name | An annotation that does not resolve raises `TypeError`, on a handler, a factory or a `Derived`, the event parameter included. The message names the usual `TYPE_CHECKING` cause | Import the type at run time, for example with `# noqa: TC002` |
| `Unannotated` and `UnresolvedAnnotation` were public, and `ServiceRequirement.annotation` could hold one | Both are removed. `ServiceRequirement.annotation` is always the resolved annotation | Read the annotation directly |
| A `Reducer`, `ScalarReducer` or `FoldReducer` declared no type | A reducer without a type argument raises `TypeError` at graph construction, also when no handler reads it. The message names the reducer and the subscription | Subscript it at the call: `Reducer[E, T](...)`, `ScalarReducer[E, T](...)`, `FoldReducer[S](...)` |
| An annotated assignment such as `r: ScalarReducer[E, T] = ScalarReducer(...)` was enough | The running program cannot read that annotation, so the reducer declares no type and raises `TypeError` | Subscript the call itself |
| A reducer type argument could be any object | A string, a forward reference or a type variable as the type argument raises `TypeError` | Subscript it with a class: `ScalarReducer[E, str](...)`, not `ScalarReducer[E, "str"](...)` |
| A reducer `fn` return annotation was not compared with the stored type | A `fn` return annotation that is not `T` (`list[T]` for a `Reducer`), with or without `SkipType`, raises `TypeError`. So does a return annotation that does not resolve | Make the two the same type, importable at run time |
| A `Reducer.fn` could be annotated to return `SkipType` | It raises `TypeError`, because a `Reducer` does not support `SKIP` | Return an empty list for no contribution, and remove `SkipType` |
| A `Reducer` with a custom merge could store another item type than `fn` returns | The stored type is `list[T]`, and `fn` returns `list[T]` | Use a `FoldReducer` or a `BaseReducer` subclass for a merge that changes the item type |
| A bespoke `BaseReducer` subclass declared no stored type | `BaseReducer.stored_type()` is abstract. A subclass without it cannot be built | Implement `stored_type()` and return the type that `read` gives |
| A handler parameter that named a stored reducer or a `Derived` was not checked against its annotation | Graph construction raises `TypeError` when the annotation does not name the declared type of the source. The message names the declared type | Change the annotation to the type that the message names |
| A reader could be annotated `Any` or `object` | `Any` names only an `Any` source, and `object` names only an `object` source | Annotate the declared type |
| A reader could name a base class, a subclass, an abstract container such as `Sequence[int]` for a `list[int]` source, or `float` for an `int` source | Only the declared type fits. A reader can leave `None` out of the type of a reducer or a `Derived`, and nothing else | Name the declared type, or add an adapter: a `RunScoped` factory or a `Derived` that returns the view |
| A `Derived` could use a lambda, or a `def` without a return annotation | Graph construction raises `TypeError` for a `Derived` without a return annotation, with one that does not resolve, or with one that names no class, such as a type variable. It raises also when nothing reads the `Derived` | Use a `def` with a return annotation that names a class, importable at run time |
| `services=[...]` matched each handler parameter to a service by its annotation | The type-keyed sequence form is removed. A list raises `TypeError` | Pass an object whose class declares one typed field per service, such as a dataclass instance |
| `services={...}` matched each handler parameter to a service by its name | The dict form is removed. A dict or a `NamedTuple` raises `TypeError`, and so does an `InitVar` field | Pass an object whose class declares one typed field per service, such as a dataclass. A factory field is typed `RunScoped[T]` |
| A service matched any annotation that its value satisfied | A reader names the field type of the service exactly. A service is never unset, so a reader cannot add `None` either | Name the field type, or add an adapter |
| A `RunScoped` factory could return a subclass of the annotation, `Any` or a type variable | The return annotation of the factory must be the `T` of its `RunScoped[T]` field | Make the factory return `T`, or change the field type |
| A handler parameter with a default, that read an unset reducer with a non-`None` annotation, raised `ReducerNotSetError` | The parameter receives its default | None. Remove the default to keep the error |
| A `Derived` parameter was not checked against its input | A `Derived` parameter annotation that does not name the declared type of its input raises `TypeError` | Change the annotation to the type that the message names |
| A `Derived` parameter got `None` for an unset input, whatever its annotation or default | A default is the value for `None`. A `None` input under an annotation that rejects `None`, with no default, raises `ReducerNotSetError` that names the `Derived`, also in a stream frame and an AG-UI snapshot | Annotate the parameter with `\| None`, or give it a default |
| A `Derived` parameter annotated `RunnableConfig`, the context schema, `BaseStore` or `Reflection` bound by its name | It raises `TypeError`, because a stream frame and a reflection have no run | Read the value in a handler or a `RunScoped` factory |
| The first factory parameter was the run config, by position, with any annotation or none, for example `def f(config)`, `config: dict` or `config: RunnableConfig \| None` | A parameter binds by its annotation, then by its name. A parameter named `config` that is not annotated exactly `RunnableConfig` matches nothing and raises `TypeError` | Annotate the parameter exactly `RunnableConfig`, and import `RunnableConfig` at run time |
| A second factory parameter annotated with the `context_schema` type got the run context. It had to be positional and required | A parameter annotated with the schema type gets the run context at any position, keyword-only included | None for a factory that declares `(config: RunnableConfig, context: Schema)` |
| An optional factory parameter was not passed, for example `def f(config, retries=3)` | A parameter with a default that matches nothing raises `TypeError` | Bind a constant in a closure or a `functools.partial` |
| A factory with a signature that Python cannot read, for example `RunScoped(dict)`, got the config | `TypeError` | Pass a function whose signature Python can read |
| A factory parameter after the config was refused | A factory parameter binds to a framework input, a stored reducer, a `Derived` or a service. A parameter that matches nothing raises `TypeError` | Rename the parameter, or register the input |
| A factory parameter annotation was not checked | A factory parameter annotation that does not name the declared type of its source raises `TypeError` | Change the annotation to the type that the message names |
| A reducer or a `Derived` won over a service of the same name, with no message | A service with the name of a reducer or a `Derived` raises `TypeError`, for handlers and factories alike | Rename the service or the reducer |
| A `ScalarReducer.fn` annotated to return only `SkipType` built, and never set a value | It raises `TypeError` at graph construction that names the reducer | Return the value type too, for example `-> str \| SkipType`, or remove the reducer |
| `beartype` was a dependency | It is removed. The exact match needs no subtype check | None |
| Factories could not read each other | Factories that read each other in a cycle raise `TypeError` that names the cycle | Remove one read from the cycle |

### Added

- **A `RunScoped` factory can read reducers, `Derived` values, the log and other services.**
  Each parameter binds by the rule of a handler parameter: an exact annotation of
  `RunnableConfig`, the `context_schema` type, `BaseStore`, `EventLog` or `Reflection`,
  then a stored reducer, a `Derived` or a service by name. A factory runs only for a
  handler or a factory that declares it, once per node call, before the invariants of the
  handler. One result serves every event of that call, every retry attempt and every
  factory that reads it. A non-`None` annotation on an unset reducer, with no default,
  raises `ReducerNotSetError` that names the factory. `EventGraph.namespaces()` lists each
  `RunScoped` service with its typed inputs in the text, JSON and mermaid views, and
  `NamespaceModel.run_scoped` holds them. See
  [Run-scoped services](https://cadance-io.github.io/langgraph-events/concepts/#run-scoped-services).
- **Declared types.** `Reducer[E, T]`, `ScalarReducer[E, T]` and `FoldReducer[S]` declare
  the event type and the stored type. mypy checks `fn` against them, a lambda too. A
  `Derived` declares its return annotation, and a field of the `services=` object declares
  its field type. A class gives itself as its return type, for a `Derived`, a `RunScoped`
  factory or a reducer function alike. `message_reducer()` is typed
  `Reducer[MessageEvent, BaseMessage]`. See
  [Declared types](https://cadance-io.github.io/langgraph-events/concepts/#declared-types).
- **An injected `Reflection` reads the namespace model of the graph.** It lists each
  `RunScoped` service, as `graph.reflect(log)` does.
- **`SkipType`, the public type of `SKIP`.** Annotate a `ScalarReducer.fn` that can return
  `SKIP` as `-> float | SkipType`. The value type of the reducer leaves it out.
- **A handler can declare two parameters of one framework type.** Each parameter annotated
  `EventLog`, for example, receives the log. Before, the second one raised `TypeError`.
- **A `Derived` can read the `EventLog` and other `Derived` values.** A parameter of `fn`
  annotated with `EventLog` receives the `EventLog` of the state, as on a handler. The
  parameter name does not matter, and the name `log` has no special meaning. A lambda cannot
  annotate a parameter, so a `Derived` that reads the log must be a `def`, a
  `functools.partial` of one, or a callable object. A parameter that
  names another `Derived` receives its computed value. A handler parameter, a `StreamFrame`,
  the AG-UI `STATE_SNAPSHOT` and `reflect(log).state()` give the same value.
  `changed_reducers` names a `Derived` that reads the log on each event. Before, an input
  that named another `Derived` raised `TypeError`. Now graph construction raises `TypeError`
  only for a cycle among `Derived` values, and the message names the cycle. See
  [`Derived`](https://cadance-io.github.io/langgraph-events/reducers/#derived).
- **One state read computes each `Derived` once.** A handler injection, a stream frame, an
  AG-UI snapshot and `reflect(log).state()` are each one state read. So a `Derived` that
  several values read runs once in that read. Nothing is kept across reads.
- **`Derived.reads_log`, `NamespaceModel.Derived.reads_log`, and `"reads_log"` in
  `json()`.** Each is `True` when a parameter of `fn` is annotated with `EventLog`. The text view lists `log` as an input, and the
  mermaid hexagon has the label `reads: log`. `inputs` can now hold the name of another
  `Derived`. `inputs` never holds the log parameter.

### Changed

- **The text view shows `(reads no input)` for a `Derived` with no parameter.** Before, it
  showed `(reads no reducer)`.
- **A seed frame of a per-event stream shows the state up to its own seed.** This applies to
  `AGUIAdapter`, and to `astream_events()` with `include_llm_tokens=True` or
  `include_custom_events=True`, on a first run with two or more seeds. Before, each seed
  frame showed the state after all the seeds. Now the first run merges each seed as a later
  run on a checkpointed thread does, through the merge function of each reducer.

## [0.50.0] - 2026-11-16

### Added

- **`MigrationTarget(drop=...)` names the event classes whose stored instances `rewrite`
  drops.** Each plan and each pass of `rewrite` passes them as `drop=` to `plan_rewrite()`
  and `rewrite_store()`. A plan reports a stored instance as a rewrite, and an `--apply` pass
  drops it. So a deploy can drop a tombstone inside the guarded `rewrite` step, before the
  next release deletes the tombstone. The deploy commands do not change. Each class in
  `drop` must be in `retired=` of the graph. A class that `retired=` does not list, a live
  class included, raises `TargetError`, so `check` exits 2. A class that the serde of the
  graph does not revive raises `TargetError` too. The error names the class as
  `module:qualname`. A value that is not an `Event` class raises `TargetError`, and
  the error shows that value. `--expect` checks the migrations only, because `drop` is not part of
  the fingerprint. `check` and code review gate `drop`. The default `drop=()` drops
  nothing. See [Dropping retired events](https://cadance-io.github.io/langgraph-events/migration-gate/#dropping-retired-events).
- **A plan and an apply pass name what they drop.** `rewrite` prints
  `t1: needs a rewrite, drops 2 events of module:qualname` for a plan, and
  `t1: dropped 2 events of module:qualname` under each pass line. `str(RewriteReport)`
  prints the same line for each thread that `drop=` removes events from.
  `ThreadRewrite.dropped_label` gives the text.

### Changed

- **A run stores each checkpoint before the next step runs.** A graph with a checkpointer
  now runs with the LangGraph durability `"sync"` by default, a run of `graph.compiled`
  included. Under the old default `"async"`, a crash could lose the events that explain a
  side effect that a handler already committed. The cost: each step waits until its
  checkpoint is stored. To opt out, pass `durability="async"` or `durability="exit"` on the
  run call, as the [API reference](https://cadance-io.github.io/langgraph-events/api/#graph-execution)
  shows.
- **`ThreadRewrite.dropped` counts distinct stored events.** Before, it counted entries in
  `events` and in `_pending`. So an event in both channels counted twice. Each `_pending`
  entry is also in `events`, so the count now reads `events` only.

### Removed

- **An `EventGraph` runs only at the root of a thread.** A nested run now raises
  `NotImplementedError`. A nested run is the compiled graph used as a subgraph node, or a
  run started from a handler or a node of another running graph. A root run with a
  non-empty `checkpoint_ns` raises too. To start a second event stream, start it outside the
  run context, for example through a task queue or a fresh `contextvars.Context`. See
  [Supported scope](https://cadance-io.github.io/langgraph-events/concepts/#supported-scope).
- **The rewrite tools read the root checkpoint namespace only.** `plan_rewrite()`,
  `rewrite_store()` and their async twins lose `checkpoint_ns=`. `ThreadKey` is removed, and
  `ThreadRewrite` loses `checkpoint_ns` and `location`. `MigrationTarget(threads=...)` now
  returns thread ids, and `MigrationTarget.thread_keys()` is now `thread_ids()`.
  `list_thread_keys` is now `list_thread_ids`. The `rewrite` and `backup` commands read and
  copy only root checkpoints. `rewrite` on a store with no thread now runs the checks of
  `plan_rewrite()`, so `legacy_write=True` raises the same `ValueError` as with threads.
- **WARNING: `rewrite` no longer reads a subgraph checkpoint.** A store can hold one from a
  nested run of an earlier release. After the upgrade, that checkpoint keeps its old bytes,
  and its run cannot resume, because a nested run raises. Before you upgrade, let each
  paused nested run finish. Delete a thread that nobody needs with `delete_thread()`.

## [0.49.0] - 2026-11-10

### Breaking

- **A reducer in `reducers=[...]` must have a name.** An empty name raises `ValueError` at
  graph construction. Before, the graph registered a channel named `""`, which no handler
  parameter can read. Pass `name=`, or declare the reducer on a `Namespace`.
- **`BaseReducer` has two new public attributes, `read` and `sources`.** `read(state)` gives
  the value of the channel in a state, or `empty` when the channel is unset. `sources` is
  `(self,)`. A subclass that defines its own `read` or `sources` attribute must rename it.

### Added

- **`Derived` gives a handler a value that a pure function computes from stored reducers.**
  The parameter names of `fn` name the input reducers. A handler receives the value by
  parameter name, as of node start, like a reducer value. The value is never written to the
  checkpoint, so it cannot drift from its inputs and needs no backfill. A `Derived` is not a
  stored reducer. Pass it in `reducers=[...]`, or declare it on a `Namespace`.
  `Derived[T]` is generic over the return type of `fn`, frozen and hashable. One `Derived`
  can serve several graphs. See
  [`Derived`](https://cadance-io.github.io/langgraph-events/reducers/#derived).
  - `include_reducers=` of `stream_events()`, `stream_resume()` and `AGUIAdapter` accept its
    name, so a client can get the value in `StreamFrame.reducers` and in the
    `STATE_SNAPSHOT`. `AGUIAdapter` drops a `Derived` key from the inbound client state.
  - `reflect(log).state()` includes it. `pre_seed()` and `apre_seed()` refuse its name.
  - `namespaces().text()`, `.mermaid()` and `.json()` show each `Derived` with its inputs.
    `NamespaceModel.derived` holds them. The JSON `schema_version` stays `"3"`, because the
    `derived` key is an addition.
  - Graph construction raises `TypeError` for an input that is not a stored reducer, for a
    function whose parameters it cannot read, and for a reducer and a `Derived` of one name.
    The name clash raises from `reducers=[...]` and from a namespace declaration.
- `topology.injectable_names` lists every name a handler parameter can read: each stored
  reducer and each `Derived`. `topology.reducer_names` and `topology.reducers` stay the stored
  reducers only. `topology.derived` maps each `Derived` by its name.
- `topology.select_reducers(include_reducers)` gives the values that a stream shows. Its
  `values(state)` reads each one from a state, with an empty default for an unset channel.
  `resolve_reducer_names()` keeps its name and gives the same names.

### Changed

- **`AGUIAdapter.connect()` and `snapshot()` show the empty defaults on a thread with no
  checkpoint.** The `STATE_SNAPSHOT` holds each selected reducer with its empty default,
  and each `Derived` computed from those defaults. Before, it was `{}`. A handler and a
  stream frame already read the same defaults. The `MESSAGES_SNAPSHOT` does not change.
- The reserved-name `ValueError` says `Derived name(s)` for a `Derived`, and lists the names
  in sorted order.

## [0.48.0] - 2026-11-08

### Breaking

- **An empty `RunAgentInput.thread_id` raises `ValueError`.** `stream()`, `connect()` and
  `snapshot()` raise it when they are called. Before, the adapter made up a random thread id,
  so the run went to a thread that no later request could name. Send the id of the thread. An
  empty `run_id` still gets a new id.

## [0.47.2] - 2026-11-08

### Added

- **`AGUIAdapter.snapshot()` replays the state of a thread without its pending interrupts.**
  It emits `RunStarted`, `StateSnapshot`, `MessagesSnapshot` and `RunFinished`, the events of
  `connect()` without the interrupt events. It takes the same `config=` as `connect()`. Use it
  when a live run holds the thread: replay the state, then forward the stream of that run. The
  live run raises its own interrupts. Before, a client that called `connect()` there got each
  interrupt two times, or removed the interrupt events itself.

## [0.47.1] - 2026-11-07

### Added

- **`EventTopology(retired=...)` keeps a retired event class in the serde.** A retired event
  is one that no handler returns any more, but that a stored thread can still hold. Before,
  `topology.serde()` read only the classes that the handlers subscribe to or return. A client
  kept a second list of such classes and built its own `NamespaceAwareSerde`. Now pass them in
  `retired=`, and `topology.serde()` reads them. `EventTopology.from_namespaces()`,
  `EventGraph(...)` and `EventGraph.from_namespaces()` take `retired=` too, so the serde that
  `from_namespaces(..., checkpointer=...)` wires reads them. `topology.retired_events` returns
  them. The migration gate records each one as a live class in `events`. An entry that is not
  an `Event` subclass, or that is abstract, raises `TypeError`. An entry that a handler returns
  raises `ValueError`.
- **`MigrationTarget` sets the serde of the topology on an `EventStore` target.** When the
  factory returns an `EventStore` whose checkpointer holds the default serde of LangGraph,
  `MigrationTarget.build()` sets `topology.serde()` on that checkpointer. Before, the factory had
  to set it by hand. A serde that is not the default stays. A graph target does not change.

## [0.47.0] - 2026-11-06

### Breaking

- **The store methods move from `EventGraph` to `EventGraph.event_store`.** `EventGraph` no
  longer subclasses `EventStore`. It holds one, so the store methods are not declared twice.
  No forward stays on `EventGraph`, so an old call raises `AttributeError`. Migrate each call:

  | Removed from `EventGraph` | New path |
  |---|---|
  | `graph.threads_paused_on(...)` | `graph.event_store.threads_paused_on(...)` |
  | `graph.athreads_paused_on(...)` | `graph.event_store.athreads_paused_on(...)` |
  | `graph.abandon(...)` | `graph.event_store.abandon(...)` |
  | `graph.aabandon(...)` | `graph.event_store.aabandon(...)` |
  | `graph.unrevivable_threads(...)` | `graph.event_store.unrevivable_threads(...)` |
  | `graph.aunrevivable_threads(...)` | `graph.event_store.aunrevivable_threads(...)` |
  | `graph.plan_rewrite(...)` | `graph.event_store.plan_rewrite(...)` |
  | `graph.aplan_rewrite(...)` | `graph.event_store.aplan_rewrite(...)` |
  | `graph.rewrite_store(...)` | `graph.event_store.rewrite_store(...)` |
  | `graph.arewrite_store(...)` | `graph.event_store.arewrite_store(...)` |

  A client that has no services can use `EventStore(topology, saver)` for each of them. On a
  graph with no checkpointer, `graph.event_store` raises `ValueError`. `graph.event_store` is
  `EventStore(graph.topology, checkpointer)`. A settle runs no handler, so its checkpoints are
  the same as before. The `store=` keyword of `EventGraph(...)` is still the LangGraph
  `BaseStore`.
- **`from_namespaces(..., checkpointer=...)` no longer replaces a serde that you chose.**
  Before, it replaced every serde that was not a `NamespaceAwareSerde`. It dropped an
  `EncryptedSerializer` and the settings of a configured `JsonPlusSerializer`, for example
  `pickle_fallback=True`, with no error. Now it replaces only LangGraph's default
  `JsonPlusSerializer` with its default settings, and it keeps a `NamespaceAwareSerde`. Any
  other serde raises `TypeError` and stays on the checkpointer. This is a behaviour change: a
  graph that built before can now raise. Migrate with
  `EventGraph.of(EventTopology.from_namespaces(...), checkpointer=saver)`, and set
  `saver.serde = topology.serde()`, or wrap it, for example
  `EncryptedSerializer(cipher, serde=topology.serde())`.
- **The unclaimed-parameter `TypeError` has new text.** It names the annotation of each
  missing parameter, the types or name keys that `services=` holds, and the call that received
  `services=`: `EventGraph(services=)` or `EventGraph.of(..., services=)`. A test that matches
  the old text must change.

### Added

- **`EventGraph(context_schema=...)` exposes LangGraph's typed run context.** Pass the
  context with `context=` on each run call. `EventTopology(context_schema=...)` holds the
  schema, and `EventGraph.of(topology, ...)` reads it. A handler parameter annotated with
  exactly the schema type receives the context, so it is not a service requirement. A
  `RunScoped` factory whose second parameter is annotated with the schema type receives
  `(config, context)`. The build refuses another second parameter on a graph with a schema,
  and a type-keyed service that is an instance of the schema. The context is not
  checkpointed. When the schema is set, a run or a resume without `context=`, or with a
  context of another type, raises `TypeError`. `topology.require_context(context)` runs the
  same check. See [Run context](docs/concepts.md#run-context).
- **A run call refuses an unknown keyword.** `invoke()`, `resume()`, the stream methods and
  their async twins take `context=` as a keyword. A keyword that LangGraph's `Pregel.stream`
  does not take raises `TypeError`, so a typo such as `contxt=` no longer passes silently.
  This is a behaviour change: a call that passed such a keyword before now raises. The
  refused keywords include each deprecated keyword that LangGraph's run still accepts
  through `**kwargs`, for example `checkpoint_during=`. Use `durability=` in its place.
- **`AGUIAdapter.stream()` takes `context=`.** The adapter passes it to the run on a
  start and on a resume. See [Run config](docs/agui.md#run-config).
- **`assert_resume_recovers()` takes `context=`.** It passes the context to both runs.
- **`EventTopology`, `EventGraph.of()` and `EventStore` split a graph from its services.**
  Before, every client of a graph had to supply every service value, also a client that
  never runs a handler. Examples are a graph renderer, the migration gate, a store rewrite
  and an abandon script. `EventTopology(handlers, reducers=...)` runs every construction
  check that needs no service. `topology.reducers` maps each reducer name to its reducer.
  `topology.requirements` lists each parameter that only a
  service can fill, as `ServiceRequirement(node, qualname, param, annotation)`. `node` is the
  graph-node name of the handler. `qualname` is the module and qualified name of the handler
  function. `annotation` is `Unannotated()` or `UnresolvedAnnotation(reason)` when no
  annotation resolved. `EventGraph.of(topology, services=..., ...)` binds the services and
  raises the same `TypeError` as `EventGraph(...)` for a missing one. `EventStore(topology,
  checkpointer)` finds, abandons, plans and rewrites stored threads with no services.
  `MigrationTarget(graph=...)` accepts a factory that returns an `EventStore`.
  `topology.serde()` builds the `NamespaceAwareSerde` of a topology, the same serde that
  `from_namespaces(..., checkpointer=...)` wires. A rewrite through `EventStore` needs
  `checkpointer.serde = topology.serde()`, and the `ValueError` of a rewrite names that line. `EventTopology.from_namespaces(*namespaces,
  handlers=...)` collects the handlers of `EventGraph.from_namespaces()`, so a store-only
  client does not list every handler. `topology.resolve_reducer_names(include_reducers)` is
  public, so an adapter does not read a private method. `EventGraph(...)` keeps its signature,
  and it is the shortcut for `EventGraph.of(EventTopology(...), ...)`. See *Topology, graph and
  store* in `docs/concepts.md`.

### Changed

- **A construction error names a handler in one format.** The format is
  `Handler '<module>.<qualname>' (node '<node name>')`, for example
  `Handler 'app.orders.Order.Place.handle' (node 'Order.Place')`. Before, each error used
  another name: the function name, the node name, the command name or the name before the
  dedup suffix. The node name of a renamed duplicate now shows its suffix, for example
  `handle_2`. The format applies to the service errors, the return-type errors, the node-name
  and `previously=` errors, the `raises=`, `retry=` and invariant checks, and the reactor
  privacy error. The `RuntimeError` of a handler node in an `EventStore` uses it too. A test
  that matches the old text must change.
- **`EventGraph(...)` checks `services=` before the handlers.** The order is `on_unresumable`,
  then `services=`, then the topology. Before, the empty-handlers check ran first, and the
  command expansion, the namespace collision and the reserved reducer names were checked
  before `services=`. Now `EventGraph([], on_unresumable="bogus")` raises the
  `on_unresumable` `ValueError`, and `EventGraph([], services=[S(), S()])` raises the
  same-type `TypeError`. The service checks of each handler run after every check that needs
  no service. A handler with an unclaimed parameter and a second fault, for example a
  `raises=` with no catcher, reports the second fault first. A name-keyed service that does
  not satisfy its annotation is reported before an unclaimed parameter of the same handler.
  A topology warning, for example `OrphanedEventWarning`, can fire before the
  unclaimed-parameter `TypeError`. `EventGraph(handlers=[])` raises
  `ValueError: EventTopology requires at least one handler`.
- **`MigrationTarget` names its graph factory when the graph has no checkpointer.** The
  `TargetError` says `MigrationTarget.graph returned a graph with no checkpointer`.
- **No reducer typo warning for a variadic parameter.** A `*args` or `**kwargs` parameter of
  a handler no longer gets the "don't match any reducer. Typo?" warning.

## [0.46.1] - 2026-11-03

### Fixed

- **A streamed run uses the `recursion_limit` that `EventGraph` sizes to its handlers.**
  Before, LangGraph's default limit of 25 supersteps replaced it. This affected
  `AGUIAdapter.stream()`, and `astream_events()` and `astream_resume()` with
  `include_llm_tokens=True` or `include_custom_events=True`. A run that needed more than
  25 supersteps raised `GraphRecursionError`. A `recursion_limit` in the caller's
  `config=` still wins.

## [0.46.0] - 2026-11-03

### Added

- **`AGUIAdapter.stream()` takes `config=`, the server run config, and
  `client_configurable=`, the names of the client `configurable` keys it accepts.** A
  handler reads the run config from its `RunnableConfig`. A server key wins over an
  accepted client key of the same name. A `thread_id` or `__lge_` key in either argument
  raises `ValueError` when `stream()` is called. `checkpoint_id` and `checkpoint_ns` in
  `client_configurable=` also raise `ValueError`, and a `str` raises `TypeError`. See
  [Run config](docs/agui.md#run-config).
- **`AGUIAdapter.connect()` takes `config=`, the server run config.** The checkpointer
  reads the checkpoint with it, for example with a tenant key in `configurable`. A
  reserved key raises `ValueError` when `connect()` is called.

### Changed

- **Breaking: `AGUIAdapter` ignores the client run config in `forwarded_props` by
  default.** This covers `langgraph_config`, `config` and a top-level config, with every
  part such as `configurable`, `recursion_limit`, `metadata`, `tags` and `run_name`. Before,
  a client could set any run config key that the server did not set. `connect()` also
  ignores the client run config. Migration:
  - Pass the server values in `stream(config=...)`, or name the client keys in
    `stream(client_configurable=...)`.
  - To keep a client `recursion_limit`, read it from the request, clamp it, and pass it
    in `config=`.
  - Take a tenant from the server's auth and pass it in `config=` to both `stream()` and
    `connect()`. Do not allow-list it.
- **`AGUIAdapter.stream()` and `connect()` are plain methods that return an async
  iterator.** They validate their arguments when they are called, not on the first
  iteration. `async for event in adapter.stream(...)` works as before.

## [0.45.0] - 2026-11-03

### Added

- **An AG-UI seed factory or resume factory can be `async`.**
- **A factory can raise `RunRefusedError(code, message)` to refuse an AG-UI run.** The client
  gets `RUN_ERROR` with that `code` and that `message`. The run stores nothing.

See [Async Factories and Refusals](docs/agui.md#async-factories-and-refusals).

### Changed

- **The return type of `SeedFactory` and `ResumeFactory` now includes an `Awaitable`.** Code that
  calls a factory directly can fail the type check. Such a caller must narrow the result with
  `inspect.isawaitable`, or await it. A sync factory implementation needs no change.

## [0.44.0] - 2026-11-02

### Added

- **AG-UI content parts with a `file` source are held, not dropped.** The model still does not
  receive such a part. `agui_messages_to_langchain` and `detect_new_tool_results` store it under
  the new reserved `additional_kwargs` key `AGUI_HELD_PARTS_KEY`, with its 8 KiB cap of its own.
  The `MessagesSnapshot` of `stream()` and `connect()` puts it back at its position. Read it with
  the new `held_parts(message)`. See
  [Parts the model does not receive](docs/agui.md#parts-the-model-does-not-receive).
  `content` stays a list of blocks. A message whose only part has a `file` source has `content`
  `[]`, and some providers refuse an empty message.

### Changed

- **`AGUIAdapter.connect()` sends `RUN_STARTED` first and `RUN_FINISHED` last.** See the fix
  below.
  WARNING: a consumer that wrapped the `connect()` stream in its own `RUN_STARTED` and
  `RUN_FINISHED` now sends each lifecycle event twice. Remove the wrapper. If the wrapper adds
  events before `RUN_FINISHED`, insert them before the last event of the stream.
- **The log record of a failed AG-UI run is "AG-UI run failed".** It was "EventGraph stream
  failed". The new text applies to `stream()` and to `connect()`. Update a log filter or an
  alert that matches the old text.
- **The WARNING for dropped inbound extras names the key and the cap.** It now reads "Dropping
  the extra fields of inbound AG-UI message ... additional_kwargs['langgraph_events.agui'] ...".
  Update a log filter that matches the old text.

### Fixed

- **`detect_new_tool_results` converts content parts.** Each part of a tool result now becomes
  the LangChain standard block, as in `agui_messages_to_langchain`. Before, each part reached
  the model as the text of its Python repr, and a `file` source handle reached it too. A
  consumer that read those AG-UI parts from `content` now reads LangChain blocks.
- **`AGUIAdapter.connect()` emits the run lifecycle.** The replay starts with `RUN_STARTED`
  and ends with `RUN_FINISHED`. Both carry the thread id and the run id of the input. When an
  input id is empty, the adapter makes a new UUID for it, and both events carry that UUID. If
  the replay raises, `RUN_ERROR` ends the stream. One exception applies: with
  `on_unmapped="raise"`, an `UnmappedEventError` propagates and does not become `RUN_ERROR`.
  The stream then ends without a terminal event, the same as in `stream()`. Before this fix, an
  AG-UI client such as `@ag-ui/client` 1.0 refused the stream with "First event must be
  'RUN_STARTED'". See [Connect / Reconnect](docs/agui.md#connect-reconnect).

## [0.43.1] - 2026-11-02

### Fixed

- **A store with no `checkpoints` table is an empty store.** `rewrite` plans 0 threads and
  exits 0. `backup` and `restore` change nothing and exit 0. A plan on a new `SqliteSaver` file
  no longer creates tables. See
  [A store with no checkpoint table](docs/migration-gate.md#a-store-with-no-checkpoint-table).
- **A `checkpoints` table that the connection cannot reach exits 2 and names its schema.**
- **A thread listing that the database refuses names the database error, not `threads=`.** It
  exits 2.

## [0.43.0] - 2026-11-01

### Added

- **Four commands now carry a migration deploy, and the operator types no backup name.** See
  [Backup and restore](docs/migration-gate.md#backup-and-restore).
- **`backup <target>` copies the live set of a `PostgresSaver` store.** The live set is the
  latest checkpoint of each thread in each checkpoint namespace, and its pending writes. The copy
  goes to `checkpoints_bak_<fp>` and `checkpoint_writes_bak_<fp>`, where `<fp>` is the
  fingerprint with `_` for each `-`. A rerun under the same fingerprint keeps each row and adds
  the latest row of each thread that appeared or changed since. It also copies each pending write
  that a run added since to a backed-up checkpoint. It drops no table. The output gives the rows
  that the backup kept and added. The Python form is `backup_live_set(target) -> BackupOutcome`.
- **`restore <target>` puts back the backup of the running code.** In one transaction, it
  overwrites each checkpoint row and each pending write that the backup holds and the store still
  holds. It also deletes each pending write that a run added to a backed-up checkpoint after the
  last backup. Before it writes, it locks `checkpoint_blobs` against writes, and refuses when a
  blob version that it puts back is missing, for example after a prune of old blob versions. The
  message names the count of missing versions.
  When the store holds no backup of the running code, the message names each backup that the
  store holds. The Python form is `restore_live_set(target) -> RestoreOutcome`.
- **`drop-backups <target>` drops each backup except the backup of the running code.** It drops
  only the tables of the current schema whose name has the form of a backup name. The output
  names each dropped backup, or says `nothing to drop`. The Python form is
  `drop_backups(target) -> tuple[str, ...]`.
- **`backup`, `restore` and `drop-backups` exit 0, or 2 on an error.** A failed command changes
  nothing. Each command needs a `PostgresSaver`, and refuses a target with `threads=` before it
  opens the store: such a target declares a store that other graphs can share.
- **The `postgres` and `sqlite` extras pin the tested range of each saver.**
  `pip install "langgraph-events[postgres]"` installs `langgraph-checkpoint-postgres>=3.1.2,<4`
  and `psycopg>=3.2.0,<4`. `pip install "langgraph-events[sqlite]"` installs
  `langgraph-checkpoint-sqlite>=3.1.1,<4`. The thread listing and the backup commands call an
  internal method of the saver, which a release of the saver package can change.
- **`rewrite --accept clean|rewrite|refused` names the worst verdict that exits 0.** The default
  `clean` keeps the exit code of 0.42.
  `LiveSetOutcome.verdict` gives the `Verdict` of the last plan, an enum whose members `CLEAN`,
  `REWRITE` and `REFUSED` compare in that order. `LiveSetOutcome.accepted(accept)` is the rule of
  `--accept`, and the command exits 0 exactly when it is true. `LiveSetOutcome.clean` stays, and
  equals `verdict is Verdict.CLEAN`. When the verdict is accepted and not `clean`, the report says
  `accepted`. It names the next command only when the passes ran out and the last plan still
  reads a checkpoint as a rewrite.

### Changed

- **The `rewrite` command writes each pass line to stdout.** Before, the pass lines went to
  stderr, and the report to stdout. Some deploy tools show the stderr of a remote command only
  when it fails, so a successful run showed no pass line. Errors stay on stderr.
  `rewrite_live_set()` keeps `log=None` as `sys.stderr`.

## [0.42.1] - 2026-10-29

### Added

- **`PreviousRequiredError` is public.** Import it from `langgraph_events.serde.migrations`.
  `update_baseline()` raises it when migrations left the code and `previous` is not given.
  It is a `ValueError`. `.deleted` holds the `MigrationKey` of each migration that left the
  code. Before, a client could catch it only from a private module.

### Fixed

- **`rewrite_store()` accepts a completed task write that holds no old shape.** Before, a
  thread that paused beside a sibling task that completed in the same superstep was refused
  on every pass. Its old shape stayed. Now the rewrite keeps such a write as it is, and a
  resume applies it without a new run of its task. A completed task write is still refused
  when its stored value holds a record that a migration rewrites, or a class in `drop=`. It
  is also refused when it holds an index into `events` and `drop=` removes an event from
  `events`, or when it writes an entry that is not an event to `events` or `_pending`. The
  last case is refused even when the thread holds nothing else to rewrite. The reason names
  the task, the channel, and the identity or the index. In a paused subgraph checkpoint, the
  reason asks you to resume the root thread, because that resume applies the write. A custom
  checkpointer must return from `get_tuple()` each write value that its serde decoded, not a
  copy. Otherwise the rewrite cannot read a completed write, and the reason names
  `get_tuple()`. The rule is the rule of the checkpoint values: a record is touched when the
  migration changes its identity, or changes its fields to values that encode to other
  bytes. A pending `__error__` write from a failed task is still refused
  ([#217](https://github.com/cadance-io/langgraph-events/issues/217)).
- **A refused root thread with no pending interrupt names a call that clears it.** Before,
  the reason for a completed task write asked you to resume or abandon the thread, and the
  reason for an `__error__` write asked you to abandon it. `resume()` and a plain `abandon()`
  refuse a thread with no pending interrupt. Now both reasons name
  `abandon(config, require_interrupt=False)`.

## [0.42.0] - 2026-10-29

### Added

- **Each client read-time migration has a natural key.**
  `NamespaceAwareSerde.client_migrations()` returns a `MigrationSet`. Its `keys` hold one
  `MigrationKey` per operation that the client declared, from the decorators and from
  `migrations=`. lge's own framework migrations are not in it. One
  `@migrate_from(..., backfill={a, b})` gives one `rename` key and two `fill` keys. A
  `transform` or `split` key names its callable in `via`. `MigrationKey.label` has one form,
  `<kind> <module>:<qualname>[<field>] [via <module>:<qualname>]`, and
  `MigrationKey.parse(label)` reads it back. A key refuses a module, qualname, field or `via`
  that is not a dotted Python name, so every label reads back to its key. A local function
  that a factory returns has a `via` that ends in `#` and a 12-digit digest of the values
  that it captures, and a `functools.partial` has the name of its function and a digest of
  its arguments. So a new factory argument gives a new key and a new fingerprint.
  `MigrationKey.anonymous` is true when `via` names a lambda, a callable object
  (`module:Class()`), or a local function that captures a value with no stable form,
  because a replacement of such a callable reads as the same key.

- **One migration gate replaces the four baseline gates.** Declare a `MigrationTarget`
  with a graph factory and the committed baseline file. `check(target, previous=None)`
  runs the rules `baseline`, `names`, `coverage`, `revive`, `handlers` and `release`,
  and returns a `GateReport` of typed findings: `BaselineStale`, `AnonymousCallable`,
  `Uncovered`, `Unrevivable`, `HandlerMissing` and `SurvivedRelease`. Each finding
  prints one next command with the caller's own arguments. `assert_migration_gate`
  raises `GateError`, an `AssertionError`, on a finding. The report states which
  rules ran, and why the release rule did not run.
- **The gate judges every event class that the graph can store.** That is each class that
  the serde reads, each class of a namespace of the graph, and each event outside every
  namespace that a handler subscribes to or returns. A class outside the serde revives by
  import, so a serde built with `namespaces=` only needs no `events=` for the gate. A new
  `coverage` finding, `MigrationOutOfScope`, names a class of the graph that declares a
  read-time migration that the serde does not collect. It replaces a client test that every
  namespace of the graph is in `namespaces=` of the serde.
- **The baseline records each client migration.** The baseline file is version 4. Its
  `migrations` list holds the label of every client migration and any hold. Each `events`
  entry also records `live`, the init fields of the live class. The baseline reads its
  classes from the serde, so a class that no handler produces, for example a tombstone,
  is recorded too. A file of version 1 to 3 still loads, and the release rule does not
  run against it. `update_baseline(target, previous=None)` writes the file the code
  needs. `NamespaceAwareSerde.live_fields()` returns the init fields of each live event
  class. `EventGraph.resumable_node_names` returns each handler node name and each
  `@on(previously=...)` alias.
- **A read-time migration ships in one release and leaves the code in the next.** With
  `previous`, the baseline of the previous release, `check` reports each shipped
  migration that the code still holds. A previous key follows a current rename. After
  the deletion, `update_baseline(..., previous=...)` resets the fields of the class to the
  `live` fields of the previous baseline, so the gate never asks to add the migration
  back. A class that keeps another migration in the code keeps its fields, because that
  migration can need them. A deleted key and a new key of the same kind on the same class
  can be one migration whose key changed, and the `baseline-stale` finding says so. Without
  `previous`, the update refuses when a recorded migration left the code: only the previous
  baseline says whether a release shipped it. `hold_migration` keeps a shipped migration
  for one more release: the hold records the digest of the previous baseline file, so it
  expires in the next release also when the migrations did not change. A hold on a
  migration that the committed baseline does not record yet adds its record. Each
  `survived-release` finding gives the hold command. `MigrationSet` gains `fingerprint`,
  `shipped_in` and `deleted_since`.
- **One deploy step rewrites the live set of a store.** `rewrite_live_set(target, expect=...,
  apply=...)` and the CLI command `rewrite <target> --expect FP [--apply] [--passes N]`
  compare the migrations of the running code with the fingerprint `expect` before they open
  the store. A mismatch returns `WrongRelease` and exits 3. When the saver that `store` opens
  already holds a serde with other migrations, the command raises `TargetError` before it
  reads a thread. With `apply`, each pass rewrites each checkpoint that the last plan did not
  read unchanged, root or subgraph, then plans every checkpoint again. So a run that writes
  old bytes during a pass is rewritten in the next pass. Only the last plan decides the exit
  code: 0 clean, 1 not clean. `LiveSetOutcome` holds each pass and the last plan.
  `MigrationTarget` gains `store=`, `threads=` and `build(saver)`, and `ThreadKey` names one
  checkpoint namespace of one thread. The library lists the threads of a `PostgresSaver`, a
  `SqliteSaver` and a `MemorySaver`. For another saver, `threads=list_thread_keys` lists the
  threads through the public `saver.list(None)`. It reads every checkpoint, so it suits a
  small store only. `store` must return a sync checkpointer: an async context manager, for
  example from `AsyncPostgresSaver.from_conn_string`, raises `TargetError` that names the
  sync saver of the same database. The docs section *Lifecycle of a read-time migration* gives each step from
  release N to release N+1, for a client with release tags and for a continuous-deploy client.
- **`plan_rewrite()` and `rewrite_store()` read a subgraph namespace.** Pass
  `checkpoint_ns=` to plan or rewrite the latest checkpoint under a child namespace. The
  default `""` is the root namespace. `ThreadRewrite` gains `checkpoint_ns` and `location`.
  The async twins `aplan_rewrite()` and `arewrite_store()` take the same `checkpoint_ns=`.
  Known limit: a subgraph checkpoint that holds
  a task write from a failed or completed task is refused on every pass, and no call of this
  library clears it. Its reason says so, and names the `delete_thread()` method of the
  checkpointer for a thread that nobody needs. The limit stays until the refusal rule changes
  ([#217](https://github.com/cadance-io/langgraph-events/issues/217)).
- **Two framework migrations for lge's own old shapes.** `lge-0.42-halted-transform` drops
  the `reason` that 0.1.x stored on `Halted`. `lge-0.42-frontend-tool-call-requested-rename`
  reads a `FrontendToolCallRequested` that 0.5.x and earlier stored in
  `langgraph_events._event`. The rename exists only when the `agui` extra is installed.
  Before 0.6.0, LangGraph's own `JsonPlusSerializer` wrote each event in its constructor
  record form. `NamespaceAwareSerde` now reads such a record of an lge event through lge's
  migrations, and a plan reads it as a rewrite until a rewrite stores it in the form of
  `NamespaceAwareSerde`. Such a record that does not revive now raises `Cannot revive`,
  as every other event record does. Before, it revived as `None` or a `dict` with no
  error. `NamespaceAwareSerde.revivable_identities()` includes each identity that lge
  renames.
- **The CLI has subcommands.** `python -m langgraph_events.serde.migrations` takes
  `check`, `baseline update`, `baseline hold`, `fingerprint` and `rewrite`. Exit 0 is a
  pass, 1 a finding or a store that is not clean, 2 a usage, target or store error, 3 a
  `rewrite` under the wrong release. An error that lge did not raise, for example from the
  graph factory or the store, prints its type and message on one line and exits 2.
- **The docs give a prune of old blob versions.** A rewrite stores each changed channel under
  a new version, and the old version stays in the store. The command does not delete it,
  because a run that read the checkpoint before the rewrite can still name it. The section
  *Old blob versions* gives the Postgres statement to run after the pre-deploy plan exits 0.
  Only `PostgresSaver` needs it. `SqliteSaver` replaces the whole checkpoint row, so it keeps
  no old version. `MemorySaver` keeps the old versions in memory, with no prune. The
  section *Checkpointers* gives what each saver supports, and what a custom saver must do.
- **New public names in `langgraph_events.serde.migrations`.** `MigrationTarget`,
  `ThreadKey`, `TargetError`, `MigrationKey`, `MigrationSet`, `check`, `GateReport`,
  `GateError`, `Invocation`, `Finding` and its finding classes (`BaselineStale`,
  `AnonymousCallable`, `MigrationOutOfScope`, `Uncovered`, `Unrevivable`, `HandlerMissing`, `SurvivedRelease`),
  `assert_migration_gate`, `update_baseline`, `hold_migration`, `rewrite_live_set`,
  `list_thread_keys`, `LiveSetOutcome` and `WrongRelease`.

### Upgrade from 0.41

1. Write the graph factory as `def build(checkpointer) -> EventGraph`, and build the graph
   on that checkpointer. A factory with no parameter exits 2 with this request. Set the
   serde in the factory, not in the saver that `store=` opens. The factory runs your full
   app setup, so run each command in an environment that has the configuration of your
   app. `PostgresSaver.from_conn_string` takes the plain URL form `postgresql://...`, not
   the SQLAlchemy form `postgresql+psycopg://...`.
2. Declare one `MigrationTarget(graph=build, baseline=Path(...), store=...)`, then run
   `baseline update <target>`. The file becomes version 4.
3. The first release after the upgrade ships every migration the code holds. Run
   `rewrite <target> --apply --expect <fingerprint>` at that deploy. In the next release,
   delete each migration, or keep it one release with `baseline hold`.
4. Replace each removed gate:

| 0.41 | This release |
|---|---|
| `assert_all_baselined_cover(...)` | `assert_migration_gate(target)` |
| `assert_all_baselined_resolve(...)` | `assert_migration_gate(target)` |
| `assert_all_baselined_revive(...)` | `assert_migration_gate(target)` |
| `assert_all_baselined_handlers_cover(...)` | `assert_migration_gate(target)` |
| `detect_changes(...)` | `check(target)` |
| `write_baseline(...)` | `update_baseline(target)` |
| A test of your own that every namespace of the graph is in `namespaces=` of the serde | The `MigrationOutOfScope` finding of `assert_migration_gate(target)` |
| `python -m langgraph_events.serde.migrations <module:factory> <baseline>` | `python -m langgraph_events.serde.migrations check <module:attr> --previous <file>` |

### Changed

- **BREAKING: the read path names an identity as `module:qualname`.** `Cannot revive`
  and the write-side placeholder refusal used `module.qualname`. A failed transform or
  split is named by its migration label, for example
  `transform myapp.events:Order via myapp.events:drop_total`.
- **The `revive` rule only resolves an identity of this library.** A `None` placeholder
  cannot satisfy a library class that validates a required field, for example
  `FrontendToolCallRequested`. A client identity still revives through the read path.

### Fixed

- **A rewrite refuses a thread that the saver did not store.** The base class of a
  checkpointer does not promise that `put()` replaces a stored checkpoint of the same id, or
  that `put_writes()` replaces an `__interrupt__` write. With a saver that keeps the old row,
  `rewrite_store()` reported a rewrite and stored nothing. Now `rewrite_store()` and
  `arewrite_store()` read each written thread again after the write. When the stored channel
  versions are not the written ones, the thread is refused with `the saver did not overwrite
  checkpoint <id>`. When the versions match but a record still migrates, the reason is `the
  saver did not store the bytes written to checkpoint <id>`, with the `put()` or
  `put_writes()` rule that the saver broke. When the read after the write refuses the thread
  for its own reason, the report gives that reason. The `rewrite` command prints the reason
  next to the checkpoint that the last plan reads as a rewrite.
- **A rewrite refuses a migration that does not settle, before it writes.** A class-stage
  transform that changes its own output again, for example one that adds 1 to a field,
  changed the stored value on each rewrite. Before, the rewrite stored the changed value.
  Now the plan reads the rewritten bytes back first. When a record still migrates,
  the plan refuses the thread with `a migration of <module>:<qualname> does not settle`, and
  nothing is written.
- **A transform whose output stores the same bytes does not mark a record as migrated.** A
  class-stage transform that builds a tuple from a stored list returns a value that differs
  in Python but stores the same msgpack bytes. Each plan read such a thread as a rewrite, so
  the rewrite never converged. Now the plan compares the two values as the bytes they store, so
  the thread reads as unchanged.
- **A failed built-in thread listing names `threads=list_thread_keys`.** The listing of a
  `PostgresSaver` or a `SqliteSaver` calls a cursor method that is internal to the saver
  package. When that call fails, `MigrationTarget.thread_keys()` raises `TargetError` with the
  error and the `threads=list_thread_keys` remedy.
- **A plan reads a thread as refused when a log entry is not an event.** LangGraph's own
  reader revives a record whose class no longer imports, or no longer takes the stored
  fields, as a `dict` or `None`, with no error. A plan read such a thread as unchanged, so
  `rewrite` could exit 0 on history that no release reads. The reason names the channel,
  and says to restore the class or delete the thread. When an entry is a `dict`, the reason
  also names `allowed_msgpack_modules`: a class that imports but that the allow-list of the
  serde blocks also revives as a `dict`.
- **A rewrite does not store an invalid pydantic model.** A migration that builds or
  replaces a model that fails the validation of its class now refuses the thread. The
  reason names the model, the event field and the error. Before, the rewrite stored the
  value, and once the migration left the code, every read accepted it with no warning. A
  model that the store already held is not checked, so a valid model that does not rebuild
  from its own dump, for example through a field alias, does not refuse the thread.
- **`rewrite --apply` stops when no pass can change the store.** A pass rewrites only the
  checkpoints that the last plan reads as a rewrite. A refused checkpoint changes only when
  a person acts, so the loop no longer plans it again on each pass.
- **A mixin that a handler subscribes to is not a loose event of the graph.**
  `EventGraph.from_namespaces` passed such a mixin to `events=` of the serde it builds. A
  plain mixin then made `update_baseline` raise `TypeError`, and a dataclass mixin gave a
  false `unrevivable` finding.

### Removed

- **BREAKING: the old baseline gates and the detect module are removed.**
  `assert_all_baselined_cover`, `assert_all_baselined_resolve`,
  `assert_all_baselined_revive`, `assert_all_baselined_handlers_cover`, `CoverageError`,
  `MigrationCoverageError`, `HandlerCoverageError` and the module
  `langgraph_events.serde.migrations.detect` (`detect_changes`, `write_baseline`,
  `BaselineRegressionError`) are gone. Use `check` or `assert_migration_gate`, and
  `update_baseline`. A client class whose `__post_init__` rejects a `None` placeholder
  on a required field has no resolve-only gate now. Give the field a `@backfill` or a
  default.
- **BREAKING: the positional CLI form is removed.**
  `python -m langgraph_events.serde.migrations <module:factory> <baseline>` exits 2 and
  prints the new command line.

## [0.41.0] - 2026-10-25

### Added

- **A run can pause on a signal, not only on a deadline.** Pass `pause_on=` to any entry
  point that accepts `deadline=`: `invoke`, `ainvoke`, `resume`, `aresume`,
  `stream_events`, `astream_events`, `stream_resume`, `astream_resume` and
  `AGUIAdapter.stream`. The value is an object with `is_set()`, for example an
  `asyncio.Event` or a `threading.Event`. The new `PauseSignal` protocol states this
  contract. The router calls `is_set()` between dispatch rounds. When it returns `True`,
  the router emits a `RunPausedOnSignal` and the run ends cleanly. A deadline is fixed
  when the run starts, so it cannot stop a live run early. A signal can, for example when
  the process gets a shutdown request. A `pause_on=` value that is a class, or that has
  no callable `is_set`, raises `TypeError` before any round runs. Examples are
  `pause_on=event.is_set`, `pause_on=True` and `pause_on=threading.Event`. A resume round
  always dispatches the resume value. The router pauses at the next round.
- **`deadline=` and `pause_on=` are typed keyword-only parameters on every `EventGraph`
  entry point.** Before, they passed through `**kwargs`. `help(graph.invoke)` now shows
  them, and a type checker rejects a value of the wrong type.
- **Each pause and each early give-up names its cause as a type.** `isinstance` and `@on`
  match the cause.
  - `RunPaused` is the base of every pause. A deadline pause emits a
    `RunPausedOnDeadline`. A signal pause emits a `RunPausedOnSignal`. When the signal is
    set and the deadline has also expired, the router emits `RunPausedOnSignal`.
  - `HandlerAbandoned(HandlerRaised)` is the base of a `RetryPolicy` give-up with
    attempts left. A give-up because the next backoff would cross the run's `deadline=`
    emits a `HandlerAbandonedOnDeadline`. The run continues, so an
    `@on(HandlerRaised, exception=X)` catcher runs for it. A give-up because the
    `pause_on=` signal is set emits a `HandlerAbandonedOnSignal`.
  - An exhausted attempt budget still emits a plain `HandlerRaised`.
- **A `RetryPolicy` backoff reads the `pause_on=` signal before every wait.** When the
  signal is set, the policy gives up instead of starting the wait, because the run pauses
  at the next round anyway. A wait that is already in progress runs to its end. The first
  set read of the signal commits the run to a pause. So the retry loop and the router read
  the same answer, also when the caller clears the signal between the two reads. The
  router pauses over the give-up instead of dispatching it, so no catcher runs on it. A
  resume round does not dispatch it either, for example after a sibling handler
  interrupted in the same round.
- **Every `NamespaceAwareSerde` applies lge's own read migrations for its framework
  events.** They apply whatever `namespaces=` and `events=` you pass. A checkpoint that
  0.40.0 wrote revives with the new types:
  - a `HandlerRaised` with `abandoned_for_deadline=True` revives as a
    `HandlerAbandonedOnDeadline`;
  - a `HandlerRaised` with `abandoned_for_deadline=False` revives as a plain
    `HandlerRaised`;
  - a `RunPaused` revives as a `RunPausedOnDeadline`.

  lge's framework migrations are not relabelled on write. Only `NamespaceAwareSerde`
  applies them. With LangGraph's plain `JsonPlusSerializer`, an old `RunPaused` or
  `HandlerRaised` revives as `None`, with no error. `EventGraph(checkpointer=...)` keeps
  the serializer of the checkpointer. Only `EventGraph.from_namespaces` puts a
  `NamespaceAwareSerde` on it.

  `HandlerAbandonedOnSignal` and `RunPausedOnSignal` need no migration, because no earlier
  release wrote them.

### Changed

- **BREAKING: `HandlerRaised.abandoned_for_deadline` is removed.** There is no deprecated
  property. Replace `event.abandoned_for_deadline` with
  `isinstance(event, HandlerAbandonedOnDeadline)`. A test that builds
  `HandlerRaised(abandoned_for_deadline=True)` must build `HandlerAbandonedOnDeadline(...)`.
- **BREAKING: `RunPaused` cannot be built directly.** `RunPaused(...)` raises `TypeError`.
  Build `RunPausedOnDeadline(...)` or `RunPausedOnSignal(...)` instead.
  `isinstance(e, RunPaused)` and `log.latest(RunPaused)` still match every pause.
  `HandlerAbandoned` also raises `TypeError` when built directly.
- **BREAKING: `Event`, `DomainEvent`, `IntegrationEvent` and `SystemEvent` cannot be built
  directly.** Each one raises `TypeError` and names its concrete subclasses. These classes,
  `RunPaused` and `HandlerAbandoned` share one rule: an abstract event class names no
  concrete event. `Scatter[RunPaused]` and `Scatter[HandlerAbandoned]` now fail at graph
  build, as `Scatter[DomainEvent]` already did. A plain return annotation such as
  `-> RunPaused` still builds, because the handler returns a concrete subclass.
- **BREAKING: the `legacy_write=True` guards judge the client's migrations only.** lge's
  framework migrations do not count, so `legacy_write=True` still constructs. A framework
  event is always written under its own live identity.
- **BREAKING: a rollback to 0.40.0 needs read migrations on 0.40.0.** 0.40.0 cannot read
  the four new types `HandlerAbandonedOnDeadline`, `HandlerAbandonedOnSignal`,
  `RunPausedOnDeadline` and `RunPausedOnSignal`. It fails with
  `Cannot revive langgraph_events._event.RunPausedOnDeadline`. Draining in-flight threads
  does not prevent this. The `events` channel is written whole at each checkpoint, so a
  thread that takes one step on this release stores its whole history under the new
  identities. `rewrite_store()` also rewrites the old events. Before you roll back, give
  the 0.40.0 serde migrations that map each new type back to its 0.40.0 shape. "Rolling
  back to an older release" in `docs/event-migrations.md` shows the list.
- **BREAKING: a client migration on an identity that lge migrates raises `ValueError`.**
  For example, `Migration.split_event(source=HandlerRaised, ...)` or
  `Migration.transform_fields(target=HandlerRaised, ...)` now fails at serde construction,
  with "lge already migrates ...". A class-stage transform runs before lge's split, so it
  could drop the field that the split reads. Declare the migration on a subclass of your
  own.
- **BREAKING: a client subclass of `HandlerRaised` stored by 0.40.0 does not revive on its
  own.** The framework split keys on `HandlerRaised` only. The stored subclass payload
  carries the `abandoned_for_deadline` key, and its class no longer declares it. Drop the
  key with a `@transform_fields` on the subclass. If your subclass can carry `True`, map
  the value to a field of your own before you pop it:

  ```python
  def drop_deadline_flag(kw: dict) -> dict:
      kw.pop("abandoned_for_deadline", None)
      return kw


  @transform_fields(drop_deadline_flag)
  class Escalated(HandlerRaised): ...
  ```

- **Public signatures in `src/` use a precise type in place of `Any`.** The runtime
  behaviour does not change. A type checker can now report some calls that it accepted
  before. These signatures became narrower:
  - `EventGraph.get_state()` and `aget_state()` take a `RunnableConfig`. Annotate a
    config that you build as a dict literal with `RunnableConfig`.
  - `replay_reducer()` returns the type of the reducer value. For a `ScalarReducer` or a
    plain `BaseReducer`, that type is `object`.
  - `BaseReducer.empty`, `collect()`, `seed()`, `state_annotation()` and `output_type()`
    return `object`. A subclass can still declare a narrower return type.
  - `Reducer.empty`, `collect()` and `seed()` return `list[Any]`. The same members of
    `ScalarReducer` return `object`.
  - `collect_inbound_extras()` takes a pydantic `BaseModel`.
  - `create_starlette_response()` returns a `StreamingResponse`.
- **Ruff rule `ANN401` forbids `Any` in a parameter or return type in `src/`.** `Any`
  stays permitted on `*args` and `**kwargs` that forward to another callable. A kept
  `Any` must have a `# noqa: ANN401` comment that gives the reason.

### Fixed

- **`AGUIAdapter` drops every client `forwarded_props` `configurable` key that starts with
  `__lge_`.** The framework keeps its per-run pause state under that prefix. Before, a
  client could plant such a key and crash its own run, or pause it.
- **A resume with an expired deadline dispatches the resume value before it pauses.**
  Before, the router paused on the resume round. It stored the resume value and never
  dispatched it, so no later run handled the answer. Now the resume round always
  dispatches, the same as the first round of a fresh run. The router pauses at the next
  round.

## [0.40.0] - 2026-10-24

### Added

- **The async stream yields an `InterruptFrame` for each interrupt that the run leaves
  pending.** `astream_events()` and `astream_resume()` with `include_llm_tokens` or
  `include_custom_events` yield these frames after the run, in checkpoint task order.
  `InterruptFrame.value` is the interrupt payload, for example the `Interrupted` event
  that a handler returned. Before, a caller loaded the checkpoint after the run to find
  the interrupts. A run where two handlers pause in one step still loads the checkpoint
  once after the run, because the handlers can finish in either order. Import the frame
  from `langgraph_events.stream`. A consumer that handles each unknown stream item as an
  event must skip the new frame.

### Changed

- **An `AGUIAdapter` turn loads the checkpoint once before the run, not three or four
  times.** A full checkpoint load revives every stored message, so on a long thread each
  load is slow. The adapter passes the snapshot that it loaded to `astream_events()` or
  `astream_resume()`. So the resume-pending check and the reducer seed do not load the
  checkpoint again. The adapter takes the pending interrupts from the `InterruptFrame`
  items of the stream. So it does not load the checkpoint after the run, except when two
  handlers pause in one step (see the `InterruptFrame` entry). A resume that commits client
  state still loads the checkpoint a second time, because the commit writes a new
  checkpoint. The LangGraph run still does its own load. The output events do not change.
- **`astream_resume()` with reducers loads the checkpoint once before the run, not
  twice.** This applies with `include_reducers` and with `include_llm_tokens` or
  `include_custom_events`. The resume-pending check and the reducer seed share the load.
- **An override of `astream_events()` or `astream_resume()` must accept extra keyword
  arguments and pass them on.** `AGUIAdapter` passes its checkpoint snapshot to these
  methods in a private keyword argument. An override that does not accept the argument
  makes each AG-UI turn raise `TypeError`.
- **A seed or resume factory gets a copy of each reducer value in `checkpoint_state`.**
  The run seeds its reducer state from the snapshot that the factory reads. So a factory
  that changes `checkpoint_state["reducers"]` in place changes only its copy. The copy is
  shallow. Do not change a stored message object in place.

### Removed

- **BREAKING: `merge_frontend_messages` is deleted. Use `detect_new_frontend_messages`.**
  The old function returned the stored message history plus the new inbound messages. A
  resume event stored that full list, and lge stores each resume event a second time in
  `Resumed.value`. So the append-only events channel grew with the number of resumes times
  the number of messages, and each checkpoint load revived all of them. The new function
  takes the same arguments and returns only the inbound messages whose id is not stored. A
  stored message still wins over an inbound message with the same id. Invalid tool calls
  still drop by default. To migrate, replace
  `merge_frontend_messages(input_data, checkpoint_state)` with
  `detect_new_frontend_messages(input_data, checkpoint_state)`. Put the result on the
  resume event as it is. The message reducer appends it to the history.

  WARNING: after this change, `event.messages` on the resume event holds only the new
  messages. A handler that reads `event.messages` as the whole conversation then sends
  only the newest messages, for example to an LLM, with no error. Such a handler must
  inject the messages reducer instead, with a `messages: list[BaseMessage]` parameter.
  See [`message_reducer`](docs/reducers.md#message_reducer). A `resume_factory` that
  needs the full history can read `checkpoint_state["reducers"]["messages"]`. An import
  of `merge_frontend_messages` raises an `ImportError` that names the replacement. A
  thread that is already stored keeps its old resume events.

### Fixed

- **A resume with a value that is not an `Event` no longer strands the thread.**
  `resume()`, `aresume()`, `stream_resume()` and `astream_resume()` now raise `TypeError`
  before the graph runs. Before, LangGraph saved the bad value in the checkpoint. Each
  later resume then read the saved value again and raised the same `TypeError`.
- **A handler that pauses a second time in one run can be resumed again.** Before
  LangGraph 1.2.13, `StateSnapshot.next` drops a task that holds a saved resume value.
  The resume check read only `next`, so the next resume raised `UnresumableError`. The
  check now also reads the pending interrupts of the snapshot. `get_state().is_interrupted`
  and the `AGUIAdapter` interrupt replay read the pending interrupts in the same way.
- **A resume no longer streams again the events of the paused step.** Two handlers can
  run in one step, where one handler writes an event and the other handler pauses. On
  resume, LangGraph streams the saved writes of the finished handler again. The stream
  read them as new events. So the stream yielded the event a second time, and the
  reducer values in `StreamFrame` counted its contribution twice. The `AGUIAdapter` then
  showed a message without an id twice in the `MessagesSnapshot`, and it mapped the event
  again. The checkpoint held one copy. Now the stream skips the replayed writes. The run
  that wrote the event already streamed it.
- **A message without an id keeps one id while its step is paused.** The message reducer
  gave the message its id only when the step merged its writes. A paused step saved its
  write before that merge, so each checkpoint read gave the message a new id. A client
  that sent the history back then stored the message a second time, because
  `detect_new_frontend_messages` did not find the id that the client saw. Now
  `message_reducer()` gives the id when it projects the message, before the write is
  saved. It sets the id in place on the message object, as `add_messages` does.

## [0.39.0] - 2026-10-23

### Removed

- **BREAKING: the `Auditable` mixin and its `trail()` method are deleted.** The mixin added
  no framework behaviour. It gave `trail()` and an `@on(Auditable)` subscription target. An
  event without the mixin was left out of that subscription, with no error. The framework
  never called `trail()`. To migrate, remove `Auditable` from each class base and from each
  import. Replace `@on(Auditable)` with `@on(Event)`, which subscribes a handler to every
  dispatched event. The handler then also receives the events that were not marked, and
  framework events such as `Resumed`, `HandlerRaised` and `HandlerRetried`. An
  `Interrupted` event reaches it when the thread resumes. A `Halted` event never reaches it.
  To keep a handler on a subset of events, name the event types: `@on(A, B)`. Replace
  `event.trail()` with `repr(event)`. Unlike `trail()`, `repr()` does not shorten long
  values. For a full-field dump of an event in a run's log, use `Reflection.event()`. A
  checkpoint does not change, because a stored event keeps its module and qualname.
- **The migration can show new `OrphanedEventWarning`s.** `@on(Auditable)` counted as a
  consumer of every marked event, so it hid the orphan warning for each one. `@on(Event)`
  does not hide it (see *Fixed*). After the migration, an event that only the audit handler
  received is reported as an orphan. Subscribe a real consumer to it, or declare it as a
  `DomainEvent` in a `Namespace`, which is an end-of-chain fact by design.

### Fixed

- **A catch-all `@on(Event)` handler no longer hides an `OrphanedEventWarning`.** Before, a
  subscription to `Event` counted as a consumer of every produced event, so no event of the
  graph was ever reported as an orphan.

## [0.38.0] - 2026-10-21

### Changed

- **BREAKING: an LLM tool call streams only when the client lists its tool.** The
  `AGUIAdapter` reads the tool names in `RunAgentInput.tools` for the whole run. This applies
  to a new run and to a resumed run. A tool call whose name is not in that list emits no
  `TOOL_CALL_START`, `TOOL_CALL_ARGS` or `TOOL_CALL_END`. The adapter logs each skipped call
  once at `DEBUG`, with the tool name. The text tokens of the same LLM run still stream.
  Before, every LLM tool call streamed. A client that runs tools by name could then run its
  own tool when a backend tool call had the same name.
  - A client that sends an empty `tools` list now gets no LLM tool-call events.
  - To stream a call that the client executes, list its tool in `RunAgentInput.tools`.
  - Do not list a backend tool to show it in the UI. The client then treats it as a tool to
    execute. To show a backend tool call, emit `ToolCallStartEvent`, `ToolCallArgsEvent`,
    `ToolCallEndEvent` and `ToolCallResultEvent` from a custom `EventMapper`.
  - `FrontendToolCallRequested` still emits its tool call, whatever the list holds.
  - The `MESSAGES_SNAPSHOT` history does not change. It still holds every tool call of an
    `AIMessage`. A snapshot is history, and the spec scopes `RunAgentInput.tools` to execution.
  - `MapperContext.ensure_tool_call_id` returns `None` for every chunk of a skipped call.

  The [AG-UI tools spec](https://docs.ag-ui.com/concepts/tools) keeps `RunAgentInput.tools`
  for client-provided tools only.

## [0.37.0] - 2026-10-21

### Added

- **`EventLog.latest(T, not_followed_by=U)` finds the latest `T` that no `U` follows.** It
  returns `None` when an event of `U` comes after the most recent `T`. `U` is one `Event`
  class, or a union of `Event` classes written with `|`. Any other value raises `TypeError`.
  The result keeps the type `T | None`. A handler that reads
  "the latest request that is still open" then needs no loop over `log.events`. See
  [A request that is still open](docs/concepts.md#a-request-that-is-still-open).

### Fixed

- **A return annotation that holds a class that is not an `Event` raises `TypeError` at
  graph construction.** Before, the class gave no edge. A handler annotated with an event
  mixin then looked like a side effect, and the events it returned were not routed. Each
  member must be an `Event` subclass, `Scatter[...]` or `None`. See
  [Return contract](docs/concepts.md#return-contract).

## [0.36.0] - 2026-10-10

### Changed

- **The `agui` extra requires `ag-ui-protocol>=1.0.0` and `langchain-core>=1.0.0`.** An
  application that pins either package lower must raise its pin to install this release.
- **A client must speak AG-UI 1.0.** The 1.0 protocol retires the `binary` content part. A
  `RunAgentInput` whose message carries one now fails validation. Upgrade the client together
  with the server.
- **Multimodal content becomes LangChain standard content blocks.** Before, each `binary` part
  became an OpenAI `image_url` block, whatever its MIME type. Now each `image`, `audio`,
  `video` and `document` part becomes the standard block of the same modality. A `data`
  source becomes `base64`, and a `url` source becomes `url`. A `ToolMessage` with list
  content uses the same conversion. A consumer that reads `image_url` blocks must read the
  standard blocks instead.
- **An inbound part with a `file` source is dropped with a WARNING.** That source names a
  handle in the provider account. The server sends the handle with its own credentials. So a
  client handle can read a file that the client does not own.
- **Inbound part `metadata` is dropped with a WARNING.** A LangChain content block has no field
  for it.
- **`MessagesSnapshot` sends block content as AG-UI content parts.** LangChain first translates
  each block to a standard block, so an `image_url` block and the LangChain v0 block shape also
  map. The 0.35 adapter stored each inbound image as an `image_url` block. A block with no
  AG-UI part is dropped with a WARNING. Before, a tool result with block content reached the
  client as `""`. A user message with an image made the snapshot build fail.
- **`merge_frontend_messages` keeps a stored message when an inbound message has the same id.**
  AG-UI defines `MessagesSnapshot` as the messages that the server owns. A client echoes them
  back on the next run, and an echo can be lossy. Before, the echo replaced the stored message.
  So an assistant message with block content became `""`, and a stored file handle was lost.
  A client can no longer edit a stored message through an echo.
- **The extras slot carries the `metadata` field of an AG-UI 1.0 message.** Before 1.0,
  `metadata` was an extra field. AG-UI 1.0 declares it, so it no longer reached the extras
  slot. Inbound, the field now goes to `additional_kwargs[AGUI_EXTRAS_KEY]["metadata"]`.
  Outbound, that entry sets the declared field. The round trip is as before 1.0.

### Fixed

- **A checkpoint keeps the `response_schema` of a LangGraph interrupt.** LangGraph 1.2 adds
  `Interrupt.response_schema`. `NamespaceAwareSerde` encoded only `value` and `id`, so the
  schema was lost when a paused thread was read back. The serializer now writes the schema
  when it is set. An interrupt without a schema keeps the earlier encoding, so an earlier
  library version can still read the checkpoint. An earlier library version cannot read an
  interrupt that has a schema.
- **A `None` field of a model reaches the AG-UI client as `null`.** Before 1.0.0, the AG-UI
  encoder dumped each event with `exclude_none=True`. Pydantic applied that flag to each nested
  model too. So a model in the reducer state, in an interrupt payload or in a custom event lost
  each `None` field. The key was then absent on the wire. The 1.0.0 encoder keeps the key. This
  applies to each event, including an event that a user mapper builds.

## [0.35.1] - 2026-10-03

### Fixed

- **A `%` in a mermaid note is text.** Mermaid reads `%%{...}%%` anywhere in a diagram as a
  directive, and it drops the directive from the label. A note now writes each `%` as an
  entity code, so the label shows the caller's text in full.

## [0.35.0] - 2026-10-03

### Added

- **A graph run records the origin of each event.** `EventLog.cause(event)` states it, one case
  per type:
  - `Cause(source, via)`: the dispatch of `source` to the handler `via` wrote the event. Usually
    the handler returned it. `InvariantViolated`, `HandlerRaised` and `HandlerRetried` carry the
    `Cause` of the dispatch they report.
  - `NotRecorded()`: the event comes from history written before causes existed.
  - `SourceDropped(via, source_type)`: a handler produced the event, but
    `rewrite_store(drop=...)` deleted its source. The handler and the type of the deleted event
    stay known.
  - `FrameworkEvent()`: the framework wrote the event: `RunPaused`, `MaxRoundsExceeded`,
    `Cancelled` or `Abandoned`.
  - `None`: a seed, from the `invoke()` input or `pre_seed()`.

  `NotRecorded` and `SourceDropped` subclass `UnknownCause`, which gives a `reason`. A cause is
  unknown only for history that the framework did not record. `via` equals `Edge.via` unless the
  handler has a stable identity: an inline command handler, or an `@on(node_name=...)` pin.
- **`EventLog.effects(event)`, `EventLog.flow(event)` and `EventLog.causes`.** `effects()` lists
  the events that a handler produced from an event. `flow()` gives the chain of `Cause` that
  ends at an event. `causes` gives one origin per event, aligned with `events`.
  `EventLog(events, causes=...)` rebuilds a log that a client saved in its own format, every
  case included. Each `Cause.source` must be the same object as an earlier event. A copy that
  matches several equal events raises `ValueError` instead of picking one. `CauseValue` names
  the union that `cause()` returns.
  `docs/concepts.md` has a JSON recipe.
- **The causes survive interrupts, checkpoints and store rewrites.** The value that answers an
  `Interrupted`, and the `Resumed` that the framework creates, have that `Interrupted` as their
  source. `get_state()` returns the causes of a checkpointed thread. A checkpoint saved before
  this release still loads: its older events are `NotRecorded`, and a handler that resumes on it
  records its real trigger. `rewrite_store(drop=...)` filters the causes at the same positions
  as the events, and a cause whose source it deletes becomes `SourceDropped`.
- **`Reflection` shows the recorded cause.** `event(i)` and the `get` op show a `cause:` line for
  every event that is not a seed. `evidence(i)` lists the recorded cause first. The `query_log`
  tool gets a `cause` op that answers `#N via <handler>`, `seed`, `framework`, or
  `unknown, <reason>`.

- **The namespace model shows reducers.** `NamespaceModel.reducers` lists each reducer of the
  graph as `NamespaceModel.Reducer(name, subscribes, namespace)`. `subscribes` holds the
  concrete events of the model that the reducer folds, or `None` when a `runtime_checkable`
  Protocol with data members makes the folds unknown. `json()` and `text()` list the reducers.
  `mermaid()` draws each reducer as a cylinder, with a dotted `folds` arrow from each event it
  reads, or with the line "folds: unknown".
- **`mermaid(focus=...)` draws one part of the graph.** `NamespaceModel.Focus` names
  namespaces, reactions and reducers in three separate fields. The diagram draws the selected
  items, every edge that touches one, the nodes at both ends dimmed as context, and every
  other edge between two drawn nodes. A selected reaction's solid edges are thick arrows. A box
  that holds no selected node is titled "(context)". An unknown name raises `ValueError` with
  the nearest valid name. An empty `Focus()` raises `ValueError`. A focused diagram draws no
  entry arrows, because an entry point is a fact about the whole graph. `docs/concepts.md` has
  an example.
- **`mermaid(notes={...})` adds lines under a label.** A key is an event qualname, a reducer
  name, or a reaction name, whose note goes under the label of each of its edges. Every
  `Cause.via` of an event log is a valid key, so a client can show how often a handler emitted.
  A note can be any value. Each Mermaid-special character becomes an entity code. A wrong key
  raises `ValueError` that lists the valid keys.
- **`mermaid(muted=[...])` fades what it names.** It takes the same keys as `notes`, one key or
  many. A faded node has a dotted outline and italic text, and a faded reaction draws its edges
  as a faint dotted line.
- **`mermaid(show_raises=False)` hides the `(raises)` edges.** A node that only those edges
  reach is hidden too. A node that stays drawn says that its raises edges are hidden. The
  default is `True`.

### Changed

- **BREAKING: `causes` is a reserved state field.** The graph state gets a `causes` channel next
  to `events`. A reducer named `causes` now raises `ValueError` at graph build. Event classes,
  constructors and equality do not change.
- **A direct state write to `events` must also write `causes`.** A direct
  `graph.compiled.update_state()` or `graph.compiled.invoke()` that writes `events` must write
  one `causes` entry per event,
  for example `None`. Otherwise every older cause shifts by one position, and no check can
  detect it. `pre_seed()` writes the causes for you.

- **The diagram of a graph with a reducer changes.** It now draws the reducer and its `folds`
  arrows. A snapshot test of such a diagram must be regenerated. A diagram of a graph without
  a reducer does not change.

## [0.34.0] - 2026-10-03

### Changed

- **BREAKING: every store sweep requires `thread_ids`.** The caller names the threads. The
  library does not walk the store. This applies to eight `EventGraph` methods:
  `threads_paused_on()`, `athreads_paused_on()`, `unrevivable_threads()`,
  `aunrevivable_threads()`, `plan_rewrite()`, `aplan_rewrite()`, `rewrite_store()` and
  `arewrite_store()`. `thread_ids` is a required keyword-only argument. A call without it
  raises `TypeError`. `thread_ids=None` raises `TypeError` naming the method. A bare `str`
  still raises `TypeError`.

  Reason: without `thread_ids`, each method called `checkpointer.list(None)`. That call
  deserializes every checkpoint in the store, historic versions included. The Postgres saver
  also fetches the whole result into memory. On a store with 149,336 checkpoints in 4,938
  threads, the query returned 3.7 GB. Memory grew by about 58 MB per 1,000 checkpoints. One
  process reached 9 GB and made a 16 GB machine unresponsive. The checkpointer API has no cheap
  read for the thread ids in a store, so the library cannot do this walk efficiently.

  Migration: get the thread ids from one server-side query, then pass them as `thread_ids=`.
  The library reads the root checkpoint namespace only, so the query filters on
  `checkpoint_ns = ''`. If one checkpointer stores more than one graph, keep only the thread ids of this graph. To find the threads paused on one class, use the candidate
  query in *Finding candidates server-side* in `docs/event-migrations.md`.

  ```python
  # 0.33
  report = graph.plan_rewrite(drop=(Order.ApprovalRequired,))

  # 0.34, Postgres (PostgresSaver) or SQLite (SqliteSaver): the same SQL works on both.
  ids = [row[0] for row in conn.execute(
      "SELECT DISTINCT thread_id FROM checkpoints WHERE checkpoint_ns = ''"
  )]
  report = graph.plan_rewrite(drop=(Order.ApprovalRequired,), thread_ids=ids)

  # 0.34, InMemorySaver
  ids = [tid for tid, ns in saver.storage.items() if ns.get("")]
  report = graph.plan_rewrite(drop=(Order.ApprovalRequired,), thread_ids=ids)
  ```

  For `InMemorySaver`, the `if ns.get("")` filter is necessary. `InMemorySaver.get_tuple()` on
  an unknown thread id leaves an empty `storage[thread_id][""]` entry. Without the filter, such
  an id joins the list, although it has no checkpoint.

  As in 0.33, `plan_rewrite()` and `rewrite_store()` report a listed id with no checkpoint as
  refused, so a typo stays visible. `threads_paused_on()` and `unrevivable_threads()` skip such
  an id silently.

## [0.33.0] - 2026-09-18

### Added

- **A name-keyed service is checked against the handler's annotation at graph build.**
  Closes [#189](https://github.com/cadance-io/langgraph-events/issues/189).
  `EventGraph(services={"name": value})` binds a handler parameter by name. The annotation on
  that parameter was ignored. The framework now compares it with the registered value at graph
  build. A plain value must be an instance of the annotation. A `RunScoped` factory must return
  a subtype of the annotation. A mismatch raises `TypeError` naming the handler, the parameter,
  the declared annotation and the provided type.

  The check is skipped in four cases: the parameter has no annotation, the annotation does not
  resolve, the factory returns `Any` or a bare type variable, or Python cannot test the
  annotation at run time, such as a `Protocol` without `@runtime_checkable`. The last case
  emits a `UserWarning`. The comparison uses `beartype.door`. `beartype` is a new required
  dependency, imported only when a graph has an annotated name-keyed parameter.

### Fixed

- **A decorated handler or factory resolves its annotations against its own module.** The
  per-annotation fallback read the globals of the outermost wrapper. A `functools.wraps`
  decorator defined in another module, or `functools.cache`, then failed to resolve a name
  that the function's own module defines. Resolution now reads the innermost wrapped function.

### Changed

- **BREAKING: a `RunScoped` factory must have a return annotation.**
  A factory without a return annotation raises `TypeError` at `RunScoped(...)`. A return
  annotation that does not resolve at graph build raises `TypeError` naming the factory. The
  framework reads the annotation to check the factory result against the handler parameter.
  Annotate the factory: `def model_for(config: RunnableConfig) -> ConversationModel`. A lambda
  cannot carry a return annotation. A `unittest.mock.Mock` has none. Use a `def` in both cases.
  A class is accepted as a factory. Its instances are the provided type.
- **BREAKING: a name-keyed plain value that does not satisfy the parameter annotation fails
  the build.** A `None` registered under a parameter annotated without `| None`, or a test
  double that is not an instance of the annotation, raised nothing before. Correct the
  annotation, or register a value that satisfies it.

## [0.32.0] - 2026-09-16

### Added

- **`RunScoped`: a service derived per run from the `RunnableConfig`.**
  Closes [#186](https://github.com/cadance-io/langgraph-events/issues/186).
  A service in `services=` is injected as the same object on every dispatch. A value derived
  from the run config, such as a chat model bound to the run's language, had to be derived in
  every handler body. Place `RunScoped(factory)` in the name-keyed mapping instead. The factory
  is called with the node's `RunnableConfig` once per node call, and its result is injected
  under the handler's parameter name. A factory that is not callable, or is a coroutine
  function, raises `TypeError` at `RunScoped(...)`. A `RunScoped` value in the type-keyed
  sequence form raises `TypeError` at graph construction.

### Fixed

- **One unresolvable annotation no longer discards every type hint on a handler.**
  Closes [#183](https://github.com/cadance-io/langgraph-events/issues/183).
  `typing.get_type_hints` is all-or-nothing. A single annotation that does not resolve at run
  time — the usual cause is `from __future__ import annotations` plus a `TYPE_CHECKING`-only
  import — discarded the hints for the whole signature. Framework injectables such as
  `RunnableConfig` then went undetected, and the build failed naming *those* parameters. The
  message told you to register a service or a reducer for a parameter that was already
  correct. Resolution is now per annotation. A resolvable annotation is kept, and only the
  failing one is lost.
- **The unclaimed-parameter error names the annotation that did not resolve.** When an
  unclaimed parameter has a failed annotation, the `TypeError` states that first, with the
  parameter name and the underlying `NameError`, before the existing registration advice.
- **`@on` infers the event type when a later annotation does not resolve.** Bare `@on` required
  the whole signature to resolve, so one unresolvable annotation anywhere made it raise. Only the
  first parameter's annotation is required now. A failure on any later parameter no longer stops
  inference, and a failure on the first parameter raises with its own message.
- **A failed resolution is no longer cached.** A name can be absent when the decorator runs and
  present when the graph is built. A service class declared below its handler is one example.
  Only a complete resolution is cached, so resolution is retried at build.
- **A bound method handler builds again.** The hint cache is written to the underlying function,
  not to the `method` object, which rejects attributes.
- **A PEP 695 type parameter resolves.** `typing.get_type_hints` puts `__type_params__` in scope.
  The per-annotation path now does the same, so `def handle[T](...) -> T` is not reported as
  unresolvable on Python 3.12 and later.
- **The unresolvable-annotation warning names the parameter and the reason.** It replaces the
  per-handler "falling back to signature-only detection" warning.

### Changed

- **BREAKING: an unresolvable return annotation now raises `TypeError` at `EventGraph`
  construction.** It previously warned and treated the handler as unannotated. The topology
  then drew the same `?` outcome edge as a genuinely unannotated handler, so a wrong diagram
  was indistinguishable from a legitimate one and could sit in a committed mermaid baseline
  unnoticed. Make every name in the return annotation importable at run time, then rebuild.

  Two shapes break. Under `from __future__ import annotations`, a bare nested outcome name
  (`-> Placed`) does not resolve from module globals. Write the qualified name
  (`-> Order.Place.Placed`), as `examples/` and the docs now do. A class declared inside a
  function cannot be named from module globals at all. Declare it at module level.

  WARNING: the fix is not always one import. A handler can return an event that a service
  constructs, and import that class only under `TYPE_CHECKING`. Such a handler must now make
  the import real, which costs the import it avoided.

## [0.31.0] - 2026-09-03

### Added

- **`thread_ids=` on `threads_paused_on()`, `unrevivable_threads()` and their async twins.**
  Closes [#180](https://github.com/cadance-io/langgraph-events/issues/180). With ids, the
  method reads those threads only and never calls `checkpointer.list()`. Ids are deduped in
  caller order. A listed thread with no checkpoint, or with no match, stays out of the
  result. A bare `str` raises `TypeError` instead of iterating its characters. Without
  ids, the walk is unchanged. The new *Finding candidates server-side* section of
  `docs/event-migrations.md` explains why the library cannot filter the walk itself,
  gives the Postgres and SQLite candidate queries for a pending interrupt, names
  `thread_ids=[tid]` as the per-thread check, and explains why
  `GraphState.is_interrupted` is not that check.

### Changed

- **Docs: `abandon()` sets a rollback floor.** `Abandoned` exists from 0.29.0. A rollback
  below it makes every read of an abandoned thread raise `Cannot revive`. Documented under
  *Ending a pause without answering it* in `docs/control-flow.md`.

## [0.30.0] - 2026-09-02

### Added

- **`EventGraph.plan_rewrite()` / `rewrite_store()` and their async twins
  `aplan_rewrite()` / `arewrite_store()`.** Closes
  [#179](https://github.com/cadance-io/langgraph-events/issues/179). The apply-side
  migration. `rewrite_store()` reads each thread's latest checkpoint through the
  checkpointer's serde, so every rename, transform, split and fill applies, and writes it
  back through the checkpointer's `put()` under the same checkpoint id, with a new version
  for each channel the rewrite touched. `drop=` names event classes whose stored instances
  leave the `events` and `_pending` channels, so a retired `Interrupted` subclass, or its
  tombstone, can be deleted. `plan_rewrite()` does the same walk and the same verification
  and writes nothing. Both return a `RewriteReport` of `ThreadRewrite` entries, exported
  at the top level. A thread is refused, with a reason that says what to do, when its
  history cannot revive, when it is paused on a dropped class, when a dropped event is
  pending dispatch, when it holds a completed sibling write, when a dropped instance sits
  in a field or a reducer value, or when a run advanced it during the write. See
  *Rewriting the live set* in `docs/event-migrations.md`.
- **`NamespaceAwareSerde._record_reads()` and `_scan_identities()`.** Private. The read
  collector and the class-blind identity scan the rewrite uses.

### Changed

- **The retirement sequence gains a rewrite step.** `plan_rewrite(drop=(EventClass,))`
  and `rewrite_store(drop=(EventClass,))` run after the `abandon()` sweep and before the
  class is deleted. `unrevivable_threads()` is the proof after the deploy, not a
  pre-deletion step. The tombstone recipe ends with the same two calls, so the tombstone
  can be deleted in the next release.


## [0.29.0] - 2026-09-01

### Added

- **`SplitEvent`, `@split_event` and `Migration.split_event(...)`.** Closes
  [#125](https://github.com/cadance-io/langgraph-events/issues/125). One stored identity
  revives as one of several live classes, picked by a payload value. The source identity
  stays live, so a rename cannot host the split. The split runs in the class stage, after
  the class-stage transform and before the fills of the resulting identity. See *Splitting
  one stored event into two on a payload value* in `docs/event-migrations.md`.

- **How to declare a split.** Put `@split_event(select, targets=(...))` on the source class,
  or pass `Migration.split_event(source=Class, select=fn, targets=(...))`. `select` receives
  a copy of the stored kwargs. It returns `None` to keep the source, or `(target_class,
  kwargs)` to build that class instead. `targets` lists every class `select` can return and
  is validated at serde construction. A `select` that raises or returns the wrong shape
  fails the read with `Cannot revive <stored identity>: SplitEvent raised ...`, and
  degrades to `UnrevivedIdentity` under `serde.tolerate_unresolved()`.

- **Limits of a split.** `legacy_write=True` with any split is refused at serde
  construction, because a split has no inverse. The revive gate sends a `None`
  placeholder, so `select` must return `None` when the discriminating value is absent or
  `None`. Pin each branch with real values through `synthesize_legacy_payload`.

- **`TransformFields`, `@transform_fields` and `migrate_from(transform=...)`.** Item 3 of
  [#159](https://github.com/cadance-io/langgraph-events/issues/159). A kwargs-to-kwargs
  operation, decode side only. A rename moves an identity and an `AddField` fills a gained
  field. Neither can remove or reshape a stored value. `TransformFields(module, qualname,
  transform)` runs `transform` on a copy of the stored kwargs, and the return value replaces
  them. The identity picks the stage, the same rule as `AddField`. The origin stage is keyed
  on a historic identity and runs before the rename, on that origin only. The class stage is
  keyed on the live class and runs after the rename, on every era, including payloads the
  current release writes. Read-path order: the origin stage (transform, then origin fills),
  the rename, then the class stage (transform, then class fills).
  `Migration.transform_fields(...)` is the single-op sugar. A transform in the class stage
  must be idempotent. A retired identity with
  no field-compatible survivor now maps onto an empty tombstone or a sibling with
  `migrate_from("Old", transform=lambda kw: {})`. Validation at serde construction: the target
  resolves live or is a rename source, one transform per identity, and `legacy_write=True`
  with any transform is refused because a transform has no inverse. `migrate_from(transform=)`
  takes exactly one historic qualname. See *Dropping, merging or retyping a field* in
  `docs/event-migrations.md`.

- **The revive gate exercises a transform.** `assert_all_baselined_revive` sends a `None`
  placeholder for every recorded field the live class dropped, so the transform runs through
  the real read path. A transform that raises on the placeholder fails the gate with one
  sentence on the `None` placeholders and `synthesize_legacy_payload`. The dropped-field
  failure line now names the `TransformFields` remedy.

- **`EventGraph.unrevivable_threads()` / `.aunrevivable_threads()`.** The store-walking gate
  from [#159](https://github.com/cadance-io/langgraph-events/issues/159). Reads every thread's
  latest checkpoint through the serde's tolerant path and returns a mapping of thread id to the
  qualnames it can no longer revive. It collects every identity the serde degraded, wherever it
  sat: the settled `events` history, a pending interrupt, a completed sibling write, or a field
  nested inside a live event. Empty when every thread revives. The baseline coverage gates
  compare the topology to a committed snapshot and never read a checkpoint, so they cannot
  tell whether a settled thread still raises `Cannot revive`. This method reads that thread. Replaces the hand-rolled step 4 recipe in
  *Retiring an Interrupted subclass*, whose own warning admitted a stale string literal would
  report "safe". Requires a checkpointer with a `NamespaceAwareSerde`, and raises `ValueError`
  otherwise. Cost is O(all checkpoints), like `threads_paused_on()`.

- **`NamespaceAwareSerde.tolerate_unresolved()` now yields a collector.** Every identity the
  block degrades is appended to it. `unrevivable_threads()` reads the collector instead of
  walking the checkpoint structure.

- **`EventGraph.abandon()` / `.aabandon()`.** Settles a paused thread without answering its
  pending `Interrupted`. Closes [#162](https://github.com/cadance-io/langgraph-events/issues/162).
  Ends the thread on a terminal `Abandoned(Halted)`, via the same three-superstep settle
  primitive `on_unresumable="halt"` uses. The tool for retiring an `Interrupted` subclass:
  resuming every paused thread first would instead append the retired identity back into the log.
  Requires a checkpointer. Raises `ValueError` on a thread with no events to settle. Ignores
  `on_unresumable` (that policy governs an *accidental* no-op resume, not a deliberate
  abandonment). Returns `None`. Callers who want the log call `graph.get_state(config).events`.

- **`Abandoned`.** New `Halted` subtype recorded by `abandon()`/`aabandon()`. `.reason` is the
  caller-supplied reason. `.discarded` is the qualname(s) of the interrupt(s) thrown away.

- A `resume()` on an already-abandoned thread now names the abandonment in its
  `UnresumableError` message instead of pointing at a handler rename/removal.

- **`EventGraph.threads_paused_on()` / `.athreads_paused_on()`.** Configs for every thread
  whose latest checkpoint has a pending interrupt, optionally filtered to an `Interrupted`
  class or subclass. Closes the discovery gap in the `abandon()` retirement workflow: a client
  no longer needs `graph.compiled` or `snapshot.tasks[*].interrupts[*].value` to find the
  threads to abandon. Reads the checkpoint's raw pending writes directly, not the graph's
  compiled topology, so it still finds a thread paused on a handler already removed from the
  graph, the common retirement shape (an `Interrupted` usually retires the handler that
  produced it too). Requires a checkpointer. Reads every checkpoint the checkpointer holds:
  cost is O(all checkpoints), not O(paused threads), so a large deployment should filter
  thread ids server-side instead. Raises `ValueError` if the checkpointer's `list()`/`alist()`
  is unimplemented, naming the method (closes part of [#164]).

- **`abandon()` / `aabandon()` gained `require_interrupt: bool = True`.** By default, both now
  raise `ValueError` on a thread with no pending interrupt, naming the thread and pointing at
  `require_interrupt=False`. Previously they settled such a thread silently, recording
  `Abandoned(discarded="")`. This appended a terminal event onto settled business history with
  no warning. The pending-interrupt check reads the checkpoint directly, same as
  `threads_paused_on()`, so it does not raise on a genuinely paused thread whose handler is
  already gone from the graph. Pass `require_interrupt=False` to keep the old behaviour
  (closes part of [#164]).

- **`threads_paused_on()`/`abandon()` now survive a deleted `Interrupted` class, not only a
  removed handler.** A stored pending interrupt naming a class that no longer imports used to
  raise `Cannot revive` from both, the exact tool meant to clean up that state. Both now
  degrade: the thread stays in `threads_paused_on()`'s result, and `abandon()`/`aabandon()`
  settle it under the default `require_interrupt=True`, recording the interrupt's last-known
  qualname in `Abandoned.discarded` instead of a live instance. Scoped to these two operations
  only: every other read (`get_state()`, `resume()`, `invoke()`, …) stays strict, so a genuine
  revival bug still raises. The `Cannot revive` message now states the remedy: settle with
  `abandon()`/`aabandon()` before deleting the class, or map the identity onto a tombstone with
  `@migrate_from()` — see [Recovering a delete-first deployment](event-migrations.md#recovering-a-delete-first-deployment)
  (closes part of [#164]).

- **`serde.UnreachableMigrationWarning`.** `NamespaceAwareSerde` now warns at construction when
  a `@migrate_from`-decorated class lives in a module its `namespaces=`/`events=` already
  reaches, but was never itself passed in. Its migration silently did nothing before this. The
  warning names the class and says how to fix it (nest it in a passed `Namespace`, or add it to
  `events=`). Scoped to modules already reachable through this construction, not a process-wide
  scan, so an unrelated engine lifetime's decorated classes are never flagged.

[#164]: https://github.com/cadance-io/langgraph-events/issues/164

- **Baseline v3: recorded fields and a `retired` list.** Item 2 of
  [#159](https://github.com/cadance-io/langgraph-events/issues/159). Each `events` entry now
  records the `fields` of its class, the init fields only, the same set the serde writes. The
  record is cumulative: a field an earlier baseline
  recorded stays in the record after the live class drops it. A `retired` list holds every
  identity a write dropped from `events`, with the fields last recorded for it. The reader
  rejects a v3 entry without `fields`, and rejects an identity listed under both `events` and
  `retired`. A v1 or v2 file still loads, with no recorded fields and an empty `retired` list.
  Regenerate the baseline once to record the fields. A hand-added `events` entry needs `fields`
  too: a test that appends `{"module", "qualname"}` to `events` and expects an `AssertionError`
  from a gate gets a `ValueError` from the reader instead. See *When to commit the baseline* in
  `docs/event-migrations.md` for the file shape and the hand-added `retired` entry for an
  identity erased before v3.

- **`MigrationCoverageError.retired`.** The subset of `.uncovered` the baseline lists as retired.

### Changed

- **`write_baseline` never erases an identity.** An identity the old baseline recorded and
  the graph no longer reaches moves to `retired` instead. The entry persists across later
  writes and leaves the list when the identity is live again. Removing it is a hand edit, done
  once every thread that names it is settled. `BaselineRegressionError` is no longer raised.

- **The three event gates walk `retired`.** `assert_all_baselined_cover`, `_resolve` and
  `_revive` sweep the baseline's `events` and `retired` lists both. A retired identity must
  revive through a migration onto a surviving class or a tombstone. A failure on one says it is
  retired and names the remedy.

- **`assert_all_baselined_revive` exercises a dropped field.** The gate sends a placeholder for
  every recorded field the live class no longer accepts as an init kwarg, plus the required
  placeholders it sent before. A recorded field the class still accepts gets none, so a
  defaulted field with a `__post_init__` validator stays green. The failure line names the
  dropped field. Before this, the gate stayed green while every stored payload for the class
  raised `Cannot revive`.

### Deprecated

- **`write_baseline(allow_removed=...)`.** The flag does nothing. Passing `True` emits a
  `DeprecationWarning`. It will be removed in a later release.

- **`BaselineRegressionError`.** Retained for one release so an existing `except` clause still
  imports. Nothing raises it.

### Fixed

- **A migration step that raised surfaced as a bare `ext_hook failed`.** The read path ran the
  identity migration outside the ext-hook's `try`, so an exception there reached `ormsgpack`
  with no identity and no cause, and `serde.tolerate_unresolved()` raised instead of
  degrading. The migration step now runs inside the `try`. A transform that raises, or returns
  a non-dict, raises `ValueError("Cannot revive <module>.<qualname>: TransformFields raised
  <Type>: ...")` with a remedy, and degrades to `UnrevivedIdentity` under
  `serde.tolerate_unresolved()`.

- **An `init=False` dataclass field now round-trips through `NamespaceAwareSerde`.**
  Closes [#172](https://github.com/cadance-io/langgraph-events/issues/172). The encoder wrote
  every `dataclasses.fields()` name of an event. The constructor rejected an `init=False` field
  on read with `Cannot revive ... unexpected keyword argument`. The encoder now writes only
  fields with `init=True`. An `init=False` field is rebuilt by `__post_init__` on read. A
  checkpoint written before this fix still carries the field and still fails to revive: settle
  or abandon such a thread. `assert_all_baselined_revive` agrees: its placeholder helper gives
  an `init=False` field no placeholder. A `@backfill` on an `init=False` field is refused at
  serde construction with the existing "has no field" message.

- **`abandon()` / `aabandon()` refuse a thread whose settled history cannot revive.**
  Closes [#170](https://github.com/cadance-io/langgraph-events/issues/170).
  `abandon(config, require_interrupt=False)` on a thread whose settled history named a deleted
  class re-serialized the `events` channel with a literal `UnrevivedIdentity` in it. After that a
  strict `get_state()` returned the placeholder in the log with no error, and
  `unrevivable_threads()` stopped reporting the thread. `NamespaceAwareSerde` now never stores a
  placeholder. A write that holds an `UnrevivedIdentity` raises `ValueError` naming the identity
  and the tombstone remedy. `abandon()` and `aabandon()` refuse first, with a clearer message.
  They walk the log the settle rewrites and raise `ValueError` naming the thread and the
  qualnames. The message points at the tombstone recovery in `docs/event-migrations.md`. A
  thread whose only unrevivable identity is its pending interrupt still settles as before. That
  is the documented delete-first recovery.
- **A pydantic payload nested inside a class no longer revives silently as a raw `dict`.**
  Closes [#167](https://github.com/cadance-io/langgraph-events/issues/167). The LangGraph
  serializer stores a pydantic payload by `__name__` and revives it with one `getattr` on the
  module. A model nested inside a class, or defined inside a function, never resolves that way.
  Every failure path there returns the dump dict with no error. `NamespaceAwareSerde` now walks
  every event field annotation in its scope, generic arguments included. It raises `ValueError`
  at construction on a model that does not resolve. The message names the event field and the
  model and states the remedy. Pydantic v1 and v2 models are both covered. A model nested inside
  another model is not affected: pydantic re-validates it from the dump itself. A model held
  behind `Any` or an untyped container is not reachable from an annotation and is not checked.

- **The retirement docs' step 4 sweep could never fail.** It compared
  `type(e).__qualname__` against `"EventClass"` (a placeholder inside a string literal, which
  never equals a real qualname). The snippet therefore always computed `unsafe == []`. It
  green-lit the delete regardless of what the store held. Now binds `RETIRING = EventClass`
  and compares `type(e).__qualname__ == RETIRING.__qualname__`. Verified against a store with
  a genuinely unsafe answered thread, which the snippet now reports.

- **`write_baseline` raised `AttributeError` on a `str` path.** Every sibling gate
  (`assert_all_baselined_cover`/`_resolve`/`_revive`/`_handlers_cover`) already accepts
  `Path | str`. `write_baseline` was the one outlier, and the retirement docs' own workflow
  printed a bare string. Now accepts `Path | str` and coerces, matching its siblings.

- **`Cannot revive`'s remedy misdirected on a field-shape `TypeError`.** When the identity
  resolved to a live class (including a tombstone already carrying `@migrate_from`) but
  construction failed on a field mismatch, the message still said to map the identity onto a
  tombstone with `@migrate_from(...)`, naming the class that already **is** the tombstone. Now
  says the target class does not declare the field the stored payload carries, naming the
  field.

- **The nested tombstone recipe silently no-oped when the checkpointer already carried a
  `NamespaceAwareSerde`** (e.g. reused from an earlier graph in the same process).
  `from_namespaces(...)`'s auto-wiring deliberately skips rebuilding one that is already there
  (see `api.md`), so the tombstone never entered scope, with no error or warning. Documented
  inline in the recipe, not only in a table three documents away.

- **`Abandoned.discarded` recorded the leaf class name, not the qualname.** `"ApprovalRequested"`
  when the class was still live, but `"Order.ApprovalRequested"` (the qualname) once it was
  deleted. The same field changed shape under the exact axis a retirement changes. A check
  written before the deletion (`match with in or .split(", ")`) could stop matching after it.
  Always the qualname now, live class or not: unambiguous under nesting and stable across the
  deletion (closes part of [#164]).

- **The published `@migrate_from` retirement recipe did not work.** It printed a module-level
  tombstone class and claimed `EventGraph.from_namespaces(...)` would collect it. That method
  has no `events=` kwarg and never reaches a module-level class, so the recipe recovered
  nothing, silently. Replaced with a nested-in-`Namespace` recipe (the one
  `from_namespaces(...)` actually wires up) as the primary path, and the module-level form as a
  separate, complete, hand-built-serde alternative. The tombstone in both was field-free,
  correct only when the retired class also had no fields, and the alternative's
  `EventGraph([...])` call dropped the inline `Order.Approve` command it needs, tripping
  `OrphanedEventWarning`. Both snippets now carry the retired class's fields (with an inline
  comment saying why) and register every handler they need. Both were verified end to end,
  warning-free, across a real process restart against persisted checkpoint bytes (closes part
  of [#164]).

- **Two coverage-gate messages had no remedy line, and two had a grammar/count mismatch.**
  `assert_all_baselined_resolve`/`assert_all_baselined_revive` named the broken identity but not
  the fix. Both now end with the same remedy line `MigrationCoverageError` already had.
  `MigrationCoverageError`/`HandlerCoverageError` said "1 identity ... are neither" and "1
  ... handler no longer resolve" regardless of count. The verb now agrees ("is"/"resolves" for
  one, "are"/"resolve" for more than one).

- **`GraphState.interrupted` was `None` on a first pause.** `get_state().interrupted` read only
  the event log, and an `Interrupted` joins the log only on resume. A thread paused for the
  first time therefore reported `is_interrupted=True` with `interrupted=None`. The published
  `docs/control-flow.md` example crashed on this (`AttributeError` reading `.order_id`). Now
  falls back to the snapshot's pending interrupt payload when the log has none yet (closes part
  of [#164]).

- **`on_unresumable="halt"` re-armed the thread it was supposed to retire.** The policy appended
  its terminal `Unresumable(Halted)` event with a single `update_state` call. That call re-ran
  routing against the checkpoint's stale `_pending` state. Routing then rescheduled the
  already-paused node. A later `resume()` call then passed the pending check. It ran for real
  and wrote the retired `Interrupted` identity back into the event log.

- **A halted thread stopped dispatching events.** The same `update_state` call left `_cursor`
  behind the appended terminal event. The event then re-entered the *next* run's pending window.
  This tripped the `Halted` dispatch gate without an error. A later `invoke()` on the same
  thread appended its event but did not dispatch it. No handler fired, and no error was raised.

Both defects are fixed by a three-superstep clear/append/clear write. The write clears pending
tasks, appends the terminal event with `_cursor` and `_pending` reset, then clears again. This
replaces the single `update_state` call. A halted thread now ends with nothing scheduled and no
stale pending state. Any completed sibling write from a fanned-out superstep survives.

## [0.28.0] - 2026-08-28

### Removed

- **Namespace subclassing** — `class Child(Base)` where `Base` is a `Namespace` now raises
  `TypeError`. Deprecated in 0.27.0 with a one-minor-version grace period, removed here.

  Only reducers ever inherited. Nested commands and events did not, which left a child namespace
  quietly incomplete: `EventGraph.from_namespaces` skipped its inherited inline handlers, and its
  inherited events fell outside a serde's scope and bled across engine lifetimes
  ([#157](https://github.com/cadance-io/langgraph-events/issues/157)).

  Declare each namespace independently. To share a reducer, declare it free-standing — with no
  owning namespace — and pass it via `reducers=[...]`. A reducer declared on the old parent stays
  bound to that parent and folds nothing for anyone else.

  Composing a non-`Namespace` mixin (`class Task(Namespace, Auditable)`) is unaffected.

## [0.27.0] - 2026-08-28

### Added

- **Warnings anchor at your code, not the library's.** Every warning the library raises now
  computes its own `stacklevel` by walking out to the first frame outside the package, instead of
  carrying a hand-counted number. Twelve call sites carried six different values, and each was
  correct only for the exact call depth it was written at — two had already gone stale and pointed
  at library internals or at the importing module's `import` line.

- **`NamespaceAwareSerde(events=[...])`** — event classes that live outside every namespace
  (module-level `IntegrationEvent`s, framework `SystemEvent`s) now reach the serde's scope. Without
  them those identities resolved by import and so were shared between two engine lifetimes of one
  module — the bleed #150 fixed for namespaced events. `@migrate_from` on such a class was also
  silently ignored; it is now collected ([#155](https://github.com/cadance-io/langgraph-events/issues/155)).

  `EventGraph.from_namespaces` fills `events=` in automatically from the graph it builds, so the
  auto-wired path needs no change. The serde is now wired after graph construction rather than
  before — the loose events are only knowable once handlers' subscriptions and return types have
  been parsed.

### Changed

- **Namespace subclassing is deprecated** — `class Child(Base)` where `Base` is a `Namespace` now
  emits a `DeprecationWarning`. Only reducers ever inherited; nested commands and events do not, so
  a child namespace is quietly incomplete: `EventGraph.from_namespaces` skips its inherited inline
  handlers, and its inherited events fall outside a serde's scope and bleed across engine lifetimes
  ([#157](https://github.com/cadance-io/langgraph-events/issues/157)). Declare each namespace
  independently and share reducers via `reducers=[...]`. Behaviour is unchanged for one minor
  version.

- **The inline-outcome-coverage error no longer contradicts itself** — coverage is decided by class
  identity but was reported by `__name__`, so two distinct same-named classes produced "declares
  return type `Placed` but does not cover outcome(s): `Placed`", advice already satisfied. Colliding
  names are now qualified, and a `<locals>` qualname is called out as the usual cause — a class
  defined inside a function whose string annotation resolved elsewhere
  ([#151](https://github.com/cadance-io/langgraph-events/issues/151)).


- **A serde handed two engine lifetimes now raises instead of binding silently** — the scope map is
  keyed by `(module, qualname)`, which two lifetimes of one module share, so
  `NamespaceAwareSerde(namespaces=[first.Trading, second.Trading])` used to bind every shared
  identity to whichever came last and make revival depend on argument order. It now raises
  `ValueError`, matching `EventGraph`, which rejects the same mistake at graph build. Give each
  lifetime its own serde.

  Migration-validation diagnostics also stopped saying "importable": with scope-first resolution a
  class reachable only through `namespaces=` is live too, so a chain terminus, an `AddField`
  target, and a shadowing rename source now all say "by this serde's namespace scope or by import".

### Fixed

- **`NamespaceAwareSerde` now resolves event identity through its own `namespaces=` scope** before
  falling back to a module import. The read path built the `(module, qualname)` map on the encode
  side already (`legacy_write`'s `oldest_historic`) but never consulted the scope on the way back
  in, so a namespace whose qualname carries `<locals>` — the normal shape for in-process
  behavioural tests, notebooks, and REPL work — could be checkpointed and never revived, and two
  engine lifetimes of one module silently shared their classes: once lifetime 2 existed, lifetime
  1's serde revived into lifetime 2's classes
  ([#150](https://github.com/cadance-io/langgraph-events/issues/150)).

  ```python
  def lifetime():
      class Trading(Namespace):
          class Place(Command):
              sym: str
              class Placed(DomainEvent):
                  sym: str
      return Trading

  T = lifetime()
  serde = NamespaceAwareSerde(namespaces=[T])
  serde.loads_typed(serde.dumps_typed(T.Place.Placed(sym="AAPL")))   # was ValueError
  ```

  Migration validation and the test gates ask the same "does this identity reach a live class?"
  question, so they now answer it the same way: `@migrate_from` / `@backfill` on a function-local
  class no longer fails serde construction as a dead-end chain or an unresolvable `AddField`
  target, `assert_all_baselined_resolve` and `assert_all_baselined_revive` resolve scope-first, and
  the shadowing guard sees a rename source that is still live *in scope* — an error that an
  import-only probe could not detect. `revivable_identities()` and
  `assert_all_baselined_cover` are unchanged: both were always keyed on the namespace walk rather
  than on imports, and widening them to count whatever happens to be importable would weaken the
  gate. `assert_all_baselined_handlers_cover` is untouched — handler names are graph topology, not
  event identity.

  Events reached by no namespace walk — module-level `IntegrationEvent`s, framework
  `SystemEvent`s — still resolve by import, unchanged.

## [0.26.0] - 2026-08-28

### Changed

- **Namespace names are scoped to the graph, not the process** — `Namespace` no longer keeps a
  process-global registry, so redefining a name a previous namespace used is valid. This lets one
  process run several independent engine lifetimes in sequence: run a scenario, end it, and start a
  fresh one that resumes the same checkpointed log, with no subprocess and no file hand-off
  ([#148](https://github.com/cadance-io/langgraph-events/issues/148)).

  ```python
  importlib.reload(app.trading)          # lifetime 2 redefines Trading
  second = app.trading.Trading
  saver.serde = NamespaceAwareSerde(namespaces=[second])
  graph = EventGraph([second.Place], checkpointer=saver)
  graph.get_state(config).events.latest(second.Place.Placed)   # lifetime 1's log, lifetime 2's class
  ```

  The uniqueness guard moves to where ambiguity actually causes harm. Two *different* namespaces of
  the same name reaching one graph is still a `TypeError`, now naming both classes with their
  modules — reducer discovery and `graph.namespaces()` group by name, so within a graph the name
  must resolve to one class. Subscribed *and* produced event types are checked, so a handler
  emitting another lifetime's class is caught too. Nested events carry a `__namespace_cls__` stamp
  alongside `__namespace__`, namespace-scoped reducers match on that class rather than the name,
  and `NamespaceModel.Namespace` gains a `cls` field (absent from `to_dict()` / `json()`, so
  `schema_version` is unchanged).

  Lifetimes are **sequential, not concurrent**: checkpointed events are keyed by
  `(__module__, __qualname__)` and resolved by import, so two lifetimes of the same module share
  that identity. Namespaces must be importable at module scope
  ([#150](https://github.com/cadance-io/langgraph-events/issues/150)).

  The only behaviour lost is the import-time `TypeError` on a duplicate namespace name. Code that
  worked before had at most one class per name, so nothing that passed starts failing — unless it
  deliberately asserted on that error.

## [0.25.1] - 2026-08-27

### Changed

- **`EventGraph.compiled` is about five times cheaper** — LangGraph read the source of every
  node function at compile time to look for nested graphs. An EventGraph node never holds one,
  so every node now declares no dependencies and the read is skipped. A consumer that builds a
  fresh `EventGraph` per test, or per schema change, sees compile drop from ~11 ms to ~2 ms for
  ten handlers (~50 ms to ~10 ms for thirty). No API change.

## [0.25.0] - 2026-08-24

### Added

- **Declarative retry with exponential backoff (`RetryPolicy`)** — declare `retry=RetryPolicy(...)`
  next to `raises=`, either as a class attribute on a `Command` or via `retry=` on `@on(...)`, and
  the framework re-invokes the handler in place with full-jitter exponential backoff. With a policy
  declared, `HandlerRaised` fires only once the retry budget is spent — or once the run's
  `deadline=` cuts the backoff short (below) — so catchers stop counting attempts and re-emitting
  commands and become pure escalation handlers. A handler with no `retry=` is unaffected —
  `HandlerRaised` still fires on its first raise.

  ```python
  class Ask(Command):
      raises = (RateLimitError,)
      retry = RetryPolicy(max_attempts=3, base_delay=0.1, max_delay=10.0)
  ```

  `max_attempts` counts the initial call. Delay before retry *n* is `base_delay * 2 ** (n - 1)`
  capped at `max_delay`; `strategy="constant"` uses `base_delay` as that ceiling every time instead
  of doubling it. `jitter` is orthogonal to `strategy` and applies to whichever ceiling the strategy
  computes — with `jitter=True` (the default) the wait is sampled uniformly from `[0, ceiling]`, so
  `strategy="constant"` still varies per retry unless you also pass `jitter=False`. `on=` narrows
  which exceptions retry and must overlap `raises=`; `respect_retry_after=True` prefers a
  server-supplied `exception.retry_after` (clamped to `[0, max_delay]`, so a skewed clock cannot
  produce a negative wait).

  Declaring `retry=` without `raises=`, or an `on=` entry disjoint from `raises=`, is a `TypeError`
  at graph construction — such a policy could never fire. Overlap in either direction is live:
  `on=(OSError,)` against `raises=(ConnectionResetError,)` retries, because scope is decided at
  runtime by `isinstance(exc, on)`.

  Retries run inside the handler node: they consume no `max_rounds` budget and write no checkpoint
  between attempts. **Retried handlers must be idempotent** — the handler re-runs from the top,
  including any `emit_custom` it fired before raising.

  The backoff is **deadline-aware**: the policy reads the run's `deadline=` before every wait and
  refuses to start a backoff that would land on or past it, giving up even with attempts left.
  Nothing is clamped — spending what is left of the budget on an attempt that probably cannot
  finish either only delays the pause — so instead of sleeping through the soft boundary and into
  the caller's hard cancellation, the run returns to the router, which emits `RunPaused` at the
  first round boundary past the deadline. A run with no `deadline=` is unaffected, and the deadline
  is read once per handler node, not per event.

  `graph.namespaces()` surfaces the policy: a `retry` field on `NamespaceModel.CommandHandler` and
  `.Policy`, a `retry` object in `.to_dict()`, and a `retry xN` annotation in `.text()`. A policy
  that actually emits (`observe="emit"`, the default) also contributes a first-class
  `NamespaceModel.Edge` of `kind="retry"` from the handler's subscribed events to `HandlerRetried`,
  so a reactor on `HandlerRetried` no longer renders as a source with nothing producing it.
  Mermaid draws that edge as a finely dotted cyan arrow, distinct from the grey dashed `raises`
  escalation, and `to_dict()`/`json()` carry it beside the `raises` one; `.text()` keeps reporting
  the policy as the `retry xN` annotation above and grows no edge of its own.
  `observe="log"`/`"silent"` never write the event to the log and so get no edge: the diagram
  tracks what the log will contain, not what was merely declared. Pure additions, so
  `SCHEMA_VERSION` is unchanged — no existing field is removed, renamed, or given a new meaning,
  and consumers that switch on `Edge.kind` should already treat an unrecognised kind as opaque.

  Not to be confused with `langgraph.types.RetryPolicy`, which re-runs an entire LangGraph node.

- **`HandlerRaised.abandoned_for_deadline`** — a new `bool` field on the existing event, `True`
  only when a `RetryPolicy` still had attempts left but the next backoff would have landed on or
  past the run's `deadline=`. It is `False` for an exhausted attempt budget, an out-of-`on=`
  exception, and a handler with no policy, so operators (and catchers) can tell "ran out of time"
  from "ran out of tries" without inferring it from timestamps. Defaults to `False`, so existing
  catchers and serialized logs are unaffected.

- **`HandlerRetried`** — a `SystemEvent` emitted before each backoff wait, carrying `handler`,
  `source_event`, `exception`, `attempt` (1-based, the call that failed) and `delay_seconds`. Part
  of the anomaly set the reflection surface reports. A deadline give-up emits none — no wait
  happened. Suppress it with `RetryPolicy(observe="log")` for a `WARNING` carrying the exception's
  type and message (not its frames) instead, or `observe="silent"` for neither.

  Its `exception` is the live instance — `@on(HandlerRetried, exception=SomeError)`
  isinstance-matches it and field injection still hands it over typed — but its **traceback is
  detached**, along with those of its `__cause__`/`__context__` chain and any `ExceptionGroup`
  members. A traceback pins the failing attempt's frame and every local on it, and the `events`
  channel is append-only, so a breadcrumb that kept one would hold whatever the handler was working
  on for the rest of the run, once per attempt: with a 5 MB response body in scope and
  `max_attempts=3` that is 15 MB stranded rather than 5 MB. Only the terminal `HandlerRaised` keeps
  its traceback — that is the one you debug from — so the framework retains at most one live
  traceback per failing invocation.

### Changed

- **BREAKING: a concrete `Command` may not be subclassed.** `class Ask(Command)` is unchanged —
  that is how a Command is declared. `class Child(Ask)`, where `Ask` is a declared Command, now
  raises `TypeError` at class creation, naming both classes. One Command is one intent, with its
  own handler, outcomes and node identity; a subclass is a second intent wearing the first one's.
  Share what two commands have in common through a helper function or a shared policy object
  (`retry: ClassVar = SHARED_POLICY`), and declare the second command independently.

  `raises`, `invariants`, `retry` and `previously` are still read off the command class — but never
  from a parent Command, so the documented asymmetry between them is gone: `previously` was read
  from the class's own `__dict__` precisely because the other three were MRO-inherited, and with no
  parent Command to inherit from all four read the same way. The `Command.handle()` privacy rule
  loses its parent-Command case for the same reason: an outcome is private to exactly the one
  Command it is nested under.

  Untouched: `Namespace` subclassing (child domains still inherit parent reducers via the MRO),
  `DomainEvent` subclassing another `DomainEvent` (refining an event keeps its namespace and
  `__command__`), and `Interrupted` / `IntegrationEvent` / `Halted` subclassing. One narrow shape
  changes with it: a module-level `class Hybrid(Command, SomeStampedDomainEvent)` used to be
  admitted by the same scaffolding — it now gets the ordinary "must be nested inside a Namespace"
  rejection.

- **BREAKING: `retry` is now a reserved name.** Two shapes that worked before now fail:

  - `@on(SomeEvent, retry=...)` no longer registers a **field matcher** — `retry=` is a named
    keyword on `@on()`, so a non-`RetryPolicy` value raises `TypeError`. A handler matching on an
    event field literally named `retry` must be rewritten; there is no positional escape hatch,
    the same way `node_name`/`previously` are reserved.
  - A `Command` declaring an annotated `retry` **field** (e.g. `retry: int = 0`) raises `TypeError`
    at class creation. `retry` joins `_RESERVED_MODIFIERS` alongside `raises`/`invariants`/
    `previously`, so a policy can never become a dataclass field serialized into every checkpoint
    — but the guard cannot tell a policy from a payload field of the same name. Rename the field.

### Fixed

- **Removing a `Command`'s `raises` or `invariants` no longer leaves the old contract enforced.**
  `@on()` stamped `_raises` and `_invariants` onto the handler function only when the value was
  non-empty. Because `EventGraph(...)` re-stamps every inline `Command` handler from its class
  attributes on each build, deleting a declaration between two builds in the same process left the
  earlier stamp in place: the second graph kept turning the removed exception into `HandlerRaised`
  instead of letting it propagate, kept evaluating the removed invariant, and kept demanding a
  catcher for a type nobody declares. Both are now stamped unconditionally, matching `previously`
  and `retry`. `node_name` stays conditional on purpose — it has no class-level declaration surface,
  so an unconditional stamp would erase an explicit `@on(node_name=...)` pin rather than refresh it.

- **Legend diagram taught the wrong colour for four arrow kinds.** The hand-written "Diagram
  vocabulary" legend — rendered into `docs/patterns.md` and the top of every
  `examples/*.graph.md`, and the key readers use to decode all the other diagrams — numbered its
  `linkStyle` directives one short of the edges they described. Mermaid counts edges from 0 in
  declaration order, including the invisible entry `==>` seed and *each hop* of a chained
  `A -.-> B -.-> C` line, so the legend declares ten edges (0–9) — but `raises` grey was pinned
  to 1, `scatter` purple to 2 and ownership grey to 3. The plain `-->` return arrow therefore
  wore `raises` grey, `(raises)` wore `scatter` purple, `scatter` wore ownership grey, and the
  ownership `-.-` arrow was left unstyled. Indices are now correct and pinned by a test that
  recovers every legend edge in mermaid's own order and asserts the style landing on it is the
  constant the renderer uses for that edge kind. Only the legend was affected — the per-example
  diagrams resolve their indices in `MermaidFlowchart.render`, which counts seeds and chained
  hops correctly by construction, and were always right.

- **A field-shape mismatch on revive now names the class and the field.** `NamespaceAwareSerde`
  revives a checkpointed event by calling the live class with the stored payload verbatim. An
  `Event` is a frozen dataclass, so a stored key the class has since dropped, or a required field
  the class has since gained with no `Migration.add_field`, raises `TypeError` out of `__init__`.
  That type was missing from the ext-hook's `except` clause, so nothing reached the error channel
  and ormsgpack's generic `ValueError: ext_hook failed` — no module, no class, no field, and a
  `__cause__` of `None` — was all the caller saw. The clause now catches `TypeError` alongside
  `ImportError` and `AttributeError`, and records `Cannot revive <module>.<qualname>: TypeError:
  <message>. The class may have been renamed or removed, or its fields may have changed, since the
  checkpoint was written.`

  This is a diagnostic change only. The revive still raises, and a payload that revives today is
  unaffected. A named added-field mismatch is fixed with `Migration.add_field`. An extra stored key
  reaches no absorber at all, because `__init__` rejects every keyword the class does not declare.

## [0.24.0] - 2026-08-23

### Added

- **AG-UI message passthrough (`AGUI_EXTRAS_KEY`)** — a mapping under the reserved
  `additional_kwargs["langgraph_events.agui"]` key on a LangChain message becomes extra top-level
  fields on the AG-UI message in `MessagesSnapshot`. AG-UI models set `extra="allow"`, so a client
  can now receive structured data the protocol does not declare — a `{"failure": {"retryable":
  true}}` hint on a failure notice, for instance. Nothing else in `additional_kwargs` crosses the
  wire, so provider metadata and internal state stay on the backend. `agui_messages_to_langchain`
  and `detect_new_tool_results` mirror it: the extra fields an inbound AG-UI message carries are
  collected back under the same key.

  The key is package-qualified on purpose. `additional_kwargs` is a shared namespace that
  LangChain provider integrations also write into, and there is no opt-in and no version gate, so
  a plain `"agui"` would have started forwarding a consumer's existing key silently. **Check
  `additional_kwargs` for prior use before adopting this.** Read the constant, not the literal.

- **`AGUI_EXTRAS_MAX_BYTES`** — a size cap on the extra fields one inbound AG-UI message may
  carry, 8 KiB of JSON. Inbound extras are unvalidated client input: they enter
  `additional_kwargs`, flow through `add_messages` into the checkpoint, and are served back out on
  the next `MessagesSnapshot` — to every client on that thread, not only the one that sent it.
  Without a cap a client could grow a thread's checkpoint without bound. Extras over the cap, or
  extras that do not encode as JSON, are dropped with a `WARNING` naming the message; the message
  itself still converts. The trust boundary is documented in `docs/agui.md` and on
  `collect_inbound_extras`.

### Changed

- **`BaseMessage.name` now reaches the AG-UI message.** `agui_messages_to_langchain` already read
  `name` inbound, but the outbound mapper dropped it, so a named message did not round-trip.
  AG-UI declares `name` on `UserMessage`, `AssistantMessage` and `SystemMessage`. Its
  `ToolMessage` declares no `name`, so tool messages are unchanged. This changes the wire payload
  for every existing consumer, which is why it is filed here rather than under `Fixed`.

### Fixed

- **`ToolMessage.status` and AG-UI `ToolMessage.error` now map in both directions.** A tool result
  the client marked as failed reached the model as a success, because every conversion path
  dropped the field. `detect_new_tool_results` and `agui_messages_to_langchain` now set
  `status="error"` when the AG-UI `error` is truthy, and `MessagesSnapshot` now sends `error` when
  the LangChain status is `"error"`. The outbound `error` is always truthy: an errored tool
  message with empty content sends the literal `"error"` instead, because an empty string is
  falsy and a client writing `if (msg.error)` would read the failure as a success. Truthiness is
  the one rule that governs the field in both directions, so a client that initialises
  `error: ""` on every tool result reports no failure. Only *presence* maps: the error text does
  not come back, because LangChain's `ToolMessage` has no field for it and `content` is where a
  tool's failure reason belongs. This is ag-ui issue #2226, whose upstream fix covered only the
  inbound half of `ag_ui_langgraph`.
- **A bad extras mapping no longer poisons a thread.** `MessagesSnapshot` is rebuilt from the
  **checkpointed** message list on every `connect()`. A collision or a non-mapping value used to
  raise `ValueError` inside that build. The raise escaped the adapter's async generator into the
  consumer's HTTP handler and never became a `RunError`, so one bad value broke every later
  connect on that thread until someone edited the checkpoint. The build now degrades instead: a
  non-mapping value is dropped whole, a non-string key or an entry naming a declared AG-UI field
  drops that entry only, and each cause warns once per message class.
- **A `ToolMessage` with block content no longer breaks the stream.** The `tool` branch of the
  snapshot mapper passed list content straight to AG-UI, which declares `content: str`, so the
  pydantic `ValidationError` surfaced as a `RunError` and killed the connect stream. It now
  degrades to `""`, matching the `system` branch, and logs a `WARNING` naming the tool call
  because the content is lost.
- **`detect_new_tool_results` carries message extras.** The two inbound paths disagreed:
  `agui_messages_to_langchain` gained both the error status and the extras, while
  `detect_new_tool_results` gained only the status, so a consumer routing frontend tool results
  through it lost the extra fields the client sent.

## [0.23.1] - 2026-08-22

### Fixed

- **`Event` and `HandlerReturn` are now re-exported, not merely importable.** Both were imported
  into the package namespace under a `# noqa: F401` but never re-exported, so a consumer running
  mypy with `no_implicit_reexport` (which `strict = true` implies) got
  `Module "langgraph_events" does not explicitly export attribute "Event"` — despite `Event`
  being annotated in four places across the docs and `HandlerReturn` being a documented handler
  return type. `Event` joins `__all__`; `HandlerReturn` re-exports through an explicit
  `as` alias, staying out of `__all__` as intended so `import *` is unchanged.

## [0.23.0] - 2026-08-22

### Added

- **Reflection** — a deterministic, agent-harnessable query surface over the
  event log. `graph.reflect(log)` returns a `Reflection` bundling the run's
  `EventLog` with the graph's `NamespaceModel` and reducers: `context()`
  (bounded prompt card), `overview()`, `event(i)`, `evidence(i)` (verdict-free
  join of explicit links, owning command, static-edge candidates, forward
  face), `schema()`, `state()` (reducer projections — the long-promised
  `reduced_state`), and `.log`. Facts only; correlation is the querying
  agent's job.
- **`query_log` tool** — `Reflection.tool()` returns a framework-agnostic
  `QueryTool` (one dispatch tool for ReAct loops) mirroring `EventLog`'s query
  functions (`filter`/`select`/`latest`/`first`/`has`/`count`/`after`/`before`)
  plus `overview`/`list`/`get`/`evidence`/`state`/`schema`. Event types are
  addressed by name; the description embeds the vocabulary grouped by
  namespace; errors return guidance strings the agent can self-correct from.
- **`Reflection` handler injection** — annotate a handler parameter with
  `Reflection` to receive an enriched mid-dispatch snapshot, mirroring
  `EventLog` injection.
- `examples/reflection_agent.py` — an offline ReAct-style diagnosis loop
  ("why was this order cancelled?") driven entirely through `query_log`.
- **Event constructors are now visible to type checkers.**
  `Event.__init_subclass__` applies `dataclasses.dataclass(frozen=True)`, but
  nothing told a type checker that — and the package ships `py.typed`, so every
  consumer had to silence `call-arg` on every event construction. `Event` now
  carries `@dataclass_transform(frozen_default=True)`, so an event's generated
  `__init__` is visible, its fields keep their declared types, an unknown or
  mistyped keyword is rejected, and assignment is refused. Pinned by
  `tests/test_event_typing.py`, which the mypy gate now checks.
- **CI runs the test suite on every supported Python** (3.11, 3.12, 3.13), and
  the release workflow gates on the same matrix. Both previously ran a single
  interpreter, so version-specific breakage was invisible.

### Changed

- `EventGraph.namespaces()` now builds the `NamespaceModel` once and caches
  it (handler metadata is immutable after construction); repeated calls no
  longer rebuild or re-emit pattern warnings.

### Removed

- **BREAKING: Python 3.10 is no longer supported.** The minimum is now 3.11.
  Nothing supported 3.10 in practice — ruff already targeted `py311`, CI never
  ran it, and 43 tests fail there — so the declaration was a claim nothing
  checked. **Existing 3.10 installations keep working and nothing breaks at
  runtime**: `requires-python` means pip and uv simply will not offer this
  version to a 3.10 environment, so a 3.10 user stays on 0.22.0 rather than
  receiving a broken upgrade.

### Fixed

- **`__set_name__` rejections are asserted portably.** Python 3.12 stopped
  wrapping exceptions raised in `__set_name__`, so the nesting-rule tests —
  which asserted `RuntimeError` and read `__cause__` — failed on 3.12 and 3.13.
  They now assert the exact shape each interpreter produces. The library's
  behaviour is unchanged; only the tests were version-bound.

## [0.22.0] - 2026-06-14

### Added
- **`FoldReducer` — a third built-in channel shape for accumulating state** (#111). Where `Reducer` appends and `ScalarReducer` takes the last write — both projecting an event in isolation — `FoldReducer` left-folds each matching event into a single state object whose next value depends on the prior state (counters, merging dicts, re-derived cursors). Each event owns its transition through `fold(self, state)` (mirroring `MessageEvent.as_messages()`), so callers supply only the channel `name`, the `event_type(s)`, and a `default_factory`; pass an explicit `fold=` for events that don't carry the method. A `fold` returning the new `RESET` sentinel clears the channel back to `default_factory()`, `SKIP` leaves it unchanged, and any other value — including `None` — becomes the new state. The base handles the streaming path, the channel-merge path (including the contributions-vs-pre-folded-state duality on `update_state`/replay, via a private wrapper so the fold state may itself be a `list`), and seed/replay — removing ~60 lines of error-prone per-channel `BaseReducer` plumbing. `FoldReducer` is **generic over its state type `S`** (inferred from `default_factory`), so `reducer.empty`/`reducer.seed(...)` are typed rather than `Any`; pin `FoldReducer[StateType](...)` to have mypy flag a `default_factory`/`fold` shape disagreement.
- **`BaseReducer` is now public** (#111). Bespoke reducers must subclass it; it was previously reachable only via the private `langgraph_events._reducer`. Exported alongside the existing `Reducer`/`ScalarReducer`.
- **`Foldable` protocol** (#111). A `@runtime_checkable` structural type for events carrying a `fold(self, state)` method; it types `FoldReducer`'s event argument without `Any`. Satisfied structurally — events must not inherit it.

### Changed
- **A reducer's `event_type` annotation is widened to `type | types.UnionType | tuple[type, ...]`** (#111). Passing an `A | B` union or a tuple of types already worked at runtime (`isinstance` accepts both) but was mistyped, forcing a `# type: ignore[assignment]` at every multi-type reducer. Type-only change.

## [0.21.0] - 2026-06-13

### Added
- **The reserved-modifier guard now covers all three `Command` class-level modifiers** (#105). Declaring `raises` or `invariants` as an annotated dataclass field (missing `ClassVar`) raises at class creation with the same `ClassVar`-steering message as `previously`: an annotated `raises: tuple = (...)` silently became a frozen field serializing exception classes into every checkpoint payload while routing kept working, and `invariants: dict = {...}` died inside dataclasses with advice ("use `default_factory`") that would silently disable invariant enforcement — a factory field has no class attribute for the framework to read. PEP 563 string annotations are judged by dataclasses' own ClassVar resolution, never a framework heuristic, so working spellings (including module-level `ClassVar` aliases) are unaffected.
- **Reserved-node collisions rejected at build** (#105). A `previously=` alias or a handler node name (an explicit `@on(node_name=...)` pin, or a function literally named after the node) claiming a reserved graph node — the framework's `__seed__`/`__router__` or LangGraph's `__start__`/`__end__` — now fails at `EventGraph(...)` construction with a framework message naming the claimant. Before, all four built cleanly and died at first compile/invoke with an error that never named the declaration that smuggled the name in (``Node `__seed__` already present.``).

### Changed
- **Breaking (pathological):** a Command declaring a genuine event *field* named `raises` or `invariants` now errors at class creation (#105) — such a field already silently collided with the modifier reads, so no working class is affected.
- **Inline-command handler names elided across every namespace rendering** (#107, #108). An inline `Command.handle()` is identified by its command — the method name (`handle`, the positional `handle_2`/`handle_3` dedup suffix, or even a deliberate rename like `place`) carries no information and the suffix churned snapshots on reorder. So inline names are now dropped everywhere they were redundant: mermaid edge labels (causation/raises markers like `-->|"[chain]"|` and `-.->|"(raises)"|` remain), the side-effect footer (lists the command), reactor-hub nodes (anonymous dot keyed by command qualname, preserving the fanout-concentration layout), the text view's `(handlers: …)` suffix and causal-notes `via`, the JSON `commands.*.handlers` field (now `[]` for inline-only commands — recoverable from the top-level `command_handlers[].inline`), and the build-time `raises=` coverage error (names the command, not `handle_2`). Free `@on(...)` reactors and external `@on(SomeCommand)` handlers keep their function names everywhere. Also dedupes identical `(raises)` edges from a multi-exception `raises=(E1, E2)`. Render/report-only: node identity and checkpoint-resume keys are untouched; the JSON `handlers` shape change and a one-time mermaid snapshot regeneration are the only downstream effects. The `NamespaceModel` JSON `schema_version` bumps `2` → `3` for the changed-meaning of `commands.*.handlers`.

## [0.20.0] - 2026-06-11

### Added
- **Inline `Command` nodes can declare historic node names — `previously: ClassVar = (...)`** (#103). Mirrors the existing `raises`/`invariants` class-level modifiers: `_expand_command_handlers` now forwards the attribute into the same alias machinery as `@on(previously=...)`, so a checkpoint paused under a renamed command node (e.g. the `Persona/Story/Scenario.Persist` → `EntityLifecycle.Persist` consolidation) resumes instead of degrading per `on_unresumable`. Deliberately **not** MRO-inherited — a historic node name identifies exactly one class; a subclass must not capture its parent's checkpoints. The handler coverage gate picks the aliases up automatically. Note: renaming a command class is *both* renames at once — pair `previously` with `@migrate_from` and a namespace-aware serde so the checkpointed payload revives as the new class (see the new docs warning).
- **New validation guards** (fail early, never at first production read): `@on(previously=...)` accepts only a str or sequence of non-empty str — non-string/whitespace names (previously died as a baffling LangGraph `add_node`/compile error) and exhaustible iterables like generators (silently empty on the second graph build) are rejected at decoration, with the error voiced as the spelling the user wrote (`@on()` vs `Command 'X'`); alias collision/duplicate errors now name the claimant by its checkpoint identity (command qualname), naming both claimants for a duplicate; declaring `previously` as an annotated dataclass field on a `Command` (missing `ClassVar`) raises at class creation — it would otherwise silently serialize into every checkpoint payload while aliasing appeared to work.

### Fixed
- **Docs prescribed an unwritable recovery** for pre-#97 positional checkpoint names: `@on(previously="handle_N")` "on that command's handler" cannot be expressed for an inline method (the inferring path rejects `self`-only signatures). The class attribute is the supported spelling.

## [0.19.0] - 2026-06-11

### Added
- **Origin-scoped backfill — `@migrate_from(..., backfill={field: default})`** (#101). When N event classes collapse into one surviving class, each origin can now pin its own value for a required field the old payloads never carried (e.g. a discriminator), applied before the rename. Precedence: payload value > origin fill > class-global `@backfill`. Hand-authored `AddField` keyed on a historic identity is now accepted and origin-scoped — the escape hatch for per-origin `default_factory`. See the ["Consolidating N classes into one"](docs/event-migrations.md#consolidating-n-classes-into-one) recipe.
- **New validation guards** (all before first production read): duplicate `(identity, field)` fills and fill field names that don't exist on the live class raise at serde construction; a duplicated origin qualname, an empty/mutable `backfill=` value, and `backfill=` on a multi-qualname chain raise at decoration; `legacy_write=True` with origin-scoped fills raises at construction (consolidations cannot ride legacy writes).

### Changed
- **`assert_all_baselined_revive` now exercises back-fills instead of masking them with placeholders.** Fields covered by an `AddField` get the real injected value instead of a `None` placeholder — a broken fill fails in CI, and `__post_init__` validation on a back-filled field now passes the gate (previously it needed `assert_all_baselined_resolve`).

## [0.18.0] - 2026-06-08

### Fixed
- **Inline `Command.handle()` nodes now have a stable, order-independent checkpoint identity** (#97). Inline command handlers were registered as graph nodes named after the method (`handle`) and then de-duplicated **positionally** (`handle`, `handle_2`, …) by their order in `EventGraph(handlers=[...])`. Because several `Command.handle()` methods are real pause points (they return `Interrupted` / AG-UI `FrontendToolCallRequested`), a checkpoint could pause *inside* one of these positionally-named nodes — so reordering `handlers=[...]` silently remapped which command each `handle_N` dispatched to, with nothing in the baseline/coverage tooling able to detect it (the baseline stores a reorder-invariant sorted set of names). Inline command-handler nodes are now keyed by the command's `__qualname__` (e.g. `Order.Place`) — the same stable identity used elsewhere for command privacy and return contracts — so the node a paused checkpoint resumes into never depends on registration order. `graph.handler_names`, the resume gate, and `write_baseline`'s `handlers` list all record these qualname identities. The human-readable handler label shown in choreography / mermaid / `HandlerRaised`/`InvariantViolated` diagnostics is unchanged (still the method name).

### Changed
- **Inline command handler baselines must be regenerated once after upgrading** (#97). A pre-#97 baseline recorded inline command handlers by their positional `handle`/`handle_N` names, which no longer resolve to a live node — so `assert_all_baselined_handlers_cover` will (correctly) raise `HandlerCoverageError` until you run `write_baseline(graph, BASELINE)` to re-record the qualname identities. A checkpoint that was paused inside an inline command handler under the old positional name before the upgrade will not resume afterward (the old name was order-dependent and cannot be reconstructed safely); recover a specific in-flight checkpoint by adding `@on(previously="handle_N")` to that command's handler, or set `EventGraph(on_unresumable="halt"|"warn")` to degrade gracefully.

## [0.17.0] - 2026-06-08

### Fixed
- **`aresume()` / `astream_resume()` no longer crash against async-only checkpointers** (#95). The `on_unresumable` resume-pending gate introduced in 0.15.0 read checkpoint state through the **synchronous** `get_state`, which `AsyncPostgresSaver` (and any async-only checkpointer) rejects from the running event loop — raising `asyncio.InvalidStateError` before any policy (`raise`/`warn`/`halt`) could run, and taking down every async resume (including the library's own `AGUIAdapter` SSE path). The async resume gate and the async `on_unresumable` policy arms now read and write checkpoint state exclusively through the async API (`aget_state`/`aupdate_state`), matching how `ainvoke()`-based flows already behave. The sync `resume()`/`stream_resume()` paths are unchanged.

### Added
- **`EventGraph.aget_state(config)` — async sibling of `get_state()`.** Reads event-level thread state through the async checkpointer API, so deployments on async-only checkpointers can inspect a thread's state and interrupt status from within the event loop without tripping `InvalidStateError`.

## [0.16.0] - 2026-06-08

### Added
- **`assert_resume_recovers(before, after, *, seed, resume_with)` — handler-recovery test helper.** The behavioral analog of `assert_all_baselined_revive` for handlers: it invokes `before` to pause a thread, resumes `after` on the same checkpoint, and asserts a `Resumed` was emitted (real recovery, not a silent drop or `halt`), collapsing the hand-rolled interrupt→rebuild→resume dance into one call. Both graphs must share one checkpointer. Exported from `langgraph_events.serde` / `langgraph_events.serde.migrations`. The `docs/event-migrations.md` "Testing your migrations" chapter now covers **both** tracks — a "Handler coverage gate" and "Testing handler recovery" section sit alongside the event gates.

## [0.15.0] - 2026-06-08

### Added
- **Handler evolution — alias recovery + CI coverage gate.** Handlers now evolve under the same model as events. `@on(node_name="stable_id")` pins a **stable node identity** decoupled from the Python function name, so renaming/moving the function never breaks an interrupted checkpoint. `@on(previously="old_node")` (str or tuple) declares historic node names; the graph registers an **alias node** per name so a thread paused inside a renamed handler (via `Interrupted`) re-enters it transparently on `resume()`. `assert_all_baselined_handlers_cover(graph, baseline_path)` (exported from `langgraph_events.serde` / `langgraph_events.serde.migrations`) is the handler analog of the event coverage gates: it asserts every baselined handler node name is still live or alias-covered, raising the new `HandlerCoverageError` otherwise. `HandlerCoverageError` and `MigrationCoverageError` are now siblings under a shared `CoverageError(AssertionError)` base (catch both with `except CoverageError`), each with its own structured `.uncovered`. `write_baseline` now records handler node names — baseline files bump to **v2** while older **v1** baselines still load (their handler set is treated as empty). A colliding alias is rejected at graph build. See [Handler renames](docs/event-migrations.md#handler-renames).
- **`EventGraph(on_unresumable=...)` — runtime resume policy.** `resume()` on a thread that is not awaiting input (paused handler renamed/removed, thread already finished, or a double-resume) no longer silently no-ops. `on_unresumable="raise"` (default) raises the new `UnresumableError`; `"warn"` emits a `UserWarning` and leaves the log unchanged; `"halt"` appends a terminal `Unresumable(Halted)` event and finalizes the thread. The trigger keys on the checkpoint having no scheduled work, so a legitimate `pre_seed`-before-resume (e.g. `AGUIAdapter`'s `FrontendStateMutated`) and a Phase-1 `@on(previously=...)` alias both resume normally. Applies to `resume`/`aresume`/`stream_resume`/`astream_resume`. `Unresumable` and `UnresumableError` are exported from `langgraph_events`.

### Changed
- **`resume()` raises on a non-resumable thread (behavior change).** Resuming a thread that is not awaiting input previously did nothing silently; it now raises `UnresumableError` by default. Opt into `EventGraph(on_unresumable="halt")` or `"warn"` to keep it non-fatal.

## [0.14.0] - 2026-06-08

### Added
- **`assert_all_baselined_resolve(serde, baseline_path)` — resolution-only coverage gate** (#92). A rename-aware reachability check that proves every baselined identity still resolves to a live `Event` class **without constructing** it (no `__init__`/`__post_init__`). It is the gate to reach for when a full-graph baseline contains events `assert_all_baselined_revive` can't placeholder-construct — anything with construction-time validation (e.g. agui's `FrontendToolCallRequested`, which rejects an empty `name` in `__post_init__`), framework `SystemEvents`, or module-level `IntegrationEvents`. Such a baseline now passes with no filtering, and still fails loudly when any identity is renamed/removed without a covering migration. `revive` remains the stronger constructability gate for placeholder-tolerant events. Exported from `langgraph_events.serde` and `langgraph_events.serde.migrations`. See [Event migrations](docs/event-migrations.md#coverage-gates).

### Changed
- **Coverage gates unified into one free-function family (breaking)** (#92). The three baseline-coverage checks now share one signature — `gate(serde, baseline_path)` — and one error base. `NamespaceAwareSerde.assert_covers(baseline_path)` is **removed**; use `assert_all_baselined_cover(serde, baseline_path)` (exported from `langgraph_events.serde` / `langgraph_events.serde.migrations`), which has the identical set-membership semantics. `MigrationCoverageError` now subclasses **`AssertionError`** (was `ValueError`) so all three gates raise a single catchable base, while it keeps its structured `.uncovered` tuple. `revivable_identities()` is unchanged. **Migration**: replace `serde.assert_covers(BASELINE)` with `assert_all_baselined_cover(serde, BASELINE)`; if you caught `MigrationCoverageError` as a `ValueError`, catch `AssertionError` (or the class itself) instead.

## [0.13.0] - 2026-05-31

### Added
- **`AGUIAdapter(on_unmapped=...)` policy for events with no AG-UI mapping** (#90). A keyword-only `on_unmapped: Literal["warn", "ignore", "raise"]` knob controls what happens when an event reaches `FallbackMapper` (or `InterruptedMapper`'s non-serializable branch) without implementing `AGUISerializable`. `"warn"` (default) keeps today's once-per-class `UserWarning` then drops — **non-breaking**. `"ignore"` silently drops, the off-switch for apps that are mostly internal orchestration events. `"raise"` raises the new `UnmappedEventError` (a `TypeError` subclass) naming the offending class, turning the dev-lint into a hard CI gate. The policy applies to both fallback sites; serializable events and `InterruptedWithPayload` are unaffected.

## [0.12.0] - 2026-05-28

### Fixed
- **`RunPaused` is now emitted at most once per `/run`** (#88). Pre-fix, the router re-emitted `RunPaused` on every router invocation while `time.monotonic() >= deadline`, so any parallel handlers still in flight when the deadline expired could each fan-in and trigger another emission. Each instance carried a fresh `elapsed_seconds`, defeating id-based dedup in any reducer projecting `RunPaused` into a downstream channel (e.g. inline pause-notice messages accumulated one entry per emission instead of one per pause). The router now tracks a `_run_paused_emitted` flag on the state; late fan-ins past the deadline drain cleanly without re-emitting. The seed resets the flag for each fresh `/run` so subsequent runs on the same `thread_id` work normally.

### Changed
- **`RunPaused` no longer has a default AG-UI wire mapping** (breaking — #88). The class no longer implements `agui_event_name` / `agui_dict()`, so `FallbackMapper` skips it (one-time warning) instead of emitting `CustomEvent(name="interrupted", value={"kind": "soft_timeout", …})`. The previous default collided on the wire with HITL `Interrupted` events (same `name="interrupted"`, discriminated by `value.kind`) and forced every client to branch on the discriminator. Apps that want a pause signal on the wire register a custom mapper and choose the shape themselves:
  ```python
  from ag_ui.core import CustomEvent, EventType
  from langgraph_events import RunPaused

  class PauseMapper:
      def map(self, event, ctx):
          if not isinstance(event, RunPaused):
              return None
          return [CustomEvent(
              type=EventType.CUSTOM,
              name="run.paused",
              value={"elapsed_seconds": event.elapsed_seconds},
          )]

  adapter = AGUIAdapter(graph, seed_factory=..., mappers=[PauseMapper()])
  ```
  For an inline message-channel pause notice, see the reducer recipe in `docs/control-flow.md#surfacing-the-pause-inline`.

## [0.11.0] - 2026-05-25

### Fixed
- **Mermaid v11 pipe-label bracket/brace quoting**: `NamespaceModel.mermaid()` now wraps any pipe-edge label containing `[`/`]` or `{`/`}` in double quotes, so the `[chain]` / `[orchestrate]` causation suffix renders under `mermaid@11.x` instead of tripping the node-shape parser (`SQE`/`SQS` expected error). Braces are covered defensively for the same class of bug (diamond/hex node-shape literals); no current emitter produces them. Labels without these chars are unchanged. Affected example snapshots (`supervisor`, `error_recovery`, `expense_approval`) and `docs/patterns.md` regenerate with quoted causation labels; no other diagrams change. (closes #85)

### Added
- **Per-call soft-timeout via `deadline=` kwarg + `RunPaused(SystemEvent)`** — every graph entry point (`invoke`, `ainvoke`, `resume`, `aresume`, `stream_events`, `astream_events`, `stream_resume`, `astream_resume`) and `AGUIAdapter.stream` now accept `deadline: float | None = None`, an absolute `time.monotonic()` reference. When the router observes a wall-clock time past the deadline between dispatch rounds, it emits `RunPaused(elapsed_seconds=…)` (a new `SystemEvent`, **not** a `Halted` subtype) and the run terminates cleanly through the existing finalize path. The cursor advances past `RunPaused` so a fresh `/run` on the same `thread_id` excludes it from `new_events` and continues from the LangGraph checkpoint — resume is implicit, not via `Command(resume=...)`. On the AG-UI side, `RunPaused` maps to `CustomEvent(name="interrupted", value={"kind": "soft_timeout", "elapsed_seconds": …})` via the existing `FallbackMapper`, sharing the wire vocabulary with HITL pauses (discriminated by `value.kind`). Closes #83.

## [0.10.0] - 2026-05-23

### Added
- **Required `ScalarReducer` values via handler type annotations** — when a handler declares a reducer parameter whose type annotation rejects `None` (e.g. `strategy: str`), the framework raises `ReducerNotSetError` at injection time if the channel value is `None`. Use `str | None` / `Optional[str]` / `Any` / `object` (or omit the annotation) to opt out and keep the legacy permissive behavior. `ReducerNotSetError` is a `ValueError` subclass exported from `langgraph_events`; the precondition raise sits outside the `raises=` catch boundary, so a broad `raises=ValueError` declaration cannot silently swallow it. Note: handlers previously receiving `None` through a non-`None`-typed parameter and handling it internally will now raise at injection — widen the annotation to opt out.
- **`NamespaceModel.Edge.causation`** — a causal-role axis alongside `kind`: `intent` (a command emits its own outcome), `react` (a reactor emits a fact), `orchestrate` (a reactor emits a command — a saga move), `chain` (a command emits another command), or `None` (`raises`/`framework`/boundary-crossing edges). Surfaces in `text()`, `to_dict()`/`json()` (additive — no schema bump), and `mermaid()` (`orchestrate` bold, `chain` dashed-warning; `intent`/`react` unchanged, so no diagram churn). The `supervisor`, `error_recovery`, and `expense_approval` example diagrams now mark their orchestration edges.
- **`CommandChainWarning`** — emitted at `namespaces()` time for every `chain`-causation edge (an inline `Command.handle()` returning another `Command`). Filter via `warnings.filterwarnings("ignore", category=CommandChainWarning)`.
- **Event migration story for `NamespaceAwareSerde`**: the `@migrate_from(*old_qualnames)` decorator lets consumers rename or relocate event classes without invalidating existing checkpoints. `EventGraph.from_namespaces(Persona, checkpointer=MemorySaver())` auto-wires a `NamespaceAwareSerde` scoped to exactly those namespaces — no manual serde construction and no namespace-tuple double-threading. A user-supplied `NamespaceAwareSerde` (custom `migrations=`/`legacy_write=`) passed via `MemorySaver(serde=...)` always wins (the opt-out). Old `(module, qualname)` is rewritten to the current identity in memory on read; the wire format is unchanged so rolling deploys with prior library versions keep working. `AddField(module=..., qualname=..., field=..., default=...)` covers new required fields on existing events; `Migration.rename(...)` / `Migration.add_field(...)` are single-op sugar over the raw `Migration(operations=(...))` form, with `name` optional everywhere. Hand-authored `Migration` lists for cross-module renames or composite operations flow through the serde's `migrations=` kwarg and compose with the decorator-driven collection. A `legacy_write=True` flag makes new code emit payloads under the oldest historic qualname for the rollout window — scope-symmetric with the read path, so out-of-scope decorated classes are NOT relabelled. `detect_changes(graph, baseline_path)` + `write_baseline(graph, path)` (under `langgraph_events.serde.migrations.detect`) provide a suggestion engine for pre-commit hooks; the baseline file is versioned and a mismatch raises at read time. Reducer projections are intentionally not migrated — events are the truth and projections re-derive. See [Event migrations](docs/event-migrations.md). (closes #70)
- **Pre-deploy migration confidence surface** — close the loop *before* a deploy instead of discovering a missing migration on the first production read. `synthesize_legacy_payload(module, qualname, kwargs)` (exported from `langgraph_events.serde` / `langgraph_events.serde.migrations`) builds the exact `(format, bytes)` a prior release would have written, so a CI test can assert it still revives under the current migration table without importing private wire-format symbols. `NamespaceAwareSerde.assert_covers(baseline_path)` raises `MigrationCoverageError` (exported from `langgraph_events.serde.migrations.detect`, `.uncovered` lists the offending identities) if any identity in the baseline is neither still live nor covered by a rename migration. `NamespaceAwareSerde.revivable_identities()` exposes the read-only union of live + migration-source identities for custom coverage rules. See [Event migrations](docs/event-migrations.md). (closes #70)
- **`assert_all_baselined_revive(serde, baseline_path)`** (exported from `langgraph_events.serde` / `langgraph_events.serde.migrations`) — pushes a synthesized legacy payload for every baselined identity through the real ext-hook and asserts it revives to an `Event`, filling required fields of the resolved live class with placeholders. Zero per-event maintenance: a new `@migrate_from` plus a regenerated baseline is covered with no new test code. `python -m langgraph_events.serde.migrations <module:factory> <baseline>` exits non-zero when topology diverges, making a forgotten migration a build failure rather than a production read error.
- **`@backfill(field, *, default=… | default_factory=…)`** (exported from `langgraph_events.serde` / `langgraph_events.serde.migrations`) — the class-scoped, auto-collected sibling of `@migrate_from` for the "added a now-required field" case. The back-fill value lives on the class, not in a remote `migrations=` list, and is picked up by the same namespace walk — so `EventGraph.from_namespaces(NS, checkpointer=MemorySaver())` covers it with zero manual serde wiring. Composes with `@migrate_from` on the same class (rename first, then back-fill on the resulting identity); stacked decorators accumulate; reuses the `AddField` mutable-default guard (not a forked rule). For cross-module relocations or composite operations, the hand-authored `Migration` / raw `AddField` escape hatch remains in `serde.migrations`. See [Event migrations](docs/event-migrations.md#adding-a-required-field).
- **`Migration.rename(to=<class>)` / `Migration.add_field(target=<class>)`** — the live (post-rename / AddField target) identity may now be passed as the class object; module/qualname are derived from it, so an IDE rename moves with the code instead of silently breaking a string. The string forms remain for the cross-module case; fully backward compatible.
- **`replay_reducer(reducer, events)`** (exported from `langgraph_events.serde`) — names the recovery pattern for cases where a reducer's projection function or output shape changed and the cached channel value is stale. Reads the migrated event log, re-runs the reducer's projection via `BaseReducer.seed`, and returns the rebuilt value for the caller to write back through the checkpointer. Pairs with the empirically-mapped reducer-state matrix in `docs/event-migrations.md`.

### Changed
- **`IntegrationEvent` placement is now enforced (breaking)**. An `IntegrationEvent` nested inside a `Namespace` or `Command` raises `TypeError` at class creation — it crosses a context boundary by definition. Symmetric with the existing `Command` / `DomainEvent` nesting rules; `SystemEvent` is unaffected (`Halted` subclasses may still nest for locality). **Migration**: move any nested `IntegrationEvent` to module level.
- **`write_baseline` refuses silent regression (breaking)**: `write_baseline(graph, path)` now raises `BaselineRegressionError` (exported from `langgraph_events.serde.migrations.detect`; `.removed` lists the dropped `(module, qualname)` identities) when *path* already exists and the new snapshot would drop identities the old baseline recorded — overwriting them away would make `detect_changes` / `assert_covers` permanently blind to a forgotten migration. The previously prose-only rule ("commit the baseline alongside the migration, never after") is now enforced. Pass `write_baseline(graph, path, allow_removed=True)` for intentional deletes. The check compares baseline ↔ topology only; it never inspects the serde — coverage stays with `assert_covers` / `assert_all_baselined_revive`. **Migration**: if a regenerate legitimately drops identities, pass `allow_removed=True`; otherwise author the `@migrate_from` / `@backfill` / `Migration` first, then regenerate.
- **Top-level `langgraph_events.serde` surface narrowed (breaking)**: raw `RenameEvent` and `AddField` are no longer re-exported from `langgraph_events.serde`. The common path is decorator-first (`@migrate_from`) plus `Migration.rename` / `Migration.add_field` sugar. The raw operation constructors remain importable from `langgraph_events.serde.migrations` for the rare composite multi-op `Migration`. **Migration**: change `from langgraph_events.serde import RenameEvent, AddField` to `from langgraph_events.serde.migrations import RenameEvent, AddField`.
- **`NamespaceAwareSerde.dumps_typed` no longer falls through to `JsonPlusSerializer.dumps_typed` on `MsgpackEncodeError`**. The fallback was a no-op in the default config (upstream re-raised the same error) and, with the parent's binary-fallback kwarg enabled, would silently emit unsafe-binary bytes that bypass the migration table. The encode error now propagates at the source. `ormsgpack.MsgpackEncodeError` is a `TypeError` subclass, so existing `except TypeError:` handlers continue to catch it; the only user-visible diff is that the `UserWarning` no longer fires before the raise.
- **Scatter must enumerate concrete event types**. Return annotations of the form `-> Scatter`, `-> Scatter[Any]`, `-> Scatter[Event]`, `-> Scatter[DomainEvent]`, `-> Scatter[IntegrationEvent]`, `-> Scatter[SystemEvent]`, and `-> Scatter[T]` (TypeVar) are now rejected at `EventGraph` construction with a `TypeError`. These shapes contributed no usable types to the privacy graph, so the v0.9.0 `enforce_command_privacy()` check passed silently and the leak was only caught at runtime — turning the previous build-time `CommandPrivacyError` into something developers could paper over by widening the annotation. **Migration**: replace `-> Scatter` with `-> Scatter[Event1 | Event2 | ...]` enumerating the concrete events you scatter. The error message points at the right form (and steers away from demoting the offending `Command` to `DomainEvent`/`IntegrationEvent`, which would silently lose privacy guarantees).
- **NamespaceModel JSON schema bumped to v2**. `CommandHandler.has_untyped_scatter` and `Policy.has_untyped_scatter` are removed (the represented condition is now impossible at build time). The "Scatter handlers: …" footer in mermaid output and the bare `Scatter` token in text output are both gone for the same reason. Consumers reading `to_dict()` must update.

### Fixed
- **Scatter return-type parser**: `Scatter[A | B]` now extracts both `A` and `B` as scatter targets, matching the behavior of the equivalent `Scatter[A] | Scatter[B]` form. Previously the Union argument was rejected by an `isinstance(..., type)` check and silently dropped, so `info.scatter_types` came back empty — orphan-warning detection and choreography diagrams missed those targets entirely. (closes #66)

## [0.9.0] - 2026-05-07

### Added
- **CommandPrivacyError**: new exported exception class (subclass of `TypeError`). Raised at `EventGraph` construction when a handler emits a `DomainEvent` it isn't allowed to emit. Two symmetric rules enforce that *outcomes nested inside a `Command` are private to that Command's inline `handle()`*:
  1. An inline `Command.handle()` may only return events nested under that same Command (or a parent Command, via inheritance) — not sibling/namespace-level events, not another Command's private outcomes.
  2. Any non-inline handler (`@on(...)` reactor) is forbidden from emitting a Command-private event. The owning Command's `handle()` is the single canonical producer; recovery and observer reactors emit namespace-level sibling events instead.
- **Class-level `invariants` and `raises` on `Command`**: declare invariants and catchable exceptions for an inline `handle()` directly on the Command class (e.g. `invariants: ClassVar = {Inv: predicate}`, `raises: ClassVar = (RateLimitError,)`). The framework forwards them to the synthesized `@on(Cmd)` wrapper, honoring inheritance via `getattr` so a child Command picks up a parent's declarations. Closes a gap where modifiers were only available on the external `@on(Cmd, ...)` form — prerequisite for the privacy migration above, since recovery patterns that previously rode on external `@on(Cmd, ...)` declarations now live on the Command class itself.
- **Domain-named inline handlers**: a Command's inline handler can now be named after its verb (`place`, `ship`, `submit`, …) instead of the generic `handle`. The framework picks up the sole public method in the class body. To preserve the "one intent, one handler" semantic, declaring more than one public method on a Command raises `TypeError` at class creation; underscore-prefix helpers to opt them out of the count.

### Changed
- `@on(Cmd) -> Cmd.Outcome` patterns are no longer allowed. A Command's nested outcomes must be produced by `Cmd.handle()` only. Tests, examples, and docs that previously relied on the external `@on(Cmd) -> Cmd.Outcome` form now use inline `handle()` (with class-level `invariants` / `raises` where needed). Recovery patterns that produced nested outcomes from outside (`@on(InvariantViolated) -> Cmd.Rejected`, `@on(HandlerRaised) -> Cmd.Rejected`) emit namespace-level events instead — for example, `Order.Place.Rejected` becomes `Order.Rejected` in the canonical `examples/order.py`.

### Fixed
- **Inline-handle outcome-coverage messages**: single-outcome Commands no longer report duplicate outcome names (`Done, Done`) in the missing-outcomes error — the synthesized `Outcomes` alias is excluded from the walk over nested DomainEvents. Bare `-> Scatter` on a Command's inline handler is now rejected up front with a message pointing at `Scatter[…]` or dropping the annotation, instead of falling through to a confusing `(no types)` coverage error. (closes #73)

## [0.8.0] - 2026-05-05

### Fixed
- **serde**: `NamespaceAwareSerde` no longer silently degrades non-event payloads (Pydantic models, plain dataclasses, project types) to `dict` on `langgraph-checkpoint>=4.0.3`. The fallback for ext codes the namespace-aware serde doesn't own previously dispatched through the *module-level* `_msgpack_ext_hook` from `langgraph.checkpoint.serde.jsonplus`, which 4.0.3 rebound to a strict hook (`_create_msgpack_ext_hook(allowed_modules=None)`). That bypassed both `LANGGRAPH_STRICT_MSGPACK` and the `JsonPlusSerializer` constructor's `allowed_msgpack_modules` argument, so every checkpointed non-event value came back as a `dict` (with a logged `Blocked deserialization of <module>.<name>` warning) and downstream code blew up with `AttributeError` when it called methods on the supposed instance. The fallback now routes through the parent's *per-instance* `_unpack_ext_hook`, so the constructor-level allowlist and `LANGGRAPH_STRICT_MSGPACK` work as documented for non-event payloads passing through `NamespaceAwareSerde`. (#68)

### Added
- **agui**: `agui_messages_to_langchain(messages, *, drop_invalid_tool_calls=False) -> list[BaseMessage]` — public helper at `langgraph_events.agui` for converting AG-UI protocol messages to LangChain `BaseMessage` instances. Mirrors the existing internal LangChain→AG-UI direction. Handles `UserMessage` (string and multimodal content with the `url > data > id` priority cascade), `AssistantMessage` (with optional `tool_calls`, parsing `function.arguments` JSON), `SystemMessage`, and `ToolMessage`. `ReasoningMessage` and `DeveloperMessage` are skipped with a DEBUG log; `ActivityMessage` and unknown roles raise `ValueError`. With `drop_invalid_tool_calls=True`, tool calls whose `function.arguments` fail to JSON-parse are dropped (WARNING-logged); if all of an `AssistantMessage`'s tool calls are dropped, the message itself is dropped. Removes the need to depend on `ag-ui-langgraph` for this utility.
- **agui**: `merge_frontend_messages(input_data, checkpoint_state, *, reducer_name="messages", drop_invalid_tool_calls=True) -> tuple[BaseMessage, ...]` — high-level helper for `ResumeFactory` implementations. Reads existing messages from `checkpoint_state["reducers"][reducer_name]`, converts `input_data.messages` via `agui_messages_to_langchain`, and merges via langgraph's `add_messages` (id-based dedup). Defensive default for malformed tool-call JSON; pass `drop_invalid_tool_calls=False` for strict parity with upstream.
- **agui**: `extract_resume_input(input_data) -> Any` — pulls resume input from `RunAgentInput.forwarded_props["command"]["resume"]`. If the value is a string, attempts `json.loads` (returns the decoded JSON value — dict, list, scalar — on success; the raw string on `JSONDecodeError`). Dicts/lists/numbers pass through unchanged. Returns `None` if absent or falsy.

## [0.7.0] - 2026-05-05

### Added
- **DomainPatternWarning**: new exported warning class. Emitted at `EventGraph.namespaces()` time when 2+ events in the same namespace fan out (via 2+ distinct reactor handlers) to identical target sets — typically a sign that a shared abstraction was missed (a common base event or a single reactor on a common subscription would collapse them). Detection is exact-set-equality only; subset/superset overlaps don't qualify. Silence via the standard warnings filter: `warnings.filterwarnings("ignore", category=DomainPatternWarning)`. The warning fires once per pattern at construction time; renderers (`mermaid()`, `text()`, etc.) do not re-emit.
- **NamespaceModel.mermaid(namespace_order=…)**: new keyword controlling how namespace subgraph clusters are sequenced. Pass `"alphabetical"` to preserve the legacy alphabetical order (useful for snapshot-pinned consumers). Defaults to `"affinity"` — see Changed.
- **NamespaceModel.mermaid(reactor_hub_min=…)**: new opt-in keyword (default `None`) for hub-style fanout rendering. When set to an integer `N`, any `(source, handler)` pair producing `≥ N` solid-or-scatter targets is rewritten as `Source --> Hub --> {targets}` — the handler name moves from being repeated on every fanout edge to a single label on the hub node (small circle, `:::hub` styling), placed inside the source's subgraph. Useful for tracing in large graphs where the same handler-name label clutters the area around high-fanout sources. Invariant-gated reactors are not hubbed (the invariant chain already concentrates dispatch); `raises` edges are not hubbed (single error path). Per-target arrow style (solid vs scatter) is preserved on the `Hub --> Target` edges. No default behavior change — leave unset for the existing flat fanout output.

### Changed
- **mermaid**: subgraph clusters now sort by inter-namespace edge affinity by default (greedy nearest-neighbor) instead of alphabetically. Heavily-connected namespaces land adjacent in the rendered diagram, substantially shortening the long crossing arrows that dominate multi-namespace graphs (Definition→Persona/Story/Scenario in real usage). Affinity counts solid + scatter + framework reaction edges plus invariant chain edges; ownership-fill `-.- ` arrows and `raises` edges don't contribute. Ties break alphabetically. **Default rendered output changes for any consumer with multi-namespace graphs** — pass `mermaid(namespace_order="alphabetical")` to opt out for snapshot stability.

## [0.6.2] - 2026-05-04

### Fixed
- **mermaid**: `render_mermaid_choreography` no longer collapses cross-namespace events that share a leaf class name. Previously, a project with sibling namespaces (e.g. `Persona.Approve.Approved`, `Story.Approve.Approved`, `Scenario.Approve.Approved`) emitted a single mermaid node for all three, merging their incoming/outgoing edges. The renderer now detects leaf-name collisions across the model and escalates only the colliding classes to qualname-based node IDs (`Persona_Approve_Approved`, …); display labels stay terse since the surrounding subgraph cluster already conveys namespace context. Non-colliding diagrams render byte-identically. (#62)

## [0.6.1] - 2026-05-04

### Fixed
- **serde**: `NamespaceAwareSerde` now preserves namespace identity for `Event` instances nested inside `langgraph.types.Interrupt` (the dataclass LangGraph wraps every interrupted value in before checkpointing). Previously, every namespaced `Interrupted`/`InterruptedWithPayload` subclass round-tripped through a checkpointer would silently decode back as `Interrupt(value=None, id=...)` because LangGraph's generic dataclass branch (`EXT_CONSTRUCTOR_KW_ARGS`) recurses into a hardcoded `_msgpack_default` and bypassed our namespace-aware `default=`. `Interrupt` is now intercepted directly under a dedicated ext code so the wrapped value re-enters our encoder. Note: this fix applies to checkpoints written *after* the upgrade — checkpoints already persisted under v0.6.0 still decode their nested events as `None` (same risk profile as before). (#60)

## [0.6.0] - 2026-05-04

### Added
- **EventGraph**: `services=` kwarg for dependency injection in two forms. (1) `services=[chat_model, session_factory]` — type-keyed; handler params resolve by their type annotation via an MRO walk (a base-class annotation matches a registered subclass instance), with exact-type match preferred over subclass match. (2) `services={"primary_chat": a, "backup_chat": b}` — name-keyed; handler params resolve by name. The mapping form allows multiple instances of the same type. Inline `Command.handle(self, chat_model: BaseChatModel)` and external `@on(...)` handlers share the same mechanism. Resolution order: reducer name → framework type (`EventLog` / `RunnableConfig` / `BaseStore`) → service. Eliminates the closure-factory pattern downstream projects use today to shuttle services into handlers.
- **serde**: new opt-in `langgraph_events.serde.NamespaceAwareSerde` — a `JsonPlusSerializer` subclass that keys `Event` identity by `(__module__, __qualname__)` instead of `(__module__, __name__)`. Drop-in for any LangGraph checkpointer that accepts `serde=` (e.g. `MemorySaver(serde=NamespaceAwareSerde())`). Two namespaces with sibling-named events (`Persona.Approve.Approved`, `Story.Approve.Approved`) now round-trip distinctly; non-event payloads encode exactly as the default serde.
- **InterruptedWithPayload[PayloadT]** (in `langgraph_events.agui`): new generic base for HITL with a discriminated frontend payload. Subclasses implement `interrupt_payload(self) -> PayloadT` and inherit from `Interrupted`. The AG-UI `InterruptedMapper` recognises it directly — no `agui_dict()` override needed. Eliminates the project-local "shim base" pattern downstream HITL projects use today to break import cycles between sibling namespace modules.
- **on_namespace_finalize(cls, callback)**: public hook that schedules a callback to fire once the enclosing Namespace's `__init_subclass__` finishes (after `_stamp_nested_namespace` and `_attach_command_outcomes`). Useful for class decorators that need to call `typing.get_type_hints()` against forward references to siblings inside the same in-progress Namespace body — those references can't resolve while the class body is evaluating, but resolve cleanly at finalize time. The callback receives `(cls, namespace_cls)` so decorators can resolve siblings via `vars(namespace_cls)` without touching private state. Re-exported at `langgraph_events.on_namespace_finalize`.

### Changed
- **EventGraph**: handler params with no injection source now raise `TypeError` at graph construction (previously crashed at first dispatch with a missing-keyword error). Two services of the same exact type are rejected at construction. A handler param annotated as a class that matches multiple registered services is rejected at construction with both candidate type names in the message. Resolution prefers an exact-type service match over subclass matches, so `services=[BaseChatModel(), Anthropic()]` cleanly resolves a `param: BaseChatModel` to the base instance. Annotations equal to `object` are skipped — they would otherwise silently match every registered service.
- **agui**: `FrontendToolCallRequested` (previously top-level `langgraph_events.FrontendToolCallRequested`) now lives in `langgraph_events.agui` alongside `FrontendStateMutated`. Update imports to `from langgraph_events.agui import FrontendToolCallRequested`. **The top-level alias still resolves**, but emits a `DeprecationWarning` per access pointing at the new path; it will be removed in a future release. The class itself is unchanged.

### Fixed
- **on_namespace_finalize**: callbacks registered after the enclosing Namespace has already finalized now fire immediately rather than dangling in the registry forever. Previously a decorator applied post-hoc to an already-bound class was a silent no-op.
- **EventGraph**: variadic handler params (`*args` / `**kwargs`) are no longer flagged as unclaimed at graph construction.
- **serde**: `NamespaceAwareSerde.dumps_typed` now warns when an unencodable payload forces fallback to the upstream serializer (which uses leaf-name identity, collision-prone for nested events). `loads_typed` now raises a clear `ValueError` naming the missing class when a checkpoint references an Event class that has been renamed or removed, rather than the opaque `ValueError("ext_hook failed")` from upstream. Imports of LangGraph private helpers are now guarded with a clear `ImportError` if upstream renames them.

## [0.5.2] - 2026-04-30

### Added
- **agui**: `AGUIAdapter(include_reducers=...)` validation — malformed values (anything other than `bool | list[str]`) now raise `TypeError` at construction instead of silently producing empty snapshots at runtime.

### Fixed
- **agui**: `AGUIAdapter.connect()` and the streaming `StateSnapshotEvent` path no longer leak the EventGraph-internal `events` audit log to clients. The audit log is graph-internal and was causing O(history) wire bloat on every client `Send` via `RunAgentInput.state` round-trip. The strip set is now derived from `_internal._BASE_FIELDS` (single source of truth across all four projection sites) rather than hardcoded; future internal channels propagate automatically. `_extract_frontend_state` also strips internal keys as defense-in-depth against stale-client echo.
- **agui**: Resume-time frontend state now flows through `FrontendStateMutated` instead of bypassing dispatch via `apre_seed(raw_state)`. The adapter computes per-reducer contributions from the FSM event (preserving `fn` semantics — transformations, `SKIP`) and writes them to channels via `apre_seed` *before* the resume's domain dispatch, then injects FSM as a seed to `astream_resume` so it appears in the output stream and the persisted audit log. Reducers that subscribe to `FrontendStateMutated` see the same contract on resume as on the non-resume path; reducers that subscribe to backend domain events are no longer clobbered by stale frontend snapshot keys. `@on(FrontendStateMutated)` *handlers* still do not fire on resume — `Command(resume=...)` carries one value and seeds dispatch out-of-graph; use `@on(Resumed)` for resume-time side effects.

### Changed
- **agui**: `AGUIAdapter.__init__` validates the `messages` reducer eagerly (raises `ValueError` immediately, before any other setup).
- **EventGraph**: `stream_resume` and `astream_resume` now accept a `seeds: list[Event] | None = None` kwarg. Seeds are dispatched alongside the resume in the same step — used by `AGUIAdapter` to route `FrontendStateMutated` through reducers on resume. Power users can plumb their own resume-time companion events through this hook.

## [0.5.1] - 2026-04-24

### Added
- `AGUIAdapter` now emits a new built-in `FrontendStateMutated` event (an `IntegrationEvent`, exported from `langgraph_events.agui`) as the first event of each run when `RunAgentInput.state` carries non-empty client-owned state. The dedicated `messages` key is filtered out (driven by `MessagesSnapshotEvent` / `TextMessageEvent`). Reducers mirroring client-driven channels subscribe to it like any other event — e.g. `ScalarReducer(event_type=FrontendStateMutated, fn=lambda e: e.state.get("focus", SKIP))` — and handlers can optionally `@on(FrontendStateMutated)` to react. On resume, the adapter writes the filtered state directly to reducer channels via `graph.apre_seed` before calling `astream_resume` (LangGraph's `ainvoke` on a pending-interrupt thread would consume the interrupt); in the idiomatic state-key-equals-channel-name pattern the values flow through identically to the non-resume path. `FrontendStateMutated` is not echoed back to the client — its downstream reducer changes surface via the usual `StateSnapshotEvent` path. Works with or without a checkpointer on the non-resume path.

## [0.5.0] - 2026-04-22

### Added
- Event taxonomy: `Namespace`, `Command`, `DomainEvent`, `IntegrationEvent`, `SystemEvent`. `Namespace` subclasses act as namespaces for nested commands and outcomes, encoding the `Domain.Command.Outcomes` pattern (`Order.Place.Placed`) directly in Python's class structure. Class-creation enforcement: `Command` subclasses must be nested in a `Namespace`, `DomainEvent` subclasses must be nested in a `Namespace` or `Command`. Existing framework events (`Halted`, `Interrupted`, `Resumed`, `HandlerRaised`, `Cancelled`, `MaxRoundsExceeded`) gain `SystemEvent` as a parent — backwards-compatible since they still inherit `Event` transitively. See `examples/order.py`.
- `Command.Outcomes` — auto-generated union of a command's nested `DomainEvent` classes. Used for `isinstance` checks, introspection (`typing.get_args(Command.Outcomes)`), and as the fallback runtime contract for handlers subscribed to a command. Users may declare `Outcomes` explicitly for `mypy` visibility; the framework validates drift against the nested events at class creation.
- Inline command handlers — a `handle` method defined directly on a `Command` class auto-registers as that command's handler when the class is passed to `EventGraph` or via `EventGraph.from_namespaces(*domains, handlers=...)`. `self` is the command event. Existing `@on(...)` handlers still work and compose in the same graph.
- Strict return-type enforcement — at dispatch, the framework validates handler returns against (a) the declared return annotation, or (b) the subscribed command's `Outcomes` when no annotation is present. Violations raise `TypeError` at the handler's dispatch. Unannotated non-`Command`-subscribing handlers keep the legacy shape-only check.
- Declarative domain reducers — `Reducer` / `ScalarReducer` instances declared as class attributes inside a `Namespace` are auto-named (from the attribute), auto-scoped (only that domain's events contribute), and auto-discovered by `EventGraph` via any handler subscribed to the domain's events. Explicit `reducers=[...]` kwarg still works for graph-wide reducers. Child domains inherit parent reducers via MRO.
- `Invariant` marker base class — subclass to declare a typed invariant (e.g. `class CustomerNotBanned(Invariant)`). The subclass identity drives matching; zero-arg instantiable.
- `invariants=` parameter on `@on()` — dict mapping typed `Invariant` subclasses to sync predicates (`invariants={CustomerNotBanned: lambda log: not log.has(CustomerBanned)}`). Evaluated in two phases per matching event: **pre-check** (before the handler runs, against the current log) and **post-check** (after the handler returns, against `log + emitted events`). Pre-check failure skips the handler; post-check failure drops the handler's emitted events and commits `InvariantViolated` in their place with `would_emit: tuple[Event, ...]` carrying the rolled-back events. Pin a reaction with `@on(InvariantViolated, invariant=CustomerNotBanned)` — pinned reactors fire for both phases without distinguishing. Multiple invariants short-circuit on first failure; async predicates are rejected at decoration; predicate exceptions propagate. Compile-time drift check raises `TypeError` when a pinned `invariant=` matcher references a class no handler declares ("would never fire"). Predicates must be pure functions of `log` — the same predicate runs in both phases. See `examples/order.py`.
- `EventGraph.namespaces()` — returns a `NamespaceModel`: a code-derived snapshot of the graph's structure with two lenses (`view="structure"` — domains → commands → outcomes taxonomy; `view="choreography"` — full event flow with handlers, policies, edges, seeds). Renderers: `text()`, `mermaid()`, `json()` / `to_dict()`. Nested frozen dataclasses (`NamespaceModel.Namespace`, `Command`, `CommandHandler`, `Policy`, `Edge`, `Invariant`) replace the prior `Catalog` / `AggregateEntry` / `CommandEntry` TypedDicts.
- `NamespaceModel.invariants` — first-class node for every declared invariant, with `cls`, `commands` (owning commands), `declared_by` (handler names), and `reactors` (pinned `@on(InvariantViolated, invariant=…)` handler names). Surfaced in `graph.namespaces().text()` as an `Invariants:` section and in `graph.namespaces().mermaid()` as a diamond gate node styled `:::inv` inside the owning domain's subgraph. When an invariant has a pinned reactor, the reactor's output edge leaves the Invariant diamond directly — one clean chain `Command -.->|invariant| Invariant -.->|reactor| Outcome` instead of a disconnected gate and a separate `InvariantViolated` stadium node. The `InvariantViolated` node drops from the diagram entirely when every reactor is pinned (no catch-all `@on(InvariantViolated)`). Ownership-gap arrows are suppressed for outcomes already reached via an invariant chain.
- `EventGraph.from_namespaces(*domains, handlers=None, **kwargs)` — classmethod factory that walks domains' namespaces, auto-registers every command with an inline `handle`, and appends any extra external handlers.
- `@on()` field matchers now accept `str` values for equality match alongside `type` values for `isinstance` match.
- `@on` is now polymorphic: `@on` (bare) and `@on(kwargs=...)` infer the event type from the handler's first parameter annotation, removing the common duplication between decorator argument and annotation. `@on(Type, ...)` remains the explicit form for multi-event subscription or any case where you prefer not to rely on inference. Errors at decoration if the annotation is missing or not a single `Event` subclass, and the error points to the explicit form.
- New examples: `expense_approval.py` (human-in-the-loop approval with Interrupted/resume), `conversation.py` (tool-calling agent with content moderation and AG-UI frontend tools end-to-end). `examples/order.py` grows a `ScalarReducer` attribute + pinned `@on(InvariantViolated, invariant=…)` reaction to illustrate those idioms in the canonical example.

### Changed
- `Reducer` and `ScalarReducer` fields beyond `name` are now keyword-only. Positional calls `Reducer(name, event_type, fn)` break; switch to `Reducer(name="x", event_type=..., fn=...)`. Calls already using kwargs are unaffected. See `docs/migrating.md`.
- Bare `Event` subclassing now raises `TypeError` — use `DomainEvent`, `IntegrationEvent`, `Command`, or `SystemEvent`. See `docs/migrating.md`.
- Handler return types are enforced at dispatch — mismatches raise `TypeError`. Unannotated non-`Command` handlers keep the legacy shape-only check. See `docs/migrating.md`.
- `Auditable` and `MessageEvent` are plain mixins — compose with an event branch (e.g. `IntegrationEvent, Auditable`). See `docs/migrating.md`.
- `SystemPromptSet` is now an `IntegrationEvent` (was `SystemEvent`). `SystemEvent` is reserved for framework-emitted facts; system prompts are user-seeded input. `@on(SystemEvent)` catch-alls and `isinstance(evt, SystemEvent)` branches that treated system prompts as framework signals need updating. See `docs/migrating.md`.

### Removed
- `EventGraph.catalog()` / `EventGraph.describe()` and the `Catalog` / `AggregateEntry` / `CommandEntry` TypedDicts — superseded by `EventGraph.namespaces()` + `NamespaceModel`. See `docs/migrating.md`.
- `examples/react_agent.py` — redundant with `examples/conversation.py` (same send/classify/LLM+tools shape, now reshaped as a `Conversation` namespace).
- `examples/reflection_loop.py` — multi-subscription loop pattern covered by `examples/conversation.py`.
- `examples/human_in_the_loop.py` — HITL pattern subsumed by `examples/expense_approval.py`.
- `examples/agui_frontend_tools.py` — LLM-initiated AG-UI frontend-tool flow folded into `examples/conversation.py`.
- `examples/agui_confirm_dialog.py` — handler-initiated `FrontendToolCallRequested` snippet moved to `docs/agui.md`.

## [0.4.0] - 2026-04-20

### Added
- `raises=` parameter on `@on()` — declare exceptions the framework should catch from a handler. Caught exceptions are surfaced as the new built-in `HandlerRaised` event carrying the raising handler's name (`handler`), the event being processed (`source_event`), and the raw exception (`exception`). Subscribe with `@on(HandlerRaised, exception=MyError)` to react (retry, back off, halt) without try/except boilerplate. Compile-time validation fails if a declared exception has no matching catcher; catchers that add a non-`exception` field matcher (e.g. `source_event=SomeType`) are conservatively not counted toward coverage and must be paired with a broader catcher. Framework-level errors (e.g. calling `invoke()` on an async handler from within a running event loop) are raised outside the `raises=` catch boundary and cannot be swallowed by a broad `raises=Exception`. `exception=` field matchers reject non-`Exception` `BaseException` subclasses (symmetric with `raises=`). See `examples/error_recovery.py`.
- AG-UI frontend tools — `useFrontendTool` (CopilotKit v2) is now idiomatic against an `EventGraph`. The adapter streams `AIMessageChunk.tool_call_chunks` as `ToolCallStart`/`ToolCallArgs`/`ToolCallEnd` (new `LLMToolCallChunk` frame + adapter wiring), and a new built-in `FrontendToolCallRequested(Interrupted)` event maps to the same triple for handler-initiated flows — tool calls become "HITL with typed fields," mirroring `ApprovalRequested(Interrupted)`. Two new helpers in `langgraph_events.agui`: `build_langchain_tools(input_data.tools)` converts AG-UI tool defs to OpenAI-format bindings for `llm.bind_tools(...)`; `detect_new_tool_results(input_data, checkpoint_state)` returns inbound tool messages not yet in the checkpoint so `resume_factory` can return a `MessageEvent` and continue the graph. See `examples/agui_frontend_tools.py` (LLM-initiated) and `examples/agui_confirm_dialog.py` (handler-initiated).

### Changed
- AG-UI frontend-tool plumbing now raises `ValueError` on contract violations instead of silently coercing missing fields. Triggers: `FrontendToolCallRequested(name="")` (or whitespace), an LLM `tool_call_chunk` lacking `index`, the first chunk of a streaming call lacking `id` or `name`, and an inbound `role: "tool"` message lacking `tool_call_id`. The streaming-path errors propagate through the existing `AGUIAdapter.stream()` top-level handler and surface as a `RUN_ERROR` event with the diagnostic message; conformant CopilotKit clients and LangChain chat models are unaffected.

## [0.3.0] - 2026-04-13

### Added
- `EventGraph.apre_seed()` — async counterpart to `pre_seed()`

## [0.2.1] - 2026-04-12

### Fixed
- Init reducer state from checkpoint in `_astream_v2` and `make_seed_node`

## [0.2.0] - 2026-04-06

### Added
- Field-level dispatch for `@on` decorator
- AG-UI protocol adapter with `langgraph-events[agui]` optional dependency
- Custom event emit helpers (`emit_custom`, `aemit_custom`, `emit_state_snapshot`, `aemit_state_snapshot`)
- First-class `StateSnapshotFrame` for state snapshot streaming
- `SKIP` sentinel for scalar reducer no-op returns
- Graceful `Halted` subtypes (`MaxRoundsExceeded`, `Cancelled`) and `OrphanedEventWarning`
- LLM token streaming (`LLMToken`, `LLMStreamEnd` frames)
- MkDocs documentation site on GitHub Pages

### Changed
- Restructured docs for better DX (split concepts, grouped API reference)
- `Interrupted` is now a bare marker class — subclass with typed fields

### Fixed
- AG-UI adapter message deduplication and ID reconciliation
- `connect()` yielding no events for new threads
- Resume interrupt detection for interrupts created during resume

## [0.1.0] - 2026-02-20

### Added
- Core `Event`, `EventGraph`, and `@on` decorator
- `Reducer` and `ScalarReducer` for custom state channels
- `EventLog` with query methods (`first`, `count`, `after`, `before`, `select`)
- Multi-subscription `@on(A, B)` and `Scatter` for fan-out
- `Auditable` and `MessageEvent` base events
- `SystemPromptSet` event for system prompts
- Config and store injection for handlers
- `Interrupted` / `Resumed` events for human-in-the-loop
- Mermaid diagram generation
- BDD-style test suite with pytest-describe
- CI workflow (lint, typecheck, test)

[Unreleased]: https://github.com/cadance-io/langgraph-events/compare/v0.61.0...HEAD
[0.61.0]: https://github.com/cadance-io/langgraph-events/compare/v0.60.0...v0.61.0
[0.60.0]: https://github.com/cadance-io/langgraph-events/compare/v0.59.0...v0.60.0
[0.59.0]: https://github.com/cadance-io/langgraph-events/compare/v0.58.0...v0.59.0
[0.58.0]: https://github.com/cadance-io/langgraph-events/compare/v0.57.0...v0.58.0
[0.57.0]: https://github.com/cadance-io/langgraph-events/compare/v0.56.0...v0.57.0
[0.56.0]: https://github.com/cadance-io/langgraph-events/compare/v0.55.0...v0.56.0
[0.55.0]: https://github.com/cadance-io/langgraph-events/compare/v0.54.2...v0.55.0
[0.54.2]: https://github.com/cadance-io/langgraph-events/compare/v0.54.1...v0.54.2
[0.54.1]: https://github.com/cadance-io/langgraph-events/compare/v0.54.0...v0.54.1
[0.54.0]: https://github.com/cadance-io/langgraph-events/compare/v0.53.0...v0.54.0
[0.53.0]: https://github.com/cadance-io/langgraph-events/compare/v0.52.0...v0.53.0
[0.52.0]: https://github.com/cadance-io/langgraph-events/compare/v0.51.1...v0.52.0
[0.51.1]: https://github.com/cadance-io/langgraph-events/compare/v0.51.0...v0.51.1
[0.51.0]: https://github.com/cadance-io/langgraph-events/compare/v0.50.0...v0.51.0
[0.50.0]: https://github.com/cadance-io/langgraph-events/compare/v0.49.0...v0.50.0
[0.49.0]: https://github.com/cadance-io/langgraph-events/compare/v0.48.0...v0.49.0
[0.48.0]: https://github.com/cadance-io/langgraph-events/compare/v0.47.2...v0.48.0
[0.47.2]: https://github.com/cadance-io/langgraph-events/compare/v0.47.1...v0.47.2
[0.47.1]: https://github.com/cadance-io/langgraph-events/compare/v0.47.0...v0.47.1
[0.47.0]: https://github.com/cadance-io/langgraph-events/compare/v0.46.1...v0.47.0
[0.46.1]: https://github.com/cadance-io/langgraph-events/compare/v0.46.0...v0.46.1
[0.46.0]: https://github.com/cadance-io/langgraph-events/compare/v0.45.0...v0.46.0
[0.45.0]: https://github.com/cadance-io/langgraph-events/compare/v0.44.0...v0.45.0
[0.44.0]: https://github.com/cadance-io/langgraph-events/compare/v0.43.1...v0.44.0
[0.43.1]: https://github.com/cadance-io/langgraph-events/compare/v0.43.0...v0.43.1
[0.43.0]: https://github.com/cadance-io/langgraph-events/compare/v0.42.1...v0.43.0
[0.42.1]: https://github.com/cadance-io/langgraph-events/compare/v0.42.0...v0.42.1
[0.42.0]: https://github.com/cadance-io/langgraph-events/compare/v0.41.0...v0.42.0
[0.41.0]: https://github.com/cadance-io/langgraph-events/compare/v0.40.0...v0.41.0
[0.40.0]: https://github.com/cadance-io/langgraph-events/compare/v0.39.0...v0.40.0
[0.39.0]: https://github.com/cadance-io/langgraph-events/compare/v0.38.0...v0.39.0
[0.38.0]: https://github.com/cadance-io/langgraph-events/compare/v0.37.0...v0.38.0
[0.37.0]: https://github.com/cadance-io/langgraph-events/compare/v0.36.0...v0.37.0
[0.36.0]: https://github.com/cadance-io/langgraph-events/compare/v0.35.1...v0.36.0
[0.35.1]: https://github.com/cadance-io/langgraph-events/compare/v0.35.0...v0.35.1
[0.35.0]: https://github.com/cadance-io/langgraph-events/compare/v0.34.0...v0.35.0
[0.34.0]: https://github.com/cadance-io/langgraph-events/compare/v0.33.0...v0.34.0
[0.33.0]: https://github.com/cadance-io/langgraph-events/compare/v0.32.0...v0.33.0
[0.32.0]: https://github.com/cadance-io/langgraph-events/compare/v0.31.0...v0.32.0
[0.31.0]: https://github.com/cadance-io/langgraph-events/compare/v0.30.0...v0.31.0
[0.30.0]: https://github.com/cadance-io/langgraph-events/compare/v0.29.0...v0.30.0
[0.29.0]: https://github.com/cadance-io/langgraph-events/compare/v0.28.0...v0.29.0
[0.28.0]: https://github.com/cadance-io/langgraph-events/compare/v0.27.0...v0.28.0
[0.27.0]: https://github.com/cadance-io/langgraph-events/compare/v0.26.0...v0.27.0
[0.26.0]: https://github.com/cadance-io/langgraph-events/compare/v0.25.1...v0.26.0
[0.25.1]: https://github.com/cadance-io/langgraph-events/compare/v0.25.0...v0.25.1
[0.25.0]: https://github.com/cadance-io/langgraph-events/compare/v0.24.0...v0.25.0
[0.24.0]: https://github.com/cadance-io/langgraph-events/compare/v0.23.1...v0.24.0
[0.23.1]: https://github.com/cadance-io/langgraph-events/compare/v0.23.0...v0.23.1
[0.23.0]: https://github.com/cadance-io/langgraph-events/compare/v0.22.0...v0.23.0
[0.22.0]: https://github.com/cadance-io/langgraph-events/compare/v0.21.0...v0.22.0
[0.21.0]: https://github.com/cadance-io/langgraph-events/compare/v0.20.0...v0.21.0
[0.20.0]: https://github.com/cadance-io/langgraph-events/compare/v0.19.0...v0.20.0
[0.19.0]: https://github.com/cadance-io/langgraph-events/compare/v0.18.0...v0.19.0
[0.18.0]: https://github.com/cadance-io/langgraph-events/compare/v0.17.0...v0.18.0
[0.17.0]: https://github.com/cadance-io/langgraph-events/compare/v0.16.0...v0.17.0
[0.16.0]: https://github.com/cadance-io/langgraph-events/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/cadance-io/langgraph-events/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/cadance-io/langgraph-events/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/cadance-io/langgraph-events/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/cadance-io/langgraph-events/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/cadance-io/langgraph-events/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/cadance-io/langgraph-events/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/cadance-io/langgraph-events/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/cadance-io/langgraph-events/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/cadance-io/langgraph-events/compare/v0.6.2...v0.7.0
[0.6.2]: https://github.com/cadance-io/langgraph-events/compare/v0.6.1...v0.6.2
[0.6.1]: https://github.com/cadance-io/langgraph-events/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/cadance-io/langgraph-events/compare/v0.5.2...v0.6.0
[0.5.2]: https://github.com/cadance-io/langgraph-events/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/cadance-io/langgraph-events/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/cadance-io/langgraph-events/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/cadance-io/langgraph-events/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/cadance-io/langgraph-events/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/cadance-io/langgraph-events/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/cadance-io/langgraph-events/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/cadance-io/langgraph-events/releases/tag/v0.1.0
