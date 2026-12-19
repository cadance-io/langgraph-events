# Event migrations

`NamespaceAwareSerde` keys event identity by `(__module__, __qualname__)`, so nested events with the same leaf name revive as different classes. A migration maps a historic identity onto the live class on read. The wire format does not change, so a payload from any earlier library version still revives.

## What changes safely

The table gives the effect of each change on a thread that already has a checkpoint. A paused thread is a thread stopped on an `Interrupted` event.

| Change | Effect on an existing thread | Action |
|---|---|---|
| Add a handler | It takes part at the next run. | None |
| Add an event class | It is emitted and matched normally. | None |
| Remove an event class | Its stored instances stay in the log, and no handler matches them. When `NamespaceAwareSerde` wrote an instance, a read of the thread raises `Cannot revive`. When LangGraph's default serde wrote an instance, it revives with no error, as `None` or as a `dict` of its stored fields, by the version of `langgraph-checkpoint`. This also holds when the graph now has a `NamespaceAwareSerde`. See [A class that LangGraph cannot rebuild](#a-class-that-langgraph-cannot-rebuild). | Map the identity onto a tombstone. See [Recovering a delete-first deployment](retiring-interrupted.md#recovering-a-delete-first-deployment). This reaches only an instance that `NamespaceAwareSerde` wrote. For an instance that LangGraph's default serde wrote, see [A class that LangGraph cannot rebuild](#a-class-that-langgraph-cannot-rebuild) |
| Remove an `Interrupted` subclass | A paused thread holds a pending `__interrupt__` write that names the class. The write cannot revive. | `abandon()` each paused thread first. See [Retiring an Interrupted subclass](retiring-interrupted.md) |
| Move, rename or delete a value class | A stored value names a class that no longer imports. LangGraph returns raw data or `None`, with no error. | Declare `@migrate_value_from`. To delete the class, see [Removing a damaged value on purpose](#removing-a-damaged-value-on-purpose) |
| Drop, merge or retype a field of a dataclass or a pydantic value class | LangGraph calls the constructor with the stored fields. When the constructor refuses them, a pydantic model falls back to `model_construct`, which drops an unknown field with no error. | Declare `@transform_fields` on the value class. See [Reshaping the fields of a value class](#reshaping-the-fields-of-a-value-class) |
| Remove a handler | An event that only the removed handler subscribed to is not delivered, and the run halts early. A thread paused inside the handler cannot resume. `resume()` raises `UnresumableError` by default. | Declare `@on(previously=...)`, or `abandon()` the paused thread |
| Rename or move a handler | A thread paused inside the handler cannot resume. | Declare `@on(previously="old_name")`. See [Handler renames](#handler-renames) |
| Rename or move an event class | When `NamespaceAwareSerde` wrote an instance, a read raises `Cannot revive`. When LangGraph's default serde wrote an instance, it revives with no error, as `None` or as a `dict` of its stored fields, by the version of `langgraph-checkpoint`. This also holds when the graph now has a `NamespaceAwareSerde`. See [A class that LangGraph cannot rebuild](#a-class-that-langgraph-cannot-rebuild). | Declare `@migrate_from`. The [migration gate](migration-gate.md#the-migration-gate) reports an undeclared rename in CI. This reaches only an instance that `NamespaceAwareSerde` wrote. For an instance that LangGraph's default serde wrote, see [A class that LangGraph cannot rebuild](#a-class-that-langgraph-cannot-rebuild) |
| Add a reducer | Its channel holds no history. Only the events after the next run contribute. | Rebuild the channel with [`replay_reducer`](#recovering-with-replay_reducer) |
| Remove a reducer | Its channel value is dropped from the checkpoint, with no error. | None |

Prefer an additive change. Removal is safe only when no thread is in flight, or after `abandon()` settled each paused thread. A new `thread_id` after a structural change avoids every case above.

### A class that LangGraph cannot rebuild

LangGraph's reader cannot rebuild a stored dataclass instance when its class no longer imports, or when its constructor refuses the stored fields. An event that LangGraph's default serde wrote is such an instance. The reader raises no error. Its result depends on the version of `langgraph-checkpoint`:

| `langgraph-checkpoint` | The reader returns | A later checkpoint of the thread |
|---|---|---|
| Older than 4.3.0 | `None` | Stores `None`. The stored fields are lost |
| 4.3.0 or newer | The stored fields as a plain `dict` | Stores the plain `dict`. The fields are kept, but the module and the class name are lost |

To find the installed version, call `importlib.metadata.version("langgraph-checkpoint")`.

With 4.3.0 or newer, LangGraph logs `Could not reconstruct <module>.<Name> from checkpoint (<error>); returning its serialized data instead.` at `WARNING`. It logs this line one time for each class in each process. `<error>` is the name of the exception class only, for example `AttributeError` or `TypeError`. On each version, LangGraph's default mode also logs `Deserializing unregistered type <module>.<Name> from checkpoint.` at `WARNING`. It logs this line one time for each class in each process. So when a read of the class before the change logged the line, a later read of the entry does not log it. After LangGraph logged a line for 1000 classes in a process, it logs that line for no other class.

A pydantic model whose class no longer imports reads as a `dict` of its stored fields on each version.

| Goal | Action |
|---|---|
| Keep the stored event | Do not run the thread before the fix. If the thread has not run since the class changed, restore the class under its stored module and name. A run stores the entry again without its class, so a restore after a run does not revive the event |
| Find such a thread | Run a [plan](migration-gate.md#a-checkpoint-that-a-plan-refuses) with the changed code. It refuses a thread whose log holds `None` or a `dict`. With the old code, a plan reads the thread as `unchanged`. `unrevivable_threads()` does not report such a thread. A plan needs a graph with `NamespaceAwareSerde` |
| Prevent the damage | Give the graph a `NamespaceAwareSerde` before it writes the thread, for example with `EventGraph.from_namespaces`. When this serde wrote an event whose class does not import, a read of the event raises `Cannot revive`, and the run writes no checkpoint. An event that the default serde wrote before stays with LangGraph's reader. It reads as the table above shows, and a run stores it again. Then declare the migration of the [change table](#what-changes-safely) |

A pending interrupt whose `Interrupted` class LangGraph cannot rebuild follows the same versions when the library reads it from the checkpoint. A reconnect of `AGUIAdapter` reads it there. A stream that pauses on two or more interrupts reads the value of each `InterruptFrame` there too.

| `langgraph-checkpoint` | The interrupt value | A reconnect of `AGUIAdapter` | An `InterruptFrame` read from the checkpoint |
|---|---|---|---|
| Older than 4.3.0 | `None` | Reports no interrupt | Not given |
| 4.3.0 or newer | A `dict` of the stored fields | The interrupt outcome holds `Interrupt(reason="dict")`. The reconnect sends the `dict` through the mapper chain. With `on_unmapped="raise"`, the reconnect raises `UnmappedEventError: dict has no AG-UI mapping` | Given, with the `dict` as its `value` |

## Two tracks, one model

| | Event class renamed or moved | Handler renamed or moved |
|---|---|---|
| **Declare** (recover after the fact) | `@migrate_from("Old.Qualname")` | `@on(previously="old_node")`, or `previously: ClassVar = (...)` on a `Command` |
| **Prevent** (up front) | None. The qualname is the identity | `@on(node_name="stable_id")`. Then rename the function freely |
| **Catch** in CI | [the migration gate](migration-gate.md#the-migration-gate): rules `coverage` and `revive` | [the migration gate](migration-gate.md#the-migration-gate): rule `handlers` |

One gate checks both tracks, from one `MigrationTarget`. The two tracks are independent, so an event and a handler renamed together take both decorators in one PR.

A value class follows the event track. Declare the move with `@migrate_value_from`. The `coverage` and `revive` rules catch a missing move. See [Moving a value class](#moving-a-value-class).

!!! note "The one invariant"
    **Every rename or move is a decorator and a `baseline update` in the same PR.** `baseline update` records the event identities, the value classes and the handler node names. The gate reports a decorator without a baseline update as `BaselineStale`.

## Handler renames

A handler is a graph node keyed by its name. A thread paused inside a renamed or moved handler cannot resume until the rename is declared:

```python
from typing import ClassVar

from langgraph_events import Command, IntegrationEvent, Namespace, on


class Confirmed(IntegrationEvent):
    pass


@on(Confirmed, previously="await_confirmation")
def confirm(event: Confirmed) -> None: ...


class Order(Namespace):
    class Place(Command):
        # An inline command handler has no decorator slot.
        previously: ClassVar = ("Order.Submit", "Order.Place.Submit")
```

- `@on(node_name=...)` pins a stable node identity that is not the Python function name. It is for a standalone `@on` function only. `@on(previously=...)` registers an alias node for each historic name, so a paused checkpoint re-enters the renamed handler.
- An alias node is additive, so a handler rename ships in one release. An event rename needs two releases. See [Rolling deploys](#rolling-deploys).
- Prove coverage with [the migration gate](migration-gate.md#the-migration-gate) and recovery with `assert_resume_recovers`. See [Testing handler recovery](#testing-handler-recovery).
- The node identity of an inline command handler is the `__qualname__` of the command, for example `Order.Place`, not the method name. The order of `handlers=[...]` does not matter. A renamed command class is a renamed node. Annotate `previously` as `ClassVar`, or leave it without an annotation. A plain annotation makes it an event field, and the class is rejected at creation.
- `previously` and `@migrate_from` on one class answer different questions. `@migrate_from` revives the old payload bytes. `previously` revives the old checkpoint pointer, the node name in `snapshot.next`. A node-only era, for example a handler the command replaced, has no serde identity. A module-only move has no node rename.
- A historic node name identifies exactly one class. A concrete `Command` cannot be subclassed, so `previously`, like `raises`, `invariants` and `retry`, is read from the command class that declares it. A second command that took over some of the old node names declares its own list.
- When a handler is removed, or renamed without `previously=`, and a thread is still paused inside it, `EventGraph(on_unresumable=...)` decides what `resume()` does. It also fires on a resume of a finished thread and on a double resume:
    - `raise` (default): `UnresumableError`. Use it in development and CI.
    - `halt`: emit a terminal `Unresumable(Halted)` and finalize the thread. Use it in production when the thread must end in the log.
    - `warn`: `UserWarning`, and the thread is untouched. Use it when you handle the thread yourself.

!!! note "A baseline recorded before inline handlers were keyed by qualname"
    An earlier release recorded an inline command handler by a positional name, such as `handle` or `handle_2`. The gate reports those names as `HandlerMissing` until you run `baseline update` once. A checkpoint paused inside an inline command handler before the upgrade cannot resume afterwards. Recover it with `previously: ClassVar = ("handle_N",)` on that command class, or set `on_unresumable="halt"` or `"warn"`.

!!! warning "Renaming an inline Command is both renames at once"
    The command class is the node identity and the event class of the payload in the paused checkpoint. The alias node dispatches by `isinstance` against the new class, so `previously` alone is not enough. Declare `@migrate_from` on the command too, and put a `NamespaceAwareSerde` on the checkpointer. `from_namespaces(..., checkpointer=...)` wires one. With LangGraph's default serializer the alias node re-enters, finds no matching event, and the resume does nothing. `on_unresumable` does not fire, because the thread is still paused.

## The minimum case: rename inside a namespace

```python
from langgraph.checkpoint.memory import MemorySaver

from langgraph_events import Command, DomainEvent, EventGraph, Namespace
from langgraph_events.serde import migrate_from


class Order(Namespace):
    class Place(Command):
        @migrate_from("Order.Placed")
        class Placed(DomainEvent):
            note: str = ""

        def handle(self) -> "Order.Place.Placed":
            return Order.Place.Placed()


graph = EventGraph.from_namespaces(Order, checkpointer=MemorySaver())
```

- `from_namespaces(..., checkpointer=...)` wires a migration-aware serde scoped to the passed namespaces. The serde walks only those namespaces for `@migrate_from` metadata. A decorator on an unrelated imported module contributes nothing.
- `from_namespaces` keeps a `NamespaceAwareSerde` that the checkpointer already carries, for example one with hand-authored `migrations=`. It replaces LangGraph's default `JsonPlusSerializer` only when that serde has its default settings.
- WARNING: `from_namespaces` raises `TypeError` for any other serde, so that it never drops an encryption or a serializer setting. Build the graph with `EventGraph.of(topology, checkpointer=saver)` instead, and give the saver the topology serde:

    ```python
    topology = EventTopology.from_namespaces(Order)
    saver = MemorySaver(serde=EncryptedSerializer(cipher, serde=topology.serde()))
    graph = EventGraph.of(topology, checkpointer=saver)
    ```

    A wrapped serde reads and writes through `topology.serde()`. But the saver then holds no `NamespaceAwareSerde`, so `EventStore.unrevivable_threads()`, `plan_rewrite()` and `rewrite_store()` raise `ValueError` on it.

A multi-step chain lists the oldest qualname first. Stacked decorators give the same chain, with the oldest at the bottom. The serde flattens the chain, so any historic step revives at the current class in one lookup. Prefer the multi-arg form:

```python
...  # inside Order.Place, as above
@migrate_from("Order.Placed", "Order.OldNest.Placed")  # oldest first
class Placed(DomainEvent): ...
```

## Adding a field

An event is a frozen dataclass. A new field with a `default` or a `default_factory` takes it when an old payload omits the key, with no migration. Use `@backfill` when the new field is required. It is collected like `@migrate_from`:

```python
from langgraph_events import Command, DomainEvent, Namespace
from langgraph_events.serde import backfill, migrate_from


class Order(Namespace):
    class Place(Command):
        @migrate_from("Order.Placed")  # renamed
        @backfill("command_id", default="legacy")  # and gained a required field
        class Placed(DomainEvent):
            command_id: str  # required when constructed in code
            note: str = ""
            tags: tuple[str, ...] = ()  # added later. An old payload revives with ()
```

- Composed with `@migrate_from`, the rename applies first, then the fill on the resulting identity.
- Stacked `@backfill` decorators accumulate, one per added field.
- `default` and `default_factory` follow the `AddField` convention. A mutable `default=[]` raises `ValueError` at construction. Use `default_factory=list`.

## Dropping, merging or retyping a field

A rename or a fill cannot remove a stored value or change its shape. `TransformFields` runs a callable on the stored kwargs, and the return value replaces them. The decorator form is `@transform_fields`, collected like `@backfill`. A merge and a retype are the same operation with a different callable:

```python
from langgraph_events import Command, DomainEvent, Namespace
from langgraph_events.serde import transform_fields


def drop_legacy_flag(kw: dict) -> dict:
    kw.pop("legacy_flag", None)  # tolerate an absent key
    return kw


class Order(Namespace):
    class Place(Command):
        @transform_fields(drop_legacy_flag)
        class Placed(DomainEvent):
            order_id: str = ""  # ``legacy_flag`` was dropped
```

The identity picks the stage, the same rule as `AddField`:

| Stage | Form | Keyed on | Runs | Applies to |
|---|---|---|---|---|
| Class stage | `@transform_fields(fn)`, `Migration.transform_fields(target=Class, transform=fn)` | the live class | after the rename, before the class fills | payloads from every era, including payloads the current release writes |
| Origin stage | `@migrate_from("Old", transform=fn)`, `Migration.transform_fields(module=..., qualname="<historic>", transform=fn)` | a historic identity | before the rename, before the origin fills | payloads written under that exact origin only |
| Split | `@split_event(fn, targets=(...))`, `Migration.split_event(source=Class, select=fn, targets=(...))` | the live class | after the class-stage transform, before the fills of the resulting identity | payloads from every era, including payloads the current release writes |

The read path runs the origin stage (transform, then origin fills), the rename, then the class stage (transform, then [split](#splitting-one-stored-event-into-two-on-a-payload-value), then class fills). A fill still applies to a key the transform removed or never produced.

- **Replace, not merge.** The return value is the full kwargs the constructor receives. Return `kw` after an edit in place, or return a new dict. A transform that returns `{}` discards every stored field.
- **A stable name.** Give the transform a function name at module level, or build it with a factory or `functools.partial`. See [Labels](migration-gate.md#labels) for the key of a local function or a partial. The [migration gate](migration-gate.md#the-rules) reports a lambda, a callable object, or a local function that captures a value with no stable form as `AnonymousCallable`.
- **Idempotent.** A class-stage transform sees current payloads for ever, so it must accept a payload from every era. Use `kw.pop("x", None)`, not `del kw["x"]` or `kw["x"]`. Do not pop a field that the live class still has. The rewrite writes that field back, and the plan then refuses the thread with `does not settle`. Set the field to its new value instead.
- **A change is a new value or a new type.** A rewrite stores the record again when a value or a type changed, for example `1` to `True`. A changed order of keys or of set members is not a change. A value class follows the same rule.
- **One transform per identity and stage.** Compose the steps in one callable. A second decorator is rejected at decoration. A second hand-authored operation is rejected at serde construction.
- **The target must resolve**, live or as a rename source, the same rule as `AddField`.
- **A transform that raises, or returns a non-dict,** fails the read with `Cannot revive <stored identity>: TransformFields raised <Type>: <message>` and a remedy. Under `serde.tolerate_unresolved()` the identity degrades to `UnrevivedIdentity` and is collected, so `unrevivable_threads()` reports it. Its `cause` holds the error.
- `migrate_from(transform=...)` takes exactly one historic qualname per decorator, the same rule as `backfill=`. The two can sit on one decorator. The transform runs first.
- A transform cannot be written under `legacy_write`. See [Rolling deploys](#rolling-deploys).

## Splitting one stored event into two on a payload value

One stored identity can stand for two outcomes, and both classes are live. A rename cannot host this, because a rename source must not resolve to a live class. `SplitEvent` runs `select` on a copy of the stored kwargs. `select` returns `None` to keep the stored class and kwargs, or `(target_class, kwargs)` to build the target from those kwargs. The decorator form is `@split_event` on the source class, collected like `@transform_fields`:

```python
from dataclasses import field
from typing import Any

from langgraph_events import DomainEvent, Namespace
from langgraph_events.serde import split_event


def select_failed(kw: dict[str, Any]) -> tuple[type, dict[str, Any]] | None:
    result = kw.get("result")
    if result is None or result.get("status") != "error":
        return None  # keep Job.Completed
    return Job.Failed, {"reason": result["message"]}  # resolved at read time


class Job(Namespace):
    class Failed(DomainEvent):
        reason: str = ""

    @split_event(select_failed, targets=(Failed,))
    class Completed(DomainEvent):
        result: dict[str, Any] = field(default_factory=dict)
```

Pin each branch with real values through `synthesize_legacy_payload`:

```python
...  # Job as above
from langgraph_events.serde import NamespaceAwareSerde, synthesize_legacy_payload

serde = NamespaceAwareSerde(namespaces=[Job])
stored = {"result": {"status": "error", "message": "disk full"}}
failed = serde.loads_typed(synthesize_legacy_payload(Job.__module__, "Job.Completed", stored))
assert failed == Job.Failed(reason="disk full")
```

- **Order.** A split runs in the class stage only, keyed on the live source identity. The table under [Dropping, merging or retyping a field](#dropping-merging-or-retyping-a-field) gives its place in the read path. When `select` returns a target, the class fills of the target apply, not the fills of the source. When `select` returns `None`, the fills of the source apply. A payload stored under a historic name that renames onto the source is split too.
- **The class object is the target.** `select` returns the class, not a string, so an IDE rename follows it.
- **`targets` lists every class `select` can return.** Each is validated at serde construction. It must be an `Event` subclass that resolves in the scope of the serde or by import. A target that `select` returns and `targets` does not list is refused at read time.
- **One split per identity.** Compose the cases in one `select`. A second decorator is rejected at decoration. A second hand-authored operation is rejected at serde construction.
- **The source must resolve live.** A split keyed on a rename source is refused at serde construction. Declare the split on the live target instead. It runs after the rename, on every era.
- **A target is not split again.** A split runs once, on the stored identity. A target that is itself a split source keeps the kwargs `select` returned.
- **A split changes what the retirement tools see.** `threads_paused_on(Source)` does not return a thread whose pending interrupt splits to a target. Filter on the target class instead.
- **A `select` failure fails the read** with `Cannot revive <stored identity>: SplitEvent raised <Type>: <message>` and a remedy. Under `serde.tolerate_unresolved()` the stored identity degrades to `UnrevivedIdentity` and is collected, so `unrevivable_threads()` reports it. Its `cause` holds the error. A failure is: `select` raises, returns a value that is not `None` or a `(target, kwargs)` tuple, returns a target outside `targets`, or returns kwargs that are not a `dict`.
- **There is no dotted discriminator path.** A nested value normally arrives revived, so `result.status` means `getattr`. Under `LANGGRAPH_STRICT_MSGPACK=true`, or when the module of the value is not in `allowed_msgpack_modules`, the same stored bytes arrive as a plain `dict`. Your `select` owns the access, and a `KeyError` there is ordinary Python.
- A split cannot be written under `legacy_write`. See [Rolling deploys](#rolling-deploys).

## Consolidating N classes into one

When several per-entity classes collapse into one shared class with a required discriminator, the value for each old payload depends on the historic identity. A class-global `@backfill` gives one value for everyone. Pin the value per origin with `backfill=` on each `@migrate_from`:

```python
from langgraph_events import Command, DomainEvent, Namespace
from langgraph_events.serde import migrate_from


class EntityLifecycle(Namespace):
    class Approve(Command):
        @migrate_from("Order.Approve.Approved", in_module="app.namespaces", backfill={"entity_type": "order"})
        @migrate_from("Invoice.Approve.Approved", in_module="app.namespaces", backfill={"entity_type": "invoice"})
        class Approved(DomainEvent):
            entity_type: str  # required. An old payload never carried it
            entity_id: str = ""
```

A consolidation ships as three moves in one PR. Delete the old class definitions first. A `@migrate_from` whose historic identity still resolves to a live class is rejected at serde construction with "resolves to a currently-live class". Then decorate the surviving class as above, and run `baseline update`, the [one invariant](#two-tracks-one-model).

- **Precedence:** explicit payload value, then origin-scoped fill, then class-global `@backfill`.
- **Exact-origin contract:** a fill applies only to a payload written under that qualname. On a chain `@migrate_from("A", "B")`, a fill keyed on `B` does not apply to an `A`-era payload. So `backfill=` requires exactly one qualname per decorator, and the multi-arg chain form rejects it. The [`revive` rule](migration-gate.md#the-rules) of the gate cannot catch a mid-chain fill that had to be class-global. An earlier era gets a placeholder fill and passes, and a real payload from that era fails at read.
- **A mutable value** is rejected at decoration. For a per-origin `default_factory`, hand-author `Migration.add_field(module=..., qualname="<historic>", field=..., default_factory=...)`. An `AddField` keyed on a historic identity applies before the rename, to that origin only.
- Two fills for the same `(origin, field)`, for example a decorator fill and a hand-authored one, raise at serde construction. A duplicated origin qualname is caught at decoration.
- A consolidation cannot be written under `legacy_write`. See [Rolling deploys](#rolling-deploys).

### Hand-authored migrations

For a cross-module relocation or a composite operation, use `langgraph_events.serde.migrations` directly:

| Use case | Pattern |
|---|---|
| Single rename | `Migration.rename(to=Class, ...)` |
| Add field | `Migration.add_field(target=Class, field=..., default=...)` |
| Origin-scoped add field | `Migration.add_field(module=..., qualname="<historic>", field=..., default=...)` |
| Transform fields | `Migration.transform_fields(target=Class, transform=fn)` |
| Origin-scoped transform | `Migration.transform_fields(module=..., qualname="<historic>", transform=fn)` |
| Split event | `Migration.split_event(source=Class, select=fn, targets=(Target, ...))` |
| Cross-module rename | `Migration(name=..., operations=(RenameEvent(...),))` |
| Move a value class | `Migration((MoveValue("old.module", "Name", Class),))` |
| Multiple operations | `Migration(name=..., operations=(op1, op2, ...))` |

```python
from app.namespaces import Order
from langgraph_events.serde import Migration

migrations = [
    # Pass the live class, not strings, so that a refactor follows it.
    Migration.rename(old_module="app.namespaces", old_qualname="Order.Placed", to=Order.Place.Placed),
    Migration.add_field(target=Order.Place.Placed, field="command_id", default="legacy"),
]
```

Use strings only for a cross-module case where the class cannot be imported at authoring time. `name` is optional everywhere. Import the raw `RenameEvent`, `AddField`, `TransformFields`, `SplitEvent` and `MoveValue` from `langgraph_events.serde.migrations`. They are not re-exported at `langgraph_events.serde`.

Every rule above is checked at serde construction, not at the first read. A rename chain that cycles, a duplicate rename source, a dead-end chain or a rename that shadows a live class raises `ValueError`. A fill that names a field the live class does not have raises `ValueError`. A `SplitEvent` with empty `targets` raises `ValueError`, and a non-callable `select` raises `TypeError`. An unknown operation type raises `TypeError`. `@migrate_from(backfill={})` raises `ValueError` at decoration. So a misspelled `@migrate_from("Order.Placedd")` fails at construction.

## Rolling deploys

!!! warning "Rolling deploys require two releases"
    A new pod that writes under a new qualname produces payloads that an old pod cannot revive.

    **Release N+1: `legacy_write=True`**
    ```python
    ...  # NAMESPACES: the namespaces of your app
    from langgraph_events.serde import NamespaceAwareSerde

    serde = NamespaceAwareSerde(namespaces=NAMESPACES, legacy_write=True)
    ```
    A new pod encodes each event under the oldest historic qualname that `@migrate_from` recorded. An old pod of release N reads it through its existing class. Both pod versions can resume the threads of the other.

    **Release N+2: `legacy_write=False` (default)**
    Once release N is fully drained, write the current qualname. Keep `@migrate_from` for the old-format payloads in storage. Delete the decorator in the next release, after the `rewrite` step has read the store clean. See [Lifecycle of a read-time migration](migration-gate.md#lifecycle-of-a-read-time-migration).

    `legacy_write` is scope-symmetric. A decorated class outside `namespaces=` is encoded under its current qualname. Keep `namespaces=` the same on the encode pod and the decode pod.

!!! warning "What cannot be written under `legacy_write`"
    A write relabelled under the oldest historic identity carries the current shape. An old release cannot read a shape that its class does not accept. Drain in-flight threads before the cutover, or accept read-only compatibility: the old payloads revive, and an old pod cannot read a new one. `NamespaceAwareSerde(..., legacy_write=True)` raises `ValueError` at construction for the first four cases:

    1. A transform, in either stage. It runs on read and has no inverse.
    2. A split. An old release has no class for the target.
    3. A consolidation. `legacy_write` relabels every instance under the oldest historic identity, and the old classes do not accept the discriminator.
    4. A value move. An old release cannot import the new module of the value. See [Moving a value class](#moving-a-value-class).
    5. A required field with a class-global `@backfill`. The library does not refuse this case. The new pod writes the new field, and the class of the old pod rejects the kwarg.

    The framework migrations of the library do not count. See [Framework events](#framework-events).

The serde and migration layer takes no lock and opens no transaction. A migration is pure and writes nothing back, so concurrent reads are safe. Concurrency on one `thread_id` belongs to the checkpointer. `MemorySaver` provides none. The SQLite and Postgres savers bring their own. `replay_reducer` overwrites with the same value from any number of concurrent runners. `baseline update` is not atomic. An update never erases a recorded identity, so a second divergent writer moves the additions of the first writer to `retired`, and the gate reports them. Generate and commit the baseline from one CI job, never in parallel.

## Reducer state migration

A reducer projection lives in a checkpoint channel value. Events already migrate, so most changes are automatic:

| Change | Behaviour | Action |
|---|---|---|
| `list[Event]` reducer, event class renamed | Each event migrates on read | None |
| `ScalarReducer` holding one event, class renamed | Migrates | None |
| `dict[str, list[Event]]` grouping reducer, event renamed | Migrates | None |
| Plain dataclass channel, new field with a default | Revives with the dataclass default | None |
| Plain dataclass channel, new required field | **Revives with no error,** as `None` or as a `dict` of its stored fields, by the version of `langgraph-checkpoint`. See [A class that LangGraph cannot rebuild](#a-class-that-langgraph-cannot-rebuild) | [`replay_reducer`](#recovering-with-replay_reducer) or strict mode |
| Pydantic model channel, new required field | **Revives malformed.** It passes `isinstance`, then raises `AttributeError` on access | [`replay_reducer`](#recovering-with-replay_reducer) or strict mode |
| Reducer output shape changed | Revives as the old shape, and a consumer fails downstream | [`replay_reducer`](#recovering-with-replay_reducer) |
| Projection function semantics changed | Stale data, with no exception | [`replay_reducer`](#recovering-with-replay_reducer), the only fix |

### Recovering with `replay_reducer`

```python
...  # checkpointer, config and my_reducer come from your app
from langgraph_events.serde import replay_reducer

# In a startup migration script, run once during the deploy. The library
# does not iterate the checkpointer for you.
tup = checkpointer.get_tuple(config)
events = tup.checkpoint["channel_values"]["events"]  # already migrated on read
rebuilt = replay_reducer(my_reducer, events)
# Write `rebuilt` back through the put API of the checkpointer.
```

`replay_reducer` is a thin wrapper around `BaseReducer.seed(events)`. The `ScalarReducer` default, the `FoldReducer` `default_factory`, the namespace filter and the `event_type` predicate all apply.

Strict mode demotes an unrecognised class to a raw kwargs `dict` instead of a malformed object. The first consumer access then raises `AttributeError` or `TypeError`. Process-wide, `export LANGGRAPH_STRICT_MSGPACK=true`, for development and CI. Per serde, `NamespaceAwareSerde(..., allowed_msgpack_modules=[("module", "ClassName"), ...])`, for production. Strict mode does not raise at the serde boundary. To fail at the read instead of at the first access, rebuild the value with `replay_reducer`.

## Framework events

The library owns the read migrations for its own framework events. Every `NamespaceAwareSerde` applies them, whatever `namespaces=` and `events=` you pass.

| Name | Stored payload | Revives as |
|---|---|---|
| `lge-0.41-handler-raised-split` | `HandlerRaised` with `abandoned_for_deadline=True` | `HandlerAbandonedOnDeadline`, without the key |
| `lge-0.41-handler-raised-split` | `HandlerRaised` with `abandoned_for_deadline=False` | `HandlerRaised`, without the key |
| `lge-0.41-handler-raised-split` | `HandlerRaised` without the key | `HandlerRaised`, unchanged |
| `lge-0.41-run-paused-split` | `RunPaused` | `RunPausedOnDeadline` |
| `lge-0.42-halted-transform` | `Halted` with `reason`, from 0.1.x | `Halted`, without the key |
| `lge-0.42-frontend-tool-call-requested-rename` | `FrontendToolCallRequested` in `langgraph_events._event`, from 0.5.x and earlier | `FrontendToolCallRequested` in `langgraph_events.agui._events` |

- The `FrontendToolCallRequested` rename exists only when the `agui` extra is installed.
- `HandlerAbandonedOnSignal` and `RunPausedOnSignal` have no framework migration. No release before 0.41.0 wrote them.
- `CancelledOnSignal` and `HandlerCutOnSignal` have no framework migration. No release before 0.53.0 wrote them.
- Before 0.6.0, LangGraph's own `JsonPlusSerializer` wrote each event in its constructor record form. `NamespaceAwareSerde` reads such a record of a framework event through these migrations, and a rewrite stores it in the form of `NamespaceAwareSerde`. A plan reads such a record as a rewrite until then. A record of your own class in that form stays with LangGraph's reader. See [A checkpoint that a plan refuses](migration-gate.md#a-checkpoint-that-a-plan-refuses).
- A framework event is always written under its own live identity. The `legacy_write=True` guards judge your own migrations only.
- Only `NamespaceAwareSerde` applies these migrations. With LangGraph's plain `JsonPlusSerializer`, an old `RunPaused` or `HandlerRaised` revives with no error, as `None` or as a `dict` of its stored fields, by the version of `langgraph-checkpoint`. See [A class that LangGraph cannot rebuild](#a-class-that-langgraph-cannot-rebuild). `EventGraph(checkpointer=...)` keeps the serializer of the checkpointer. Only `EventGraph.from_namespaces` puts a `NamespaceAwareSerde` on it. Otherwise, pass `serde=NamespaceAwareSerde(...)` to the checkpointer yourself.
- A migration of your own on an identity that the library migrates, for example a `split_event` on `HandlerRaised`, raises `ValueError` at construction. Declare it on a subclass of your own, which has its own identity.
- A framework split keys on the framework class only, so a subclass of `HandlerRaised` that you declared is not split. If 0.40.0 stored your subclass, its payload carries the `abandoned_for_deadline` key. Drop the key with a `@transform_fields` on your subclass. If your subclass can carry `True`, map the value to a field of your own before you pop it.

### Rolling back to an older release

An older release has no class for a new framework type. It fails on the first read with `Cannot revive langgraph_events._event.RunPausedOnDeadline`. Draining in-flight threads does not prevent this. The `events` channel is written whole at each checkpoint, so one step on the new release stores the whole history under the new identities. `rewrite_store()` also rewrites the old events. Before you roll back, give the serde of the older release read migrations that map each new type back to its old shape. For a rollback from 0.41.0 to 0.40.0:

```python
...  # Order: a namespace of your app
# On 0.40.0. 0.41.0 refuses this list, because its renames shadow live
# classes. Delete it when you upgrade again.
from langgraph_events import HandlerRaised, RunPaused
from langgraph_events.serde import Migration, NamespaceAwareSerde

LGE = "langgraph_events._event"


def flag_deadline(kw: dict) -> dict:
    return {**kw, "abandoned_for_deadline": True}


ROLLBACK_FROM_041 = (
    Migration.rename(old_module=LGE, old_qualname="HandlerAbandonedOnDeadline", to=HandlerRaised),
    Migration.transform_fields(module=LGE, qualname="HandlerAbandonedOnDeadline", transform=flag_deadline),
    Migration.rename(old_module=LGE, old_qualname="HandlerAbandonedOnSignal", to=HandlerRaised),
    Migration.rename(old_module=LGE, old_qualname="RunPausedOnDeadline", to=RunPaused),
    Migration.rename(old_module=LGE, old_qualname="RunPausedOnSignal", to=RunPaused),
)

serde = NamespaceAwareSerde(ROLLBACK_FROM_041, namespaces=[Order])
```

WARNING: a release that rewrote a value move stores the new module of the value. An older release cannot import that module, so it reads the value as raw data or `None`, with no error. Run [`restore`](migration-gate.md#backup-and-restore) before you roll back such a release.

A rollback to 0.51.0 or older also loses each pending `FoldReducer` write of a later release. A pending write is the write of a task that completed in a superstep where a sibling task interrupted or failed. The later release stores the fold write under an ext code that the older serde does not know. The older serde reads it as `None`, and the fold then replaces its state with `None`, with no error. A read migration cannot fix this. Before the rollback, resume or abandon each thread paused with a pending `FoldReducer` write.

## Moving a value class

A *value class* is an enum, a dataclass, a `NamedTuple` or a pydantic model in an event field or in a channel. A *stored value* is one instance of it in a checkpoint. LangGraph stores the instance under `(module, __name__)`. When the class moves, a stored value names a module that no longer holds the class, and LangGraph returns raw data with no error.

Decorate the class at its new location:

```python
from enum import StrEnum

from langgraph_events.serde import migrate_value_from


@migrate_value_from("shop.old_types")  # the bytes name shop.old_types:Currency
class Currency(StrEnum):  # the class now lives in shop.money
    EUR = "eur"
```

1. Run `baseline update`. The baseline records each value class in `values`, and the key `move shop.old_types:Currency` in `migrations`.
2. Deploy. The serde reads the old identity as the new one, at any depth, before LangGraph applies its allowlist. So `allowed_msgpack_modules` names the new module only.

    LangGraph logs `Deserializing unregistered type <module>.<Name>` for each value class that its allowlist does not name. The read still revives the class. With `LANGGRAPH_STRICT_MSGPACK=true`, LangGraph blocks the class and logs `Blocked deserialization of <module>.<Name>`. The value then reads as raw data. `topology.serde()` and `from_namespaces` take no allowlist. To allow the class, set `saver.serde = topology.serde().with_msgpack_allowlist([Currency])`, then build the graph with `EventGraph.of(topology, checkpointer=saver)`. In the default mode this call changes nothing, because LangGraph allows every class. A hand-built `NamespaceAwareSerde` takes `allowed_msgpack_modules=` directly.
3. Run `rewrite --apply --expect <fingerprint>`. An aliased read is a change, so the rewrite stores the new module, also in a channel that holds a value and no event.
4. In the next release, `check --previous` reports `survived-release` until you delete the decorator.

Pass `name=` when the class was also renamed: `@migrate_value_from("shop.old_types", name="Money")`. For a composite migration, use the raw operation: `Migration((MoveValue("shop.old_types", "Money", Currency),))`. The decorator raises `TypeError` on an `Event`. Use `@migrate_from` for an event class.

`legacy_write=True` raises `ValueError` with a value move. The write path has no way to name the old module, and an old release cannot import the new one. Drain the in-flight threads before the cutover, or drop `legacy_write` and accept read-only compatibility.

The serde finds a value class from the annotations of the event fields and the stored type of each reducer, also through a `TypedDict` or a `NamedTuple`. The walk follows a type alias, the class of a generic alias, and the enum of a `Literal` member. Three cases hide a class from the walk: a field typed `Any` or `object`, a name imported only under `TYPE_CHECKING`, and a subclass stored in a field typed as its base. A name imported only under `TYPE_CHECKING` also hides its real sibling in the same union. For each case, pass the class in `values=` of `NamespaceAwareSerde` or `topology.serde()`. A class in `values=` is recorded even when its module has the name of a standard-library module.

A reached class must be bound at module level under its `__name__`, because LangGraph revives it with one `getattr` on the module. `NamespaceAwareSerde` raises `ValueError` at construction for a class nested inside a class or a function. An enum below a pydantic model is the exception when its module does not bind it: the serde does not refuse it and does not record it. An enum below a model that its module binds is recorded. WARNING: on `langgraph-checkpoint` 4.1.1 an unbound enum reads as `None`, so the model cannot rebuild the value. Bind the enum at module level to prevent this damage. A `NamedTuple` below a pydantic model is not recorded either, because the model dump stores it as a plain tuple. Classes of the standard library, `pydantic`, `langchain_core`, `langgraph` and this library are not recorded.

WARNING: `PostgresSaver` stores a bare `str`, `int`, `float` or `bool` subclass inline, with no class name. So a `StrEnum` alone in a channel reads back as a plain `str`, and no move applies to it. A `StrEnum` inside a list, a dataclass or an event keeps its identity.

A rewrite refuses to remove the name of a value that does not revive alone. A healthy value that a model coerces can lose its class name. The refusal applies to any class, recorded or not. The class can come from your app, a framework package or the standard library.

A *damaged value* is a stored value with both of these facts:

1. Its stored record does not revive alone.
2. A new encoding of the revived value removes its class name or changes its stored payload.

The first fact clears a healthy enum that a pydantic model coerces to `str`, for example with `use_enum_values=True`. The second fact clears a nested enum that reads as raw data alone and that its model rebuilds. A module-level enum that the allowlist admits, and whose `_missing_` returns a member, revives alone, so it is not damaged. A `datetime` subclass is not judged, because LangGraph reads it only as an ISO string.

The check judges each stored value before any event migration runs, so a transform cannot hide a damaged value. It encodes the revived value, compares the class names and payloads with the stored records, then reads the new bytes again. A name that returns under another module is a re-export, and it is not damaged when the allowlist admits the new name. A healthy value that a migration removes is not damaged. A value inside an event of `drop=` is not judged.

WARNING: a migration that deletes, replaces, copies or wraps a damaged value is refused while the class or member stays deleted. To remove such a value, follow [Removing a damaged value on purpose](#removing-a-damaged-value-on-purpose).

WARNING: a refused thread makes the [`rewrite` plan of the deploy](migration-gate.md#a-checkpoint-that-a-plan-refuses) exit 1, so an old damaged value in a written channel can stop a deploy. Fix the class or add its live module to `allowed_msgpack_modules`, then rerun.

A write stores the live module of a class. WARNING: when `allowed_msgpack_modules` names only a re-export, the new bytes are blocked, and the next read returns raw data. So the rewrite refuses a thread when a value in a channel that it writes does not revive from the new bytes, also for a class that is not recorded. Add the live module to the allowlist, then rerun. A channel that the rewrite does not write keeps its bytes and is not refused. A saver that stores the checkpoint in one blob, such as `SqliteSaver`, writes every channel of a thread that the rewrite writes. A thread that needs no write is not checked. It stays `unchanged`, and the report names the damaged value under `reads as raw data`.

Known limit, unchanged by this check: a normal run or resume of a thread stores a damaged value as `None` or as raw data. The check covers only a rewrite. Fix the class or the allowlist before you resume a thread that holds a damaged value.

WARNING: the verdict `clean` does not cover a damaged value in a channel that the rewrite does not write. The thread stays `unchanged`, the report names the value under `reads as raw data`, and the deploy goes on. The value stays damaged in the store. To close this gap for good, follow [issue #168](https://github.com/cadance-io/langgraph-events/issues/168).

The rewrite also refuses a completed task write that holds a moved value. Resume or abandon that thread, then rerun.

The rewrite stores only the latest checkpoint of each thread. WARNING: after you delete the decorator, an older checkpoint of a thread still names the old module, so a read of that checkpoint loses the value. Do not time-travel to such a checkpoint. A latest checkpoint that still holds old bytes stays `unchanged`, and the `rewrite` output names the class under `reads as raw data`. That line does not fail the command.

### Removing a damaged value on purpose

This recipe is the value form of a [tombstone](retiring-interrupted.md#recovering-a-delete-first-deployment). To remove a damaged value, bring back the class or member for one release, and transform the value away. The library has no separate operation for this removal.

Release 1 brings back the member and declares the transform:

```python
from enum import Enum

from langgraph_events import IntegrationEvent
from langgraph_events.serde import transform_fields


class Color(Enum):
    RED = "red"
    BLUE = "blue"  # brought back for one release


def clear_blue(fields: dict[str, object]) -> dict[str, object]:
    color = fields.get("color")
    return {**fields, "color": None if color is Color.BLUE else color}


@transform_fields(clear_blue)
class Painted(IntegrationEvent):
    color: Color | None = None
    note: str = ""
```

Put `@transform_fields(...)` on each event class that stores the value. This form also works with `from_namespaces`, because the serde collects the decorator. The new value must be valid for the field. To store `None`, type the field `Color | None` and give it a default. For a hand-built serde, `Migration.transform_fields(target=Painted, transform=clear_blue)` in `migrations=` is the same operation.

1. Deploy release 1, then run `rewrite --apply --expect <fingerprint>`. The value is healthy when the transform removes it, so the check accepts the write.
2. If a reducer channel holds the value, rebuild that channel before release 2. The rewrite does not recompute a reducer.
3. In release 2, delete `BLUE` and the transform, then run `baseline update --previous <file>`. The thread reads `None` in `color` and keeps `note`. For a deleted member, the recipe ends here. The class keeps its `values` entry.
4. If you deleted a whole class, `check` now reports `uncovered-value`, because `values` is cumulative. Delete the entry of the class from `values` in the baseline file by hand, as for a tombstone. No command removes it. The gate then passes.

The transform above reaches only an event. To clear a channel that a reducer derives from events, replay the reducer while the member is back, and store the result:

```python
...  # checkpointer, config and latest_color come from your app
from langgraph_events.serde import replay_reducer

tup = checkpointer.get_tuple(config)  # config names thread_id and checkpoint_ns
checkpoint = tup.checkpoint
rebuilt = replay_reducer(latest_color, checkpoint["channel_values"]["events"])
old = checkpoint["channel_versions"]["latest_color"]
new = checkpointer.get_next_version(old, None)
checkpoint["channel_values"]["latest_color"] = rebuilt
checkpoint["channel_versions"]["latest_color"] = new
for seen in checkpoint["versions_seen"].values():
    if seen.get("latest_color") == old:
        seen["latest_color"] = new
checkpointer.put(
    tup.parent_config or config, checkpoint, tup.metadata, {"latest_color": new}
)
```

WARNING: if you skip the replay, the channel keeps the value, and the value is damaged again after release 2. A channel that no reducer derives from events has no such path, so a damaged value there stays refused until the class or member is back.

## Reshaping the fields of a value class

A value class can keep its name when one of its fields is dropped, merged or retyped. LangGraph revives a stored value with the constructor of the class and the stored fields. When a pydantic constructor refuses them, LangGraph falls back to `model_construct`, which drops an unknown field with no error. An event transform runs after this revive, so it cannot see the old field. Put `@transform_fields` on the value class itself:

```python
from typing import Any, Literal

from pydantic import BaseModel

from langgraph_events.serde import transform_fields


def legacy_speed(fields: dict[str, Any]) -> dict[str, Any]:
    if "express" in fields:  # tolerate a value that the current release wrote
        fields["speed"] = "express" if fields.pop("express") else "standard"
    return fields


@transform_fields(legacy_speed)
class Shipping(BaseModel):  # the old class had ``express: bool``
    speed: Literal["standard", "express"] | None = None
    address: str
```

The transform runs on the stored fields of each record of the class, before LangGraph builds it. A record is a value that LangGraph stores under its own name: a dataclass, a `NamedTuple` or a pydantic model in an event field, in a channel, or in a field of a dataclass. The transform follows the rules of a class-stage [event transform](#dropping-merging-or-retyping-a-field):

- It receives a copy of the stored fields, with each stored value revived, for example a `UUID` or an enum member.
- The return value replaces the stored fields.
- It must return its input unchanged when the input already has the live shape, because it also reads the values that the current release writes. When a transform changes a value of the live shape, `check` passes. A rewrite plan reads each thread that holds such a value as `needs a rewrite`, also a value that the current release wrote. Nothing tells it apart from a needed migration. See [What the gate does not verify](#what-the-gate-does-not-verify).
- It needs a stable name, and a class has one transform.
- For a hand-built serde, `Migration.transform_fields(target=Shipping, transform=legacy_speed)` in `migrations=` is the same operation.
- A transform that raises, returns a non-dict, or returns a value that LangGraph cannot encode, fails the read with `Cannot revive the value <module>:<name>: TransformFields raised <Type>: <message>`. Under a rewrite plan, the thread is refused, and the reason names the class.

LangGraph always receives the fields that the transform returns. A rewrite stores the record again only when a value or a type changed. `1` and `True` are different types. A changed order of keys or of set members is not a change, so a second rewrite plan is `unchanged`. An event follows the same rule.

### A value inside a pydantic dump

A pydantic model stores each nested model and dataclass in its dump as a plain dict, with no class name. So a transform cannot find the nested class there. The transform of the named record that holds the dump must call it. A named record is the outermost pydantic model that LangGraph stores under its own name.

```python
def legacy_order(fields: dict[str, Any]) -> dict[str, Any]:
    if isinstance(fields.get("shipping"), dict):  # None when the gate probes it
        fields["shipping"] = legacy_speed(fields["shipping"])
    fields["returns"] = [legacy_speed(r) for r in fields.get("returns") or []]
    return fields


@transform_fields(legacy_order)
class Order(BaseModel):
    shipping: Shipping  # a plain dict in the dump of Order
    returns: list[Shipping] = []
```

A class that sits only inside a dump needs no `@transform_fields` of its own. The transform of the record can call any plain function, such as `legacy_speed`.

The same rule holds at any depth. When `Cart` holds `Order` in its dump, and `Order` holds `Shipping`, the record is `Cart`. Its transform reaches `fields["order"]["shipping"]`:

```python
def legacy_cart(fields: dict[str, Any]) -> dict[str, Any]:
    order = fields.get("order")
    if isinstance(order, dict):
        fields["order"] = legacy_order(order)
    return fields
```

A model that holds itself, for example a tree node with `children: list[Node]`, is its own record. Its transform must call itself on each child.

`NamespaceAwareSerde` raises `ValueError` at construction when a dump holds a class with a transform and the record of the dump has none. The message names the record, the field path and the call to add. A dump holds a `NamedTuple` as a list of its items, not as a dict. Build its fields with `dict(zip(Pair._fields, items))` before you call its transform.

The `revive` rule of `check` proves that the transform of the record handles each place. Serde construction only proves that the record has a transform.

`Shipping` keeps its own `@transform_fields` for the values that an event field holds directly. Both transforms read the same stored shape.

### Refusals

`NamespaceAwareSerde` raises `ValueError` at construction in these cases:

| Case | Reason |
|---|---|
| `@transform_fields` on an enum | LangGraph stores a member by its value, with no field names |
| `@transform_fields` on a pydantic root model | LangGraph stores its root value, with no field names. Put the transform on the class that holds it |
| `@transform_fields` on a `TypedDict` | LangGraph stores a `TypedDict` as a plain dict with no class name. Put the transform on the class that holds it |
| `@transform_fields` on a `NamedTuple` of a module of the standard library or of a framework package | The serde does not read such a class by name. Pass it in `values=` |
| A class with a transform inside a pydantic root model | A root model stores its root with no field names, so no transform can run there. Hold the class in a pydantic model or a dataclass |
| A transform keyed on a class that is neither an event nor a value class stored by name | The transform would never run |
| A transform keyed on the old identity of a [move](#moving-a-value-class) | A move relabels the old identity first, so key the transform on the live class |
| `@backfill` or `@split_event`, or their operations, on a class that is not an event | They run on an event only. Use `@transform_fields` to add or reshape a field |
| `legacy_write=True` | A transform runs on read and has no inverse. See [Rolling deploys](#rolling-deploys) |

### What the gate does not verify

The shape of a place comes from its annotation. `check` places a dataclass, a `TypedDict` or a pydantic model under `T`, `T | Other`, `list`, `tuple`, `Sequence`, `dict`, `Mapping`, a type alias and a `NewType`. It passes, and prints `not verified <class> at <place>`, in these cases:

- The dump holds a value class in another form, for example a `NamedTuple`, a pydantic root model, or a generic container.
- The value class is a pydantic root model. The gate prints its place as `root`.
- A template would hold more than 2000 fields. The gate then cuts the deepest places.

A pydantic class with a `before` or `wrap` model validator, or with a `validation_alias`, can convert old field names itself. The gate cannot run a validator on a stored value, so the field names decide for such a class too:

| The stored names | `check` |
|---|---|
| fit the live class | passes and prints nothing |
| do not fit, and the class has no transform | fails with `unrevivable-value`. The finding says `<class> has a validator or an alias that can convert these fields: <problems>. The gate cannot run a validator.`, and asks to add `@transform_fields` that converts them, so the rewrite migrates the stored data |
| fit after the transform of the class | passes |

The `<problems>` name only the stored fields or tags that the class does not accept. A finding whose only problem is a required field that is not stored gets no such sentence.

Pydantic ignores an unknown field by default. So a stored field that the validator does not convert, and that the class does not accept, also fails `check`. The rewrite plan judges each real stored value of the class with its constructor. See [A checkpoint that a plan refuses](migration-gate.md#a-checkpoint-that-a-plan-refuses).

Test the transform on a stored value for each place that `check` prints. A recursive model is judged down to its first child. The rule judges names, not value types, so it does not report a field that changed from `int` to `str`. For the same reason, `check` passes and prints nothing in these cases:

- A plain value became a class, for example `x: int` became `x: Inner`.
- An optional class became required, for example `x: Inner | None = None` became `x: Inner`.
- An optional plain value became required, for example `note: str | None = None` became `note: str`.
- A field got a new constraint, for example `Field(pattern=...)` or `Field(gt=0)`.

A stored `None` or a stored plain value at such a place does not fail the read. LangGraph builds the value with `model_construct`, with no validation, and the field keeps the old value. Make the transform replace the old value with the fields of the class, or with a value that the constraint accepts. The rewrite plan judges each real stored value with the class, so it refuses such a thread. See [A checkpoint that a plan refuses](migration-gate.md#a-checkpoint-that-a-plan-refuses).

| What the transform does | What catches it |
|---|---|
| It changes a value that already has the live shape, for example `fields["unit"] = "percent"` | `check` passes. A rewrite plan reads each thread that holds such a value as `needs a rewrite`, also a value that the current release wrote. Nothing tells it apart from a needed migration. |

### Reaching the class

The serde reaches a value class from the annotations of the event fields and the stored type of each reducer. A class of a third-party package counts as your own class, because LangGraph stores it by name. So the baseline records its shape, and an upgrade of the package that changes a field gives `baseline-stale` and can fail the `revive` rule. A class behind a field typed `Any` or `object` is not reached, so its transform does nothing. The serde then warns with `UnreachableMigrationWarning`, and `check` reports `value-transform-out-of-scope`. Pass the class in `values=`. `EventGraph.from_namespaces` takes no `values=`. Build the serde from the topology instead:

```python
from langgraph_events import EventGraph, EventTopology

topology = EventTopology.from_namespaces(Shop)  # the same namespaces as the graph
saver.serde = topology.serde(values=[Shipping])
graph = EventGraph.of(topology, checkpointer=saver)
```

LangGraph logs `Deserializing unregistered type <module>.<Name>` for each value class that `allowed_msgpack_modules` does not name. The read still revives the class. To allow the classes, see step 2 of [Moving a value class](#moving-a-value-class). In the default mode, an allowlist does not stop the log. Only `LANGGRAPH_STRICT_MSGPACK=true` changes it, and that mode blocks each class that the allowlist does not name.

### The lifecycle

1. Run `baseline update`. The baseline records the key `transform shop.orders:Shipping via shop.orders:legacy_speed` in `migrations`, and the stored shape of each value class in `values`.
2. Run `check`. The baseline holds each shape that a release stored for a value class, as a payload template. The shape of a pydantic model includes the fields of each class that its dump holds, at each place. The `revive` rule sends each shape through the real read path, transforms included, and judges the field names at each place. Each of these changes fails the rule:
    - A field was dropped or renamed, and no transform removes the old name. This includes a class that only a pydantic dump holds.
    - A required field was added, and no transform adds it.
    - The transform of a record misses a place in its dump, for example `returns[]`.
    - A place changed its container, for example from `Shipping` to `list[Shipping]`.
    - A transform is not idempotent. The rule reads each payload that it sends a second time, and a change fails. A change that depends on a stored value, such as a counter, is not detected.

    The rule sends the value of a field whose annotation is a `Literal` with one `str`, `int` or `bool` value, for example `kind: Literal["event"]`. So each option of a union carries its own tag, and a transform can branch on the tag. When the fields at a place hold the tag of an option, the rule judges them against each option with that tag only. When they hold a tag that no option has, the rule fails with `<place>: no option accepts the tag '<tag>'`. A tag field that holds another value than the `Literal` of its class fails too. The rule sends `None` for each other plain value, an enum member included. It sends a `dict` for each class in a dump, and also `None` when the place is optional. Guard each value that the transform reads.

3. Deploy, then run the post-deploy rewrite. Each command, the source of the fingerprint and the backup are in [The steps](migration-gate.md#the-steps).
4. In the next release, `check --previous` reports `survived-release` until you delete the decorator and the transform.

A pydantic model whose class refuses its stored fields still reads. LangGraph builds it with `model_construct`, with no validation, so its fields hold raw data. Pydantic can then warn `PydanticSerializationUnexpectedValue` when the value is written. A `rewrite` plan refuses such a thread with `<module>:<name>: <place>: <error type> revives raw`. So the plan is not clean, and `--apply` does not write the thread. Add or fix the transform, then plan again. The plan judges every pydantic value of the store with the call of LangGraph's reader, on the real stored fields. A class that refuses its own valid data, for example through a strict tuple field, also refuses its thread. Fix the class, or pass `--accept raw-revive`. To judge a value, the plan builds it once more with its constructor, so its validators run again.

A read of a record whose bytes hold the module and the name of a class with a transform revives the fields and runs the transform. This applies to the values that the current release writes too. The read of any other value record pays one byte search.

## What is not migrated

- **The fields of a non-Event payload**, such as a Pydantic model, a plain dataclass or a LangGraph `Interrupt` wrapper, go through LangGraph's default serde. A move of the class is migrated, see [Moving a value class](#moving-a-value-class). A change to the fields of a dataclass or a pydantic model is migrated with `@transform_fields`, see [Reshaping the fields of a value class](#reshaping-the-fields-of-a-value-class). A change to the fields of any other class is not. An event nested inside `Interrupt.value` is migrated.
- **A value class deleted with no successor** has no separate retirement operation. Keep the class, declare a move onto a class that replaces it, or follow [Removing a damaged value on purpose](#removing-a-damaged-value-on-purpose), which ends with a hand-deleted `values` entry.
- **A reducer channel rename** is a LangGraph channel-routing concern. See [What changes safely](#what-changes-safely).
- **A payload that `ormsgpack` refuses to encode** raises at the source, with no fallback. The library has no extension point for the encoder.
- **A non-reducer channel value** has no rebuild path. Recovery is custom: read, transform, then write back through the put API of the saver.

## Testing your migrations

Run [the migration gate](migration-gate.md#the-migration-gate) in a test with `assert_migration_gate`. The gate is static. It proves that an alias exists, not that a specific payload or resume works.

### Testing handler recovery

`assert_resume_recovers` runs the real interrupt and resume path:

```python
...  # await_input, handle_confirm, gather_input, Started and Confirmed come from your app
from langgraph.checkpoint.memory import MemorySaver

from langgraph_events import EventGraph
from langgraph_events.serde import assert_resume_recovers


def test_rename_keeps_checkpoints_resumable():
    saver = MemorySaver()  # `before` and `after` must share one checkpointer
    before = EventGraph([await_input, handle_confirm], checkpointer=saver)
    # `gather_input` is `await_input` renamed, with @on(previously="await_input")
    after = EventGraph([gather_input, handle_confirm], checkpointer=saver)

    assert_resume_recovers(before, after, seed=Started(...), resume_with=Confirmed())
```

The call invokes `before` with `seed`, which must pause through `Interrupted`. It resumes `after` with `resume_with` on the same checkpoint, and asserts that a `Resumed` was emitted. A silent drop or a `halt` fails the assertion. It returns the log for further assertions.

`synthesize_legacy_payload(module, qualname, kwargs)` builds the bytes that an earlier release wrote. Pass them to `serde.loads_typed` and assert the class, as under [Splitting](#splitting-one-stored-event-into-two-on-a-payload-value). Use it only when the shape of a field drifted. A failing test is a dataclass `TypeError` on the missing field.
