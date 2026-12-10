"""The deploy step: rewrite the live set of a target's store until it reads clean.

:func:`rewrite_live_set` refuses before it opens the store when the running
code does not hold the expected migrations. It then rewrites the latest
root checkpoint of each thread and plans again,
until a plan reads every checkpoint unchanged or the passes run out. Only
that last plan decides the outcome.
"""

import enum
import functools
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

from langgraph_events.serde.migrations._target import TargetError

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import TextIO

    from langgraph_events import EventStore
    from langgraph_events._rewrite import RewriteReport, RewriteStatus
    from langgraph_events.serde.migrations._core import MigrationSet
    from langgraph_events.serde.migrations._gate import Invocation
    from langgraph_events.serde.migrations._target import MigrationTarget, Snapshot


@dataclass(frozen=True)
class WrongRelease:
    """The running code does not hold the migrations the caller expects.

    ``running_labels`` lists the label of each migration the running code
    holds, so the operator can see which release runs.
    """

    expected: str
    running: str
    running_labels: tuple[str, ...]

    def render(
        self, invocation: Invocation, *, apply: bool, accept: Accept | None = None
    ) -> str:
        """The two fingerprints, the running migrations, then the next command.

        *apply* keeps the caller's ``--apply`` in the command, and *accept*
        keeps each of its ``--accept`` words.
        """
        labels = ", ".join(self.running_labels) or "none"
        return "\n".join(
            (
                f"lge rewrite: wrong release. The running code holds the "
                f"migrations {self.running}, not {self.expected}.",
                f"  running migrations: {labels}",
                f"  Run the command in the release whose baseline gives "
                f"{self.expected}: "
                f"{invocation.rewrite(self.expected, apply=apply, accept=accept)}",
            )
        )


@functools.total_ordering
class Verdict(enum.Enum):
    """The worst state of a checkpoint in the last plan of a live-set
    rewrite.

    The members are in order, from best to worst, and compare in that
    order. ``str()`` gives the value, the word that ``--accept`` takes.
    """

    CLEAN = "clean"
    """The last plan reads every checkpoint unchanged."""
    REWRITE = "rewrite"
    """The last plan reads a checkpoint as a rewrite, and refuses none."""
    REFUSED = "refused"
    """The last plan refuses a checkpoint."""

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Verdict):
            return NotImplemented
        members = list(Verdict)
        return members.index(self) < members.index(other)

    def __str__(self) -> str:
        return self.value


RAW_REVIVE = "raw-revive"
"""The ``--accept`` word that accepts a pydantic value that LangGraph builds
with no validation."""

_RAW_REVIVE_REMEDY = (
    "A value revives raw when LangGraph's constructor refuses its stored "
    "fields. LangGraph then builds the value with model_construct and no "
    "validation. If the stored shape is old, add or fix @transform_fields on "
    "the class. If a stored value breaks a constraint of the class, make the "
    "transform convert the value, or relax the constraint. If the class "
    "revives raw by its own design, fix the class. Then rerun, or pass "
    "--accept raw-revive to keep the raw value. Each later plan refuses the "
    "value again while the store holds it, unless it gets --accept raw-revive "
    "too. See 'Reshaping the "
    "fields of a value class' in docs/event-migrations.md."
)
"""The remedy of each thread that a raw value refuses, printed once."""


class Accept(NamedTuple):
    """What a ``rewrite`` run accepts: the worst verdict of the last plan
    that still exits 0, and a pydantic value that LangGraph builds with no
    validation."""

    verdict: Verdict = Verdict.CLEAN
    raw_revive: bool = False

    @classmethod
    def parse(cls, words: Sequence[str]) -> Accept:
        """The words of each ``--accept``.

        Raises:
            ValueError: when *words* name more than one verdict.
        """
        verdicts = [Verdict(word) for word in words if word != RAW_REVIVE]
        if len(verdicts) > 1:
            raise ValueError(
                f"--accept takes one verdict, and it got "
                f"{', '.join(map(str, verdicts))}. Give the worst verdict of the "
                f"last plan that still exits 0."
            )
        return cls(verdicts[0] if verdicts else Verdict.CLEAN, RAW_REVIVE in words)

    @property
    def flags(self) -> str:
        """The ``--accept`` flags, each with a leading space."""
        words = [str(self.verdict)] if self.verdict is not Verdict.CLEAN else []
        words += [RAW_REVIVE] if self.raw_revive else []
        return "".join(f" --accept {word}" for word in words)


def _verdict_of(status: RewriteStatus) -> Verdict:
    if status == "unchanged":
        return Verdict.CLEAN
    return Verdict(status)


@dataclass(frozen=True)
class LiveSetOutcome:
    """Every apply pass and the last plan.

    Each report holds one ``ThreadRewrite`` per thread.
    *accept_raw_revive* is the flag that each plan ran with.
    """

    passes: tuple[RewriteReport, ...]
    final: RewriteReport
    accept_raw_revive: bool = False

    @property
    def verdict(self) -> Verdict:
        """The worst state of a checkpoint in the last plan."""
        return max(
            (_verdict_of(thread.status) for thread in self.final.threads),
            default=Verdict.CLEAN,
        )

    @property
    def clean(self) -> bool:
        """The last plan reads every checkpoint unchanged."""
        return self.verdict is Verdict.CLEAN

    def accepted(self, accept: Verdict) -> bool:
        """The verdict is *accept* or better. The ``rewrite`` command exits
        0 exactly when this is true for its ``--accept``."""
        return self.verdict <= accept

    def render(
        self,
        invocation: Invocation,
        expect: str,
        accept: Verdict = Verdict.CLEAN,
    ) -> str:
        """The verdict, each checkpoint that is not clean, then the next command.

        A checkpoint that the last plan reads as a rewrite also names the
        reason when the last pass refused to write it, and each event class
        that the rewrite drops, with its count of events. The next command is
        printed when the last plan reads a checkpoint as a rewrite, and the
        verdict is not accepted or the passes ran out. A refused
        checkpoint needs the action that its reason names first. When the
        last plan holds a raw value that the run accepted, the head names
        each ``--accept`` word, also for a clean plan, and a last note says
        that each later plan needs ``--accept raw-revive`` too.
        """
        head = self.final.summary
        damaged = dict.fromkeys(
            line
            for report in (*self.passes, self.final)
            for t in report.threads
            for line in t.value_lines
        )
        raw_accepted = self.accept_raw_revive and any(
            t.values is not None and t.values.raw for t in self.final.threads
        )
        if self.clean and not raw_accepted:
            return "\n".join((f"lge rewrite: clean (last plan: {head})", *damaged))
        accepted = self.accepted(accept)
        if accepted:
            flags = Accept(accept, self.accept_raw_revive).flags.strip()
            verdict = f"accepted, {self.verdict} ({flags}; last plan: {head})"
        else:
            verdict = f"not clean (last plan: {head})"
        lines = [f"lge rewrite: {verdict}"]
        last_pass = self.passes[-1].threads if self.passes else ()
        pass_refusals = {
            t.thread_id: t.reason for t in last_pass if t.status == "refused"
        }
        for thread in self.final.threads:
            if thread.status == "rewrite":
                refusal = pass_refusals.get(thread.thread_id)
                migrates = (
                    f", migrates {thread.migrated_label}" if thread.migrated else ""
                )
                drops = f", drops {thread.dropped_label}" if thread.dropped else ""
                suffix = f", the last pass refused it: {refusal}" if refusal else ""
                lines.append(
                    f"  {thread.thread_id}: needs a rewrite{migrates}{drops}{suffix}"
                )
            elif thread.status == "refused":
                lines.append(f"  {thread.thread_id}: refused, {thread.reason}")
        lines.extend(damaged)
        if not self.accept_raw_revive and any(
            t.values is not None and t.values.raw for t in self.final.refused
        ):
            lines.append(f"  {_RAW_REVIVE_REMEDY}")
        if raw_accepted:
            lines.append(
                f"  Each later plan refuses these values again while the store "
                f"holds them, unless it gets --accept {RAW_REVIVE} too."
            )
        if _to_rewrite(self.final) and (self.passes or not accepted):
            if self.passes:
                noun = "pass" if len(self.passes) == 1 else "passes"
                lines.append(
                    f"  The store did not settle after {len(self.passes)} {noun}."
                )
            command = invocation.rewrite(
                expect, apply=True, accept=Accept(accept, self.accept_raw_revive)
            )
            lines.append(f"  Run: {command}")
            if self.final.refused:
                lines.append(
                    "  The rewrite skips each refused thread. Do the action that "
                    "its reason names, then run the rewrite again."
                )
        return "\n".join(lines)


def rewrite_live_set(
    target: MigrationTarget,
    *,
    expect: str,
    apply: bool,
    passes: int = 3,
    log: TextIO | None = None,
    accept_raw_revive: bool = False,
) -> LiveSetOutcome | WrongRelease:
    """Rewrite the latest root checkpoint of every thread in the store of
    *target*, then plan again.

    *expect* is the migration fingerprint of the release that must run.
    The code is compared before the store is opened. With *apply*, each
    pass rewrites the checkpoints that the last plan did not read
    unchanged, and logs one line to *log*, by default ``sys.stderr``. A
    run that writes during a pass can leave a checkpoint with old bytes,
    so the next plan reads it as not clean and the next pass rewrites it.
    A pass rewrites only the checkpoints that the last plan reads as a
    rewrite. The loop stops when no such checkpoint is left, because a
    refused checkpoint changes only when a person acts. Without *apply*,
    the function only plans.

    Each plan reports a stored instance of a class in ``drop`` of *target*
    as a rewrite, and each apply pass drops it. See :class:`MigrationTarget`.
    *accept_raw_revive* goes to each plan and each pass. See
    :meth:`EventStore.plan_rewrite`.

    Raises:
        ValueError: when *passes* is below 1, or when the graph cannot be
            rewritten, for example under ``legacy_write=True``.
        TargetError: when *target* has no ``store``, or no
            ``NamespaceAwareSerde``, when ``retired=`` of the graph does not
            list a class in ``drop``, when the serde does not revive such a
            class, when ``store`` returns an async context manager, or
            when the saver that ``store`` opens holds a serde with other
            migrations than the code.
    """
    if passes < 1:
        raise ValueError(f"passes must be 1 or more, got {passes}.")
    running = target.snapshot().migrations
    if running.fingerprint != expect:
        return WrongRelease(
            expected=expect,
            running=running.fingerprint,
            running_labels=tuple(sorted(key.label for key in running.keys)),
        )
    out = sys.stderr if log is None else log
    with target.open_store() as saver:
        store = _same_serde(target.build(saver), running)
        plan_rewrite = functools.partial(
            store.plan_rewrite, drop=target.drop, accept_raw_revive=accept_raw_revive
        )
        rewrite_store = functools.partial(
            store.rewrite_store, drop=target.drop, accept_raw_revive=accept_raw_revive
        )

        def plan() -> RewriteReport:
            return plan_rewrite(thread_ids=target.thread_ids(saver))

        reports: list[RewriteReport] = []
        final = plan()
        while apply and _to_rewrite(final) and len(reports) < passes:
            report = rewrite_store(thread_ids=_to_rewrite(final))
            reports.append(report)
            skipped = len(final.refused)
            noun = "thread" if skipped == 1 else "threads"
            skips = f" (skips {skipped} refused {noun})" if skipped else ""
            out.write(f"pass {len(reports)}{skips}: {report}\n")
            final = plan()
    return LiveSetOutcome(tuple(reports), final, accept_raw_revive)


def _same_serde(live: Snapshot, code: MigrationSet) -> EventStore:
    """The store built on the real saver, when its serde holds the
    migrations of the code. A saver that already holds a
    ``NamespaceAwareSerde`` keeps it, so the graph factory does not decide
    the serde that writes."""
    if live.migrations.fingerprint != code.fingerprint:
        raise TargetError(
            f"The saver that store= opens holds its own serde, with the "
            f"migrations {live.migrations.fingerprint}. The graph built on an "
            f"empty saver holds {code.fingerprint}, and the gate and the "
            f"--expect fence judge those. Set the serde in the graph factory, "
            f"not in the store."
        )
    return live.store


def _to_rewrite(report: RewriteReport) -> list[str]:
    """The threads that a pass can change. A plan refuses a checkpoint
    that only a person can clear, so a pass leaves it out."""
    return [t.thread_id for t in report.threads if t.status == "rewrite"]
