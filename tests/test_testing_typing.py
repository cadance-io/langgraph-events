"""Static typing assertions for ``TestThread.answer()`` and ``open_questions``.

These are checked by **mypy**, not pytest. The bodies are typing-only.
Run: ``uv run mypy tests/test_testing_typing.py``

Under strict ``warn_unused_ignores`` an unused ignore is an error, so each
ignore below proves that mypy rejects that call.
"""

from typing import TYPE_CHECKING, assert_type

from langgraph_events import IntegrationEvent, Interrupted

if TYPE_CHECKING:
    from langgraph_events.testing import TestThread


class OrderPlaced(IntegrationEvent):
    total: float = 0


class ApprovalRequested(Interrupted):
    total: float = 0


class UrgentApprovalRequested(ApprovalRequested):
    reason: str = ""


class CountRequested(Interrupted):
    sku: str = ""


class Approved(IntegrationEvent):
    pass


async def valid_calls(
    thread: TestThread, maybe_to: type[ApprovalRequested] | None
) -> None:
    assert_type(thread.open_questions, tuple[Interrupted, ...])
    await thread.answer(Approved())
    await thread.answer(Approved(), to=ApprovalRequested)
    await thread.answer(Approved(), to=UrgentApprovalRequested)
    await thread.answer(Approved(), to=CountRequested, where=lambda q: q.sku == "a")
    await thread.answer(
        Approved(),
        to=Interrupted,
        where=lambda q: q == CountRequested(sku="a"),
    )
    await thread.answer(Approved(), to=maybe_to)


async def invalid_calls(thread: TestThread) -> None:
    await thread.answer(Approved(), where=lambda q: True)  # type: ignore[call-overload]
    await thread.answer(Approved(), to=OrderPlaced)  # type: ignore[type-var]
    await thread.answer(
        Approved(),
        to=CountRequested,
        where=lambda q: q.missing == "a",  # type: ignore[attr-defined]
    )
    await thread.answer(Approved(), to="ask_approval")  # type: ignore[call-overload]
    await thread.answer(Approved(), to=ApprovalRequested())  # type: ignore[call-overload]
    await thread.answer(Approved(), asked_by="ask_approval")  # type: ignore[call-overload]
