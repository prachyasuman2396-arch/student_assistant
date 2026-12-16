"""Per-request LLM token budget.

A budget is opened for each chat request; every LLM call made while it is active
(planner, workers, aggregator, memory) is charged against it by the LLM router.
When the budget is spent, further calls raise ``BudgetExceededError``.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, Optional

from app.core.config import settings


class BudgetExceededError(RuntimeError):
    """The request used its LLM token allowance."""


class RequestBudget:
    def __init__(self, max_tokens: int) -> None:
        self.max_tokens = max_tokens
        self.used = 0
        self.cost_usd = 0.0

    @property
    def remaining(self) -> int:
        return max(self.max_tokens - self.used, 0)

    def ensure_available(self) -> None:
        if self.used >= self.max_tokens:
            raise BudgetExceededError(f"Request token budget of {self.max_tokens} exhausted.")

    def charge(self, tokens: int) -> None:
        self.used += max(int(tokens or 0), 0)

    def charge_cost(self, usd: float) -> None:
        self.cost_usd += max(float(usd or 0.0), 0.0)


_current: ContextVar[Optional[RequestBudget]] = ContextVar("llm_request_budget", default=None)


def current_budget() -> Optional[RequestBudget]:
    return _current.get()


@contextmanager
def request_budget(max_tokens: Optional[int] = None) -> Iterator[RequestBudget]:
    budget = RequestBudget(max_tokens or settings.LLM_MAX_TOKENS_PER_REQUEST)
    token = _current.set(budget)
    try:
        yield budget
    finally:
        _current.reset(token)


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token) for providers that don't report usage."""
    return max(len(text) // 4, 1) if text else 0
