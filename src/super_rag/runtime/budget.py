"""Deterministic request-budget accounting with a protected synthesis reserve."""

from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RunnerStage(StrEnum):
    validation = "validation"
    planning = "planning"
    retrieval = "retrieval"
    admission = "admission"
    assessment = "assessment"
    claims = "claims"
    verification = "verification"
    answer_planning = "answer_planning"
    context_compilation = "context_compilation"
    synthesis = "synthesis"
    audit = "audit"
    disclosure = "disclosure"


_SYNTHESIS_STAGES = frozenset(
    {
        RunnerStage.answer_planning,
        RunnerStage.context_compilation,
        RunnerStage.synthesis,
        RunnerStage.audit,
        RunnerStage.disclosure,
    }
)


class RequestBudget(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    total_ms: int = Field(default=30_000, ge=100, le=3_600_000)
    synthesis_reserve_ms: int = Field(default=5_000, ge=0, le=3_600_000)
    retry_limit: int = Field(default=1, ge=0, le=10)
    max_retrieval_rounds: int = Field(default=3, ge=1, le=20)
    max_answer_revisions: int = Field(default=1, ge=0, le=10)
    retrieval_concurrency: int = Field(default=2, ge=1, le=32)
    stage_limits_ms: dict[RunnerStage, int] = Field(default_factory=dict, max_length=50)

    @model_validator(mode="after")
    def _reserve_fits(self) -> RequestBudget:
        if self.synthesis_reserve_ms >= self.total_ms:
            raise ValueError("synthesis reserve must be smaller than total request budget")
        if any(limit <= 0 for limit in self.stage_limits_ms.values()):
            raise ValueError("stage budget limits must be positive")
        return self


class BudgetExhaustedError(TimeoutError):
    """Raised before work would consume protected or exhausted budget."""


class BudgetLedger:
    def __init__(self, budget: RequestBudget, *, granted_search_ms: Callable[[], int] | None = None) -> None:
        self._granted_search_ms = granted_search_ms
        self._spent_search_credit_ms = 0
        self.budget = budget
        self.remaining_ms = budget.total_ms
        self._consumed_by_stage: dict[RunnerStage, int] = {}

    @property
    def consumed_by_stage(self) -> dict[RunnerStage, int]:
        return dict(self._consumed_by_stage)

    def available_for(self, stage: RunnerStage) -> int:
        available = self.remaining_ms
        if stage not in _SYNTHESIS_STAGES:
            available = max(0, available - self.budget.synthesis_reserve_ms)
        if stage == RunnerStage.retrieval and self._granted_search_ms is not None:
            available += self._granted_search_ms() - self._spent_search_credit_ms
        limit = self.budget.stage_limits_ms.get(stage)
        if limit is not None:
            spent = self._consumed_by_stage.get(stage, 0)
            available = min(available, max(0, limit - spent))
        return available

    def require(self, stage: RunnerStage, requested_ms: int = 1) -> int:
        if requested_ms <= 0:
            raise ValueError("requested budget must be positive")
        available = self.available_for(stage)
        if available < requested_ms:
            raise BudgetExhaustedError(
                f"stage {stage.value!r} requested {requested_ms} ms with {available} ms available"
            )
        return min(requested_ms, available)

    def consume(self, stage: RunnerStage, charged_ms: int) -> int:
        if charged_ms < 0:
            raise ValueError("charged duration cannot be negative")
        if charged_ms:
            self.require(stage, charged_ms)
        base_charge = charged_ms
        if stage == RunnerStage.retrieval and self._granted_search_ms is not None:
            # A search grant pays only for work beyond the base search allowance.
            # The original balance and synthesis reserve retain their meaning.
            base_charge = min(charged_ms, max(0, self.remaining_ms - self.budget.synthesis_reserve_ms))
            self._spent_search_credit_ms += charged_ms - base_charge
        self.remaining_ms -= base_charge
        self._consumed_by_stage[stage] = self._consumed_by_stage.get(stage, 0) + charged_ms
        return self.remaining_ms

    def charge_attempt(self, stage: RunnerStage, elapsed_ms: int) -> int:
        """Charge completed work up to its admitted budget, then report any overrun."""

        if elapsed_ms < 0:
            raise ValueError("elapsed duration cannot be negative")
        available = self.available_for(stage)
        charged = min(elapsed_ms, available)
        self.consume(stage, charged)
        if elapsed_ms > available:
            raise BudgetExhaustedError(
                f"stage {stage.value!r} used {elapsed_ms} ms with {available} ms admitted"
            )
        return self.remaining_ms


__all__ = [
    "BudgetExhaustedError",
    "BudgetLedger",
    "RequestBudget",
    "RunnerStage",
]
