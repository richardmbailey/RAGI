"""Typed, redacted observations emitted by real benchmark execution stages."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.contracts import canonical_digest


class RuntimeStage(StrEnum):
    reconstruction = "reconstruction"
    retrieval = "retrieval"
    evidence_selection = "evidence-selection"
    sufficiency = "sufficiency"
    reasoning = "reasoning"
    synthesis = "synthesis"
    citation = "citation"
    memory = "memory"
    operations = "operations"
    scoring = "scoring"


class RuntimeStageState(StrEnum):
    completed = "completed"
    failed = "failed"
    not_applicable = "not-applicable"


class RuntimeStageObservation(BaseModel):
    """One self-authenticating runtime observation without source or answer text."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "ragi-runtime-stage-observation.v1"
    stage: RuntimeStage
    state: RuntimeStageState
    input_candidate_ids: tuple[str, ...] = ()
    selected_ids: tuple[str, ...] = ()
    dropped_ids: tuple[str, ...] = ()
    budgets: dict[str, int] = Field(default_factory=dict)
    latency_ms: float = Field(ge=0, allow_inf_nan=False)
    retrieval_calls: int = Field(ge=0)
    model_calls: int = Field(ge=0)
    input_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    output_identity_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    output_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    failure_code: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _validate_observation(self) -> RuntimeStageObservation:
        for label, values in (
            ("input candidates", self.input_candidate_ids),
            ("selected identifiers", self.selected_ids),
            ("dropped identifiers", self.dropped_ids),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"runtime stage {label} must be unique")
        candidates = set(self.input_candidate_ids)
        if not set(self.selected_ids) <= candidates:
            raise ValueError("runtime stage selections must come from its candidates")
        if not set(self.dropped_ids) <= candidates:
            raise ValueError("runtime stage drops must come from its candidates")
        if set(self.selected_ids) & set(self.dropped_ids):
            raise ValueError("runtime stage selections and drops must be disjoint")
        if any(value < 0 for value in self.budgets.values()):
            raise ValueError("runtime stage budgets cannot be negative")
        if self.state == RuntimeStageState.failed and self.failure_code is None:
            raise ValueError("failed runtime stages require a failure code")
        if self.state != RuntimeStageState.failed and self.failure_code is not None:
            raise ValueError("only failed runtime stages may carry a failure code")
        if self.input_digest != _input_digest(
            stage=self.stage,
            input_candidate_ids=self.input_candidate_ids,
            budgets=self.budgets,
        ):
            raise ValueError("runtime stage input digest differs from its bound inputs")
        if self.output_digest != _output_digest(
            stage=self.stage,
            state=self.state,
            selected_ids=self.selected_ids,
            dropped_ids=self.dropped_ids,
            failure_code=self.failure_code,
            output_identity_digest=self.output_identity_digest,
        ):
            raise ValueError("runtime stage output digest differs from its bound output")
        return self

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


def _input_digest(
    *,
    stage: RuntimeStage,
    input_candidate_ids: tuple[str, ...],
    budgets: dict[str, int],
) -> str:
    return canonical_digest(
        {
            "stage": stage,
            "input_candidate_ids": input_candidate_ids,
            "budgets": budgets,
        }
    )


def _output_digest(
    *,
    stage: RuntimeStage,
    state: RuntimeStageState,
    selected_ids: tuple[str, ...],
    dropped_ids: tuple[str, ...],
    failure_code: str | None,
    output_identity_digest: str,
) -> str:
    return canonical_digest(
        {
            "stage": stage,
            "state": state,
            "selected_ids": selected_ids,
            "dropped_ids": dropped_ids,
            "failure_code": failure_code,
            "output_identity_digest": output_identity_digest,
        }
    )


def runtime_stage_observation(
    *,
    stage: RuntimeStage,
    state: RuntimeStageState,
    input_candidate_ids: tuple[str, ...] = (),
    selected_ids: tuple[str, ...] = (),
    dropped_ids: tuple[str, ...] = (),
    budgets: dict[str, int] | None = None,
    latency_ms: float,
    retrieval_calls: int,
    model_calls: int,
    output_identity: Any,
    failure_code: str | None = None,
) -> RuntimeStageObservation:
    """Create a canonical observation while retaining only output identity."""

    bound_budgets = dict(budgets or {})
    output_identity_digest = canonical_digest(output_identity)
    return RuntimeStageObservation(
        stage=stage,
        state=state,
        input_candidate_ids=input_candidate_ids,
        selected_ids=selected_ids,
        dropped_ids=dropped_ids,
        budgets=bound_budgets,
        latency_ms=latency_ms,
        retrieval_calls=retrieval_calls,
        model_calls=model_calls,
        input_digest=_input_digest(
            stage=stage,
            input_candidate_ids=input_candidate_ids,
            budgets=bound_budgets,
        ),
        output_identity_digest=output_identity_digest,
        output_digest=_output_digest(
            stage=stage,
            state=state,
            selected_ids=selected_ids,
            dropped_ids=dropped_ids,
            failure_code=failure_code,
            output_identity_digest=output_identity_digest,
        ),
        failure_code=failure_code,
    )


__all__ = [
    "RuntimeStage",
    "RuntimeStageObservation",
    "RuntimeStageState",
    "runtime_stage_observation",
]
