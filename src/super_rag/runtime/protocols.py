"""Typed extension ports for every authoritative online RAG stage."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.contracts import (
    GenerationRef,
    ReasoningPlan,
    ReferencedFigureObservation,
    SourceLeafRef,
)


class RuntimeStageContext(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str = Field(min_length=1, max_length=200)
    user_query: str = Field(min_length=1, max_length=20_000)
    generation: GenerationRef
    plan: ReasoningPlan | None = None
    source_leaves: tuple[SourceLeafRef, ...] = ()
    figure_observations: tuple[ReferencedFigureObservation, ...] = Field(
        default_factory=tuple,
        exclude_if=lambda value: not value,
    )
    candidate_ids: tuple[str, ...] = ()
    answer_text: str = Field(default="", max_length=100_000)
    prior_artifact_ids: tuple[str, ...] = ()


class RuntimeStageResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    stage_name: str = Field(min_length=1, max_length=100)
    artifact_ids: tuple[str, ...] = Field(min_length=1, max_length=1_000)
    charged_duration_ms: int = Field(default=1, ge=0, le=3_600_000)
    diagnostics: dict[str, Any] = Field(default_factory=dict, max_length=100)

    @model_validator(mode="after")
    def _unique_artifacts(self) -> RuntimeStageResult:
        if len(self.artifact_ids) != len(set(self.artifact_ids)):
            raise ValueError("stage result contains duplicate artifact IDs")
        return self


class RequestValidator(Protocol):
    name: str

    def run(self, context: RuntimeStageContext) -> RuntimeStageResult: ...


class Planner(Protocol):
    name: str

    def run(self, context: RuntimeStageContext) -> RuntimeStageResult: ...


class CorpusRetriever(Protocol):
    name: str

    def run(self, context: RuntimeStageContext) -> RuntimeStageResult: ...


class WikiRetriever(Protocol):
    name: str

    def run(self, context: RuntimeStageContext) -> RuntimeStageResult: ...


class AdmissionGate(Protocol):
    name: str

    def run(self, context: RuntimeStageContext) -> RuntimeStageResult: ...


class CoverageAssessor(Protocol):
    name: str

    def run(self, context: RuntimeStageContext) -> RuntimeStageResult: ...


class SufficiencyAssessor(Protocol):
    name: str

    def run(self, context: RuntimeStageContext) -> RuntimeStageResult: ...


class ClaimBuilder(Protocol):
    name: str

    def run(self, context: RuntimeStageContext) -> RuntimeStageResult: ...


class ClaimVerifier(Protocol):
    name: str

    def run(self, context: RuntimeStageContext) -> RuntimeStageResult: ...


class AnswerPlanner(Protocol):
    name: str

    def run(self, context: RuntimeStageContext) -> RuntimeStageResult: ...


class ContextCompiler(Protocol):
    name: str

    def run(self, context: RuntimeStageContext) -> RuntimeStageResult: ...


class AnswerWriter(Protocol):
    name: str

    def run(self, context: RuntimeStageContext) -> RuntimeStageResult: ...


class AnswerAuditor(Protocol):
    name: str

    def run(self, context: RuntimeStageContext) -> RuntimeStageResult: ...


class DisclosureGate(Protocol):
    name: str

    def run(self, context: RuntimeStageContext) -> RuntimeStageResult: ...


class CallableStage:
    """Bind a named typed callback to one runtime-stage protocol."""

    def __init__(
        self,
        *,
        stage_name: str,
        callback: Callable[[RuntimeStageContext], RuntimeStageResult],
    ) -> None:
        self.name = stage_name
        self._callback = callback

    def run(self, context: RuntimeStageContext) -> RuntimeStageResult:
        result = self._callback(context)
        if result.stage_name != self.name:
            raise ValueError("stage result identity differs from the invoked stage")
        return result


__all__ = [
    "AdmissionGate",
    "AnswerAuditor",
    "AnswerPlanner",
    "AnswerWriter",
    "CallableStage",
    "ClaimBuilder",
    "ClaimVerifier",
    "ContextCompiler",
    "CorpusRetriever",
    "CoverageAssessor",
    "DisclosureGate",
    "Planner",
    "RequestValidator",
    "RuntimeStageContext",
    "RuntimeStageResult",
    "SufficiencyAssessor",
    "WikiRetriever",
]
