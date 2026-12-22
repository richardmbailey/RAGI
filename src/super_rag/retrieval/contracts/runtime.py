"""Canonical request, evidence-set, and complete-run compositions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypeVar

from pydantic import Field, model_serializer, model_validator

from super_rag.retrieval.contracts.base import (
    CANONICAL_SCHEMA_VERSION,
    CanonicalContract,
)
from super_rag.retrieval.contracts.evidence import (
    ReferencedFigureObservation,
    SourceLeafRef,
)
from super_rag.retrieval.contracts.identifiers import GenerationRef
from super_rag.retrieval.contracts.outcomes import (
    RequestRoute,
    TerminalOutcome,
    TerminalOutcomeKind,
)
from super_rag.retrieval.contracts.planning import CanonicalPlan

VersionedModel = TypeVar("VersionedModel", bound=CanonicalContract)


class CanonicalRequest(CanonicalContract):
    request_id: str = Field(min_length=1, max_length=200)
    route: RequestRoute
    user_query: str = Field(min_length=1, max_length=20_000)
    generation: GenerationRef


class EvidenceSet(CanonicalContract):
    request_id: str = Field(min_length=1, max_length=200)
    generation: GenerationRef
    source_leaves: list[SourceLeafRef] = Field(default_factory=list, max_length=500)
    figure_observations: list[ReferencedFigureObservation] = Field(
        default_factory=list,
        max_length=500,
    )

    @property
    def source_evidence_ids(self) -> list[str]:
        return [leaf.evidence_id for leaf in self.source_leaves]

    @property
    def evidence_ids(self) -> list[str]:
        return self.source_evidence_ids + [item.evidence_id for item in self.figure_observations]

    @model_serializer(mode="wrap")
    def _omit_empty_figure_lane(self, handler: Any) -> Any:
        """Keep the pre-figure EvidenceSet wire shape when this lane is empty."""

        payload = handler(self)
        if not self.figure_observations:
            payload.pop("figure_observations", None)
        return payload

    @model_validator(mode="after")
    def _validate_evidence_identity(self) -> EvidenceSet:
        ids = self.evidence_ids
        duplicates = sorted({evidence_id for evidence_id in ids if ids.count(evidence_id) > 1})
        if duplicates:
            raise ValueError(f"duplicate evidence IDs: {duplicates}")
        wrong_source_generation = [
            leaf.evidence_id
            for leaf in self.source_leaves
            if leaf.generation_id != self.generation.generation_id
        ]
        wrong_generation = sorted(wrong_source_generation)
        if wrong_generation:
            raise ValueError(
                f"evidence from another generation is not admissible: {wrong_generation}"
            )
        wrong_figure_request = sorted(
            item.evidence_id
            for item in self.figure_observations
            if item.request_id != self.request_id
        )
        if wrong_figure_request:
            raise ValueError(
                "figure observations from another request are not admissible: "
                f"{wrong_figure_request}"
            )
        wrong_figure_generation = sorted(
            item.evidence_id
            for item in self.figure_observations
            if item.generation_id != self.generation.generation_id
        )
        if wrong_figure_generation:
            raise ValueError(
                "figure observations from another generation are not admissible: "
                f"{wrong_figure_generation}"
            )
        return self


class CanonicalRun(CanonicalContract):
    """One validated request from route selection through terminal outcome."""

    request: CanonicalRequest
    plan: CanonicalPlan
    evidence: EvidenceSet
    outcome: TerminalOutcome

    @model_validator(mode="after")
    def _validate_run_bindings(self) -> CanonicalRun:
        request_id = self.request.request_id
        component_request_ids = {
            self.plan.request_id,
            self.evidence.request_id,
            self.outcome.request_id,
        }
        if component_request_ids != {request_id}:
            raise ValueError("canonical run components must share one request ID")
        generation = self.request.generation
        if self.plan.generation != generation or self.evidence.generation != generation:
            raise ValueError("canonical run components must share one generation reference")
        if self.outcome.generation_id != generation.generation_id:
            raise ValueError("terminal outcome must reference the pinned generation")

        unknown_outcome_evidence = sorted(
            set(self.outcome.evidence_ids) - set(self.evidence.evidence_ids)
        )
        if unknown_outcome_evidence:
            raise ValueError(
                f"terminal outcome references unknown evidence IDs: {unknown_outcome_evidence}"
            )

        route = self.request.route
        if route == RequestRoute.unsupported:
            if self.evidence.source_leaves or self.evidence.figure_observations:
                raise ValueError("unsupported runs cannot contain source leaves")

        if self.outcome.kind == TerminalOutcomeKind.completed:
            if route == RequestRoute.rag and not self.evidence.evidence_ids:
                raise ValueError("completed RAG runs require admitted evidence")
            if route == RequestRoute.unsupported:
                raise ValueError("unsupported requests cannot complete with an answer")
        if route == RequestRoute.unsupported and self.outcome.kind not in {
            TerminalOutcomeKind.security_blocked,
            TerminalOutcomeKind.clarification_required,
        }:
            raise ValueError("unsupported requests require a blocked or clarification outcome")
        return self


def validate_versioned_payload(
    model: type[VersionedModel],
    payload: Mapping[str, Any],
) -> VersionedModel:
    version = payload.get("schema_version")
    if version != CANONICAL_SCHEMA_VERSION:
        raise ValueError(
            "unsupported Super-RAG schema version: "
            f"expected {CANONICAL_SCHEMA_VERSION!r}, got {version!r}"
        )
    return model.model_validate(payload)


__all__ = [
    "CanonicalRequest",
    "CanonicalRun",
    "EvidenceSet",
    "validate_versioned_payload",
]
