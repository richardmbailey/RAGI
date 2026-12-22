"""Auditable batch composition for temporal conflict resolutions."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

from super_rag.retrieval.admission import SourcePolicyRecord
from super_rag.retrieval.query_temporality import TemporalScopeClassification
from super_rag.retrieval.sufficiency import ContradictionRecord
from super_rag.retrieval.temporal_resolution import (
    TemporalConflictResolution,
    TemporalResolutionStatus,
    resolve_temporal_contradiction,
)


class TemporalConflictLedger(BaseModel):
    """Immutable original conflicts plus their derived temporal decision view."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    query_time: AwareDatetime
    scope_classification: TemporalScopeClassification
    original_contradictions: tuple[ContradictionRecord, ...]
    resolutions: tuple[TemporalConflictResolution, ...]
    unresolved_contradictions: tuple[ContradictionRecord, ...]
    selected_evidence_ids: tuple[str, ...] = Field(default=(), max_length=10_000)
    superseded_evidence_ids: tuple[str, ...] = Field(default=(), max_length=10_000)

    @field_validator("query_time", mode="after")
    @classmethod
    def _normalize_query_time(cls, value: datetime) -> datetime:
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def _validate_complete_decision_ledger(self) -> TemporalConflictLedger:
        original_ids = tuple(item.contradiction_id for item in self.original_contradictions)
        if len(original_ids) != len(set(original_ids)):
            raise ValueError("original contradictions contain duplicate contradiction IDs")
        resolution_ids = tuple(item.contradiction_id for item in self.resolutions)
        if resolution_ids != original_ids:
            raise ValueError("ledger requires one resolution per original contradiction")
        expected_unresolved = tuple(
            contradiction
            for contradiction, resolution in zip(
                self.original_contradictions,
                self.resolutions,
                strict=True,
            )
            if resolution.status == TemporalResolutionStatus.unresolved
        )
        if self.unresolved_contradictions != expected_unresolved:
            raise ValueError("unresolved contradictions do not match resolution statuses")
        expected_selected = tuple(
            sorted(
                {
                    evidence_id
                    for resolution in self.resolutions
                    if resolution.status == TemporalResolutionStatus.resolved_current_revision
                    for evidence_id in resolution.selected_evidence_ids
                }
            )
        )
        expected_superseded = tuple(
            sorted(
                {
                    evidence_id
                    for resolution in self.resolutions
                    if resolution.status == TemporalResolutionStatus.resolved_current_revision
                    for evidence_id in resolution.superseded_evidence_ids
                }
            )
        )
        if self.selected_evidence_ids != expected_selected:
            raise ValueError("selected evidence does not match resolved decisions")
        if self.superseded_evidence_ids != expected_superseded:
            raise ValueError("superseded evidence does not match resolved decisions")
        if set(expected_selected) & set(expected_superseded):
            raise ValueError("evidence cannot be both selected and superseded")
        return self


def build_temporal_conflict_ledger(
    *,
    contradictions: tuple[ContradictionRecord, ...] | list[ContradictionRecord],
    source_policy_records: tuple[SourcePolicyRecord, ...] | list[SourcePolicyRecord],
    scope_classification: TemporalScopeClassification,
    query_time: datetime,
) -> TemporalConflictLedger:
    """Resolve a canonical batch while retaining every original conflict."""

    contradiction_ids = [item.contradiction_id for item in contradictions]
    if len(contradiction_ids) != len(set(contradiction_ids)):
        raise ValueError("contradictions contain duplicate contradiction IDs")
    evidence_ids = [item.evidence_id for item in source_policy_records]
    if len(evidence_ids) != len(set(evidence_ids)):
        raise ValueError("source policy records contain duplicate evidence IDs")

    originals = tuple(sorted(contradictions, key=lambda item: item.contradiction_id))
    policies = tuple(sorted(source_policy_records, key=lambda item: item.evidence_id))
    resolutions = tuple(
        resolve_temporal_contradiction(
            contradiction=contradiction,
            source_policy_records=policies,
            query_scope=scope_classification.scope,
            query_time=query_time,
        )
        for contradiction in originals
    )
    unresolved = tuple(
        contradiction
        for contradiction, resolution in zip(originals, resolutions, strict=True)
        if resolution.status == TemporalResolutionStatus.unresolved
    )
    selected = tuple(
        sorted(
            {
                evidence_id
                for resolution in resolutions
                if resolution.status == TemporalResolutionStatus.resolved_current_revision
                for evidence_id in resolution.selected_evidence_ids
            }
        )
    )
    superseded = tuple(
        sorted(
            {
                evidence_id
                for resolution in resolutions
                if resolution.status == TemporalResolutionStatus.resolved_current_revision
                for evidence_id in resolution.superseded_evidence_ids
            }
        )
    )
    return TemporalConflictLedger(
        query_time=query_time,
        scope_classification=scope_classification,
        original_contradictions=originals,
        resolutions=resolutions,
        unresolved_contradictions=unresolved,
        selected_evidence_ids=selected,
        superseded_evidence_ids=superseded,
    )


__all__ = ["TemporalConflictLedger", "build_temporal_conflict_ledger"]
