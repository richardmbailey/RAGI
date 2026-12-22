"""Closed, exact-span proofs for relation and scope answerability."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.contracts import (
    ReasoningPlan,
    SufficiencyStatus,
    canonical_digest,
    text_digest,
)
from super_rag.retrieval.contracts.base import SHA256_PATTERN
from super_rag.retrieval.semantic_control import SemanticGroundingControl
from super_rag.retrieval.source_bound_spans import (
    SourceBoundEvidenceSpan,
    segment_source_text,
)
from super_rag.retrieval.sufficiency import (
    AnswerabilityIssue,
    AnswerDisposition,
    CoverageReport,
    EvidenceRequirement,
    SufficiencyDecision,
)

PROPOSAL_VERSION = "relation-scope-proof.v1"


class RelationScopeVerdict(StrEnum):
    established = "established"
    not_established = "not_established"
    refuted = "refuted"
    sources_conflict = "sources_conflict"
    unresolved = "unresolved"


class ScopeAlignment(StrEnum):
    exact = "exact"
    broader = "broader"
    narrower = "narrower"
    different = "different"
    unresolved = "unresolved"


class QualifierSupport(StrEnum):
    complete = "complete"
    material_missing = "material_missing"
    not_applicable = "not_applicable"
    unresolved = "unresolved"


class RelationScopeReasonCode(StrEnum):
    relation_not_stated = "relation_not_stated"
    scope_mismatch = "scope_mismatch"
    material_qualifier_missing = "material_qualifier_missing"
    incompatible_source_claims = "incompatible_source_claims"
    ambiguous_reference = "ambiguous_reference"


class RequirementProofProposal(BaseModel):
    """One model-proposed proof classification, without release-policy fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    requirement_id: str = Field(min_length=1, max_length=300)
    verdict: RelationScopeVerdict
    scope_alignment: ScopeAlignment
    qualifier_support: QualifierSupport
    supporting_span_ids: tuple[str, ...] = Field(default=(), max_length=500)
    contradicting_span_ids: tuple[str, ...] = Field(default=(), max_length=500)
    confidence: float = Field(ge=0.0, le=1.0)
    reason_codes: tuple[RelationScopeReasonCode, ...] = Field(default=(), max_length=20)

    @model_validator(mode="after")
    def _span_roles_match_verdict(self) -> RequirementProofProposal:
        supporting = self.supporting_span_ids
        contradicting = self.contradicting_span_ids
        if len(supporting) != len(set(supporting)):
            raise ValueError("supporting source spans contain duplicates")
        if len(contradicting) != len(set(contradicting)):
            raise ValueError("contradicting source spans contain duplicates")
        if set(supporting) & set(contradicting):
            raise ValueError("a source span cannot both support and contradict")
        if self.verdict == RelationScopeVerdict.established:
            if not supporting or contradicting:
                raise ValueError("established relations require support only")
        elif self.verdict == RelationScopeVerdict.refuted:
            if supporting or not contradicting:
                raise ValueError("refuted relations require contradiction only")
        elif self.verdict == RelationScopeVerdict.sources_conflict:
            if not supporting or not contradicting:
                raise ValueError("source conflicts require both span roles")
        elif supporting or contradicting:
            raise ValueError("unestablished or unresolved relations cannot claim proof spans")
        if len(self.reason_codes) != len(set(self.reason_codes)):
            raise ValueError("relation-scope reason codes contain duplicates")
        return self


class RelationScopeProofProposal(BaseModel):
    """Model output bound to immutable requirement, coverage, and source inputs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    proposal_version: str = Field(min_length=1, max_length=200)
    plan_digest: str = Field(pattern=SHA256_PATTERN)
    requirements_digest: str = Field(pattern=SHA256_PATTERN)
    coverage_digest: str = Field(pattern=SHA256_PATTERN)
    source_scope_digest: str = Field(pattern=SHA256_PATTERN)
    proofs: tuple[RequirementProofProposal, ...] = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def _version_is_closed(self) -> RelationScopeProofProposal:
        if self.proposal_version != PROPOSAL_VERSION:
            raise ValueError("unsupported relation-scope proof proposal version")
        return self


class ClosedRelationScopeProof(BaseModel):
    """Validated proposal plus the exact immutable source spans it references."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    proposal: RelationScopeProofProposal
    referenced_spans: tuple[SourceBoundEvidenceSpan, ...]
    proof_digest: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _digest_matches_contents(self) -> ClosedRelationScopeProof:
        expected = canonical_digest(
            {
                "proposal": self.proposal.model_dump(mode="json"),
                "referenced_spans": [
                    span.model_dump(mode="json") for span in self.referenced_spans
                ],
            }
        )
        if self.proof_digest != expected:
            raise ValueError("closed relation-scope proof digest differs")
        return self


class RelationScopeReduction(BaseModel):
    """Deterministic release result produced from a validated proof."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    deterministic_decision_digest: str = Field(pattern=SHA256_PATTERN)
    proof_digest: str = Field(pattern=SHA256_PATTERN)
    applied: bool
    status: SufficiencyStatus
    disposition: AnswerDisposition
    answerability_issue: AnswerabilityIssue
    confidence: float = Field(ge=0.0, le=1.0)
    reasons: tuple[str, ...]


class RelationScopeProofAssessor(Protocol):
    def assess(
        self,
        *,
        plan: ReasoningPlan,
        requirements: tuple[EvidenceRequirement, ...],
        coverage: CoverageReport,
        source_text_by_evidence_id: Mapping[str, str],
        control: SemanticGroundingControl,
    ) -> RelationScopeProofProposal: ...


def relation_scope_requirements_digest(
    requirements: tuple[EvidenceRequirement, ...] | list[EvidenceRequirement],
) -> str:
    payload = [
        item.model_dump(mode="json")
        for item in sorted(requirements, key=lambda item: item.requirement_id)
    ]
    return canonical_digest(payload)


def relation_scope_plan_digest(plan: ReasoningPlan) -> str:
    return canonical_digest(plan.model_dump(mode="json"))


def relation_scope_coverage_digest(coverage: CoverageReport) -> str:
    payload = coverage.model_dump(mode="json")
    payload["requirements"] = sorted(
        payload["requirements"], key=lambda item: item["requirement_id"]
    )
    return canonical_digest(payload)


def relation_scope_source_digest(
    source_text_by_evidence_id: Mapping[str, str],
) -> str:
    return canonical_digest(
        [
            {"evidence_id": evidence_id, "text_digest": text_digest(source_text)}
            for evidence_id, source_text in sorted(source_text_by_evidence_id.items())
        ]
    )


def validate_relation_scope_proposal(
    *,
    proposal: RelationScopeProofProposal,
    plan: ReasoningPlan,
    requirements: tuple[EvidenceRequirement, ...] | list[EvidenceRequirement],
    coverage: CoverageReport,
    source_text_by_evidence_id: Mapping[str, str],
) -> ClosedRelationScopeProof:
    """Close a proposal over the exact current sentence spans and requirement scope."""

    requirement_tuple = tuple(requirements)
    requirement_ids = [item.requirement_id for item in requirement_tuple]
    if len(requirement_ids) != len(set(requirement_ids)):
        raise ValueError("relation-scope requirements contain duplicate identifiers")
    coverage_ids = [item.requirement_id for item in coverage.requirements]
    if len(coverage_ids) != len(set(coverage_ids)) or set(coverage_ids) != set(requirement_ids):
        raise ValueError("coverage must bind every relation-scope requirement exactly once")
    proof_ids = [item.requirement_id for item in proposal.proofs]
    if len(proof_ids) != len(set(proof_ids)) or set(proof_ids) != set(requirement_ids):
        raise ValueError("proof must classify every requirement exactly once")
    plan_hop_ids = {hop.hop_id for hop in plan.hops}
    requirement_hop_ids = {item.hop_id for item in requirement_tuple}
    unknown_hop_ids = sorted(requirement_hop_ids - plan_hop_ids)
    if unknown_hop_ids:
        raise ValueError(
            f"relation-scope requirements reference unknown plan hops: {unknown_hop_ids}"
        )
    missing_hop_ids = sorted(plan_hop_ids - requirement_hop_ids)
    if missing_hop_ids:
        raise ValueError(
            f"relation-scope requirements omit plan hops: {missing_hop_ids}"
        )
    if plan.request_id != coverage.request_id:
        raise ValueError("relation-scope plan and coverage request identities differ")
    if plan.generation.generation_id != coverage.generation_id:
        raise ValueError("relation-scope plan and coverage generations differ")
    if proposal.plan_digest != relation_scope_plan_digest(plan):
        raise ValueError("relation-scope plan digest differs")
    if proposal.requirements_digest != relation_scope_requirements_digest(requirement_tuple):
        raise ValueError("relation-scope requirements digest differs")
    if proposal.coverage_digest != relation_scope_coverage_digest(coverage):
        raise ValueError("relation-scope coverage digest differs")
    coverage_by_requirement = {
        item.requirement_id: set(item.evidence_ids) for item in coverage.requirements
    }
    covered_evidence_ids = {
        evidence_id
        for evidence_ids in coverage_by_requirement.values()
        for evidence_id in evidence_ids
    }
    supplied_evidence_ids = set(source_text_by_evidence_id)
    escaped_sources = sorted(supplied_evidence_ids - covered_evidence_ids)
    missing_sources = sorted(covered_evidence_ids - supplied_evidence_ids)
    if escaped_sources:
        raise ValueError(f"relation-scope source text escapes covered evidence: {escaped_sources}")
    if missing_sources:
        raise ValueError(f"relation-scope proof omits covered evidence: {missing_sources}")
    if proposal.source_scope_digest != relation_scope_source_digest(source_text_by_evidence_id):
        raise ValueError("relation-scope source scope digest differs")

    span_by_id: dict[str, SourceBoundEvidenceSpan] = {}
    for evidence_id, source_text in sorted(source_text_by_evidence_id.items()):
        for span in segment_source_text(evidence_id=evidence_id, source_text=source_text):
            if span.span_id in span_by_id:
                raise ValueError("exact source span registry contains duplicate identifiers")
            span_by_id[span.span_id] = span

    referenced_ids: set[str] = set()
    canonical_proofs: list[RequirementProofProposal] = []
    for proof in proposal.proofs:
        proof_span_ids = proof.supporting_span_ids + proof.contradicting_span_ids
        for span_id in proof_span_ids:
            referenced_span = span_by_id.get(span_id)
            if referenced_span is None:
                raise ValueError("proof references an unknown exact source span")
            if referenced_span.evidence_id not in coverage_by_requirement[proof.requirement_id]:
                raise ValueError("proof references a source span assigned to another requirement")
            referenced_span.verify_against_source(
                source_text_by_evidence_id[referenced_span.evidence_id]
            )
            referenced_ids.add(span_id)
        canonical_proofs.append(
            proof.model_copy(
                update={
                    "supporting_span_ids": tuple(sorted(proof.supporting_span_ids)),
                    "contradicting_span_ids": tuple(sorted(proof.contradicting_span_ids)),
                    "reason_codes": tuple(sorted(proof.reason_codes, key=lambda item: item.value)),
                }
            )
        )
    canonical_proposal = proposal.model_copy(
        update={"proofs": tuple(sorted(canonical_proofs, key=lambda item: item.requirement_id))}
    )
    referenced_spans = tuple(
        sorted(
            (span_by_id[span_id] for span_id in referenced_ids),
            key=lambda span: (span.evidence_id, span.ordinal, span.span_id),
        )
    )
    payload = {
        "proposal": canonical_proposal.model_dump(mode="json"),
        "referenced_spans": [span.model_dump(mode="json") for span in referenced_spans],
    }
    return ClosedRelationScopeProof(
        proposal=canonical_proposal,
        referenced_spans=referenced_spans,
        proof_digest=canonical_digest(payload),
    )


def reduce_relation_scope_proof(
    *,
    plan: ReasoningPlan,
    deterministic_decision: SufficiencyDecision,
    proof: ClosedRelationScopeProof,
) -> RelationScopeReduction:
    """Apply proof labels only as a deterministic downgrade from an answerable floor."""

    decision_digest = canonical_digest(deterministic_decision.model_dump(mode="json"))
    if proof.proposal.plan_digest != relation_scope_plan_digest(plan):
        raise ValueError("relation-scope proof is bound to a different plan")
    allowed_dispositions = {
        SufficiencyStatus.sufficient: {AnswerDisposition.answer},
        SufficiencyStatus.partial: {
            AnswerDisposition.qualified_answer,
            AnswerDisposition.abstain,
        },
        SufficiencyStatus.conflicting: {
            AnswerDisposition.qualified_answer,
            AnswerDisposition.abstain,
        },
        SufficiencyStatus.insufficient: {
            AnswerDisposition.qualified_answer,
            AnswerDisposition.abstain,
        },
        SufficiencyStatus.unknown: {AnswerDisposition.abstain},
    }
    if deterministic_decision.disposition not in allowed_dispositions[
        deterministic_decision.status
    ]:
        raise ValueError(
            "deterministic sufficiency status and disposition are inconsistent"
        )
    if proof.proposal.coverage_digest != relation_scope_coverage_digest(
        deterministic_decision.coverage
    ):
        raise ValueError("relation-scope proof is bound to different coverage")
    if (
        deterministic_decision.status != SufficiencyStatus.sufficient
        or deterministic_decision.disposition != AnswerDisposition.answer
    ):
        return RelationScopeReduction(
            deterministic_decision_digest=decision_digest,
            proof_digest=proof.proof_digest,
            applied=False,
            status=deterministic_decision.status,
            disposition=deterministic_decision.disposition,
            answerability_issue=deterministic_decision.answerability_issue,
            confidence=0.0,
            reasons=deterministic_decision.reasons,
        )

    proofs = proof.proposal.proofs
    if any(item.verdict == RelationScopeVerdict.sources_conflict for item in proofs):
        return _abstention_reduction(
            decision_digest=decision_digest,
            proof=proof,
            status=SufficiencyStatus.conflicting,
            issue=AnswerabilityIssue.conflicting_evidence,
            reason="relation_scope_sources_conflict",
        )
    if any(
        item.verdict in {RelationScopeVerdict.not_established, RelationScopeVerdict.refuted}
        for item in proofs
    ):
        return _abstention_reduction(
            decision_digest=decision_digest,
            proof=proof,
            status=SufficiencyStatus.insufficient,
            issue=AnswerabilityIssue.relation_not_established,
            reason="requested_relation_not_established",
        )
    if any(
        item.scope_alignment
        in {ScopeAlignment.broader, ScopeAlignment.narrower, ScopeAlignment.different}
        for item in proofs
    ):
        return _abstention_reduction(
            decision_digest=decision_digest,
            proof=proof,
            status=SufficiencyStatus.insufficient,
            issue=AnswerabilityIssue.scope_mismatch,
            reason="evidence_scope_does_not_match_request",
        )
    if any(item.qualifier_support == QualifierSupport.material_missing for item in proofs):
        return _abstention_reduction(
            decision_digest=decision_digest,
            proof=proof,
            status=SufficiencyStatus.partial,
            issue=AnswerabilityIssue.qualifier_not_established,
            reason="material_qualifier_not_established",
        )
    if any(
        item.verdict == RelationScopeVerdict.unresolved
        or item.scope_alignment == ScopeAlignment.unresolved
        or item.qualifier_support == QualifierSupport.unresolved
        for item in proofs
    ):
        return _abstention_reduction(
            decision_digest=decision_digest,
            proof=proof,
            status=SufficiencyStatus.unknown,
            issue=AnswerabilityIssue.reasoning_uncertainty,
            reason="relation_scope_proof_unresolved",
        )
    return RelationScopeReduction(
        deterministic_decision_digest=decision_digest,
        proof_digest=proof.proof_digest,
        applied=True,
        status=SufficiencyStatus.sufficient,
        disposition=AnswerDisposition.answer,
        answerability_issue=AnswerabilityIssue.none,
        confidence=min(item.confidence for item in proofs),
        reasons=("every_relation_scope_and_material_qualifier_is_established",),
    )


def _abstention_reduction(
    *,
    decision_digest: str,
    proof: ClosedRelationScopeProof,
    status: SufficiencyStatus,
    issue: AnswerabilityIssue,
    reason: str,
) -> RelationScopeReduction:
    return RelationScopeReduction(
        deterministic_decision_digest=decision_digest,
        proof_digest=proof.proof_digest,
        applied=True,
        status=status,
        disposition=AnswerDisposition.abstain,
        answerability_issue=issue,
        confidence=0.0,
        reasons=(reason,),
    )


__all__ = [
    "PROPOSAL_VERSION",
    "ClosedRelationScopeProof",
    "QualifierSupport",
    "RelationScopeProofAssessor",
    "RelationScopeProofProposal",
    "RelationScopeReasonCode",
    "RelationScopeReduction",
    "RelationScopeVerdict",
    "RequirementProofProposal",
    "ScopeAlignment",
    "reduce_relation_scope_proof",
    "relation_scope_coverage_digest",
    "relation_scope_plan_digest",
    "relation_scope_requirements_digest",
    "relation_scope_source_digest",
    "validate_relation_scope_proposal",
]
