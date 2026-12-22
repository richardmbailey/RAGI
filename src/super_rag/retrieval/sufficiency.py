"""Requirement coverage, deterministic sufficiency floors, and bounded follow-up."""

from __future__ import annotations

from collections.abc import Mapping
from enum import IntEnum, StrEnum
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.admission import (
    DirectRelevance,
    EvidenceAdmissionReport,
    SourceAuthority,
    SourcePolicyRecord,
)
from super_rag.retrieval.contracts import (
    CoverageStatus,
    EvidenceKind,
    ExtractionAssurance,
    ReasoningPlan,
    ReferencedFigureObservation,
    ReferencedFigureObservationEvidence,
    ReferencedFigureObservationEvidenceV2,
    SemanticUsability,
    SourceLeafRef,
    SufficiencyStatus,
    text_digest,
)
from super_rag.retrieval.identification_support import IdentityVerdict


class AssuranceFloor(IntEnum):
    unverified = 0
    verified = 1
    cross_checked = 2
    human_reviewed = 3


_ASSURANCE_RANK = {
    ExtractionAssurance.unverified: AssuranceFloor.unverified,
    ExtractionAssurance.verified: AssuranceFloor.verified,
    ExtractionAssurance.cross_checked: AssuranceFloor.cross_checked,
    ExtractionAssurance.human_reviewed: AssuranceFloor.human_reviewed,
}


MAXIMUM_SEMANTIC_REQUIREMENT_EVIDENCE_IDS = 64


class RequirementCoverageState(StrEnum):
    covered = "covered"
    weak = "weak"
    missing = "missing"
    contradictory = "contradictory"


class AnswerabilityIssue(StrEnum):
    none = "none"
    retrieval_absence = "retrieval_absence"
    conflicting_evidence = "conflicting_evidence"
    stale_evidence = "stale_evidence"
    ambiguous_scope = "ambiguous_scope"
    reasoning_uncertainty = "reasoning_uncertainty"
    evidence_below_floor = "evidence_below_floor"
    relation_not_established = "relation_not_established"
    scope_mismatch = "scope_mismatch"
    qualifier_not_established = "qualifier_not_established"


class AnswerDisposition(StrEnum):
    answer = "answer"
    qualified_answer = "qualified_answer"
    abstain = "abstain"


class SemanticRequirementCoverageState(StrEnum):
    covered = "covered"
    qualified = "qualified"
    conflicting = "conflicting"
    missing_recoverable = "missing_recoverable"
    missing_unrecoverable = "missing_unrecoverable"


class SemanticRequirementCoverageFinding(BaseModel):
    """One model-proposed requirement finding closed over admitted evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    requirement_id: str = Field(min_length=1, max_length=300)
    state: SemanticRequirementCoverageState
    evidence_ids: tuple[str, ...] = Field(
        default_factory=tuple,
        max_length=MAXIMUM_SEMANTIC_REQUIREMENT_EVIDENCE_IDS,
    )
    support_summary: str = Field(default="", max_length=4_000)
    gap_description: str = Field(default="", max_length=4_000)
    identity_verdict: IdentityVerdict | None = Field(default=None, exclude_if=lambda value: value is None)
    adjacent_context_needed: bool = False
    publication_context_fields: tuple[Literal["publisher", "publication_time"], ...] = Field(
        default=(), max_length=2, exclude_if=lambda value: not value,
    )
    follow_up_focus: str = Field(default="", max_length=4_000)


class FindingSourceQuote(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_id: str
    exact_quote: str


class AssessedMaterialFinding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    description: str
    source_quotes: tuple[FindingSourceQuote, ...]


class MaterialRequirementCoverageFinding(SemanticRequirementCoverageFinding):
    """Opt-in assessment handoff carried by the selected sufficiency decision."""

    material_findings: tuple[AssessedMaterialFinding, ...]


class SemanticObligationCoverageFinding(BaseModel):
    """One model-proposed finding for a compiled evidence-search obligation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    obligation_id: str = Field(min_length=1, max_length=300)
    broader_search_query: str | None = Field(default=None, max_length=3_000, exclude_if=lambda v: v is None)
    search_anchor_id: str | None = Field(default=None, exclude_if=lambda v: v is None)
    state: SemanticRequirementCoverageState
    evidence_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=24)
    support_summary: str = Field(default="", max_length=4_000)
    gap_description: str = Field(default="", max_length=4_000)
    follow_up_focus: str = Field(default="", max_length=4_000)


class EvidenceRequirement(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    requirement_id: str = Field(min_length=1, max_length=300)
    hop_id: str = Field(min_length=1, max_length=200)
    evidence_kinds: frozenset[EvidenceKind] = frozenset({EvidenceKind.other})
    allowed_document_ids: frozenset[str] = frozenset()
    required_terms: frozenset[str] = frozenset()
    minimum_independent_sources: int = Field(default=1, ge=1, le=20)
    minimum_authority: SourceAuthority = SourceAuthority.secondary
    minimum_assurance: AssuranceFloor = AssuranceFloor.verified
    absence_claim: bool = False


class ContradictionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    contradiction_id: str = Field(min_length=1, max_length=300)
    requirement_id: str = Field(min_length=1, max_length=300)
    evidence_ids: tuple[str, ...] = Field(min_length=2, max_length=100)
    reason: str = Field(min_length=1, max_length=4_000)


class RequirementCoverage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    requirement_id: str = Field(min_length=1, max_length=300)
    state: RequirementCoverageState
    evidence_ids: tuple[str, ...] = ()
    document_ids: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()


class CoverageReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str = Field(min_length=1, max_length=200)
    generation_id: str = Field(min_length=1, max_length=200)
    requirements: tuple[RequirementCoverage, ...]
    overall: CoverageStatus


class SemanticSufficiencyProposal(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: SufficiencyStatus
    disposition: AnswerDisposition
    assessed_requirement_ids: tuple[str, ...]
    referenced_evidence_ids: tuple[str, ...]
    referenced_document_ids: tuple[str, ...]
    issue: AnswerabilityIssue = AnswerabilityIssue.reasoning_uncertainty
    reasons: tuple[str, ...] = Field(min_length=1, max_length=100)
    requirement_findings: tuple[SemanticRequirementCoverageFinding, ...] = Field(
        default_factory=tuple,
        max_length=8,
    )
    obligation_findings: tuple[SemanticObligationCoverageFinding, ...] = Field(
        default_factory=tuple,
        max_length=8,
    )

    @model_validator(mode="after")
    def _status_matches_disposition(self) -> SemanticSufficiencyProposal:
        allowed = {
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
        if self.disposition not in allowed[self.status]:
            raise ValueError("answer disposition is inconsistent with sufficiency status")
        return self


class SemanticSufficiencyAssessor(Protocol):
    def assess(
        self,
        *,
        plan: ReasoningPlan,
        requirements: tuple[EvidenceRequirement, ...],
        coverage: CoverageReport,
        admitted_evidence_ids: tuple[str, ...],
        source_text_by_evidence_id: Mapping[str, str],
        source_document_id_by_evidence_id: Mapping[str, str] | None = None,
        supplemental_figure_evidence: tuple[ReferencedFigureObservation, ...] = (),
    ) -> SemanticSufficiencyProposal: ...


class FollowUpProposer(Protocol):
    def propose(
        self,
        *,
        plan: ReasoningPlan,
        coverage: CoverageReport,
        round_number: int,
    ) -> FollowUpProposal | None: ...


class SufficiencyDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str = Field(min_length=1, max_length=200)
    generation_id: str = Field(min_length=1, max_length=200)
    status: SufficiencyStatus
    disposition: AnswerDisposition
    coverage: CoverageReport
    missing_requirement_ids: tuple[str, ...] = ()
    weak_requirement_ids: tuple[str, ...] = ()
    contradictory_requirement_ids: tuple[str, ...] = ()
    semantic_assessor_used: bool = False
    answerability_issue: AnswerabilityIssue
    reasons: tuple[str, ...] = ()
    requirement_findings: tuple[SemanticRequirementCoverageFinding, ...] = Field(
        default_factory=tuple,
        exclude_if=lambda value: not value,
    )
    obligation_findings: tuple[SemanticObligationCoverageFinding, ...] = Field(
        default_factory=tuple,
        exclude_if=lambda value: not value,
    )


class FollowUpProposal(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    proposal_id: str = Field(min_length=1, max_length=300)
    query: str = Field(min_length=1, max_length=8_000)
    requirement_ids: tuple[str, ...] = Field(min_length=1, max_length=100)
    document_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=100)


class ValidatedFollowUp(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    proposal: FollowUpProposal
    round_number: int = Field(ge=1)
    query_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


def _validate_supplemental_figure_evidence(
    evidence: tuple[ReferencedFigureObservation, ...]
    | list[ReferencedFigureObservation],
    *,
    request_id: str,
    generation_id: str,
    existing_evidence_ids: set[str],
) -> dict[str, ReferencedFigureObservation]:
    evidence_by_id: dict[str, ReferencedFigureObservation] = {}
    for item in evidence:
        if not isinstance(
            item, (ReferencedFigureObservationEvidence, ReferencedFigureObservationEvidenceV2)
        ):
            raise TypeError("supplemental figure evidence must use its canonical typed contract")
        if item.request_id != request_id:
            raise ValueError("supplemental figure evidence belongs to another request")
        if item.generation_id != generation_id:
            raise ValueError("supplemental figure evidence belongs to another generation")
        if item.evidence_id in existing_evidence_ids:
            raise ValueError("supplemental figure evidence reuses an admitted evidence ID")
        if item.evidence_id in evidence_by_id:
            raise ValueError("supplemental figure evidence IDs contain duplicates")
        evidence_by_id[item.evidence_id] = item
    return evidence_by_id


def _figure_evidence_in_requirement_scope(
    evidence: ReferencedFigureObservation,
    requirement: EvidenceRequirement,
) -> bool:
    return (
        bool(
            requirement.evidence_kinds
            & {EvidenceKind.figure, EvidenceKind.other}
        )
        and not requirement.absence_claim
        and (
            not requirement.allowed_document_ids
            or evidence.document_id in requirement.allowed_document_ids
        )
    )


def _figure_evidence_matches_requirement(
    evidence: ReferencedFigureObservation,
    requirement: EvidenceRequirement,
) -> bool:
    if not _figure_evidence_in_requirement_scope(evidence, requirement):
        return False
    if not requirement.required_terms:
        # Generic production requirements need semantic comparison with the
        # requested information need. An unqualified visual observation cannot
        # deterministically satisfy every requirement in the same document.
        return False
    observation_text = evidence.rendered_observation_text.casefold()
    return all(term.casefold() in observation_text for term in requirement.required_terms)


def requirements_from_plan(plan: ReasoningPlan) -> tuple[EvidenceRequirement, ...]:
    return tuple(
        EvidenceRequirement(
            requirement_id=f"requirement:{hop.hop_id}",
            hop_id=hop.hop_id,
            evidence_kinds=frozenset(hop.evidence_kinds),
            allowed_document_ids=frozenset(hop.source_document_ids),
        )
        for hop in plan.hops
    )


def assess_coverage(
    *,
    request_id: str,
    generation_id: str,
    requirements: tuple[EvidenceRequirement, ...] | list[EvidenceRequirement],
    admission: EvidenceAdmissionReport,
    source_leaves: tuple[SourceLeafRef, ...] | list[SourceLeafRef],
    source_policy_records: tuple[SourcePolicyRecord, ...] | list[SourcePolicyRecord],
    returned_text_by_candidate_id: dict[str, str],
    supplemental_figure_evidence: tuple[
        ReferencedFigureObservation, ...
    ] | list[ReferencedFigureObservation] = (),
    contradictions: tuple[ContradictionRecord, ...] | list[ContradictionRecord] = (),
    suppressed_evidence_ids: tuple[str, ...] | list[str] = (),
    semantic_authoritative: bool = False,
) -> CoverageReport:
    leaves = {leaf.evidence_id: leaf for leaf in source_leaves}
    policies = {record.evidence_id: record for record in source_policy_records}
    decisions = {decision.candidate_id: decision for decision in admission.decisions}
    figure_evidence_by_id = _validate_supplemental_figure_evidence(
        supplemental_figure_evidence,
        request_id=request_id,
        generation_id=generation_id,
        existing_evidence_ids={item.evidence_id for item in admission.admitted_items}
        | set(leaves),
    )
    suppressed = set(suppressed_evidence_ids)
    if len(suppressed) != len(suppressed_evidence_ids):
        raise ValueError("suppressed evidence IDs contain duplicates")
    unknown_suppressed = sorted(suppressed - (set(leaves) & set(policies)))
    if unknown_suppressed:
        raise ValueError(f"suppressed evidence IDs are unknown: {unknown_suppressed}")
    contradictions_by_requirement: dict[str, list[ContradictionRecord]] = {}
    known_requirements = {requirement.requirement_id for requirement in requirements}
    for contradiction in contradictions:
        if contradiction.requirement_id not in known_requirements:
            raise ValueError(
                f"contradiction references unknown requirement: {contradiction.requirement_id}"
            )
        contradictions_by_requirement.setdefault(contradiction.requirement_id, []).append(
            contradiction
        )

    coverage_items: list[RequirementCoverage] = []
    for requirement in requirements:
        contradiction_items = contradictions_by_requirement.get(requirement.requirement_id, [])
        if contradiction_items:
            coverage_items.append(
                RequirementCoverage(
                    requirement_id=requirement.requirement_id,
                    state=RequirementCoverageState.contradictory,
                    evidence_ids=tuple(
                        sorted(
                            {
                                evidence_id
                                for item in contradiction_items
                                for evidence_id in item.evidence_ids
                            }
                        )
                    ),
                    reasons=tuple(item.reason for item in contradiction_items),
                )
            )
            continue

        qualifying: list[str] = []
        evidence_document_by_id = {
            evidence_id: leaf.document_id for evidence_id, leaf in leaves.items()
        }
        evidence_document_by_id.update(
            {
                evidence_id: item.document_id
                for evidence_id, item in figure_evidence_by_id.items()
            }
        )
        weak: list[str] = []
        reasons: list[str] = []
        for item in admission.admitted_items:
            if item.evidence_id in suppressed:
                continue
            leaf = leaves.get(item.evidence_id)
            source_policy = policies.get(item.evidence_id)
            if leaf is None or source_policy is None:
                continue
            if (
                requirement.allowed_document_ids
                and leaf.document_id not in requirement.allowed_document_ids
            ):
                continue
            if not (requirement.evidence_kinds & source_policy.evidence_kinds):
                continue
            candidate_text = " ".join(
                returned_text_by_candidate_id.get(candidate_id, "")
                for candidate_id in item.candidate_ids
            ).casefold()
            if not semantic_authoritative and requirement.required_terms and not all(
                term.casefold() in candidate_text for term in requirement.required_terms
            ):
                continue
            if requirement.absence_claim and (
                source_policy.partial_document or not source_policy.permits_absence_claims
            ):
                weak.append(item.evidence_id)
                reasons.append("partial_or_unapproved_document_cannot_support_absence")
                continue
            if source_policy.source_authority < requirement.minimum_authority:
                weak.append(item.evidence_id)
                reasons.append("source_authority_below_requirement")
                continue
            if _ASSURANCE_RANK[leaf.extraction_assurance] < requirement.minimum_assurance:
                weak.append(item.evidence_id)
                reasons.append("extraction_assurance_below_requirement")
                continue
            if not semantic_authoritative:
                direct = any(
                    decisions[candidate_id].direct_relevance == DirectRelevance.relevant
                    for candidate_id in item.candidate_ids
                    if candidate_id in decisions
                )
                if item.usability != SemanticUsability.directly_usable or not direct:
                    weak.append(item.evidence_id)
                    reasons.append("evidence_not_directly_usable")
                    continue
            qualifying.append(item.evidence_id)

        scoped_figure_evidence_ids = tuple(
            evidence_id
            for evidence_id, item in figure_evidence_by_id.items()
            if _figure_evidence_in_requirement_scope(item, requirement)
        )
        qualifying_figure_evidence_ids = tuple(
            evidence_id
            for evidence_id in scoped_figure_evidence_ids
            if _figure_evidence_matches_requirement(
                figure_evidence_by_id[evidence_id], requirement
            )
        )
        qualifying.extend(qualifying_figure_evidence_ids)
        unmatched_figure_evidence_ids = tuple(
            evidence_id
            for evidence_id in scoped_figure_evidence_ids
            if evidence_id not in qualifying_figure_evidence_ids
        )
        if unmatched_figure_evidence_ids:
            weak.extend(unmatched_figure_evidence_ids)
            reasons.append(
                "figure_evidence_requires_semantic_assessment"
                if not requirement.required_terms
                else "figure_evidence_does_not_match_required_terms"
            )

        qualifying_documents = {
            evidence_document_by_id[evidence_id] for evidence_id in qualifying
        }
        if len(qualifying_documents) >= requirement.minimum_independent_sources:
            state = RequirementCoverageState.covered
            evidence_ids = tuple(sorted(qualifying))
        elif qualifying or weak:
            state = RequirementCoverageState.weak
            evidence_ids = tuple(sorted({*qualifying, *weak}))
            if len(qualifying_documents) < requirement.minimum_independent_sources:
                reasons.append("independent_source_floor_not_met")
        else:
            state = RequirementCoverageState.missing
            evidence_ids = ()
            reasons.append("no_admitted_directly_relevant_evidence")
        coverage_items.append(
            RequirementCoverage(
                requirement_id=requirement.requirement_id,
                state=state,
                evidence_ids=evidence_ids,
                document_ids=tuple(
                    sorted(
                        {
                            evidence_document_by_id[evidence_id]
                            for evidence_id in evidence_ids
                            if evidence_id in evidence_document_by_id
                        }
                    )
                ),
                reasons=tuple(dict.fromkeys(reasons)),
            )
        )

    states = {item.state for item in coverage_items}
    if not coverage_items:
        overall = CoverageStatus.not_applicable
    elif states == {RequirementCoverageState.covered}:
        overall = CoverageStatus.complete
    elif RequirementCoverageState.missing in states:
        overall = CoverageStatus.missing
    else:
        overall = CoverageStatus.partial
    return CoverageReport(
        request_id=request_id,
        generation_id=generation_id,
        requirements=tuple(coverage_items),
        overall=overall,
    )


def decide_sufficiency(
    *,
    plan: ReasoningPlan,
    requirements: tuple[EvidenceRequirement, ...] | list[EvidenceRequirement],
    coverage: CoverageReport,
    admission: EvidenceAdmissionReport,
    semantic_assessor: SemanticSufficiencyAssessor | None = None,
    source_text_by_evidence_id: Mapping[str, str] | None = None,
    source_document_id_by_evidence_id: Mapping[str, str] | None = None,
    supplemental_figure_evidence: tuple[
        ReferencedFigureObservation, ...
    ] | list[ReferencedFigureObservation] = (),
    stale_evidence_ids: tuple[str, ...] = (),
    semantic_authoritative: bool = False,
    allow_qualified_unresolved_answers: bool = False,
) -> SufficiencyDecision:
    figure_evidence_by_id = _validate_supplemental_figure_evidence(
        supplemental_figure_evidence,
        request_id=coverage.request_id,
        generation_id=coverage.generation_id,
        existing_evidence_ids={item.evidence_id for item in admission.admitted_items},
    )
    semantic_figure_evidence = tuple(
        sorted(
            (
                item
                for item in figure_evidence_by_id.values()
                if any(_figure_evidence_in_requirement_scope(item, req) for req in requirements)
            ),
            key=lambda item: item.evidence_id,
        )
    )
    missing = tuple(
        item.requirement_id
        for item in coverage.requirements
        if item.state == RequirementCoverageState.missing
    )
    weak = tuple(
        item.requirement_id
        for item in coverage.requirements
        if item.state == RequirementCoverageState.weak
    )
    contradictory = tuple(
        item.requirement_id
        for item in coverage.requirements
        if item.state == RequirementCoverageState.contradictory
    )
    figure_evidence_covers_requirement = any(
        evidence_id in figure_evidence_by_id
        and item.requirement_id == requirement.requirement_id
        and _figure_evidence_matches_requirement(
            figure_evidence_by_id[evidence_id], requirement
        )
        for item in coverage.requirements
        for requirement in requirements
        for evidence_id in item.evidence_ids
    )
    reasons: list[str] = []
    semantic_used = False
    semantic_findings: tuple[SemanticRequirementCoverageFinding, ...] = ()
    semantic_obligation_findings: tuple[SemanticObligationCoverageFinding, ...] = ()
    if contradictory:
        deterministic_status = SufficiencyStatus.conflicting
        disposition = AnswerDisposition.abstain
        issue = AnswerabilityIssue.conflicting_evidence
        reasons.append("requirements_have_unresolved_contradictions")
    elif missing:
        deterministic_status = SufficiencyStatus.insufficient
        disposition = AnswerDisposition.abstain
        issue = (
            AnswerabilityIssue.stale_evidence
            if stale_evidence_ids
            else AnswerabilityIssue.retrieval_absence
        )
        reasons.append("required_evidence_is_missing")
    elif weak:
        deterministic_status = SufficiencyStatus.partial
        disposition = AnswerDisposition.abstain
        issue = AnswerabilityIssue.evidence_below_floor
        reasons.append("required_evidence_does_not_meet_deterministic_floors")
    elif coverage.overall == CoverageStatus.complete and (
        admission.admitted_items or figure_evidence_covers_requirement
    ):
        deterministic_status = SufficiencyStatus.sufficient
        disposition = AnswerDisposition.answer
        issue = AnswerabilityIssue.none
        reasons.append("all_requirements_meet_deterministic_floors")
    else:
        deterministic_status = SufficiencyStatus.unknown
        disposition = AnswerDisposition.abstain
        issue = AnswerabilityIssue.reasoning_uncertainty
        reasons.append("deterministic_floors_did_not_settle_sufficiency")
    status = deterministic_status
    if semantic_assessor is not None and (
        deterministic_status != SufficiencyStatus.conflicting
        or allow_qualified_unresolved_answers
    ):
        source_text_by_evidence_id = source_text_by_evidence_id or {}
        source_document_id_by_evidence_id = source_document_id_by_evidence_id or {
            evidence_id: "document:unattributed"
            for evidence_id in source_text_by_evidence_id
        }
        admitted_ids = {item.evidence_id for item in admission.admitted_items}
        unknown_texts = sorted(set(source_text_by_evidence_id) - admitted_ids)
        if unknown_texts:
            raise ValueError(
                f"semantic sufficiency received unadmitted source text: {unknown_texts}"
            )
        if set(source_document_id_by_evidence_id) != set(source_text_by_evidence_id):
            raise ValueError(
                "semantic sufficiency source document identities differ from source text"
            )
        if set(source_text_by_evidence_id) & set(figure_evidence_by_id):
            raise ValueError("figure evidence cannot be passed as native source text")
        semantic_evidence_ids = tuple(
            sorted(set(source_text_by_evidence_id) | {item.evidence_id for item in semantic_figure_evidence})
        )
        if admitted_ids and not (source_text_by_evidence_id or semantic_figure_evidence):
            raise ValueError("semantic sufficiency requires admitted source text")
        if semantic_figure_evidence:
            proposal = semantic_assessor.assess(
                plan=plan,
                requirements=tuple(requirements),
                coverage=coverage,
                admitted_evidence_ids=semantic_evidence_ids,
                source_text_by_evidence_id=dict(source_text_by_evidence_id),
                source_document_id_by_evidence_id=dict(source_document_id_by_evidence_id),
                supplemental_figure_evidence=semantic_figure_evidence,
            )
        else:
            proposal = semantic_assessor.assess(
                plan=plan,
                requirements=tuple(requirements),
                coverage=coverage,
                admitted_evidence_ids=semantic_evidence_ids,
                source_text_by_evidence_id=dict(source_text_by_evidence_id),
                source_document_id_by_evidence_id=dict(source_document_id_by_evidence_id),
            )
        _validate_semantic_proposal(
            proposal=proposal,
            requirements=tuple(requirements),
            coverage=coverage,
            admission=admission,
            supplemental_figure_evidence=semantic_figure_evidence,
        )
        if (
            proposal.status == SufficiencyStatus.sufficient
            and deterministic_status != SufficiencyStatus.sufficient
            and not proposal.referenced_evidence_ids
        ):
            raise ValueError(
                "semantic sufficiency cannot upgrade a deterministic floor without citing admitted evidence"
            )
        if (
            not allow_qualified_unresolved_answers
            and proposal.status
            in {SufficiencyStatus.conflicting, SufficiencyStatus.insufficient}
            and proposal.disposition == AnswerDisposition.qualified_answer
        ):
            raise ValueError(
                "selected profile cannot authorize a qualified unresolved answer"
            )
        if (
            not semantic_authoritative
            and _semantic_status_rank(proposal.status) > _semantic_status_rank(deterministic_status)
        ):
            raise ValueError("semantic sufficiency cannot upgrade a deterministic floor")
        if (
            not semantic_authoritative
            and deterministic_status != SufficiencyStatus.sufficient
            and proposal.disposition != AnswerDisposition.abstain
        ):
            raise ValueError(
                "semantic sufficiency cannot authorize an answer across a deterministic floor"
            )
        status = proposal.status
        disposition = proposal.disposition
        issue = (
            AnswerabilityIssue.none if status == SufficiencyStatus.sufficient else proposal.issue
        )
        reasons.extend(proposal.reasons)
        semantic_findings = proposal.requirement_findings
        semantic_obligation_findings = proposal.obligation_findings
        semantic_used = True
        if semantic_findings:
            missing_states = {
                SemanticRequirementCoverageState.missing_recoverable,
                SemanticRequirementCoverageState.missing_unrecoverable,
            }
            missing = tuple(
                finding.requirement_id
                for finding in semantic_findings
                if finding.state in missing_states
            )
            weak = tuple(
                finding.requirement_id
                for finding in semantic_findings
                if finding.state == SemanticRequirementCoverageState.qualified
            )
            contradictory = tuple(
                finding.requirement_id
                for finding in semantic_findings
                if finding.state == SemanticRequirementCoverageState.conflicting
            )
    return SufficiencyDecision(
        request_id=coverage.request_id,
        generation_id=coverage.generation_id,
        status=status,
        disposition=disposition,
        coverage=coverage,
        missing_requirement_ids=missing,
        weak_requirement_ids=weak,
        contradictory_requirement_ids=contradictory,
        semantic_assessor_used=semantic_used,
        answerability_issue=issue,
        reasons=tuple(reasons),
        requirement_findings=semantic_findings,
        obligation_findings=semantic_obligation_findings,
    )


def _semantic_status_rank(status: SufficiencyStatus) -> int:
    return {
        SufficiencyStatus.conflicting: 0,
        SufficiencyStatus.insufficient: 0,
        SufficiencyStatus.unknown: 1,
        SufficiencyStatus.partial: 2,
        SufficiencyStatus.sufficient: 3,
    }[status]


def _validate_semantic_proposal(
    *,
    proposal: SemanticSufficiencyProposal,
    requirements: tuple[EvidenceRequirement, ...],
    coverage: CoverageReport,
    admission: EvidenceAdmissionReport,
    supplemental_figure_evidence: tuple[ReferencedFigureObservation, ...] = (),
) -> None:
    allowed_requirements = {item.requirement_id for item in requirements}
    allowed_evidence = {item.evidence_id for item in admission.admitted_items}
    allowed_evidence.update(item.evidence_id for item in supplemental_figure_evidence)
    allowed_documents = {
        document_id for item in coverage.requirements for document_id in item.document_ids
    }
    allowed_documents.update(item.document_id for item in supplemental_figure_evidence)
    if not set(proposal.assessed_requirement_ids).issubset(allowed_requirements):
        raise ValueError("semantic sufficiency proposal widened requirement scope")
    if not set(proposal.referenced_evidence_ids).issubset(allowed_evidence):
        raise ValueError("semantic sufficiency proposal introduced unadmitted evidence")
    if not set(proposal.referenced_document_ids).issubset(allowed_documents):
        raise ValueError("semantic sufficiency proposal widened document scope")
    if proposal.requirement_findings:
        finding_ids = [item.requirement_id for item in proposal.requirement_findings]
        if set(finding_ids) != allowed_requirements or len(finding_ids) != len(
            set(finding_ids)
        ):
            raise ValueError(
                "semantic requirement findings must assess every requirement exactly once"
            )
        for finding in proposal.requirement_findings:
            if not set(finding.evidence_ids).issubset(allowed_evidence):
                raise ValueError(
                    "semantic requirement finding introduced unadmitted evidence"
                )
        if proposal.status == SufficiencyStatus.sufficient and any(
            finding.state != SemanticRequirementCoverageState.covered
            for finding in proposal.requirement_findings
        ):
            raise ValueError(
                "sufficient semantic assessment requires covered requirement findings"
            )
    for obligation_finding in proposal.obligation_findings:
        if obligation_finding.search_anchor_id and obligation_finding.search_anchor_id not in allowed_evidence:
            raise ValueError("semantic obligation search anchor is outside admitted evidence")
        if not set(obligation_finding.evidence_ids).issubset(allowed_evidence):
            raise ValueError(
                "semantic obligation finding introduced unadmitted evidence"
            )
    if (
        proposal.status == SufficiencyStatus.sufficient
        and set(proposal.assessed_requirement_ids) != allowed_requirements
    ):
        raise ValueError(
            "semantic sufficiency cannot declare partial requirement review sufficient"
        )


def validate_follow_up(
    *,
    proposal: FollowUpProposal,
    requirements: tuple[EvidenceRequirement, ...] | list[EvidenceRequirement],
    current_round: int,
    max_rounds: int,
    prior_query_digests: frozenset[str] = frozenset(),
    authenticated_document_ids: frozenset[str] = frozenset(),
) -> ValidatedFollowUp:
    if current_round >= max_rounds:
        raise ValueError("follow-up retrieval round limit reached")
    known_requirements = {item.requirement_id for item in requirements}
    if not set(proposal.requirement_ids).issubset(known_requirements):
        raise ValueError("follow-up proposal widened requirement scope")
    scoped_documents = {
        document_id
        for requirement in requirements
        if requirement.requirement_id in proposal.requirement_ids
        for document_id in requirement.allowed_document_ids
    }
    if scoped_documents and not proposal.document_ids:
        raise ValueError("follow-up proposal omitted required document scope")
    permitted_documents = (
        scoped_documents if scoped_documents else set(authenticated_document_ids)
    )
    if set(proposal.document_ids) - permitted_documents:
        raise ValueError("follow-up proposal widened document scope")
    digest = text_digest(proposal.query.casefold().strip())
    if digest in prior_query_digests:
        raise ValueError("follow-up proposal repeats a prior query")
    return ValidatedFollowUp(
        proposal=proposal,
        round_number=current_round + 1,
        query_digest=digest,
    )


__all__ = [
    "AnswerDisposition",
    "AnswerabilityIssue",
    "AssuranceFloor",
    "ContradictionRecord",
    "CoverageReport",
    "EvidenceRequirement",
    "FollowUpProposal",
    "FollowUpProposer",
    "RequirementCoverage",
    "RequirementCoverageState",
    "SemanticObligationCoverageFinding",
    "SemanticRequirementCoverageFinding",
    "SemanticRequirementCoverageState",
    "SemanticSufficiencyAssessor",
    "SemanticSufficiencyProposal",
    "SufficiencyDecision",
    "ValidatedFollowUp",
    "assess_coverage",
    "decide_sufficiency",
    "requirements_from_plan",
    "validate_follow_up",
]
