"""Exact draft-claim closure for post-draft source verification."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.contracts.answer import AnswerBinding, AnswerSentence
from super_rag.retrieval.contracts.base import SHA256_PATTERN, canonical_digest, text_digest
from super_rag.retrieval.contracts.requirements import AnswerRequirement, CitationDecision
from super_rag.retrieval.relation_scope_proof import QualifierSupport, ScopeAlignment
from super_rag.retrieval.source_bound_spans import (
    SourceBoundEvidenceSpan,
    segment_source_text,
)

POST_DRAFT_CLAIM_CLOSER_VERSION = "post-draft-claim-closer.v1"
SOURCE_LOCAL_DRAFT_ASSESSMENT_VERSION = "source-local-draft-assessment.v1"
SOURCE_LOCAL_DRAFT_ASSESSMENT_BATCH_VERSION = (
    "source-local-draft-assessment-batch.v1"
)
POST_DRAFT_MAX_CLAIMS = 500
POST_DRAFT_MAX_BATCH_CLAIMS = 64


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DraftAtomicClaimProposal(_FrozenModel):
    sentence_id: str = Field(min_length=1, max_length=300)
    text: str = Field(min_length=1, max_length=20_000)
    start_character: int = Field(ge=0)
    end_character: int = Field(gt=0)
    requirement_ids: tuple[str, ...] = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def _range_and_requirements_are_well_formed(self) -> DraftAtomicClaimProposal:
        if self.end_character <= self.start_character:
            raise ValueError("draft claim range must be non-empty")
        if len(self.requirement_ids) != len(set(self.requirement_ids)):
            raise ValueError("draft claim requirement bindings contain duplicates")
        return self


class ClosedDraftAtomicClaim(_FrozenModel):
    claim_id: str = Field(min_length=1, max_length=300)
    answer_binding_id: str = Field(min_length=1, max_length=300)
    sentence_id: str = Field(min_length=1, max_length=300)
    text: str = Field(min_length=1, max_length=20_000)
    text_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    start_character: int = Field(ge=0)
    end_character: int = Field(gt=0)
    requirement_ids: tuple[str, ...] = Field(min_length=1, max_length=100)
    closure_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _claim_is_closed(self) -> ClosedDraftAtomicClaim:
        if self.text_digest != text_digest(self.text):
            raise ValueError("closed draft claim text digest differs")
        if self.closure_digest != _closed_claim_digest(self):
            raise ValueError("closed draft claim digest differs")
        return self


class DraftClaimExtraction(_FrozenModel):
    schema_version: Literal["ragi-post-draft-claim-extraction.v1"] = (
        "ragi-post-draft-claim-extraction.v1"
    )
    answer_binding_id: str = Field(min_length=1, max_length=300)
    answer_text_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    claims: tuple[ClosedDraftAtomicClaim, ...] = Field(min_length=1, max_length=500)
    extraction_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _extraction_is_closed(self) -> DraftClaimExtraction:
        if len({item.sentence_id for item in self.claims}) != len(self.claims):
            raise ValueError("draft extraction contains duplicate sentence claims")
        if len({item.claim_id for item in self.claims}) != len(self.claims):
            raise ValueError("draft extraction contains duplicate claim identities")
        if any(item.answer_binding_id != self.answer_binding_id for item in self.claims):
            raise ValueError("draft extraction contains a claim from another answer binding")
        if any(
            current.start_character < previous.end_character
            for previous, current in zip(self.claims, self.claims[1:], strict=False)
        ):
            raise ValueError("draft extraction claim ranges overlap or are out of order")
        if self.extraction_digest != _extraction_digest(self):
            raise ValueError("draft claim extraction digest differs")
        return self


class DraftClaimVerdict(StrEnum):
    supported = "supported"
    contradicted = "contradicted"
    conflicting = "conflicting"
    not_addressed = "not_addressed"
    unresolved = "unresolved"


class DraftRelationAlignment(StrEnum):
    exact = "exact"
    contradicted = "contradicted"
    different = "different"
    unresolved = "unresolved"


class DraftEntityAlignment(StrEnum):
    exact = "exact"
    different = "different"
    unresolved = "unresolved"


class DraftMaterialCoverage(StrEnum):
    complete = "complete"
    partial = "partial"
    none = "none"
    unresolved = "unresolved"


class DraftAssessmentReasonCode(StrEnum):
    relation_not_stated = "relation_not_stated"
    relation_differs = "relation_differs"
    entity_differs = "entity_differs"
    scope_differs = "scope_differs"
    material_qualifier_missing = "material_qualifier_missing"
    source_conflicts = "source_conflicts"
    ambiguous_reference = "ambiguous_reference"


class SourceLocalDraftClaimAssessmentProposal(_FrozenModel):
    """One semantic proposal that has seen exactly one source."""

    proposal_version: Literal["source-local-draft-assessment.v1"] = (
        "source-local-draft-assessment.v1"
    )
    claim_id: str = Field(min_length=1, max_length=300)
    claim_closure_digest: str = Field(pattern=SHA256_PATTERN)
    assessment_text_digest: str = Field(pattern=SHA256_PATTERN)
    requirements_digest: str = Field(pattern=SHA256_PATTERN)
    evidence_id: str = Field(min_length=1, max_length=300)
    source_text_digest: str = Field(pattern=SHA256_PATTERN)
    span_registry_digest: str = Field(pattern=SHA256_PATTERN)
    verdict: DraftClaimVerdict
    relation_alignment: DraftRelationAlignment
    entity_alignment: DraftEntityAlignment
    scope_alignment: ScopeAlignment
    qualifier_support: QualifierSupport
    material_coverage: DraftMaterialCoverage
    supporting_span_ids: tuple[str, ...] = Field(default=(), max_length=500)
    contradicting_span_ids: tuple[str, ...] = Field(default=(), max_length=500)
    confidence: float = Field(ge=0.0, le=1.0)
    reason_codes: tuple[DraftAssessmentReasonCode, ...] = Field(default=(), max_length=20)
    satisfied_requirement_ids: tuple[str, ...] = Field(default=(), max_length=100)
    unsatisfied_requirement_ids: tuple[str, ...] = Field(default=(), max_length=100)
    assessor_version: str = Field(min_length=1, max_length=200)

    @model_validator(mode="after")
    def _span_roles_and_semantics_match_verdict(
        self,
    ) -> SourceLocalDraftClaimAssessmentProposal:
        supporting = self.supporting_span_ids
        contradicting = self.contradicting_span_ids
        if len(supporting) != len(set(supporting)):
            raise ValueError("supporting draft assessment spans contain duplicates")
        if len(contradicting) != len(set(contradicting)):
            raise ValueError("contradicting draft assessment spans contain duplicates")
        if set(supporting) & set(contradicting):
            raise ValueError("a source span cannot both support and contradict a draft claim")
        if len(self.reason_codes) != len(set(self.reason_codes)):
            raise ValueError("draft assessment reason codes contain duplicates")
        if len(self.satisfied_requirement_ids) != len(set(self.satisfied_requirement_ids)):
            raise ValueError("satisfied draft requirements contain duplicates")
        if len(self.unsatisfied_requirement_ids) != len(
            set(self.unsatisfied_requirement_ids)
        ):
            raise ValueError("unsatisfied draft requirements contain duplicates")
        if set(self.satisfied_requirement_ids) & set(self.unsatisfied_requirement_ids):
            raise ValueError("a draft requirement cannot be both satisfied and unsatisfied")

        exact_support = (
            self.relation_alignment == DraftRelationAlignment.exact
            and self.entity_alignment == DraftEntityAlignment.exact
            and self.scope_alignment == ScopeAlignment.exact
            and self.qualifier_support
            in {QualifierSupport.complete, QualifierSupport.not_applicable}
        )
        exact_contradiction = (
            self.relation_alignment == DraftRelationAlignment.contradicted
            and self.entity_alignment == DraftEntityAlignment.exact
            and self.scope_alignment == ScopeAlignment.exact
            and self.qualifier_support
            in {QualifierSupport.complete, QualifierSupport.not_applicable}
        )
        if self.verdict == DraftClaimVerdict.supported:
            if (
                not supporting
                or contradicting
                or not exact_support
                or self.material_coverage != DraftMaterialCoverage.complete
            ):
                raise ValueError("supported draft claims require exact source support only")
        elif self.verdict == DraftClaimVerdict.contradicted:
            if supporting or not contradicting or not exact_contradiction:
                raise ValueError("contradicted draft claims require exact contradiction only")
        elif self.verdict == DraftClaimVerdict.conflicting:
            if not supporting or not contradicting:
                raise ValueError("conflicting source assessments require both span roles")
        elif supporting or contradicting:
            raise ValueError("unproved draft claims cannot claim source spans")
        if self.verdict != DraftClaimVerdict.supported and self.satisfied_requirement_ids:
            raise ValueError("only supported draft claims can satisfy answer requirements")
        return self


class SourceLocalDraftClaimAssessmentBatchProposal(_FrozenModel):
    """One complete unique set of claim proposals over one immutable source."""

    batch_version: Literal["source-local-draft-assessment-batch.v1"] = (
        "source-local-draft-assessment-batch.v1"
    )
    batch_binding_digest: str = Field(pattern=SHA256_PATTERN)
    evidence_id: str = Field(min_length=1, max_length=300)
    source_text_digest: str = Field(pattern=SHA256_PATTERN)
    span_registry_digest: str = Field(pattern=SHA256_PATTERN)
    assessor_version: str = Field(min_length=1, max_length=200)
    proposals: tuple[SourceLocalDraftClaimAssessmentProposal, ...] = Field(
        min_length=1,
        max_length=POST_DRAFT_MAX_BATCH_CLAIMS,
    )

    @model_validator(mode="after")
    def _proposal_is_one_source_and_assessor(
        self,
    ) -> SourceLocalDraftClaimAssessmentBatchProposal:
        claim_ids = [item.claim_id for item in self.proposals]
        if len(claim_ids) != len(set(claim_ids)):
            raise ValueError("source-local draft batch contains duplicate claims")
        if any(
            item.evidence_id != self.evidence_id
            or item.source_text_digest != self.source_text_digest
            or item.span_registry_digest != self.span_registry_digest
            for item in self.proposals
        ):
            raise ValueError("source-local draft batch proposals escape their source")
        if any(item.assessor_version != self.assessor_version for item in self.proposals):
            raise ValueError("source-local draft batch assessor versions differ")
        return self


class ClosedSourceLocalDraftClaimAssessment(_FrozenModel):
    proposal: SourceLocalDraftClaimAssessmentProposal
    referenced_spans: tuple[SourceBoundEvidenceSpan, ...] = Field(max_length=1_000)
    assessment_digest: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _assessment_is_closed(self) -> ClosedSourceLocalDraftClaimAssessment:
        referenced_ids = [item.span_id for item in self.referenced_spans]
        proposal_ids = set(
            self.proposal.supporting_span_ids + self.proposal.contradicting_span_ids
        )
        if len(referenced_ids) != len(set(referenced_ids)) or set(referenced_ids) != proposal_ids:
            raise ValueError("closed source-local assessment span registry differs")
        if any(
            item.evidence_id != self.proposal.evidence_id
            or item.source_text_digest != self.proposal.source_text_digest
            for item in self.referenced_spans
        ):
            raise ValueError("closed source-local assessment spans escape their source")
        if self.assessment_digest != _closed_source_assessment_digest(self):
            raise ValueError("closed source-local draft assessment digest differs")
        return self


class ClosedSourceLocalDraftClaimAssessmentBatch(_FrozenModel):
    """Digest-closed ordered assessments returned for one source batch."""

    schema_version: Literal["ragi-closed-source-local-draft-assessment-batch.v1"] = (
        "ragi-closed-source-local-draft-assessment-batch.v1"
    )
    proposal: SourceLocalDraftClaimAssessmentBatchProposal
    ordered_claim_ids: tuple[str, ...] = Field(
        min_length=1,
        max_length=POST_DRAFT_MAX_BATCH_CLAIMS,
    )
    assessments: tuple[ClosedSourceLocalDraftClaimAssessment, ...] = Field(
        min_length=1,
        max_length=POST_DRAFT_MAX_BATCH_CLAIMS,
    )
    closure_digest: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _batch_is_exact_and_digest_closed(
        self,
    ) -> ClosedSourceLocalDraftClaimAssessmentBatch:
        assessment_claim_ids = tuple(item.proposal.claim_id for item in self.assessments)
        if assessment_claim_ids != self.ordered_claim_ids:
            raise ValueError("closed source-local draft batch claim order differs")
        proposal_by_claim = {item.claim_id: item for item in self.proposal.proposals}
        if (
            len(proposal_by_claim) != len(self.proposal.proposals)
            or len(self.ordered_claim_ids) != len(set(self.ordered_claim_ids))
            or set(self.ordered_claim_ids) != set(proposal_by_claim)
            or tuple(proposal_by_claim[item].model_dump(mode="json") for item in self.ordered_claim_ids)
            != tuple(item.proposal.model_dump(mode="json") for item in self.assessments)
        ):
            raise ValueError("closed source-local draft batch assessments differ")
        if self.closure_digest != _closed_source_local_draft_batch_digest(self):
            raise ValueError("closed source-local draft batch digest differs")
        return self


class DraftClaimResolutionStatus(StrEnum):
    supported = "supported"
    nonresponsive = "nonresponsive"
    contradicted = "contradicted"
    conflicting = "conflicting"
    unsupported = "unsupported"
    unresolved = "unresolved"


class ClosedDraftClaimResolution(_FrozenModel):
    claim_id: str = Field(min_length=1, max_length=300)
    claim_closure_digest: str = Field(pattern=SHA256_PATTERN)
    assessment_digests: tuple[str, ...] = Field(min_length=1, max_length=1_000)
    status: DraftClaimResolutionStatus
    supporting_evidence_ids: tuple[str, ...] = Field(default=(), max_length=1_000)
    supporting_span_ids: tuple[str, ...] = Field(default=(), max_length=5_000)
    contradicting_evidence_ids: tuple[str, ...] = Field(default=(), max_length=1_000)
    contradicting_span_ids: tuple[str, ...] = Field(default=(), max_length=5_000)
    reason_codes: tuple[DraftAssessmentReasonCode, ...] = Field(default=(), max_length=100)
    satisfied_requirement_ids: tuple[str, ...] = Field(default=(), max_length=500)
    confidence: float = Field(ge=0.0, le=1.0)
    resolution_digest: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _resolution_is_closed_and_consistent(self) -> ClosedDraftClaimResolution:
        if len(self.assessment_digests) != len(set(self.assessment_digests)):
            raise ValueError("draft claim resolution contains duplicate assessments")
        if len(self.supporting_evidence_ids) != len(set(self.supporting_evidence_ids)):
            raise ValueError("draft claim resolution contains duplicate supporting sources")
        if len(self.contradicting_evidence_ids) != len(
            set(self.contradicting_evidence_ids)
        ):
            raise ValueError("draft claim resolution contains duplicate contradicting sources")
        if len(self.supporting_span_ids) != len(set(self.supporting_span_ids)):
            raise ValueError("draft claim resolution contains duplicate supporting spans")
        if len(self.contradicting_span_ids) != len(set(self.contradicting_span_ids)):
            raise ValueError("draft claim resolution contains duplicate contradicting spans")
        if len(self.satisfied_requirement_ids) != len(set(self.satisfied_requirement_ids)):
            raise ValueError("draft claim resolution contains duplicate satisfied requirements")
        supporting = bool(self.supporting_span_ids)
        contradicting = bool(self.contradicting_span_ids)
        if supporting != bool(self.supporting_evidence_ids):
            raise ValueError("supporting source and span identities must agree")
        if contradicting != bool(self.contradicting_evidence_ids):
            raise ValueError("contradicting source and span identities must agree")
        if self.status == DraftClaimResolutionStatus.supported:
            if not supporting or contradicting or not self.satisfied_requirement_ids:
                raise ValueError("supported draft resolution requires support only")
        elif self.status == DraftClaimResolutionStatus.nonresponsive:
            if not supporting or contradicting or self.satisfied_requirement_ids:
                raise ValueError(
                    "nonresponsive draft resolution requires factual support without "
                    "requirement satisfaction"
                )
        elif self.status == DraftClaimResolutionStatus.contradicted:
            if supporting or not contradicting:
                raise ValueError("contradicted draft resolution requires contradiction only")
        elif self.status == DraftClaimResolutionStatus.conflicting:
            if not supporting or not contradicting:
                raise ValueError("conflicting draft resolution requires both proof roles")
        elif supporting or contradicting:
            raise ValueError("unproved draft resolution cannot contain proof spans")
        if self.status != DraftClaimResolutionStatus.supported and self.satisfied_requirement_ids:
            raise ValueError("only supported draft resolutions can satisfy requirements")
        if self.resolution_digest != _draft_claim_resolution_digest(self):
            raise ValueError("closed draft claim resolution digest differs")
        return self


class PostDraftClaimResolutionReport(_FrozenModel):
    schema_version: Literal["ragi-post-draft-claim-resolution.v1"] = (
        "ragi-post-draft-claim-resolution.v1"
    )
    extraction_digest: str = Field(pattern=SHA256_PATTERN)
    expected_evidence_ids: tuple[str, ...] = Field(min_length=1, max_length=1_000)
    resolutions: tuple[ClosedDraftClaimResolution, ...] = Field(min_length=1, max_length=500)
    report_digest: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _report_is_closed(self) -> PostDraftClaimResolutionReport:
        if len({item.claim_id for item in self.resolutions}) != len(self.resolutions):
            raise ValueError("post-draft report contains duplicate claim resolutions")
        if len(self.expected_evidence_ids) != len(set(self.expected_evidence_ids)):
            raise ValueError("post-draft report contains duplicate expected evidence")
        if self.report_digest != _post_draft_resolution_report_digest(self):
            raise ValueError("post-draft claim resolution report digest differs")
        return self


class PostDraftAnswerOutcome(StrEnum):
    complete = "complete"
    partial = "partial"
    abstain = "abstain"


class PostDraftSurvivalPolicy(_FrozenModel):
    mandatory_requirement_ids: tuple[str, ...] = Field(default=(), max_length=500)
    optional_requirement_ids: tuple[str, ...] = Field(default=(), max_length=500)
    allow_partial: bool = False

    @model_validator(mode="after")
    def _requirements_are_unique_and_disjoint(self) -> PostDraftSurvivalPolicy:
        mandatory = self.mandatory_requirement_ids
        optional = self.optional_requirement_ids
        if len(mandatory) != len(set(mandatory)):
            raise ValueError("mandatory post-draft requirements contain duplicates")
        if len(optional) != len(set(optional)):
            raise ValueError("optional post-draft requirements contain duplicates")
        if set(mandatory) & set(optional):
            raise ValueError("mandatory and optional post-draft requirements overlap")
        if not mandatory and not optional:
            raise ValueError("post-draft survival policy requires an answer requirement")
        return self


class PostDraftPruningDecision(_FrozenModel):
    original_binding_id: str = Field(min_length=1, max_length=300)
    original_binding_digest: str = Field(pattern=SHA256_PATTERN)
    extraction_digest: str = Field(pattern=SHA256_PATTERN)
    resolution_report_digest: str = Field(pattern=SHA256_PATTERN)
    policy_digest: str = Field(pattern=SHA256_PATTERN)
    outcome: PostDraftAnswerOutcome
    verified_sentence_ids: tuple[str, ...] = Field(default=(), max_length=1_000)
    unsupported_sentence_ids: tuple[str, ...] = Field(default=(), max_length=1_000)
    released_sentence_ids: tuple[str, ...] = Field(default=(), max_length=1_000)
    deleted_sentence_ids: tuple[str, ...] = Field(default=(), max_length=1_000)
    covered_requirement_ids: tuple[str, ...] = Field(default=(), max_length=500)
    uncovered_mandatory_requirement_ids: tuple[str, ...] = Field(default=(), max_length=500)
    uncovered_optional_requirement_ids: tuple[str, ...] = Field(default=(), max_length=500)
    decision_digest: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _decision_is_closed_and_consistent(self) -> PostDraftPruningDecision:
        if set(self.verified_sentence_ids) & set(self.unsupported_sentence_ids):
            raise ValueError("a post-draft sentence cannot be both verified and unsupported")
        if not set(self.released_sentence_ids).issubset(self.verified_sentence_ids):
            raise ValueError("post-draft release can contain only verified sentences")
        if self.outcome == PostDraftAnswerOutcome.abstain and self.released_sentence_ids:
            raise ValueError("post-draft abstention cannot release sentences")
        if self.outcome != PostDraftAnswerOutcome.abstain and not self.released_sentence_ids:
            raise ValueError("post-draft answer outcomes require a released sentence")
        if self.decision_digest != _post_draft_pruning_decision_digest(self):
            raise ValueError("post-draft pruning decision digest differs")
        return self


class PostDraftPrunedAnswer(_FrozenModel):
    decision: PostDraftPruningDecision
    binding: AnswerBinding | None = None
    artifact_digest: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _artifact_is_closed(self) -> PostDraftPrunedAnswer:
        if (self.binding is None) != (
            self.decision.outcome == PostDraftAnswerOutcome.abstain
        ):
            raise ValueError("post-draft binding presence contradicts its outcome")
        if self.binding is not None and tuple(
            item.sentence_id for item in self.binding.sentences
        ) != self.decision.released_sentence_ids:
            raise ValueError("post-draft binding differs from released sentence identities")
        if self.artifact_digest != _post_draft_pruned_answer_digest(self):
            raise ValueError("post-draft pruned answer artifact digest differs")
        return self


def close_draft_claim_proposals(
    *,
    binding: AnswerBinding,
    proposals: Sequence[DraftAtomicClaimProposal],
    available_requirement_ids: Sequence[str],
) -> DraftClaimExtraction:
    """Close exactly one exact-offset material claim for every answer sentence."""

    by_sentence = {item.sentence_id: item for item in proposals}
    sentence_ids = [item.sentence_id for item in binding.sentences]
    if len(by_sentence) != len(proposals) or set(by_sentence) != set(sentence_ids):
        raise ValueError("draft proposals must cover every answer sentence exactly once")
    allowed_requirements = set(available_requirement_ids)
    claims: list[ClosedDraftAtomicClaim] = []
    cursor = 0
    for sentence in binding.sentences:
        start = binding.answer_text.find(sentence.text, cursor)
        if start < 0:
            raise ValueError("answer sentence is not an ordered substring of the draft")
        end = start + len(sentence.text)
        proposal = by_sentence[sentence.sentence_id]
        if (
            proposal.start_character != start
            or proposal.end_character != end
            or proposal.text != sentence.text
            or binding.answer_text[start:end] != proposal.text
        ):
            raise ValueError("draft claim proposal widened or changed its answer sentence")
        if not set(proposal.requirement_ids).issubset(allowed_requirements):
            raise ValueError("draft claim references an unavailable requirement")
        payload = {
            "closer": POST_DRAFT_CLAIM_CLOSER_VERSION,
            "answer_binding_id": binding.binding_id,
            **proposal.model_dump(mode="json"),
        }
        digest = canonical_digest(payload)
        claims.append(
            ClosedDraftAtomicClaim(
                claim_id=f"draft-claim:{digest.removeprefix('sha256:')[:32]}",
                answer_binding_id=binding.binding_id,
                sentence_id=proposal.sentence_id,
                text=proposal.text,
                text_digest=text_digest(proposal.text),
                start_character=start,
                end_character=end,
                requirement_ids=proposal.requirement_ids,
                closure_digest=digest,
            )
        )
        cursor = end
    answer_text_digest = text_digest(binding.answer_text)
    return DraftClaimExtraction(
        answer_binding_id=binding.binding_id,
        answer_text_digest=answer_text_digest,
        claims=tuple(claims),
        extraction_digest=canonical_digest(
            {
                "schema": "ragi-post-draft-claim-extraction.v1",
                "answer_binding_id": binding.binding_id,
                "answer_text_digest": answer_text_digest,
                "claims": [item.model_dump(mode="json") for item in claims],
            }
        ),
    )


def extract_binding_sentence_claims(
    *,
    binding: AnswerBinding,
    available_requirement_ids: Sequence[str],
) -> DraftClaimExtraction:
    """Deterministically nominate each typed answer sentence as one material claim."""

    cursor = 0
    proposals: list[DraftAtomicClaimProposal] = []
    for sentence in binding.sentences:
        start = binding.answer_text.find(sentence.text, cursor)
        if start < 0:
            raise ValueError("answer sentence is not an ordered substring of the draft")
        proposals.append(
            DraftAtomicClaimProposal(
                sentence_id=sentence.sentence_id,
                text=sentence.text,
                start_character=start,
                end_character=start + len(sentence.text),
                requirement_ids=tuple(sentence.requirement_ids),
            )
        )
        cursor = start + len(sentence.text)
    return close_draft_claim_proposals(
        binding=binding,
        proposals=proposals,
        available_requirement_ids=available_requirement_ids,
    )


def source_span_registry_digest(spans: Sequence[SourceBoundEvidenceSpan]) -> str:
    return canonical_digest([item.model_dump(mode="json") for item in spans])


def draft_requirements_digest(requirements: Sequence[AnswerRequirement]) -> str:
    return canonical_digest(
        [
            item.model_dump(mode="json")
            for item in sorted(requirements, key=lambda value: value.requirement_id)
        ]
    )


def source_local_draft_batch_binding_digest(
    *,
    claims: Sequence[ClosedDraftAtomicClaim],
    assessment_texts: Sequence[str],
    requirements_by_claim: Sequence[Sequence[AnswerRequirement]],
    evidence_id: str,
    source_text_digest: str,
    span_registry_digest: str,
) -> str:
    """Bind one ordered claim batch to its exact source-local assessor inputs."""

    if not 1 <= len(claims) <= POST_DRAFT_MAX_BATCH_CLAIMS:
        raise ValueError("source-local draft batch must contain between one and 64 claims")
    if len(assessment_texts) != len(claims) or len(requirements_by_claim) != len(claims):
        raise ValueError("source-local draft batch input columns must have equal lengths")
    claim_ids = [item.claim_id for item in claims]
    if len(claim_ids) != len(set(claim_ids)):
        raise ValueError("source-local draft batch contains duplicate claims")
    inputs: list[dict[str, object]] = []
    for claim, assessment_text, requirements in zip(
        claims,
        assessment_texts,
        requirements_by_claim,
        strict=True,
    ):
        requirement_ids = tuple(item.requirement_id for item in requirements)
        if len(requirement_ids) != len(set(requirement_ids)) or set(
            requirement_ids
        ) != set(claim.requirement_ids):
            raise ValueError("source-local draft batch requirements differ from a claim")
        inputs.append(
            {
                "claim_id": claim.claim_id,
                "claim_closure_digest": claim.closure_digest,
                "assessment_text_digest": text_digest(assessment_text),
                "requirements_digest": draft_requirements_digest(requirements),
            }
        )
    return canonical_digest(
        {
            "schema": "ragi-source-local-draft-assessment-batch-binding.v1",
            "evidence_id": evidence_id,
            "source_text_digest": source_text_digest,
            "span_registry_digest": span_registry_digest,
            "claim_inputs": inputs,
        }
    )


def close_source_local_draft_assessment_batch(
    *,
    claims: Sequence[ClosedDraftAtomicClaim],
    assessment_texts: Sequence[str],
    requirements_by_claim: Sequence[Sequence[AnswerRequirement]],
    evidence_id: str,
    source_text: str,
    proposal: SourceLocalDraftClaimAssessmentBatchProposal,
) -> ClosedSourceLocalDraftClaimAssessmentBatch:
    """Close exactly the requested ordered claim set over one immutable source."""

    spans = segment_source_text(evidence_id=evidence_id, source_text=source_text)
    source_digest = text_digest(source_text)
    span_digest = source_span_registry_digest(spans)
    expected_binding_digest = source_local_draft_batch_binding_digest(
        claims=claims,
        assessment_texts=assessment_texts,
        requirements_by_claim=requirements_by_claim,
        evidence_id=evidence_id,
        source_text_digest=source_digest,
        span_registry_digest=span_digest,
    )
    if proposal.batch_binding_digest != expected_binding_digest:
        raise ValueError("source-local draft batch binding digest differs")
    if (
        proposal.evidence_id != evidence_id
        or proposal.source_text_digest != source_digest
        or proposal.span_registry_digest != span_digest
    ):
        raise ValueError("source-local draft batch is bound to another source")
    expected_claim_ids = tuple(item.claim_id for item in claims)
    proposed_claim_ids = tuple(item.claim_id for item in proposal.proposals)
    if len(proposed_claim_ids) != len(expected_claim_ids) or set(
        proposed_claim_ids
    ) != set(expected_claim_ids):
        raise ValueError(
            "source-local draft batch must return every requested claim exactly once"
        )
    proposal_by_claim_id = {item.claim_id: item for item in proposal.proposals}

    assessments = tuple(
        close_source_local_draft_assessment(
            claim=claim,
            evidence_id=evidence_id,
            source_text=source_text,
            proposal=claim_proposal,
            requirements=requirements,
            assessment_text=assessment_text,
        )
        for claim, assessment_text, requirements in zip(
            claims,
            assessment_texts,
            requirements_by_claim,
            strict=True,
        )
        for claim_proposal in (proposal_by_claim_id[claim.claim_id],)
    )
    canonical_proposal = SourceLocalDraftClaimAssessmentBatchProposal(
        batch_version=proposal.batch_version,
        batch_binding_digest=proposal.batch_binding_digest,
        evidence_id=proposal.evidence_id,
        source_text_digest=proposal.source_text_digest,
        span_registry_digest=proposal.span_registry_digest,
        assessor_version=proposal.assessor_version,
        proposals=tuple(item.proposal for item in assessments),
    )
    payload = {
        "schema_version": "ragi-closed-source-local-draft-assessment-batch.v1",
        "proposal": canonical_proposal.model_dump(mode="json"),
        "ordered_claim_ids": list(expected_claim_ids),
        "assessments": [item.model_dump(mode="json") for item in assessments],
    }
    return ClosedSourceLocalDraftClaimAssessmentBatch(
        proposal=canonical_proposal,
        ordered_claim_ids=expected_claim_ids,
        assessments=assessments,
        closure_digest=canonical_digest(payload),
    )


def close_source_local_draft_assessment(
    *,
    claim: ClosedDraftAtomicClaim,
    evidence_id: str,
    source_text: str,
    proposal: SourceLocalDraftClaimAssessmentProposal,
    requirements: Sequence[AnswerRequirement],
    assessment_text: str | None = None,
) -> ClosedSourceLocalDraftClaimAssessment:
    """Close one semantic proposal over one exact, current source registry."""

    if proposal.claim_id != claim.claim_id:
        raise ValueError("source-local assessment is bound to another draft claim")
    if proposal.claim_closure_digest != claim.closure_digest:
        raise ValueError("source-local assessment draft claim digest differs")
    assessed_text = claim.text if assessment_text is None else assessment_text
    if proposal.assessment_text_digest != text_digest(assessed_text):
        raise ValueError("source-local assessment material text digest differs")
    requirement_ids = tuple(item.requirement_id for item in requirements)
    if len(requirement_ids) != len(set(requirement_ids)) or set(requirement_ids) != set(
        claim.requirement_ids
    ):
        raise ValueError("source-local assessment requirements differ from the draft claim")
    if proposal.requirements_digest != draft_requirements_digest(requirements):
        raise ValueError("source-local assessment requirements digest differs")
    classified_requirements = (
        proposal.satisfied_requirement_ids + proposal.unsatisfied_requirement_ids
    )
    if len(classified_requirements) != len(set(classified_requirements)) or set(
        classified_requirements
    ) != set(requirement_ids):
        raise ValueError("source-local assessment must classify every bound requirement")
    if proposal.evidence_id != evidence_id:
        raise ValueError("source-local assessment is bound to another evidence source")
    if proposal.source_text_digest != text_digest(source_text):
        raise ValueError("source-local assessment source text digest differs")
    spans = segment_source_text(evidence_id=evidence_id, source_text=source_text)
    if proposal.span_registry_digest != source_span_registry_digest(spans):
        raise ValueError("source-local assessment span registry digest differs")

    span_by_id = {item.span_id: item for item in spans}
    referenced_ids = set(proposal.supporting_span_ids + proposal.contradicting_span_ids)
    unknown = sorted(referenced_ids - set(span_by_id))
    if unknown:
        raise ValueError("source-local assessment references an unknown exact source span")
    canonical_proposal = proposal.model_copy(
        update={
            "supporting_span_ids": tuple(
                item.span_id
                for item in spans
                if item.span_id in set(proposal.supporting_span_ids)
            ),
            "contradicting_span_ids": tuple(
                item.span_id
                for item in spans
                if item.span_id in set(proposal.contradicting_span_ids)
            ),
            "reason_codes": tuple(sorted(proposal.reason_codes, key=lambda item: item.value)),
        }
    )
    referenced_spans = tuple(item for item in spans if item.span_id in referenced_ids)
    for span in referenced_spans:
        span.verify_against_source(source_text)
    payload = {
        "proposal": canonical_proposal.model_dump(mode="json"),
        "referenced_spans": [item.model_dump(mode="json") for item in referenced_spans],
    }
    return ClosedSourceLocalDraftClaimAssessment(
        proposal=canonical_proposal,
        referenced_spans=referenced_spans,
        assessment_digest=canonical_digest(payload),
    )


def reduce_source_local_draft_assessments(
    *,
    extraction: DraftClaimExtraction,
    assessments: Sequence[ClosedSourceLocalDraftClaimAssessment],
    expected_evidence_ids: Sequence[str],
) -> PostDraftClaimResolutionReport:
    """Union independent source assessments without source-order effects."""

    evidence_ids = tuple(sorted(expected_evidence_ids))
    if not evidence_ids or len(evidence_ids) != len(set(evidence_ids)):
        raise ValueError("expected source-local evidence must be non-empty and unique")
    claims_by_id = {item.claim_id: item for item in extraction.claims}
    by_pair: dict[tuple[str, str], ClosedSourceLocalDraftClaimAssessment] = {}
    for assessment in assessments:
        proposal = assessment.proposal
        claim = claims_by_id.get(proposal.claim_id)
        if claim is None:
            raise ValueError("source-local assessment references an unknown draft claim")
        if proposal.claim_closure_digest != claim.closure_digest:
            raise ValueError("source-local assessment draft claim digest differs")
        if proposal.evidence_id not in evidence_ids:
            raise ValueError("source-local assessment references unexpected evidence")
        pair = (proposal.claim_id, proposal.evidence_id)
        if pair in by_pair:
            raise ValueError("draft claim and evidence pair was assessed more than once")
        by_pair[pair] = assessment
    expected_pairs = {
        (claim.claim_id, evidence_id)
        for claim in extraction.claims
        for evidence_id in evidence_ids
    }
    if set(by_pair) != expected_pairs:
        raise ValueError("every draft claim must be assessed against every expected source")

    resolutions: list[ClosedDraftClaimResolution] = []
    for claim in extraction.claims:
        local = tuple(by_pair[(claim.claim_id, evidence_id)] for evidence_id in evidence_ids)
        supporting = tuple(
            item
            for item in local
            if item.proposal.verdict
            in {DraftClaimVerdict.supported, DraftClaimVerdict.conflicting}
        )
        contradicting = tuple(
            item
            for item in local
            if item.proposal.verdict
            in {DraftClaimVerdict.contradicted, DraftClaimVerdict.conflicting}
        )
        unresolved = any(
            item.proposal.verdict == DraftClaimVerdict.unresolved for item in local
        )
        if supporting and contradicting:
            status = DraftClaimResolutionStatus.conflicting
            confidence = max(item.proposal.confidence for item in (*supporting, *contradicting))
        elif supporting:
            has_satisfied_requirement = any(
                item.proposal.satisfied_requirement_ids for item in supporting
            )
            status = (
                DraftClaimResolutionStatus.supported
                if has_satisfied_requirement
                else DraftClaimResolutionStatus.nonresponsive
            )
            confidence = max(item.proposal.confidence for item in supporting)
        elif contradicting:
            status = DraftClaimResolutionStatus.contradicted
            confidence = max(item.proposal.confidence for item in contradicting)
        elif unresolved:
            status = DraftClaimResolutionStatus.unresolved
            confidence = max(item.proposal.confidence for item in local)
        else:
            status = DraftClaimResolutionStatus.unsupported
            confidence = max(item.proposal.confidence for item in local)

        supporting_evidence = tuple(
            item.proposal.evidence_id for item in supporting
        )
        contradicting_evidence = tuple(
            item.proposal.evidence_id for item in contradicting
        )
        supporting_spans = tuple(
            span_id
            for item in supporting
            for span_id in item.proposal.supporting_span_ids
        )
        contradicting_spans = tuple(
            span_id
            for item in contradicting
            for span_id in item.proposal.contradicting_span_ids
        )
        reason_codes = tuple(
            sorted(
                {
                    reason
                    for item in local
                    for reason in item.proposal.reason_codes
                },
                key=lambda item: item.value,
            )
        )
        satisfied_requirements = (
            tuple(
                sorted(
                    {
                        requirement_id
                        for item in supporting
                        for requirement_id in item.proposal.satisfied_requirement_ids
                    }
                )
            )
            if status == DraftClaimResolutionStatus.supported
            else ()
        )
        assessment_digests = tuple(item.assessment_digest for item in local)
        payload = {
            "claim_id": claim.claim_id,
            "claim_closure_digest": claim.closure_digest,
            "assessment_digests": list(assessment_digests),
            "status": status.value,
            "supporting_evidence_ids": list(supporting_evidence),
            "supporting_span_ids": list(supporting_spans),
            "contradicting_evidence_ids": list(contradicting_evidence),
            "contradicting_span_ids": list(contradicting_spans),
            "reason_codes": [item.value for item in reason_codes],
            "satisfied_requirement_ids": list(satisfied_requirements),
            "confidence": confidence,
        }
        resolutions.append(
            ClosedDraftClaimResolution(
                claim_id=claim.claim_id,
                claim_closure_digest=claim.closure_digest,
                assessment_digests=assessment_digests,
                status=status,
                supporting_evidence_ids=supporting_evidence,
                supporting_span_ids=supporting_spans,
                contradicting_evidence_ids=contradicting_evidence,
                contradicting_span_ids=contradicting_spans,
                reason_codes=reason_codes,
                satisfied_requirement_ids=satisfied_requirements,
                confidence=confidence,
                resolution_digest=canonical_digest(payload),
            )
        )
    report_payload = {
        "schema": "ragi-post-draft-claim-resolution.v1",
        "extraction_digest": extraction.extraction_digest,
        "expected_evidence_ids": list(evidence_ids),
        "resolutions": [item.model_dump(mode="json") for item in resolutions],
    }
    return PostDraftClaimResolutionReport(
        extraction_digest=extraction.extraction_digest,
        expected_evidence_ids=evidence_ids,
        resolutions=tuple(resolutions),
        report_digest=canonical_digest(report_payload),
    )


def prune_post_draft_answer(
    *,
    binding: AnswerBinding,
    extraction: DraftClaimExtraction,
    resolution_report: PostDraftClaimResolutionReport,
    policy: PostDraftSurvivalPolicy,
    citation_label_by_evidence_id: Mapping[str, str],
) -> PostDraftPrunedAnswer:
    """Delete unsupported sentences and rebuild citations from accepted source support."""

    if extraction.answer_binding_id != binding.binding_id:
        raise ValueError("draft extraction is bound to another answer")
    if extraction.answer_text_digest != text_digest(binding.answer_text):
        raise ValueError("draft extraction answer text digest differs")
    if resolution_report.extraction_digest != extraction.extraction_digest:
        raise ValueError("post-draft resolution report is bound to another extraction")
    expected_evidence_ids = resolution_report.expected_evidence_ids
    if set(citation_label_by_evidence_id) != set(expected_evidence_ids):
        raise ValueError("citation labels must cover exactly the assessed evidence sources")
    labels = tuple(citation_label_by_evidence_id[item] for item in expected_evidence_ids)
    for label in labels:
        validate_citation_label(label)
    if len(labels) != len(set(labels)):
        raise ValueError("post-draft citation labels must identify sources uniquely")

    all_requirement_ids = (
        policy.mandatory_requirement_ids + policy.optional_requirement_ids
    )
    allowed_requirements = set(all_requirement_ids)
    claim_by_sentence = {item.sentence_id: item for item in extraction.claims}
    resolution_by_claim = {item.claim_id: item for item in resolution_report.resolutions}
    sentence_ids = tuple(item.sentence_id for item in binding.sentences)
    if set(claim_by_sentence) != set(sentence_ids):
        raise ValueError("draft extraction no longer covers every answer sentence")
    if set(resolution_by_claim) != {item.claim_id for item in extraction.claims}:
        raise ValueError("post-draft report no longer covers every extracted claim")
    if any(
        not set(claim.requirement_ids).issubset(allowed_requirements)
        for claim in extraction.claims
    ):
        raise ValueError("post-draft claim references a requirement outside survival policy")

    verified_sentences: list[AnswerSentence] = []
    verified_ids: list[str] = []
    unsupported_ids: list[str] = []
    covered_requirements: set[str] = set()
    available_labels = tuple(sorted(labels, key=len, reverse=True))
    for sentence in binding.sentences:
        claim = claim_by_sentence[sentence.sentence_id]
        resolution = resolution_by_claim[claim.claim_id]
        if resolution.claim_closure_digest != claim.closure_digest:
            raise ValueError("post-draft resolution claim digest differs")
        if resolution.status != DraftClaimResolutionStatus.supported:
            unsupported_ids.append(sentence.sentence_id)
            continue
        material_text = material_claim_text(
            sentence.text,
            citation_labels=available_labels,
        )
        source_labels = tuple(
            citation_label_by_evidence_id[evidence_id]
            for evidence_id in resolution.supporting_evidence_ids
        )
        rendered_text = f"{material_text} {' '.join(source_labels)}".strip()
        verified_sentences.append(
            AnswerSentence(
                sentence_id=sentence.sentence_id,
                text=rendered_text,
                claim_ids=[claim.claim_id],
                evidence_ids=list(resolution.supporting_evidence_ids),
                requirement_ids=list(resolution.satisfied_requirement_ids),
                span_ids=list(resolution.supporting_span_ids),
                citation_decision=CitationDecision.required,
            )
        )
        verified_ids.append(sentence.sentence_id)
        covered_requirements.update(resolution.satisfied_requirement_ids)

    uncovered_mandatory = tuple(
        item for item in policy.mandatory_requirement_ids if item not in covered_requirements
    )
    uncovered_optional = tuple(
        item for item in policy.optional_requirement_ids if item not in covered_requirements
    )
    if verified_sentences and not uncovered_mandatory:
        outcome = PostDraftAnswerOutcome.complete
    elif (
        verified_sentences
        and policy.allow_partial
        and (
            not policy.mandatory_requirement_ids
            or bool(set(policy.mandatory_requirement_ids) & covered_requirements)
        )
    ):
        outcome = PostDraftAnswerOutcome.partial
    else:
        outcome = PostDraftAnswerOutcome.abstain
    released_sentences = (
        tuple(verified_sentences) if outcome != PostDraftAnswerOutcome.abstain else ()
    )
    released_ids = tuple(item.sentence_id for item in released_sentences)
    deleted_ids = tuple(item for item in sentence_ids if item not in released_ids)
    policy_digest = canonical_digest(policy.model_dump(mode="json"))
    decision_payload = {
        "original_binding_id": binding.binding_id,
        "original_binding_digest": canonical_digest(binding.model_dump(mode="json")),
        "extraction_digest": extraction.extraction_digest,
        "resolution_report_digest": resolution_report.report_digest,
        "policy_digest": policy_digest,
        "outcome": outcome.value,
        "verified_sentence_ids": verified_ids,
        "unsupported_sentence_ids": unsupported_ids,
        "released_sentence_ids": list(released_ids),
        "deleted_sentence_ids": list(deleted_ids),
        "covered_requirement_ids": sorted(covered_requirements),
        "uncovered_mandatory_requirement_ids": list(uncovered_mandatory),
        "uncovered_optional_requirement_ids": list(uncovered_optional),
    }
    decision = PostDraftPruningDecision(
        original_binding_id=binding.binding_id,
        original_binding_digest=canonical_digest(binding.model_dump(mode="json")),
        extraction_digest=extraction.extraction_digest,
        resolution_report_digest=resolution_report.report_digest,
        policy_digest=policy_digest,
        outcome=outcome,
        verified_sentence_ids=tuple(verified_ids),
        unsupported_sentence_ids=tuple(unsupported_ids),
        released_sentence_ids=released_ids,
        deleted_sentence_ids=deleted_ids,
        covered_requirement_ids=tuple(sorted(covered_requirements)),
        uncovered_mandatory_requirement_ids=uncovered_mandatory,
        uncovered_optional_requirement_ids=uncovered_optional,
        decision_digest=canonical_digest(decision_payload),
    )
    pruned_binding: AnswerBinding | None = None
    if released_sentences:
        binding_payload = {
            "pruner": "post-draft-sentence-pruner.v1",
            "decision_digest": decision.decision_digest,
            "sentences": [item.model_dump(mode="json") for item in released_sentences],
        }
        pruned_binding = AnswerBinding(
            binding_id=(
                "post-draft-binding:"
                + canonical_digest(binding_payload).removeprefix("sha256:")[:32]
            ),
            answer_text="\n\n".join(item.text for item in released_sentences),
            sentences=list(released_sentences),
            available_claim_ids=[
                claim_by_sentence[item.sentence_id].claim_id for item in released_sentences
            ],
            available_evidence_ids=list(expected_evidence_ids),
            answer_plan_id=binding.answer_plan_id,
            context_bundle_id=binding.context_bundle_id,
        )
    artifact_payload = {
        "decision": decision.model_dump(mode="json"),
        "binding": (
            pruned_binding.model_dump(mode="json") if pruned_binding is not None else None
        ),
    }
    return PostDraftPrunedAnswer(
        decision=decision,
        binding=pruned_binding,
        artifact_digest=canonical_digest(artifact_payload),
    )


def _closed_claim_digest(claim: ClosedDraftAtomicClaim) -> str:
    return canonical_digest(
        {
            "closer": POST_DRAFT_CLAIM_CLOSER_VERSION,
            "answer_binding_id": claim.answer_binding_id,
            "sentence_id": claim.sentence_id,
            "text": claim.text,
            "start_character": claim.start_character,
            "end_character": claim.end_character,
            "requirement_ids": list(claim.requirement_ids),
        }
    )


def _extraction_digest(extraction: DraftClaimExtraction) -> str:
    return canonical_digest(
        {
            "schema": extraction.schema_version,
            "answer_binding_id": extraction.answer_binding_id,
            "answer_text_digest": extraction.answer_text_digest,
            "claims": [item.model_dump(mode="json") for item in extraction.claims],
        }
    )


def _closed_source_assessment_digest(
    assessment: ClosedSourceLocalDraftClaimAssessment,
) -> str:
    return canonical_digest(
        {
            "proposal": assessment.proposal.model_dump(mode="json"),
            "referenced_spans": [
                item.model_dump(mode="json") for item in assessment.referenced_spans
            ],
        }
    )


def _closed_source_local_draft_batch_digest(
    batch: ClosedSourceLocalDraftClaimAssessmentBatch,
) -> str:
    return canonical_digest(batch.model_dump(mode="json", exclude={"closure_digest"}))


def _draft_claim_resolution_digest(resolution: ClosedDraftClaimResolution) -> str:
    payload = resolution.model_dump(mode="json", exclude={"resolution_digest"})
    return canonical_digest(payload)


def _post_draft_resolution_report_digest(report: PostDraftClaimResolutionReport) -> str:
    return canonical_digest(
        {
            "schema": report.schema_version,
            "extraction_digest": report.extraction_digest,
            "expected_evidence_ids": list(report.expected_evidence_ids),
            "resolutions": [item.model_dump(mode="json") for item in report.resolutions],
        }
    )


def material_claim_text(
    text: str,
    *,
    citation_labels: Sequence[str],
) -> str:
    """Remove only exact known trailing citation labels from a sentence."""

    available_labels = tuple(sorted(citation_labels, key=len, reverse=True))
    for label in available_labels:
        validate_citation_label(label)
    if len(available_labels) != len(set(available_labels)):
        raise ValueError("post-draft citation labels must identify sources uniquely")
    remaining = text.rstrip()
    changed = True
    while changed:
        changed = False
        for label in available_labels:
            if remaining.endswith(label):
                remaining = remaining[: -len(label)].rstrip()
                changed = True
                break
    if not remaining:
        raise ValueError("post-draft sentence contains no material text")
    if any(label in remaining for label in available_labels):
        raise ValueError("known citation labels may appear only after material text")
    if "[" in remaining or "]" in remaining:
        raise ValueError("unregistered square-bracket markup cannot enter material claim text")
    return remaining


def validate_citation_label(label: str) -> None:
    """Require one bounded, single-line square-bracket citation token."""

    if (
        not label
        or label != label.strip()
        or len(label) > 500
        or not label.startswith("[")
        or not label.endswith("]")
        or not label[1:-1].strip()
        or "[" in label[1:-1]
        or "]" in label[1:-1]
        or any(ord(character) < 32 or ord(character) == 127 for character in label)
    ):
        raise ValueError("post-draft citation label must be one safe bracketed token")


def _post_draft_pruning_decision_digest(decision: PostDraftPruningDecision) -> str:
    return canonical_digest(decision.model_dump(mode="json", exclude={"decision_digest"}))


def _post_draft_pruned_answer_digest(artifact: PostDraftPrunedAnswer) -> str:
    return canonical_digest(artifact.model_dump(mode="json", exclude={"artifact_digest"}))


__all__ = [
    "POST_DRAFT_CLAIM_CLOSER_VERSION",
    "POST_DRAFT_MAX_BATCH_CLAIMS",
    "POST_DRAFT_MAX_CLAIMS",
    "SOURCE_LOCAL_DRAFT_ASSESSMENT_BATCH_VERSION",
    "SOURCE_LOCAL_DRAFT_ASSESSMENT_VERSION",
    "ClosedDraftAtomicClaim",
    "ClosedDraftClaimResolution",
    "ClosedSourceLocalDraftClaimAssessment",
    "ClosedSourceLocalDraftClaimAssessmentBatch",
    "DraftAssessmentReasonCode",
    "DraftAtomicClaimProposal",
    "DraftClaimExtraction",
    "DraftClaimResolutionStatus",
    "DraftClaimVerdict",
    "DraftEntityAlignment",
    "DraftMaterialCoverage",
    "DraftRelationAlignment",
    "PostDraftAnswerOutcome",
    "PostDraftClaimResolutionReport",
    "PostDraftPrunedAnswer",
    "PostDraftPruningDecision",
    "PostDraftSurvivalPolicy",
    "SourceLocalDraftClaimAssessmentBatchProposal",
    "SourceLocalDraftClaimAssessmentProposal",
    "close_draft_claim_proposals",
    "close_source_local_draft_assessment",
    "close_source_local_draft_assessment_batch",
    "draft_requirements_digest",
    "extract_binding_sentence_claims",
    "material_claim_text",
    "prune_post_draft_answer",
    "reduce_source_local_draft_assessments",
    "source_local_draft_batch_binding_digest",
    "source_span_registry_digest",
    "validate_citation_label",
]
