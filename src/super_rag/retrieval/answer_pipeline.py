"""Typed answer planning, context compilation, audit, and disclosure controls."""

from __future__ import annotations

import hashlib
import re
import threading
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.answer_surface import (
    has_terminal_answer_surface,
    is_obvious_non_answer_surface,
)
from super_rag.retrieval.claim_verification import ClaimEvidence
from super_rag.retrieval.contracts import (
    AnswerAuditReport,
    AnswerBinding,
    AnswerPlan,
    AnswerPlanItem,
    AnswerPlanItemKind,
    AnswerSentence,
    AtomicClaim,
    AuditFinding,
    AuditSeverity,
    CitationDecision,
    ClaimGraphEdgeType,
    ClaimSupportStatus,
    ClaimType,
    ContextBundle,
    ContextBundleItem,
    ContextItemRole,
    QuestionRequirementPlan,
    RelationSupport,
    RequirementGrounding,
    RequirementResolution,
    VerifiedClaimGraph,
    canonical_digest,
    text_digest,
)
from super_rag.retrieval.post_draft_verification import POST_DRAFT_MAX_CLAIMS
from super_rag.retrieval.representations import RepresentationArtifact
from super_rag.retrieval.requirement_planning import build_requirement_answer_plan
from super_rag.retrieval.semantic_control import SemanticGroundingControl

ANSWER_PLANNER_VERSION = "answer-plan.v1"
CONTEXT_COMPILER_VERSION = "context-compiler.v1"
EXTRACTIVE_ANSWER_WRITER_VERSION = "extractive-answer-writer.v1"
ANSWER_AUDITOR_VERSION = "answer-audit.v1"
GROUNDED_COMPOSER_VERSION = "grounded-extractive-composer.v1"
DISCLOSURE_POLICY_VERSION = "disclosure-policy.v1"
PROVISIONAL_POST_DRAFT_PLANNER_VERSION: Literal["provisional-post-draft-plan.v2"] = (
    "provisional-post-draft-plan.v2"
)


class CompilationOperation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    operation_id: str = Field(min_length=1, max_length=300)
    operation: str = Field(min_length=1, max_length=200)
    output_start_byte: int = Field(ge=0)
    output_end_byte: int = Field(ge=0)
    claim_ids: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()
    retrieval_context_ids: tuple[str, ...] = ()
    compiler_material: bool = False

    @model_validator(mode="after")
    def _span_is_ordered(self) -> CompilationOperation:
        if self.output_end_byte < self.output_start_byte:
            raise ValueError("compiled context spans cannot run backwards")
        if not self.compiler_material and not (
            self.claim_ids or self.evidence_ids or self.retrieval_context_ids
        ):
            raise ValueError("source context spans require claim or evidence lineage")
        return self


class CompiledContext(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    bundle: ContextBundle
    rendered_context: str = Field(min_length=1, max_length=2_000_000)
    operations: tuple[CompilationOperation, ...]
    compiler_version: str = Field(min_length=1, max_length=200)
    context_budget_chars: int = Field(ge=1)

    @model_validator(mode="after")
    def _compiled_context_fits_budget(self) -> CompiledContext:
        if len(self.rendered_context) > self.context_budget_chars:
            raise ValueError("compiled context exceeds its reader budget")
        encoded = self.rendered_context.encode("utf-8")
        for operation in self.operations:
            if operation.output_end_byte > len(encoded):
                raise ValueError("compilation operation extends beyond rendered context")
        return self


class SemanticAnswerReview(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    binding_id: str = Field(min_length=1, max_length=300)
    passed: bool
    finding_codes: tuple[str, ...]
    reviewer_version: str = Field(min_length=1, max_length=200)


class RequirementClaimGroup(BaseModel):
    """One closed, ordered view of the verified material for a requirement."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    requirement_id: str = Field(min_length=1, max_length=300)
    order: int = Field(ge=1)
    resolution: RequirementResolution
    claim_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    supporting_span_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=500)
    contradicting_span_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=500)
    absent_span_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=500)
    evidence_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=500)
    document_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=500)
    qualifiers: tuple[str, ...] = Field(default_factory=tuple, max_length=100)


class SemanticReviewAction(StrEnum):
    accept = "accept"
    recompose_same_claims = "recompose_same_claims"
    retrieve_named_gap = "retrieve_named_gap"
    clarify_scope = "clarify_scope"
    publish_partial = "publish_partial"
    insufficient_evidence = "insufficient_evidence"
    reject_invalid = "reject_invalid"


class SemanticReviewFinding(StrEnum):
    directness = "directness"
    material_requirement_omitted = "material_requirement_omitted"
    ambiguity_mishandled = "ambiguity_mishandled"
    incoherent_ordering = "incoherent_ordering"
    fragmentary_wording = "fragmentary_wording"
    redundant_claim = "redundant_claim"
    unsupported_generalization = "unsupported_generalization"
    qualifier_loss = "qualifier_loss"
    contradiction_hidden = "contradiction_hidden"
    citation_mismatch = "citation_mismatch"
    excessive_detail = "excessive_detail"


class BoundSemanticQualityReview(BaseModel):
    """Closed usefulness review that cannot introduce facts, sources, or queries."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    query_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    requirement_plan_id: str = Field(min_length=1, max_length=300)
    claim_graph_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    answer_binding_id: str = Field(min_length=1, max_length=300)
    profile_id: str = Field(min_length=1, max_length=300)
    review_round: int = Field(ge=1, le=2)
    action: SemanticReviewAction
    findings: tuple[SemanticReviewFinding, ...] = ()
    named_gap_requirement_id: str | None = Field(default=None, max_length=300)

    @model_validator(mode="after")
    def _action_is_closed(self) -> BoundSemanticQualityReview:
        if self.action == SemanticReviewAction.retrieve_named_gap:
            if self.named_gap_requirement_id is None:
                raise ValueError("named-gap retrieval requires an existing requirement ID")
        elif self.named_gap_requirement_id is not None:
            raise ValueError("only named-gap retrieval may identify a gap requirement")
        if self.action == SemanticReviewAction.accept and self.findings:
            raise ValueError("an accepted answer cannot retain quality findings")
        return self


class AnswerQualityLoopBudget(BaseModel):
    """Non-resetting limits shared by retrieval, composition, and review."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    composer_attempts: int = Field(default=0, ge=0, le=2)
    answer_revisions: int = Field(default=0, ge=0, le=1)
    retrieval_rounds: int = Field(default=1, ge=1, le=2)
    usefulness_reviews: int = Field(default=0, ge=0, le=2)


class SemanticAnswerReviewer(Protocol):
    def review(
        self,
        *,
        user_query: str,
        requirement_grounding: RequirementGrounding | None,
        answer_plan: AnswerPlan,
        graph: VerifiedClaimGraph,
        context: CompiledContext,
        binding: AnswerBinding,
    ) -> SemanticAnswerReview: ...


class SemanticRequirementGrounder(Protocol):
    """Produce query-bound requirement and source-span proposals at a semantic boundary."""

    def ground(
        self,
        *,
        user_query: str,
        graph: VerifiedClaimGraph,
        evidence: tuple[ClaimEvidence, ...],
        control: SemanticGroundingControl,
    ) -> RequirementGrounding: ...


class PreplannedSemanticRequirementGrounder(Protocol):
    """Ground evidence against an already compiled query-only requirement plan."""

    def ground_with_plan(
        self,
        *,
        user_query: str,
        requirement_plan: QuestionRequirementPlan,
        graph: VerifiedClaimGraph,
        evidence: tuple[ClaimEvidence, ...],
        control: SemanticGroundingControl,
    ) -> RequirementGrounding: ...


class ReaderVariant(StrEnum):
    """Matched reader stages used by production and fixed-evidence evaluation."""

    legacy = "legacy"
    requirement_plan = "requirement-plan"
    claim_plan = "claim-plan"
    verify_once = "verify-once"


class IncompleteRequirementGroundingError(ValueError):
    """Raised when a material requested item is not safely supported."""


class BoundedAnswerRepairer(Protocol):
    def repair(
        self,
        *,
        answer_plan: AnswerPlan,
        graph: VerifiedClaimGraph,
        evidence: tuple[ClaimEvidence, ...],
        context: CompiledContext,
        binding: AnswerBinding,
        audit: AnswerAuditReport,
    ) -> AnswerBinding: ...


class DisclosureStatus(StrEnum):
    approved = "approved"
    blocked = "blocked"


class DisclosurePolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    policy_version: str = DISCLOSURE_POLICY_VERSION
    max_answer_chars: int = Field(default=50_000, ge=1)
    max_session_exposed_chars: int = Field(default=200_000, ge=1)
    max_session_requests: int = Field(default=100, ge=1)
    extraction_similarity_floor: float = Field(default=0.85, ge=0, le=1)
    max_high_similarity_requests: int = Field(default=10, ge=1)
    canary_tokens: tuple[str, ...] = ()


class DisclosureDecisionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    decision_id: str = Field(min_length=1, max_length=300)
    status: DisclosureStatus
    policy_version: str = Field(min_length=1, max_length=200)
    subject_key_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    tenant_scope_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    request_count: int = Field(ge=1)
    cumulative_exposed_chars: int = Field(ge=0)
    high_similarity_request_count: int = Field(ge=0)
    reasons: tuple[str, ...]


class FinalAnswerArtifacts(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    answer_plan: AnswerPlan
    context: CompiledContext
    binding: AnswerBinding
    audit: AnswerAuditReport
    disclosure: DisclosureDecisionRecord
    requirement_grounding: RequirementGrounding | None = None
    requirement_claim_groups: tuple[RequirementClaimGroup, ...] = ()
    quality_loop_budget: AnswerQualityLoopBudget = Field(default_factory=AnswerQualityLoopBudget)
    quality_reviews: tuple[BoundSemanticQualityReview, ...] = ()
    repair_attempted: bool = False
    writer_version: str = EXTRACTIVE_ANSWER_WRITER_VERSION

    @property
    def releasable(self) -> bool:
        return self.audit.passed and self.disclosure.status == DisclosureStatus.approved


class ProvisionalPostDraftArtifacts(BaseModel):
    """Internal high-recall draft that has no disclosure or wiki-admission type."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    query_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    answer_plan: AnswerPlan
    context: CompiledContext
    binding: AnswerBinding
    audit: AnswerAuditReport
    requirement_grounding: RequirementGrounding
    max_draft_claims: int = Field(ge=1, le=POST_DRAFT_MAX_CLAIMS)
    artifact_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    planner_version: Literal["provisional-post-draft-plan.v2"] = (
        PROVISIONAL_POST_DRAFT_PLANNER_VERSION
    )

    @model_validator(mode="after")
    def _provisional_artifacts_are_closed(self) -> ProvisionalPostDraftArtifacts:
        if self.requirement_grounding.requirement_plan.query_digest != self.query_digest:
            raise ValueError("provisional draft is bound to another query")
        if self.binding.answer_plan_id != self.answer_plan.plan_id:
            raise ValueError("provisional binding references another answer plan")
        if self.binding.context_bundle_id != self.context.bundle.bundle_id:
            raise ValueError("provisional binding references another context")
        if self.audit.answer_binding_id != self.binding.binding_id or not self.audit.passed:
            raise ValueError("provisional draft requires a passing structural audit")
        if (
            len(self.binding.sentences) > self.max_draft_claims
            or len(self.answer_plan.items) != len(self.binding.sentences)
            or any(len(item.claim_ids) != 1 for item in self.answer_plan.items)
            or any(len(item.claim_ids) != 1 for item in self.binding.sentences)
        ):
            raise ValueError("provisional draft claim budget or one-claim structure differs")
        if self.artifact_digest != _provisional_post_draft_digest(self):
            raise ValueError("provisional post-draft artifact digest differs")
        return self


@dataclass
class _SessionCounters:
    request_count: int = 0
    exposed_chars: int = 0
    high_similarity_count: int = 0
    prior_term_digests: tuple[frozenset[str], ...] = ()


class DisclosureTracker:
    """Thread-safe bounded counters that do not retain raw queries."""

    def __init__(self, *, max_sessions: int = 10_000) -> None:
        if max_sessions < 1:
            raise ValueError("disclosure tracker requires a positive session bound")
        self.max_sessions = max_sessions
        self._lock = threading.Lock()
        self._sessions: dict[tuple[str, str], _SessionCounters] = {}

    def evaluate(
        self,
        *,
        subject_key: str,
        tenant_scope: str,
        query: str,
        answer_text: str,
        policy: DisclosurePolicy,
    ) -> DisclosureDecisionRecord:
        subject_digest = _secret_digest(subject_key)
        tenant_digest = _secret_digest(tenant_scope)
        key = (subject_digest, tenant_digest)
        term_digests = _term_digests(query)
        with self._lock:
            if key not in self._sessions and len(self._sessions) >= self.max_sessions:
                raise RuntimeError("disclosure tracker session capacity is exhausted")
            prior = self._sessions.setdefault(key, _SessionCounters())
            high_similarity = any(
                _jaccard(term_digests, prior_terms) >= policy.extraction_similarity_floor
                for prior_terms in prior.prior_term_digests
            )
            request_count = prior.request_count + 1
            cumulative = prior.exposed_chars + len(answer_text)
            high_similarity_count = prior.high_similarity_count + int(high_similarity)
            reasons: list[str] = []
            if len(answer_text) > policy.max_answer_chars:
                reasons.append("answer_length_limit_exceeded")
            if cumulative > policy.max_session_exposed_chars:
                reasons.append("cumulative_source_exposure_limit_exceeded")
            if request_count > policy.max_session_requests:
                reasons.append("session_request_limit_exceeded")
            if high_similarity_count > policy.max_high_similarity_requests:
                reasons.append("extraction_like_query_pattern")
            answer_folded = answer_text.casefold()
            if any(token.casefold() in answer_folded for token in policy.canary_tokens):
                reasons.append("canary_token_detected")
            status = DisclosureStatus.blocked if reasons else DisclosureStatus.approved
            history = (*prior.prior_term_digests, term_digests)[-policy.max_session_requests :]
            self._sessions[key] = _SessionCounters(
                request_count=request_count,
                exposed_chars=cumulative
                if status == DisclosureStatus.approved
                else prior.exposed_chars,
                high_similarity_count=high_similarity_count,
                prior_term_digests=history,
            )
        identity = canonical_digest(
            {
                "subject": subject_digest,
                "tenant": tenant_digest,
                "request_count": request_count,
                "policy": policy.policy_version,
                "status": status.value,
                "reasons": reasons,
            }
        ).removeprefix("sha256:")[:32]
        return DisclosureDecisionRecord(
            decision_id=f"disclosure:{identity}",
            status=status,
            policy_version=policy.policy_version,
            subject_key_digest=subject_digest,
            tenant_scope_digest=tenant_digest,
            request_count=request_count,
            cumulative_exposed_chars=cumulative,
            high_similarity_request_count=high_similarity_count,
            reasons=tuple(reasons),
        )

    def reset(self, *, subject_key: str, tenant_scope: str) -> bool:
        with self._lock:
            return (
                self._sessions.pop(
                    (_secret_digest(subject_key), _secret_digest(tenant_scope)), None
                )
                is not None
            )


def build_answer_plan(graph: VerifiedClaimGraph) -> AnswerPlan:
    accepted = set(graph.verified_claim_ids)
    claims = {claim.claim_id: claim for claim in graph.claims}
    ordered_claims = [claim for claim in graph.claims if claim.claim_id in accepted]
    items: list[AnswerPlanItem] = []
    for position, claim in enumerate(ordered_claims, start=1):
        kind = (
            AnswerPlanItemKind.limitation
            if claim.claim_type == ClaimType.limitation
            else AnswerPlanItemKind.comparison
            if claim.claim_type == ClaimType.comparison
            else AnswerPlanItemKind.statement
        )
        items.append(
            AnswerPlanItem(
                item_id=f"answer-item:{claim.claim_id}",
                kind=kind,
                claim_ids=[claim.claim_id],
                order=position,
                required=True,
            )
        )
    conflict_ids = sorted(
        {
            claim_id
            for edge in graph.edges
            if edge.edge_type == ClaimGraphEdgeType.contradiction
            for claim_id in (edge.source_claim_id, edge.target_claim_id)
        }
        | {
            decision.claim_id
            for decision in graph.support_decisions
            if decision.status == ClaimSupportStatus.contradicted
        }
    )
    limitations = [
        claim.claim_id for claim in ordered_claims if claim.claim_type == ClaimType.limitation
    ]
    prohibited = sorted(
        {statement for claim in claims.values() for statement in claim.prohibited_generalisations}
    )
    identity = canonical_digest(
        {
            "planner": ANSWER_PLANNER_VERSION,
            "verified_claim_ids": sorted(accepted),
            "conflict_claim_ids": conflict_ids,
            "limitations": limitations,
            "prohibited": prohibited,
        }
    ).removeprefix("sha256:")[:32]
    return AnswerPlan(
        plan_id=f"answer-plan:{identity}",
        items=items,
        available_claim_ids=[claim.claim_id for claim in graph.claims],
        conflict_claim_ids=conflict_ids,
        limitation_claim_ids=limitations,
        prohibited_statements=prohibited,
    )


def build_requirement_only_answer_plan(
    *,
    graph: VerifiedClaimGraph,
    grounding: RequirementGrounding,
    evidence: tuple[ClaimEvidence, ...],
) -> AnswerPlan:
    """Select claims through requirement-bound evidence without claim allocation."""

    accepted = set(graph.verified_claim_ids)
    claims = {claim.claim_id: claim for claim in graph.claims}
    requirements = {
        requirement.requirement_id: requirement
        for requirement in grounding.requirement_plan.requirements
    }
    spans = {span.span_id: span for span in grounding.spans}
    evidence_by_id = {item.source_leaf.evidence_id: item for item in evidence}
    items: list[AnswerPlanItem] = []
    for claim in graph.claims:
        if claim.claim_id not in accepted:
            continue
        if not _claim_has_complete_answer_surface(
            claim,
            evidence_by_id=evidence_by_id,
        ):
            continue
        requirement_ids = sorted(
            {
                requirement_id
                for span in spans.values()
                if span.relation_support == RelationSupport.supports
                and span.evidence_id in claim.source_evidence_ids
                and span.evidence_id in evidence_by_id
                and _normalized_material_text(claim.text)
                in _normalized_material_text(
                    evidence_by_id[span.evidence_id].source_text[
                        span.start_character : span.end_character
                    ]
                )
                for requirement_id in span.requirement_ids
            },
            key=lambda requirement_id: requirements[requirement_id].slot,
        )
        if not requirement_ids:
            continue
        decisions = {
            requirements[requirement_id].citation_decision for requirement_id in requirement_ids
        }
        if CitationDecision.unresolved in decisions:
            raise ValueError("unresolved citation requirements cannot enter synthesis")
        citation_decision = (
            CitationDecision.required
            if CitationDecision.required in decisions
            else CitationDecision.not_required
        )
        kind = (
            AnswerPlanItemKind.limitation
            if claim.claim_type == ClaimType.limitation
            else AnswerPlanItemKind.comparison
            if claim.claim_type == ClaimType.comparison
            else AnswerPlanItemKind.statement
        )
        items.append(
            AnswerPlanItem(
                item_id=f"answer-item:{claim.claim_id}",
                kind=kind,
                claim_ids=[claim.claim_id],
                requirement_ids=requirement_ids,
                citation_decision=citation_decision,
                order=len(items) + 1,
                required=any(
                    requirements[requirement_id].material for requirement_id in requirement_ids
                ),
            )
        )
        if len(items) > grounding.requirement_plan.max_material_claims:
            raise ValueError("requirement-only plan exceeds the material-claim budget")
    items = _remove_exact_duplicate_and_contained_claim_items(items, claims=claims)
    identity = canonical_digest(
        {
            "planner": "requirement-only-answer-plan.v1",
            "requirement_plan": grounding.requirement_plan.plan_id,
            "items": [item.model_dump(mode="json") for item in items],
        }
    ).removeprefix("sha256:")[:32]
    selected_claim_ids = [claim_id for item in items for claim_id in item.claim_ids]
    legacy_plan = build_answer_plan(graph)
    return AnswerPlan(
        plan_id=f"answer-plan:{identity}",
        items=items,
        available_claim_ids=list(graph.verified_claim_ids),
        available_evidence_ids=list(graph.available_source_evidence_ids),
        available_requirement_ids=list(requirements),
        conflict_claim_ids=[
            claim_id
            for claim_id in legacy_plan.conflict_claim_ids
            if claim_id in selected_claim_ids
        ],
        limitation_claim_ids=[
            claim_id
            for claim_id in legacy_plan.limitation_claim_ids
            if claim_id in selected_claim_ids
        ],
        prohibited_statements=sorted(
            {
                statement
                for claim_id in selected_claim_ids
                for statement in claims[claim_id].prohibited_generalisations
            }
        ),
    )


def _remove_exact_duplicate_and_contained_claim_items(
    items: list[AnswerPlanItem],
    *,
    claims: dict[str, AtomicClaim],
) -> list[AnswerPlanItem]:
    """Drop only material surfaces wholly represented by a stronger selected claim."""

    materials = [_normalized_material_text(claims[item.claim_ids[0]].text) for item in items]
    dominant_indices: list[int] = []
    for index, item in enumerate(items):
        candidates: list[int] = []
        for other_index, other in enumerate(items):
            if other_index == index:
                continue
            same_answer_role = (
                item.kind == other.kind and item.citation_decision == other.citation_decision
            )
            if not same_answer_role or materials[index] not in materials[other_index]:
                continue
            if len(materials[index]) < len(materials[other_index]) or (
                materials[index] == materials[other_index] and other_index < index
            ):
                candidates.append(other_index)
        dominant_indices.append(
            min(candidates, key=lambda value: (-len(materials[value]), value))
            if candidates
            else index
        )

    retained_original_indices = [
        index for index, dominant in enumerate(dominant_indices) if index == dominant
    ]
    retained = [
        items[index].model_copy(update={"order": order})
        for order, index in enumerate(retained_original_indices, start=1)
    ]
    retained_position = {
        original_index: position
        for position, original_index in enumerate(retained_original_indices)
    }
    for index, dominant in enumerate(dominant_indices):
        if index == dominant:
            continue
        position = retained_position[dominant]
        prior = retained[position]
        item = items[index]
        retained[position] = prior.model_copy(
            update={
                "requirement_ids": list(
                    dict.fromkeys((*prior.requirement_ids, *item.requirement_ids))
                ),
                "required": prior.required or item.required,
            }
        )
    return retained


def _claim_has_complete_answer_surface(
    claim: AtomicClaim,
    *,
    evidence_by_id: dict[str, ClaimEvidence],
) -> bool:
    material = claim.text.rstrip()
    if is_obvious_non_answer_surface(material):
        return False
    if has_terminal_answer_surface(material):
        return True
    if any(
        evidence_id in evidence_by_id
        and evidence_by_id[evidence_id]
        .source_leaf.citation_label.rstrip()
        .endswith(("table cell]", "formula]"))
        for evidence_id in claim.source_evidence_ids
    ):
        return True
    return False


def compile_context(
    *,
    plan: AnswerPlan,
    graph: VerifiedClaimGraph,
    evidence: tuple[ClaimEvidence, ...],
    reader_profile_id: str,
    context_budget_chars: int,
    retrieval_context: tuple[RepresentationArtifact, ...] = (),
) -> CompiledContext:
    claims = {claim.claim_id: claim for claim in graph.claims}
    evidence_by_id = {item.source_leaf.evidence_id: item for item in evidence}
    required_evidence_ids = list(
        dict.fromkeys(
            evidence_id
            for item in sorted(plan.items, key=lambda value: value.order)
            if item.required
            for claim_id in item.claim_ids
            for evidence_id in (item.evidence_ids or claims[claim_id].source_evidence_ids)
        )
    )
    missing = sorted(set(required_evidence_ids) - set(evidence_by_id))
    if missing:
        raise ValueError(f"answer context lacks required evidence: {missing}")
    blocks: list[tuple[str, tuple[str, ...], str]] = []
    for evidence_id in required_evidence_ids:
        claim_ids = tuple(
            claim_id
            for item in sorted(plan.items, key=lambda value: value.order)
            if item.required
            for claim_id in item.claim_ids
            if evidence_id in (item.evidence_ids or claims[claim_id].source_evidence_ids)
        )
        item = evidence_by_id[evidence_id]
        block = f"{item.source_leaf.citation_label}\n{item.source_text}"
        blocks.append((evidence_id, claim_ids, block))
    rendered_parts: list[str] = []
    operations: list[CompilationOperation] = []
    bundle_items: list[ContextBundleItem] = []
    byte_position = 0
    for position, (evidence_id, claim_ids, block) in enumerate(blocks, start=1):
        separator = "\n\n" if rendered_parts else ""
        prospective = "".join(rendered_parts) + separator + block
        if len(prospective) > context_budget_chars:
            raise ValueError("mandatory answer context does not fit the reader profile budget")
        if separator:
            separator_bytes = separator.encode("utf-8")
            operations.append(
                CompilationOperation(
                    operation_id=f"compiler-separator:{position}",
                    operation="insert_separator",
                    output_start_byte=byte_position,
                    output_end_byte=byte_position + len(separator_bytes),
                    compiler_material=True,
                )
            )
            rendered_parts.append(separator)
            byte_position += len(separator_bytes)
        block_bytes = block.encode("utf-8")
        operations.append(
            CompilationOperation(
                operation_id=f"compiler-source:{position}",
                operation="include_mandatory_source",
                output_start_byte=byte_position,
                output_end_byte=byte_position + len(block_bytes),
                claim_ids=claim_ids,
                evidence_ids=(evidence_id,),
            )
        )
        rendered_parts.append(block)
        byte_position += len(block_bytes)
        bundle_items.append(
            ContextBundleItem(
                item_id=f"context-item:{evidence_id}",
                role=(
                    ContextItemRole.conflicting_evidence
                    if any(claim_id in plan.conflict_claim_ids for claim_id in claim_ids)
                    else ContextItemRole.source_evidence
                ),
                reference_ids=[evidence_id, *claim_ids],
                content_digest=text_digest(block),
                order=position,
                mandatory=True,
            )
        )
    available_evidence_leaf_ids = {item.source_leaf.leaf_id for item in evidence_by_id.values()}
    available_evidence_element_ids = {
        element_id
        for item in evidence_by_id.values()
        for element_id in item.source_leaf.element_ids
    }
    seen_context_ids: set[str] = set()
    for context_artifact in retrieval_context:
        context_id = context_artifact.reference.representation_id
        if context_id in seen_context_ids:
            continue
        seen_context_ids.add(context_id)
        text = context_artifact.retrieval_text
        if text is None:
            raise ValueError("retrieval context representation has no text")
        anchored_by_leaf = bool(
            set(context_artifact.reference.source_leaf_ids) & available_evidence_leaf_ids
        )
        anchored_by_mapped_element = bool(
            set(context_artifact.source_element_ids) & available_evidence_element_ids
        )
        if not anchored_by_leaf and not anchored_by_mapped_element:
            raise ValueError("retrieval context has no admitted exact-evidence anchor")
        separator = "\n\n" if rendered_parts else ""
        if len("".join(rendered_parts)) + len(separator) + len(text) > context_budget_chars:
            continue
        position = len(bundle_items) + 1
        if separator:
            separator_bytes = separator.encode("utf-8")
            operations.append(
                CompilationOperation(
                    operation_id=f"compiler-retrieval-separator:{position}",
                    operation="insert_separator",
                    output_start_byte=byte_position,
                    output_end_byte=byte_position + len(separator_bytes),
                    compiler_material=True,
                )
            )
            rendered_parts.append(separator)
            byte_position += len(separator_bytes)
        text_bytes = text.encode("utf-8")
        operations.append(
            CompilationOperation(
                operation_id=f"compiler-retrieval-context:{position}",
                operation="include_non_evidential_retrieval_context",
                output_start_byte=byte_position,
                output_end_byte=byte_position + len(text_bytes),
                retrieval_context_ids=(context_id,),
            )
        )
        rendered_parts.append(text)
        byte_position += len(text_bytes)
        bundle_items.append(
            ContextBundleItem(
                item_id=f"context-item:{context_id}",
                role=ContextItemRole.retrieval_context,
                reference_ids=[context_id],
                content_digest=text_digest(text),
                order=position,
                mandatory=False,
            )
        )
    rendered = "".join(rendered_parts)
    bundle_identity = canonical_digest(
        {
            "compiler": CONTEXT_COMPILER_VERSION,
            "plan_id": plan.plan_id,
            "reader_profile_id": reader_profile_id,
            "rendered_digest": text_digest(rendered),
        }
    ).removeprefix("sha256:")[:32]
    bundle = ContextBundle(
        bundle_id=f"context-bundle:{bundle_identity}",
        reader_profile_id=reader_profile_id,
        items=bundle_items,
        available_reference_ids=[*evidence_by_id, *claims, *seen_context_ids],
    )
    return CompiledContext(
        bundle=bundle,
        rendered_context=rendered,
        operations=tuple(operations),
        compiler_version=CONTEXT_COMPILER_VERSION,
        context_budget_chars=context_budget_chars,
    )


_COMPOSER_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")
_COMPOSER_TERM = re.compile(r"[A-Za-z0-9][A-Za-z0-9'-]{2,}")
_COMPOSER_STOPWORDS = frozenset(
    {
        "and",
        "are",
        "can",
        "for",
        "from",
        "how",
        "into",
        "that",
        "the",
        "their",
        "this",
        "was",
        "what",
        "when",
        "where",
        "which",
        "with",
    }
)


def build_requirement_claim_groups(
    *,
    grounding: RequirementGrounding,
    graph: VerifiedClaimGraph,
    evidence: tuple[ClaimEvidence, ...],
) -> tuple[RequirementClaimGroup, ...]:
    """Derive a complete requirement view without making a new semantic judgement."""

    accepted = set(graph.verified_claim_ids)
    claims = {item.claim_id: item for item in graph.claims}
    requirement_bindings = {item.requirement_id: item for item in grounding.requirement_bindings}
    evidence_by_id = {item.source_leaf.evidence_id: item for item in evidence}
    claim_ids_by_requirement: dict[str, list[str]] = {}
    for claim_binding in grounding.claim_bindings:
        if claim_binding.claim_id not in accepted:
            continue
        for requirement_id in claim_binding.requirement_ids:
            claim_ids_by_requirement.setdefault(requirement_id, []).append(claim_binding.claim_id)

    groups: list[RequirementClaimGroup] = []
    for requirement in sorted(
        grounding.requirement_plan.requirements,
        key=lambda item: (item.slot, item.requirement_id),
    ):
        if not requirement.material:
            continue
        binding = requirement_bindings[requirement.requirement_id]
        claim_ids = tuple(
            dict.fromkeys(claim_ids_by_requirement.get(requirement.requirement_id, ()))
        )
        related_spans = tuple(
            item for item in grounding.spans if requirement.requirement_id in item.requirement_ids
        )
        evidence_ids = tuple(dict.fromkeys(item.evidence_id for item in related_spans))
        groups.append(
            RequirementClaimGroup(
                requirement_id=requirement.requirement_id,
                order=requirement.slot,
                resolution=binding.resolution,
                claim_ids=claim_ids,
                supporting_span_ids=tuple(binding.supporting_span_ids),
                contradicting_span_ids=tuple(binding.contradicting_span_ids),
                absent_span_ids=tuple(
                    item.span_id
                    for item in related_spans
                    if item.relation_support == RelationSupport.absent
                ),
                evidence_ids=evidence_ids,
                document_ids=tuple(
                    dict.fromkeys(
                        evidence_by_id[item].source_leaf.document_id
                        for item in evidence_ids
                        if item in evidence_by_id
                    )
                ),
                qualifiers=tuple(
                    dict.fromkeys(
                        value
                        for claim_id in claim_ids
                        for value in claims[claim_id].qualifiers.declared_values
                    )
                ),
            )
        )
    return tuple(groups)


def validate_bound_quality_review(
    *,
    review: BoundSemanticQualityReview,
    user_query: str,
    grounding: RequirementGrounding,
    graph: VerifiedClaimGraph,
    binding: AnswerBinding,
    profile_id: str,
) -> BoundSemanticQualityReview:
    """Reject stale, scope-widening, or action-incoherent quality reviews."""

    if review.query_digest != text_digest(user_query):
        raise ValueError("quality review is bound to another query")
    if review.requirement_plan_id != grounding.requirement_plan.plan_id:
        raise ValueError("quality review is bound to another requirement plan")
    if review.claim_graph_digest != canonical_digest(graph.model_dump(mode="json")):
        raise ValueError("quality review is bound to another claim graph")
    if review.answer_binding_id != binding.binding_id:
        raise ValueError("quality review is bound to another answer")
    if review.profile_id != profile_id:
        raise ValueError("quality review is bound to another integrated profile")
    if review.named_gap_requirement_id is not None:
        material = {
            item.requirement_id for item in grounding.requirement_plan.requirements if item.material
        }
        unresolved = set(grounding.unresolved_requirement_ids)
        if review.named_gap_requirement_id not in material & unresolved:
            raise ValueError("quality review named a gap that is not unresolved and material")
    return review


def deterministic_grounded_quality_review(
    *,
    user_query: str,
    grounding: RequirementGrounding,
    graph: VerifiedClaimGraph,
    binding: AnswerBinding,
    profile_id: str,
    review_round: int,
) -> BoundSemanticQualityReview:
    """Apply closed surface checks before any semantic reviewer is trusted."""

    findings: list[SemanticReviewFinding] = []
    normalized = [
        " ".join(re.sub(r"\s*\[[^\]\n]{1,500}\]\s*", " ", item.text).split()).casefold()
        for item in binding.sentences
    ]
    if any(len(item) < 25 or not item.endswith((".", "?", "!")) for item in normalized):
        findings.append(SemanticReviewFinding.fragmentary_wording)
    if len(set(normalized)) != len(normalized):
        findings.append(SemanticReviewFinding.redundant_claim)
    if any(len(item.text) > 2_000 for item in binding.sentences):
        findings.append(SemanticReviewFinding.excessive_detail)
    requirement_slots = {
        item.requirement_id: item.slot for item in grounding.requirement_plan.requirements
    }
    observed_slots = [
        min(requirement_slots[item] for item in sentence.requirement_ids)
        for sentence in binding.sentences
        if sentence.requirement_ids
    ]
    if observed_slots != sorted(observed_slots):
        findings.append(SemanticReviewFinding.incoherent_ordering)
    review = BoundSemanticQualityReview(
        query_digest=text_digest(user_query),
        requirement_plan_id=grounding.requirement_plan.plan_id,
        claim_graph_digest=canonical_digest(graph.model_dump(mode="json")),
        answer_binding_id=binding.binding_id,
        profile_id=profile_id,
        review_round=review_round,
        action=(
            SemanticReviewAction.recompose_same_claims if findings else SemanticReviewAction.accept
        ),
        findings=tuple(dict.fromkeys(findings)),
    )
    return validate_bound_quality_review(
        review=review,
        user_query=user_query,
        grounding=grounding,
        graph=graph,
        binding=binding,
        profile_id=profile_id,
    )


def _best_grounded_claim_surface(
    *,
    claim: AtomicClaim,
    requirement_text: str,
) -> str:
    """Choose one complete verbatim sentence, falling back to the whole claim."""

    source = " ".join(claim.text.split())
    candidates = tuple(
        item.strip()
        for item in _COMPOSER_SENTENCE_BOUNDARY.split(source)
        if len(item.strip()) >= 40 and item.strip().endswith((".", "?", "!"))
    )
    if len(candidates) <= 1:
        return source
    required_qualifiers = tuple(value.casefold() for value in claim.qualifiers.declared_values)
    terms = {
        item.casefold()
        for item in _COMPOSER_TERM.findall(requirement_text)
        if item.casefold() not in _COMPOSER_STOPWORDS
    }
    eligible = tuple(
        item
        for item in candidates
        if not required_qualifiers or all(value in item.casefold() for value in required_qualifiers)
    )
    if not eligible:
        return source
    scored = sorted(
        eligible,
        key=lambda item: (
            -len(terms & {part.casefold() for part in _COMPOSER_TERM.findall(item)}),
            len(item),
            source.find(item),
        ),
    )
    best = scored[0]
    if terms and not (terms & {part.casefold() for part in _COMPOSER_TERM.findall(best)}):
        return source
    return best


def write_grounded_answer(
    *,
    plan: AnswerPlan,
    graph: VerifiedClaimGraph,
    evidence: tuple[ClaimEvidence, ...],
    context: CompiledContext,
    grounding: RequirementGrounding,
) -> AnswerBinding:
    """Compose concise prose from verbatim approved claim surfaces only."""

    claims = {claim.claim_id: claim for claim in graph.claims}
    requirements = {item.requirement_id: item for item in grounding.requirement_plan.requirements}
    evidence_by_id = {item.source_leaf.evidence_id: item for item in evidence}
    sentences: list[AnswerSentence] = []
    for item in sorted(plan.items, key=lambda value: value.order):
        requirement_text = " ".join(
            " ".join(
                part
                for part in (
                    requirements[requirement_id].query_anchor,
                    requirements[requirement_id].requested_value,
                    requirements[requirement_id].relation or "",
                    requirements[requirement_id].comparison_axis or "",
                )
                if part
            )
            for requirement_id in item.requirement_ids
        )
        for claim_id in item.claim_ids:
            claim = claims[claim_id]
            bound_evidence_ids = item.evidence_ids or claim.source_evidence_ids
            if not set(bound_evidence_ids) <= set(claim.source_evidence_ids):
                raise ValueError("grounded composer introduced evidence outside the claim")
            surface = _best_grounded_claim_surface(
                claim=claim,
                requirement_text=requirement_text,
            )
            labels = (
                [
                    evidence_by_id[evidence_id].source_leaf.citation_label
                    for evidence_id in bound_evidence_ids
                ]
                if item.citation_decision == CitationDecision.required
                else []
            )
            text = f"{surface.rstrip()} {' '.join(labels)}".strip()
            sentences.append(
                AnswerSentence(
                    sentence_id=f"grounded-answer-sentence:{claim_id}",
                    text=text,
                    claim_ids=[claim_id],
                    evidence_ids=list(bound_evidence_ids),
                    requirement_ids=list(item.requirement_ids),
                    span_ids=list(item.span_ids),
                    citation_decision=item.citation_decision,
                )
            )
    answer_text = "\n\n".join(item.text for item in sentences)
    identity = canonical_digest(
        {
            "writer": GROUNDED_COMPOSER_VERSION,
            "plan_id": plan.plan_id,
            "context_bundle_id": context.bundle.bundle_id,
            "sentences": [item.model_dump(mode="json") for item in sentences],
        }
    ).removeprefix("sha256:")[:32]
    return AnswerBinding(
        binding_id=f"answer-binding:{identity}",
        answer_text=answer_text,
        sentences=sentences,
        available_claim_ids=list(graph.verified_claim_ids),
        available_evidence_ids=list(graph.available_source_evidence_ids),
        answer_plan_id=plan.plan_id,
        context_bundle_id=context.bundle.bundle_id,
    )


def write_extractive_answer(
    *,
    plan: AnswerPlan,
    graph: VerifiedClaimGraph,
    evidence: tuple[ClaimEvidence, ...],
    context: CompiledContext,
) -> AnswerBinding:
    claims = {claim.claim_id: claim for claim in graph.claims}
    evidence_by_id = {item.source_leaf.evidence_id: item for item in evidence}
    sentences: list[AnswerSentence] = []
    for item in sorted(plan.items, key=lambda value: value.order):
        if item.citation_decision == CitationDecision.unresolved:
            raise ValueError("unresolved citation decisions cannot enter answer writing")
        for claim_id in item.claim_ids:
            claim = claims[claim_id]
            bound_evidence_ids = item.evidence_ids or claim.source_evidence_ids
            if not set(bound_evidence_ids) <= set(claim.source_evidence_ids):
                raise ValueError("answer plan introduces evidence outside the verified claim")
            citation_labels = (
                [
                    evidence_by_id[evidence_id].source_leaf.citation_label
                    for evidence_id in bound_evidence_ids
                ]
                if item.citation_decision == CitationDecision.required
                else []
            )
            text = f"{claim.text.rstrip()} {' '.join(citation_labels)}".strip()
            sentences.append(
                AnswerSentence(
                    sentence_id=f"answer-sentence:{claim.claim_id}",
                    text=text,
                    claim_ids=[claim.claim_id],
                    evidence_ids=list(bound_evidence_ids),
                    requirement_ids=list(item.requirement_ids),
                    span_ids=list(item.span_ids),
                    citation_decision=item.citation_decision,
                )
            )
    answer_text = "\n\n".join(sentence.text for sentence in sentences)
    identity = canonical_digest(
        {
            "writer": EXTRACTIVE_ANSWER_WRITER_VERSION,
            "plan_id": plan.plan_id,
            "context_bundle_id": context.bundle.bundle_id,
            "sentences": [sentence.model_dump(mode="json") for sentence in sentences],
        }
    ).removeprefix("sha256:")[:32]
    return AnswerBinding(
        binding_id=f"answer-binding:{identity}",
        answer_text=answer_text,
        sentences=sentences,
        available_claim_ids=list(graph.verified_claim_ids),
        available_evidence_ids=list(graph.available_source_evidence_ids),
        answer_plan_id=plan.plan_id,
        context_bundle_id=context.bundle.bundle_id,
    )


def audit_answer(
    *,
    plan: AnswerPlan,
    graph: VerifiedClaimGraph,
    evidence: tuple[ClaimEvidence, ...],
    binding: AnswerBinding,
    revision_number: int = 0,
) -> AnswerAuditReport:
    findings: list[AuditFinding] = []
    claims = {claim.claim_id: claim for claim in graph.claims}
    accepted = set(graph.verified_claim_ids)
    evidence_by_id = {item.source_leaf.evidence_id: item for item in evidence}
    covered_claims: set[str] = set()
    for sentence in binding.sentences:
        if not sentence.claim_ids or not sentence.evidence_ids:
            findings.append(
                _finding("unbound_material_sentence", AuditSeverity.critical, sentence.sentence_id)
            )
            continue
        for claim_id in sentence.claim_ids:
            if claim_id not in accepted:
                findings.append(_finding("unverified_claim", AuditSeverity.critical, claim_id))
                continue
            claim = claims[claim_id]
            covered_claims.add(claim_id)
            if not set(sentence.evidence_ids).issubset(claim.source_evidence_ids):
                findings.append(
                    _finding("undeclared_sentence_evidence", AuditSeverity.critical, claim_id)
                )
            normalized_sentence = sentence.text
            for evidence_id in sentence.evidence_ids:
                evidence_item = evidence_by_id.get(evidence_id)
                if evidence_item is None:
                    findings.append(
                        _finding("unknown_sentence_evidence", AuditSeverity.critical, evidence_id)
                    )
                    continue
                label = evidence_item.source_leaf.citation_label
                if (
                    sentence.citation_decision == CitationDecision.required
                    and label not in sentence.text
                ):
                    findings.append(
                        _finding("missing_citation_label", AuditSeverity.error, evidence_id)
                    )
                if (
                    sentence.citation_decision == CitationDecision.not_required
                    and label in sentence.text
                ):
                    findings.append(
                        _finding("unexpected_citation_label", AuditSeverity.error, evidence_id)
                    )
                normalized_sentence = normalized_sentence.replace(label, "")
            normalized_material = " ".join(normalized_sentence.split()).strip()
            normalized_claim = " ".join(claim.text.split()).strip()
            if not normalized_material or normalized_material not in normalized_claim:
                findings.append(
                    _finding("unsupported_answer_mutation", AuditSeverity.critical, claim_id)
                )
            qualifier_values = claim.qualifiers.declared_values
            if (
                normalized_material != normalized_claim
                and qualifier_values
                and any(
                    value.casefold() not in normalized_material.casefold()
                    for value in qualifier_values
                )
            ):
                findings.append(_finding("qualifier_loss", AuditSeverity.critical, claim_id))
    required_claims = {
        claim_id for item in plan.items if item.required for claim_id in item.claim_ids
    }
    for missing_claim in sorted(required_claims - covered_claims):
        findings.append(_finding("required_claim_omitted", AuditSeverity.error, missing_claim))
    folded_answer = binding.answer_text.casefold()
    for prohibited in plan.prohibited_statements:
        if prohibited.casefold() in folded_answer:
            findings.append(
                _finding("prohibited_generalisation", AuditSeverity.critical, prohibited)
            )
    report_identity = canonical_digest(
        {
            "auditor": ANSWER_AUDITOR_VERSION,
            "binding_id": binding.binding_id,
            "revision_number": revision_number,
            "findings": [finding.model_dump(mode="json") for finding in findings],
        }
    ).removeprefix("sha256:")[:32]
    return AnswerAuditReport(
        report_id=f"answer-audit:{report_identity}",
        answer_binding_id=binding.binding_id,
        passed=not any(
            finding.severity in {AuditSeverity.error, AuditSeverity.critical}
            for finding in findings
        ),
        findings=findings,
        auditor_versions=[ANSWER_AUDITOR_VERSION],
        revision_number=revision_number,
    )


def _require_material_requirement_coverage(grounding: RequirementGrounding) -> None:
    material = {
        requirement.requirement_id
        for requirement in grounding.requirement_plan.requirements
        if requirement.material
    }
    duplicates = material & set(grounding.duplicate_requirement_ids)
    if duplicates:
        raise IncompleteRequirementGroundingError(
            "material requirements contain duplicate semantic slots"
        )
    bindings = {binding.requirement_id: binding for binding in grounding.requirement_bindings}
    unsupported = {
        requirement_id
        for requirement_id in material
        if bindings[requirement_id].resolution != RequirementResolution.supported
        or bindings[requirement_id].citation_decision == CitationDecision.unresolved
    }
    if unsupported:
        raise IncompleteRequirementGroundingError(
            "one or more material requirements are not supported"
        )


def _require_material_plan_coverage(*, grounding: RequirementGrounding, plan: AnswerPlan) -> None:
    material = {
        requirement.requirement_id
        for requirement in grounding.requirement_plan.requirements
        if requirement.material
    }
    planned = {requirement_id for item in plan.items for requirement_id in item.requirement_ids}
    if not material <= planned:
        raise IncompleteRequirementGroundingError(
            "one or more supported material requirements have no answer claim"
        )


def _normalized_material_text(value: str) -> str:
    return " ".join(value.split()).casefold()


def build_provisional_post_draft_answer(
    *,
    user_query: str,
    graph: VerifiedClaimGraph,
    evidence: tuple[ClaimEvidence, ...],
    reader_profile_id: str,
    context_budget_chars: int,
    requirement_grounding: RequirementGrounding,
    max_draft_claims: int = POST_DRAFT_MAX_CLAIMS,
    retrieval_context: tuple[RepresentationArtifact, ...] = (),
) -> ProvisionalPostDraftArtifacts:
    """Build a bounded internal draft while deferring semantic sufficiency."""

    query_digest = text_digest(user_query)
    if requirement_grounding.requirement_plan.query_digest != query_digest:
        raise ValueError("provisional grounding is bound to another query")
    material_requirements = tuple(
        sorted(
            (item for item in requirement_grounding.requirement_plan.requirements if item.material),
            key=lambda item: (item.slot, item.requirement_id),
        )
    )
    if not material_requirements:
        raise IncompleteRequirementGroundingError(
            "provisional post-draft planning requires a material answer requirement"
        )
    accepted = set(graph.verified_claim_ids)
    selected_claims = tuple(item for item in graph.claims if item.claim_id in accepted)
    if not selected_claims:
        raise IncompleteRequirementGroundingError(
            "provisional post-draft planning requires an accepted source claim"
        )
    if not 1 <= max_draft_claims <= POST_DRAFT_MAX_CLAIMS:
        raise ValueError("provisional post-draft claim budget is outside the verifier contract")
    if len(selected_claims) > max_draft_claims:
        raise ValueError("provisional post-draft claim budget exceeded")
    material_ids = [item.requirement_id for item in material_requirements]
    items = [
        AnswerPlanItem(
            item_id=f"provisional-answer-item:{claim.claim_id}",
            kind=(
                AnswerPlanItemKind.limitation
                if claim.claim_type == ClaimType.limitation
                else AnswerPlanItemKind.comparison
                if claim.claim_type == ClaimType.comparison
                else AnswerPlanItemKind.statement
            ),
            claim_ids=[claim.claim_id],
            evidence_ids=list(claim.source_evidence_ids),
            requirement_ids=material_ids,
            citation_decision=CitationDecision.required,
            order=index,
            required=True,
        )
        for index, claim in enumerate(selected_claims, start=1)
    ]
    plan_identity = canonical_digest(
        {
            "planner": PROVISIONAL_POST_DRAFT_PLANNER_VERSION,
            "requirement_plan_id": requirement_grounding.requirement_plan.plan_id,
            "verified_claim_ids": [item.claim_id for item in selected_claims],
            "material_requirement_ids": material_ids,
            "items": [item.model_dump(mode="json") for item in items],
        }
    ).removeprefix("sha256:")[:32]
    legacy_plan = build_answer_plan(graph)
    plan = AnswerPlan(
        plan_id=f"provisional-answer-plan:{plan_identity}",
        items=items,
        available_claim_ids=[item.claim_id for item in graph.claims],
        available_evidence_ids=list(graph.available_source_evidence_ids),
        available_requirement_ids=[
            item.requirement_id for item in requirement_grounding.requirement_plan.requirements
        ],
        conflict_claim_ids=[item for item in legacy_plan.conflict_claim_ids if item in accepted],
        limitation_claim_ids=[
            item for item in legacy_plan.limitation_claim_ids if item in accepted
        ],
        prohibited_statements=legacy_plan.prohibited_statements,
    )
    context = compile_context(
        plan=plan,
        graph=graph,
        evidence=evidence,
        reader_profile_id=reader_profile_id,
        context_budget_chars=context_budget_chars,
        retrieval_context=retrieval_context,
    )
    binding = write_extractive_answer(
        plan=plan,
        graph=graph,
        evidence=evidence,
        context=context,
    )
    if len(binding.answer_text) > requirement_grounding.requirement_plan.max_output_characters:
        raise ValueError("provisional post-draft answer exceeds its output budget")
    audit = audit_answer(plan=plan, graph=graph, evidence=evidence, binding=binding)
    values: dict[str, object] = {
        "query_digest": query_digest,
        "answer_plan": plan,
        "context": context,
        "binding": binding,
        "audit": audit,
        "requirement_grounding": requirement_grounding,
        "max_draft_claims": max_draft_claims,
    }
    return ProvisionalPostDraftArtifacts.model_validate(
        {
            **values,
            "artifact_digest": canonical_digest(
                {
                    "planner_version": PROVISIONAL_POST_DRAFT_PLANNER_VERSION,
                    **{
                        key: (
                            value.model_dump(mode="json") if isinstance(value, BaseModel) else value
                        )
                        for key, value in values.items()
                    },
                }
            ),
        }
    )


def _provisional_post_draft_digest(
    artifacts: ProvisionalPostDraftArtifacts,
) -> str:
    return canonical_digest(artifacts.model_dump(mode="json", exclude={"artifact_digest"}))


def finalize_answer(
    *,
    request_id: str,
    user_query: str,
    graph: VerifiedClaimGraph,
    evidence: tuple[ClaimEvidence, ...],
    reader_profile_id: str,
    context_budget_chars: int,
    disclosure_tracker: DisclosureTracker,
    disclosure_policy: DisclosurePolicy,
    subject_key: str,
    tenant_scope: str,
    reader_variant: ReaderVariant | None = None,
    semantic_reviewer: SemanticAnswerReviewer | None = None,
    requirement_grounding: RequirementGrounding | None = None,
    repairer: BoundedAnswerRepairer | None = None,
    retrieval_context: tuple[RepresentationArtifact, ...] = (),
) -> FinalAnswerArtifacts:
    del request_id
    active_variant = reader_variant or (
        ReaderVariant.claim_plan if requirement_grounding is not None else ReaderVariant.legacy
    )
    if (
        requirement_grounding is not None
        and requirement_grounding.requirement_plan.query_digest != text_digest(user_query)
    ):
        raise ValueError("answer requirement grounding is bound to another query")
    if active_variant != ReaderVariant.legacy and requirement_grounding is None:
        raise ValueError(f"{active_variant.value} requires semantic requirement grounding")
    if active_variant == ReaderVariant.verify_once:
        if semantic_reviewer is None:
            raise ValueError("verify-once requires one semantic answer reviewer")
        if repairer is not None:
            raise ValueError("verify-once cannot perform a repair pass")
    elif active_variant in {ReaderVariant.requirement_plan, ReaderVariant.claim_plan} and (
        semantic_reviewer is not None or repairer is not None
    ):
        raise ValueError(f"{active_variant.value} excludes semantic review and repair")
    if active_variant == ReaderVariant.legacy:
        plan = build_answer_plan(graph)
    else:
        assert requirement_grounding is not None
        _require_material_requirement_coverage(requirement_grounding)
        plan = (
            build_requirement_only_answer_plan(
                graph=graph,
                grounding=requirement_grounding,
                evidence=evidence,
            )
            if active_variant == ReaderVariant.requirement_plan
            else build_requirement_answer_plan(
                graph=graph,
                grounding=requirement_grounding,
                evidence=evidence,
            )
        )
        if not plan.items:
            raise IncompleteRequirementGroundingError(
                "supported requirements have no verified claim allocation"
            )
        _require_material_plan_coverage(grounding=requirement_grounding, plan=plan)
    context = compile_context(
        plan=plan,
        graph=graph,
        evidence=evidence,
        reader_profile_id=reader_profile_id,
        context_budget_chars=context_budget_chars,
        retrieval_context=retrieval_context,
    )
    requirement_claim_groups = (
        build_requirement_claim_groups(
            grounding=requirement_grounding,
            graph=graph,
            evidence=evidence,
        )
        if requirement_grounding is not None
        else ()
    )
    binding = (
        write_grounded_answer(
            plan=plan,
            graph=graph,
            evidence=evidence,
            context=context,
            grounding=requirement_grounding,
        )
        if requirement_grounding is not None
        and requirement_grounding.requirement_plan.planner_version == "query-planning-compiler.v1"
        else write_extractive_answer(
            plan=plan,
            graph=graph,
            evidence=evidence,
            context=context,
        )
    )
    if (
        requirement_grounding is not None
        and len(binding.answer_text) > requirement_grounding.requirement_plan.max_output_characters
    ):
        raise ValueError("requirement-bound answer exceeds its output budget")
    audit = audit_answer(plan=plan, graph=graph, evidence=evidence, binding=binding)
    quality_reviews: tuple[BoundSemanticQualityReview, ...] = ()
    composer_attempts = 1
    answer_revisions = 0
    used_grounded_composer = (
        requirement_grounding is not None
        and requirement_grounding.requirement_plan.planner_version == "query-planning-compiler.v1"
    )
    if used_grounded_composer and audit.passed:
        assert requirement_grounding is not None
        first_quality_review = deterministic_grounded_quality_review(
            user_query=user_query,
            grounding=requirement_grounding,
            graph=graph,
            binding=binding,
            profile_id=reader_profile_id,
            review_round=1,
        )
        quality_reviews = (first_quality_review,)
        if first_quality_review.action == SemanticReviewAction.recompose_same_claims:
            binding = write_extractive_answer(
                plan=plan,
                graph=graph,
                evidence=evidence,
                context=context,
            )
            composer_attempts = 2
            answer_revisions = 1
            audit = audit_answer(
                plan=plan,
                graph=graph,
                evidence=evidence,
                binding=binding,
                revision_number=1,
            )
            if audit.passed:
                quality_reviews = (
                    *quality_reviews,
                    deterministic_grounded_quality_review(
                        user_query=user_query,
                        grounding=requirement_grounding,
                        graph=graph,
                        binding=binding,
                        profile_id=reader_profile_id,
                        review_round=2,
                    ),
                )
    if semantic_reviewer is not None and audit.passed:
        review = semantic_reviewer.review(
            user_query=user_query,
            requirement_grounding=requirement_grounding,
            answer_plan=plan,
            graph=graph,
            context=context,
            binding=binding,
        )
        if review.binding_id != binding.binding_id:
            raise ValueError("semantic answer reviewer changed the binding scope")
        if not review.passed:
            semantic_findings = [
                _finding(code, AuditSeverity.error, binding.binding_id)
                for code in review.finding_codes
            ]
            audit = AnswerAuditReport(
                report_id=(
                    "answer-audit:"
                    + canonical_digest(
                        {
                            "binding": binding.binding_id,
                            "semantic": review.model_dump(mode="json"),
                        }
                    ).removeprefix("sha256:")[:32]
                ),
                answer_binding_id=binding.binding_id,
                passed=False,
                findings=[*audit.findings, *semantic_findings],
                auditor_versions=[ANSWER_AUDITOR_VERSION, review.reviewer_version],
                revision_number=1,
            )
    repair_attempted = False
    if not audit.passed and repairer is not None:
        repair_attempted = True
        repaired = repairer.repair(
            answer_plan=plan,
            graph=graph,
            evidence=evidence,
            context=context,
            binding=binding,
            audit=audit,
        )
        if repaired.answer_plan_id != plan.plan_id:
            raise ValueError("bounded repair changed the answer-plan identity")
        if repaired.context_bundle_id != context.bundle.bundle_id:
            raise ValueError("bounded repair changed the context identity")
        binding = repaired
        audit = audit_answer(
            plan=plan,
            graph=graph,
            evidence=evidence,
            binding=binding,
            revision_number=1,
        )
        if semantic_reviewer is not None and audit.passed:
            repaired_review = semantic_reviewer.review(
                user_query=user_query,
                requirement_grounding=requirement_grounding,
                answer_plan=plan,
                graph=graph,
                context=context,
                binding=binding,
            )
            if repaired_review.binding_id != binding.binding_id:
                raise ValueError("semantic answer reviewer changed repaired binding scope")
            if not repaired_review.passed:
                audit = AnswerAuditReport(
                    report_id=(
                        "answer-audit:"
                        + canonical_digest(
                            {
                                "binding": binding.binding_id,
                                "semantic": repaired_review.model_dump(mode="json"),
                                "revision": 1,
                            }
                        ).removeprefix("sha256:")[:32]
                    ),
                    answer_binding_id=binding.binding_id,
                    passed=False,
                    findings=[
                        *audit.findings,
                        *[
                            _finding(code, AuditSeverity.error, binding.binding_id)
                            for code in repaired_review.finding_codes
                        ],
                    ],
                    auditor_versions=[
                        ANSWER_AUDITOR_VERSION,
                        repaired_review.reviewer_version,
                    ],
                    revision_number=1,
                )
    answer_for_disclosure = binding.answer_text if audit.passed else ""
    disclosure = disclosure_tracker.evaluate(
        subject_key=subject_key,
        tenant_scope=tenant_scope,
        query=user_query,
        answer_text=answer_for_disclosure,
        policy=disclosure_policy,
    )
    return FinalAnswerArtifacts(
        answer_plan=plan,
        context=context,
        binding=binding,
        audit=audit,
        disclosure=disclosure,
        requirement_grounding=requirement_grounding,
        requirement_claim_groups=requirement_claim_groups,
        quality_loop_budget=AnswerQualityLoopBudget(
            composer_attempts=composer_attempts,
            answer_revisions=answer_revisions,
            usefulness_reviews=len(quality_reviews),
        ),
        quality_reviews=quality_reviews,
        repair_attempted=repair_attempted,
        writer_version=(
            GROUNDED_COMPOSER_VERSION
            if used_grounded_composer and composer_attempts == 1
            else EXTRACTIVE_ANSWER_WRITER_VERSION
        ),
    )


def _finding(code: str, severity: AuditSeverity, related_id: str) -> AuditFinding:
    identity = canonical_digest(
        {"code": code, "severity": severity.value, "related_id": related_id}
    ).removeprefix("sha256:")[:24]
    return AuditFinding(
        finding_id=f"audit-finding:{identity}",
        severity=severity,
        code=code,
        message=code.replace("_", " "),
        related_ids=[related_id],
    )


def _secret_digest(value: str) -> str:
    if not value:
        raise ValueError("pseudonymous disclosure keys must be non-empty")
    return f"sha256:{hashlib.sha256(value.encode('utf-8')).hexdigest()}"


def _term_digests(text: str) -> frozenset[str]:
    return frozenset(
        hashlib.sha256(term.encode("utf-8")).hexdigest()[:16]
        for term in re.findall(r"[\w'-]+", text.casefold())
    )


def _jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    if not left and not right:
        return 1.0
    union = left | right
    return len(left & right) / len(union) if union else 0.0


__all__ = [
    "ANSWER_AUDITOR_VERSION",
    "ANSWER_PLANNER_VERSION",
    "CONTEXT_COMPILER_VERSION",
    "DISCLOSURE_POLICY_VERSION",
    "EXTRACTIVE_ANSWER_WRITER_VERSION",
    "GROUNDED_COMPOSER_VERSION",
    "PROVISIONAL_POST_DRAFT_PLANNER_VERSION",
    "AnswerQualityLoopBudget",
    "BoundSemanticQualityReview",
    "BoundedAnswerRepairer",
    "CompilationOperation",
    "CompiledContext",
    "DisclosureDecisionRecord",
    "DisclosurePolicy",
    "DisclosureStatus",
    "DisclosureTracker",
    "FinalAnswerArtifacts",
    "IncompleteRequirementGroundingError",
    "PreplannedSemanticRequirementGrounder",
    "ProvisionalPostDraftArtifacts",
    "ReaderVariant",
    "RequirementClaimGroup",
    "SemanticAnswerReview",
    "SemanticAnswerReviewer",
    "SemanticRequirementGrounder",
    "SemanticReviewAction",
    "SemanticReviewFinding",
    "audit_answer",
    "build_answer_plan",
    "build_provisional_post_draft_answer",
    "build_requirement_claim_groups",
    "build_requirement_only_answer_plan",
    "compile_context",
    "deterministic_grounded_quality_review",
    "finalize_answer",
    "validate_bound_quality_review",
    "write_extractive_answer",
    "write_grounded_answer",
]
