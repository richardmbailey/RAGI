"""Rebuild auditable answer artifacts after post-draft sentence pruning."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.answer_pipeline import CompiledContext, audit_answer, compile_context
from super_rag.retrieval.claim_verification import ClaimEvidence
from super_rag.retrieval.contracts.answer import (
    AnswerAuditReport,
    AnswerBinding,
    AnswerPlan,
    AnswerPlanItem,
    AnswerPlanItemKind,
)
from super_rag.retrieval.contracts.base import SHA256_PATTERN, canonical_digest
from super_rag.retrieval.contracts.claims import (
    AtomicClaim,
    ClaimSupportDecision,
    ClaimSupportStatus,
    ClaimType,
    ClaimVerificationCheck,
    VerificationCheckStatus,
    VerifiedClaimGraph,
)
from super_rag.retrieval.contracts.requirements import (
    QuestionRequirementPlan,
    RelationSupport,
    RequirementGrounding,
)
from super_rag.retrieval.post_draft_engine import PostDraftVerificationArtifacts
from super_rag.retrieval.post_draft_verification import (
    SOURCE_LOCAL_DRAFT_ASSESSMENT_VERSION,
    DraftClaimResolutionStatus,
    PostDraftAnswerOutcome,
    material_claim_text,
)
from super_rag.retrieval.requirement_planning import (
    ClaimAllocationProposal,
    SourceSpanProposal,
    build_requirement_grounding,
)
from super_rag.retrieval.source_bound_spans import SourceBoundEvidenceSpan

POST_DRAFT_AUDIT_BRIDGE_VERSION = "post-draft-audit-bridge.v1"


class PostDraftAuditedAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    bridge_version: str = Field(min_length=1, max_length=200)
    verification_artifact_digest: str = Field(pattern=SHA256_PATTERN)
    original_plan_digest: str = Field(pattern=SHA256_PATTERN)
    graph: VerifiedClaimGraph | None = None
    plan: AnswerPlan | None = None
    context: CompiledContext | None = None
    binding: AnswerBinding | None = None
    audit: AnswerAuditReport | None = None
    requirement_grounding: RequirementGrounding | None = None
    eligible_for_disclosure: bool
    artifact_digest: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _artifact_is_closed(self) -> PostDraftAuditedAnswer:
        if self.bridge_version != POST_DRAFT_AUDIT_BRIDGE_VERSION:
            raise ValueError("unsupported post-draft audit bridge version")
        values = (
            self.graph,
            self.plan,
            self.context,
            self.binding,
            self.audit,
            self.requirement_grounding,
        )
        if any(item is None for item in values) and not all(item is None for item in values):
            raise ValueError("post-draft audit artifacts must be present or absent together")
        if self.binding is None:
            if self.eligible_for_disclosure:
                raise ValueError("post-draft abstention cannot be eligible for disclosure")
        else:
            assert self.graph is not None
            assert self.plan is not None
            assert self.context is not None
            assert self.audit is not None
            assert self.requirement_grounding is not None
            if self.binding.answer_plan_id != self.plan.plan_id:
                raise ValueError("post-draft audited binding references another plan")
            if self.binding.context_bundle_id != self.context.bundle.bundle_id:
                raise ValueError("post-draft audited binding references another context")
            if self.audit.answer_binding_id != self.binding.binding_id:
                raise ValueError("post-draft audit references another binding")
            if {
                item.claim_id for item in self.requirement_grounding.claim_bindings
            } != set(self.graph.verified_claim_ids):
                raise ValueError("post-draft grounding differs from the verified graph")
            if self.eligible_for_disclosure != self.audit.passed:
                raise ValueError("post-draft disclosure eligibility contradicts the audit")
        if self.artifact_digest != _audited_answer_digest(self):
            raise ValueError("post-draft audited answer digest differs")
        return self


def audit_post_draft_answer(
    *,
    verification: PostDraftVerificationArtifacts,
    original_plan: AnswerPlan,
    original_binding: AnswerBinding,
    evidence: tuple[ClaimEvidence, ...],
    reader_profile_id: str,
    context_budget_chars: int,
    requirement_plan: QuestionRequirementPlan,
) -> PostDraftAuditedAnswer:
    """Build a verified draft-claim graph and rerun the existing answer audit."""

    evidence_by_id = {item.source_leaf.evidence_id: item for item in evidence}
    if len(evidence_by_id) != len(evidence):
        raise ValueError("post-draft audit evidence contains duplicate identities")
    expected_evidence_ids = verification.resolution_report.expected_evidence_ids
    if set(evidence_by_id) != set(expected_evidence_ids):
        raise ValueError("post-draft audit evidence differs from assessed sources")
    requirement_ids = {item.requirement_id for item in verification.requirements}
    if tuple(requirement_plan.requirements) != verification.requirements:
        raise ValueError("post-draft requirements differ from the authoritative plan")
    if not requirement_ids.issubset(original_plan.available_requirement_ids):
        raise ValueError("post-draft requirements escape the original answer plan")
    if verification.extraction.answer_binding_id != original_binding.binding_id:
        raise ValueError("post-draft extraction differs from the original binding")
    if original_binding.answer_plan_id != original_plan.plan_id:
        raise ValueError("post-draft original binding references another plan")
    pruned = verification.pruned_answer
    if pruned.binding is not None and pruned.binding.answer_plan_id != original_plan.plan_id:
        raise ValueError("post-draft pruned binding references another original plan")
    original_plan_digest = canonical_digest(original_plan.model_dump(mode="json"))
    if pruned.decision.outcome == PostDraftAnswerOutcome.abstain:
        abstain_payload = {
            "bridge_version": POST_DRAFT_AUDIT_BRIDGE_VERSION,
            "verification_artifact_digest": verification.artifact_digest,
            "original_plan_digest": original_plan_digest,
            "graph": None,
            "plan": None,
            "context": None,
            "binding": None,
            "audit": None,
            "requirement_grounding": None,
            "eligible_for_disclosure": False,
        }
        return PostDraftAuditedAnswer(
            bridge_version=POST_DRAFT_AUDIT_BRIDGE_VERSION,
            verification_artifact_digest=verification.artifact_digest,
            original_plan_digest=original_plan_digest,
            graph=None,
            plan=None,
            context=None,
            binding=None,
            audit=None,
            requirement_grounding=None,
            eligible_for_disclosure=False,
            artifact_digest=canonical_digest(abstain_payload),
        )

    assert pruned.binding is not None
    claims_by_id = {item.claim_id: item for item in verification.extraction.claims}
    resolutions_by_id = {
        item.claim_id: item for item in verification.resolution_report.resolutions
    }
    citation_labels = tuple(
        evidence_by_id[evidence_id].source_leaf.citation_label
        for evidence_id in expected_evidence_ids
    )
    claims: list[AtomicClaim] = []
    decisions: list[ClaimSupportDecision] = []
    plan_items: list[AnswerPlanItem] = []
    assessor_versions_by_claim = {
        claim_id: sorted(
            {
                assessment.proposal.assessor_version
                for assessment in verification.assessments
                if assessment.proposal.claim_id == claim_id
                and assessment.proposal.evidence_id
                in set(resolutions_by_id[claim_id].supporting_evidence_ids)
                and assessment.proposal.supporting_span_ids
            }
        )
        for claim_id in resolutions_by_id
    }
    span_proposals, canonical_span_id_by_source_bound_id = (
        _canonical_post_draft_span_proposals(
            verification=verification,
            requirement_plan=requirement_plan,
            evidence=evidence,
        )
    )
    original_sentence_by_id = {
        item.sentence_id: item for item in original_binding.sentences
    }
    for order, sentence in enumerate(pruned.binding.sentences, start=1):
        if len(sentence.claim_ids) != 1:
            raise ValueError("post-draft audited sentences require one atomic claim")
        claim_id = sentence.claim_ids[0]
        claim = claims_by_id.get(claim_id)
        resolution = resolutions_by_id.get(claim_id)
        if claim is None or resolution is None:
            raise ValueError("post-draft audited sentence references an unknown claim")
        if resolution.status != DraftClaimResolutionStatus.supported:
            raise ValueError("post-draft audited sentence is not supported")
        original_sentence = original_sentence_by_id.get(claim.sentence_id)
        if original_sentence is None:
            raise ValueError("post-draft audited sentence escaped the original binding")
        matching_plan_items = [
            item
            for item in original_plan.items
            if set(item.claim_ids) & set(original_sentence.claim_ids)
        ]
        if len({item.kind for item in matching_plan_items}) > 1:
            raise ValueError("post-draft original sentence has ambiguous plan semantics")
        original_kind = (
            matching_plan_items[0].kind
            if matching_plan_items
            else AnswerPlanItemKind.statement
        )
        claim_type = (
            ClaimType.limitation
            if original_kind == AnswerPlanItemKind.limitation
            else ClaimType.comparison
            if original_kind == AnswerPlanItemKind.comparison
            else ClaimType.relationship
        )
        canonical_supporting_span_ids = [
            canonical_span_id_by_source_bound_id[span_id]
            for span_id in resolution.supporting_span_ids
        ]
        material_text = material_claim_text(
            sentence.text,
            citation_labels=citation_labels,
        )
        claims.append(
            AtomicClaim(
                claim_id=claim_id,
                text=material_text,
                claim_type=claim_type,
                source_evidence_ids=list(resolution.supporting_evidence_ids),
                source_span_ids=canonical_supporting_span_ids,
                requirement_ids=list(resolution.satisfied_requirement_ids),
            )
        )
        checks = [
            ClaimVerificationCheck(
                check_id=check_id,
                status=VerificationCheckStatus.passed,
                reason=reason,
                evidence_ids=list(resolution.supporting_evidence_ids),
                hard_gate=True,
            )
            for check_id, reason in (
                ("source_local_relation", "the source-local relation alignment is exact"),
                ("source_local_entity", "the source-local entity alignment is exact"),
                ("source_local_scope", "the source-local scope alignment is exact"),
                ("source_local_qualifier", "all material qualifiers are supported"),
                ("source_local_material", "every material sentence clause is supported"),
                ("source_span_closure", "all cited spans close over current source text"),
            )
        ]
        decisions.append(
            ClaimSupportDecision(
                claim_id=claim_id,
                status=ClaimSupportStatus.accepted,
                source_evidence_ids=list(resolution.supporting_evidence_ids),
                source_leaf_ids=list(resolution.supporting_evidence_ids),
                checks=checks,
                verifier_versions=list(
                    dict.fromkeys(
                        (
                            SOURCE_LOCAL_DRAFT_ASSESSMENT_VERSION,
                            POST_DRAFT_AUDIT_BRIDGE_VERSION,
                            verification.assessor_identity,
                            *assessor_versions_by_claim[claim_id],
                        )
                    )
                ),
                semantic_verifier_used=True,
            )
        )
        plan_items.append(
            AnswerPlanItem(
                item_id=f"post-draft-plan-item:{claim_id}",
                kind=original_kind,
                claim_ids=[claim_id],
                evidence_ids=list(resolution.supporting_evidence_ids),
                requirement_ids=list(resolution.satisfied_requirement_ids),
                span_ids=canonical_supporting_span_ids,
                order=order,
                required=True,
            )
        )
    graph = VerifiedClaimGraph(
        claims=claims,
        support_decisions=decisions,
        available_source_evidence_ids=list(expected_evidence_ids),
    )
    plan_payload = {
        "bridge": POST_DRAFT_AUDIT_BRIDGE_VERSION,
        "original_plan_digest": original_plan_digest,
        "verification_artifact_digest": verification.artifact_digest,
        "items": [item.model_dump(mode="json") for item in plan_items],
    }
    plan = AnswerPlan(
        plan_id=(
            "post-draft-plan:"
            + canonical_digest(plan_payload).removeprefix("sha256:")[:32]
        ),
        items=plan_items,
        available_claim_ids=[item.claim_id for item in claims],
        available_evidence_ids=list(expected_evidence_ids),
        available_requirement_ids=[
            item.requirement_id for item in verification.requirements
        ],
        available_span_ids=sorted(
            {span_id for item in claims for span_id in item.source_span_ids}
        ),
        limitation_claim_ids=[
            item.claim_ids[0]
            for item in plan_items
            if item.kind == AnswerPlanItemKind.limitation
        ],
        prohibited_statements=list(original_plan.prohibited_statements),
    )
    context = compile_context(
        plan=plan,
        graph=graph,
        evidence=evidence,
        reader_profile_id=reader_profile_id,
        context_budget_chars=context_budget_chars,
    )
    requirement_grounding = _post_draft_requirement_grounding(
        claims=tuple(claims),
        requirement_plan=requirement_plan,
        evidence=evidence,
        graph=graph,
        span_proposals=span_proposals,
    )
    binding_payload = {
        "bridge": POST_DRAFT_AUDIT_BRIDGE_VERSION,
        "plan_id": plan.plan_id,
        "context_bundle_id": context.bundle.bundle_id,
        "verification_artifact_digest": verification.artifact_digest,
        "sentences": [item.model_dump(mode="json") for item in pruned.binding.sentences],
    }
    binding = pruned.binding.model_copy(
        update={
            "binding_id": (
                "post-draft-audited-binding:"
                + canonical_digest(binding_payload).removeprefix("sha256:")[:32]
            ),
            "answer_plan_id": plan.plan_id,
            "context_bundle_id": context.bundle.bundle_id,
        }
    )
    audit = audit_answer(
        plan=plan,
        graph=graph,
        evidence=evidence,
        binding=binding,
    )
    audit_payload: dict[str, object] = {
        "bridge_version": POST_DRAFT_AUDIT_BRIDGE_VERSION,
        "verification_artifact_digest": verification.artifact_digest,
        "original_plan_digest": original_plan_digest,
        "graph": graph.model_dump(mode="json"),
        "plan": plan.model_dump(mode="json"),
        "context": context.model_dump(mode="json"),
        "binding": binding.model_dump(mode="json"),
        "audit": audit.model_dump(mode="json"),
        "requirement_grounding": requirement_grounding.model_dump(mode="json"),
        "eligible_for_disclosure": audit.passed,
    }
    return PostDraftAuditedAnswer(
        bridge_version=POST_DRAFT_AUDIT_BRIDGE_VERSION,
        verification_artifact_digest=verification.artifact_digest,
        original_plan_digest=original_plan_digest,
        graph=graph,
        plan=plan,
        context=context,
        binding=binding,
        audit=audit,
        requirement_grounding=requirement_grounding,
        eligible_for_disclosure=audit.passed,
        artifact_digest=canonical_digest(audit_payload),
    )


def _audited_answer_digest(artifact: PostDraftAuditedAnswer) -> str:
    return canonical_digest(artifact.model_dump(mode="json", exclude={"artifact_digest"}))


def _canonical_post_draft_span_proposals(
    *,
    verification: PostDraftVerificationArtifacts,
    requirement_plan: QuestionRequirementPlan,
    evidence: tuple[ClaimEvidence, ...],
) -> tuple[tuple[SourceSpanProposal, ...], dict[str, str]]:
    referenced_spans: dict[str, SourceBoundEvidenceSpan] = {}
    for assessment in verification.assessments:
        for span in assessment.referenced_spans:
            existing = referenced_spans.get(span.span_id)
            if existing is not None and existing != span:
                raise ValueError("post-draft grounding contains a conflicting source span")
            referenced_spans[span.span_id] = span
    requirement_ids_by_span: dict[str, set[str]] = {}
    for resolution in verification.resolution_report.resolutions:
        if resolution.status != DraftClaimResolutionStatus.supported:
            continue
        for span_id in resolution.supporting_span_ids:
            requirement_ids_by_span.setdefault(span_id, set()).update(
                resolution.satisfied_requirement_ids
            )
    if not set(requirement_ids_by_span).issubset(referenced_spans):
        raise ValueError("post-draft grounding references an unclosed source span")
    source_bound_ids = tuple(sorted(requirement_ids_by_span))
    proposals = tuple(
        SourceSpanProposal(
            evidence_id=referenced_spans[span_id].evidence_id,
            start_character=referenced_spans[span_id].start_char,
            end_character=referenced_spans[span_id].end_char,
            exact_quote=referenced_spans[span_id].text,
            requirement_ids=tuple(sorted(requirement_ids_by_span[span_id])),
            relation_support=RelationSupport.supports,
        )
        for span_id in source_bound_ids
    )
    empty_graph = VerifiedClaimGraph(
        claims=[],
        support_decisions=[],
        available_source_evidence_ids=[
            item.source_leaf.evidence_id for item in evidence
        ],
    )
    spans_only = build_requirement_grounding(
        plan=requirement_plan,
        evidence=evidence,
        graph=empty_graph,
        span_proposals=proposals,
        claim_allocations=(),
    )
    canonical_by_source_bound = {
        source_bound_id: exact_span.span_id
        for source_bound_id, exact_span in zip(
            source_bound_ids,
            spans_only.spans,
            strict=True,
        )
    }
    return proposals, canonical_by_source_bound


def _post_draft_requirement_grounding(
    *,
    claims: tuple[AtomicClaim, ...],
    requirement_plan: QuestionRequirementPlan,
    evidence: tuple[ClaimEvidence, ...],
    graph: VerifiedClaimGraph,
    span_proposals: tuple[SourceSpanProposal, ...],
) -> RequirementGrounding:
    return build_requirement_grounding(
        plan=requirement_plan,
        evidence=evidence,
        graph=graph,
        span_proposals=span_proposals,
        claim_allocations=tuple(
            ClaimAllocationProposal(
                claim_id=claim.claim_id,
                requirement_ids=tuple(claim.requirement_ids),
                span_ids=tuple(claim.source_span_ids),
            )
            for claim in claims
        ),
    )


__all__ = [
    "POST_DRAFT_AUDIT_BRIDGE_VERSION",
    "PostDraftAuditedAnswer",
    "audit_post_draft_answer",
]
