"""Carry audited, incomplete work only between compatible selected-topic questions."""

from __future__ import annotations

from typing import TYPE_CHECKING

from super_rag.library.partial_continuation import (
    PARTIAL_CONTINUATION_MAXIMUM_LINEAGE_DEPTH,
    ContinuationEvidenceBinding,
    PartialAnswerWorkingCheckpoint,
    PartialContinuationIdentity,
    select_partial_continuation,
)
from super_rag.retrieval.contracts import canonical_digest, text_digest

if TYPE_CHECKING:
    from super_rag.library.workflow import DocumentLibraryApplication
    from super_rag.ragi.contracts import ChatMessageView
    from super_rag.ragi.database import RagiDatabase
    from super_rag.ragi.saved_project_search import SavedProjectSearch
    from super_rag.retrieval.answer_detail import AnswerDetailPreference
    from super_rag.retrieval.contracts.requirements import QuestionRequirementPlan


def continuation_identity(
    application: DocumentLibraryApplication,
    provider: SavedProjectSearch,
    question: str,
    detail: AnswerDetailPreference,
    lane_id: str,
    plan: QuestionRequirementPlan,
) -> PartialContinuationIdentity | None:
    semantic = application.semantic_pipeline_profile
    integrated = application.integrated_profile
    if not (
        semantic
        and integrated
        and plan.answer_contract_version
        and plan.answer_contract_digest
        and plan.answer_contract_review_digest
    ):
        return None
    gen = provider.generation
    return PartialContinuationIdentity(
        question_digest=text_digest(question),
        requested_answer_detail=detail,
        library_namespace_digest=canonical_digest({"chat": gen.manifest_digest}),
        access_scope_digest=canonical_digest(
            {"tenant_scope": "public", "allowed_access_scope": ["public"]}
        ),
        corpus_generation_id=gen.generation_id,
        corpus_manifest_digest=gen.manifest_digest,
        corpus_root_digest=gen.corpus_root_digest,
        application_profile_id=application.application_runtime_profile_id or integrated.profile_id,
        application_profile_digest=application.application_runtime_profile_digest
        or integrated.profile_digest,
        retrieval_profile_id=provider._profile.profile_id,
        evidence_lane_profile_id=lane_id,
        semantic_profile_id=semantic.profile_id,
        semantic_profile_digest=semantic.profile_digest,
        integrated_profile_id=integrated.profile_id,
        integrated_profile_digest=integrated.profile_digest,
        answer_contract_version=plan.answer_contract_version,
        answer_contract_digest=plan.answer_contract_digest,
        answer_contract_review_digest=plan.answer_contract_review_digest,
    )


def resume(
    db: RagiDatabase,
    provider: SavedProjectSearch,
    identity: PartialContinuationIdentity,
) -> tuple[PartialAnswerWorkingCheckpoint | None, tuple[str, ...]]:
    candidates = []
    evidence = {}
    for checkpoint in db.partial_answer_checkpoints(identity.discovery_key):
        prior = db.get_message(checkpoint.predecessor_message_id)
        if (
            db.session_is_deleted(prior.session_id)
            or prior.request_id != checkpoint.predecessor_request_id
            or prior.release_checkpoint_digest != checkpoint.predecessor_checkpoint_digest
            or not prior.project_scope
            or set(prior.project_scope.projects) != set(provider._projects)
        ):
            continue
        candidates.append(checkpoint)
        if identity != checkpoint.identity:
            continue
        citations = {item.evidence_id: item for item in prior.citations}
        provider.load_history_sources(citations)
        for binding in checkpoint.evidence_bindings:
            item = citations.get(binding.evidence_id)
            if (
                item
                and item.evidence_id in provider.history_states
                and item.content_digest == binding.content_digest
                and item.document_id == binding.document_id
                and item.source_leaf_id == binding.source_leaf_id
            ):
                evidence[item.evidence_id] = binding
    result = select_partial_continuation(
        candidates=tuple(candidates), current_identity=identity, current_evidence_by_id=evidence
    )
    reasons = tuple(dict.fromkeys(item.reason.value for item in result.decisions if item.reason))
    return result.selected, reasons


def checkpoint_for(
    message: ChatMessageView,
    identity: PartialContinuationIdentity,
    plan: QuestionRequirementPlan,
    prior: PartialAnswerWorkingCheckpoint | None,
) -> PartialAnswerWorkingCheckpoint | None:
    if not message.release_checkpoint_digest or not message.citations or not message.request_id:
        return None
    requirements = {f"R{i}": r.requirement_id for i, r in enumerate(plan.requirements, 1)}
    gaps = {alias for item in message.answer_shortfalls for alias in item.requirement_aliases}
    covered = tuple(value for alias, value in requirements.items() if gaps and alias not in gaps)
    missing = tuple(value for alias, value in requirements.items() if alias in gaps)
    depth = 1 if prior is None else prior.lineage_depth + 1
    if depth > PARTIAL_CONTINUATION_MAXIMUM_LINEAGE_DEPTH:
        return None
    if prior and not (
        set(message.evidence_ids) - {item.evidence_id for item in prior.evidence_bindings}
        or set(covered) - set(prior.covered_requirement_ids)
    ):
        return None
    return PartialAnswerWorkingCheckpoint.create(
        checkpoint_id=f"partial-checkpoint:{message.message_id}",
        discovery_key=identity.discovery_key,
        predecessor_message_id=message.message_id,
        predecessor_request_id=message.request_id,
        predecessor_run_id=message.job.result_id,
        predecessor_checkpoint_digest=message.release_checkpoint_digest,
        identity=identity,
        question_plan=plan,
        evidence_bindings=tuple(
            ContinuationEvidenceBinding(
                evidence_id=item.evidence_id,
                source_leaf_id=item.source_leaf_id,
                document_id=item.document_id,
                content_digest=item.content_digest,
                requirement_ids=covered,
            )
            for item in message.citations
        ),
        covered_requirement_ids=covered,
        unresolved_requirement_ids=missing,
        shortfall_ids=tuple(item.shortfall_id for item in message.answer_shortfalls),
        corrective_retrieval_count=message.corrective_retrieval_count,
        lineage_depth=depth,
        created_at=message.job.updated_at,
    )
