"""Shared reviewed-plan entry point and progress for working and saved topics."""

from __future__ import annotations

from typing import TYPE_CHECKING

from super_rag.retrieval.semantic_capabilities import SemanticQuestionPlanner
from super_rag.runtime.progress import (
    QuestionProgressStage,
    QuestionProgressStatus,
    QuestionResearchComponent,
    QuestionWorkingContext,
    report_question_progress,
)

if TYPE_CHECKING:
    from threading import Event

    from super_rag.retrieval.answer_detail import AnswerDetailPreference
    from super_rag.retrieval.contracts.requirements import QuestionRequirementPlan
    from super_rag.retrieval.query_planning import StructureDiscoveryRecord
    from super_rag.runtime.progress import QuestionProgressCallback
    from super_rag.semantic.profiles import SemanticPipelineSession


def create_semantic_question_planner(
    session: SemanticPipelineSession,
    cancellation: Event,
) -> SemanticQuestionPlanner:
    return SemanticQuestionPlanner(
        session.runtime,
        limits=session.profile.workload_limits,
        cancellation=cancellation,
        answer_detail_policy_bundle=session.profile.answer_detail_policy_bundle,
    )


def plan_reviewed_question(
    planner: SemanticQuestionPlanner,
    *,
    user_query: str,
    request_id: str,
    structure_records: tuple[StructureDiscoveryRecord, ...],
    corpus_document_ids: tuple[str, ...],
    corpus_document_names: tuple[str, ...],
    requested_answer_detail: AnswerDetailPreference,
    progress: QuestionProgressCallback | None,
) -> QuestionRequirementPlan:
    """Run the semantic planner with the route's pinned structure and document bindings."""

    report_question_progress(
        progress,
        stage=QuestionProgressStage.reviewing_answer_contract,
        status=QuestionProgressStatus.started,
        safe_message="Drafting and independently reviewing the answer scope.",
    )
    return planner.plan(
        user_query=user_query,
        request_id=request_id,
        structure_records=structure_records,
        corpus_document_ids=corpus_document_ids,
        corpus_document_names=corpus_document_names,
        requested_answer_detail=requested_answer_detail,
    )


def report_question_plan(
    progress: QuestionProgressCallback | None,
    *,
    plan: QuestionRequirementPlan | None,
    status: QuestionProgressStatus,
    safe_message: str | None = None,
) -> None:
    if safe_message is None:
        if plan is None:
            safe_message = "Question planning ended with a safe terminal decision."
        else:
            requirements = len(plan.requirements)
            searches = len(plan.retrieval_obligations)
            requirement_label = "requirement" if requirements == 1 else "requirements"
            search_label = "search" if searches == 1 else "searches"
            evidence_searches = f" and {searches} evidence {search_label}" if searches else ""
            safe_message = f"Planned {requirements} answer {requirement_label}{evidence_searches}."
    report_question_progress(
        progress,
        stage=QuestionProgressStage.planning_requirements,
        status=status,
        safe_message=safe_message,
        working_context_factory=(lambda: _working_context(plan)) if plan is not None else None,
    )


def _working_context(plan: QuestionRequirementPlan) -> QuestionWorkingContext:
    """Project validated plan fields into a bounded display-only record."""

    answer_shape = plan.answer_shape.strip() or "Answer grounded in the selected sources."
    user_goal = (plan.user_goal or "").strip() or f"Answer the question as {answer_shape.rstrip('.')}."
    components: list[QuestionResearchComponent] = []
    for requirement in plan.requirements:
        label = requirement.requested_value.strip()
        if not label:
            continue
        evidence_needed = requirement.planning.evidence_needed if requirement.planning else None
        components.append(QuestionResearchComponent(
            label=label, evidence_needed=(evidence_needed or "").strip() or None,
        ))
        if len(components) == 8:
            break
    retrieval = tuple(
        QuestionResearchComponent(
            label=(obligation.question_anchor or "").strip() or obligation.evidence_need.strip(),
            evidence_needed=obligation.completion_criterion.strip() or None,
        )
        for obligation in plan.retrieval_obligations
        if obligation.evidence_need.strip()
    )
    return QuestionWorkingContext(
        user_goal=user_goal[:4_000],
        answer_shape=answer_shape,
        scope_and_depth=(plan.scope_and_depth or "").strip() or None,
        research_components=tuple(components),
        retrieval_components=retrieval,
    )
