"""Safe, typed progress updates for interactive question execution."""

from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class QuestionProgressStage(StrEnum):
    waiting_for_time_extension = "waiting_for_time_extension"
    understanding_question = "understanding_question"
    checking_exact_answer = "checking_exact_answer"
    discovering_structure = "discovering_structure"
    planning_requirements = "planning_requirements"
    reviewing_answer_contract = "reviewing_answer_contract"
    checking_memory = "checking_memory"
    exploring_graph = "exploring_graph"
    searching_documents = "searching_documents"
    searching_requirements = "searching_requirements"
    embedding_queries = "embedding_queries"
    searching_dense_index = "searching_dense_index"
    fusing_retrieval = "fusing_retrieval"
    reranking_evidence = "reranking_evidence"
    validating_sources = "validating_sources"
    checking_evidence = "checking_evidence"
    checking_coverage = "checking_coverage"
    assessing_relevance = "assessing_relevance"
    recovering_structural_context = "recovering_structural_context"
    following_document_references = "following_document_references"
    corrective_retrieval = "corrective_retrieval"
    choosing_reading_strategy = "choosing_reading_strategy"
    reading_document_scopes = "reading_document_scopes"
    consolidating_findings = "consolidating_findings"
    producing_answer = "producing_answer"
    extracting_claims = "extracting_claims"
    interpreting_figure = "interpreting_figure"
    assembling_evidence_pack = "assembling_evidence_pack"
    composing_answer = "composing_answer"
    checking_factual_support = "checking_factual_support"
    checking_usefulness = "checking_usefulness"
    revising_answer = "revising_answer"
    final_checks = "final_checks"
    checking_answer = "checking_answer"
    verifying_quality = "verifying_quality"
    publishing_memory = "publishing_memory"
    providing_response = "providing_response"


class QuestionProgressStatus(StrEnum):
    started = "started"
    completed = "completed"
    skipped = "skipped"
    failed = "failed"
    cancelled = "cancelled"


class QuestionResearchComponent(BaseModel):
    """One bounded answer requirement that is safe to show while RAGI works."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str = Field(min_length=1, max_length=2_000)
    evidence_needed: str | None = Field(default=None, min_length=1, max_length=2_000)


class QuestionWorkingContext(BaseModel):
    """Reviewed question interpretation exposed only for progress presentation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    user_goal: str = Field(min_length=1, max_length=4_000)
    answer_shape: str = Field(min_length=1, max_length=4_000)
    scope_and_depth: str | None = Field(default=None, min_length=1, max_length=4_000)
    research_components: tuple[QuestionResearchComponent, ...] = Field(max_length=8)
    retrieval_components: tuple[QuestionResearchComponent, ...] = Field(
        default_factory=tuple,
        max_length=8,
        exclude_if=lambda value: not value,
    )


class QuestionProgressUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    stage: QuestionProgressStage
    status: QuestionProgressStatus
    safe_message: str = Field(min_length=1, max_length=300)
    working_context: QuestionWorkingContext | None = None


QuestionProgressCallback = Callable[[QuestionProgressUpdate], None]


def question_progress_event_type(update: QuestionProgressUpdate) -> str:
    return f"chat_progress:{update.stage.value}:{update.status.value}"


def parse_question_progress_event_type(
    event_type: str,
) -> tuple[QuestionProgressStage, QuestionProgressStatus] | None:
    parts = event_type.split(":")
    if len(parts) != 3 or parts[0] != "chat_progress":
        return None
    try:
        return QuestionProgressStage(parts[1]), QuestionProgressStatus(parts[2])
    except ValueError:
        return None


def report_question_progress(
    callback: QuestionProgressCallback | None,
    *,
    stage: QuestionProgressStage,
    status: QuestionProgressStatus,
    safe_message: str,
    working_context: QuestionWorkingContext | None = None,
    working_context_factory: Callable[[], QuestionWorkingContext | None] | None = None,
) -> None:
    """Report observational UI progress without changing the question outcome."""

    if callback is None:
        return
    projected_context = working_context
    if projected_context is None and working_context_factory is not None:
        try:
            projected_context = working_context_factory()
        except Exception:
            # The working context is display-only. Its projection must remain
            # independent of both the safe activity event and answer production.
            projected_context = None
    try:
        callback(
            QuestionProgressUpdate(
                stage=stage,
                status=status,
                safe_message=safe_message,
                working_context=projected_context,
            )
        )
    except Exception:
        # Progress is deliberately fail-soft: a display/storage fault must not make
        # a source-grounded answer fail or alter its terminal outcome.
        return


__all__ = [
    "QuestionProgressCallback",
    "QuestionProgressStage",
    "QuestionProgressStatus",
    "QuestionProgressUpdate",
    "QuestionResearchComponent",
    "QuestionWorkingContext",
    "parse_question_progress_event_type",
    "question_progress_event_type",
    "report_question_progress",
]
