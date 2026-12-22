"""Shared deterministic runner that owns online RAG authority."""

from __future__ import annotations

import json
import logging
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from itertools import zip_longest
from time import perf_counter_ns
from typing import Any, Protocol, cast

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

from super_rag.retrieval import linked_answer
from super_rag.retrieval.admission import (
    AccessClass,
    EvidenceAdmissionReport,
    RequestAdmissionPolicy,
    SourceAuthority,
    SourcePolicyRecord,
    admit_retrieval_candidates,
)
from super_rag.retrieval.answer_detail import (
    AdaptiveContextMode,
    AnswerDetailPreference,
    SourceScopeEvidenceDossier,
    SourceScopeWorkItem,
    stable_join_scope_dossiers,
)
from super_rag.retrieval.answer_pipeline import (
    BoundedAnswerRepairer,
    DisclosureDecisionRecord,
    DisclosurePolicy,
    DisclosureStatus,
    DisclosureTracker,
    FinalAnswerArtifacts,
    IncompleteRequirementGroundingError,
    ProvisionalPostDraftArtifacts,
    ReaderVariant,
    SemanticAnswerReviewer,
    SemanticRequirementGrounder,
    build_provisional_post_draft_answer,
    finalize_answer,
)
from super_rag.retrieval.claim_verification import ClaimEvidence
from super_rag.retrieval.contracts import (
    CanonicalRequest,
    CanonicalRun,
    CanonicalTerminalStatus,
    CoverageStatus,
    DocumentRetrievalScope,
    EvidenceSet,
    GenerationRef,
    PlanHop,
    QuestionRequirementPlan,
    ReasoningPlan,
    ReferencedFigureObservation,
    RepresentationKind,
    RequestRoute,
    RetrievalCandidate,
    RetrievalLane,
    SourceLeafRef,
    SufficiencyStatus,
    TerminalOutcome,
    TerminalOutcomeKind,
    VerifiedClaimGraph,
    canonical_digest,
    text_digest,
)
from super_rag.retrieval.contracts.requirements import (
    RequirementAmbiguity,
    RequirementKind,
    RequirementTaskRole,
    RetrievalObligationMateriality,
)
from super_rag.retrieval.evidence_budget import EvidenceInputSizeError
from super_rag.retrieval.evidence_limitations import (
    COMPLETE_DOCUMENT_SCOPE_LIMITATION,
    merge_evidence_limitations,
)
from super_rag.retrieval.internal_reference_contracts import (
    ReferenceMentionSpan,
    ReferenceRecoveryDiagnostic,
    ReferenceRecoveryReason,
    ReferenceRecoveryStage,
    ReferenceResolutionDecision,
    ReferenceResolutionRequest,
    ReferenceTraversalPolicy,
    SemanticReferenceProposal,
)
from super_rag.retrieval.passage_search import PassageDecision, linked_priority
from super_rag.retrieval.post_draft_audit import audit_post_draft_answer
from super_rag.retrieval.post_draft_engine import PostDraftVerificationEngine
from super_rag.retrieval.post_draft_verification import (
    PostDraftAnswerOutcome,
    PostDraftSurvivalPolicy,
)
from super_rag.retrieval.query_planning import (
    evidence_requirements_from_question_plan,
    reasoning_plan_from_requirements,
)
from super_rag.retrieval.query_temporality import classify_temporal_query_scope
from super_rag.retrieval.reference_following import ReferenceFollowResult
from super_rag.retrieval.referenced_figure_dispatch import (
    ReferencedFigureDispatchBatch,
    ReferencedFigureDispatchBatchStatus,
)
from super_rag.retrieval.referenced_figure_observation_adapter import (
    ReferencedFigureObservationAdapterResult,
    adapt_referenced_figure_dispatch,
)
from super_rag.retrieval.referenced_figure_trace import (
    ReferencedFigureLifecycleTraceEvent,
    ReferencedFigureLifecycleTraceSink,
    ReferencedFigureObservationAdmissionTracePayload,
    ReferencedFigureTraceAdmission,
    ReferencedFigureTraceAdmissionDecision,
    ReferencedFigureTraceBatchStatus,
)
from super_rag.retrieval.relation_scope_proof import (
    RelationScopeProofAssessor,
    RelationScopeReduction,
    reduce_relation_scope_proof,
    validate_relation_scope_proposal,
)
from super_rag.retrieval.representations import RepresentationArtifact
from super_rag.retrieval.requirement_planning import revalidate_requirement_grounding
from super_rag.retrieval.scalar_conflicts import (
    ScalarConflictReason,
    ScalarConflictReport,
    detect_scalar_revision_conflicts,
)
from super_rag.retrieval.semantic_answer_slice import (
    CheckpointRecoveryFailureCategory,
    CheckpointRecoveryStage,
    MaterialAnswerRequirementCoverage,
    SemanticAnswerRejectedError,
    SemanticAnswerRequirement,
    SemanticAnswerRequirementCoverage,
    SemanticAnswerSlice,
    SemanticAnswerSliceEvidence,
    SemanticReleaseCheckpoint,
    SemanticUsefulnessActionError,
    SemanticVerticalAnswer,
)
from super_rag.retrieval.semantic_capabilities import (
    SemanticEvidenceClosureError,
    SemanticReferenceContextProposal,
    explicit_reference_label,
)
from super_rag.retrieval.semantic_control import (
    SemanticGroundingCancelledError,
    SemanticGroundingControl,
)
from super_rag.retrieval.source_bound_spans import SourceBoundEvidenceSpan
from super_rag.retrieval.structural_context import (
    StructuralContextRecoveryPolicy,
    StructuralContextRecoveryRecord,
    StructuralContextRecoveryRequest,
    StructuralDirection,
)
from super_rag.retrieval.sufficiency import (
    AnswerabilityIssue,
    AnswerDisposition,
    ContradictionRecord,
    CoverageReport,
    EvidenceRequirement,
    FollowUpProposal,
    FollowUpProposer,
    MaterialRequirementCoverageFinding,
    RequirementCoverageState,
    SemanticRequirementCoverageFinding,
    SemanticRequirementCoverageState,
    SemanticSufficiencyAssessor,
    SufficiencyDecision,
    assess_coverage,
    decide_sufficiency,
    requirements_from_plan,
    validate_follow_up,
)
from super_rag.retrieval.temporal_conflicts import (
    TemporalConflictLedger,
    build_temporal_conflict_ledger,
)
from super_rag.runtime import passage_review
from super_rag.runtime.budget import (
    BudgetExhaustedError,
    BudgetLedger,
    RequestBudget,
    RunnerStage,
)
from super_rag.runtime.progress import (
    QuestionProgressCallback,
    QuestionProgressStage,
    QuestionProgressStatus,
    report_question_progress,
)
from super_rag.runtime.protocols import (
    AdmissionGate,
    AnswerAuditor,
    AnswerPlanner,
    AnswerWriter,
    ClaimBuilder,
    ClaimVerifier,
    ContextCompiler,
    CoverageAssessor,
    DisclosureGate,
    Planner,
    RequestValidator,
    RuntimeStageContext,
    RuntimeStageResult,
    SufficiencyAssessor,
)
from super_rag.runtime.providers import (
    AdaptedProviderResult,
    ProviderCandidate,
    ProviderExecutionError,
    adapt_provider_observation,
)
from super_rag.runtime.settings import EffectiveConfiguration, SettingSpec, resolve_settings
from super_rag.runtime.state import (
    RunnerCheckpoint,
    RunnerEvent,
    RunnerSnapshot,
    RunnerState,
    apply_transition,
    new_snapshot,
    terminal_state_for_outcome,
)
from super_rag.runtime.time_extension import QuestionTimeExtension
from super_rag.semantic.concurrency import (
    SERIAL_SCOPE_CONCURRENCY_POLICY,
    SemanticBranchStatus,
    SemanticConcurrencyPolicy,
    SemanticWaveDisposition,
    build_scope_wave,
    execute_scope_wave,
)
from super_rag.semantic.contracts import SemanticTaskKind
from super_rag.semantic.providers import SemanticProviderUnavailableError, provider_failure_message
from super_rag.semantic.runtime import (
    SemanticBudgetExceededError,
    SemanticCancellationError,
    SemanticInvalidOutputError,
    SemanticPreDispatchRejectedError,
)

LOGGER = logging.getLogger(__name__)

INTERNAL_REFERENCE_EVIDENCE_LIMITATION = (
    "One cross-reference in the document could not be checked. This answer is based "
    "on the source passages listed above, but may omit relevant context from that "
    "referenced section."
)


class _AllProvidersUnavailableError(RuntimeError):
    """Retain safe provider exception types when every retrieval lane fails."""

    def __init__(self, failures: dict[str, str]) -> None:
        super().__init__("all retrieval providers failed")
        self.failures = dict(sorted(failures.items()))


class _CorrectiveRetrievalFailedError(RuntimeError):
    """Every provider failed at least one required query in a corrective wave."""


class RunnerRoute(StrEnum):
    rag = "rag"
    unsupported = "unsupported"
    unsafe = "unsafe"


def _usefulness_terminal_kind(action: str) -> TerminalOutcomeKind:
    if action == "clarify_scope":
        return TerminalOutcomeKind.clarification_required
    if action == "verification_incomplete":
        return TerminalOutcomeKind.processing_limited
    return TerminalOutcomeKind.insufficient_evidence


def _search_interruption(
    error: SemanticProviderUnavailableError | SemanticBudgetExceededError | TimeoutError,
) -> CheckpointRecoveryFailureCategory:
    if isinstance(error, SemanticProviderUnavailableError):
        return CheckpointRecoveryFailureCategory.provider_unavailable
    if isinstance(error, (BudgetExhaustedError, SemanticBudgetExceededError)):
        return CheckpointRecoveryFailureCategory.budget_exhausted
    return CheckpointRecoveryFailureCategory.timeout


def _unapproved_search_outcome(
    failure: CheckpointRecoveryFailureCategory, status: str,
) -> tuple[TerminalOutcomeKind, str]:
    """Classify an unfinished evidence search without disclosing a rejected draft."""
    category = CheckpointRecoveryFailureCategory
    if failure == category.budget_exhausted:
        return (
            TerminalOutcomeKind.processing_limited,
            "The processing limit was reached before I could verify the answer.",
        )
    if failure == category.timeout:
        return TerminalOutcomeKind.timeout, "The additional evidence check timed out."
    if failure in {category.provider_unavailable, category.corrective_retrieval_failed}:
        return TerminalOutcomeKind.provider_unavailable, "The additional evidence check failed."
    if failure == category.semantic_closure and status == "still_insufficient":
        return (
            TerminalOutcomeKind.insufficient_evidence,
            "The additional passages were insufficient to verify an answer.",
        )
    raise SemanticAnswerRejectedError("post-draft recovery has no release checkpoint")


def _semantic_budget_failure(
    error: SemanticBudgetExceededError,
) -> tuple[str, str]:
    """Preserve the exact exhausted semantic resource at the product boundary."""

    detail = str(error)
    mappings = (
        ("wall-time", "The semantic wall-time budget was exhausted.", "wall_time"),
        ("completed-call", "The semantic completed-call budget was exhausted.", "completed_calls"),
        ("failed-attempt", "The semantic failed-attempt budget was exhausted.", "failed_attempts"),
        ("attempt budget", "The semantic attempt budget was exhausted.", "attempts"),
        ("input-token", "The semantic input-token budget was exhausted.", "input_tokens"),
        ("output-token", "The semantic output-token budget was exhausted.", "output_tokens"),
    )
    for marker, message, code in mappings:
        if marker in detail:
            return message, f"semantic_budget_{code}_exhausted"
    return "The semantic processing budget was exhausted.", "semantic_budget_exhausted"


def _scoped_complete_inventory(provider_diagnostics: dict[str, object]) -> dict[str, set[str]]:
    """Union required leaves across observations; an unresolved target stays unresolved."""
    inventory: dict[str, set[str]] = {}
    invalid: set[str] = set()
    pending: list[object] = [provider_diagnostics]
    while pending:
        current = pending.pop()
        if isinstance(current, dict):
            scopes = current.get("complete_document_scope_by_document")
            if isinstance(scopes, dict):
                for doc, leaves in scopes.items():
                    if not isinstance(doc, str) or not doc:
                        continue
                    inventory.setdefault(doc, set())
                    if not isinstance(leaves, list) or not leaves or any(not isinstance(x, str) or not x for x in leaves):
                        invalid.add(doc)
                    else:
                        inventory[doc].update(leaves)
            pending.extend(current.values())
        elif isinstance(current, (tuple, list)):
            pending.extend(current)
    return {doc: (set() if doc in invalid else leaves) for doc, leaves in inventory.items()}


def _verified_complete_document_ids(
    provider_diagnostics: dict[str, object], supplied_leaf_ids: frozenset[str],
) -> tuple[str, ...]:
    return tuple(sorted(doc for doc, leaves in _scoped_complete_inventory(provider_diagnostics).items()
                        if leaves and leaves <= supplied_leaf_ids))


def _incomplete_pdf_evidence_documents(
    provider_diagnostics: dict[str, object], evidence_document_ids: set[str],
) -> tuple[str, ...]:
    documents: set[str] = set()
    pending: list[object] = [provider_diagnostics]
    while pending:
        current = pending.pop()
        if isinstance(current, dict):
            coverage = current.get("incomplete_pdf_pages_by_document")
            if isinstance(coverage, dict):
                documents.update(evidence_document_ids.intersection(coverage))
            pending.extend(current.values())
        elif isinstance(current, (list, tuple)):
            pending.extend(current)
    return tuple(sorted(documents))


def _complete_document_scope_was_admitted(
    provider_diagnostics: dict[str, object],
    *,
    supplied_leaf_ids: frozenset[str],
) -> bool:
    """Require every declared complete-envelope leaf to survive into supplied evidence."""

    complete_leaf_ids: set[str] = set()
    pending: list[object] = [provider_diagnostics]
    while pending:
        current = pending.pop()
        if isinstance(current, dict):
            scope_items = current.get("complete_document_scope_leaf_ids")
            if isinstance(scope_items, list) and scope_items:
                if any(not isinstance(item, str) or not item for item in scope_items):
                    return False
                complete_leaf_ids.update(scope_items)
            pending.extend(current.values())
        elif isinstance(current, (list, tuple)):
            pending.extend(current)
    return bool(complete_leaf_ids) and complete_leaf_ids <= supplied_leaf_ids


def _effective_semantic_retrieval_scope(
    requested_scope: DocumentRetrievalScope,
    provider_diagnostics: dict[str, object],
    *,
    supplied_leaf_ids: frozenset[str],
) -> DocumentRetrievalScope:
    """Use complete-document synthesis rules only for an admitted full envelope."""

    if (
        requested_scope == DocumentRetrievalScope.document_complete
        and not _complete_document_scope_was_admitted(
            provider_diagnostics, supplied_leaf_ids=supplied_leaf_ids,
        )
    ):
        return DocumentRetrievalScope.focused
    return requested_scope


def _semantic_assessment_plan(
    plan: ReasoningPlan,
    provider_diagnostics: dict[str, object],
    *,
    supplied_leaf_ids: frozenset[str],
    omitted_evidence_count: int,
) -> ReasoningPlan:
    """Describe supplied evidence without changing the requested reasoning plan."""

    if _scoped_complete_inventory(provider_diagnostics):
        return plan.model_copy(update={
            "retrieval_scope": DocumentRetrievalScope.focused,
            "complete_document_ids": _verified_complete_document_ids(provider_diagnostics, supplied_leaf_ids),
        })
    scope = _effective_semantic_retrieval_scope(
        plan.retrieval_scope, provider_diagnostics, supplied_leaf_ids=supplied_leaf_ids,
    )
    if scope == DocumentRetrievalScope.document_complete and omitted_evidence_count:
        scope = DocumentRetrievalScope.focused
    return (
        plan if scope == plan.retrieval_scope and not plan.complete_document_ids
        else plan.model_copy(update={"retrieval_scope": scope, "complete_document_ids": ()})
    )


class RetrievalObservationProtocol(Protocol):
    provider_name: str
    source_leaves: tuple[SourceLeafRef, ...]
    answer_text: str
    diagnostics: dict[str, Any]
    returned_text_by_evidence_id: dict[str, str]
    source_policy_records: tuple[SourcePolicyRecord, ...]
    retrieval_context: tuple[RepresentationArtifact, ...]
    candidate_source_leaf_ids: tuple[str, ...]
    candidate_representation_id_by_source_leaf_id: dict[str, str]


class RuntimeRetrievalProvider(Protocol):
    name: str

    def retrieve(
        self,
        query: str,
        *,
        generation: GenerationRef,
    ) -> RetrievalObservationProtocol: ...


class ReferencedFigureDispatcher(Protocol):
    """Run the authenticated pre-sufficiency figure-reading stage."""

    def __call__(
        self,
        *,
        request_id: str,
        question: str,
        requirement_plan: QuestionRequirementPlan,
        active_generation_id: str,
        cancellation: threading.Event,
    ) -> ReferencedFigureDispatchBatch: ...


def _content_safe_referenced_figure_dispatch_diagnostic(
    batch: ReferencedFigureDispatchBatch,
) -> dict[str, object]:
    """Summarize dispatch without persisting prompts, model text, or observations."""

    shortlist = batch.shortlist_outcome
    return {
        "schema_version": "ragi.referenced-figure-dispatch-diagnostic.v1",
        "request_id": batch.request_id,
        "active_generation_id": batch.active_generation_id,
        "status": batch.status.value,
        "limitation_code": batch.limitation_code,
        "shortlist_status": shortlist.status.value if shortlist is not None else None,
        "selected_candidate_ids": (
            list(shortlist.selected_candidate_ids) if shortlist is not None else []
        ),
        "reads": [
            {
                "ordinal": read.ordinal,
                "status": read.status.value,
                "candidate_ids": list(read.selected_image.candidate_ids),
                "document_raw_digest": read.document_raw_digest,
                "figure_element_id": read.figure_element_id,
                "caption_element_id": read.caption_element_id,
                "caption_content_digest": read.caption_content_digest,
                "image_sha256": read.image_sha256,
                "asset_id": read.asset_id,
                "runtime_invoke_count": read.runtime_invoke_count,
                "attempt_count": read.attempt_count,
                "output_digest": read.output_digest,
                "invocation_digest": read.invocation_digest,
                "response_validated": read.response is not None,
                "limitation_code": read.limitation_code,
            }
            for read in batch.reads
        ],
    }


class CancellationToken:
    def __init__(self, cancelled: bool = False) -> None:
        self._event = threading.Event()
        self.time_extension: QuestionTimeExtension | None = None
        self._deadline_expired = False
        if cancelled:
            self._event.set()

    def active_clock_ns(self) -> int:
        return self.time_extension.active_clock_ns() if self.time_extension else perf_counter_ns()

    def cancel(self) -> None:
        self._event.set()

    def expire(self) -> None:
        """Stop cooperative work while preserving timeout as the terminal reason."""
        self._deadline_expired = True
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def deadline_expired(self) -> bool:
        return self._deadline_expired

    @property
    def event(self) -> threading.Event:
        """Expose the shared event to provider adapters without duplicating state."""

        return self._event


def _retrieval_window(ledger: BudgetLedger, cancellation: CancellationToken) -> tuple[int, int | None]:
    available = ledger.available_for(RunnerStage.retrieval)
    hard_limit = ledger.budget.stage_limits_ms.get(RunnerStage.retrieval)
    if hard_limit is not None:
        hard_limit -= ledger.consumed_by_stage.get(RunnerStage.retrieval, 0)
    extension = cancellation.time_extension
    if available <= 0 and hard_limit != 0 and extension is not None:
        if not extension.allow_search(extension.search_clock()):
            raise TimeoutError("request cancelled while waiting for additional search time")
        available = ledger.available_for(RunnerStage.retrieval)
    if available <= 0:
        raise BudgetExhaustedError("no retrieval budget remains outside synthesis reserve")
    return available, hard_limit


def _wait_for_retrieval(
    futures: tuple[Future[AdaptedProviderResult], ...], available_ms: int, cancellation: CancellationToken,
    hard_limit_ms: int | None = None,
) -> tuple[set[Future[AdaptedProviderResult]], set[Future[AdaptedProviderResult]]]:
    extension = cancellation.time_extension
    seconds = available_ms / 1_000
    if extension is None:
        return wait(futures, timeout=max(0.001, seconds))
    deadline = extension.search_clock() + seconds
    hard_deadline = None if hard_limit_ms is None else extension.active_clock_ns() + hard_limit_ms * 1_000_000
    while not cancellation.cancelled:
        remaining = deadline - extension.search_clock()
        if hard_deadline is not None:
            hard_remaining = (hard_deadline - extension.active_clock_ns()) / 1_000_000_000
            if hard_remaining <= 0:
                break
            remaining = min(remaining, hard_remaining)
        done, pending = wait(futures, timeout=max(0, min(remaining, 1.0)))
        if not pending or (remaining <= 0 and not extension.allow_search(deadline)):
            return done, pending
    return wait(futures, timeout=0)


def _charge_completed_searches(
    ledger: BudgetLedger, done: set[Future[AdaptedProviderResult]]
) -> BudgetExhaustedError | None:
    """Count known work before inspecting failures, preserving the original terminal reason."""
    charged = sum(
        future.result().charged_duration_ms
        for future in done
        if not future.cancelled() and future.exception() is None
    )
    try:
        ledger.charge_attempt(RunnerStage.retrieval, charged)
    except BudgetExhaustedError as exc:
        # A simultaneous identity failure or cancellation must remain visible.
        return exc
    return None


_MATERIALITY_TERM = re.compile(r"[\w'-]+", re.UNICODE)
_TEMPORAL_AUDIT_DIAGNOSTIC = "authenticated_temporal_conflict_audit"


class RequirementMaterialityRegistration(BaseModel):
    """Operator-registered query terms for one known plan requirement."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    requirement_id: str = Field(min_length=1, max_length=300)
    required_terms: frozenset[str] = Field(min_length=1, max_length=30)

    @field_validator("required_terms", mode="after")
    @classmethod
    def _normalize_terms(cls, value: frozenset[str]) -> frozenset[str]:
        normalized = frozenset(term.casefold().strip() for term in value)
        if any(not term or _MATERIALITY_TERM.fullmatch(term) is None for term in normalized):
            raise ValueError("materiality terms must be non-empty lexical tokens")
        if len(normalized) != len(value):
            raise ValueError("materiality terms must be unique after normalization")
        return normalized


class AuthenticatedTemporalConflictPolicy(BaseModel):
    """Disabled-by-default contract for deterministic revision handling."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = False
    query_time: AwareDatetime | None = None
    materiality: tuple[RequirementMaterialityRegistration, ...] = Field(
        default=(),
        max_length=100,
    )
    policy_version: str = Field(
        default="authenticated-scalar-temporal.v1",
        min_length=1,
        max_length=200,
    )

    @field_validator("query_time", mode="after")
    @classmethod
    def _normalize_query_time(cls, value: datetime | None) -> datetime | None:
        return value.astimezone(UTC) if value is not None else None

    @model_validator(mode="after")
    def _validate_activation_contract(self) -> AuthenticatedTemporalConflictPolicy:
        if not self.enabled:
            if self.query_time is not None or self.materiality:
                raise ValueError("disabled temporal policy cannot carry active configuration")
            return self
        if self.query_time is None:
            raise ValueError("enabled temporal policy requires an explicit query time")
        if not self.materiality:
            raise ValueError("enabled temporal policy requires materiality registrations")
        requirement_ids = tuple(item.requirement_id for item in self.materiality)
        if len(requirement_ids) != len(set(requirement_ids)):
            raise ValueError("temporal policy contains duplicate requirement registrations")
        return self


class AuthenticatedTemporalConflictAudit(BaseModel):
    """Typed detector and decision artifacts for one executor evidence view."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    policy_version: str = Field(min_length=1, max_length=200)
    scalar_reports: tuple[ScalarConflictReport, ...]
    ledger: TemporalConflictLedger
    active_evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class RunnerRequest:
    request_id: str
    user_query: str
    generation: GenerationRef
    route: RunnerRoute = RunnerRoute.rag
    budget: RequestBudget = field(default_factory=RequestBudget)
    policy_version: str = "super-rag-runner.v1"
    configured_settings: dict[str, Any] = field(default_factory=dict)
    cancellation: CancellationToken = field(default_factory=CancellationToken)
    allowed_access_classes: frozenset[AccessClass] = frozenset({AccessClass.public})
    allowed_document_ids: frozenset[str] = frozenset()
    minimum_source_authority: SourceAuthority = SourceAuthority.secondary
    allow_unverified_extraction: bool = False
    minimum_query_term_overlap: float = 0.2
    reader_profile_id: str = "reader:deterministic-extractive.v1"
    context_budget_chars: int = 50_000
    subject_key: str | None = None
    tenant_scope: str = "public"
    disclosure_policy: DisclosurePolicy = field(default_factory=DisclosurePolicy)
    temporal_conflict_policy: AuthenticatedTemporalConflictPolicy = field(
        default_factory=AuthenticatedTemporalConflictPolicy
    )
    question_requirement_plan: QuestionRequirementPlan | None = None
    authenticated_navigation_document_ids: frozenset[str] = frozenset()
    navigation_generation_id: str | None = None
    allowed_access_scope: frozenset[str] = frozenset({"public"})
    pinned_scope_digest: str | None = None
    planning_terminal_kind: TerminalOutcomeKind | None = None
    planning_terminal_message: str | None = None
    planning_terminal_diagnostic: str | None = None
    semantic_pipeline_profile_id: str | None = None
    context_disclosure_policy_digest: str | None = None
    provider_identity_digest: str | None = None
    maximum_decomposed_scopes: int = 1
    semantic_concurrency_policy: SemanticConcurrencyPolicy | None = None
    semantic_concurrency_limit: int = 1
    semantic_authoritative: bool = False
    allow_qualified_unresolved_answers: bool = False
    allow_search_shortcuts: bool = True
    passage_informed_search: bool = False
    passage_fresh_enabled: bool = True
    passage_evidence_limit: int | None = None


@dataclass(frozen=True)
class _AdmittedRound:
    source_leaves: tuple[SourceLeafRef, ...]
    candidates: tuple[ProviderCandidate, ...]
    canonical_candidates: tuple[RetrievalCandidate, ...]
    answer_text: str
    returned_texts: dict[str, str]
    source_policy_records: tuple[SourcePolicyRecord, ...]
    admission_report: EvidenceAdmissionReport
    evidence: EvidenceSet
    context: RuntimeStageContext
    retrieval_context: tuple[RepresentationArtifact, ...]


class DeterministicRunResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    terminal_outcome: TerminalOutcome
    canonical_run: CanonicalRun | None
    snapshot: RunnerSnapshot
    events: tuple[RunnerEvent, ...]
    checkpoints: tuple[RunnerCheckpoint, ...]
    candidates: tuple[ProviderCandidate, ...]
    provider_diagnostics: dict[str, Any] = Field(default_factory=dict)
    effective_configuration: EffectiveConfiguration
    verified_claim_graph: VerifiedClaimGraph | None = None
    final_answer_artifacts: FinalAnswerArtifacts | None = None
    question_requirement_plan: QuestionRequirementPlan | None = None
    semantic_answer: SemanticVerticalAnswer | None = None
    semantic_disclosure: DisclosureDecisionRecord | None = None
    semantic_evidence_id_by_alias: dict[str, str] = Field(default_factory=dict)

    @property
    def admitted_evidence_ids(self) -> list[str]:
        if self.canonical_run is None:
            return []
        return self.canonical_run.evidence.evidence_ids

    @property
    def temporal_conflict_audit(self) -> AuthenticatedTemporalConflictAudit | None:
        payload = self.provider_diagnostics.get(_TEMPORAL_AUDIT_DIAGNOSTIC)
        if payload is None:
            return None
        return AuthenticatedTemporalConflictAudit.model_validate(payload)


class _ReferenceStage:
    """Deterministically validates stage inputs and emits a content identity."""

    def __init__(self, name: str, *, charged_duration_ms: int = 1) -> None:
        self.name = name
        self.charged_duration_ms = charged_duration_ms

    def run(self, context: RuntimeStageContext) -> RuntimeStageResult:
        artifact_digest = canonical_digest(context.model_dump(mode="json"))
        return RuntimeStageResult(
            stage_name=self.name,
            artifact_ids=(f"{self.name}:{artifact_digest.removeprefix('sha256:')[:32]}",),
            charged_duration_ms=self.charged_duration_ms,
            diagnostics={"implementation": "deterministic_reference"},
        )


@dataclass(frozen=True)
class RunnerStages:
    request_validator: RequestValidator = field(
        default_factory=lambda: _ReferenceStage("request_validation")
    )
    planner: Planner = field(default_factory=lambda: _ReferenceStage("planning"))
    admission_gate: AdmissionGate = field(default_factory=lambda: _ReferenceStage("admission"))
    coverage_assessor: CoverageAssessor = field(default_factory=lambda: _ReferenceStage("coverage"))
    sufficiency_assessor: SufficiencyAssessor = field(
        default_factory=lambda: _ReferenceStage("sufficiency")
    )
    claim_builder: ClaimBuilder = field(default_factory=lambda: _ReferenceStage("claim_building"))
    claim_verifier: ClaimVerifier = field(
        default_factory=lambda: _ReferenceStage("claim_verification")
    )
    answer_planner: AnswerPlanner = field(
        default_factory=lambda: _ReferenceStage("answer_planning")
    )
    context_compiler: ContextCompiler = field(
        default_factory=lambda: _ReferenceStage("context_compilation")
    )
    answer_writer: AnswerWriter = field(default_factory=lambda: _ReferenceStage("answer_writing"))
    answer_auditor: AnswerAuditor = field(default_factory=lambda: _ReferenceStage("answer_audit"))
    disclosure_gate: DisclosureGate = field(
        default_factory=lambda: _ReferenceStage("disclosure_review")
    )


@dataclass(frozen=True, slots=True)
class _ReferenceRecoveryRequest:
    proposal: SemanticReferenceProposal
    mention: ReferenceMentionSpan

    @property
    def target_key(self) -> tuple[str, str]:
        return _reference_target_key(
            self.mention.document_id, self.mention.mention_text,
            self.mention.source_element_id, self.proposal.target_description,
        )


def _reference_target_key(
    document_id: str, mention: str, source_element_id: str, target_description: str,
) -> tuple[str, str]:
    # Relative pointers depend on their origin; a numbered target has a document-wide identity.
    label = explicit_reference_label(mention)
    if label is None:
        label = f"{source_element_id}:{' '.join(target_description.casefold().split())}"
    return document_id, label


class SemanticReferenceResolverProtocol(Protocol):
    def resolve_batch(
        self,
        *,
        request_id: str,
        query: str,
        requests: tuple[ReferenceResolutionRequest, ...],
    ) -> dict[str, ReferenceResolutionDecision]: ...


_DEFAULT_SETTING_SPECS = (
    SettingSpec(name="retrieval.max_rounds", default=2),
    SettingSpec(name="retrieval.concurrency", default=2),
    SettingSpec(name="runner.retry_limit", default=1),
    SettingSpec(name="safety.generation_identity", default="strict", safety_critical=True),
    SettingSpec(name="safety.disclosure_gate", default="required", safety_critical=True),
)


class DeterministicRequestRunner:
    def __init__(
        self,
        *,
        providers: Sequence[RuntimeRetrievalProvider],
        stages: RunnerStages | None = None,
        setting_specs: Sequence[SettingSpec] = _DEFAULT_SETTING_SPECS,
        follow_up_proposer: FollowUpProposer | None = None,
        semantic_sufficiency_assessor: SemanticSufficiencyAssessor | None = None,
        relation_scope_proof_assessor: RelationScopeProofAssessor | None = None,
        semantic_answer_reviewer: SemanticAnswerReviewer | None = None,
        answer_repairer: BoundedAnswerRepairer | None = None,
        reader_variant: ReaderVariant = ReaderVariant.legacy,
        semantic_requirement_grounder: SemanticRequirementGrounder | None = None,
        post_draft_verification_engine: PostDraftVerificationEngine | None = None,
        semantic_answer_slice: SemanticAnswerSlice | None = None,
        disclosure_tracker: DisclosureTracker | None = None,
        allow_no_evidence_lane: bool = False,
        progress: QuestionProgressCallback | None = None,
        report_retrieval_progress: bool = True,
        structural_recovery_policy: StructuralContextRecoveryPolicy | None = None,
        reference_traversal_policy: ReferenceTraversalPolicy | None = None,
        semantic_reference_resolver: SemanticReferenceResolverProtocol | None = None,
        referenced_figure_dispatcher: ReferencedFigureDispatcher | None = None,
        referenced_figure_trace_sink: ReferencedFigureLifecycleTraceSink | None = None,
    ) -> None:
        if not providers and not allow_no_evidence_lane:
            raise ValueError("the RAG runner requires at least one retrieval provider")
        names = [provider.name for provider in providers]
        if len(names) != len(set(names)):
            raise ValueError("retrieval provider names must be unique")
        if semantic_sufficiency_assessor is not None and relation_scope_proof_assessor is not None:
            raise ValueError(
                "historical semantic sufficiency and relation-scope proof assessors "
                "are mutually exclusive"
            )
        if (
            reader_variant != ReaderVariant.legacy
            and semantic_requirement_grounder is None
            and semantic_answer_slice is None
        ):
            raise ValueError(f"{reader_variant.value} requires a semantic requirement grounder")
        if post_draft_verification_engine is not None and reader_variant == ReaderVariant.legacy:
            raise ValueError("post-draft verification requires a requirement-bound reader")
        if semantic_answer_slice is not None and reader_variant == ReaderVariant.legacy:
            raise ValueError("semantic answer composition requires a requirement-bound reader")
        if reader_variant == ReaderVariant.verify_once:
            if semantic_answer_reviewer is None:
                raise ValueError("verify-once requires one semantic answer reviewer")
            if answer_repairer is not None:
                raise ValueError("verify-once cannot perform a repair pass")
        elif reader_variant in {
            ReaderVariant.requirement_plan,
            ReaderVariant.claim_plan,
        } and (semantic_answer_reviewer is not None or answer_repairer is not None):
            raise ValueError(f"{reader_variant.value} excludes semantic answer review and repair")
        self.providers = tuple(sorted(providers, key=lambda provider: provider.name))
        self.stages = stages or RunnerStages()
        self.setting_specs = tuple(setting_specs)
        self.follow_up_proposer = follow_up_proposer
        self.semantic_sufficiency_assessor = semantic_sufficiency_assessor
        self.relation_scope_proof_assessor = relation_scope_proof_assessor
        self.semantic_answer_reviewer = semantic_answer_reviewer
        self.answer_repairer = answer_repairer
        self.reader_variant = reader_variant
        self.semantic_requirement_grounder = semantic_requirement_grounder
        self.post_draft_verification_engine = post_draft_verification_engine
        self.semantic_answer_slice = semantic_answer_slice
        self.disclosure_tracker = disclosure_tracker or DisclosureTracker()
        self.allow_no_evidence_lane = allow_no_evidence_lane
        self.progress = progress
        self.report_retrieval_progress = report_retrieval_progress
        self.structural_recovery_policy = structural_recovery_policy
        self.reference_traversal_policy = reference_traversal_policy
        self.semantic_reference_resolver = semantic_reference_resolver
        self.referenced_figure_dispatcher = referenced_figure_dispatcher
        self.referenced_figure_trace_sink = referenced_figure_trace_sink

    def run(self, request: RunnerRequest) -> DeterministicRunResult:
        result = self._run(request)
        # Capture only the finished ordinary release, including any trusted warnings.
        graph = getattr(self.semantic_answer_slice, "associative_evidence", None)
        if graph and result.semantic_answer is not None and result.terminal_outcome.answer_text:
            graph.verify(result.semantic_answer, result.semantic_evidence_id_by_alias)
        return result

    def run_preserved_semantic_answer(
        self,
        request: RunnerRequest,
        *,
        semantic_answer: SemanticVerticalAnswer,
        semantic_evidence_id_by_alias: Mapping[str, str],
    ) -> DeterministicRunResult:
        """Canonicalize an existing semantic answer without composing another answer."""

        if self.semantic_answer_slice is None:
            raise ValueError("preserved semantic answers require a semantic answer slice")
        if not semantic_evidence_id_by_alias:
            raise ValueError("preserved semantic answers require an evidence alias mapping")
        return self._run(
            request,
            preserved_semantic_answer=semantic_answer,
            preserved_semantic_evidence_id_by_alias=dict(semantic_evidence_id_by_alias),
        )

    def _run(
        self,
        request: RunnerRequest,
        *,
        preserved_semantic_answer: SemanticVerticalAnswer | None = None,
        preserved_semantic_evidence_id_by_alias: Mapping[str, str] | None = None,
    ) -> DeterministicRunResult:
        snapshot = new_snapshot(
            request_id=request.request_id,
            total_budget_ms=request.budget.total_ms,
        )
        extension = request.cancellation.time_extension
        ledger = BudgetLedger(request.budget, granted_search_ms=extension.granted_search_ms if extension else None)
        events: list[RunnerEvent] = []
        settings = self.configuration_report(
            route=request.route,
            configured=request.configured_settings,
        )

        base_context = RuntimeStageContext(
            request_id=request.request_id,
            user_query=request.user_query,
            generation=request.generation,
        )
        if request.cancellation.cancelled:
            if request.route == RunnerRoute.rag:
                return self._terminal_rag(
                    request=request,
                    plan=_default_plan(request),
                    evidence=EvidenceSet(
                        request_id=request.request_id,
                        generation=request.generation,
                    ),
                    snapshot=snapshot,
                    ledger=ledger,
                    events=events,
                    settings=settings,
                    candidates=(),
                    provider_diagnostics={},
                    kind=TerminalOutcomeKind.cancelled,
                    message="The RAG request was cancelled before execution.",
                    cause="cancelled_before_validation",
                )
            return self._terminal_without_run(
                request=request,
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                kind=TerminalOutcomeKind.cancelled,
                message="The RAG request was cancelled before execution.",
                cause="cancelled_before_validation",
            )

        try:
            validation = self._run_stage(
                self.stages.request_validator,
                base_context,
                ledger,
                RunnerStage.validation,
            )
        except Exception as exc:
            return self._terminal_without_run(
                request=request,
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                kind=TerminalOutcomeKind.internal_error,
                message="The request validator failed closed before retrieval.",
                cause=f"request_validation_failed:{type(exc).__name__}",
            )
        events.append(
            self._transition(
                snapshot,
                request,
                RunnerState.request_validated,
                ledger,
                cause="request_contract_validated",
                outputs=validation.artifact_ids,
            )
        )
        events.append(
            self._transition(
                snapshot,
                request,
                RunnerState.evidence_need_classified,
                ledger,
                cause=f"route_classified:{request.route.value}",
                inputs=validation.artifact_ids,
            )
        )

        if request.route == RunnerRoute.unsafe:
            return self._terminal_without_run(
                request=request,
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                kind=TerminalOutcomeKind.security_blocked,
                message="The request was blocked by the input safety policy before retrieval.",
                cause="unsafe_route_blocked",
            )
        if request.route == RunnerRoute.unsupported:
            return self._terminal_without_run(
                request=request,
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                kind=TerminalOutcomeKind.clarification_required,
                message="The request is outside the supported retrieval-augmented generation route.",
                cause="unsupported_route",
            )
        if request.planning_terminal_kind is not None:
            return self._terminal_without_run(
                request=request,
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                kind=request.planning_terminal_kind,
                message=(
                    request.planning_terminal_message
                    or "Question planning could not produce a safe retrieval plan."
                ),
                cause="pre_retrieval_planning_terminal",
            )

        plan = (
            reasoning_plan_from_requirements(
                request_id=request.request_id,
                generation=request.generation,
                user_query=request.user_query,
                requirement_plan=request.question_requirement_plan,
            )
            if request.question_requirement_plan is not None
            else _default_plan(request)
        )
        from super_rag.answer_trace import trace_for

        qa_trace = trace_for(request.request_id)
        if qa_trace is not None:
            qa_trace.record(
                "chain_of_abstraction",
                "Reasoning plan derived from the question contract",
                plan.model_dump_json(indent=2),
            )
        try:
            base_requirements = (
                evidence_requirements_from_question_plan(
                    requirement_plan=request.question_requirement_plan,
                    reasoning_plan=plan,
                )
                if request.question_requirement_plan is not None
                else requirements_from_plan(plan)
            )
            requirements = _requirements_with_registered_materiality(
                requirements=base_requirements,
                policy=request.temporal_conflict_policy,
            )
        except ValueError as exc:
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=EvidenceSet(
                    request_id=request.request_id,
                    generation=request.generation,
                ),
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=(),
                provider_diagnostics={"temporal_policy_error": type(exc).__name__},
                kind=TerminalOutcomeKind.internal_error,
                message="The authenticated temporal policy failed closed before retrieval.",
                cause=f"temporal_policy_invalid:{type(exc).__name__}",
            )
        planning_context = base_context.model_copy(update={"plan": plan})
        try:
            planning = self._run_stage(
                self.stages.planner,
                planning_context,
                ledger,
                RunnerStage.planning,
            )
        except Exception as exc:
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=EvidenceSet(
                    request_id=request.request_id,
                    generation=request.generation,
                ),
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=(),
                provider_diagnostics={},
                kind=TerminalOutcomeKind.internal_error,
                message="The request planner failed closed before retrieval.",
                cause=f"planning_failed:{type(exc).__name__}",
            )
        events.append(
            self._transition(
                snapshot,
                request,
                RunnerState.plan_validated,
                ledger,
                cause="plan_contract_validated",
                inputs=validation.artifact_ids,
                outputs=(
                    canonical_digest(plan),
                    *(
                        (canonical_digest(request.question_requirement_plan),)
                        if request.question_requirement_plan is not None
                        else ()
                    ),
                    *planning.artifact_ids,
                ),
                diagnostics={
                    "question_requirement_plan_id": (
                        request.question_requirement_plan.plan_id
                        if request.question_requirement_plan is not None
                        else None
                    ),
                    "requirement_count": len(requirements),
                },
            )
        )
        events.append(
            self._transition(
                snapshot,
                request,
                RunnerState.generation_pinned,
                ledger,
                cause="generation_identity_pinned",
                outputs=(canonical_digest(request.generation),),
                generation_id=request.generation.generation_id,
            )
        )
        if request.cancellation.cancelled:
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=EvidenceSet(
                    request_id=request.request_id,
                    generation=request.generation,
                ),
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=(),
                provider_diagnostics={},
                kind=TerminalOutcomeKind.cancelled,
                message="The RAG request was cancelled before provider execution.",
                cause="cancelled_before_retrieval",
            )

        if not self.providers:
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=EvidenceSet(
                    request_id=request.request_id,
                    generation=request.generation,
                ),
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=(),
                provider_diagnostics={
                    "evidence_lane_outcome": "no_evidence_lane_enabled",
                    "retrieval_provider_calls": 0,
                    "answer_model_calls": 0,
                },
                kind=TerminalOutcomeKind.no_evidence_lane_enabled,
                message="No evidence candidate lane is enabled for this request profile.",
                cause="no_evidence_lane_enabled",
            )

        events.append(
            self._transition(
                snapshot,
                request,
                RunnerState.retrieval_running,
                ledger,
                cause="provider_dispatch_authorized",
                inputs=planning.artifact_ids,
            )
        )
        if self.report_retrieval_progress:
            report_question_progress(
                self.progress,
                stage=QuestionProgressStage.searching_documents,
                status=QuestionProgressStatus.started,
                safe_message="Searching paragraph chunks in the active document corpus.",
            )
            report_question_progress(
                self.progress,
                stage=QuestionProgressStage.searching_requirements,
                status=(
                    QuestionProgressStatus.started
                    if request.question_requirement_plan is not None
                    else QuestionProgressStatus.skipped
                ),
                safe_message=(
                    (
                        "Searching one protected question lane and "
                        f"{len(request.question_requirement_plan.retrieval_obligations)} "
                        "planned evidence-search obligation"
                        + (
                            "s."
                            if len(request.question_requirement_plan.retrieval_obligations) != 1
                            else "."
                        )
                        if request.question_requirement_plan.retrieval_obligations
                        else f"Searching one protected question lane and up to "
                        f"{len(request.question_requirement_plan.requirements)} "
                        "requirement lanes."
                    )
                    if request.question_requirement_plan is not None
                    else "Requirement-specific retrieval is disabled for this profile."
                ),
            )
        try:
            graph_session = getattr(self.semantic_answer_slice, "associative_evidence", None)
            if graph_session and graph_session.mode in {"fixed", "off"}:
                graph_session = None
            with graph_session.time_search(ledger) if graph_session else nullcontext():
                provider_results, provider_diagnostics = self._retrieve(
                    request,
                    ledger,
                    query=request.user_query,
                    allowed_document_ids=request.allowed_document_ids if graph_session else frozenset(),
                )
            (
                source_leaves,
                candidates,
                answer_text,
                returned_texts,
                source_policy_records,
                _retrieval_context,
            ) = _merge_provider_results(provider_results)
            if self.report_retrieval_progress:
                report_question_progress(
                    self.progress,
                    stage=QuestionProgressStage.searching_documents,
                    status=QuestionProgressStatus.completed,
                    safe_message=(
                        f"Found {len(candidates)} candidate passage"
                        f"{'s' if len(candidates) != 1 else ''} in the active corpus."
                    ),
                )
                if request.question_requirement_plan is not None:
                    report_question_progress(
                        self.progress,
                        stage=QuestionProgressStage.searching_requirements,
                        status=QuestionProgressStatus.completed,
                        safe_message=(
                            "Completed and merged the bounded evidence-search wave."
                            if request.question_requirement_plan.retrieval_obligations
                            else "Merged the bounded requirement search wave deterministically."
                        ),
                    )
        except BudgetExhaustedError:
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=EvidenceSet(
                    request_id=request.request_id,
                    generation=request.generation,
                ),
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=(),
                provider_diagnostics={},
                kind=TerminalOutcomeKind.timeout,
                message="The retrieval budget expired before evidence admission.",
                cause="retrieval_budget_exhausted",
            )
        except TimeoutError:
            timed_out_kind = (
                TerminalOutcomeKind.timeout
                if request.cancellation.deadline_expired
                else TerminalOutcomeKind.cancelled
                if request.cancellation.cancelled
                else TerminalOutcomeKind.timeout
            )
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=EvidenceSet(
                    request_id=request.request_id,
                    generation=request.generation,
                ),
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=(),
                provider_diagnostics={},
                kind=timed_out_kind,
                message=(
                    "The RAG request was cancelled during provider execution."
                    if timed_out_kind == TerminalOutcomeKind.cancelled
                    else "Every retrieval provider timed out before evidence admission."
                ),
                cause=(
                    "cancelled_during_retrieval"
                    if timed_out_kind == TerminalOutcomeKind.cancelled
                    else "all_retrievers_timed_out"
                ),
            )
        except ProviderExecutionError as exc:
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=EvidenceSet(
                    request_id=request.request_id,
                    generation=request.generation,
                ),
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=(),
                provider_diagnostics={"error_type": type(exc).__name__},
                kind=TerminalOutcomeKind.security_blocked,
                message="Retrieved candidates failed generation or source-leaf identity admission.",
                cause="provider_identity_rejected",
            )
        except _AllProvidersUnavailableError as exc:
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=EvidenceSet(
                    request_id=request.request_id,
                    generation=request.generation,
                ),
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=(),
                provider_diagnostics={"failed_providers": exc.failures},
                kind=TerminalOutcomeKind.provider_unavailable,
                message="Every retrieval provider was unavailable before evidence admission.",
                cause="all_retrievers_unavailable",
            )
        except Exception as exc:
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=EvidenceSet(
                    request_id=request.request_id,
                    generation=request.generation,
                ),
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=(),
                provider_diagnostics={"error_type": type(exc).__name__},
                kind=TerminalOutcomeKind.provider_unavailable,
                message="Every retrieval provider was unavailable before evidence admission.",
                cause="all_retrievers_unavailable",
            )

        report_question_progress(
            self.progress,
            stage=QuestionProgressStage.validating_sources,
            status=QuestionProgressStatus.started,
            safe_message="Checking candidate identity, provenance, and source policy.",
        )
        admitted_round = self._admit_provider_results(
            request=request,
            planning_context=planning_context,
            provider_results=provider_results,
        )
        source_leaves = admitted_round.source_leaves
        candidates = admitted_round.candidates
        answer_text = admitted_round.answer_text
        returned_texts = admitted_round.returned_texts
        source_policy_records = admitted_round.source_policy_records
        retrieval_context = admitted_round.retrieval_context
        admission_report = admitted_round.admission_report
        evidence = admitted_round.evidence
        evidence_context = admitted_round.context
        try:
            admission = self._run_stage(
                self.stages.admission_gate,
                evidence_context,
                ledger,
                RunnerStage.admission,
            )
        except Exception as exc:
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=evidence,
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=candidates,
                provider_diagnostics=provider_diagnostics,
                kind=TerminalOutcomeKind.internal_error,
                message="The evidence-admission stage failed closed.",
                cause=f"admission_failed:{type(exc).__name__}",
            )
        events.append(
            self._transition(
                snapshot,
                request,
                RunnerState.evidence_admitted,
                ledger,
                cause="source_leaf_identity_admitted",
                inputs=tuple(candidate.candidate_id for candidate in candidates),
                outputs=tuple(evidence.source_evidence_ids) + admission.artifact_ids,
                diagnostics={
                    "admitted_count": len(admission_report.admitted_items),
                    "rejected_count": len(admission_report.rejected_candidate_ids),
                },
            )
        )
        report_question_progress(
            self.progress,
            stage=QuestionProgressStage.validating_sources,
            status=QuestionProgressStatus.completed,
            safe_message=(
                f"Admitted {len(admission_report.admitted_items)} source passage"
                f"{'s' if len(admission_report.admitted_items) != 1 else ''}; "
                f"rejected {len(admission_report.rejected_candidate_ids)}."
            ),
        )
        referenced_figure_admission: ReferencedFigureObservationAdapterResult | None = None
        referenced_figure_evidence: tuple[ReferencedFigureObservation, ...] = ()
        if (
            self.referenced_figure_dispatcher is not None
            and request.question_requirement_plan is not None
            and preserved_semantic_answer is None
        ):
            try:
                figure_dispatch = self.referenced_figure_dispatcher(
                    request_id=request.request_id,
                    question=request.user_query,
                    requirement_plan=request.question_requirement_plan,
                    active_generation_id=request.generation.generation_id,
                    cancellation=request.cancellation.event,
                )
            except Exception as exc:
                return self._terminal_rag(
                    request=request,
                    plan=plan,
                    evidence=evidence,
                    snapshot=snapshot,
                    ledger=ledger,
                    events=events,
                    settings=settings,
                    candidates=candidates,
                    provider_diagnostics={
                        **provider_diagnostics,
                        "referenced_figure_dispatch": {
                            "schema_version": (
                                "ragi.referenced-figure-dispatch-diagnostic.v1"
                            ),
                            "status": "internal_error",
                            "error_type": type(exc).__name__,
                            "limitation_code": (
                                "referenced_figure_dispatch_internal_error"
                            ),
                        },
                    },
                    kind=TerminalOutcomeKind.internal_error,
                    message="Referenced-figure reading failed closed before evidence assessment.",
                    cause=f"referenced_figure_dispatch_failed:{type(exc).__name__}",
                )
            provider_diagnostics = {
                **provider_diagnostics,
                "referenced_figure_dispatch": (
                    _content_safe_referenced_figure_dispatch_diagnostic(figure_dispatch)
                ),
            }
            if (
                figure_dispatch.status == ReferencedFigureDispatchBatchStatus.cancelled
                or request.cancellation.cancelled
            ):
                timed_out = request.cancellation.deadline_expired
                return self._terminal_rag(
                    request=request,
                    plan=plan,
                    evidence=evidence,
                    snapshot=snapshot,
                    ledger=ledger,
                    events=events,
                    settings=settings,
                    candidates=candidates,
                    provider_diagnostics=provider_diagnostics,
                    kind=(
                        TerminalOutcomeKind.timeout
                        if timed_out
                        else TerminalOutcomeKind.cancelled
                    ),
                    message=(
                        "The RAG request reached its deadline during referenced-figure reading."
                        if timed_out
                        else "The RAG request was cancelled during referenced-figure reading."
                    ),
                    cause=(
                        "referenced_figure_dispatch_timed_out"
                        if timed_out
                        else "referenced_figure_dispatch_cancelled"
                    ),
                )
            try:
                figure_admission_started_ns = request.cancellation.active_clock_ns()
                raw_digest_by_document_id: dict[str, str] = {}
                for read in figure_dispatch.reads:
                    for binding in read.source_bindings:
                        raw_digest = binding.document_raw_digest
                        if raw_digest is None:
                            raise ValueError(
                                "referenced figure source binding lacks a raw document digest"
                            )
                        existing_digest = raw_digest_by_document_id.get(binding.document_id)
                        if existing_digest is not None and existing_digest != raw_digest:
                            raise ValueError(
                                "referenced figure source document has conflicting raw digests"
                            )
                        raw_digest_by_document_id[binding.document_id] = raw_digest
                referenced_figure_admission = adapt_referenced_figure_dispatch(
                    figure_dispatch,
                    request=CanonicalRequest(
                        request_id=request.request_id,
                        route=RequestRoute.rag,
                        user_query=request.user_query,
                        generation=request.generation,
                    ),
                    current_evidence=evidence,
                    authorized_document_raw_digests=raw_digest_by_document_id,
                )
                referenced_figure_evidence = referenced_figure_admission.evidence
                evidence = evidence.model_copy(
                    update={"figure_observations": list(referenced_figure_evidence)}
                )
            except Exception as exc:
                if self.referenced_figure_trace_sink is not None:
                    self.referenced_figure_trace_sink.append(
                        ReferencedFigureLifecycleTraceEvent(
                            request_id=request.request_id,
                            payload=ReferencedFigureObservationAdmissionTracePayload(
                                status="failed",
                                batch_status=ReferencedFigureTraceBatchStatus(
                                    figure_dispatch.status.value
                                ),
                                admissions=(),
                                admitted_evidence_ids=(),
                                duration_ms=(
                                    request.cancellation.active_clock_ns() - figure_admission_started_ns
                                )
                                / 1_000_000,
                                limitation_code=(
                                    "referenced_figure_observation_admission_failed"
                                ),
                                error_type=type(exc).__name__,
                            ),
                        )
                    )
                return self._terminal_rag(
                    request=request,
                    plan=plan,
                    evidence=evidence,
                    snapshot=snapshot,
                    ledger=ledger,
                    events=events,
                    settings=settings,
                    candidates=candidates,
                    provider_diagnostics={
                        **provider_diagnostics,
                        "referenced_figure_observation_admission": {
                            "schema_version": (
                                "ragi.referenced-figure-observation-admission-diagnostic.v1"
                            ),
                            "status": "internal_error",
                            "error_type": type(exc).__name__,
                            "limitation_code": (
                                "referenced_figure_observation_admission_failed"
                            ),
                        },
                    },
                    kind=TerminalOutcomeKind.internal_error,
                    message=(
                        "Referenced-figure observations failed closed before evidence "
                        "assessment."
                    ),
                    cause=f"referenced_figure_observation_admission_failed:{type(exc).__name__}",
                )
            if self.referenced_figure_trace_sink is not None:
                self.referenced_figure_trace_sink.append(
                    ReferencedFigureLifecycleTraceEvent(
                        request_id=request.request_id,
                        payload=ReferencedFigureObservationAdmissionTracePayload(
                            status="completed",
                            batch_status=ReferencedFigureTraceBatchStatus(
                                figure_dispatch.status.value
                            ),
                            admissions=tuple(
                                ReferencedFigureTraceAdmission(
                                    read_ordinal=item.read_ordinal,
                                    image_sha256=figure_dispatch.reads[
                                        item.read_ordinal - 1
                                    ].image_sha256,
                                    decision=ReferencedFigureTraceAdmissionDecision(
                                        item.decision.value
                                    ),
                                    evidence_ids=item.evidence_ids,
                                    limitation_code=item.limitation_code,
                                )
                                for item in referenced_figure_admission.read_admissions
                            ),
                            admitted_evidence_ids=tuple(
                                referenced_figure_admission.evidence_ids
                            ),
                            duration_ms=(
                                request.cancellation.active_clock_ns() - figure_admission_started_ns
                            )
                            / 1_000_000,
                        ),
                    )
                )
            provider_diagnostics = {
                **provider_diagnostics,
                "referenced_figure_observation_admission": {
                    "schema_version": (
                        "ragi.referenced-figure-observation-admission-diagnostic.v1"
                    ),
                    "status": "completed",
                    "admitted_evidence_ids": referenced_figure_admission.evidence_ids,
                    "read_admissions": [
                        item.model_dump(mode="json")
                        for item in referenced_figure_admission.read_admissions
                    ],
                },
            }
        report_question_progress(
            self.progress,
            stage=QuestionProgressStage.checking_evidence,
            status=QuestionProgressStatus.started,
            safe_message="Checking evidence coverage, conflicts, and sufficiency.",
        )
        report_question_progress(
            self.progress,
            stage=QuestionProgressStage.checking_coverage,
            status=QuestionProgressStatus.started,
            safe_message=(
                "Checking each answer requirement and evidence-search obligation "
                "against admitted evidence."
                if plan.retrieval_obligations
                else "Checking each planned requirement against admitted evidence."
            ),
        )
        temporal_audit: AuthenticatedTemporalConflictAudit | None = None
        suppressed_evidence_ids: tuple[str, ...] = ()
        if request.temporal_conflict_policy.enabled:
            try:
                temporal_audit = _build_authenticated_temporal_conflict_audit(
                    request=request,
                    requirements=requirements,
                    admission_report=admission_report,
                    source_leaves=source_leaves,
                    source_policy_records=source_policy_records,
                    returned_text_by_candidate_id=returned_texts,
                )
            except Exception as exc:
                return self._terminal_rag(
                    request=request,
                    plan=plan,
                    evidence=evidence,
                    snapshot=snapshot,
                    ledger=ledger,
                    events=events,
                    settings=settings,
                    candidates=candidates,
                    provider_diagnostics={
                        **provider_diagnostics,
                        "temporal_conflict_error": type(exc).__name__,
                    },
                    kind=TerminalOutcomeKind.internal_error,
                    message="Authenticated temporal conflict processing failed closed.",
                    cause=f"temporal_conflict_failed:{type(exc).__name__}",
                )
            suppressed_evidence_ids = temporal_audit.ledger.superseded_evidence_ids
            provider_diagnostics = {
                **provider_diagnostics,
                _TEMPORAL_AUDIT_DIAGNOSTIC: temporal_audit.model_dump(mode="json"),
            }
            evidence_context = _active_evidence_context(
                context=evidence_context,
                suppressed_evidence_ids=suppressed_evidence_ids,
            )
        coverage_report = assess_coverage(
            request_id=request.request_id,
            generation_id=request.generation.generation_id,
            requirements=requirements,
            admission=admission_report,
            source_leaves=source_leaves,
            source_policy_records=source_policy_records,
            returned_text_by_candidate_id=returned_texts,
            supplemental_figure_evidence=referenced_figure_evidence,
            contradictions=(
                temporal_audit.ledger.unresolved_contradictions
                if temporal_audit is not None
                else ()
            ),
            suppressed_evidence_ids=suppressed_evidence_ids,
            semantic_authoritative=request.semantic_authoritative,
        )
        semantic_evidence_limit = int(
            getattr(
                getattr(self.semantic_sufficiency_assessor, "limits", None),
                "maximum_evidence_items",
                24,
            )
        )
        passage_trace: dict[str, Any] = {}
        expand_fresh = (
            request.passage_informed_search and request.passage_fresh_enabled
            and request.semantic_authoritative and preserved_semantic_answer is None
        )
        if expand_fresh and request.passage_evidence_limit is not None:
            semantic_evidence_limit = min(semantic_evidence_limit, request.passage_evidence_limit)
        semantic_native_evidence_limit = max(
            1,
            semantic_evidence_limit - len(referenced_figure_evidence),
        )
        fresh_evidence_groups: tuple[tuple[str, ...], ...] = ()
        initial_groups = [
            (key, tuple(group))
            for result in provider_results
            for key, group in passage_review.saved_metadata(result).get("ranked_evidence_groups", {}).items()
        ]
        required_documents = _required_reading_documents(request)
        initial_ranked_groups = tuple(group for _, group in initial_groups)
        material_groups = tuple(group for key, group in initial_groups if not key.startswith("route:"))
        assessment_packets: list[dict[str, object]] = []
        provider_diagnostics["assessment_evidence_packets"] = assessment_packets
        initial_semantic_evidence_ids: frozenset[str] = frozenset()
        initial_ranked_evidence_ids = _ranked_evidence_ids_from_candidates(candidates)
        early_decision: SufficiencyDecision | None = None
        structural_assessment_packet: tuple[tuple[str, str], ...] | None = None
        reviewed_text: dict[str, str] = {}
        reviewed_sources: dict[str, tuple[str, str]] = {}
        reviewed_figures: tuple[ReferencedFigureObservation, ...] = ()
        reviewed_decision: SufficiencyDecision | None = None
        size_fallback = False
        reviewed_fit: dict[str, Any] | None = None

        def inspected_intervals() -> dict[str, tuple[int, int] | None] | None:
            if not (size_fallback or reviewed_fit):
                return None
            excerpts = (reviewed_fit or {}).get("excerpts", {})
            return {
                key: (excerpts[key]["start"], excerpts[key]["end"]) if key in excerpts else None
                for key in reviewed_text
            }


        def processing_limited(exc: EvidenceInputSizeError, wave: str) -> DeterministicRunResult:
            provider_diagnostics["evidence_size_failure"] = _input_size_failure(exc, wave, False)
            return self._terminal_rag(
                request=request, plan=plan, evidence=evidence, snapshot=snapshot,
                ledger=ledger, events=events, settings=settings, candidates=candidates,
                provider_diagnostics=provider_diagnostics, kind=TerminalOutcomeKind.processing_limited,
                message="The available evidence could not be processed within the input size limit.",
                cause="evidence_input_size_limit",
            )

        def supplemental_readings() -> tuple[tuple[str, ...], ...]:
            # The registered direct reader alone can create these optional groups.
            reading = getattr(self.semantic_answer_slice, "associative_evidence", None)
            budget = getattr(reading, "corrections", None)
            return getattr(budget, "supplements", ())

        def assess_packet(wave: str, **inputs: Any) -> SufficiencyDecision:
            nonlocal reviewed_decision, reviewed_text, reviewed_sources, reviewed_figures, reviewed_fit, size_fallback
            assessor = inputs["semantic_assessor"]
            set_supplements = getattr(assessor, "set_supplements", None)
            if callable(set_supplements):
                set_supplements(supplemental_readings())
            set_companions = getattr(assessor, "set_required_companions", None)
            if callable(set_companions):
                set_companions(_source_companion_ids(provider_results, required_only=True))
            try:
                decision = decide_sufficiency(**inputs)
            except EvidenceInputSizeError as exc:
                # Only prior, authenticated evidence may support a recovered answer.
                # Re-admission can suppress superseded/conflicting evidence between waves.
                current = _claim_evidence_from_admission(
                    admission_report=admission_report, source_leaves=source_leaves,
                    source_policy_records=source_policy_records, returned_text_by_candidate_id=returned_texts,
                    suppressed_evidence_ids=suppressed_evidence_ids,
                )
                current_sources = {
                    item.source_leaf.evidence_id: (item.source_leaf.document_id, item.source_text)
                    for item in current
                }
                if (
                    wave == "post_draft" or reviewed_decision is None
                    or any(current_sources.get(key) != source for key, source in reviewed_sources.items())
                    or any(figure not in referenced_figure_evidence for figure in reviewed_figures)
                ):
                    raise
                provider_diagnostics["evidence_size_failure"] = _input_size_failure(exc, wave, True)
                size_fallback = True
                return reviewed_decision
            if decision.semantic_assessor_used:
                reviewed_decision = decision
                inspected = getattr(assessor, "last_assessed_source_text_by_id", None)
                reviewed_text = dict(inputs["source_text_by_evidence_id"] if inspected is None else inspected)
                if passage_trace:
                    passage_review.note_review(passage_trace, reviewed_text, suppressed_evidence_ids)
                reviewed_sources = {
                    key: (inputs["source_document_id_by_evidence_id"][key], inputs["source_text_by_evidence_id"][key])
                    for key in reviewed_text
                }
                reviewed_figures = tuple(inputs["supplemental_figure_evidence"])
                fit = getattr(assessor, "last_input_fit", None)
                reviewed_fit = fit
                if fit is not None:
                    provider_diagnostics.setdefault("assessment_input_fits", []).append(
                        {"wave": wave, **fit}
                    )
            else:
                reviewed_decision = None
                reviewed_fit = None
            return decision

        if (
            preserved_semantic_answer is None
            and request.semantic_authoritative
            and self.semantic_sufficiency_assessor is not None
        ):
            try:
                report_question_progress(
                    self.progress,
                    stage=QuestionProgressStage.assessing_relevance,
                    status=QuestionProgressStatus.started,
                    safe_message="Assessing which passages answer each planned requirement.",
                )
                early_claim_evidence = _claim_evidence_from_admission(
                    admission_report=admission_report,
                    source_leaves=source_leaves,
                    source_policy_records=source_policy_records,
                    returned_text_by_candidate_id=returned_texts,
                    suppressed_evidence_ids=suppressed_evidence_ids,
                )
                initial_semantic_evidence_ids = frozenset(
                    (
                        *(item.source_leaf.evidence_id for item in early_claim_evidence),
                        *(item.evidence_id for item in referenced_figure_evidence),
                    )
                )
                early_source_text, early_evidence_omitted = _bounded_semantic_source_text(
                    early_claim_evidence,
                    packet_history=assessment_packets, supplements=supplemental_readings(), stage="initial",
                    ranked_evidence_groups=initial_ranked_groups,
                    material_evidence_groups=material_groups,
                    required_document_ids=required_documents,
                    required_evidence_ids=_source_companion_ids(provider_results, required_only=True),
                    companion_evidence_ids=_source_companion_ids(provider_results),
                    maximum_evidence_items=semantic_native_evidence_limit,
                    continuity_evidence_ids=(
                        initial_ranked_evidence_ids
                        if expand_fresh or (
                            self.semantic_answer_slice is not None
                            and self.semantic_answer_slice.balance_evidence_continuity_across_recovery
                        ) else ()
                    ),
                )
                provider_diagnostics["semantic_evidence_budget"] = {
                    "limit": semantic_evidence_limit,
                    "initial_supplied": (
                        len(early_source_text) + len(referenced_figure_evidence)
                    ),
                    "initial_figure_observations": len(referenced_figure_evidence),
                    "initial_omitted": early_evidence_omitted,
                }
                early_decision = assess_packet("initial",
                    plan=_semantic_assessment_plan(
                        plan, provider_diagnostics,
                        supplied_leaf_ids=frozenset(
                            item.source_leaf.leaf_id
                            for item in early_claim_evidence
                            if item.source_leaf.evidence_id in early_source_text
                        ),
                        omitted_evidence_count=early_evidence_omitted,
                    ),
                    requirements=requirements,
                    coverage=coverage_report,
                    admission=admission_report,
                    semantic_assessor=self.semantic_sufficiency_assessor,
                    source_text_by_evidence_id=early_source_text,
                    source_document_id_by_evidence_id={
                        item.source_leaf.evidence_id: item.source_leaf.document_id
                        for item in early_claim_evidence
                        if item.source_leaf.evidence_id in early_source_text
                    },
                    supplemental_figure_evidence=referenced_figure_evidence,
                    stale_evidence_ids=suppressed_evidence_ids,
                    semantic_authoritative=True,
                    allow_qualified_unresolved_answers=(request.allow_qualified_unresolved_answers),
                )
                semantic_proposal = getattr(
                    self.semantic_sufficiency_assessor,
                    "last_proposal",
                    None,
                )
                coverage_report = _coverage_with_semantic_retrieval_gaps(
                    coverage=coverage_report,
                    decision=early_decision,
                    plan=plan,
                    source_document_id_by_evidence_id={
                        item.source_leaf.evidence_id: item.source_leaf.document_id
                        for item in early_claim_evidence
                        if item.source_leaf.evidence_id in early_source_text
                    },
                    recover_qualified_named_gap=(
                        self.semantic_answer_slice is not None
                        and self.semantic_answer_slice.recover_qualified_named_gap_before_draft
                    ),
                    proposal_missing_requirement_ids=tuple(
                        getattr(semantic_proposal, "missing_requirement_ids", ())
                    ),
                )
                provider_diagnostics["initial_semantic_sufficiency"] = early_decision.model_dump(
                    mode="json"
                )
                provider_diagnostics["initial_semantic_closure_error_codes"] = list(
                    getattr(
                        self.semantic_sufficiency_assessor,
                        "last_closure_error_codes",
                        (),
                    )
                )
                provider_diagnostics["initial_semantic_closure_normalized"] = bool(
                    getattr(
                        self.semantic_sufficiency_assessor,
                        "last_closure_normalized",
                        False,
                    )
                )
                report_question_progress(
                    self.progress,
                    stage=QuestionProgressStage.assessing_relevance,
                    status=QuestionProgressStatus.completed,
                    safe_message="Semantic relevance and evidence-gap assessment completed.",
                )
            except EvidenceInputSizeError as exc:
                return processing_limited(exc, "initial")
            except SemanticEvidenceClosureError as exc:
                return self._terminal_rag(
                    request=request,
                    plan=plan,
                    evidence=evidence,
                    snapshot=snapshot,
                    ledger=ledger,
                    events=events,
                    settings=settings,
                    candidates=candidates,
                    provider_diagnostics={
                        **provider_diagnostics,
                        "semantic_sufficiency_error": type(exc).__name__,
                        "semantic_sufficiency_error_code": exc.error_code,
                        "semantic_sufficiency_failure_stage": "initial",
                    },
                    kind=TerminalOutcomeKind.internal_error,
                    message="Semantic evidence assessment could not be closed safely.",
                    cause=f"semantic_evidence_closure_failed:{exc.error_code}",
                )
            except Exception as exc:
                LOGGER.exception(
                    "Unexpected failure while closing the initial semantic evidence "
                    "assessment for request %s",
                    request.request_id,
                )
                return self._terminal_rag(
                    request=request,
                    plan=plan,
                    evidence=evidence,
                    snapshot=snapshot,
                    ledger=ledger,
                    events=events,
                    settings=settings,
                    candidates=candidates,
                    provider_diagnostics={
                        **provider_diagnostics,
                        "semantic_sufficiency_error": type(exc).__name__,
                        "semantic_sufficiency_error_detail": str(exc)[:500],
                        **(
                            {"semantic_sufficiency_error_code": error_code}
                            if isinstance(error_code := getattr(exc, "error_code", None), str)
                            else {}
                        ),
                    },
                    kind=TerminalOutcomeKind.internal_error,
                    message=provider_failure_message(
                        exc, "Semantic evidence assessment could not be processed safely."
                    ),
                    cause=f"semantic_evidence_assessment_failed:{type(exc).__name__}",
                )
        recovery_priority_ids: tuple[str, ...] = ()
        structural_wave_used = False
        reference_attempts: dict[tuple[str, str], str] = {}
        reference_waves = 0
        reference_targets = 0
        reference_characters = 0
        recovered_text_lengths: dict[str, int] = {}

        def mark_structural_attempt() -> None:
            nonlocal structural_wave_used
            structural_wave_used = True

        def recover_requested_context(
            assessed_evidence: tuple[ClaimEvidence, ...],
            *,
            corrective: bool,
        ) -> DeterministicRunResult | None:
            nonlocal recovery_priority_ids, reference_waves, reference_targets, reference_characters, provider_results
            nonlocal source_leaves, candidates, answer_text, returned_texts, source_policy_records
            nonlocal retrieval_context, admission_report, evidence, evidence_context, temporal_audit
            nonlocal suppressed_evidence_ids, coverage_report, early_decision, structural_assessment_packet

            if early_decision is None or (
                self.structural_recovery_policy is None and self.reference_traversal_policy is None
            ):
                return None
            if corrective and early_decision.status == SufficiencyStatus.sufficient:
                return None
            adjacent_findings = tuple(
                finding
                for finding in early_decision.requirement_findings
                if finding.adjacent_context_needed or finding.publication_context_fields
            )
            proposed_references = tuple(getattr(
                self.semantic_sufficiency_assessor, "last_reference_context_requests", ()
            ))
            reference_policy = self.reference_traversal_policy
            can_follow_reference = (
                reference_policy is not None
                and reference_waves < reference_policy.maximum_waves
                and len(reference_attempts) < reference_policy.maximum_mentions
                and reference_targets < reference_policy.maximum_targets
                and reference_characters < reference_policy.maximum_context_characters
            )
            if size_fallback:
                return None
            if corrective and not (
                (adjacent_findings and self.structural_recovery_policy and not structural_wave_used)
                or (proposed_references and can_follow_reference)
            ):
                return None
            schedule_entry: dict[str, object] = {}
            structural_results: tuple[AdaptedProviderResult, ...] = ()
            structural_records: tuple[StructuralContextRecoveryRecord, ...] = ()
            recovery_requests: tuple[StructuralContextRecoveryRequest, ...] = ()
            reference_results: tuple[AdaptedProviderResult, ...] = ()
            reference_records: tuple[ReferenceFollowResult, ...] = ()
            reference_requests: tuple[_ReferenceRecoveryRequest, ...] = ()
            try:
                if any(not finding.evidence_ids for finding in adjacent_findings):
                    raise ValueError("adjacent-context proposal requires a named admitted anchor")
                if self.structural_recovery_policy is not None and not structural_wave_used:
                    recovery_requests, omitted_anchor_count = _bounded_structural_recovery_requests(
                        request_id=request.request_id,
                        generation_id=request.generation.generation_id,
                        adjacent_findings=adjacent_findings,
                        policy=self.structural_recovery_policy,
                        evidence_documents={item.evidence_id: item.document_id for item in source_leaves},
                    )
                else:
                    omitted_anchor_count = 0
                provider_diagnostics["structural_recovery_anchors_omitted"] = omitted_anchor_count
                if reference_policy is not None and can_follow_reference:
                    reference_requests, omitted_reference_count = (
                        _bounded_reference_recovery_requests(
                            request_id=request.request_id,
                            generation_id=request.generation.generation_id,
                            semantic_requests=proposed_references,
                            evidence_id_by_alias=dict(
                                getattr(
                                    self.semantic_sufficiency_assessor,
                                    "last_reference_evidence_id_by_alias",
                                    {},
                                )
                            ),
                            evidence=assessed_evidence,
                            policy=reference_policy,
                            prior_attempts=reference_attempts,
                        )
                    )
                else:
                    omitted_reference_count = 0
                provider_diagnostics["reference_context_requests_omitted"] = omitted_reference_count
                if corrective:
                    if not recovery_requests and not reference_requests:
                        return None
                    provider_diagnostics.pop("structural_context_recovery_status", None)
                    provider_diagnostics.pop("structural_context_recovery_summary", None)
                report_question_progress(
                    self.progress,
                    stage=QuestionProgressStage.recovering_structural_context,
                    status=(
                        QuestionProgressStatus.started
                        if recovery_requests or reference_requests
                        else QuestionProgressStatus.skipped
                    ),
                    safe_message=(
                        "Recovering bounded adjacent and referenced source context."
                        if recovery_requests or reference_requests
                        else "No adjacent or referenced source context was requested."
                    ),
                )
                if recovery_requests or reference_requests:
                    if reference_requests:
                        reference_waves += 1
                        reference_attempts.update((item.target_key, "attempted") for item in reference_requests)
                    schedule_entry = {
                        "retrieval_round": snapshot.retrieval_rounds,
                        "structural_anchors": [
                            anchor for item in recovery_requests for anchor in item.anchor_evidence_ids
                        ],
                        "reference_mentions": [item.mention.mention_id for item in reference_requests],
                    }
                    provider_diagnostics.setdefault("context_recovery_schedule", []).append(schedule_entry)
                    ledger.require(RunnerStage.retrieval)
                started_ns = request.cancellation.active_clock_ns()
                try:
                    structural_results, structural_records = self._retrieve_structural_wave(
                        request=request,
                        recovery_requests=recovery_requests,
                        admitted_source_leaves=tuple(evidence.source_leaves),
                        admitted_context=retrieval_context,
                        maximum_new_items=semantic_native_evidence_limit,
                        on_attempt=mark_structural_attempt,
                    )
                    report_question_progress(
                        self.progress,
                        stage=QuestionProgressStage.following_document_references,
                        status=(
                            QuestionProgressStatus.started
                            if reference_requests
                            else QuestionProgressStatus.skipped
                        ),
                        safe_message=(
                            "Following bounded material references inside the source document."
                            if reference_requests
                            else "No material document reference needs to be followed."
                        ),
                    )
                    reference_results, reference_records = self._retrieve_reference_wave(
                        request=request,
                        recovery_requests=reference_requests,
                        diagnostics=provider_diagnostics,
                        prior_target_count=reference_targets,
                        prior_context_characters=reference_characters,
                    )
                    for item, record in zip(reference_requests, reference_records, strict=True):
                        reference_targets += len(record.traversal.steps)
                        reference_characters += record.traversal.context_character_count
                        reference_attempts[item.target_key] = (
                            "selected" if any(step.disposition == "selected" for step in record.traversal.steps)
                            else "no_new_evidence"
                        )
                    if reference_requests:
                        schedule_entry["reference_outcomes"] = [
                            {"document_id": key[0], "target": key[1], "outcome": reference_attempts[key]}
                            for key in (item.target_key for item in reference_requests)
                        ]
                finally:
                    if recovery_requests or reference_requests:
                        ledger.charge_attempt(
                            RunnerStage.retrieval, (request.cancellation.active_clock_ns() - started_ns + 999_999) // 1_000_000
                        )
                provider_diagnostics["structural_context_selected_evidence_ids"] = list(
                    _ordered_unique_event_ids(
                        *provider_diagnostics.get("structural_context_selected_evidence_ids", ()),
                        *(
                            source.evidence_id
                            for result in structural_results
                            for source in result.source_leaves
                        )
                    )
                )
                provider_diagnostics["reference_context_selected_evidence_ids"] = list(
                    _ordered_unique_event_ids(
                        *provider_diagnostics.get("reference_context_selected_evidence_ids", ()),
                        *(
                            source.evidence_id
                            for result in reference_results
                            for source in result.source_leaves
                        )
                    )
                )
                if self.reference_traversal_policy is not None and (structural_results or reference_results):
                    combined_context_by_digest = {
                        text_digest(source_text): source_text
                        for result in (*structural_results, *reference_results)
                        for source_text in result.returned_text_by_candidate_id.values()
                    }
                    recovered_text_lengths.update({
                        digest: len(source_text) for digest, source_text in combined_context_by_digest.items()
                    })
                    combined_context_characters = sum(recovered_text_lengths.values())
                    provider_diagnostics["combined_context_expansion_characters"] = (
                        combined_context_characters
                    )
                    provider_diagnostics["combined_context_expansion_character_limit"] = (
                        self.reference_traversal_policy.maximum_context_characters
                    )
                    if (
                        combined_context_characters
                        > self.reference_traversal_policy.maximum_context_characters
                    ):
                        if "reference_recovery_diagnostic" in provider_diagnostics:
                            provider_diagnostics["reference_recovery_diagnostic"] = (
                                ReferenceRecoveryDiagnostic.model_validate(
                                    {
                                        **provider_diagnostics["reference_recovery_diagnostic"],
                                        "status": "failed",
                                        "stage": "combined_context_budget",
                                        "reason_code": "combined_context_limit_exceeded",
                                        "exception_type": "ValueError",
                                    }
                                ).model_dump(mode="json")
                            )
                        raise ValueError(
                            "combined adjacent and reference context exceeds its character bound"
                        )
                if reference_requests:
                    report_question_progress(
                        self.progress,
                        stage=QuestionProgressStage.following_document_references,
                        status=QuestionProgressStatus.completed,
                        safe_message="The bounded document-reference checks are complete.",
                    )
                structural_results = (*structural_results, *reference_results)
                if corrective:
                    available = {leaf.leaf_id for leaf in evidence.source_leaves}
                    structural_results = tuple(
                        result for result in structural_results
                        if any(set(candidate.source_leaf_ids) - available
                               for candidate in result.candidates)
                    )
            except (ValueError, ProviderExecutionError) as exc:
                structural_results = ()
                reference_results = ()
                provider_diagnostics["structural_recovery_error"] = type(exc).__name__
                provider_diagnostics["structural_context_recovery_status"] = (
                    "failed_without_widening_scope"
                )
                provider_diagnostics["structural_context_recovery_summary"] = {
                    "status": "failed_without_widening_scope",
                    "considered_count": 0,
                    "selected_count": 0,
                    "admitted_count": 0,
                    "rejected_count": 0,
                    "duplicate_count": 0,
                    "omitted_by_limit_count": 0,
                    "reassessment_performed": False,
                    "second_adjacent_requests_ignored": 0,
                }
                if reference_requests:
                    provider_diagnostics["reference_context_limitations"] = [
                        INTERNAL_REFERENCE_EVIDENCE_LIMITATION
                    ]
                    report_question_progress(
                        self.progress,
                        stage=QuestionProgressStage.following_document_references,
                        status=QuestionProgressStatus.failed,
                        safe_message=(
                            "A material document reference could not be followed safely."
                        ),
                    )
                report_question_progress(
                    self.progress,
                    stage=QuestionProgressStage.recovering_structural_context,
                    status=QuestionProgressStatus.failed,
                    safe_message=(
                        "Related source recovery could not be completed; continuing "
                        "with the evidence already admitted."
                    ),
                )
            except TimeoutError:
                structural_results = ()
                reference_results = ()
                report_question_progress(
                    self.progress,
                    stage=QuestionProgressStage.recovering_structural_context,
                    status=(
                        QuestionProgressStatus.cancelled
                        if request.cancellation.cancelled
                        else QuestionProgressStatus.failed
                    ),
                    safe_message=(
                        "Adjacent source recovery was cancelled."
                        if request.cancellation.cancelled
                        else "Adjacent source recovery reached its deadline."
                    ),
                )
                if request.cancellation.cancelled:
                    if reference_requests:
                        report_question_progress(
                            self.progress,
                            stage=QuestionProgressStage.following_document_references,
                            status=QuestionProgressStatus.cancelled,
                            safe_message="Document-reference following was cancelled.",
                        )
                    return self._terminal_rag(
                        request=request,
                        plan=plan,
                        evidence=evidence,
                        snapshot=snapshot,
                        ledger=ledger,
                        events=events,
                        settings=settings,
                        candidates=candidates,
                        provider_diagnostics=provider_diagnostics,
                        kind=TerminalOutcomeKind.cancelled,
                        message="Structural context recovery was cancelled.",
                        cause="structural_recovery_interrupted",
                    )
                provider_diagnostics["structural_recovery_error"] = "TimeoutError"
                provider_diagnostics["structural_context_recovery_status"] = (
                    "failed_without_widening_scope"
                )
                if reference_requests:
                    provider_diagnostics["reference_context_limitations"] = [
                        INTERNAL_REFERENCE_EVIDENCE_LIMITATION
                    ]
                    report_question_progress(
                        self.progress,
                        stage=QuestionProgressStage.following_document_references,
                        status=QuestionProgressStatus.failed,
                        safe_message="Document-reference following reached its deadline.",
                    )
            except Exception as exc:
                structural_results = ()
                reference_results = ()
                provider_diagnostics["structural_recovery_error"] = type(exc).__name__
                provider_diagnostics["structural_context_recovery_status"] = "failed_internal_error"
                provider_diagnostics["structural_context_recovery_summary"] = {
                    "status": "failed_internal_error",
                    "considered_count": 0,
                    "selected_count": 0,
                    "admitted_count": 0,
                    "rejected_count": 0,
                    "duplicate_count": 0,
                    "omitted_by_limit_count": 0,
                    "reassessment_performed": False,
                    "second_adjacent_requests_ignored": 0,
                }
                if reference_requests:
                    provider_diagnostics["reference_context_limitations"] = [
                        INTERNAL_REFERENCE_EVIDENCE_LIMITATION
                    ]
                    report_question_progress(
                        self.progress,
                        stage=QuestionProgressStage.following_document_references,
                        status=QuestionProgressStatus.failed,
                        safe_message=(
                            "A material document reference could not be followed safely."
                        ),
                    )
                report_question_progress(
                    self.progress,
                    stage=QuestionProgressStage.recovering_structural_context,
                    status=QuestionProgressStatus.failed,
                    safe_message="Structural context recovery could not be completed.",
                )
            if (reference_policy is not None and reference_requests and provider_diagnostics.get(
                    "reference_recovery_diagnostic", {}).get("status") == "failed"):
                # A failed provider may already have spent part of the allowance.
                reference_waves = reference_policy.maximum_waves
            if structural_records:
                provider_diagnostics["structural_context_recovery"] = [
                    record.model_dump(mode="json") for record in structural_records
                ]
            if reference_records:
                provider_diagnostics.setdefault("reference_context_recovery", []).extend([
                    {
                        "traversal": record.traversal.model_dump(mode="json"),
                        "attachments": [
                            item.model_dump(mode="json") for item in record.attachments
                        ],
                        "limitations": [
                            item.model_dump(mode="json") for item in record.limitations
                        ],
                        "target_kinds": [item.value for item in record.target_kinds],
                        "resolution_methods": list(record.resolution_methods),
                    }
                    for record in reference_records
                ])
                provider_diagnostics["reference_context_limitations"] = list(
                    _ordered_unique_event_ids(
                        *provider_diagnostics.get("reference_context_limitations", []),
                        *(
                            item.public_message
                            for record in reference_records
                            for item in record.limitations
                        ),
                    )
                )
                provider_diagnostics.setdefault("reference_related_context_by_evidence_id", {}).update({
                    evidence_id: {
                        "origin_evidence_id": attachment.envelope.origin_evidence_id,
                        "target_label": attachment.envelope.relation_label.removeprefix(
                            "refers to "
                        ),
                    }
                    for record in reference_records
                    for attachment in record.attachments
                    for evidence_id in attachment.selected_evidence_ids
                })
            if (
                (recovery_requests or reference_requests)
                and not structural_results
                and not str(
                    provider_diagnostics.get("structural_context_recovery_status", "")
                ).startswith("failed")
            ):
                provider_diagnostics["structural_context_recovery_status"] = (
                    "completed_without_attachment"
                )
                report_question_progress(
                    self.progress,
                    stage=QuestionProgressStage.recovering_structural_context,
                    status=QuestionProgressStatus.completed,
                    safe_message=(
                        "Related source checks completed without adding admissible context."
                    ),
                )
            if structural_results:
                recovery_request_ids = tuple(
                    canonical_digest(item.model_dump(mode="json")) for item in recovery_requests
                ) + tuple(
                    canonical_digest(
                        {
                            "proposal": item.proposal.model_dump(mode="json"),
                            "mention": item.mention.model_dump(mode="json"),
                        }
                    )
                    for item in reference_requests
                )
                events.append(
                    self._transition(
                        snapshot,
                        request,
                        RunnerState.structural_context_requested,
                        ledger,
                        cause="semantic_context_expansion_requested",
                        inputs=_ordered_unique_event_ids(
                            *(finding.requirement_id for finding in adjacent_findings),
                            *(item.proposal.requirement_id for item in reference_requests),
                        ),
                        outputs=recovery_request_ids,
                    )
                )
                events.append(
                    self._transition(
                        snapshot,
                        request,
                        RunnerState.structural_context_recovered,
                        ledger,
                        cause="authenticated_context_expansion_resolved",
                        inputs=recovery_request_ids,
                        outputs=_ordered_unique_event_ids(
                            *(record.record_id for record in structural_records),
                            *(record.traversal.record_id for record in reference_records),
                        ),
                        diagnostics={
                            "considered_count": sum(
                                record.considered_count for record in structural_records
                            ),
                            "selected_count": sum(
                                record.selected_count for record in structural_records
                            )
                            + sum(len(record.traversal.steps) for record in reference_records),
                            "reference_limitation_count": sum(
                                len(record.limitations) for record in reference_records
                            ),
                        },
                    )
                )
                provider_results = (*provider_results, *structural_results)
                admitted_round = self._admit_provider_results(
                    request=request,
                    planning_context=planning_context,
                    provider_results=provider_results,
                )
                source_leaves = admitted_round.source_leaves
                candidates = admitted_round.candidates
                answer_text = admitted_round.answer_text
                returned_texts = admitted_round.returned_texts
                source_policy_records = admitted_round.source_policy_records
                retrieval_context = admitted_round.retrieval_context
                admission_report = admitted_round.admission_report
                evidence = admitted_round.evidence
                if referenced_figure_evidence:
                    evidence = evidence.model_copy(
                        update={"figure_observations": list(referenced_figure_evidence)}
                    )
                evidence_context = admitted_round.context
                try:
                    structural_admission = self._run_stage(
                        self.stages.admission_gate,
                        evidence_context,
                        ledger,
                        RunnerStage.admission,
                    )
                except Exception as exc:
                    provider_diagnostics["structural_recovery_error"] = type(exc).__name__
                    provider_diagnostics["structural_context_recovery_status"] = (
                        "failed_internal_error"
                    )
                    provider_diagnostics["structural_context_recovery_summary"] = {
                        "status": "failed_internal_error",
                        "considered_count": sum(
                            record.considered_count for record in structural_records
                        ),
                        "selected_count": sum(
                            record.selected_count for record in structural_records
                        ),
                        "admitted_count": 0,
                        "rejected_count": 0,
                        "duplicate_count": sum(
                            record.duplicate_count for record in structural_records
                        ),
                        "omitted_by_limit_count": sum(
                            record.omitted_by_limit_count for record in structural_records
                        ),
                        "reassessment_performed": False,
                        "second_adjacent_requests_ignored": 0,
                    }
                    report_question_progress(
                        self.progress,
                        stage=QuestionProgressStage.recovering_structural_context,
                        status=QuestionProgressStatus.failed,
                        safe_message="Structural context recovery could not be completed.",
                    )
                    return self._terminal_rag(
                        request=request,
                        plan=plan,
                        evidence=evidence,
                        snapshot=snapshot,
                        ledger=ledger,
                        events=events,
                        settings=settings,
                        candidates=candidates,
                        provider_diagnostics=provider_diagnostics,
                        kind=TerminalOutcomeKind.internal_error,
                        message="Structural context recovery could not be completed.",
                        cause=f"structural_recovery_failed:{type(exc).__name__}",
                    )
                events.append(
                    self._transition(
                        snapshot,
                        request,
                        RunnerState.structural_context_admitted,
                        ledger,
                        cause="structural_context_passed_normal_admission",
                        inputs=tuple(
                            candidate.candidate_id
                            for result in structural_results
                            for candidate in result.candidates
                        ),
                        outputs=(
                            *tuple(evidence.source_evidence_ids),
                            *structural_admission.artifact_ids,
                        ),
                        diagnostics={
                            "admitted_count": len(admission_report.admitted_items),
                            "rejected_count": len(admission_report.rejected_candidate_ids),
                        },
                    )
                )
                if request.temporal_conflict_policy.enabled:
                    temporal_audit = _build_authenticated_temporal_conflict_audit(
                        request=request,
                        requirements=requirements,
                        admission_report=admission_report,
                        source_leaves=source_leaves,
                        source_policy_records=source_policy_records,
                        returned_text_by_candidate_id=returned_texts,
                    )
                    suppressed_evidence_ids = temporal_audit.ledger.superseded_evidence_ids
                    provider_diagnostics[_TEMPORAL_AUDIT_DIAGNOSTIC] = temporal_audit.model_dump(
                        mode="json"
                    )
                    evidence_context = _active_evidence_context(
                        context=evidence_context,
                        suppressed_evidence_ids=suppressed_evidence_ids,
                    )
                coverage_report = assess_coverage(
                    request_id=request.request_id,
                    generation_id=request.generation.generation_id,
                    requirements=requirements,
                    admission=admission_report,
                    source_leaves=source_leaves,
                    source_policy_records=source_policy_records,
                    returned_text_by_candidate_id=returned_texts,
                    supplemental_figure_evidence=referenced_figure_evidence,
                    contradictions=(
                        temporal_audit.ledger.unresolved_contradictions
                        if temporal_audit is not None
                        else ()
                    ),
                    suppressed_evidence_ids=suppressed_evidence_ids,
                    semantic_authoritative=request.semantic_authoritative,
                )
                reassessment_evidence = _claim_evidence_from_admission(
                    admission_report=admission_report,
                    source_leaves=source_leaves,
                    source_policy_records=source_policy_records,
                    returned_text_by_candidate_id=returned_texts,
                    suppressed_evidence_ids=suppressed_evidence_ids,
                )
                previously_admitted = {item.source_leaf.evidence_id for item in assessed_evidence}
                newly_admitted = {item.source_leaf.evidence_id for item in reassessment_evidence} - previously_admitted
                recovered_leads = []
                recovery_anchors = []
                for result in structural_results:
                    lead = next((identity for identity in _ranked_evidence_ids_from_candidates(result.candidates)
                                 if identity in newly_admitted), None)
                    if lead is not None:
                        recovered_leads.append(lead)
                        recovery_anchors.extend(result.diagnostics["recovery_anchor_ids"])
                recovery_priority_ids = tuple(dict.fromkeys((*recovered_leads, *recovery_anchors, *recovery_priority_ids)))
                reassessment_source_text, reassessment_omitted = _bounded_semantic_source_text(
                    reassessment_evidence,
                    packet_history=assessment_packets, supplements=supplemental_readings(), stage="structural",
                    fresh_evidence_groups=fresh_evidence_groups,
                    recovery_priority_ids=recovery_priority_ids,
                    ranked_evidence_groups=initial_ranked_groups,
                    material_evidence_groups=material_groups,
                    required_document_ids=required_documents,
                    required_evidence_ids=_source_companion_ids(provider_results, required_only=True),
                    companion_evidence_ids=_source_companion_ids(provider_results),
                    maximum_evidence_items=semantic_native_evidence_limit,
                    preferred_evidence_ids=tuple(
                        leaf.evidence_id for result in structural_results for leaf in result.source_leaves
                    ),
                )
                try:
                    early_decision = assess_packet("structural",
                        plan=_semantic_assessment_plan(
                            plan, provider_diagnostics,
                            supplied_leaf_ids=frozenset(
                                item.source_leaf.leaf_id
                                for item in reassessment_evidence
                                if item.source_leaf.evidence_id in reassessment_source_text
                            ),
                            omitted_evidence_count=reassessment_omitted,
                        ),
                        requirements=requirements,
                        coverage=coverage_report,
                        admission=admission_report,
                        semantic_assessor=self.semantic_sufficiency_assessor,
                        source_text_by_evidence_id=reassessment_source_text,
                        source_document_id_by_evidence_id={
                            item.source_leaf.evidence_id: item.source_leaf.document_id
                            for item in reassessment_evidence
                            if item.source_leaf.evidence_id in reassessment_source_text
                        },
                        supplemental_figure_evidence=referenced_figure_evidence,
                        stale_evidence_ids=suppressed_evidence_ids,
                        semantic_authoritative=True,
                        allow_qualified_unresolved_answers=(
                            request.allow_qualified_unresolved_answers
                        ),
                    )
                except EvidenceInputSizeError as exc:
                    return processing_limited(exc, "structural")
                except Exception as exc:
                    provider_diagnostics["structural_recovery_error"] = type(exc).__name__
                    provider_diagnostics["structural_context_recovery_status"] = (
                        "failed_internal_error"
                    )
                    provider_diagnostics["structural_context_recovery_summary"] = {
                        "status": "failed_internal_error",
                        "considered_count": sum(
                            record.considered_count for record in structural_records
                        ),
                        "selected_count": sum(
                            record.selected_count for record in structural_records
                        ),
                        "admitted_count": 0,
                        "rejected_count": 0,
                        "duplicate_count": sum(
                            record.duplicate_count for record in structural_records
                        ),
                        "omitted_by_limit_count": sum(
                            record.omitted_by_limit_count for record in structural_records
                        ),
                        "reassessment_performed": False,
                        "second_adjacent_requests_ignored": 0,
                    }
                    report_question_progress(
                        self.progress,
                        stage=QuestionProgressStage.recovering_structural_context,
                        status=QuestionProgressStatus.failed,
                        safe_message=("Structural context recovery could not be completed."),
                    )
                    return self._terminal_rag(
                        request=request,
                        plan=plan,
                        evidence=evidence,
                        snapshot=snapshot,
                        ledger=ledger,
                        events=events,
                        settings=settings,
                        candidates=candidates,
                        provider_diagnostics=provider_diagnostics,
                        kind=TerminalOutcomeKind.internal_error,
                        message=provider_failure_message(
                            exc, "Structural context recovery could not be completed."
                        ),
                        cause=f"structural_recovery_failed:{type(exc).__name__}",
                    )
                structural_assessment_packet = tuple(reassessment_source_text.items())
                second_adjacent_requests = sum(
                    finding.adjacent_context_needed
                    for finding in early_decision.requirement_findings
                )
                provider_diagnostics["structural_context_reassessment"] = {
                    "decision": early_decision.model_dump(mode="json"),
                    "supplied_evidence_count": len(reassessment_source_text),
                    "omitted_evidence_count": reassessment_omitted,
                    "second_adjacent_requests_ignored": second_adjacent_requests,
                }
                structural_candidate_ids = {
                    candidate.candidate_id
                    for result in structural_results
                    for candidate in result.candidates
                }
                admitted_structural_candidate_ids = structural_candidate_ids & {
                    candidate_id
                    for item in admission_report.admitted_items
                    for candidate_id in item.candidate_ids
                }
                rejected_structural_candidate_ids = structural_candidate_ids & set(
                    admission_report.rejected_candidate_ids
                )
                provider_diagnostics["structural_context_recovery_status"] = "input_size_limit" if size_fallback else "completed"
                provider_diagnostics["structural_context_recovery_summary"] = {
                    "status": "completed",
                    "considered_count": sum(
                        record.considered_count for record in structural_records
                    ),
                    "selected_count": sum(record.selected_count for record in structural_records),
                    "admitted_count": len(admitted_structural_candidate_ids),
                    "rejected_count": len(rejected_structural_candidate_ids),
                    "duplicate_count": sum(record.duplicate_count for record in structural_records),
                    "omitted_by_limit_count": sum(
                        record.omitted_by_limit_count for record in structural_records
                    ),
                    "reassessment_performed": not size_fallback,
                    "second_adjacent_requests_ignored": second_adjacent_requests,
                }
                coverage_report = _coverage_with_semantic_retrieval_gaps(
                    coverage=coverage_report,
                    decision=early_decision,
                    plan=plan,
                    source_document_id_by_evidence_id={
                        item.source_leaf.evidence_id: item.source_leaf.document_id
                        for item in reassessment_evidence
                        if item.source_leaf.evidence_id in reassessment_source_text
                    },
                    recover_qualified_named_gap=(
                        self.semantic_answer_slice is not None
                        and self.semantic_answer_slice.recover_qualified_named_gap_before_draft
                    ),
                    proposal_missing_requirement_ids=tuple(getattr(
                        getattr(self.semantic_sufficiency_assessor, "last_proposal", None),
                        "missing_requirement_ids", (),
                    )),
                )
                events.append(
                    self._transition(
                        snapshot,
                        request,
                        RunnerState.structural_context_reassessed,
                        ledger,
                        cause="structural_context_semantically_reassessed_once",
                        inputs=_ordered_unique_event_ids(
                            *(record.record_id for record in structural_records)
                        ),
                        outputs=(canonical_digest(early_decision.model_dump(mode="json")),),
                        diagnostics={
                            "second_adjacent_requests_ignored": (second_adjacent_requests)
                        },
                    )
                )
                report_question_progress(
                    self.progress,
                    stage=QuestionProgressStage.recovering_structural_context,
                    status=QuestionProgressStatus.completed,
                    safe_message=(
                        "The earlier evidence assessment was retained because the new material exceeded the input limit."
                        if size_fallback else "Recovered adjacent source context and reassessed the evidence once."
                    ),
                )
            elif (
                recovery_requests
                and "structural_context_recovery_status" not in provider_diagnostics
            ):
                provider_diagnostics["structural_context_recovery_status"] = "no_eligible_neighbour"
                provider_diagnostics["structural_context_recovery_summary"] = {
                    "status": "no_eligible_neighbour",
                    "considered_count": sum(
                        record.considered_count for record in structural_records
                    ),
                    "selected_count": 0,
                    "admitted_count": 0,
                    "rejected_count": 0,
                    "duplicate_count": sum(record.duplicate_count for record in structural_records),
                    "omitted_by_limit_count": sum(
                        record.omitted_by_limit_count for record in structural_records
                    ),
                    "reassessment_performed": False,
                    "second_adjacent_requests_ignored": 0,
                }
                report_question_progress(
                    self.progress,
                    stage=QuestionProgressStage.recovering_structural_context,
                    status=QuestionProgressStatus.completed,
                    safe_message="No eligible adjacent source passage was available.",
                )

            if schedule_entry:
                schedule_entry.update(
                    status=provider_diagnostics.get("structural_context_recovery_status"),
                    considered_neighbours=sum(item.considered_count for item in structural_records),
                    selected_neighbours=sum(item.selected_count for item in structural_records),
                    reference_steps=sum(len(item.traversal.steps) for item in reference_records),
                    reassessed=bool(structural_results),
                )
            # A precise pointer may first appear in the reassessment itself.
            if structural_results and early_decision.status != SufficiencyStatus.sufficient:
                return recover_requested_context(reassessment_evidence, corrective=True)
            return None

        if early_decision is not None:
            terminal = recover_requested_context(early_claim_evidence, corrective=False)
            if terminal is not None:
                return terminal

        coverage_stage = self._run_stage(
            self.stages.coverage_assessor,
            evidence_context,
            ledger,
            RunnerStage.assessment,
        )
        events.append(
            self._transition(
                snapshot,
                request,
                RunnerState.coverage_assessed,
                ledger,
                cause="coverage_assessed",
                inputs=admission.artifact_ids,
                outputs=(
                    canonical_digest(coverage_report.model_dump(mode="json")),
                    *(
                        (canonical_digest(temporal_audit.model_dump(mode="json")),)
                        if temporal_audit is not None
                        else ()
                    ),
                    *coverage_stage.artifact_ids,
                ),
                diagnostics={
                    "coverage": coverage_report.overall.value,
                    **(
                        {
                            "temporal_conflicts": len(
                                temporal_audit.ledger.original_contradictions
                            ),
                            "temporal_conflicts_unresolved": len(
                                temporal_audit.ledger.unresolved_contradictions
                            ),
                            "superseded_evidence_count": len(suppressed_evidence_ids),
                        }
                        if temporal_audit is not None
                        else {}
                    ),
                },
            )
        )
        prior_query_digests = {text_digest(request.user_query.casefold().strip())}
        corrective_diagnostics: list[dict[str, object]] = []
        corrective_excluded_document_ids = _corrective_retrieval_excluded_document_ids(
            request=request,
            source_leaves=source_leaves,
        )
        def retain_reviewed_coverage(cause: str) -> None:
            events.append(self._transition(
                snapshot, request, RunnerState.evidence_admitted, ledger,
                cause=f"{cause}:unchanged_evidence_retained", outputs=tuple(evidence.source_evidence_ids),
            ))
            events.append(self._transition(
                snapshot, request, RunnerState.coverage_assessed, ledger,
                cause=f"{cause}:prior_coverage_retained",
                outputs=(canonical_digest(coverage_report.model_dump(mode="json")),),
            ))

        paper_search = None
        if required_documents and early_decision is not None and all(
            callable(getattr(provider, "retrieve_corrective_scoped", None)) for provider in self.providers
        ):
            seen = {
                leaf.document_id for leaf in source_leaves
                if leaf.evidence_id in reviewed_sources and leaf.source_modality != "publication_details"
            }
            paper_search = _missing_paper_search(
                required_documents, seen, early_decision, requirements, request.question_requirement_plan,
            )
        passage_proposer = getattr(self.follow_up_proposer, "propose_from_passages", None)
        graph_history = None
        if graph_session:
            from super_rag.retrieval.associative_evidence.search import SearchHistory

            graph_history = SearchHistory.from_sources(
                self.providers, request.user_query, request.allowed_document_ids,
                request.question_requirement_plan,
            )
        graph_pending = bool(
            graph_session and request.question_requirement_plan and reviewed_decision
            and reviewed_decision.semantic_assessor_used and reviewed_text and request.passage_fresh_enabled
            and preserved_semantic_answer is None and paper_search is None and not size_fallback
            and self.follow_up_proposer is not None
            and snapshot.retrieval_rounds < request.budget.max_retrieval_rounds
            and ledger.available_for(RunnerStage.retrieval) > 0
        )
        passage_pending = False
        if graph_pending:
            passage_trace["state"] = "pending"
            provider_diagnostics["associative_evidence_search"] = passage_trace
        elif graph_session:
            graph_session.stop("initial assessment unavailable or reserved for ordinary recovery")
        elif request.passage_informed_search:
            passage_trace["state"] = passage_review.eligibility(
                preserved=preserved_semantic_answer is not None,
                limited=size_fallback,
                semantic=request.semantic_authoritative and self.semantic_sufficiency_assessor is not None,
                fresh=request.passage_fresh_enabled,
                available=callable(passage_proposer),
                paper_pending=paper_search is not None,
                remaining_rounds=request.budget.max_retrieval_rounds - snapshot.retrieval_rounds,
                search_available=ledger.available_for(RunnerStage.retrieval) > 0,
                coverage=coverage_report,
            )
            provider_diagnostics["passage_search"] = passage_trace
            passage_pending = passage_trace["state"] == "pending"
        if not graph_pending and not passage_pending and (
            (coverage_report.overall == CoverageStatus.complete and paper_search is None)
            or self.follow_up_proposer is None
        ):
            report_question_progress(
                self.progress,
                stage=QuestionProgressStage.corrective_retrieval,
                status=QuestionProgressStatus.skipped,
                safe_message=(
                    "Every planned requirement is covered; no corrective search is needed."
                    if coverage_report.overall == CoverageStatus.complete
                    else "Corrective retrieval is disabled for this profile."
                ),
            )
        study_session = getattr(self.semantic_answer_slice, "associative_evidence", None)
        corrections = getattr(study_session, "corrections", None)
        while (
            preserved_semantic_answer is None
            and not size_fallback
            and (not corrections or not corrections.lookup)
            and (graph_pending or passage_pending or coverage_report.overall != CoverageStatus.complete
                 or paper_search is not None)
            and self.follow_up_proposer is not None
            and snapshot.retrieval_rounds < request.budget.max_retrieval_rounds
        ):
            try:
                if corrections and not corrections.take(
                    study_session, "initial coverage", coverage=True,
                    detail="named paper" if paper_search else "evidence gap",
                ):
                    break
                propose_wave = getattr(self.follow_up_proposer, "propose_wave", None)
                proposals: tuple[FollowUpProposal, ...]
                missing_paper_ids: tuple[str, ...] = ()
                discovery: PassageDecision | None = None
                if graph_pending:
                    graph_pending = False
                    assert graph_session is not None and graph_history is not None and request.question_requirement_plan
                    passage_trace["state"] = "pending"
                    report_question_progress(
                        self.progress, stage=QuestionProgressStage.corrective_retrieval,
                        status=QuestionProgressStatus.started,
                        safe_message="Checking which parts of the question still need evidence.",
                    )
                    discovery = graph_session.plan_discovery(
                        ledger=ledger,
                        requests=tuple(
                            (r.requirement_id, r.requested_value, r.material)
                            for r in request.question_requirement_plan.requirements
                        ),
                        originals=reviewed_sources, inspected=reviewed_text, intervals=inspected_intervals(),
                        prior_queries=graph_history.broad,
                        covered=bool(
                            coverage_report.overall == CoverageStatus.complete and reviewed_decision
                            and reviewed_decision.disposition == AnswerDisposition.answer
                            and not reviewed_decision.missing_requirement_ids
                            and not reviewed_decision.weak_requirement_ids
                            and not reviewed_decision.contradictory_requirement_ids
                        ),
                        restrictions={r.requirement_id: tuple(sorted(r.allowed_document_ids)) for r in requirements},
                        rounds=request.budget.max_retrieval_rounds - snapshot.retrieval_rounds,
                    )
                    graph_session.guard()
                    passage_trace.update(passage_review.summary(discovery))
                    if not discovery.links:
                        report_question_progress(
                            self.progress, stage=QuestionProgressStage.corrective_retrieval,
                            status=QuestionProgressStatus.skipped,
                            safe_message="No additional search was suggested by the checked links.",
                        )
                        # Ordinary follow-ups retain their normal allowance.
                        continue
                    proposals = tuple(link.follow_up for link in discovery.links)
                elif passage_pending:
                    # Only this first visit has access to the initial ranked source pool.
                    # A failed/empty suggestion cannot start another discovery attempt.
                    passage_pending = False
                    if request.cancellation.cancelled:
                        raise SemanticCancellationError("passage search was cancelled")
                    report_question_progress(
                        self.progress, stage=QuestionProgressStage.corrective_retrieval,
                        status=QuestionProgressStatus.started,
                        safe_message="Checking the first passages for clues to additional evidence.",
                    )
                    originals = passage_review.discovery_sources(
                        _claim_evidence_from_admission(
                            admission_report=admission_report, source_leaves=source_leaves,
                            source_policy_records=source_policy_records,
                            returned_text_by_candidate_id=returned_texts,
                            suppressed_evidence_ids=suppressed_evidence_ids,
                        ),
                        initial_ranked_evidence_ids,
                        _source_companion_ids(provider_results, required_only=True),
                        reviewed_text,
                    )
                    assert callable(passage_proposer)
                    discovery = passage_proposer(
                        request_id=request.request_id, question=request.user_query,
                        needs=passage_review.search_needs(plan, requirements, coverage_report, early_decision),
                        passages=originals,
                        previous_queries=(
                            *(query for hop in plan.hops for query in hop.search_queries),
                            *(query for need in plan.retrieval_obligations for query in need.query_expansions),
                        ),
                        protected_tasks=passage_review.release_tasks(
                            coverage_report,
                            getattr(self.semantic_answer_slice, "maximum_claim_closure_attempts", 1),
                            decomposed_scopes=(
                                request.maximum_decomposed_scopes if request.question_requirement_plan
                                and request.question_requirement_plan.decomposed_scope_reading_required
                                else 0
                            ),
                        ),
                    )
                    passage_trace.update(passage_review.summary(discovery))
                    if request.cancellation.cancelled:
                        raise SemanticCancellationError("passage search was cancelled")
                    if not discovery.links:
                        report_question_progress(
                            self.progress, stage=QuestionProgressStage.corrective_retrieval,
                            status=QuestionProgressStatus.skipped,
                            safe_message="Keeping the existing evidence without a passage-informed search.",
                        )
                        # Ordinary gaps still get the normal corrective search.
                        continue
                    proposals = tuple(link.follow_up for link in discovery.links)
                elif paper_search is not None:
                    proposals = (paper_search,)
                    missing_paper_ids = paper_search.document_ids
                    paper_search = None  # One scoped search consumes one ordinary corrective round.
                elif callable(propose_wave):
                    proposals = tuple(
                        propose_wave(
                            plan=plan,
                            coverage=coverage_report,
                            round_number=snapshot.retrieval_rounds,
                        )
                    )
                else:
                    proposal = self.follow_up_proposer.propose(
                        plan=plan,
                        coverage=coverage_report,
                        round_number=snapshot.retrieval_rounds,
                    )
                    proposals = (proposal,) if proposal is not None else ()
            except SemanticPreDispatchRejectedError:
                if not passage_trace or passage_trace["state"] != "pending":
                    raise
                passage_trace["state"] = "disclosure_rejected"
                return self._terminal_rag(
                    request=request, plan=plan, evidence=evidence, snapshot=snapshot,
                    ledger=ledger, events=events, settings=settings, candidates=candidates,
                    provider_diagnostics=provider_diagnostics,
                    kind=TerminalOutcomeKind.security_blocked,
                    message="The source disclosure for passage search was not authorized.",
                    cause="passage_search_disclosure_rejected",
                )
            except SemanticCancellationError:
                if passage_trace and passage_trace["state"] in ("pending", "proposed"):
                    passage_trace["state"] = "cancelled"
                return self._terminal_rag(
                    request=request,
                    plan=plan,
                    evidence=evidence,
                    snapshot=snapshot,
                    ledger=ledger,
                    events=events,
                    settings=settings,
                    candidates=candidates,
                    provider_diagnostics=provider_diagnostics,
                    kind=TerminalOutcomeKind.cancelled,
                    message="Semantic corrective retrieval was cancelled.",
                    cause="semantic_follow_up_cancelled",
                )
            except (SemanticBudgetExceededError, TimeoutError) as exc:
                return self._terminal_rag(
                    request=request,
                    plan=plan,
                    evidence=evidence,
                    snapshot=snapshot,
                    ledger=ledger,
                    events=events,
                    settings=settings,
                    candidates=candidates,
                    provider_diagnostics={
                        **provider_diagnostics,
                        "follow_up_proposal_failure": type(exc).__name__,
                    },
                    kind=TerminalOutcomeKind.timeout,
                    message="Semantic corrective retrieval reached its deadline.",
                    cause="semantic_follow_up_timeout",
                )
            except SemanticProviderUnavailableError as exc:
                return self._terminal_rag(
                    request=request,
                    plan=plan,
                    evidence=evidence,
                    snapshot=snapshot,
                    ledger=ledger,
                    events=events,
                    settings=settings,
                    candidates=candidates,
                    provider_diagnostics={
                        **provider_diagnostics,
                        "follow_up_proposal_failure": type(exc).__name__,
                    },
                    kind=TerminalOutcomeKind.provider_unavailable,
                    message=provider_failure_message(
                        exc, "The semantic provider became unavailable during corrective retrieval."
                    ),
                    cause="semantic_follow_up_provider_unavailable",
                )
            except (SemanticInvalidOutputError, ValueError) as exc:
                if graph_session and graph_session.terminal:
                    passage_trace["state"] = "unverified_reading"
                    return self._terminal_rag(
                        request=request, plan=plan, evidence=evidence, snapshot=snapshot,
                        ledger=ledger, events=events, settings=settings, candidates=candidates,
                        provider_diagnostics={**provider_diagnostics, "graph_reader_error": type(exc).__name__},
                        kind=TerminalOutcomeKind.processing_limited,
                        message="The evidence links could not be checked within this request.",
                        cause="graph_reading_unverified",
                    )
                corrective_diagnostics.append(
                    {
                        "round": snapshot.retrieval_rounds,
                        "status": "rejected",
                        "reason": type(exc).__name__,
                        "requirement_ids": (),
                    }
                )
                provider_diagnostics = {
                    **provider_diagnostics,
                    "follow_up_proposal_failure": type(exc).__name__,
                    "corrective_retrieval": corrective_diagnostics,
                }
                report_question_progress(
                    self.progress,
                    stage=QuestionProgressStage.corrective_retrieval,
                    status=QuestionProgressStatus.completed,
                    safe_message=(
                        "Could not validate a corrective search proposal; continuing "
                        "with the admitted evidence."
                    ),
                )
                break
            if not proposals:
                corrective_diagnostics.append(
                    {
                        "round": snapshot.retrieval_rounds,
                        "status": "skipped",
                        "reason": "no_valid_ready_requirement",
                    }
                )
                report_question_progress(
                    self.progress,
                    stage=QuestionProgressStage.corrective_retrieval,
                    status=QuestionProgressStatus.skipped,
                    safe_message="No safe corrective query was available for the remaining gap.",
                )
                break
            try:
                if corrections:
                    # The earlier coverage check and the later reviewer share this one search.
                    proposals = proposals[:1]
                # Only a reviewed requirement can supply a missing document restriction.
                # A citation from a different requirement cannot bind this query.
                proposals = tuple(_bind_requirement_documents(item, requirements) for item in proposals)
                wave_exclusions = corrective_excluded_document_ids
                if corrections:
                    from super_rag.retrieval.associative_evidence.search import SearchHistory

                    history = SearchHistory.from_sources(
                        self.providers, request.user_query, request.allowed_document_ids,
                        request.question_requirement_plan,
                    )
                    wave_exclusions = history.diversity_exclusions(wave_exclusions, proposals)
                if graph_history is not None and discovery:
                    wave_exclusions = graph_history.diversity_exclusions(wave_exclusions, proposals)
                navigation_focus: frozenset[str] = frozenset()
                if graph_history is not None:
                    navigation_focus = self._navigation_focus(
                        request, proposals, wave_exclusions, coverage_report, requirements,
                    )
                    from copy import copy

                    proposed = proposals
                    candidate_history = copy(graph_history)
                    proposals, retained = candidate_history.prepare(
                        proposals, excluded=wave_exclusions, focus=navigation_focus,
                    )
                    if discovery and graph_session:
                        for pos, p in enumerate(proposed):
                            if pos not in retained:
                                graph_session.decision(p, "declined", "repeated search in scope")
                        if not proposals:
                            graph_session.stop("repeated search in scope")
                    if not proposals:
                        corrective_diagnostics.append({
                            "round": snapshot.retrieval_rounds,
                            "status": "skipped", "reason": "repeated_search_in_scope",
                        })
                        provider_diagnostics["corrective_retrieval"] = corrective_diagnostics
                        if discovery:
                            passage_trace["state"] = "no_lead"
                            continue
                        break
                    if discovery:
                        from dataclasses import replace as replace_search

                        discovery = replace_search(discovery, links=tuple(
                            replace_search(discovery.links[i], follow_up=proposal)
                            for i, proposal in zip(retained, proposals, strict=True)
                        ))
                        passage_trace.update(passage_review.summary(discovery))
                validated_follow_ups = []
                # The same words searched inside a previously missing paper are a new query.
                wave_query_digests = set() if missing_paper_ids else set(prior_query_digests)
                for proposal in proposals:
                    validated = validate_follow_up(
                        proposal=proposal,
                        requirements=requirements,
                        current_round=snapshot.retrieval_rounds,
                        max_rounds=request.budget.max_retrieval_rounds,
                        prior_query_digests=(frozenset() if graph_history is not None else frozenset(wave_query_digests)),
                        authenticated_document_ids=frozenset(
                            leaf.document_id for leaf in source_leaves
                        ).union(missing_paper_ids, navigation_focus).union(
                            request.allowed_document_ids if graph_history is not None else (),
                        ),
                    )
                    validated_follow_ups.append(validated)
                    wave_query_digests.add(validated.query_digest)
                if graph_history is not None:
                    graph_history = candidate_history
            except ValueError as exc:
                if graph_session and discovery:
                    for link in discovery.links:
                        graph_session.decision(link.follow_up, "declined", "requirement or document scope")
                    graph_session.stop("query failed validation")
                corrective_diagnostics.append(
                    {
                        "round": snapshot.retrieval_rounds,
                        "status": "rejected",
                        "reason": type(exc).__name__,
                        "requirement_ids": tuple(
                            dict.fromkeys(
                                requirement_id
                                for item in proposals
                                for requirement_id in item.requirement_ids
                            )
                        ),
                    }
                )
                provider_diagnostics = {
                    **provider_diagnostics,
                    "follow_up_rejected": type(exc).__name__,
                    "corrective_retrieval": corrective_diagnostics,
                }
                report_question_progress(
                    self.progress,
                    stage=QuestionProgressStage.corrective_retrieval,
                    status=QuestionProgressStatus.completed,
                    safe_message="Rejected a corrective query that did not satisfy its scope controls.",
                )
                if graph_session and discovery:
                    # No graph search was sent. The ordinary proposer may still cover a gap.
                    continue
                break
            report_question_progress(
                self.progress,
                stage=QuestionProgressStage.corrective_retrieval,
                status=QuestionProgressStatus.started,
                safe_message=(
                    "Searching for additional evidence suggested by the first passages."
                    if discovery else
                    f"Running {len(proposals)} bounded corrective search"
                    f"{'es' if len(proposals) != 1 else ''} for named evidence gaps."
                ),
            )
            events.append(
                self._transition(
                    snapshot,
                    request,
                    RunnerState.retrieval_running,
                    ledger,
                    cause="validated_passage_search" if discovery else "validated_bounded_follow_up",
                    inputs=tuple(item.proposal_id for item in proposals),
                    outputs=tuple(item.query_digest for item in validated_follow_ups),
                )
            )
            try:
                if graph_session and discovery:
                    for proposal in proposals:
                        graph_session.decision(proposal, "accepted", "validated local search")
                with graph_session.time_search(ledger) if graph_session else nullcontext():
                    follow_up_results, follow_up_diagnostics = self._retrieve_wave(
                        request,
                        ledger,
                        proposals=proposals,
                        discovery=discovery is not None,
                        excluded_document_ids=wave_exclusions,
                        # Graph follow-ups already have the focus, even if its query was removed.
                        coverage_report=coverage_report if graph_history is None else None,
                        requirements=requirements,
                    )
                earlier_ids = frozenset(item.evidence_id for item in admission_report.admitted_items)
                fresh_evidence_groups = _fresh_query_evidence_groups(
                    follow_up_results, earlier_ids=frozenset() if discovery else earlier_ids,
                    single_query=bool(discovery) and len(proposals) == 1,
                )
                if graph_session and discovery:
                    graph_session.guard()
                    for proposal, hits in zip(proposals, fresh_evidence_groups, strict=True):
                        graph_session.decision(proposal, "returned", hits=hits)
                if discovery:
                    fresh_evidence_groups = passage_review.uninspected_partners(
                        discovery.links, fresh_evidence_groups,
                        passage_review.active_originals(_claim_evidence_from_admission(
                            admission_report=admission_report, source_leaves=source_leaves,
                            source_policy_records=source_policy_records,
                            returned_text_by_candidate_id=returned_texts,
                            suppressed_evidence_ids=suppressed_evidence_ids,
                        )),
                        reviewed_text, earlier_ids,
                    )
                if missing_paper_ids and not any(fresh_evidence_groups):
                    corrective_diagnostics.append({
                        "round": snapshot.retrieval_rounds, "status": "no_new_evidence",
                        "reason": "missing_required_document", "document_ids": missing_paper_ids,
                    })
                    provider_diagnostics["corrective_retrieval"] = corrective_diagnostics
                    retain_reviewed_coverage("required_document_search_empty")
                    break
                combined_results = (*provider_results, *follow_up_results)
                admitted_round = self._admit_provider_results(
                    request=request,
                    planning_context=planning_context,
                    provider_results=combined_results,
                )
                if discovery and not any(
                    item.evidence_id not in earlier_ids or any(
                        item.evidence_id in group for group in fresh_evidence_groups
                    )
                    for item in admitted_round.admission_report.admitted_items
                ):
                    passage_trace["state"] = "no_new_evidence"
                    prior_query_digests.update(item.query_digest for item in validated_follow_ups)
                    fresh_evidence_groups = ()
                    report_question_progress(
                        self.progress, stage=QuestionProgressStage.corrective_retrieval,
                        status=QuestionProgressStatus.completed,
                        safe_message="The additional search found no new permitted passages.",
                    )
                    if graph_session:
                        graph_session.stop("no new permitted passages")
                    retain_reviewed_coverage("passage_search_empty")
                    continue
                provider_results = combined_results
                structural_assessment_packet = None
                if not discovery:
                    recovery_priority_ids = ()
            except (
                BudgetExhaustedError,
                TimeoutError,
                ProviderExecutionError,
                RuntimeError,
            ) as exc:
                if discovery and graph_session:
                    for proposal in proposals:
                        graph_session.decision(proposal, "failed", type(exc).__name__)
                    graph_session.stop("search unavailable")
                if discovery and graph_session is None and not request.cancellation.cancelled and isinstance(
                    exc, (_AllProvidersUnavailableError, _CorrectiveRetrievalFailedError)
                ):
                    passage_trace["state"] = "unavailable"
                    prior_query_digests.update(item.query_digest for item in validated_follow_ups)
                    report_question_progress(
                        self.progress, stage=QuestionProgressStage.corrective_retrieval,
                        status=QuestionProgressStatus.skipped,
                        safe_message="The additional search was unavailable. Keeping the reviewed sources.",
                    )
                    retain_reviewed_coverage("passage_search_unavailable")
                    continue
                if discovery:
                    passage_trace["state"] = "failed"
                follow_up_failure_detail = type(exc).__name__ if discovery else str(exc)[:1_000]
                LOGGER.warning(
                    "Corrective retrieval failed during provider execution or identity "
                    "admission: %s",
                    follow_up_failure_detail,
                )
                corrective_diagnostics.append(
                    {
                        "round": snapshot.retrieval_rounds,
                        "status": "failed",
                        "reason": type(exc).__name__,
                        "detail": follow_up_failure_detail,
                        "requirement_ids": tuple(
                            dict.fromkeys(
                                requirement_id
                                for item in proposals
                                for requirement_id in item.requirement_ids
                            )
                        ),
                    }
                )
                if missing_paper_ids and not request.cancellation.cancelled and isinstance(
                    exc, (BudgetExhaustedError, TimeoutError, _AllProvidersUnavailableError)
                ):
                    provider_diagnostics["corrective_retrieval"] = corrective_diagnostics
                    retain_reviewed_coverage("required_document_search_unavailable")
                    break
                if discovery and request.cancellation.cancelled and not request.cancellation.deadline_expired:
                    failure_kind = TerminalOutcomeKind.cancelled
                    failure_message = "The additional search was cancelled."
                elif isinstance(exc, ProviderExecutionError):
                    failure_kind = TerminalOutcomeKind.security_blocked
                    failure_message = "Follow-up candidates failed identity admission."
                elif isinstance(exc, BudgetExhaustedError | TimeoutError):
                    failure_kind = TerminalOutcomeKind.timeout
                    failure_message = "The bounded follow-up retrieval timed out."
                else:
                    failure_kind = TerminalOutcomeKind.provider_unavailable
                    failure_message = "The bounded follow-up provider was unavailable."
                if discovery:
                    passage_trace["state"] = failure_kind.value
                return self._terminal_rag(
                    request=request,
                    plan=plan,
                    evidence=evidence,
                    snapshot=snapshot,
                    ledger=ledger,
                    events=events,
                    settings=settings,
                    candidates=candidates,
                    provider_diagnostics={
                        **provider_diagnostics,
                        "follow_up_failure": type(exc).__name__,
                        "follow_up_failure_detail": follow_up_failure_detail,
                        "corrective_retrieval": corrective_diagnostics,
                    },
                    kind=failure_kind,
                    message=failure_message,
                    cause=f"follow_up_failed:{type(exc).__name__}",
                )
            provider_diagnostics = {
                **provider_diagnostics,
                "follow_up": follow_up_diagnostics,
            }
            corrective_diagnostics.append(
                {
                    "round": snapshot.retrieval_rounds,
                    "status": "successful",
                    **({"reason": "missing_required_document"} if missing_paper_ids else {}),
                    "requirement_ids": tuple(
                        dict.fromkeys(
                            requirement_id
                            for item in proposals
                            for requirement_id in item.requirement_ids
                        )
                    ),
                    "query_digests": tuple(item.query_digest for item in validated_follow_ups),
                    "document_ids": tuple(
                        dict.fromkeys(
                            document_id for item in proposals for document_id in item.document_ids
                        )
                    ),
                }
            )
            provider_diagnostics["corrective_retrieval"] = corrective_diagnostics
            report_question_progress(
                self.progress,
                stage=QuestionProgressStage.corrective_retrieval,
                status=QuestionProgressStatus.completed,
                safe_message="Admitted corrective candidates and rechecking requirement coverage.",
            )
            source_leaves = admitted_round.source_leaves
            candidates = admitted_round.candidates
            answer_text = admitted_round.answer_text
            returned_texts = admitted_round.returned_texts
            source_policy_records = admitted_round.source_policy_records
            retrieval_context = admitted_round.retrieval_context
            admission_report = admitted_round.admission_report
            evidence = admitted_round.evidence
            if referenced_figure_evidence:
                evidence = evidence.model_copy(
                    update={"figure_observations": list(referenced_figure_evidence)}
                )
            evidence_context = admitted_round.context
            admission = self._run_stage(
                self.stages.admission_gate,
                evidence_context,
                ledger,
                RunnerStage.admission,
            )
            events.append(
                self._transition(
                    snapshot,
                    request,
                    RunnerState.evidence_admitted,
                    ledger,
                    cause="follow_up_evidence_admitted",
                    inputs=tuple(candidate.candidate_id for candidate in candidates),
                    outputs=tuple(evidence.source_evidence_ids) + admission.artifact_ids,
                    diagnostics={
                        "admitted_count": len(admission_report.admitted_items),
                        "rejected_count": len(admission_report.rejected_candidate_ids),
                    },
                )
            )
            if request.temporal_conflict_policy.enabled:
                try:
                    temporal_audit = _build_authenticated_temporal_conflict_audit(
                        request=request,
                        requirements=requirements,
                        admission_report=admission_report,
                        source_leaves=source_leaves,
                        source_policy_records=source_policy_records,
                        returned_text_by_candidate_id=returned_texts,
                    )
                except Exception as exc:
                    return self._terminal_rag(
                        request=request,
                        plan=plan,
                        evidence=evidence,
                        snapshot=snapshot,
                        ledger=ledger,
                        events=events,
                        settings=settings,
                        candidates=candidates,
                        provider_diagnostics={
                            **provider_diagnostics,
                            "temporal_conflict_error": type(exc).__name__,
                        },
                        kind=TerminalOutcomeKind.internal_error,
                        message="Authenticated temporal conflict processing failed closed.",
                        cause=f"follow_up_temporal_conflict_failed:{type(exc).__name__}",
                    )
                suppressed_evidence_ids = temporal_audit.ledger.superseded_evidence_ids
                provider_diagnostics = {
                    **provider_diagnostics,
                    _TEMPORAL_AUDIT_DIAGNOSTIC: temporal_audit.model_dump(mode="json"),
                }
                evidence_context = _active_evidence_context(
                    context=evidence_context,
                    suppressed_evidence_ids=suppressed_evidence_ids,
                )
            coverage_report = assess_coverage(
                request_id=request.request_id,
                generation_id=request.generation.generation_id,
                requirements=requirements,
                admission=admission_report,
                source_leaves=source_leaves,
                source_policy_records=source_policy_records,
                returned_text_by_candidate_id=returned_texts,
                supplemental_figure_evidence=referenced_figure_evidence,
                contradictions=(
                    temporal_audit.ledger.unresolved_contradictions
                    if temporal_audit is not None
                    else ()
                ),
                suppressed_evidence_ids=suppressed_evidence_ids,
                semantic_authoritative=request.semantic_authoritative,
            )
            if (
                preserved_semantic_answer is None
                and request.semantic_authoritative
                and self.semantic_sufficiency_assessor is not None
            ):
                report_question_progress(
                    self.progress,
                    stage=QuestionProgressStage.assessing_relevance,
                    status=QuestionProgressStatus.started,
                    safe_message=(
                        "Checking whether the corrective evidence resolves the named meaning gaps."
                    ),
                )
                try:
                    corrective_claim_evidence = _claim_evidence_from_admission(
                        admission_report=admission_report,
                        source_leaves=source_leaves,
                        source_policy_records=source_policy_records,
                        returned_text_by_candidate_id=returned_texts,
                        suppressed_evidence_ids=suppressed_evidence_ids,
                    )
                    if discovery:
                        active = passage_review.active_originals(corrective_claim_evidence)
                        fresh_evidence_groups = passage_review.order_connections(
                            question=request.user_query, connections=discovery.links,
                            groups=fresh_evidence_groups, originals=active, trace=passage_trace,
                            earlier_ids=earlier_ids,
                        )
                        protected = tuple(
                            key for key in getattr(
                                self.semantic_sufficiency_assessor, "last_referenced_evidence_ids", ()
                            ) if key in active
                        )
                        priorities = linked_priority(
                            tuple(key for key in initial_ranked_evidence_ids if key in active),
                            tuple((link.source_id, group) for link, group in zip(
                                discovery.links, fresh_evidence_groups, strict=True
                            ) if link.source_id in active),
                            protected=protected,
                        )
                        recovery_priority_ids = tuple(dict.fromkeys((*recovery_priority_ids, *priorities)))
                    corrective_source_text, corrective_evidence_omitted = (
                        _bounded_semantic_source_text(
                            corrective_claim_evidence,
                            packet_history=assessment_packets, supplements=supplemental_readings(), stage="corrective",
                            recovery_priority_ids=recovery_priority_ids,
                            ranked_evidence_groups=initial_ranked_groups,
                            material_evidence_groups=material_groups,
                            required_document_ids=required_documents,
                            required_evidence_ids=_source_companion_ids(provider_results, required_only=True),
                            companion_evidence_ids=_source_companion_ids(provider_results),
                            fresh_evidence_groups=fresh_evidence_groups,
                            maximum_evidence_items=semantic_native_evidence_limit,
                            preferred_evidence_ids=tuple(
                                getattr(
                                    self.semantic_sufficiency_assessor,
                                    "last_referenced_evidence_ids",
                                    (),
                                )
                            ),
                            continuity_evidence_ids=initial_ranked_evidence_ids,
                        )
                    )
                    corrective_decision = assess_packet("corrective",
                        plan=_semantic_assessment_plan(
                            plan, provider_diagnostics,
                            supplied_leaf_ids=frozenset(
                                item.source_leaf.leaf_id
                                for item in corrective_claim_evidence
                                if item.source_leaf.evidence_id in corrective_source_text
                            ),
                            omitted_evidence_count=corrective_evidence_omitted,
                        ),
                        requirements=requirements,
                        coverage=coverage_report,
                        admission=admission_report,
                        semantic_assessor=self.semantic_sufficiency_assessor,
                        source_text_by_evidence_id=corrective_source_text,
                        source_document_id_by_evidence_id={
                            item.source_leaf.evidence_id: item.source_leaf.document_id
                            for item in corrective_claim_evidence
                            if item.source_leaf.evidence_id in corrective_source_text
                        },
                        supplemental_figure_evidence=referenced_figure_evidence,
                        stale_evidence_ids=suppressed_evidence_ids,
                        semantic_authoritative=True,
                        allow_qualified_unresolved_answers=(
                            request.allow_qualified_unresolved_answers
                        ),
                    )
                    semantic_proposal = getattr(
                        self.semantic_sufficiency_assessor,
                        "last_proposal",
                        None,
                    )
                    coverage_report = _coverage_with_semantic_retrieval_gaps(
                        coverage=coverage_report,
                        decision=corrective_decision,
                        plan=plan,
                        source_document_id_by_evidence_id={
                            item.source_leaf.evidence_id: item.source_leaf.document_id
                            for item in corrective_claim_evidence
                            if item.source_leaf.evidence_id in corrective_source_text
                        },
                        recover_qualified_named_gap=(
                            self.semantic_answer_slice is not None
                            and self.semantic_answer_slice.recover_qualified_named_gap_before_draft
                        ),
                        proposal_missing_requirement_ids=tuple(
                            getattr(semantic_proposal, "missing_requirement_ids", ())
                        ),
                    )
                    early_decision = corrective_decision
                    corrective_semantic_diagnostics = list(
                        provider_diagnostics.get(
                            "corrective_semantic_reassessments",
                            [],
                        )
                    )
                    corrective_semantic_diagnostics.append(
                        {
                            "round": snapshot.retrieval_rounds,
                            "status": corrective_decision.status.value,
                            "disposition": corrective_decision.disposition.value,
                            "missing_requirement_ids": list(
                                corrective_decision.missing_requirement_ids
                            ),
                            "weak_requirement_ids": list(corrective_decision.weak_requirement_ids),
                            "omitted_evidence_count": corrective_evidence_omitted,
                        }
                    )
                    provider_diagnostics["corrective_semantic_reassessments"] = (
                        corrective_semantic_diagnostics
                    )
                except EvidenceInputSizeError as exc:
                    return processing_limited(exc, "corrective")
                except SemanticCancellationError:
                    return self._terminal_rag(
                        request=request,
                        plan=plan,
                        evidence=evidence,
                        snapshot=snapshot,
                        ledger=ledger,
                        events=events,
                        settings=settings,
                        candidates=candidates,
                        provider_diagnostics=provider_diagnostics,
                        kind=TerminalOutcomeKind.cancelled,
                        message="Semantic corrective evidence assessment was cancelled.",
                        cause="semantic_corrective_reassessment_cancelled",
                    )
                except (SemanticBudgetExceededError, TimeoutError) as exc:
                    return self._terminal_rag(
                        request=request,
                        plan=plan,
                        evidence=evidence,
                        snapshot=snapshot,
                        ledger=ledger,
                        events=events,
                        settings=settings,
                        candidates=candidates,
                        provider_diagnostics={
                            **provider_diagnostics,
                            "semantic_corrective_reassessment_error": type(exc).__name__,
                        },
                        kind=TerminalOutcomeKind.timeout,
                        message="Semantic corrective evidence assessment reached its deadline.",
                        cause="semantic_corrective_reassessment_timeout",
                    )
                except SemanticProviderUnavailableError as exc:
                    return self._terminal_rag(
                        request=request,
                        plan=plan,
                        evidence=evidence,
                        snapshot=snapshot,
                        ledger=ledger,
                        events=events,
                        settings=settings,
                        candidates=candidates,
                        provider_diagnostics={
                            **provider_diagnostics,
                            "semantic_corrective_reassessment_error": type(exc).__name__,
                        },
                        kind=TerminalOutcomeKind.provider_unavailable,
                        message=provider_failure_message(
                            exc, "The semantic provider was unavailable while checking the "
                            "corrective evidence."
                        ),
                        cause="semantic_corrective_reassessment_provider_unavailable",
                    )
                except Exception as exc:
                    return self._terminal_rag(
                        request=request,
                        plan=plan,
                        evidence=evidence,
                        snapshot=snapshot,
                        ledger=ledger,
                        events=events,
                        settings=settings,
                        candidates=candidates,
                        provider_diagnostics={
                            **provider_diagnostics,
                            "semantic_corrective_reassessment_error": type(exc).__name__,
                            **(
                                {"semantic_corrective_reassessment_error_code": error_code}
                                if isinstance(
                                    error_code := getattr(exc, "error_code", None),
                                    str,
                                )
                                else {}
                            ),
                        },
                        kind=TerminalOutcomeKind.internal_error,
                        message=(
                            "Semantic corrective evidence assessment could not be closed safely."
                        ),
                        cause=(f"semantic_corrective_reassessment_failed:{type(exc).__name__}"),
                    )
                report_question_progress(
                    self.progress,
                    stage=QuestionProgressStage.assessing_relevance,
                    status=QuestionProgressStatus.completed,
                    safe_message=(
                        "The earlier evidence assessment was retained because the new material exceeded the input limit."
                        if size_fallback else "Corrective evidence was checked against the named meaning gaps."
                    ),
                )
                terminal = recover_requested_context(corrective_claim_evidence, corrective=True)
                if terminal is not None:
                    return terminal

            coverage_stage = self._run_stage(
                self.stages.coverage_assessor,
                evidence_context,
                ledger,
                RunnerStage.assessment,
            )
            events.append(
                self._transition(
                    snapshot,
                    request,
                    RunnerState.coverage_assessed,
                    ledger,
                    cause="follow_up_coverage_assessed",
                    inputs=admission.artifact_ids,
                    outputs=(
                        canonical_digest(coverage_report.model_dump(mode="json")),
                        *(
                            (canonical_digest(temporal_audit.model_dump(mode="json")),)
                            if temporal_audit is not None
                            else ()
                        ),
                        *coverage_stage.artifact_ids,
                    ),
                    diagnostics={
                        "coverage": coverage_report.overall.value,
                        **(
                            {
                                "temporal_conflicts": len(
                                    temporal_audit.ledger.original_contradictions
                                ),
                                "temporal_conflicts_unresolved": len(
                                    temporal_audit.ledger.unresolved_contradictions
                                ),
                                "superseded_evidence_count": len(suppressed_evidence_ids),
                            }
                            if temporal_audit is not None
                            else {}
                        ),
                    },
                )
            )
            prior_query_digests.update(item.query_digest for item in validated_follow_ups)
            if discovery and graph_session and graph_history is not None:
                graph_pending = graph_session.reassessed(
                    reviewed_text, getattr(self.semantic_sufficiency_assessor, "last_referenced_evidence_ids", ()),
                    remaining=request.budget.max_retrieval_rounds - snapshot.retrieval_rounds,
                    limited=(
                        size_fallback or reviewed_decision is None
                        or ledger.available_for(RunnerStage.retrieval) <= 0
                    ),
                    prior_queries=graph_history.broad,
                )
        covered_requirement_count = sum(
            item.state.value == "covered" for item in coverage_report.requirements
        )
        report_question_progress(
            self.progress,
            stage=QuestionProgressStage.checking_coverage,
            status=QuestionProgressStatus.completed,
            safe_message=(
                f"Retrieved candidate support for {covered_requirement_count} of "
                f"{len(coverage_report.requirements)} planned requirements; semantic "
                "review may still qualify that support."
            ),
        )
        try:
            final_claim_evidence: tuple[ClaimEvidence, ...] = ()
            final_evidence_omitted = 0
            if preserved_semantic_answer is not None:
                final_claim_evidence = _claim_evidence_from_admission(
                    admission_report=admission_report,
                    source_leaves=source_leaves,
                    source_policy_records=source_policy_records,
                    returned_text_by_candidate_id=returned_texts,
                    suppressed_evidence_ids=suppressed_evidence_ids,
                )
                assert preserved_semantic_evidence_id_by_alias is not None
                _validate_preserved_semantic_answer(
                    request=request,
                    semantic_answer=preserved_semantic_answer,
                    evidence_id_by_alias=preserved_semantic_evidence_id_by_alias,
                    claim_evidence=final_claim_evidence,
                    referenced_figure_evidence=referenced_figure_evidence,
                )
                mapped_evidence_ids = set(preserved_semantic_evidence_id_by_alias.values())
                semantic_source_text = {
                    item.source_leaf.evidence_id: item.source_text
                    for item in final_claim_evidence
                    if item.source_leaf.evidence_id in mapped_evidence_ids
                }
                sufficiency_decision = _preserved_semantic_sufficiency_decision(
                    request=request,
                    requirements=requirements,
                    coverage=coverage_report,
                    semantic_answer=preserved_semantic_answer,
                    evidence_id_by_alias=preserved_semantic_evidence_id_by_alias,
                )
                provider_diagnostics["preserved_semantic_sufficiency"] = {
                    "source": "closed_evidence_pack",
                    "semantic_model_calls_skipped": True,
                    "mapped_evidence_count": len(mapped_evidence_ids),
                }
            elif size_fallback:
                semantic_source_text = reviewed_text
            elif self.semantic_sufficiency_assessor is not None:
                final_claim_evidence = _claim_evidence_from_admission(
                    admission_report=admission_report,
                    source_leaves=source_leaves,
                    source_policy_records=source_policy_records,
                    returned_text_by_candidate_id=returned_texts,
                    suppressed_evidence_ids=suppressed_evidence_ids,
                )
                final_evidence_ids = tuple(
                    item.source_leaf.evidence_id for item in final_claim_evidence
                )
                semantic_source_text, final_evidence_omitted = _bounded_semantic_source_text(
                    final_claim_evidence,
                    packet_history=assessment_packets, supplements=supplemental_readings(), stage="final",
                    recovery_priority_ids=recovery_priority_ids,
                    ranked_evidence_groups=initial_ranked_groups,
                    material_evidence_groups=material_groups,
                    required_document_ids=required_documents,
                    required_evidence_ids=_source_companion_ids(provider_results, required_only=True),
                    companion_evidence_ids=_source_companion_ids(provider_results),
                    fresh_evidence_groups=fresh_evidence_groups,
                    maximum_evidence_items=semantic_native_evidence_limit,
                    preferred_evidence_ids=tuple(
                        getattr(
                            self.semantic_sufficiency_assessor,
                            "last_referenced_evidence_ids",
                            (),
                        )
                    ),
                    corrective_evidence_ids=(
                        tuple(
                            evidence_id
                            for evidence_id in _ranked_evidence_ids_from_candidates(candidates)
                            if evidence_id not in initial_semantic_evidence_ids
                        )
                        if self.semantic_answer_slice is not None
                        and self.semantic_answer_slice.balance_evidence_continuity_across_recovery
                        else tuple(
                            evidence_id
                            for evidence_id in final_evidence_ids
                            if evidence_id not in initial_semantic_evidence_ids
                        )
                    ),
                    continuity_evidence_ids=(
                        initial_ranked_evidence_ids
                        if expand_fresh or (
                            self.semantic_answer_slice is not None
                            and self.semantic_answer_slice.balance_evidence_continuity_across_recovery
                        ) else ()
                    ),
                )
                provider_diagnostics["semantic_evidence_budget"] = {
                    **provider_diagnostics.get("semantic_evidence_budget", {}),
                    "final_supplied": len(semantic_source_text),
                    "final_omitted": final_evidence_omitted,
                }
                if (
                    request.question_requirement_plan is not None
                    and request.question_requirement_plan.decomposed_scope_reading_required
                ):
                    eligible_scope_document_ids = _eligible_decomposed_scope_document_ids(
                        requirement_plan=request.question_requirement_plan,
                        evidence=final_claim_evidence,
                    )
                    planned_scope_count = min(
                        len(eligible_scope_document_ids),
                        request.maximum_decomposed_scopes,
                    )
                    planned_scope_width = min(
                        request.semantic_concurrency_limit,
                        request.semantic_concurrency_policy.maximum_request_width
                        if request.semantic_concurrency_policy is not None
                        else 1,
                        max(1, planned_scope_count),
                    )
                    report_question_progress(
                        self.progress,
                        stage=QuestionProgressStage.checking_coverage,
                        status=QuestionProgressStatus.started,
                        safe_message=(
                            f"Reading {planned_scope_count} admitted source scopes "
                            + (
                                f"with up to {planned_scope_width} independent readers."
                                if planned_scope_width > 1
                                else "with one bounded reader."
                            )
                        ),
                    )
                    report_question_progress(
                        self.progress,
                        stage=QuestionProgressStage.assessing_relevance,
                        status=QuestionProgressStatus.started,
                        safe_message=(
                            "Reading and comparing the admitted source scopes "
                            + ("concurrently." if planned_scope_width > 1 else "one at a time.")
                        ),
                    )
                    scope_evidence_ids, scope_diagnostics = _run_decomposed_scope_reading(
                        request=request,
                        plan=plan,
                        requirements=requirements,
                        coverage=coverage_report,
                        evidence=final_claim_evidence,
                        semantic_assessor=self.semantic_sufficiency_assessor,
                        maximum_evidence_items=semantic_evidence_limit,
                    )
                    provider_diagnostics["adaptive_scope_reading"] = scope_diagnostics
                    if scope_evidence_ids:
                        semantic_source_text, final_evidence_omitted = (
                            _bounded_semantic_source_text(
                                final_claim_evidence,
                                packet_history=assessment_packets, supplements=supplemental_readings(), stage="final",
                                ranked_evidence_groups=initial_ranked_groups,
                                material_evidence_groups=material_groups,
                                required_document_ids=required_documents,
                                required_evidence_ids=_source_companion_ids(provider_results, required_only=True),
                                companion_evidence_ids=_source_companion_ids(provider_results),
                                fresh_evidence_groups=fresh_evidence_groups,
                                maximum_evidence_items=semantic_native_evidence_limit,
                                recovery_priority_ids=recovery_priority_ids,
                                preferred_evidence_ids=scope_evidence_ids,
                                continuity_evidence_ids=initial_ranked_evidence_ids,
                            )
                        )
                        provider_diagnostics["semantic_evidence_budget"].update(
                            {
                                "final_supplied": len(semantic_source_text),
                                "final_omitted": final_evidence_omitted,
                                "scope_reader_preferred": len(scope_evidence_ids),
                            }
                        )
                    report_question_progress(
                        self.progress,
                        stage=QuestionProgressStage.assessing_relevance,
                        status=QuestionProgressStatus.completed,
                        safe_message=(
                            f"Joined {scope_diagnostics['scope_reader_count']} source-scope "
                            "evidence dossiers in stable source order."
                        ),
                    )
                    report_question_progress(
                        self.progress,
                        stage=QuestionProgressStage.checking_coverage,
                        status=QuestionProgressStatus.completed,
                        safe_message=(
                            f"Joined {scope_diagnostics['scope_reader_count']} source-scope "
                            "evidence dossiers and closed the bounded reader wave."
                        ),
                    )
                else:
                    provider_diagnostics["adaptive_scope_reading"] = {
                        "scope_reader_count": 0,
                        "parallel_width": 1,
                        "path": "combined",
                    }
            else:
                semantic_source_text = {}
            if preserved_semantic_answer is not None:
                pass
            elif size_fallback:
                assert reviewed_decision is not None
                sufficiency_decision = reviewed_decision
            elif structural_assessment_packet == tuple(semantic_source_text.items()):
                assert early_decision is not None
                sufficiency_decision = early_decision
                provider_diagnostics["final_semantic_assessment_reused"] = (
                    "structural_context_reassessment"
                )
            else:
                sufficiency_decision = assess_packet("final",
                    plan=_semantic_assessment_plan(
                        plan, provider_diagnostics,
                        supplied_leaf_ids=frozenset(
                            item.source_leaf.leaf_id
                            for item in final_claim_evidence
                            if item.source_leaf.evidence_id in semantic_source_text
                        ),
                        omitted_evidence_count=final_evidence_omitted,
                    ),
                    requirements=requirements,
                    coverage=coverage_report,
                    admission=admission_report,
                    semantic_assessor=self.semantic_sufficiency_assessor,
                    source_text_by_evidence_id=semantic_source_text,
                    source_document_id_by_evidence_id={
                        item.source_leaf.evidence_id: item.source_leaf.document_id
                        for item in final_claim_evidence
                        if item.source_leaf.evidence_id in semantic_source_text
                    },
                    supplemental_figure_evidence=referenced_figure_evidence,
                    stale_evidence_ids=suppressed_evidence_ids,
                    semantic_authoritative=request.semantic_authoritative,
                    allow_qualified_unresolved_answers=(request.allow_qualified_unresolved_answers),
                )
        except EvidenceInputSizeError as exc:
            return processing_limited(exc, "final")
        except SemanticAnswerRejectedError as exc:
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=evidence,
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=candidates,
                provider_diagnostics={
                    **provider_diagnostics,
                    "semantic_answer_rejection": str(exc)[:1_000],
                    "semantic_sufficiency_failure_stage": "preserved_answer_closure",
                },
                kind=TerminalOutcomeKind.insufficient_evidence,
                message="The preserved answer did not close over the admitted evidence.",
                cause="semantic_answer_rejected",
            )
        except SemanticEvidenceClosureError as exc:
            if early_decision is None:
                return self._terminal_rag(
                    request=request,
                    plan=plan,
                    evidence=evidence,
                    snapshot=snapshot,
                    ledger=ledger,
                    events=events,
                    settings=settings,
                    candidates=candidates,
                    provider_diagnostics={
                        **provider_diagnostics,
                        "semantic_sufficiency_error": type(exc).__name__,
                        "semantic_sufficiency_error_code": exc.error_code,
                        "semantic_sufficiency_failure_stage": "final",
                        "coverage_at_failure": coverage_report.model_dump(mode="json"),
                    },
                    kind=TerminalOutcomeKind.internal_error,
                    message="The source-bound evidence assessment could not complete.",
                    cause=f"semantic_sufficiency_failed:{type(exc).__name__}",
                )
            # The initial assessment was a valid, source-bound decision over a subset
            # of the currently admitted evidence. A malformed reassessment must not
            # erase that already-authorised bounded answer. Reuse only the earlier
            # typed decision and its referenced evidence; never infer a more favourable
            # status from the widened deterministic coverage.
            sufficiency_decision = early_decision
            provider_diagnostics["final_semantic_assessment_fallback"] = "initial_valid_assessment"
            provider_diagnostics["final_semantic_assessment_error_code"] = exc.error_code
            provider_diagnostics["final_semantic_closure_error_codes"] = list(
                getattr(
                    self.semantic_sufficiency_assessor,
                    "last_closure_error_codes",
                    (),
                )
            )
        except Exception as exc:
            if isinstance(exc, SemanticCancellationError):
                failure_kind = TerminalOutcomeKind.cancelled
                failure_message = "The evidence assessment was cancelled before completion."
            elif isinstance(exc, (SemanticBudgetExceededError, TimeoutError)):
                failure_kind = TerminalOutcomeKind.timeout
                failure_message = (
                    "The evidence assessment timed out before an answer could be "
                    "safely released. You can retry this question."
                )
            elif isinstance(exc, SemanticProviderUnavailableError):
                failure_kind = TerminalOutcomeKind.provider_unavailable
                failure_message = provider_failure_message(
                    exc, "The semantic evidence provider was unavailable before the answer "
                    "could be safely released. You can retry this question."
                )
            else:
                failure_kind = TerminalOutcomeKind.internal_error
                failure_message = "The source-bound evidence assessment could not complete."
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=evidence,
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=candidates,
                provider_diagnostics={
                    **provider_diagnostics,
                    "semantic_sufficiency_error": type(exc).__name__,
                    **(
                        {"semantic_sufficiency_error_code": error_code}
                        if isinstance(error_code := getattr(exc, "error_code", None), str)
                        else {}
                    ),
                    "semantic_sufficiency_failure_stage": "final",
                    "coverage_at_failure": coverage_report.model_dump(mode="json"),
                },
                kind=failure_kind,
                message=failure_message,
                cause=f"semantic_sufficiency_failed:{type(exc).__name__}",
            )
        if reviewed_fit:
            provider_diagnostics["final_assessment_size_limited"] = True
        if size_fallback or reviewed_fit:
            semantic_source_text = reviewed_text
            referenced_figure_evidence = reviewed_figures
            provider_diagnostics["inspected_evidence_ids"] = [
                *reviewed_text, *(figure.evidence_id for figure in reviewed_figures),
            ]
        if preserved_semantic_answer is None and self.semantic_sufficiency_assessor is not None:
            provider_diagnostics["final_semantic_closure_error_codes"] = list(
                getattr(
                    self.semantic_sufficiency_assessor,
                    "last_closure_error_codes",
                    (),
                )
            )
            provider_diagnostics["final_semantic_closure_normalized"] = bool(
                getattr(
                    self.semantic_sufficiency_assessor,
                    "last_closure_normalized",
                    False,
                )
            )
        preproof_artifact_digest = canonical_digest(
            {
                "schema": "ragi-preproof-runtime-snapshot.v1",
                "request": {
                    "request_id": request.request_id,
                    "user_query": request.user_query,
                    "generation": request.generation.model_dump(mode="json"),
                    "minimum_query_term_overlap": request.minimum_query_term_overlap,
                    "reader_profile_id": request.reader_profile_id,
                    "context_budget_chars": request.context_budget_chars,
                },
                "plan": plan.model_dump(mode="json"),
                "requirements": [item.model_dump(mode="json") for item in requirements],
                "coverage": coverage_report.model_dump(mode="json"),
                "admission": admission_report.model_dump(mode="json"),
                "evidence": evidence.model_dump(mode="json"),
                "source_text_digests": {
                    evidence_id: text_digest(source_text)
                    for evidence_id, source_text in sorted(semantic_source_text.items())
                },
                "deterministic_sufficiency": sufficiency_decision.model_dump(mode="json"),
                "answer_generation_state": "not_started_before_relation_scope_gate",
            }
        )
        provider_diagnostics = {
            **provider_diagnostics,
            "preproof_artifact_digest": preproof_artifact_digest,
        }
        relation_scope_reduction: RelationScopeReduction | None = None
        relation_scope_diagnostics: dict[str, object] | None = None
        proved_spans: tuple[SourceBoundEvidenceSpan, ...] | None = None
        if (
            preserved_semantic_answer is None
            and self.relation_scope_proof_assessor is not None
            and sufficiency_decision.status == SufficiencyStatus.sufficient
            and sufficiency_decision.disposition == AnswerDisposition.answer
        ):

            def proof_terminal(
                *,
                kind: TerminalOutcomeKind,
                message: str,
                cause: str,
                error: Exception,
                call_diagnostics: dict[str, object],
            ) -> DeterministicRunResult:
                failed_assessor_diagnostics = getattr(
                    self.relation_scope_proof_assessor,
                    "last_diagnostics",
                    None,
                )
                return self._terminal_rag(
                    request=request,
                    plan=plan,
                    evidence=evidence,
                    snapshot=snapshot,
                    ledger=ledger,
                    events=events,
                    settings=settings,
                    candidates=candidates,
                    provider_diagnostics={
                        **provider_diagnostics,
                        "relation_scope_proof_error": type(error).__name__,
                        "relation_scope_proof_call": call_diagnostics,
                        **(
                            {"relation_scope_proof_assessor": dict(failed_assessor_diagnostics)}
                            if isinstance(failed_assessor_diagnostics, dict)
                            else {}
                        ),
                    },
                    kind=kind,
                    message=message,
                    cause=cause,
                )

            empty_call_diagnostics: dict[str, object] = {
                "attempted_model_calls": 0,
                "completed_model_calls": 0,
                "charged_duration_ms": 0,
            }
            try:
                final_claim_evidence = _claim_evidence_from_admission(
                    admission_report=admission_report,
                    source_leaves=source_leaves,
                    source_policy_records=source_policy_records,
                    returned_text_by_candidate_id=returned_texts,
                    suppressed_evidence_ids=suppressed_evidence_ids,
                )
                covered_evidence_ids = {
                    evidence_id
                    for item in coverage_report.requirements
                    for evidence_id in item.evidence_ids
                }
                proof_source_text = {
                    item.source_leaf.evidence_id: item.source_text
                    for item in final_claim_evidence
                    if item.source_leaf.evidence_id in covered_evidence_ids
                }
            except Exception as exc:
                return proof_terminal(
                    kind=TerminalOutcomeKind.internal_error,
                    message="The relation proof input could not be resolved safely.",
                    cause=f"relation_scope_proof_input_failed:{type(exc).__name__}",
                    error=exc,
                    call_diagnostics=empty_call_diagnostics,
                )
            if request.cancellation.cancelled:
                error = SemanticGroundingCancelledError(
                    "relation-scope proof was cancelled before execution"
                )
                return proof_terminal(
                    kind=TerminalOutcomeKind.cancelled,
                    message="The RAG request was cancelled before relation proof assessment.",
                    cause="cancelled_before_relation_scope_proof",
                    error=error,
                    call_diagnostics=empty_call_diagnostics,
                )
            available_assessment_ms = ledger.available_for(RunnerStage.assessment)
            proof_budget_ms = max(0, available_assessment_ms - 1)
            try:
                ledger.require(RunnerStage.assessment, 2)
            except BudgetExhaustedError as exc:
                return proof_terminal(
                    kind=TerminalOutcomeKind.timeout,
                    message="The assessment budget expired before relation proof assessment.",
                    cause="relation_scope_proof_budget_exhausted_before_call",
                    error=exc,
                    call_diagnostics=empty_call_diagnostics,
                )
            proof_control = SemanticGroundingControl.from_timeout_ms(
                timeout_ms=proof_budget_ms,
                cancel_requested=lambda: request.cancellation.cancelled,
            )
            proof_attempts_before = getattr(
                self.relation_scope_proof_assessor,
                "attempt_count",
                None,
            )
            proof_completions_before = getattr(
                self.relation_scope_proof_assessor,
                "completed_count",
                None,
            )
            proof_started_ns = request.cancellation.active_clock_ns()
            proof_proposal = None
            proof_error: Exception | None = None
            try:
                proof_proposal = self.relation_scope_proof_assessor.assess(
                    plan=plan,
                    requirements=tuple(requirements),
                    coverage=coverage_report,
                    source_text_by_evidence_id=proof_source_text,
                    control=proof_control,
                )
            except Exception as exc:
                proof_error = exc
            proof_duration_ms = max(
                1,
                (request.cancellation.active_clock_ns() - proof_started_ns + 999_999) // 1_000_000,
            )
            proof_budget_error: BudgetExhaustedError | None = None
            try:
                ledger.charge_attempt(RunnerStage.assessment, proof_duration_ms)
            except BudgetExhaustedError as exc:
                proof_budget_error = exc
            if proof_budget_error is None and proof_duration_ms > proof_budget_ms:
                proof_budget_error = BudgetExhaustedError(
                    "relation-scope proof consumed its reserved assessment budget"
                )
            proof_attempts_after = getattr(
                self.relation_scope_proof_assessor,
                "attempt_count",
                None,
            )
            proof_completions_after = getattr(
                self.relation_scope_proof_assessor,
                "completed_count",
                None,
            )
            attempted_model_calls = (
                max(0, proof_attempts_after - proof_attempts_before)
                if isinstance(proof_attempts_before, int) and isinstance(proof_attempts_after, int)
                else 1
            )
            completed_model_calls = (
                max(0, proof_completions_after - proof_completions_before)
                if isinstance(proof_completions_before, int)
                and isinstance(proof_completions_after, int)
                else int(proof_proposal is not None)
            )
            proof_call_diagnostics: dict[str, object] = {
                "attempted_model_calls": attempted_model_calls,
                "completed_model_calls": completed_model_calls,
                "charged_duration_ms": min(
                    proof_duration_ms,
                    available_assessment_ms,
                ),
            }
            if request.cancellation.cancelled or isinstance(
                proof_error, SemanticGroundingCancelledError
            ):
                error = proof_error or SemanticGroundingCancelledError(
                    "relation-scope proof was cancelled during execution"
                )
                return proof_terminal(
                    kind=TerminalOutcomeKind.cancelled,
                    message="The RAG request was cancelled during relation proof assessment.",
                    cause="cancelled_during_relation_scope_proof",
                    error=error,
                    call_diagnostics=proof_call_diagnostics,
                )
            timeout_error = proof_budget_error or (
                proof_error if isinstance(proof_error, TimeoutError) else None
            )
            if timeout_error is not None:
                return proof_terminal(
                    kind=TerminalOutcomeKind.timeout,
                    message="The relation proof assessment exceeded its request budget.",
                    cause="relation_scope_proof_timeout",
                    error=timeout_error,
                    call_diagnostics=proof_call_diagnostics,
                )
            if proof_error is not None:
                return proof_terminal(
                    kind=TerminalOutcomeKind.internal_error,
                    message="The relation and scope proof assessment failed closed.",
                    cause=f"relation_scope_proof_failed:{type(proof_error).__name__}",
                    error=proof_error,
                    call_diagnostics=proof_call_diagnostics,
                )
            assert proof_proposal is not None
            try:
                closed_proof = validate_relation_scope_proposal(
                    proposal=proof_proposal,
                    plan=plan,
                    requirements=requirements,
                    coverage=coverage_report,
                    source_text_by_evidence_id=proof_source_text,
                )
                relation_scope_reduction = reduce_relation_scope_proof(
                    plan=plan,
                    deterministic_decision=sufficiency_decision,
                    proof=closed_proof,
                )
                if (
                    relation_scope_reduction.status == SufficiencyStatus.sufficient
                    and relation_scope_reduction.disposition == AnswerDisposition.answer
                ):
                    proved_spans = closed_proof.referenced_spans
                sufficiency_decision = sufficiency_decision.model_copy(
                    update={
                        "status": relation_scope_reduction.status,
                        "disposition": relation_scope_reduction.disposition,
                        "answerability_issue": (relation_scope_reduction.answerability_issue),
                        "reasons": relation_scope_reduction.reasons,
                    }
                )
                assessor_diagnostics = getattr(
                    self.relation_scope_proof_assessor,
                    "last_diagnostics",
                    None,
                )
                relation_scope_diagnostics = {
                    "proof_digest": closed_proof.proof_digest,
                    "proposal": closed_proof.proposal.model_dump(mode="json"),
                    "referenced_span_ids": [span.span_id for span in closed_proof.referenced_spans],
                    "reduction": relation_scope_reduction.model_dump(mode="json"),
                    **proof_call_diagnostics,
                    "assessor": (
                        dict(assessor_diagnostics) if isinstance(assessor_diagnostics, dict) else {}
                    ),
                }
            except Exception as exc:
                return proof_terminal(
                    kind=TerminalOutcomeKind.internal_error,
                    message="The relation and scope proof validation failed closed.",
                    cause=f"relation_scope_proof_validation_failed:{type(exc).__name__}",
                    error=exc,
                    call_diagnostics=proof_call_diagnostics,
                )
        provider_diagnostics = {
            **provider_diagnostics,
            "sufficiency_decision": sufficiency_decision.model_dump(mode="json"),
            **(
                {"relation_scope_proof": relation_scope_diagnostics}
                if relation_scope_diagnostics is not None
                else {}
            ),
        }
        sufficiency_stage = self._run_stage(
            self.stages.sufficiency_assessor,
            evidence_context,
            ledger,
            RunnerStage.assessment,
        )
        events.append(
            self._transition(
                snapshot,
                request,
                RunnerState.sufficiency_assessed,
                ledger,
                cause="sufficiency_assessed",
                inputs=coverage_stage.artifact_ids,
                outputs=(
                    canonical_digest(sufficiency_decision.model_dump(mode="json")),
                    *(
                        (relation_scope_reduction.proof_digest,)
                        if relation_scope_reduction is not None
                        else ()
                    ),
                    *sufficiency_stage.artifact_ids,
                ),
                diagnostics={
                    "sufficiency": sufficiency_decision.status.value,
                    **(
                        {"relation_scope_confidence": (relation_scope_reduction.confidence)}
                        | {"relation_scope_model_calls": 1}
                        if relation_scope_reduction is not None
                        else {}
                    ),
                },
            )
        )
        report_question_progress(
            self.progress,
            stage=QuestionProgressStage.checking_evidence,
            status=QuestionProgressStatus.completed,
            safe_message=(
                "Evidence checking finished with "
                f"{sufficiency_decision.status.value.replace('_', ' ')} support."
            ),
        )
        qualified_answer = (
            sufficiency_decision.status
            in (
                {
                    SufficiencyStatus.partial,
                    SufficiencyStatus.conflicting,
                    SufficiencyStatus.insufficient,
                }
                if request.allow_qualified_unresolved_answers
                else {SufficiencyStatus.partial}
            )
            and sufficiency_decision.disposition == AnswerDisposition.qualified_answer
        )
        if sufficiency_decision.status != SufficiencyStatus.sufficient and not qualified_answer:
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=evidence,
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=candidates,
                provider_diagnostics={
                    **provider_diagnostics,
                    "sufficiency": sufficiency_decision.status.value,
                },
                kind=TerminalOutcomeKind.insufficient_evidence,
                message=(
                    "The admitted evidence is conflicting and cannot support a reliable answer."
                    if sufficiency_decision.status == SufficiencyStatus.conflicting
                    else "The admitted evidence does not meet the required sufficiency floors."
                ),
                cause=f"sufficiency_{sufficiency_decision.status.value}",
            )
        # The semantic answer slice reports its narrower claim extraction,
        # composition, and review stages itself.  Emitting this legacy umbrella
        # stage as well leaves it unmatched because the semantic route returns
        # directly from ``_run_semantic_answer_slice`` below.  Keep the umbrella
        # event only for the legacy pipeline that reaches its matching completion.
        if self.semantic_answer_slice is None:
            report_question_progress(
                self.progress,
                stage=QuestionProgressStage.producing_answer,
                status=QuestionProgressStatus.started,
                safe_message="Building source-bound claims and producing the answer.",
            )
        pending_text_inquiry = False
        try:
            claim_evidence = _claim_evidence_from_admission(
                admission_report=admission_report,
                source_leaves=source_leaves,
                source_policy_records=source_policy_records,
                returned_text_by_candidate_id=returned_texts,
                suppressed_evidence_ids=suppressed_evidence_ids,
            )
            if size_fallback or reviewed_fit:
                # The semantic writer keeps original offsets. The legacy path consumes text directly.
                claim_evidence = tuple(
                    item if self.semantic_answer_slice else item.model_copy(
                        update={"source_text": reviewed_text[item.source_leaf.evidence_id]}
                    )
                    for item in claim_evidence if item.source_leaf.evidence_id in reviewed_text
                )
            if request.semantic_authoritative:
                selected_evidence_ids = set(
                    preserved_semantic_evidence_id_by_alias.values()
                    if preserved_semantic_evidence_id_by_alias is not None
                    else getattr(
                        self.semantic_sufficiency_assessor,
                        "last_referenced_evidence_ids",
                        (),
                    )
                )
                claim_evidence = _select_semantic_claim_evidence(
                    claim_evidence,
                    selected_evidence_ids=selected_evidence_ids,
                    preferred_evidence_ids=tuple(
                        dict.fromkeys(
                            (
                                *tuple(
                                    getattr(
                                        self.semantic_sufficiency_assessor,
                                        "last_referenced_evidence_ids",
                                        (),
                                    )
                                ),
                                *(
                                    initial_ranked_evidence_ids
                                    if self.semantic_answer_slice is not None
                                    and self.semantic_answer_slice.preserve_ranked_claim_handoff
                                    else ()
                                ),
                            )
                        )
                    ),
                    bounded_evidence_ids=set(semantic_source_text),
                    retain_bounded_candidates=(
                        self.semantic_answer_slice is not None
                        and self.semantic_answer_slice.retain_bounded_candidate_evidence
                    ),
                )
                if not claim_evidence and not referenced_figure_evidence:
                    raise ValueError(
                        "semantic evidence assessment selected no source-closed evidence"
                    )
            if proved_spans is not None:
                claim_evidence = _scope_claim_evidence_to_proved_spans(
                    evidence=claim_evidence,
                    proved_spans=proved_spans,
                )
            else:
                evidence_count_before_paragraph_preference = len(claim_evidence)
                claim_evidence = _prefer_coherent_paragraph_evidence(claim_evidence)
                provider_diagnostics = {
                    **provider_diagnostics,
                    "covered_lower_resolution_evidence_suppressed": (
                        evidence_count_before_paragraph_preference - len(claim_evidence)
                    ),
                }
            answer_slice = self.semantic_answer_slice
            if answer_slice is not None:
                semantic_diagnostics = {
                    **provider_diagnostics,
                    "reader_variant": self.reader_variant.value,
                    "semantic_pipeline_profile_id": request.semantic_pipeline_profile_id,
                }
                try:
                    return self._run_semantic_answer_slice(
                        inspected_intervals=inspected_intervals(),
                        required_source_companions=_source_companion_ids(provider_results, required_only=True),
                        request=request,
                        plan=plan,
                        sufficiency_decision=sufficiency_decision,
                        evidence=evidence,
                        claim_evidence=claim_evidence,
                        referenced_figure_evidence=referenced_figure_evidence,
                        snapshot=snapshot,
                        ledger=ledger,
                        events=events,
                        settings=settings,
                        candidates=candidates,
                        provider_diagnostics=semantic_diagnostics,
                        maximum_draft_rounds=(answer_slice.limits.maximum_answer_compositions),
                        preserved_semantic_answer=preserved_semantic_answer,
                        preserved_semantic_evidence_id_by_alias=(
                            preserved_semantic_evidence_id_by_alias
                        ),
                    )
                except SemanticUsefulnessActionError as exc:
                    if exc.action != "retrieve_named_gap":
                        raise
                    direct = getattr(answer_slice, "associative_evidence", None)
                    revisit = direct.revisit if direct and (direct.direct_answer == "explore" or direct.corrections) else None
                    if revisit and direct is not None:
                        from super_rag.retrieval.direct_scientific_answers import modes

                        revisit.require(direct)
                        pending_text_inquiry = (
                            direct.direct_answer in modes.TEXTUAL and exc.release_checkpoint is None
                        )
                        if direct.corrections and direct.corrections.reading_priority:
                            direct.corrections.reading_limit = min(64, semantic_native_evidence_limit)
                    initial_checkpoint_evidence = evidence
                    initial_checkpoint_claim_evidence = claim_evidence
                    initial_checkpoint_sufficiency = sufficiency_decision

                    def publish_preserved_checkpoint(
                        *,
                        checkpoint,
                        note: str,
                        recovery_status: str,
                        failure_category: CheckpointRecoveryFailureCategory,
                        failing_stage: CheckpointRecoveryStage,
                        checkpoint_evidence: EvidenceSet = initial_checkpoint_evidence,
                        checkpoint_claim_evidence: tuple[
                            ClaimEvidence, ...
                        ] = initial_checkpoint_claim_evidence,
                        checkpoint_sufficiency: SufficiencyDecision = (
                            initial_checkpoint_sufficiency
                        ),
                        missing_requirement_aliases: tuple[str, ...] = (
                            exc.missing_requirement_aliases
                        ),
                    ) -> DeterministicRunResult:
                        if revisit and recovery_status in {
                            "no_fresh_evidence", "duplicate_query", "no_eligible_search_documents",
                            "unavailable_or_exhausted",
                        }:
                            # The authorised originals remain current. Return only through
                            # a new reading of the same candidate, never a stored answer.
                            revisit.require(direct)
                            return self._run_semantic_answer_slice(
                                inspected_intervals=inspected_intervals(),
                                required_source_companions=_source_companion_ids(provider_results, required_only=True),
                                request=request, plan=plan, sufficiency_decision=checkpoint_sufficiency,
                                evidence=checkpoint_evidence, claim_evidence=checkpoint_claim_evidence,
                                referenced_figure_evidence=referenced_figure_evidence,
                                snapshot=snapshot, ledger=ledger, events=events, settings=settings,
                                candidates=candidates,
                                provider_diagnostics={**semantic_diagnostics, "post_draft_recovery": recovery_status},
                                maximum_draft_rounds=answer_slice.limits.maximum_answer_compositions - 1,
                                semantic_task_namespace="direct-revisit:1",
                            )
                        if checkpoint is None and pending_text_inquiry:
                            kind, reason = _unapproved_search_outcome(
                                failure_category, recovery_status
                            )
                            return self._terminal_rag(
                                request=request, plan=plan, evidence=checkpoint_evidence,
                                snapshot=snapshot, ledger=ledger, events=events,
                                settings=settings, candidates=candidates,
                                provider_diagnostics=_with_semantic_runtime_diagnostics(
                                    {**semantic_diagnostics, "post_draft_recovery": recovery_status},
                                    answer_slice,
                                ),
                                kind=kind, message=reason, cause=recovery_status,
                            )
                        if checkpoint is None:
                            raise SemanticAnswerRejectedError(
                                "post-draft recovery has no release checkpoint"
                            )
                        preserved_answer = answer_slice.partial_from_release_checkpoint(
                            checkpoint,
                            processing_note=note,
                            failure_category=failure_category,
                            failing_stage=failing_stage,
                            missing_requirement_aliases=missing_requirement_aliases,
                        )
                        return self._run_semantic_answer_slice(
                            required_source_companions=_source_companion_ids(provider_results, required_only=True),
                            request=request,
                            plan=plan,
                            sufficiency_decision=checkpoint_sufficiency,
                            evidence=checkpoint_evidence,
                            claim_evidence=checkpoint_claim_evidence,
                            referenced_figure_evidence=referenced_figure_evidence,
                            snapshot=snapshot,
                            ledger=ledger,
                            events=events,
                            settings=settings,
                            candidates=candidates,
                            provider_diagnostics={
                                **semantic_diagnostics,
                                "post_draft_recovery": recovery_status,
                                "release_checkpoint_preserved": True,
                            },
                            preserved_semantic_answer=preserved_answer,
                        )

                    def publish_size_limited_checkpoint(
                        error: EvidenceInputSizeError, wave: str,
                        checkpoint: SemanticReleaseCheckpoint | None = exc.release_checkpoint,
                    ) -> DeterministicRunResult:
                        if checkpoint is None:
                            return processing_limited(error, wave)
                        details = _input_size_failure(error, wave, False)
                        details["release_checkpoint_preserved"] = True
                        semantic_diagnostics["evidence_size_failure"] = details
                        return publish_preserved_checkpoint(
                            checkpoint=checkpoint,
                            note="Additional retrieved material could not be processed within the input size limit.",
                            recovery_status="input_size_limit",
                            failure_category=CheckpointRecoveryFailureCategory.budget_exhausted,
                            failing_stage=CheckpointRecoveryStage.post_checkpoint_processing,
                        )

                    remaining_compositions = (
                        answer_slice.limits.maximum_answer_compositions - exc.composition_count
                    )
                    if remaining_compositions <= 0:
                        return publish_preserved_checkpoint(
                            checkpoint=exc.release_checkpoint,
                            note=(
                                "The answer composition budget was exhausted before "
                                "the named evidence gap could be searched safely."
                            ),
                            recovery_status="composition_budget_exhausted",
                            failure_category=(CheckpointRecoveryFailureCategory.budget_exhausted),
                            failing_stage=(CheckpointRecoveryStage.post_checkpoint_processing),
                        )
                    if answer_slice.require_complete_post_draft_recovery_reserve and not revisit:
                        recovery_tasks = (
                            SemanticTaskKind.follow_up,
                            SemanticTaskKind.evidence_assessment,
                            *(
                                SemanticTaskKind.claim_extraction
                                for _item in range(answer_slice.maximum_claim_closure_attempts)
                            ),
                            *(
                                task_kind
                                for _item in range(remaining_compositions)
                                for task_kind in (
                                    SemanticTaskKind.answer_draft,
                                    SemanticTaskKind.factual_review,
                                    SemanticTaskKind.usefulness_review,
                                )
                            ),
                        )
                        recovery_reserve = answer_slice.runtime.optional_work_decision(
                            recovery_tasks[0],
                            protected_task_kinds=recovery_tasks[1:],
                        )
                        if not recovery_reserve.admitted:
                            return publish_preserved_checkpoint(
                                checkpoint=exc.release_checkpoint,
                                note=(
                                    "The complete optional evidence-recovery and answer-"
                                    "rebuild sequence did not fit in the remaining semantic "
                                    "budget, so RAGI returned the factually reviewed answer "
                                    "without starting that sequence."
                                ),
                                recovery_status="complete_recovery_reserve_unavailable",
                                failure_category=(
                                    CheckpointRecoveryFailureCategory.budget_exhausted
                                ),
                                failing_stage=(CheckpointRecoveryStage.post_checkpoint_processing),
                            )
                    named_gap_wave_proposer = getattr(
                        self.follow_up_proposer,
                        "propose_named_gap_wave",
                        None,
                    )
                    named_gap_proposer = getattr(
                        self.follow_up_proposer,
                        "propose_named_gap",
                        None,
                    )
                    if (
                        (not revisit and not callable(named_gap_wave_proposer) and not callable(named_gap_proposer))
                        or not exc.missing_requirement_aliases
                        or snapshot.retrieval_rounds >= request.budget.max_retrieval_rounds
                    ):
                        return publish_preserved_checkpoint(
                            checkpoint=exc.release_checkpoint,
                            note=exc.user_message,
                            recovery_status="unavailable_or_exhausted",
                            failure_category=(CheckpointRecoveryFailureCategory.semantic_closure),
                            failing_stage=(CheckpointRecoveryStage.post_checkpoint_processing),
                        )
                    requirement_id_by_alias = {
                        f"R{index}": item.requirement_id
                        for index, item in enumerate(
                            request.question_requirement_plan.requirements
                            if request.question_requirement_plan is not None
                            else (),
                            start=1,
                        )
                    }
                    if set(exc.missing_requirement_aliases) - set(requirement_id_by_alias):
                        raise ValueError(
                            "post-draft recovery referenced an unknown requirement"
                        ) from exc
                    named_requirement_ids = tuple(
                        requirement_id_by_alias[alias] for alias in exc.missing_requirement_aliases
                    )
                    named_gap_arguments = {
                        "plan": plan,
                        "request_id": request.request_id,
                        "requirement_ids": named_requirement_ids,
                        "round_number": snapshot.retrieval_rounds,
                        "review_focus": exc.repair_instructions or exc.reasons,
                    }
                    try:
                        if revisit:
                            revisit.require(direct)
                            proposals = (revisit.proposal,)
                        elif callable(named_gap_wave_proposer):
                            proposals = tuple(named_gap_wave_proposer(**named_gap_arguments))
                        else:
                            assert callable(named_gap_proposer)
                            proposal = named_gap_proposer(**named_gap_arguments)
                            proposals = (proposal,) if proposal is not None else ()
                        validated_follow_ups = []
                        recovery_query_digests = set(prior_query_digests)
                        for proposal in proposals:
                            if not set(proposal.requirement_ids).issubset(named_requirement_ids):
                                raise ValueError("follow-up proposal widened the named gap")
                            bound_proposal = _bind_requirement_documents(proposal, requirements)
                            if request.allowed_document_ids and (
                                set(bound_proposal.document_ids) - request.allowed_document_ids
                            ):
                                raise ValueError("follow-up proposal widened the request document scope")
                            validated = validate_follow_up(
                                proposal=bound_proposal,
                                requirements=requirements,
                                current_round=snapshot.retrieval_rounds,
                                max_rounds=request.budget.max_retrieval_rounds,
                                authenticated_document_ids=frozenset(
                                    leaf.document_id for leaf in evidence.source_leaves
                                ) | request.allowed_document_ids,
                            )
                            if validated.query_digest in recovery_query_digests:
                                continue
                            validated_follow_ups.append(validated)
                            recovery_query_digests.add(validated.query_digest)
                    except (SemanticProviderUnavailableError, SemanticBudgetExceededError, TimeoutError) as error:
                        if request.cancellation.cancelled and not request.cancellation.deadline_expired:
                            raise SemanticCancellationError("post-checkpoint search planning was cancelled") from error
                        failure_category = _search_interruption(error)
                        return publish_preserved_checkpoint(
                            checkpoint=exc.release_checkpoint,
                            note="A follow-up search could not be prepared for the remaining question.",
                            recovery_status=f"search_proposal_{failure_category.value}",
                            failure_category=failure_category,
                            failing_stage=CheckpointRecoveryStage.corrective_retrieval,
                        )
                    except (SemanticInvalidOutputError, ValueError):
                        return publish_preserved_checkpoint(
                            checkpoint=exc.release_checkpoint,
                            note="RAGI could not validate a search for the remaining question.",
                            recovery_status="invalid_search_proposal",
                            failure_category=CheckpointRecoveryFailureCategory.invalid_output,
                            failing_stage=CheckpointRecoveryStage.corrective_retrieval,
                        )
                    if proposals and not validated_follow_ups:
                        return publish_preserved_checkpoint(
                            checkpoint=exc.release_checkpoint,
                            note="The proposed search had already been tried.",
                            recovery_status="duplicate_query",
                            failure_category=CheckpointRecoveryFailureCategory.semantic_closure,
                            failing_stage=CheckpointRecoveryStage.corrective_retrieval,
                        )
                    if not proposals:
                        return publish_preserved_checkpoint(
                            checkpoint=exc.release_checkpoint,
                            note=exc.user_message,
                            recovery_status="no_safe_query",
                            failure_category=(CheckpointRecoveryFailureCategory.semantic_closure),
                            failing_stage=(CheckpointRecoveryStage.post_checkpoint_processing),
                        )
                    validated_search = validated_follow_ups[0]
                    search = validated_search.proposal
                    excluded_documents = _corrective_retrieval_excluded_document_ids(
                        request=request, source_leaves=source_leaves,
                    )
                    if revisit:
                        from super_rag.retrieval.associative_evidence.search import SearchHistory

                        graph_history = SearchHistory.from_sources(
                            self.providers, request.user_query, request.allowed_document_ids,
                            request.question_requirement_plan,
                        )
                        excluded_documents = graph_history.diversity_exclusions(excluded_documents, (search,))
                    if request.allowed_document_ids and not search.document_ids:
                        available_documents = request.allowed_document_ids - excluded_documents
                        if request.question_requirement_plan is not None and (
                            request.question_requirement_plan.complete_read_restricts_search
                        ):
                            available_documents &= frozenset(request.question_requirement_plan.adaptive_context_document_ids)
                        if not available_documents:
                            return publish_preserved_checkpoint(
                                checkpoint=exc.release_checkpoint,
                                note="There were no eligible documents for the follow-up search.",
                                recovery_status="no_eligible_search_documents",
                                failure_category=CheckpointRecoveryFailureCategory.semantic_closure,
                                failing_stage=CheckpointRecoveryStage.corrective_retrieval,
                            )
                        search = search.model_copy(update={"document_ids": tuple(sorted(available_documents))})
                    if graph_history is not None:
                        try:
                            eligible, _positions = graph_history.prepare((search,), excluded=excluded_documents)
                        except ValueError:
                            eligible = ()
                        if not eligible:
                            return publish_preserved_checkpoint(
                                checkpoint=exc.release_checkpoint,
                                note="No distinct search remained in the selected documents.",
                                recovery_status="no_eligible_search_documents",
                                failure_category=CheckpointRecoveryFailureCategory.semantic_closure,
                                failing_stage=CheckpointRecoveryStage.corrective_retrieval,
                            )
                        search = eligible[0]
                    report_question_progress(
                        self.progress,
                        stage=QuestionProgressStage.corrective_retrieval,
                        status=QuestionProgressStatus.started,
                        safe_message=(
                            "The answer review found a named evidence gap; searching "
                            "the pinned corpus once more."
                        ),
                    )
                    events.append(
                        self._transition(
                            snapshot,
                            request,
                            RunnerState.retrieval_running,
                            ledger,
                            cause="validated_post_draft_named_gap",
                            inputs=(search.proposal_id,),
                            outputs=(validated_search.query_digest,),
                        )
                    )
                    pre_post_draft_evidence_ids = frozenset(
                        item.evidence_id for item in admission_report.admitted_items
                    )

                    def close_failed_corrective_retrieval(cause: str) -> None:
                        retain_reviewed_coverage(cause)
                        events.append(
                            self._transition(
                                snapshot,
                                request,
                                RunnerState.sufficiency_assessed,
                                ledger,
                                cause=f"{cause}:prior_sufficiency_retained",
                                outputs=(
                                    canonical_digest(sufficiency_decision.model_dump(mode="json")),
                                ),
                            )
                        )

                    try:
                        timed = direct if revisit else graph_session
                        with timed.time_search(ledger) if timed else nullcontext():
                            follow_up_results, follow_up_diagnostics = self._retrieve_wave(
                                request,
                                ledger,
                                proposals=(search,),
                                discovery=bool(revisit),
                                coverage_report=coverage_report,
                                requirements=requirements,
                                excluded_document_ids=excluded_documents,
                            )
                    except BudgetExhaustedError as recovery_exc:
                        close_failed_corrective_retrieval(
                            "post_draft_corrective_retrieval_budget_exhausted"
                        )
                        return publish_preserved_checkpoint(
                            checkpoint=exc.release_checkpoint,
                            note=str(recovery_exc),
                            recovery_status="corrective_retrieval_budget_exhausted",
                            failure_category=(CheckpointRecoveryFailureCategory.budget_exhausted),
                            failing_stage=CheckpointRecoveryStage.corrective_retrieval,
                        )
                    except TimeoutError as recovery_exc:
                        if request.cancellation.cancelled and not request.cancellation.deadline_expired:
                            raise SemanticCancellationError(
                                "post-checkpoint corrective retrieval was cancelled"
                            ) from recovery_exc
                        close_failed_corrective_retrieval("post_draft_corrective_retrieval_timeout")
                        return publish_preserved_checkpoint(
                            checkpoint=exc.release_checkpoint,
                            note=str(recovery_exc),
                            recovery_status="corrective_retrieval_timeout",
                            failure_category=CheckpointRecoveryFailureCategory.timeout,
                            failing_stage=CheckpointRecoveryStage.corrective_retrieval,
                        )
                    except (
                        _AllProvidersUnavailableError,
                        _CorrectiveRetrievalFailedError,
                    ) as recovery_exc:
                        close_failed_corrective_retrieval("post_draft_corrective_retrieval_failed")
                        return publish_preserved_checkpoint(
                            checkpoint=exc.release_checkpoint,
                            note=str(recovery_exc),
                            recovery_status="corrective_retrieval_failed",
                            failure_category=(
                                CheckpointRecoveryFailureCategory.corrective_retrieval_failed
                            ),
                            failing_stage=CheckpointRecoveryStage.corrective_retrieval,
                        )
                    fresh_evidence_groups = _fresh_query_evidence_groups(
                        follow_up_results, earlier_ids=pre_post_draft_evidence_ids,
                    )
                    combined_provider_results = (*provider_results, *follow_up_results)
                    admitted_round = self._admit_provider_results(
                        request=request,
                        planning_context=planning_context,
                        provider_results=combined_provider_results,
                    )
                    if frozenset(admitted_round.evidence.source_evidence_ids) == pre_post_draft_evidence_ids:
                        close_failed_corrective_retrieval("post_draft_corrective_retrieval_unchanged")
                        semantic_diagnostics["follow_up"] = follow_up_diagnostics
                        report_question_progress(
                            self.progress,
                            stage=QuestionProgressStage.corrective_retrieval,
                            status=QuestionProgressStatus.completed,
                            safe_message="The search found no additional admissible evidence.",
                        )
                        return publish_preserved_checkpoint(
                            checkpoint=exc.release_checkpoint,
                            note="The follow-up search found no additional admissible evidence.",
                            recovery_status="no_fresh_evidence",
                            failure_category=CheckpointRecoveryFailureCategory.semantic_closure,
                            failing_stage=CheckpointRecoveryStage.corrective_retrieval,
                        )
                    provider_results = combined_provider_results
                    source_leaves = admitted_round.source_leaves
                    candidates = admitted_round.candidates
                    returned_texts = admitted_round.returned_texts
                    source_policy_records = admitted_round.source_policy_records
                    admission_report = admitted_round.admission_report
                    evidence = admitted_round.evidence
                    if referenced_figure_evidence:
                        evidence = evidence.model_copy(
                            update={"figure_observations": list(referenced_figure_evidence)}
                        )
                    evidence_context = admitted_round.context
                    admission = self._run_stage(
                        self.stages.admission_gate,
                        evidence_context,
                        ledger,
                        RunnerStage.admission,
                    )
                    events.append(
                        self._transition(
                            snapshot,
                            request,
                            RunnerState.evidence_admitted,
                            ledger,
                            cause="post_draft_follow_up_evidence_admitted",
                            inputs=tuple(candidate.candidate_id for candidate in candidates),
                            outputs=tuple(evidence.source_evidence_ids) + admission.artifact_ids,
                        )
                    )
                    if request.temporal_conflict_policy.enabled:
                        temporal_audit = _build_authenticated_temporal_conflict_audit(
                            request=request,
                            requirements=requirements,
                            admission_report=admission_report,
                            source_leaves=source_leaves,
                            source_policy_records=source_policy_records,
                            returned_text_by_candidate_id=returned_texts,
                        )
                        suppressed_evidence_ids = temporal_audit.ledger.superseded_evidence_ids
                        evidence_context = _active_evidence_context(
                            context=evidence_context,
                            suppressed_evidence_ids=suppressed_evidence_ids,
                        )
                    coverage_report = assess_coverage(
                        request_id=request.request_id,
                        generation_id=request.generation.generation_id,
                        requirements=requirements,
                        admission=admission_report,
                        source_leaves=source_leaves,
                        source_policy_records=source_policy_records,
                        returned_text_by_candidate_id=returned_texts,
                        supplemental_figure_evidence=referenced_figure_evidence,
                        contradictions=(
                            temporal_audit.ledger.unresolved_contradictions
                            if temporal_audit is not None
                            else ()
                        ),
                        suppressed_evidence_ids=suppressed_evidence_ids,
                        semantic_authoritative=request.semantic_authoritative,
                    )
                    coverage_stage = self._run_stage(
                        self.stages.coverage_assessor,
                        evidence_context,
                        ledger,
                        RunnerStage.assessment,
                    )
                    events.append(
                        self._transition(
                            snapshot,
                            request,
                            RunnerState.coverage_assessed,
                            ledger,
                            cause="post_draft_follow_up_coverage_assessed",
                            inputs=admission.artifact_ids,
                            outputs=(
                                canonical_digest(coverage_report.model_dump(mode="json")),
                                *coverage_stage.artifact_ids,
                            ),
                        )
                    )
                    post_draft_claim_evidence = _claim_evidence_from_admission(
                        admission_report=admission_report,
                        source_leaves=source_leaves,
                        source_policy_records=source_policy_records,
                        returned_text_by_candidate_id=returned_texts,
                        suppressed_evidence_ids=suppressed_evidence_ids,
                    )
                    semantic_source_text, post_draft_evidence_omitted = (
                        _bounded_semantic_source_text(
                            post_draft_claim_evidence,
                            packet_history=assessment_packets, supplements=supplemental_readings(), stage="post_draft",
                            recovery_priority_ids=(
                                direct.corrections.reading_priority if revisit and direct and direct.corrections else ()
                            ),
                            ranked_evidence_groups=initial_ranked_groups,
                            material_evidence_groups=material_groups,
                            required_document_ids=required_documents,
                            required_evidence_ids=_source_companion_ids(provider_results, required_only=True),
                            companion_evidence_ids=_source_companion_ids(provider_results),
                            fresh_evidence_groups=fresh_evidence_groups,
                            maximum_evidence_items=semantic_native_evidence_limit,
                            preferred_evidence_ids=tuple(
                                getattr(
                                    self.semantic_sufficiency_assessor,
                                    "last_referenced_evidence_ids",
                                    (),
                                )
                            ),
                            corrective_evidence_ids=(
                                tuple(
                                    evidence_id
                                    for evidence_id in _ranked_evidence_ids_from_candidates(
                                        candidates
                                    )
                                    if evidence_id not in pre_post_draft_evidence_ids
                                )
                                if self.semantic_answer_slice is not None
                                and self.semantic_answer_slice.balance_evidence_continuity_across_recovery
                                else tuple(
                                    item.source_leaf.evidence_id
                                    for item in post_draft_claim_evidence
                                    if item.source_leaf.evidence_id
                                    not in pre_post_draft_evidence_ids
                                )
                            ),
                            continuity_evidence_ids=(
                                initial_ranked_evidence_ids
                                if self.semantic_answer_slice is not None
                                and self.semantic_answer_slice.balance_evidence_continuity_across_recovery
                                else ()
                            ),
                        )
                    )
                    provider_diagnostics["semantic_evidence_budget"] = {
                        **provider_diagnostics.get("semantic_evidence_budget", {}),
                        "post_draft_supplied": len(semantic_source_text),
                        "post_draft_omitted": post_draft_evidence_omitted,
                    }
                    try:
                        sufficiency_decision = assess_packet("post_draft",
                            plan=_semantic_assessment_plan(
                                plan, provider_diagnostics,
                                supplied_leaf_ids=frozenset(
                                    item.source_leaf.leaf_id
                                    for item in post_draft_claim_evidence
                                    if item.source_leaf.evidence_id in semantic_source_text
                                ),
                                omitted_evidence_count=post_draft_evidence_omitted,
                            ),
                            requirements=requirements,
                            coverage=coverage_report,
                            admission=admission_report,
                            semantic_assessor=self.semantic_sufficiency_assessor,
                            source_text_by_evidence_id=semantic_source_text,
                            source_document_id_by_evidence_id={
                                item.source_leaf.evidence_id: item.source_leaf.document_id
                                for item in post_draft_claim_evidence
                                if item.source_leaf.evidence_id in semantic_source_text
                            },
                            supplemental_figure_evidence=referenced_figure_evidence,
                            stale_evidence_ids=suppressed_evidence_ids,
                            semantic_authoritative=request.semantic_authoritative,
                            allow_qualified_unresolved_answers=(
                                request.allow_qualified_unresolved_answers
                            ),
                        )
                    except EvidenceInputSizeError as error:
                        return publish_size_limited_checkpoint(error, "post_draft")
                    sufficiency_stage = self._run_stage(
                        self.stages.sufficiency_assessor,
                        evidence_context,
                        ledger,
                        RunnerStage.assessment,
                    )
                    events.append(
                        self._transition(
                            snapshot,
                            request,
                            RunnerState.sufficiency_assessed,
                            ledger,
                            cause="post_draft_follow_up_sufficiency_assessed",
                            outputs=(
                                canonical_digest(sufficiency_decision.model_dump(mode="json")),
                                *sufficiency_stage.artifact_ids,
                            ),
                        )
                    )
                    if sufficiency_decision.disposition not in {
                        AnswerDisposition.answer,
                        AnswerDisposition.qualified_answer,
                    }:
                        return publish_preserved_checkpoint(
                            checkpoint=exc.release_checkpoint,
                            note=(
                                "The named evidence gap remained after one bounded "
                                "corrective search."
                            ),
                            recovery_status="still_insufficient",
                            failure_category=(CheckpointRecoveryFailureCategory.semantic_closure),
                            failing_stage=CheckpointRecoveryStage.corrective_retrieval,
                        )
                    claim_evidence = _claim_evidence_from_admission(
                        admission_report=admission_report,
                        source_leaves=source_leaves,
                        source_policy_records=source_policy_records,
                        returned_text_by_candidate_id=returned_texts,
                        suppressed_evidence_ids=suppressed_evidence_ids,
                    )
                    selected_evidence_ids = set(
                        getattr(
                            self.semantic_sufficiency_assessor,
                            "last_referenced_evidence_ids",
                            (),
                        )
                    )
                    claim_evidence = _select_semantic_claim_evidence(
                        claim_evidence,
                        selected_evidence_ids=selected_evidence_ids,
                        preferred_evidence_ids=tuple(
                            dict.fromkeys(
                                (
                                    *tuple(
                                        getattr(
                                            self.semantic_sufficiency_assessor,
                                            "last_referenced_evidence_ids",
                                            (),
                                        )
                                    ),
                                    *(
                                        _ranked_evidence_ids_from_candidates(candidates)
                                        if self.semantic_answer_slice is not None
                                        and self.semantic_answer_slice.preserve_ranked_claim_handoff
                                        else ()
                                    ),
                                )
                            )
                        ),
                        bounded_evidence_ids=set(semantic_source_text),
                        retain_bounded_candidates=(
                            self.semantic_answer_slice.retain_bounded_candidate_evidence
                            if self.semantic_answer_slice is not None
                            else False
                        ),
                    )
                    claim_evidence = _prefer_coherent_paragraph_evidence(claim_evidence)
                    report_question_progress(
                        self.progress,
                        stage=QuestionProgressStage.corrective_retrieval,
                        status=QuestionProgressStatus.completed,
                        safe_message=(
                            "The new evidence was admitted; rebuilding the answer and "
                            "all semantic reviews from scratch."
                        ),
                    )
                    try:
                        return self._run_semantic_answer_slice(
                            inspected_intervals=inspected_intervals(),
                            required_source_companions=_source_companion_ids(provider_results, required_only=True),
                            request=request,
                            plan=plan,
                            sufficiency_decision=sufficiency_decision,
                            evidence=evidence,
                            claim_evidence=claim_evidence,
                            referenced_figure_evidence=referenced_figure_evidence,
                            snapshot=snapshot,
                            ledger=ledger,
                            events=events,
                            settings=settings,
                            candidates=candidates,
                            provider_diagnostics={
                                **semantic_diagnostics,
                                "follow_up": follow_up_diagnostics,
                                "post_draft_recovery": "completed",
                                "sufficiency_decision": sufficiency_decision.model_dump(
                                    mode="json"
                                ),
                            },
                            maximum_draft_rounds=remaining_compositions,
                            semantic_task_namespace="post-draft-recovery:1",
                            # A direct inquiry can start from a rejected draft.
                            # Without an approved checkpoint there is nothing to
                            # restore. Keep the specific outcome from verification.
                            raise_recoverable_answer_failure=(
                                answer_slice.preserve_checkpoint_on_rebuild_failure
                                and not pending_text_inquiry
                            ),
                        )
                    except EvidenceInputSizeError as error:
                        return publish_size_limited_checkpoint(error, "post_draft_answer")
                    except SemanticUsefulnessActionError as recovery_exc:
                        if recovery_exc.action != "retrieve_named_gap":
                            raise
                        return publish_preserved_checkpoint(
                            checkpoint=(recovery_exc.release_checkpoint or exc.release_checkpoint),
                            note=recovery_exc.user_message,
                            recovery_status="exhausted",
                            failure_category=(CheckpointRecoveryFailureCategory.semantic_closure),
                            failing_stage=(CheckpointRecoveryStage.post_checkpoint_processing),
                            checkpoint_evidence=evidence,
                            checkpoint_claim_evidence=claim_evidence,
                            checkpoint_sufficiency=sufficiency_decision,
                        )
                    except (
                        SemanticAnswerRejectedError,
                        SemanticBudgetExceededError,
                        SemanticInvalidOutputError,
                        SemanticProviderUnavailableError,
                        TimeoutError,
                    ) as recovery_exc:
                        return publish_preserved_checkpoint(
                            checkpoint=exc.release_checkpoint,
                            note=(
                                "The bounded corrective answer rebuild did not produce "
                                "a new releaseable checkpoint, so RAGI preserved the "
                                "earlier factually reviewed answer."
                            ),
                            recovery_status=(
                                f"rebuild_failed_preserved:{type(recovery_exc).__name__}"
                            ),
                            failure_category=(
                                CheckpointRecoveryFailureCategory.budget_exhausted
                                if isinstance(recovery_exc, SemanticBudgetExceededError)
                                else CheckpointRecoveryFailureCategory.timeout
                                if isinstance(recovery_exc, TimeoutError)
                                else CheckpointRecoveryFailureCategory.invalid_output
                                if isinstance(recovery_exc, SemanticInvalidOutputError)
                                else CheckpointRecoveryFailureCategory.provider_unavailable
                                if isinstance(recovery_exc, SemanticProviderUnavailableError)
                                else CheckpointRecoveryFailureCategory.semantic_closure
                            ),
                            failing_stage=(CheckpointRecoveryStage.post_checkpoint_processing),
                        )
                except SemanticCancellationError:
                    raise
            from super_rag.retrieval.claim_verification import (
                build_extractive_claims,
                verify_claim_graph,
            )

            proposed_claims = build_extractive_claims(evidence=claim_evidence)
            verified_claim_graph = verify_claim_graph(
                claims=proposed_claims,
                evidence=claim_evidence,
            )
        except EvidenceInputSizeError as exc:
            return processing_limited(exc, "answer")
        except SemanticUsefulnessActionError as exc:
            if exc.action not in {"insufficient_evidence", "verification_incomplete"}:
                raise
            assert self.semantic_answer_slice is not None
            return self._terminal_rag(
                request=request, plan=plan, evidence=evidence, snapshot=snapshot,
                ledger=ledger, events=events, settings=settings, candidates=candidates,
                provider_diagnostics=_with_semantic_runtime_diagnostics(
                    provider_diagnostics, self.semantic_answer_slice
                ),
                kind=_usefulness_terminal_kind(exc.action),
                message=exc.user_message, cause=f"semantic_usefulness_{exc.action}",
            )
        except SemanticCancellationError:
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=evidence,
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=candidates,
                provider_diagnostics=provider_diagnostics,
                kind=TerminalOutcomeKind.cancelled,
                message="Post-checkpoint answer recovery was cancelled.",
                cause="post_checkpoint_recovery_cancelled",
            )
        except Exception as exc:
            # An interruption can occur at admission, coverage or assessment,
            # before another answer exists. Never relabel a source or policy error.
            if pending_text_inquiry and isinstance(
                exc, (SemanticProviderUnavailableError, SemanticBudgetExceededError, TimeoutError)
            ):
                assert self.semantic_answer_slice is not None
                failure = _search_interruption(exc)
                if isinstance(exc, SemanticBudgetExceededError) and (
                    _semantic_budget_failure(exc)[1] == "semantic_budget_wall_time_exhausted"
                ):
                    failure = CheckpointRecoveryFailureCategory.timeout
                status = f"further_assessment_{failure.value}"
                kind, reason = _unapproved_search_outcome(failure, status)
                if request.cancellation.cancelled and not request.cancellation.deadline_expired:
                    kind, reason = TerminalOutcomeKind.cancelled, "Further assessment cancelled."
                    status = "further_assessment_cancelled"
                return self._terminal_rag(
                    request=request, plan=plan, evidence=evidence, snapshot=snapshot,
                    ledger=ledger, events=events, settings=settings, candidates=candidates,
                    provider_diagnostics=_with_semantic_runtime_diagnostics(
                        {**provider_diagnostics, "post_draft_recovery": status},
                        self.semantic_answer_slice,
                    ),
                    kind=kind, message=reason, cause=status,
                )
            LOGGER.exception(
                "Atomic claim construction or verification failed for request %s",
                request.request_id,
            )
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=evidence,
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=candidates,
                provider_diagnostics=provider_diagnostics,
                kind=TerminalOutcomeKind.internal_error,
                message=provider_failure_message(
                    exc, "Atomic claim construction or verification failed closed."
                ),
                cause=f"claim_pipeline_failed:{type(exc).__name__}",
            )
        if not verified_claim_graph.verified_claim_ids:
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=evidence,
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=candidates,
                provider_diagnostics={
                    **provider_diagnostics,
                    "claim_statuses": [
                        decision.status.value for decision in verified_claim_graph.support_decisions
                    ],
                },
                kind=TerminalOutcomeKind.insufficient_evidence,
                message="The evidence was retrieved, but no atomic claim passed verification.",
                cause="no_verified_atomic_claim",
                verified_claim_graph=verified_claim_graph,
            )

        provider_diagnostics = {
            **provider_diagnostics,
            "reader_variant": self.reader_variant.value,
        }
        active_semantic_stage = "requirement_grounding"
        pre_post_draft_answer_artifacts: ProvisionalPostDraftArtifacts | None = None
        pre_post_draft_verified_claim_graph: VerifiedClaimGraph | None = None
        post_draft_verification_digest: str | None = None
        post_draft_audit_bridge_digest: str | None = None
        post_draft_disclosure_pending = False
        try:
            requirement_grounder = self.semantic_requirement_grounder
            if self.reader_variant == ReaderVariant.legacy:
                requirement_grounding = None
            else:
                assert requirement_grounder is not None
                if request.cancellation.cancelled:
                    return self._terminal_rag(
                        request=request,
                        plan=plan,
                        evidence=evidence,
                        snapshot=snapshot,
                        ledger=ledger,
                        events=events,
                        settings=settings,
                        candidates=candidates,
                        provider_diagnostics=provider_diagnostics,
                        kind=TerminalOutcomeKind.cancelled,
                        message="The RAG request was cancelled before semantic grounding.",
                        cause="cancelled_before_requirement_grounding",
                        verified_claim_graph=verified_claim_graph,
                    )
                available_grounding_ms = ledger.available_for(RunnerStage.answer_planning)
                post_grounding_reserve_ms = min(
                    max(1, request.budget.synthesis_reserve_ms),
                    max(0, available_grounding_ms - 1),
                )
                grounding_budget_ms = max(
                    0,
                    available_grounding_ms - post_grounding_reserve_ms,
                )
                ledger.require(RunnerStage.answer_planning, grounding_budget_ms or 1)
                grounding_control = SemanticGroundingControl.from_timeout_ms(
                    timeout_ms=grounding_budget_ms,
                    cancel_requested=lambda: request.cancellation.cancelled,
                )
                grounder_calls_before = getattr(requirement_grounder, "call_count", None)
                grounding_started_ns = request.cancellation.active_clock_ns()
                grounding_error: Exception | None = None
                try:
                    if request.question_requirement_plan is None:
                        requirement_grounding = requirement_grounder.ground(
                            user_query=request.user_query,
                            graph=verified_claim_graph,
                            evidence=claim_evidence,
                            control=grounding_control,
                        )
                    else:
                        ground_with_plan = getattr(
                            requirement_grounder,
                            "ground_with_plan",
                            None,
                        )
                        if not callable(ground_with_plan):
                            raise TypeError(
                                "pre-retrieval requirements require a preplanned grounder"
                            )
                        requirement_grounding = ground_with_plan(
                            user_query=request.user_query,
                            requirement_plan=request.question_requirement_plan,
                            graph=verified_claim_graph,
                            evidence=claim_evidence,
                            control=grounding_control,
                        )
                except Exception as exc:
                    grounding_error = exc
                    requirement_grounding = None
                grounding_duration_ms = max(
                    1,
                    (request.cancellation.active_clock_ns() - grounding_started_ns + 999_999) // 1_000_000,
                )
                provider_diagnostics["requirement_grounder_duration_ms"] = grounding_duration_ms
                grounding_budget_error: BudgetExhaustedError | None = None
                try:
                    ledger.charge_attempt(
                        RunnerStage.answer_planning,
                        grounding_duration_ms,
                    )
                except BudgetExhaustedError as exc:
                    grounding_budget_error = exc
                if grounding_error is not None:
                    raise grounding_error
                if grounding_budget_error is not None:
                    raise grounding_budget_error
                if request.cancellation.cancelled:
                    return self._terminal_rag(
                        request=request,
                        plan=plan,
                        evidence=evidence,
                        snapshot=snapshot,
                        ledger=ledger,
                        events=events,
                        settings=settings,
                        candidates=candidates,
                        provider_diagnostics=provider_diagnostics,
                        kind=TerminalOutcomeKind.cancelled,
                        message="The RAG request was cancelled during semantic grounding.",
                        cause="cancelled_during_requirement_grounding",
                        verified_claim_graph=verified_claim_graph,
                    )
                assert requirement_grounding is not None
                if (
                    request.question_requirement_plan is not None
                    and requirement_grounding.requirement_plan != request.question_requirement_plan
                ):
                    raise ValueError(
                        "semantic grounding changed the pre-retrieval requirement plan"
                    )
                requirement_grounding = revalidate_requirement_grounding(
                    query=request.user_query,
                    grounding=requirement_grounding,
                    evidence=claim_evidence,
                    graph=verified_claim_graph,
                )
                grounder_calls_after = getattr(requirement_grounder, "call_count", None)
                if isinstance(grounder_calls_before, int) and isinstance(grounder_calls_after, int):
                    grounder_model_calls = max(
                        0,
                        grounder_calls_after - grounder_calls_before,
                    )
                else:
                    grounder_model_calls = 1
                provider_diagnostics["requirement_grounder_model_calls"] = grounder_model_calls
                grounder_diagnostics = getattr(
                    requirement_grounder,
                    "last_diagnostics",
                    None,
                )
                if isinstance(grounder_diagnostics, dict):
                    provider_diagnostics["requirement_grounder"] = dict(grounder_diagnostics)
            if requirement_grounding is not None:
                provider_diagnostics["requirement_plan_id"] = (
                    requirement_grounding.requirement_plan.plan_id
                )
            if self.post_draft_verification_engine is None:
                final_answer_artifacts = finalize_answer(
                    request_id=request.request_id,
                    user_query=request.user_query,
                    graph=verified_claim_graph,
                    evidence=claim_evidence,
                    reader_profile_id=request.reader_profile_id,
                    context_budget_chars=request.context_budget_chars,
                    disclosure_tracker=self.disclosure_tracker,
                    disclosure_policy=request.disclosure_policy,
                    subject_key=request.subject_key or request.request_id,
                    tenant_scope=request.tenant_scope,
                    reader_variant=self.reader_variant,
                    semantic_reviewer=self.semantic_answer_reviewer,
                    requirement_grounding=requirement_grounding,
                    repairer=self.answer_repairer,
                    retrieval_context=retrieval_context,
                )
            else:
                assert requirement_grounding is not None
                provisional = build_provisional_post_draft_answer(
                    user_query=request.user_query,
                    graph=verified_claim_graph,
                    evidence=claim_evidence,
                    reader_profile_id=request.reader_profile_id,
                    context_budget_chars=request.context_budget_chars,
                    requirement_grounding=requirement_grounding,
                    retrieval_context=retrieval_context,
                )
                pre_post_draft_answer_artifacts = provisional
                active_semantic_stage = "post_draft_verification"
                available_post_draft_ms = ledger.available_for(RunnerStage.audit)
                remaining_reference_stage_reserve_ms = 7
                ledger.require(
                    RunnerStage.audit,
                    remaining_reference_stage_reserve_ms + 1,
                )
                post_draft_budget_ms = (
                    available_post_draft_ms - remaining_reference_stage_reserve_ms
                )
                post_draft_control = SemanticGroundingControl.from_timeout_ms(
                    timeout_ms=post_draft_budget_ms,
                    cancel_requested=lambda: request.cancellation.cancelled,
                )
                post_draft_started_ns = request.cancellation.active_clock_ns()
                post_draft_error: Exception | None = None
                try:
                    post_draft_requirements = tuple(
                        requirement_grounding.requirement_plan.requirements
                    )
                    material_requirement_ids = tuple(
                        item.requirement_id for item in post_draft_requirements if item.material
                    )
                    verification = self.post_draft_verification_engine.verify(
                        binding=provisional.binding,
                        requirements=post_draft_requirements,
                        source_text_by_evidence_id={
                            item.source_leaf.evidence_id: item.source_text
                            for item in claim_evidence
                        },
                        citation_label_by_evidence_id={
                            item.source_leaf.evidence_id: item.source_leaf.citation_label
                            for item in claim_evidence
                        },
                        policy=PostDraftSurvivalPolicy(
                            mandatory_requirement_ids=material_requirement_ids,
                            optional_requirement_ids=(),
                            allow_partial=True,
                        ),
                        control=post_draft_control,
                    )
                    audited = audit_post_draft_answer(
                        verification=verification,
                        original_plan=provisional.answer_plan,
                        original_binding=provisional.binding,
                        evidence=claim_evidence,
                        reader_profile_id=request.reader_profile_id,
                        context_budget_chars=request.context_budget_chars,
                        requirement_plan=requirement_grounding.requirement_plan,
                    )
                except Exception as exc:
                    post_draft_error = exc
                    verification = None
                    audited = None
                post_draft_duration_ms = max(
                    1,
                    (request.cancellation.active_clock_ns() - post_draft_started_ns + 999_999) // 1_000_000,
                )
                provider_diagnostics["post_draft_verification_duration_ms"] = post_draft_duration_ms
                post_draft_budget_error: BudgetExhaustedError | None = None
                try:
                    ledger.charge_attempt(RunnerStage.audit, post_draft_duration_ms)
                except BudgetExhaustedError as exc:
                    post_draft_budget_error = exc
                if post_draft_error is not None:
                    provider_diagnostics["post_draft_verification"] = dict(
                        self.post_draft_verification_engine.last_diagnostics
                    )
                    raise post_draft_error
                if post_draft_budget_error is not None:
                    raise post_draft_budget_error
                assert verification is not None
                assert audited is not None
                provider_diagnostics["post_draft_verification"] = {
                    **self.post_draft_verification_engine.last_diagnostics,
                    "artifact_digest": verification.artifact_digest,
                    "audit_bridge_digest": audited.artifact_digest,
                }
                post_draft_verification_digest = verification.artifact_digest
                post_draft_audit_bridge_digest = audited.artifact_digest
                if not audited.eligible_for_disclosure:
                    return self._terminal_rag(
                        request=request,
                        plan=plan,
                        evidence=evidence,
                        snapshot=snapshot,
                        ledger=ledger,
                        events=events,
                        settings=settings,
                        candidates=candidates,
                        provider_diagnostics=provider_diagnostics,
                        kind=TerminalOutcomeKind.insufficient_evidence,
                        message=(
                            "No complete source-supported answer sentence survived "
                            "post-draft verification."
                            if verification.pruned_answer.decision.outcome
                            == PostDraftAnswerOutcome.abstain
                            else "The post-draft answer did not pass the complete answer audit."
                        ),
                        cause=(
                            "post_draft_verification_abstained"
                            if verification.pruned_answer.decision.outcome
                            == PostDraftAnswerOutcome.abstain
                            else "post_draft_answer_audit_failed"
                        ),
                        verified_claim_graph=verified_claim_graph,
                    )
                assert audited.graph is not None
                assert audited.plan is not None
                assert audited.context is not None
                assert audited.binding is not None
                assert audited.audit is not None
                assert audited.requirement_grounding is not None
                pre_post_draft_verified_claim_graph = verified_claim_graph
                verified_claim_graph = audited.graph
                provisional_disclosure = DisclosureTracker().evaluate(
                    subject_key=request.subject_key or request.request_id,
                    tenant_scope=request.tenant_scope,
                    query=request.user_query,
                    answer_text=audited.binding.answer_text,
                    policy=request.disclosure_policy,
                )
                final_answer_artifacts = FinalAnswerArtifacts(
                    answer_plan=audited.plan,
                    context=audited.context,
                    binding=audited.binding,
                    audit=audited.audit,
                    disclosure=provisional_disclosure,
                    requirement_grounding=audited.requirement_grounding,
                )
                post_draft_disclosure_pending = True
                qualified_answer = qualified_answer or (
                    verification.pruned_answer.decision.outcome == PostDraftAnswerOutcome.partial
                )
        except BudgetExhaustedError:
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=evidence,
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=candidates,
                provider_diagnostics=provider_diagnostics,
                kind=TerminalOutcomeKind.timeout,
                message="The request budget expired during semantic answer processing.",
                cause=f"{active_semantic_stage}_budget_exhausted",
                verified_claim_graph=verified_claim_graph,
            )
        except TimeoutError:
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=evidence,
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=candidates,
                provider_diagnostics=provider_diagnostics,
                kind=TerminalOutcomeKind.timeout,
                message="Semantic answer processing reached its deadline.",
                cause=f"{active_semantic_stage}_timeout",
                verified_claim_graph=verified_claim_graph,
            )
        except SemanticGroundingCancelledError:
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=evidence,
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=candidates,
                provider_diagnostics=provider_diagnostics,
                kind=TerminalOutcomeKind.cancelled,
                message="The RAG request was cancelled during semantic answer processing.",
                cause=f"cancelled_during_{active_semantic_stage}",
                verified_claim_graph=verified_claim_graph,
            )
        except IncompleteRequirementGroundingError:
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=evidence,
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=candidates,
                provider_diagnostics=provider_diagnostics,
                kind=TerminalOutcomeKind.insufficient_evidence,
                message="The sources do not support every material part of the question.",
                cause="material_requirement_incomplete",
                verified_claim_graph=verified_claim_graph,
            )
        except Exception as exc:
            LOGGER.exception(
                "RAG answer pipeline failed closed during %s",
                active_semantic_stage,
            )
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=evidence,
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=candidates,
                provider_diagnostics=provider_diagnostics,
                kind=TerminalOutcomeKind.internal_error,
                message="Answer planning, compilation, or audit failed closed.",
                cause=(
                    f"post_draft_verification_failed:{type(exc).__name__}"
                    if active_semantic_stage == "post_draft_verification"
                    else f"answer_pipeline_failed:{type(exc).__name__}"
                ),
                verified_claim_graph=verified_claim_graph,
            )
        report_question_progress(
            self.progress,
            stage=QuestionProgressStage.producing_answer,
            status=QuestionProgressStatus.completed,
            safe_message="Produced a source-bound answer draft.",
        )
        report_question_progress(
            self.progress,
            stage=QuestionProgressStage.checking_answer,
            status=QuestionProgressStatus.started,
            safe_message="Checking the answer's claims, citations, and disclosure rules.",
        )
        if not final_answer_artifacts.audit.passed:
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=evidence,
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=candidates,
                provider_diagnostics=provider_diagnostics,
                kind=TerminalOutcomeKind.insufficient_evidence,
                message="The drafted answer did not pass the complete answer audit.",
                cause="answer_audit_failed",
                verified_claim_graph=verified_claim_graph,
                final_answer_artifacts=final_answer_artifacts,
            )
        if (
            not post_draft_disclosure_pending
            and final_answer_artifacts.disclosure.status == DisclosureStatus.blocked
        ):
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=evidence,
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=candidates,
                provider_diagnostics=provider_diagnostics,
                kind=TerminalOutcomeKind.security_blocked,
                message="The answer was blocked by the disclosure and extraction policy.",
                cause="answer_disclosure_blocked",
                verified_claim_graph=verified_claim_graph,
                final_answer_artifacts=final_answer_artifacts,
            )
        answer_text = final_answer_artifacts.binding.answer_text
        evidence_context = evidence_context.model_copy(update={"answer_text": answer_text})

        stage_path = (
            (
                self.stages.claim_builder,
                RunnerStage.claims,
                RunnerState.claims_built,
                "claims_built",
            ),
            (
                self.stages.claim_verifier,
                RunnerStage.verification,
                RunnerState.claims_verified,
                "claims_verified",
            ),
            (
                self.stages.answer_planner,
                RunnerStage.answer_planning,
                RunnerState.answer_planned,
                "answer_planned",
            ),
            (
                self.stages.context_compiler,
                RunnerStage.context_compilation,
                RunnerState.context_compiled,
                "context_compiled",
            ),
            (
                self.stages.answer_writer,
                RunnerStage.synthesis,
                RunnerState.answer_drafted,
                "answer_drafted",
            ),
            (
                self.stages.answer_auditor,
                RunnerStage.audit,
                RunnerState.answer_audited,
                "answer_audited",
            ),
            (
                self.stages.disclosure_gate,
                RunnerStage.disclosure,
                RunnerState.disclosure_reviewed,
                "disclosure_reviewed",
            ),
        )
        prior_ids = sufficiency_stage.artifact_ids
        claim_outputs: dict[str, tuple[str, ...]]
        if pre_post_draft_answer_artifacts is None:
            claim_outputs = {
                "claims_built": (
                    canonical_digest([claim.model_dump(mode="json") for claim in proposed_claims]),
                ),
                "claims_verified": (canonical_digest(verified_claim_graph),),
                "answer_planned": (canonical_digest(final_answer_artifacts.answer_plan),),
                "context_compiled": (canonical_digest(final_answer_artifacts.context.bundle),),
                "answer_drafted": (canonical_digest(final_answer_artifacts.binding),),
                "answer_audited": (canonical_digest(final_answer_artifacts.audit),),
                "disclosure_reviewed": (
                    canonical_digest(final_answer_artifacts.disclosure.model_dump(mode="json")),
                ),
            }
        else:
            assert pre_post_draft_verified_claim_graph is not None
            assert post_draft_verification_digest is not None
            assert post_draft_audit_bridge_digest is not None
            assert final_answer_artifacts.requirement_grounding is not None
            claim_outputs = {
                "claims_built": (
                    canonical_digest([claim.model_dump(mode="json") for claim in proposed_claims]),
                ),
                "claims_verified": (canonical_digest(pre_post_draft_verified_claim_graph),),
                "answer_planned": (canonical_digest(pre_post_draft_answer_artifacts.answer_plan),),
                "context_compiled": (
                    canonical_digest(pre_post_draft_answer_artifacts.context.bundle),
                ),
                "answer_drafted": (canonical_digest(pre_post_draft_answer_artifacts.binding),),
                "answer_audited": (
                    canonical_digest(pre_post_draft_answer_artifacts.audit),
                    post_draft_verification_digest,
                    post_draft_audit_bridge_digest,
                    canonical_digest(verified_claim_graph),
                    canonical_digest(final_answer_artifacts.answer_plan),
                    canonical_digest(final_answer_artifacts.context.bundle),
                    canonical_digest(final_answer_artifacts.binding),
                    canonical_digest(final_answer_artifacts.audit),
                    canonical_digest(
                        final_answer_artifacts.requirement_grounding.model_dump(mode="json")
                    ),
                ),
                "disclosure_reviewed": (),
            }
        try:
            for stage, budget_stage, state, cause in stage_path:
                if request.cancellation.cancelled:
                    return self._terminal_rag(
                        request=request,
                        plan=plan,
                        evidence=evidence,
                        snapshot=snapshot,
                        ledger=ledger,
                        events=events,
                        settings=settings,
                        candidates=candidates,
                        provider_diagnostics=provider_diagnostics,
                        kind=TerminalOutcomeKind.cancelled,
                        message="The RAG request was cancelled before completion.",
                        cause="cancelled_between_stages",
                    )
                if cause == "disclosure_reviewed" and post_draft_disclosure_pending:
                    final_disclosure = self.disclosure_tracker.evaluate(
                        subject_key=request.subject_key or request.request_id,
                        tenant_scope=request.tenant_scope,
                        query=request.user_query,
                        answer_text=final_answer_artifacts.binding.answer_text,
                        policy=request.disclosure_policy,
                    )
                    final_answer_artifacts = final_answer_artifacts.model_copy(
                        update={"disclosure": final_disclosure}
                    )
                    post_draft_disclosure_pending = False
                    claim_outputs["disclosure_reviewed"] = (
                        canonical_digest(final_disclosure.model_dump(mode="json")),
                    )
                    if final_disclosure.status == DisclosureStatus.blocked:
                        return self._terminal_rag(
                            request=request,
                            plan=plan,
                            evidence=evidence,
                            snapshot=snapshot,
                            ledger=ledger,
                            events=events,
                            settings=settings,
                            candidates=candidates,
                            provider_diagnostics=provider_diagnostics,
                            kind=TerminalOutcomeKind.security_blocked,
                            message=(
                                "The answer was blocked by the disclosure and extraction policy."
                            ),
                            cause="answer_disclosure_blocked",
                            verified_claim_graph=verified_claim_graph,
                            final_answer_artifacts=final_answer_artifacts,
                        )
                context = evidence_context.model_copy(update={"prior_artifact_ids": prior_ids})
                result = self._run_stage(stage, context, ledger, budget_stage)
                authoritative_outputs = claim_outputs.get(cause, ())
                events.append(
                    self._transition(
                        snapshot,
                        request,
                        state,
                        ledger,
                        cause=cause,
                        inputs=prior_ids,
                        outputs=(*authoritative_outputs, *result.artifact_ids),
                    )
                )
                prior_ids = (*authoritative_outputs, *result.artifact_ids)
        except BudgetExhaustedError:
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=evidence,
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=candidates,
                provider_diagnostics=provider_diagnostics,
                kind=TerminalOutcomeKind.timeout,
                message="The request budget expired before answer disclosure.",
                cause="stage_budget_exhausted",
            )
        except Exception as exc:
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=evidence,
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=candidates,
                provider_diagnostics=provider_diagnostics,
                kind=TerminalOutcomeKind.internal_error,
                message="An authoritative RAG stage failed closed before disclosure.",
                cause=f"stage_failed:{type(exc).__name__}",
            )

        report_question_progress(
            self.progress,
            stage=QuestionProgressStage.checking_answer,
            status=QuestionProgressStatus.completed,
            safe_message="The answer passed its claim, citation, and disclosure checks.",
        )
        report_question_progress(
            self.progress,
            stage=QuestionProgressStage.verifying_quality,
            status=QuestionProgressStatus.started,
            safe_message="Verifying that the final answer remains complete and source-bound.",
        )
        report_question_progress(
            self.progress,
            stage=QuestionProgressStage.verifying_quality,
            status=QuestionProgressStatus.completed,
            safe_message="Final answer quality and source binding were verified.",
        )

        return self._terminal_rag(
            request=request,
            plan=plan,
            evidence=evidence,
            outcome_evidence=_active_evidence_set(
                evidence=evidence,
                suppressed_evidence_ids=suppressed_evidence_ids,
            ),
            snapshot=snapshot,
            ledger=ledger,
            events=events,
            settings=settings,
            candidates=candidates,
            provider_diagnostics=provider_diagnostics,
            kind=(
                TerminalOutcomeKind.partial_answer
                if qualified_answer
                else TerminalOutcomeKind.completed
            ),
            answer_text=answer_text,
            message=(
                "The cited sources support this bounded answer, but an unresolved "
                "qualification or side premise remains."
                if qualified_answer
                else None
            ),
            cause=(
                "qualified_answer_disclosure_approved"
                if qualified_answer
                else "answer_disclosure_approved"
            ),
            verified_claim_graph=verified_claim_graph,
            final_answer_artifacts=final_answer_artifacts,
        )

    def _run_semantic_answer_slice(
        self,
        *,
        request: RunnerRequest,
        plan: ReasoningPlan,
        sufficiency_decision: SufficiencyDecision,
        evidence: EvidenceSet,
        claim_evidence: tuple[ClaimEvidence, ...],
        referenced_figure_evidence: tuple[
            ReferencedFigureObservation, ...
        ] = (),
        snapshot: RunnerSnapshot,
        ledger: BudgetLedger,
        events: list[RunnerEvent],
        settings: EffectiveConfiguration,
        candidates: tuple[ProviderCandidate, ...],
        provider_diagnostics: dict[str, Any],
        inspected_intervals: Mapping[str, tuple[int, int] | None] | None = None,
        required_source_companions: Mapping[str, tuple[str, ...]] | None = None,
        maximum_draft_rounds: int = 2,
        semantic_task_namespace: str = "",
        preserved_semantic_answer: SemanticVerticalAnswer | None = None,
        preserved_semantic_evidence_id_by_alias: Mapping[str, str] | None = None,
        raise_recoverable_answer_failure: bool = False,
    ) -> DeterministicRunResult:
        assert self.semantic_answer_slice is not None
        figure_reference_diagnostics: dict[str, Any] = {}
        if inspected_intervals is not None:
            claim_evidence = tuple(item for item in claim_evidence if item.source_leaf.evidence_id in inspected_intervals)
            figure_reference_context: dict[str, dict[str, str]] = {}
            figure_reference_limitations: tuple[str, ...] = ()
        else:
            claim_evidence, figure_reference_context, figure_reference_limitations = (
                _expand_explicit_figure_reference_evidence(
                    providers=self.providers,
                    request=request,
                    semantic_answer_slice=self.semantic_answer_slice,
                    evidence=claim_evidence,
                    preserved_semantic_answer=preserved_semantic_answer,
                    diagnostics=figure_reference_diagnostics,
                )
            )
        provider_diagnostics = {
            **provider_diagnostics,
            "explicit_figure_reference_expansion": figure_reference_diagnostics,
        }
        if figure_reference_context or figure_reference_limitations:
            existing_context = provider_diagnostics.get(
                "reference_related_context_by_evidence_id", {}
            )
            merged_context = dict(existing_context) if isinstance(existing_context, dict) else {}
            merged_context.update(figure_reference_context)
            existing_limitations = provider_diagnostics.get("reference_context_limitations", ())
            limitations = [
                item
                for item in existing_limitations
                if isinstance(item, str) and item.strip()
            ] if isinstance(existing_limitations, (tuple, list)) else []
            limitations.extend(figure_reference_limitations)
            provider_diagnostics = {
                **provider_diagnostics,
                "reference_related_context_by_evidence_id": merged_context,
                "reference_context_limitations": tuple(dict.fromkeys(limitations)),
                "explicit_figure_reference_expansion": {
                    **figure_reference_diagnostics,
                    "attached_evidence_ids": tuple(figure_reference_context),
                    "limitations": tuple(figure_reference_limitations),
                },
            }
        requested_retrieval_scope = (
            request.question_requirement_plan.retrieval_scope
            if request.question_requirement_plan is not None
            else plan.retrieval_scope
        )
        effective_retrieval_scope = (
            preserved_semantic_answer.evidence_pack.retrieval_scope
            if preserved_semantic_answer is not None
            else _effective_semantic_retrieval_scope(
                requested_retrieval_scope,
                provider_diagnostics,
                supplied_leaf_ids=frozenset(item.source_leaf.leaf_id for item in claim_evidence),
            )
        )
        if inspected_intervals is not None:
            effective_retrieval_scope = DocumentRetrievalScope.focused
        complete_document_ids = (
            preserved_semantic_answer.evidence_pack.complete_document_ids
            if preserved_semantic_answer is not None else _verified_complete_document_ids(
                provider_diagnostics, frozenset(
                    item.source_leaf.leaf_id for item in claim_evidence
                    if inspected_intervals is None
                    or inspected_intervals.get(item.source_leaf.evidence_id) in (None, (0, len(item.source_text)))
                ),
            )
        )
        scoped_inventory = _scoped_complete_inventory(provider_diagnostics)
        if scoped_inventory:
            # A complete target is not a certificate for unrelated focused sources.
            effective_retrieval_scope = DocumentRetrievalScope.focused
        complete_scope_fallback = (
            requested_retrieval_scope == DocumentRetrievalScope.document_complete
            and effective_retrieval_scope != DocumentRetrievalScope.document_complete
            and not (scoped_inventory and set(scoped_inventory) <= set(complete_document_ids))
        )
        if complete_scope_fallback:
            provider_diagnostics = {
                **provider_diagnostics,
                "complete_document_scope_fallback": "bounded_scope_not_admitted",
            }
        evidence_id_by_alias = (
            dict(preserved_semantic_evidence_id_by_alias)
            if preserved_semantic_evidence_id_by_alias is not None
            else {
                **{
                    f"E{index}": item.source_leaf.evidence_id
                    for index, item in enumerate(claim_evidence, start=1)
                },
                **{
                    f"E{index}": item.evidence_id
                    for index, item in enumerate(
                        referenced_figure_evidence,
                        start=len(claim_evidence) + 1,
                    )
                },
            }
        )
        evidence_alias_by_id = {
            evidence_id: alias for alias, evidence_id in evidence_id_by_alias.items()
        }
        raw_related_context = provider_diagnostics.get(
            "reference_related_context_by_evidence_id", {}
        )
        related_context_by_evidence_id: dict[str, tuple[str, str]] = {}
        if isinstance(raw_related_context, dict):
            for evidence_id, relation in raw_related_context.items():
                if not isinstance(evidence_id, str) or not isinstance(relation, dict):
                    continue
                origin_evidence_id = relation.get("origin_evidence_id")
                target_label = relation.get("target_label")
                if (
                    isinstance(origin_evidence_id, str)
                    and isinstance(target_label, str)
                    and origin_evidence_id in evidence_alias_by_id
                    and target_label.strip()
                ):
                    related_context_by_evidence_id[evidence_id] = (
                        evidence_alias_by_id[origin_evidence_id],
                        target_label.strip(),
                    )
        retrieval_rank_by_evidence_id = {
            evidence_id: rank
            for rank, evidence_id in enumerate(
                _ranked_evidence_ids_from_candidates(candidates),
                start=1,
            )
        }
        semantic_native_evidence = tuple(
            SemanticAnswerSliceEvidence(
                evidence_alias=f"E{index}",
                source_text=item.source_text,
                sentence_continuation_id=item.source_leaf.sentence_continuation_id,
                registered_publication_time=item.source_leaf.registered_publication_time,
                citation_label=item.source_leaf.citation_label,
                source_digest=text_digest(item.source_text),
                document_id=item.source_leaf.document_id,
                generation_id=item.source_leaf.generation_id,
                source_modality=item.source_leaf.source_modality,
                retrieval_rank=retrieval_rank_by_evidence_id.get(
                    item.source_leaf.evidence_id
                ),
                figure_element_ids=tuple(item.source_leaf.element_ids),
                source_artifact_id=item.source_leaf.evidence_id,
                related_origin_evidence_alias=(relation[0] if relation is not None else None),
                related_target_label=(relation[1] if relation is not None else None),
            )
            for index, item in enumerate(claim_evidence, start=1)
            for relation in (related_context_by_evidence_id.get(item.source_leaf.evidence_id),)
        )
        semantic_figure_evidence = tuple(
            SemanticAnswerSliceEvidence(
                evidence_alias=f"E{index}",
                source_text="",
                citation_label=(
                    f"{item.source_bindings[0].caption_source_leaf.citation_label} "
                    f"{item.source_bindings[0].printed_label} "
                    "(model-derived visual observation)"
                ),
                source_digest=text_digest(item.rendered_observation_text),
                document_id=item.document_id,
                generation_id=item.generation_id,
                source_modality="referenced_figure_observation",
                retrieval_rank=None,
                figure_element_ids=(
                    item.figure_element_id,
                    item.caption_element_id,
                ),
                source_artifact_id=item.evidence_id,
                referenced_figure_observation=item,
            )
            for index, item in enumerate(
                referenced_figure_evidence,
                start=len(claim_evidence) + 1,
            )
        )
        semantic_evidence = (*semantic_native_evidence, *semantic_figure_evidence)
        raw_reference_limitations = provider_diagnostics.get("reference_context_limitations", ())
        reference_evidence_limitations = (
            tuple(
                dict.fromkeys(
                    item.strip()
                    for item in raw_reference_limitations
                    if isinstance(item, str) and item.strip()
                )
            )[:100]
            if isinstance(raw_reference_limitations, (list, tuple))
            else ()
        )
        incomplete_pdf_document_ids = _incomplete_pdf_evidence_documents(
            provider_diagnostics, {item.source_leaf.document_id for item in claim_evidence},
        )
        if incomplete_pdf_document_ids:
            reference_evidence_limitations = (
                "The available passages cover only the verified parts of a partially reconstructed PDF.",
                *reference_evidence_limitations,
            )[:100]
        planned_requirements = (
            request.question_requirement_plan.requirements
            if request.question_requirement_plan is not None
            else ()
        )
        unresolved_requirement_ids = {
            *sufficiency_decision.missing_requirement_ids,
            *sufficiency_decision.weak_requirement_ids,
            *sufficiency_decision.contradictory_requirement_ids,
        }
        unresolved_requirement_aliases = tuple(
            f"R{index}"
            for index, item in enumerate(planned_requirements, start=1)
            if item.requirement_id in unresolved_requirement_ids
        )
        requirement_alias_by_id = {
            item.requirement_id: f"R{index}"
            for index, item in enumerate(planned_requirements, start=1)
        }
        semantic_requirement_coverage = tuple(
            _answer_coverage_from_assessment(
                item, requirement_alias_by_id[item.requirement_id], evidence_alias_by_id
            )
            for item in sufficiency_decision.requirement_findings
            if item.requirement_id in requirement_alias_by_id
        )
        required_companions_by_alias = {
            evidence_alias_by_id[key]: tuple(evidence_alias_by_id.get(item, item) for item in companions)
            for key, companions in (required_source_companions or {}).items() if key in evidence_alias_by_id
        }
        assessed_excerpts_by_alias = {
            evidence_alias_by_id[key]: interval for key, interval in (inspected_intervals or {}).items()
            if interval is not None and key in evidence_alias_by_id
        }
        if inspected_intervals is not None:
            absent = {item for members in required_companions_by_alias.values() for item in members
                      if item not in evidence_id_by_alias}
            if absent:
                # This group did not reach the validated assessment. Don't reinterpret the retained lead alone.
                fit = provider_diagnostics.get("evidence_size_failure") or (
                    provider_diagnostics.get("assessment_input_fits") or [{}]
                )[-1]
                raise EvidenceInputSizeError(
                    "answer_companion_binding", fit.get("original_chars", fit.get("actual", 0)),
                    fit.get("limit", 0), len(absent),
                )
        maximum_output_characters = (
            request.question_requirement_plan.max_output_characters
            if request.question_requirement_plan is not None else 50_000
        )
        required_docs = _required_reading_documents(request)
        graph = getattr(self.semantic_answer_slice, "associative_evidence", None)
        try:
            if graph:
                graph.bind(ledger, requirement_alias_by_id)
            semantic_answer = preserved_semantic_answer
            if semantic_answer is None:
                from super_rag.answer_trace import trace_for

                qa_trace = trace_for(request.request_id)
                if qa_trace is not None:
                    findings_by_requirement = {
                        finding.requirement_id: finding
                        for finding in sufficiency_decision.requirement_findings
                    }
                    obligation_findings = {
                        finding.obligation_id: finding
                        for finding in sufficiency_decision.obligation_findings
                    }
                    qa_trace.record(
                        "evidence_assessment",
                        "Material evidence entering answer construction",
                        json.dumps({
                            "semantic_task_namespace": semantic_task_namespace,
                            "candidate_evidence_ids": _ranked_evidence_ids_from_candidates(candidates),
                            "admitted_evidence_ids": evidence.source_evidence_ids,
                            "source_id_by_alias": evidence_id_by_alias,
                            "requirements": {
                                requirement_alias_by_id[item.requirement_id]: {
                                    "requirement_id": item.requirement_id,
                                    "assessed_state": finding.state.value if finding else None,
                                    "assessed_evidence_ids": finding.evidence_ids if finding else (),
                                }
                                for item in planned_requirements if item.material
                                for finding in (findings_by_requirement.get(item.requirement_id),)
                            },
                            "material_obligations": {
                                obligation.obligation_id: {
                                    "parent_requirement_ids": obligation.parent_requirement_ids,
                                    "assessed_state": finding.state.value if finding else None,
                                    "assessed_evidence_ids": finding.evidence_ids if finding else (),
                                }
                                for obligation in plan.retrieval_obligations
                                if obligation.materiality.value == "material"
                                for finding in (obligation_findings.get(obligation.obligation_id),)
                            },
                        }, ensure_ascii=False),
                    )
                semantic_answer = self.semantic_answer_slice.answer(
                    request_id=request.request_id,
                    question=request.user_query,
                    evidence=semantic_evidence,
                    requirements=tuple(
                        SemanticAnswerRequirement(
                            requirement_alias=f"R{index}",
                            description=item.requested_value,
                            materiality_reason=(
                                item.planning.materiality_reason
                                if item.planning is not None
                                and item.planning.materiality_reason is not None
                                else ""
                            ),
                            evidence_needed=(
                                item.planning.evidence_needed
                                if item.planning is not None
                                and item.planning.evidence_needed is not None
                                else ""
                            ),
                            expected_contribution=(
                                item.planning.expected_contribution
                                if item.planning is not None
                                else ""
                            ),
                            completion_criterion=(
                                item.planning.completion_criterion
                                if item.planning is not None
                                else f"Provide source support for {item.requested_value}."
                            ),
                            material=item.material,
                        )
                        for index, item in enumerate(
                            planned_requirements,
                            start=1,
                        )
                    ),
                    answer_brief=(
                        (
                            request.question_requirement_plan.answer_shape
                            + (
                                "\nCoverage requirement: represent every material supplied "
                                "source because the semantic planner selected the bounded "
                                "document_complete retrieval scope."
                                if effective_retrieval_scope
                                == DocumentRetrievalScope.document_complete
                                else ""
                            )
                        )
                        if request.question_requirement_plan is not None
                        else plan.required_answer_shape
                    ),
                    user_goal=(
                        request.question_requirement_plan.user_goal
                        if request.question_requirement_plan is not None
                        and request.question_requirement_plan.user_goal is not None
                        else "Answer the user's question."
                    ),
                    scope_and_depth=(
                        request.question_requirement_plan.scope_and_depth
                        if request.question_requirement_plan is not None
                        and request.question_requirement_plan.scope_and_depth is not None
                        else "Use a proportionate level of source-grounded detail."
                    ),
                    organization_guidance=(
                        request.question_requirement_plan.organization_guidance
                        if request.question_requirement_plan is not None
                        and request.question_requirement_plan.organization_guidance is not None
                        else "Use the clearest organization for the answer."
                    ),
                    long_form_architecture=(
                        request.question_requirement_plan.long_form_architecture
                        if request.question_requirement_plan is not None
                        else None
                    ),
                    answer_contract_digest=(
                        request.question_requirement_plan.answer_contract_digest
                        if request.question_requirement_plan is not None
                        else None
                    ),
                    answer_contract_review_digest=(
                        request.question_requirement_plan.answer_contract_review_digest
                        if request.question_requirement_plan is not None
                        else None
                    ),
                    requirement_coverage=semantic_requirement_coverage,
                    relation_not_established=sufficiency_decision.answerability_issue == AnswerabilityIssue.relation_not_established,
                    retrieval_scope=effective_retrieval_scope,
                    complete_document_ids=complete_document_ids,
                    answer_disposition=sufficiency_decision.disposition,
                    unresolved_requirement_aliases=unresolved_requirement_aliases,
                    maximum_draft_rounds=maximum_draft_rounds,
                    maximum_output_characters=maximum_output_characters,
                    answer_detail_label=(
                        request.question_requirement_plan.effective_answer_detail.value
                        if request.question_requirement_plan is not None
                        and request.question_requirement_plan.effective_answer_detail is not None
                        else "standard"
                    ),
                    assessed_excerpts_by_alias=assessed_excerpts_by_alias if inspected_intervals is not None else None,
                    required_companions_by_alias=required_companions_by_alias or None,
                    required_document_ids=required_docs,
                    inherited_evidence_limitations=reference_evidence_limitations,
                    incomplete_pdf_document_ids=incomplete_pdf_document_ids,
                    semantic_task_namespace=semantic_task_namespace,
                    fast_draft_eligible=(
                        SemanticTaskKind.fast_answer_draft in self.semantic_answer_slice.runtime.registrations
                        and not semantic_task_namespace
                        and _can_try_fast_draft(request.question_requirement_plan, sufficiency_decision)
                        and not referenced_figure_evidence
                        and not reference_evidence_limitations
                    ),
                )
            else:
                if preserved_semantic_evidence_id_by_alias is None and semantic_answer.evidence_pack.size_adjustment:
                    # Internal checkpoint maps start with every retrieved alias; only the fitted
                    # package reached the reviewer. Explicitly supplied maps are still validated as-is.
                    evidence_id_by_alias = {
                        alias: evidence_id_by_alias[alias] for alias in semantic_answer.evidence_pack.evidence_aliases
                    }
                _validate_preserved_semantic_answer(
                    request=request,
                    semantic_answer=semantic_answer,
                    evidence_id_by_alias=evidence_id_by_alias,
                    claim_evidence=claim_evidence,
                    referenced_figure_evidence=referenced_figure_evidence,
                )
            if required_docs:
                fitted_aliases = set(semantic_answer.evidence_pack.evidence_aliases)
                supplied = {
                    item.document_id for item in semantic_native_evidence
                    if item.evidence_alias in fitted_aliases and item.source_modality != "publication_details"
                }
                provider_diagnostics["missing_required_documents_at_writer"] = tuple(
                    doc for doc in required_docs if doc not in supplied
                )
            _validate_semantic_figure_claim_provenance(
                semantic_answer=semantic_answer,
                evidence_id_by_alias=evidence_id_by_alias,
                claim_evidence=claim_evidence,
                referenced_figure_evidence=referenced_figure_evidence,
                active_request_id=request.request_id,
                active_generation_id=request.generation.generation_id,
                semantic_profile_id=request.semantic_pipeline_profile_id,
                authorized_document_raw_digests=(
                    self.semantic_answer_slice.authorized_figure_document_raw_digests
                ),
            )
            if (
                not provider_diagnostics.get("release_checkpoint_preserved")
                and SemanticTaskKind.selective_finding_proposal in self.semantic_answer_slice.runtime.registrations
            ):
                semantic_answer = self.semantic_answer_slice.recover_selected_finding(
                    semantic_answer, request_id=request.request_id, question=request.user_query,
                    evidence=semantic_evidence, maximum_output_characters=maximum_output_characters,
                    semantic_task_namespace=semantic_task_namespace,
                    assessed_finding_summaries=_selective_finding_summaries(
                        sufficiency_decision, request.question_requirement_plan, requirement_alias_by_id,
                    ),
                )
        except SemanticCancellationError:
            failure_diagnostics = _with_semantic_runtime_diagnostics(
                provider_diagnostics, self.semantic_answer_slice
            )
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=evidence,
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=candidates,
                provider_diagnostics=failure_diagnostics,
                kind=TerminalOutcomeKind.cancelled,
                message="Semantic answer production was cancelled.",
                cause="semantic_pipeline_cancelled",
            )
        except TimeoutError:
            if raise_recoverable_answer_failure:
                raise
            failure_diagnostics = _with_semantic_runtime_diagnostics(
                provider_diagnostics, self.semantic_answer_slice
            )
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=evidence,
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=candidates,
                provider_diagnostics=failure_diagnostics,
                kind=TerminalOutcomeKind.timeout,
                message="Semantic answer production reached its deadline.",
                cause="semantic_pipeline_timeout",
            )
        except SemanticProviderUnavailableError as exc:
            if raise_recoverable_answer_failure:
                raise
            failure_diagnostics = _with_semantic_runtime_diagnostics(
                provider_diagnostics, self.semantic_answer_slice
            )
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=evidence,
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=candidates,
                provider_diagnostics=failure_diagnostics,
                kind=TerminalOutcomeKind.provider_unavailable,
                message=provider_failure_message(
                    exc, "The selected semantic provider became unavailable."
                ),
                cause="semantic_provider_unavailable",
            )
        except SemanticUsefulnessActionError as exc:
            if exc.action == "retrieve_named_gap" or raise_recoverable_answer_failure:
                raise
            failure_diagnostics = _with_semantic_runtime_diagnostics(
                provider_diagnostics, self.semantic_answer_slice
            )
            kind = _usefulness_terminal_kind(exc.action)
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=evidence,
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=candidates,
                provider_diagnostics=failure_diagnostics,
                kind=kind,
                message=exc.user_message,
                cause=f"semantic_usefulness_{exc.action}",
            )
        except (SemanticAnswerRejectedError, SemanticInvalidOutputError) as exc:
            if raise_recoverable_answer_failure:
                raise
            failure_diagnostics = _with_semantic_runtime_diagnostics(
                provider_diagnostics, self.semantic_answer_slice
            )
            failure_diagnostics["semantic_answer_rejection"] = str(exc)[:1_000]
            rejection_code = exc.reason_code if isinstance(exc, SemanticAnswerRejectedError) else None
            unassigned = rejection_code == "no_claim_for_requirement"
            if unassigned:
                failure_diagnostics["semantic_answer_rejection_code"] = rejection_code
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=evidence,
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=candidates,
                provider_diagnostics=failure_diagnostics,
                kind=TerminalOutcomeKind.insufficient_evidence,
                message=(
                    "RAGI could not link a statement in the selected sources to what you asked."
                    if unassigned
                    else "The answer did not pass semantic factual and usefulness review."
                ),
                cause="semantic_answer_rejected",
            )
        except SemanticBudgetExceededError as exc:
            if raise_recoverable_answer_failure:
                raise
            failure_diagnostics = _with_semantic_runtime_diagnostics(
                provider_diagnostics, self.semantic_answer_slice
            )
            budget_message, budget_cause = _semantic_budget_failure(exc)
            from super_rag.retrieval.direct_scientific_answers import modes

            direct = getattr(self.semantic_answer_slice, "associative_evidence", None)
            limited = (
                getattr(direct, "direct_answer", None) in modes.TEXTUAL
                and budget_cause != "semantic_budget_wall_time_exhausted"
            )
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=evidence,
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=candidates,
                provider_diagnostics=failure_diagnostics,
                kind=TerminalOutcomeKind.processing_limited if limited else TerminalOutcomeKind.timeout,
                message=budget_message,
                cause=budget_cause,
            )

        if complete_scope_fallback:
            # This is verified execution metadata, not a model-proposed answer claim.
            # Add it only after successful composition or preserved-answer validation.
            semantic_answer = SemanticVerticalAnswer.model_validate({
                **semantic_answer.model_dump(),
                "evidence_limitations": merge_evidence_limitations(
                    (COMPLETE_DOCUMENT_SCOPE_LIMITATION,),
                    semantic_answer.evidence_limitations,
                ),
            })

        used_aliases = _semantic_answer_used_evidence_aliases(semantic_answer)
        result_evidence_id_by_alias = (
            {alias: evidence_id_by_alias[alias] for alias in used_aliases}
            if preserved_semantic_answer is not None
            else evidence_id_by_alias
        )
        if semantic_answer.evidence_pack.size_adjustment:
            result_evidence_id_by_alias = {
                alias: evidence_id_by_alias[alias] for alias in semantic_answer.evidence_pack.evidence_aliases
            }
            provider_diagnostics["answer_evidence_size_adjustment"] = (
                semantic_answer.evidence_pack.size_adjustment.model_dump(mode="json")
            )
        used_ids = {evidence_id_by_alias[alias] for alias in used_aliases}
        outcome_evidence = _semantic_outcome_evidence(
            request_id=request.request_id,
            generation=request.generation,
            original_evidence=evidence,
            claim_evidence=claim_evidence,
            referenced_figure_evidence=referenced_figure_evidence,
            used_evidence_ids=used_ids,
        )
        context = RuntimeStageContext(
            request_id=request.request_id,
            user_query=request.user_query,
            generation=request.generation,
            source_leaves=tuple(outcome_evidence.source_leaves),
            figure_observations=tuple(outcome_evidence.figure_observations),
            answer_text=semantic_answer.answer_text,
        )
        report_question_progress(
            self.progress,
            stage=QuestionProgressStage.final_checks,
            status=QuestionProgressStatus.started,
            safe_message="Running final citation, provenance, value, and disclosure checks.",
        )
        stage_path = (
            (
                self.stages.claim_builder,
                RunnerStage.claims,
                RunnerState.claims_built,
                "semantic_claims_extracted",
            ),
            (
                self.stages.claim_verifier,
                RunnerStage.verification,
                RunnerState.claims_verified,
                "semantic_claims_source_closed",
            ),
            (
                self.stages.answer_planner,
                RunnerStage.answer_planning,
                RunnerState.answer_planned,
                "semantic_answer_planned",
            ),
            (
                self.stages.context_compiler,
                RunnerStage.context_compilation,
                RunnerState.context_compiled,
                "semantic_evidence_pack_compiled",
            ),
            (
                self.stages.answer_writer,
                RunnerStage.synthesis,
                RunnerState.answer_drafted,
                "semantic_answer_composed",
            ),
            (
                self.stages.answer_auditor,
                RunnerStage.audit,
                RunnerState.answer_audited,
                "semantic_reviews_passed",
            ),
            (
                self.stages.disclosure_gate,
                RunnerStage.disclosure,
                RunnerState.disclosure_reviewed,
                "semantic_answer_disclosure_reviewed",
            ),
        )
        prior_ids = tuple(outcome_evidence.evidence_ids)
        for stage, budget_stage, state, cause in stage_path:
            stage_result = self._run_stage(stage, context, ledger, budget_stage)
            outputs = _ordered_unique_event_ids(
                semantic_answer.evidence_pack.pack_digest,
                *semantic_answer.invocation_digests,
                *stage_result.artifact_ids,
            )
            events.append(
                self._transition(
                    snapshot,
                    request,
                    state,
                    ledger,
                    cause=cause,
                    inputs=prior_ids,
                    outputs=outputs,
                )
            )
            prior_ids = outputs
        disclosure = self.disclosure_tracker.evaluate(
            subject_key=request.subject_key or request.request_id,
            tenant_scope=request.tenant_scope,
            query=request.user_query,
            answer_text=semantic_answer.answer_text,
            policy=request.disclosure_policy,
        )
        diagnostics = {
            **provider_diagnostics,
            "semantic_answer": {
                **_semantic_runtime_diagnostics(self.semantic_answer_slice),
                "profile_id": request.semantic_pipeline_profile_id,
                "evidence_pack_digest": semantic_answer.evidence_pack.pack_digest,
                "invocation_digests": semantic_answer.invocation_digests,
                "assured_unit_count": len(semantic_answer.assurance_bindings),
                "factual_review": semantic_answer.factual_review.accepted,
                "usefulness_action": semantic_answer.usefulness_review.action,
                "release_checkpoint_digest": (semantic_answer.release_checkpoint_digest),
                "evidence_limitations": semantic_answer.evidence_limitations,
                "processing_notes": semantic_answer.processing_notes,
                "shortfalls": tuple(
                    item.model_dump(mode="json") for item in semantic_answer.shortfalls
                ),
            },
        }
        if disclosure.status == DisclosureStatus.blocked:
            return self._terminal_rag(
                request=request,
                plan=plan,
                evidence=(outcome_evidence if preserved_semantic_answer is not None else evidence),
                outcome_evidence=outcome_evidence,
                snapshot=snapshot,
                ledger=ledger,
                events=events,
                settings=settings,
                candidates=candidates,
                provider_diagnostics=diagnostics,
                kind=TerminalOutcomeKind.security_blocked,
                message="The answer was blocked by the disclosure and extraction policy.",
                cause="semantic_answer_disclosure_blocked",
                semantic_answer=semantic_answer,
                semantic_disclosure=disclosure,
                semantic_evidence_id_by_alias=result_evidence_id_by_alias,
            )
        if (request.passage_informed_search and preserved_semantic_answer is None
                and len(used_ids) == 2 and semantic_answer.terminal_outcome == "completed"):
            quote_digest = passage_review.joint_quote_digest(
                semantic_answer, result_evidence_id_by_alias, outcome_evidence.source_leaves,
                originals={item.evidence_alias: item.source_text for item in semantic_native_evidence},
            )
            if quote_digest is not None:
                diagnostics["semantic_answer"]["joint_quote_digest"] = quote_digest
        report_question_progress(
            self.progress,
            stage=QuestionProgressStage.final_checks,
            status=QuestionProgressStatus.completed,
            safe_message="Final source, citation, provenance, and disclosure checks passed.",
        )
        report_question_progress(
            self.progress,
            stage=QuestionProgressStage.checking_answer,
            status=QuestionProgressStatus.completed,
            safe_message=(
                "The best factually supported answer passed final citation and disclosure checks."
                if semantic_answer.terminal_outcome == "partial_answer"
                else "The answer passed factual, usefulness, citation, and disclosure checks."
            ),
        )
        result = self._terminal_rag(
            request=request,
            plan=plan,
            evidence=(outcome_evidence if preserved_semantic_answer is not None else evidence),
            outcome_evidence=outcome_evidence,
            snapshot=snapshot,
            ledger=ledger,
            events=events,
            settings=settings,
            candidates=candidates,
            provider_diagnostics=diagnostics,
            kind=TerminalOutcomeKind(semantic_answer.terminal_outcome),
            message=semantic_answer.user_message,
            answer_text=semantic_answer.answer_text,
            cause="semantic_answer_disclosure_approved",
            semantic_answer=semantic_answer,
            semantic_disclosure=disclosure,
            semantic_evidence_id_by_alias=result_evidence_id_by_alias,
        )
        if (
            preserved_semantic_answer is None
            and not provider_diagnostics.get("release_checkpoint_preserved")
            and result.terminal_outcome.kind == TerminalOutcomeKind.completed
            and result.canonical_run is not None and result.semantic_answer is not None
            and result.semantic_answer.checkpoint_recovery_decision is None
            and getattr(self.semantic_answer_slice, "linked_answer_review", False) is True
        ):
            try:
                proof = linked_answer.release_digest(
                    result.canonical_run, result.semantic_answer, result.semantic_evidence_id_by_alias,
                )
            except ValueError:
                # A missing receipt prevents admission without suppressing a checked answer.
                proof = None
            result.provider_diagnostics["semantic_answer"]["linked_review_digest"] = proof
        return result

    def configuration_report(
        self,
        *,
        route: RunnerRoute,
        configured: dict[str, Any] | None = None,
    ) -> EffectiveConfiguration:
        """Resolve the same effective-setting report at startup and request time."""

        return resolve_settings(
            specs=self.setting_specs,
            configured=configured or {},
            route=route.value,
            safety_critical_names=frozenset(
                spec.name for spec in self.setting_specs if spec.safety_critical
            ),
        )

    @staticmethod
    def _admit_provider_results(
        *,
        request: RunnerRequest,
        planning_context: RuntimeStageContext,
        provider_results: tuple[AdaptedProviderResult, ...],
    ) -> _AdmittedRound:
        (
            source_leaves,
            candidates,
            answer_text,
            returned_texts,
            source_policy_records,
            retrieval_context,
        ) = _merge_provider_results(provider_results)
        canonical_candidates = tuple(
            candidate for result in provider_results for candidate in result.canonical_candidates()
        )
        admission_report = admit_retrieval_candidates(
            query=request.user_query,
            policy=RequestAdmissionPolicy(
                request_id=request.request_id,
                generation_id=request.generation.generation_id,
                allowed_access_classes=request.allowed_access_classes,
                allowed_document_ids=request.allowed_document_ids,
                minimum_authority=request.minimum_source_authority,
                allow_unverified_extraction=request.allow_unverified_extraction,
                minimum_query_term_overlap=request.minimum_query_term_overlap,
            ),
            candidates=canonical_candidates,
            source_leaves=source_leaves,
            source_policy_records=source_policy_records,
            returned_text_by_candidate_id=returned_texts,
        )
        admitted_leaf_ids = {item.evidence_id for item in admission_report.admitted_items}
        admitted_source_leaves = tuple(
            leaf for leaf in source_leaves if leaf.evidence_id in admitted_leaf_ids
        )
        admitted_leaf_ids_by_source = {leaf.leaf_id for leaf in admitted_source_leaves}
        admitted_element_ids = {
            element_id for leaf in admitted_source_leaves for element_id in leaf.element_ids
        }
        admitted_retrieval_context = tuple(
            context
            for context in retrieval_context
            if (
                set(context.reference.source_leaf_ids) & admitted_leaf_ids_by_source
                or set(context.source_element_ids) & admitted_element_ids
            )
        )
        evidence = EvidenceSet(
            request_id=request.request_id,
            generation=request.generation,
            source_leaves=list(admitted_source_leaves),
        )
        context = planning_context.model_copy(
            update={
                "source_leaves": admitted_source_leaves,
                "candidate_ids": tuple(candidate.candidate_id for candidate in candidates),
                "answer_text": answer_text,
            }
        )
        return _AdmittedRound(
            source_leaves=source_leaves,
            candidates=candidates,
            canonical_candidates=canonical_candidates,
            answer_text=answer_text,
            returned_texts=returned_texts,
            source_policy_records=source_policy_records,
            admission_report=admission_report,
            evidence=evidence,
            context=context,
            retrieval_context=admitted_retrieval_context,
        )

    def _retrieve_structural_wave(
        self,
        *,
        request: RunnerRequest,
        recovery_requests: tuple[StructuralContextRecoveryRequest, ...],
        admitted_source_leaves: tuple[SourceLeafRef, ...],
        admitted_context: tuple[RepresentationArtifact, ...],
        maximum_new_items: int,
        on_attempt: Callable[[], None],
    ) -> tuple[
        tuple[AdaptedProviderResult, ...],
        tuple[StructuralContextRecoveryRecord, ...],
    ]:
        policy = self.structural_recovery_policy
        if policy is None or not recovery_requests:
            return (), ()
        if maximum_new_items < 1:
            return (), ()
        effective_policy = policy.model_copy(
            update={
                "maximum_neighbours": min(
                    policy.maximum_neighbours,
                    maximum_new_items,
                )
            }
        )
        capable = tuple(
            provider
            for provider in self.providers
            if callable(getattr(provider, "recover_structural_context", None))
        )
        if len(capable) != 1:
            if capable:
                raise ProviderExecutionError(
                    "structural recovery requires exactly one representation owner"
                )
            return (), ()
        provider = capable[0]
        recover = cast(Any, provider).recover_structural_context
        current_leaves = list(admitted_source_leaves)
        current_context = list(admitted_context)
        results: list[AdaptedProviderResult] = []
        records: list[StructuralContextRecoveryRecord] = []
        selected_count = 0
        publication_count = 0
        neighbour_count = 0
        for recovery_request in recovery_requests:
            if recovery_request.publication_context_fields and not callable(
                getattr(provider, "recover_publication_context", None)
            ):
                continue
            if request.cancellation.cancelled:
                raise TimeoutError("request cancelled during structural recovery")
            remaining_items = maximum_new_items - selected_count
            if remaining_items <= 0:
                break
            request_policy = effective_policy.model_copy(update={
                "maximum_anchors": min(policy.maximum_anchors, publication_count + remaining_items),
                "maximum_neighbours": min(effective_policy.maximum_neighbours, neighbour_count + remaining_items),
            })
            anchor_documents = {
                leaf.document_id for leaf in admitted_source_leaves
                if leaf.evidence_id in recovery_request.anchor_evidence_ids
            }
            on_attempt()
            observation, record = recover(
                recovery_request,
                policy=request_policy,
                admitted_source_leaves=tuple(current_leaves),
                admitted_context=tuple(current_context),
                allowed_document_ids=request.allowed_document_ids,
                allowed_access_scope=request.allowed_access_scope,
            )
            if not isinstance(record, StructuralContextRecoveryRecord):
                raise ProviderExecutionError(
                    "structural provider returned an invalid recovery record"
                )
            if any(leaf.document_id not in anchor_documents for leaf in observation.source_leaves):
                raise ProviderExecutionError("structural recovery crossed the anchor document scope")
            records.append(record)
            selected_count += record.selected_count
            if recovery_request.publication_context_fields:
                publication_count += record.selected_count
            else:
                neighbour_count += record.selected_count
            if (publication_count > policy.maximum_anchors
                    or neighbour_count > effective_policy.maximum_neighbours
                    or selected_count > maximum_new_items):
                raise ProviderExecutionError(
                    "structural provider exceeded the recovery evidence ceiling"
                )
            if not observation.source_leaves:
                continue
            adapted = adapt_provider_observation(
                observation,
                generation=request.generation,
                query=request.user_query,
                lane=RetrievalLane.structural,
                representation_kind=RepresentationKind.contextual_text,
                charged_duration_ms=0,
            )
            adapted.diagnostics["recovery_anchor_ids"] = recovery_request.anchor_evidence_ids
            results.append(adapted)
            current_leaves.extend(observation.source_leaves)
            current_context.extend(observation.retrieval_context)
        return tuple(results), tuple(records)

    def _retrieve_reference_wave(
        self,
        *,
        request: RunnerRequest,
        recovery_requests: tuple[_ReferenceRecoveryRequest, ...],
        diagnostics: dict[str, Any] | None = None,
        prior_target_count: int = 0,
        prior_context_characters: int = 0,
    ) -> tuple[tuple[AdaptedProviderResult, ...], tuple[ReferenceFollowResult, ...]]:
        policy = self.reference_traversal_policy
        if policy is None or not recovery_requests:
            return (), ()
        stage: ReferenceRecoveryStage = "provider_selection"
        reason: ReferenceRecoveryReason = "provider_selection_failed"
        provider_selected = False
        prepared_count = 0
        processed_request_count = 0
        selected_targets = 0
        context_characters = 0

        def publish(exc: Exception | None) -> None:
            if diagnostics is not None:
                diagnostics["reference_recovery_diagnostic"] = ReferenceRecoveryDiagnostic(
                    status="completed" if exc is None else "failed",
                    stage=stage,
                    reason_code=None if exc is None else reason,
                    exception_type=None if exc is None else type(exc).__name__[:200],
                    request_count=len(recovery_requests),
                    provider_selected=provider_selected,
                    prepared_count=prepared_count,
                    processed_request_count=processed_request_count,
                    observed_target_count=selected_targets,
                    observed_context_characters=context_characters,
                ).model_dump(mode="json")

        try:
            capable = tuple(
                provider
                for provider in self.providers
                if callable(getattr(provider, "recover_reference_context", None))
            )
            if len(capable) != 1:
                if capable:
                    reason = "multiple_providers"
                    raise ProviderExecutionError(
                        "reference recovery requires exactly one representation owner"
                    )
                reason = "provider_unavailable"
                raise ProviderExecutionError("reference recovery provider is unavailable")
            provider_selected = True
            stage, reason = "reference_preparation", "preparation_failed"
            recover = cast(Any, capable[0]).recover_reference_context
            prepare = getattr(capable[0], "prepare_reference_resolution", None)
            prepared: list[object] = []
            if callable(prepare):
                for recovery_request in recovery_requests:
                    item = prepare(
                        request_id=request.request_id,
                        proposal=recovery_request.proposal,
                        mention=recovery_request.mention,
                    )
                    prepared_count += 1
                    if item is not None:
                        prepared.append(item)
            prepared_requests = tuple(
                item for item in prepared if isinstance(item, ReferenceResolutionRequest)
            )
            decisions: dict[str, ReferenceResolutionDecision] = {
                item.mention_id: item
                for item in prepared
                if isinstance(item, ReferenceResolutionDecision)
            }
            if prepared_requests:
                stage, reason = "semantic_resolution", "resolution_failed"
                if self.semantic_reference_resolver is None:
                    reason = "resolver_unavailable"
                    raise ProviderExecutionError(
                        "ambiguous reference resolution provider is unavailable"
                    )
                resolved = self.semantic_reference_resolver.resolve_batch(
                    request_id=request.request_id,
                    query=request.user_query,
                    requests=prepared_requests,
                )
                expected_mentions = {prepared.proposal.mention_id for prepared in prepared_requests}
                if set(resolved) != expected_mentions:
                    reason = "resolver_decisions_mismatch"
                    raise ProviderExecutionError(
                        "reference resolver returned incomplete or foreign decisions"
                    )
                decisions.update(resolved)
            results: list[AdaptedProviderResult] = []
            records: list[ReferenceFollowResult] = []
            for recovery_request in recovery_requests:
                stage, reason = "reference_recovery", "provider_recovery_failed"
                if request.cancellation.cancelled:
                    raise TimeoutError("request cancelled during reference recovery")
                observation, record = recover(
                    request_id=request.request_id,
                    query=request.user_query,
                    proposal=recovery_request.proposal,
                    mention=recovery_request.mention,
                    allowed_access_scope=request.allowed_access_scope,
                    resolution_decision=decisions.get(recovery_request.proposal.mention_id),
                )
                stage, reason = "record_validation", "invalid_traversal_record"
                if not isinstance(record, ReferenceFollowResult):
                    raise ProviderExecutionError(
                        "reference provider returned an invalid traversal record"
                    )
                selected_targets += len(record.traversal.steps)
                context_characters += record.traversal.context_character_count
                stage, reason = "target_budget", "target_limit_exceeded"
                if prior_target_count + selected_targets > policy.maximum_targets:
                    raise ProviderExecutionError("reference provider exceeded its target ceiling")
                stage, reason = "context_budget", "context_limit_exceeded"
                if prior_context_characters + context_characters > policy.maximum_context_characters:
                    raise ProviderExecutionError(
                        "reference provider exceeded its combined context ceiling"
                    )
                records.append(record)
                stage, reason = "observation_adaptation", "observation_adaptation_failed"
                if any(leaf.document_id != recovery_request.mention.document_id for leaf in observation.source_leaves):
                    raise ProviderExecutionError("reference recovery crossed the source document scope")
                if observation.source_leaves:
                    results.append(
                        adapt_provider_observation(
                            observation,
                            generation=request.generation,
                            query=request.user_query,
                            lane=RetrievalLane.structural,
                            representation_kind=RepresentationKind.contextual_text,
                            charged_duration_ms=0,
                        )
                    )
                    results[-1].diagnostics["recovery_anchor_ids"] = (recovery_request.proposal.evidence_id,)
                processed_request_count += 1
            stage = "complete"
            publish(None)
            return tuple(results), tuple(records)
        except Exception as exc:
            if isinstance(exc, SemanticCancellationError):
                reason = "cancelled"
            elif isinstance(exc, TimeoutError):
                reason = "cancelled" if request.cancellation.cancelled else "timeout"
            publish(exc)
            raise

    def _retrieve(
        self,
        request: RunnerRequest,
        ledger: BudgetLedger,
        *,
        query: str,
        allowed_document_ids: frozenset[str] = frozenset(),
        excluded_document_ids: frozenset[str] = frozenset(),
        corrective: bool = False,
        discovery: bool = False,
    ) -> tuple[tuple[AdaptedProviderResult, ...], dict[str, Any]]:
        available_ms, hard_limit_ms = _retrieval_window(ledger, request.cancellation)
        executor = ThreadPoolExecutor(
            max_workers=min(request.budget.retrieval_concurrency, len(self.providers)),
            thread_name_prefix="super-rag-retrieval",
        )
        futures: dict[Future[AdaptedProviderResult], str] = {
            executor.submit(
                self._retrieve_one,
                provider,
                request,
                query,
                allowed_document_ids,
                excluded_document_ids,
                corrective,
                discovery,
            ): provider.name
            for provider in self.providers
        }
        successes: list[AdaptedProviderResult] = []
        failures: dict[str, str] = {}
        timed_out = 0
        try:
            done, not_done = _wait_for_retrieval(tuple(futures), available_ms, request.cancellation, hard_limit_ms)
            overrun = _charge_completed_searches(ledger, done) if discovery else None
            timed_out = len(not_done)
            for future in not_done:
                failures[futures[future]] = "TimeoutError"
            if not_done and not request.cancellation.cancelled:
                request.cancellation.expire()
            if request.cancellation.cancelled:
                raise TimeoutError("request cancelled during provider execution")
            for future in sorted(done, key=lambda item: futures[item]):
                provider_name = futures[future]
                try:
                    result = future.result()
                    if result.provider_name != provider_name:
                        raise ProviderExecutionError(
                            "provider result identity differs from invoked provider"
                        )
                    successes.append(result)
                except TimeoutError:
                    if discovery:
                        raise
                    timed_out += 1
                    failures[provider_name] = "TimeoutError"
                except ProviderExecutionError:
                    raise
                except Exception as exc:
                    failures[provider_name] = type(exc).__name__
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
        if not successes:
            if timed_out == len(self.providers):
                raise TimeoutError("all providers timed out")
            raise _AllProvidersUnavailableError(failures)
        if overrun is not None:
            raise overrun
        if not discovery:
            ledger.consume(RunnerStage.retrieval, sum(result.charged_duration_ms for result in successes))
        return tuple(sorted(successes, key=lambda item: item.provider_name)), {
            "successful_providers": [result.provider_name for result in successes],
            "failed_providers": failures,
            "providers": {
                result.provider_name: result.diagnostics
                for result in sorted(successes, key=lambda item: item.provider_name)
            },
        }

    def _navigation_focus(
        self, request: RunnerRequest, proposals: tuple[FollowUpProposal, ...],
        excluded_document_ids: frozenset[str], coverage_report: CoverageReport | None,
        requirements: tuple[EvidenceRequirement, ...],
    ) -> frozenset[str]:
        """Decide any focus before checking which document searches are repeats."""
        if len(proposals) < 2:
            return frozenset()
        navigation_ids: frozenset[str] = frozenset()
        requirement_plan = request.question_requirement_plan
        first = proposals[0]
        selected_requirement_ids = set(first.requirement_ids)
        requirements_by_id = {item.requirement_id: item for item in requirements}
        if (
            requirement_plan is not None
            and requirement_plan.retrieval_scope == DocumentRetrievalScope.focused
            and all(not item.document_ids for item in proposals)
            and request.navigation_generation_id == request.generation.generation_id
            and request.authenticated_navigation_document_ids
            and coverage_report is not None
            and coverage_report.request_id == request.request_id
            and coverage_report.generation_id == request.generation.generation_id
            and selected_requirement_ids <= requirements_by_id.keys()
            and all(not requirements_by_id[item].allowed_document_ids
                    for item in selected_requirement_ids)
            and all(callable(getattr(provider, "retrieve_corrective_scoped", None))
                    for provider in self.providers)
        ):
            focus_reasons = {
                "semantic_follow_up_focus:" + first.query,
                *("semantic_obligation_follow_up_focus:" + obligation.obligation_id
                  + ":" + first.query
                  for obligation in requirement_plan.retrieval_obligations
                  if selected_requirement_ids <= set(obligation.parent_requirement_ids)),
            }
            focused_requirements = {
                item.requirement_id for item in coverage_report.requirements
                if item.state != RequirementCoverageState.covered
                and any(reason in focus_reasons for reason in item.reasons)
            }
            if selected_requirement_ids <= focused_requirements:
                navigation_ids = request.authenticated_navigation_document_ids & frozenset(
                    requirement_plan.adaptive_context_document_ids
                )
                if request.allowed_document_ids:
                    navigation_ids &= request.allowed_document_ids
                navigation_ids -= excluded_document_ids
        return navigation_ids

    def _retrieve_wave(
        self,
        request: RunnerRequest,
        ledger: BudgetLedger,
        *,
        proposals: tuple[FollowUpProposal, ...],
        discovery: bool = False,
        excluded_document_ids: frozenset[str] = frozenset(),
        coverage_report: CoverageReport | None = None,
        requirements: tuple[EvidenceRequirement, ...] = (),
    ) -> tuple[tuple[AdaptedProviderResult, ...], dict[str, Any]]:
        """Run one validated query wave concurrently and charge it as one round."""

        if not proposals:
            raise ValueError("a retrieval wave requires at least one proposal")
        if len(proposals) == 1:
            proposal = proposals[0]
            return self._retrieve(
                request,
                ledger,
                query=proposal.query,
                allowed_document_ids=frozenset(proposal.document_ids),
                excluded_document_ids=excluded_document_ids,
                corrective=True,
                discovery=discovery,
            )
        first = proposals[0]
        navigation_ids = self._navigation_focus(
            request, proposals, excluded_document_ids, coverage_report, requirements,
        )
        # This is one bounded source preference, separate from validated proposals.
        # Every remaining query retains its broad search and normal admission.
        if navigation_ids:
            from super_rag.answer_trace import trace_for

            trace = trace_for(request.request_id)
            if trace is not None:
                trace.record(
                    "retrieval_queries",
                    "Navigation focus for one corrective query",
                    json.dumps({
                        "query": first.query,
                        "document_ids": sorted(navigation_ids),
                        "generation_id": request.navigation_generation_id,
                        "broad_query_count": len(proposals) - 1,
                    }, sort_keys=True),
                )
        available_ms, hard_limit_ms = _retrieval_window(ledger, request.cancellation)
        worker_count = min(
            request.budget.retrieval_concurrency,
            len(proposals) * len(self.providers),
        )
        executor = ThreadPoolExecutor(
            max_workers=worker_count,
            thread_name_prefix="super-rag-retrieval-wave",
        )
        futures: dict[Future[AdaptedProviderResult], tuple[int, str]] = {}
        for query_index, proposal in enumerate(proposals):
            for provider in self.providers:
                future = executor.submit(
                    self._retrieve_one,
                    provider,
                    request,
                    proposal.query,
                    navigation_ids if query_index == 0 and navigation_ids
                    else frozenset(proposal.document_ids),
                    excluded_document_ids,
                    True,
                    discovery,
                )
                futures[future] = (query_index, provider.name)
        successes: list[tuple[int, AdaptedProviderResult]] = []
        failures: dict[str, str] = {}
        try:
            done, not_done = _wait_for_retrieval(tuple(futures), available_ms, request.cancellation, hard_limit_ms)
            overrun = _charge_completed_searches(ledger, done) if discovery else None
            for future in not_done:
                query_index, provider_name = futures[future]
                failures[f"q{query_index + 1}:{provider_name}"] = "TimeoutError"
            if not_done and not request.cancellation.cancelled:
                request.cancellation.expire()
            if request.cancellation.cancelled:
                raise TimeoutError("request cancelled during provider execution")
            for future in sorted(done, key=lambda item: futures[item]):
                query_index, provider_name = futures[future]
                try:
                    result = future.result()
                    if result.provider_name != provider_name:
                        raise ProviderExecutionError(
                            "provider result identity differs from invoked provider"
                        )
                    successes.append((query_index, result))
                except ProviderExecutionError:
                    raise
                except Exception as exc:
                    if discovery and isinstance(exc, TimeoutError):
                        raise
                    failures[f"q{query_index + 1}:{provider_name}"] = type(exc).__name__
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
        if overrun is not None:
            raise overrun
        successful_query_indexes = {index for index, _result in successes}
        missing_query_indexes = set(range(len(proposals))) - successful_query_indexes
        if missing_query_indexes:
            if all(
                failures.get(f"q{index + 1}:{provider.name}") == "TimeoutError"
                for index in missing_query_indexes
                for provider in self.providers
            ):
                raise TimeoutError("a corrective query timed out on every provider")
            raise _CorrectiveRetrievalFailedError("a corrective query failed on every provider")
        if not discovery:
            ledger.consume(
                RunnerStage.retrieval, sum(result.charged_duration_ms for _index, result in successes)
            )
        ordered = tuple(
            result.model_copy(update={"diagnostics": {
                **result.diagnostics,
                "corrective_query_index": query_index,
                "corrective_requirement_ids": proposals[query_index].requirement_ids,
            }})
            for query_index, result in sorted(
                successes,
                key=lambda item: (item[0], item[1].provider_name),
            )
        )
        return ordered, {
            "query_count": len(proposals),
            "requirements_by_query": [tuple(proposal.requirement_ids) for proposal in proposals],
            **({"navigation_focus": {
                "query_index": 0,
                "generation_id": request.navigation_generation_id,
                "document_ids": tuple(sorted(navigation_ids)),
                "broad_query_count": len(proposals) - 1,
            }} if navigation_ids else {}),
            "successful_providers": [result.provider_name for result in ordered],
            "failed_providers": failures,
            "providers": {
                f"q{index + 1}:{result.provider_name}": result.diagnostics
                for index, result in successes
            },
        }

    @staticmethod
    def _retrieve_one(
        provider: RuntimeRetrievalProvider,
        request: RunnerRequest,
        query: str,
        allowed_document_ids: frozenset[str],
        excluded_document_ids: frozenset[str],
        corrective: bool,
        discovery: bool = False,
    ) -> AdaptedProviderResult:
        from super_rag.answer_trace import trace_for

        requirement_plan = request.question_requirement_plan
        if (
            corrective
            and not allowed_document_ids
            and not excluded_document_ids
            and requirement_plan is not None
            and requirement_plan.complete_read_restricts_search
        ):
            # Follow-up focus can omit IDs, but must retain the reviewed report scope.
            # This also selects fresh corrective retrieval through a lane-union provider.
            allowed_document_ids = frozenset(requirement_plan.adaptive_context_document_ids)

        qa_trace = trace_for(request.request_id)
        last_error: Exception | None = None
        for attempt in range(request.budget.retry_limit + 1):
            if request.cancellation.cancelled:
                raise TimeoutError("request cancelled")
            if qa_trace is not None:
                qa_trace.record(
                    "retrieval_queries",
                    f"Provider {provider.name}, attempt {attempt + 1}",
                    query,
                )
            try:
                scoped_retrieve = getattr(provider, "retrieve_scoped", None)
                corrective_scoped_retrieve = getattr(
                    provider,
                    "retrieve_corrective_scoped",
                    None,
                )
                excluding_retrieve = getattr(provider, "retrieve_excluding", None)
                corrective_retrieve = getattr(provider, "retrieve_corrective", None)
                if allowed_document_ids:
                    selected_scoped_retrieve = (
                        corrective_scoped_retrieve
                        if corrective and callable(corrective_scoped_retrieve)
                        else scoped_retrieve
                    )
                    if not callable(selected_scoped_retrieve):
                        raise ProviderExecutionError(
                            "provider does not support required document scoping"
                        )
                    observation = selected_scoped_retrieve(
                        query,
                        generation=request.generation,
                        allowed_document_ids=allowed_document_ids,
                    )
                    if (corrective or request.allowed_document_ids) and any(
                        leaf.document_id not in allowed_document_ids for leaf in observation.source_leaves
                    ):
                        raise ProviderExecutionError("corrective provider crossed its requested document scope")
                elif excluded_document_ids and callable(excluding_retrieve):
                    observation = excluding_retrieve(
                        query,
                        generation=request.generation,
                        excluded_document_ids=excluded_document_ids,
                    )
                elif (
                    corrective
                    and not excluded_document_ids
                    and callable(corrective_retrieve)
                ):
                    observation = corrective_retrieve(
                        query,
                        generation=request.generation,
                    )
                else:
                    observation = provider.retrieve(
                        query,
                        generation=request.generation,
                    )
                charged = observation.diagnostics.get("charged_duration_ms", 0)
                if not isinstance(charged, int) or charged < 0:
                    raise ProviderExecutionError("provider charged duration must be an integer")
                adapted = adapt_provider_observation(
                    observation,
                    generation=request.generation,
                    query=query,
                    charged_duration_ms=charged,
                )
                if qa_trace is not None:
                    qa_trace.record(
                        "returned_chunks",
                        f"Provider {provider.name}, attempt {attempt + 1}: returned evidence",
                        json.dumps(
                            {
                                "answer_text": observation.answer_text,
                                "returned_text_by_evidence_id": (
                                    observation.returned_text_by_evidence_id
                                ),
                                "returned_text_by_candidate_id": (
                                    adapted.returned_text_by_candidate_id
                                ),
                                "retrieval_context": [
                                    item.model_dump(mode="json")
                                    for item in observation.retrieval_context
                                ],
                                "source_leaves": [
                                    item.model_dump(mode="json")
                                    for item in observation.source_leaves
                                ],
                            },
                            indent=2,
                            ensure_ascii=False,
                        ),
                    )
                    qa_trace.record(
                        "rerank_filter",
                        f"Provider {provider.name}: filtering and selected routes",
                        json.dumps(
                            observation.diagnostics,
                            indent=2,
                            ensure_ascii=False,
                            default=str,
                        ),
                    )
                return adapted
            except ProviderExecutionError:
                raise
            except Exception as exc:
                if discovery:
                    # A transport outage can leave the first packet intact. Never
                    # retry past a changed source, permission error or unknown failure.
                    if isinstance(exc, (ConnectionError, TimeoutError)):
                        raise
                    raise ProviderExecutionError("additional retrieval could not validate sources") from exc
                last_error = exc
                if attempt == request.budget.retry_limit:
                    LOGGER.exception(
                        "Retrieval provider %s failed after %s attempt(s)",
                        provider.name,
                        attempt + 1,
                    )
        assert last_error is not None
        raise last_error

    @staticmethod
    def _run_stage(
        stage: Any,
        context: RuntimeStageContext,
        ledger: BudgetLedger,
        budget_stage: RunnerStage,
    ) -> RuntimeStageResult:
        ledger.require(budget_stage)
        result = stage.run(context)
        if result.stage_name != stage.name:
            raise ValueError("stage result identity differs from invoked stage")
        ledger.consume(budget_stage, result.charged_duration_ms)
        return result

    @staticmethod
    def _transition(
        snapshot: RunnerSnapshot,
        request: RunnerRequest,
        to_state: RunnerState,
        ledger: BudgetLedger,
        *,
        cause: str,
        inputs: tuple[str, ...] = (),
        outputs: tuple[str, ...] = (),
        generation_id: str | None = None,
        diagnostics: dict[str, Any] | None = None,
    ) -> RunnerEvent:
        return apply_transition(
            snapshot,
            to_state,
            cause=cause,
            policy_version=request.policy_version,
            remaining_budget_ms=ledger.remaining_ms,
            generation_id=generation_id,
            input_ids=inputs,
            output_ids=outputs,
            diagnostics=diagnostics,
        )

    def _terminal_rag(
        self,
        *,
        request: RunnerRequest,
        plan: ReasoningPlan,
        evidence: EvidenceSet,
        outcome_evidence: EvidenceSet | None = None,
        snapshot: RunnerSnapshot,
        ledger: BudgetLedger,
        events: list[RunnerEvent],
        settings: EffectiveConfiguration,
        candidates: tuple[ProviderCandidate, ...],
        provider_diagnostics: dict[str, Any],
        kind: TerminalOutcomeKind,
        cause: str,
        message: str | None = None,
        answer_text: str | None = None,
        verified_claim_graph: VerifiedClaimGraph | None = None,
        final_answer_artifacts: FinalAnswerArtifacts | None = None,
        semantic_answer: SemanticVerticalAnswer | None = None,
        semantic_disclosure: DisclosureDecisionRecord | None = None,
        semantic_evidence_id_by_alias: dict[str, str] | None = None,
    ) -> DeterministicRunResult:
        failure = provider_diagnostics.get("evidence_size_failure", {})
        if failure.get("previous_assessment_reused") and kind in {
            TerminalOutcomeKind.completed, TerminalOutcomeKind.partial_answer, TerminalOutcomeKind.insufficient_evidence
        }:
            note = "Additional retrieved material could not be assessed within the input size limit."
            if kind == TerminalOutcomeKind.insufficient_evidence:
                kind = TerminalOutcomeKind.processing_limited
                message = "The evidence inspected did not establish the requested answer."
            else:
                kind = TerminalOutcomeKind.partial_answer
                if semantic_answer:
                    semantic_answer = semantic_answer.model_copy(update={
                        "terminal_outcome": "partial_answer",
                        "user_message": " ".join(filter(None, (message, note))),
                        "processing_notes": tuple(dict.fromkeys((*semantic_answer.processing_notes, note))),
                    })
            message = " ".join(filter(None, (message, note)))
        elif kind == TerminalOutcomeKind.insufficient_evidence and provider_diagnostics.get(
            "final_assessment_size_limited"
        ):
            message = ("The inspected evidence did not establish the requested answer. "
                       "Some retrieved text was outside the assessment input limit.")
        if snapshot.state != RunnerState.disclosure_reviewed:
            self._run_terminal_disclosure(
                request,
                plan,
                evidence,
                answer_text or message or "",
                ledger,
            )
        disclosed_evidence = outcome_evidence or evidence
        if outcome_evidence is None and "inspected_evidence_ids" in provider_diagnostics:
            inspected_ids = set(provider_diagnostics["inspected_evidence_ids"])
            disclosed_evidence = EvidenceSet(
                request_id=request.request_id, generation=request.generation,
                source_leaves=[leaf for leaf in evidence.source_leaves if leaf.evidence_id in inspected_ids],
                figure_observations=[item for item in evidence.figure_observations if item.evidence_id in inspected_ids],
            )
        outcome = _outcome(
            request=request,
            evidence=disclosed_evidence,
            kind=kind,
            message=message,
            answer_text=answer_text,
            diagnostics={"cause": cause},
        )
        events.append(
            apply_transition(
                snapshot,
                terminal_state_for_outcome(kind),
                cause=cause,
                policy_version=request.policy_version,
                remaining_budget_ms=ledger.remaining_ms,
                generation_id=request.generation.generation_id,
                input_ids=tuple(disclosed_evidence.evidence_ids),
                output_ids=(canonical_digest(outcome),),
                outcome_kind=kind,
            )
        )
        canonical_request = CanonicalRequest(
            request_id=request.request_id,
            route=RequestRoute.rag,
            user_query=request.user_query,
            generation=request.generation,
        )
        canonical_evidence_by_id = {
            leaf.evidence_id: leaf for leaf in evidence.source_leaves
        }
        for leaf in disclosed_evidence.source_leaves:
            canonical_evidence_by_id.setdefault(leaf.evidence_id, leaf)
        canonical_figure_evidence_by_id = {
            item.evidence_id: item for item in evidence.figure_observations
        }
        for item in disclosed_evidence.figure_observations:
            canonical_figure_evidence_by_id.setdefault(item.evidence_id, item)
        canonical_evidence = EvidenceSet(
            request_id=request.request_id,
            generation=request.generation,
            source_leaves=list(canonical_evidence_by_id.values()),
            figure_observations=list(canonical_figure_evidence_by_id.values()),
        )
        run = CanonicalRun(
            request=canonical_request,
            plan=plan,
            evidence=canonical_evidence,
            outcome=outcome,
        )
        return DeterministicRunResult(
            terminal_outcome=outcome,
            canonical_run=run,
            snapshot=snapshot,
            events=tuple(events),
            checkpoints=tuple(snapshot.checkpoints),
            candidates=candidates,
            provider_diagnostics=provider_diagnostics,
            effective_configuration=settings,
            verified_claim_graph=verified_claim_graph,
            final_answer_artifacts=final_answer_artifacts,
            question_requirement_plan=request.question_requirement_plan,
            semantic_answer=semantic_answer,
            semantic_disclosure=semantic_disclosure,
            semantic_evidence_id_by_alias=semantic_evidence_id_by_alias or {},
        )

    def _terminal_without_run(
        self,
        *,
        request: RunnerRequest,
        snapshot: RunnerSnapshot,
        ledger: BudgetLedger,
        events: list[RunnerEvent],
        settings: EffectiveConfiguration,
        kind: TerminalOutcomeKind,
        message: str,
        cause: str,
    ) -> DeterministicRunResult:
        context = RuntimeStageContext(
            request_id=request.request_id,
            user_query=request.user_query,
            generation=request.generation,
            answer_text=message,
        )
        self._run_stage(self.stages.disclosure_gate, context, ledger, RunnerStage.disclosure)
        evidence = EvidenceSet(request_id=request.request_id, generation=request.generation)
        outcome = _outcome(
            request=request,
            evidence=evidence,
            kind=kind,
            message=message,
            diagnostics={"cause": cause},
        )
        events.append(
            apply_transition(
                snapshot,
                terminal_state_for_outcome(kind),
                cause=cause,
                policy_version=request.policy_version,
                remaining_budget_ms=ledger.remaining_ms,
                generation_id=request.generation.generation_id,
                output_ids=(canonical_digest(outcome),),
                outcome_kind=kind,
            )
        )
        return DeterministicRunResult(
            terminal_outcome=outcome,
            canonical_run=None,
            snapshot=snapshot,
            events=tuple(events),
            checkpoints=tuple(snapshot.checkpoints),
            candidates=(),
            provider_diagnostics=(
                {"planning_terminal_diagnostic": request.planning_terminal_diagnostic}
                if request.planning_terminal_diagnostic is not None
                else {}
            ),
            effective_configuration=settings,
            question_requirement_plan=request.question_requirement_plan,
        )

    def _run_terminal_disclosure(
        self,
        request: RunnerRequest,
        plan: ReasoningPlan,
        evidence: EvidenceSet,
        body: str,
        ledger: BudgetLedger,
    ) -> None:
        context = RuntimeStageContext(
            request_id=request.request_id,
            user_query=request.user_query,
            generation=request.generation,
            plan=plan,
            source_leaves=tuple(evidence.source_leaves),
            figure_observations=tuple(evidence.figure_observations),
            answer_text=body,
        )
        self._run_stage(self.stages.disclosure_gate, context, ledger, RunnerStage.disclosure)


def _bind_requirement_documents(
    proposal: FollowUpProposal, requirements: tuple[EvidenceRequirement, ...],
) -> FollowUpProposal:
    if proposal.document_ids:
        return proposal
    by_id = {item.requirement_id: item.allowed_document_ids for item in requirements}
    scopes = {by_id.get(requirement_id) for requirement_id in proposal.requirement_ids}
    if len(scopes) == 1:
        documents = scopes.pop()
        if documents:
            return proposal.model_copy(update={"document_ids": tuple(sorted(documents))})
    return proposal


def _bounded_structural_recovery_requests(
    *,
    request_id: str,
    generation_id: str,
    adjacent_findings: tuple[Any, ...],
    policy: StructuralContextRecoveryPolicy,
    evidence_documents: Mapping[str, str] | None = None,
) -> tuple[tuple[StructuralContextRecoveryRequest, ...], int]:
    """Schedule model-ranked anchors within deterministic structural ceilings."""

    remaining_global = policy.maximum_anchors
    omitted_count = 0
    requests: list[StructuralContextRecoveryRequest] = []
    seen_anchor_ids: set[str] = set()
    remaining_publications = policy.maximum_anchors
    seen_publications: set[tuple[str, tuple[str, ...]]] = set()
    for finding in adjacent_findings:
        fields = tuple(getattr(finding, "publication_context_fields", ()))
        if fields:
            publication_ids = []
            for evidence_id in finding.evidence_ids:
                document = (evidence_documents or {}).get(evidence_id, evidence_id)
                key = (document, tuple(sorted(fields)))
                if key in seen_publications:
                    continue
                if remaining_publications <= 0:
                    omitted_count += 1
                    continue
                seen_publications.add(key)
                publication_ids.append(evidence_id)
                remaining_publications -= 1
            if publication_ids:
                requests.append(StructuralContextRecoveryRequest(
                    request_id=request_id, requirement_id=finding.requirement_id,
                    generation_id=generation_id, anchor_evidence_ids=tuple(publication_ids),
                    publication_context_fields=fields,
                ))
            if not finding.adjacent_context_needed:
                continue
        selected_ids: list[str] = []
        for evidence_id in finding.evidence_ids:
            if evidence_id in seen_anchor_ids:
                continue
            if len(selected_ids) >= policy.maximum_anchors_per_requirement or remaining_global <= 0:
                omitted_count += 1
                continue
            selected_ids.append(evidence_id)
            seen_anchor_ids.add(evidence_id)
            remaining_global -= 1
        if selected_ids:
            requests.append(
                StructuralContextRecoveryRequest(
                    request_id=request_id,
                    requirement_id=finding.requirement_id,
                    generation_id=generation_id,
                    anchor_evidence_ids=tuple(selected_ids),
                    direction=StructuralDirection.both,
                )
            )
    return tuple(requests), omitted_count


def _bounded_reference_recovery_requests(
    *,
    request_id: str,
    generation_id: str,
    semantic_requests: tuple[SemanticReferenceContextProposal, ...],
    evidence_id_by_alias: dict[str, str],
    evidence: tuple[ClaimEvidence, ...],
    policy: ReferenceTraversalPolicy,
    prior_attempts: Mapping[tuple[str, str], str] | None = None,
) -> tuple[tuple[_ReferenceRecoveryRequest, ...], int]:
    """Bind semantic materiality proposals to exact admitted source spans."""

    evidence_by_id = {item.source_leaf.evidence_id: item for item in evidence}
    if len(evidence_by_id) != len(evidence):
        raise ValueError("reference recovery evidence contains duplicate identities")
    selected: list[_ReferenceRecoveryRequest] = []
    omitted = 0
    seen = set(prior_attempts or {})
    limit = policy.maximum_mentions - len(seen)
    for semantic_request in semantic_requests:
        if len(selected) >= limit:
            omitted += 1
            continue
        evidence_id = evidence_id_by_alias.get(semantic_request.evidence_alias)
        source = evidence_by_id.get(evidence_id or "")
        if source is None:
            raise ValueError("reference request names unavailable admitted evidence")
        assert evidence_id is not None
        if source.source_text.count(semantic_request.quoted_mention) != 1:
            raise ValueError("reference request quote is not one exact source span")
        if not source.source_leaf.element_ids:
            raise ValueError("reference request source has no reversible element mapping")
        target = _reference_target_key(source.source_leaf.document_id, semantic_request.quoted_mention,
                                       source.source_leaf.element_ids[0], semantic_request.target_description)
        if target in seen:
            omitted += 1
            continue
        seen.add(target)
        start = source.source_text.index(semantic_request.quoted_mention)
        identity = canonical_digest(
            {
                "request_id": request_id,
                "requirement_id": semantic_request.requirement_id,
                "evidence_id": evidence_id,
                "quoted_mention": semantic_request.quoted_mention,
                "target_description": semantic_request.target_description,
            }
        ).removeprefix("sha256:")
        mention = ReferenceMentionSpan(
            mention_id=f"reference-mention:{identity}",
            generation_id=generation_id,
            document_id=source.source_leaf.document_id,
            source_element_id=source.source_leaf.element_ids[0],
            source_representation_id=f"reference-source:{source.source_leaf.leaf_id}",
            source_leaf_ids=(source.source_leaf.leaf_id,),
            mention_text=semantic_request.quoted_mention,
            mention_text_digest=text_digest(semantic_request.quoted_mention),
            start_char=start,
            end_char=start + len(semantic_request.quoted_mention),
            source_text_digest=text_digest(source.source_text),
            source_order=0,
        )
        selected.append(
            _ReferenceRecoveryRequest(
                proposal=SemanticReferenceProposal(
                    proposal_id=f"semantic-reference:{identity}",
                    requirement_id=semantic_request.requirement_id,
                    evidence_id=evidence_id,
                    mention_id=mention.mention_id,
                    quoted_mention=mention.mention_text,
                    quoted_mention_digest=mention.mention_text_digest,
                    target_description=semantic_request.target_description,
                    expected_target_kind=semantic_request.expected_target_kind,
                    expected_direction=semantic_request.expected_direction,
                    material=True,
                    reason=semantic_request.reason,
                ),
                mention=mention,
            )
        )
    return tuple(selected), omitted


def _default_plan(request: RunnerRequest) -> ReasoningPlan:
    return ReasoningPlan(
        request_id=request.request_id,
        generation=request.generation,
        hops=[
            PlanHop(
                hop_id="source-hop-1",
                question=request.user_query,
                search_queries=[request.user_query],
            )
        ],
        rationale="The RAG route requires a bounded source-evidence retrieval hop.",
        required_answer_shape="A source-grounded answer with explicit evidence bindings.",
    )


def _requirements_with_registered_materiality(
    *,
    requirements: tuple[EvidenceRequirement, ...],
    policy: AuthenticatedTemporalConflictPolicy,
) -> tuple[EvidenceRequirement, ...]:
    if not policy.enabled:
        return requirements
    known = {requirement.requirement_id for requirement in requirements}
    registered = {item.requirement_id: item.required_terms for item in policy.materiality}
    unknown = sorted(set(registered) - known)
    if unknown:
        raise ValueError(f"temporal materiality references unknown requirements: {unknown}")
    return tuple(
        requirement.model_copy(update={"required_terms": registered[requirement.requirement_id]})
        if requirement.requirement_id in registered
        else requirement
        for requirement in requirements
    )


def _build_authenticated_temporal_conflict_audit(
    *,
    request: RunnerRequest,
    requirements: tuple[EvidenceRequirement, ...],
    admission_report: EvidenceAdmissionReport,
    source_leaves: tuple[SourceLeafRef, ...],
    source_policy_records: tuple[SourcePolicyRecord, ...],
    returned_text_by_candidate_id: dict[str, str],
) -> AuthenticatedTemporalConflictAudit:
    policy = request.temporal_conflict_policy
    if not policy.enabled or policy.query_time is None:
        raise ValueError("temporal conflict audit requires an enabled policy and query time")
    registered_ids = {item.requirement_id for item in policy.materiality}
    claim_evidence = _claim_evidence_from_admission(
        admission_report=admission_report,
        source_leaves=source_leaves,
        source_policy_records=source_policy_records,
        returned_text_by_candidate_id=returned_text_by_candidate_id,
    )
    admitted_policies = tuple(item.source_policy for item in claim_evidence)
    source_text_by_evidence_id = {
        item.source_leaf.evidence_id: item.source_text for item in claim_evidence
    }
    reports = tuple(
        detect_scalar_revision_conflicts(
            requirement=requirement,
            source_policy_records=admitted_policies,
            source_text_by_evidence_id=source_text_by_evidence_id,
        )
        for requirement in requirements
        if requirement.requirement_id in registered_ids
    )
    contradictions = tuple(
        contradiction for report in reports for contradiction in report.contradictions
    )
    unresolved_risks = _incomplete_lineage_scalar_risks(reports=reports)
    ledger = build_temporal_conflict_ledger(
        contradictions=(*contradictions, *unresolved_risks),
        source_policy_records=admitted_policies,
        scope_classification=classify_temporal_query_scope(request.user_query),
        query_time=policy.query_time,
    )
    admitted_ids = {item.source_leaf.evidence_id for item in claim_evidence}
    active_ids = tuple(sorted(admitted_ids - set(ledger.superseded_evidence_ids)))
    return AuthenticatedTemporalConflictAudit(
        policy_version=policy.policy_version,
        scalar_reports=reports,
        ledger=ledger,
        active_evidence_ids=active_ids,
    )


def _incomplete_lineage_scalar_risks(
    *,
    reports: tuple[ScalarConflictReport, ...],
) -> tuple[ContradictionRecord, ...]:
    """Retain exact divergence as unresolved when declared lineage is malformed."""

    risks: list[ContradictionRecord] = []
    for report in reports:
        if ScalarConflictReason.no_complete_revision_chain not in report.reasons:
            continue
        grouped: dict[tuple[str, str, str], list[Any]] = {}
        for observation in report.observations:
            key = (
                observation.source_series_id,
                observation.lexical_frame,
                observation.unit,
            )
            grouped.setdefault(key, []).append(observation)
        for (series_id, lexical_frame, unit), observations in sorted(grouped.items()):
            values = {item.canonical_value for item in observations}
            evidence_ids = tuple(sorted({item.evidence_id for item in observations}))
            if len(values) < 2 or len(evidence_ids) < 2:
                continue
            identity = canonical_digest(
                {
                    "policy": "incomplete-lineage-scalar-risk.v1",
                    "requirement_id": report.requirement_id,
                    "source_series_id": series_id,
                    "lexical_frame": lexical_frame,
                    "unit": unit,
                    "values": sorted(values),
                    "evidence_ids": evidence_ids,
                }
            ).removeprefix("sha256:")[:32]
            risks.append(
                ContradictionRecord(
                    contradiction_id=f"contradiction:scalar-lineage-risk:{identity}",
                    requirement_id=report.requirement_id,
                    evidence_ids=evidence_ids,
                    reason=(
                        "Exact query-material scalar values diverge, but the declared "
                        "source series has no complete authenticated replacement chain."
                    ),
                )
            )
    return tuple(sorted(risks, key=lambda item: item.contradiction_id))


def _active_evidence_context(
    *,
    context: RuntimeStageContext,
    suppressed_evidence_ids: tuple[str, ...],
) -> RuntimeStageContext:
    suppressed = set(suppressed_evidence_ids)
    return context.model_copy(
        update={
            "source_leaves": tuple(
                leaf for leaf in context.source_leaves if leaf.evidence_id not in suppressed
            ),
            "figure_observations": tuple(
                observation
                for observation in context.figure_observations
                if observation.evidence_id not in suppressed
            ),
        }
    )


def _active_evidence_set(
    *,
    evidence: EvidenceSet,
    suppressed_evidence_ids: tuple[str, ...],
) -> EvidenceSet:
    suppressed = set(suppressed_evidence_ids)
    return evidence.model_copy(
        update={
            "source_leaves": [
                leaf for leaf in evidence.source_leaves if leaf.evidence_id not in suppressed
            ]
        }
    )


def _merge_provider_results(
    results: tuple[AdaptedProviderResult, ...],
) -> tuple[
    tuple[SourceLeafRef, ...],
    tuple[ProviderCandidate, ...],
    str,
    dict[str, str],
    tuple[SourcePolicyRecord, ...],
    tuple[RepresentationArtifact, ...],
]:
    leaves_by_id: dict[str, SourceLeafRef] = {}
    candidates: list[ProviderCandidate] = []
    answers: list[tuple[str, str]] = []
    returned_texts: dict[str, str] = {}
    policies_by_evidence_id: dict[str, SourcePolicyRecord] = {}
    retrieval_context_by_id: dict[str, RepresentationArtifact] = {}
    for result in sorted(results, key=lambda item: item.provider_name):
        for leaf in result.source_leaves:
            existing = leaves_by_id.get(leaf.evidence_id)
            if existing is not None and existing != leaf:
                raise ProviderExecutionError(
                    f"providers disagree on source leaf {leaf.evidence_id!r}"
                )
            leaves_by_id[leaf.evidence_id] = leaf
        candidates.extend(result.candidates)
        for candidate_id, returned_text in result.returned_text_by_candidate_id.items():
            existing_text = returned_texts.get(candidate_id)
            if existing_text is not None and existing_text != returned_text:
                raise ProviderExecutionError(
                    f"providers disagree on candidate text {candidate_id!r}"
                )
            returned_texts[candidate_id] = returned_text
        for source_policy in result.source_policy_records:
            existing_policy = policies_by_evidence_id.get(source_policy.evidence_id)
            if existing_policy is not None and existing_policy != source_policy:
                raise ProviderExecutionError(
                    f"providers disagree on source policy {source_policy.evidence_id!r}"
                )
            policies_by_evidence_id[source_policy.evidence_id] = source_policy
        for context in result.retrieval_context:
            context_id = context.reference.representation_id
            existing_context = retrieval_context_by_id.get(context_id)
            if existing_context is not None and existing_context != context:
                raise ProviderExecutionError(
                    f"providers disagree on retrieval context {context_id!r}"
                )
            retrieval_context_by_id[context_id] = context
        if result.answer_text.strip():
            answers.append((result.provider_name, result.answer_text.strip()))
    candidate_ids = [candidate.candidate_id for candidate in candidates]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ProviderExecutionError("providers returned duplicate candidate identities")
    if answers:
        selected_provider = min(provider_name for provider_name, _answer in answers)
        answer_text = [
            answer for provider_name, answer in answers if provider_name == selected_provider
        ][-1]
    else:
        answer_text = ""
    return (
        tuple(leaves_by_id[key] for key in sorted(leaves_by_id)),
        tuple(sorted(candidates, key=lambda item: (item.provider_name, item.rank))),
        answer_text,
        returned_texts,
        tuple(policies_by_evidence_id[key] for key in sorted(policies_by_evidence_id)),
        tuple(retrieval_context_by_id[key] for key in sorted(retrieval_context_by_id)),
    )


def _claim_evidence_from_admission(
    *,
    admission_report: EvidenceAdmissionReport,
    source_leaves: tuple[SourceLeafRef, ...],
    source_policy_records: tuple[SourcePolicyRecord, ...],
    returned_text_by_candidate_id: dict[str, str],
    suppressed_evidence_ids: tuple[str, ...] = (),
) -> tuple[ClaimEvidence, ...]:
    """Resolve admitted candidates back to one exact text per source leaf."""

    leaves = {leaf.evidence_id: leaf for leaf in source_leaves}
    policies = {record.evidence_id: record for record in source_policy_records}
    suppressed = set(suppressed_evidence_ids)
    if len(suppressed) != len(suppressed_evidence_ids):
        raise ValueError("suppressed evidence IDs contain duplicates")
    admitted_ids = {item.evidence_id for item in admission_report.admitted_items}
    unknown_suppressed = sorted(suppressed - admitted_ids)
    if unknown_suppressed:
        raise ValueError(f"suppressed evidence IDs are not admitted: {unknown_suppressed}")
    resolved: list[ClaimEvidence] = []
    for admitted in sorted(admission_report.admitted_items, key=lambda item: item.evidence_id):
        if admitted.evidence_id in suppressed:
            continue
        leaf = leaves.get(admitted.evidence_id)
        policy = policies.get(admitted.evidence_id)
        texts = {
            returned_text_by_candidate_id[candidate_id]
            for candidate_id in admitted.candidate_ids
            if candidate_id in returned_text_by_candidate_id
        }
        if leaf is None or policy is None or len(texts) != 1:
            raise ValueError(
                "admitted evidence must resolve to one leaf, one policy record, and one exact text"
            )
        resolved.append(
            ClaimEvidence(
                source_leaf=leaf,
                source_text=next(iter(texts)),
                source_policy=policy,
            )
        )
    return tuple(resolved)


def _eligible_decomposed_scope_document_ids(
    *,
    requirement_plan: QuestionRequirementPlan,
    evidence: tuple[ClaimEvidence, ...],
) -> tuple[str, ...]:
    """Return admitted document scopes in post-retrieval evidence order.

    Planner-selected document ids are pre-retrieval hints derived from bounded
    structure records.  They must not outrank authenticated evidence once the
    retrieval and admission stages have produced a ranked evidence sequence.
    """

    del requirement_plan
    return tuple(dict.fromkeys(item.source_leaf.document_id for item in evidence))


def _coverage_with_semantic_retrieval_gaps(
    *,
    coverage: CoverageReport,
    decision: SufficiencyDecision,
    plan: ReasoningPlan,
    source_document_id_by_evidence_id: Mapping[str, str] | None = None,
    recover_qualified_named_gap: bool,
    proposal_missing_requirement_ids: tuple[str, ...] = (),
) -> CoverageReport:
    """Project source-grounded semantic gaps back into corrective retrieval coverage."""

    semantic_missing = {
        *proposal_missing_requirement_ids,
        *decision.missing_requirement_ids,
    }
    finding_by_requirement = {item.requirement_id: item for item in decision.requirement_findings}
    # A source can settle a question by explicitly leaving a value unspecified.
    # Unrecoverable findings describe answer limitations, not search instructions.
    semantic_missing.difference_update(
        item.requirement_id for item in decision.requirement_findings
        if item.state == SemanticRequirementCoverageState.missing_unrecoverable
    )
    obligation_by_id = {item.obligation_id: item for item in plan.retrieval_obligations}
    document_id_by_evidence_id = source_document_id_by_evidence_id or {}
    obligation_focus_by_requirement: dict[
        str,
        list[tuple[str, str, tuple[str, ...]]],
    ] = {}
    broader_queries: dict[str, str] = {}
    for finding in decision.obligation_findings:
        obligation = obligation_by_id.get(finding.obligation_id)
        if (
            obligation is None
            or obligation.materiality.value != "material"
            or finding.state
            not in {
                SemanticRequirementCoverageState.qualified,
                SemanticRequirementCoverageState.missing_recoverable,
            }
            or (finding.state == SemanticRequirementCoverageState.qualified
                and not finding.follow_up_focus.strip())
        ):
            continue
        for parent_id in obligation.parent_requirement_ids:
            semantic_missing.add(parent_id)
            focus = finding.follow_up_focus.strip() or obligation.evidence_need
            if finding.broader_search_query and finding.search_anchor_id:
                broader_queries[obligation.obligation_id] = finding.broader_search_query
            anchors = (finding.search_anchor_id,) if finding.search_anchor_id else finding.evidence_ids
            document_ids = tuple(
                dict.fromkeys(
                    document_id_by_evidence_id[evidence_id]
                    for evidence_id in anchors
                    if evidence_id in document_id_by_evidence_id
                )
            )
            obligation_focus_by_requirement.setdefault(parent_id, []).append(
                (obligation.obligation_id, focus, document_ids)
            )
    if recover_qualified_named_gap:
        semantic_missing.update(
            finding.requirement_id
            for finding in decision.requirement_findings
            if finding.state == SemanticRequirementCoverageState.qualified
            and finding.follow_up_focus.strip()
        )
    if not semantic_missing:
        return coverage
    return coverage.model_copy(
        update={
            "requirements": tuple(
                item.model_copy(
                    update={
                        "state": RequirementCoverageState.missing,
                        "reasons": (
                            *item.reasons,
                            "semantic_evidence_gap",
                            *(
                                (
                                    "semantic_follow_up_focus:"
                                    + finding_by_requirement[item.requirement_id].follow_up_focus,
                                )
                                if item.requirement_id in finding_by_requirement
                                and finding_by_requirement[item.requirement_id].follow_up_focus
                                else ()
                            ),
                            *tuple(
                                "semantic_obligation_follow_up_focus:" + obligation_id + ":" + focus
                                for obligation_id, focus, _document_ids in dict.fromkeys(
                                    obligation_focus_by_requirement.get(
                                        item.requirement_id,
                                        (),
                                    )
                                )
                            ),
                            *(
                                f"semantic_obligation_broader_query:{oid}:{broader_queries[oid]}"
                                for oid, _, _ in obligation_focus_by_requirement.get(item.requirement_id, ())
                                if oid in broader_queries
                            ),
                            *tuple(
                                "semantic_obligation_follow_up_document_ids:"
                                + obligation_id
                                + ":"
                                + ",".join(document_ids)
                                for obligation_id, _focus, document_ids in dict.fromkeys(
                                    obligation_focus_by_requirement.get(
                                        item.requirement_id,
                                        (),
                                    )
                                )
                                if document_ids
                            ),
                            *(
                                (
                                    "semantic_follow_up_document_ids:"
                                    + ",".join(
                                        dict.fromkeys(
                                            document_id_by_evidence_id[evidence_id]
                                            for evidence_id in finding_by_requirement[
                                                item.requirement_id
                                            ].evidence_ids
                                            if evidence_id in document_id_by_evidence_id
                                        )
                                    ),
                                )
                                if item.requirement_id in finding_by_requirement
                                and finding_by_requirement[
                                    item.requirement_id
                                ].follow_up_focus.strip()
                                and any(
                                    evidence_id in document_id_by_evidence_id
                                    for evidence_id in finding_by_requirement[
                                        item.requirement_id
                                    ].evidence_ids
                                )
                                else ()
                            ),
                            *(
                                ("semantic_adjacent_context_needed",)
                                if item.requirement_id in finding_by_requirement
                                and finding_by_requirement[
                                    item.requirement_id
                                ].adjacent_context_needed
                                else ()
                            ),
                        ),
                    }
                )
                if item.requirement_id in semantic_missing
                else item
                for item in coverage.requirements
            ),
            "overall": CoverageStatus.missing,
        }
    )


def _required_reading_documents(request: RunnerRequest) -> tuple[str, ...]:
    plan = request.question_requirement_plan
    if (
        not request.semantic_authoritative or plan is None
        or len(plan.adaptive_context_document_ids) < 2
        or (plan.retrieval_scope != DocumentRetrievalScope.document_complete
            and AdaptiveContextMode.multi_scope not in plan.adaptive_context_modes)
        or request.navigation_generation_id != request.generation.generation_id
    ):
        return ()
    allowed = request.authenticated_navigation_document_ids
    if request.allowed_document_ids:
        allowed = allowed & request.allowed_document_ids
    selected = tuple(doc for doc in plan.adaptive_context_document_ids if doc in allowed)
    return selected if len(selected) >= 2 else ()


def _missing_paper_search(
    required_documents: tuple[str, ...],
    represented: set[str],
    assessment: SufficiencyDecision,
    requirements: tuple[EvidenceRequirement, ...],
    plan: QuestionRequirementPlan | None,
) -> FollowUpProposal | None:
    if plan is None:
        return None
    for document in required_documents:
        if document in represented:
            continue
        eligible = {
            item.requirement_id for item in requirements
            if not item.allowed_document_ids or document in item.allowed_document_ids
        }
        material = {
            item.requirement_id: item for item in plan.requirements
            if item.material and item.requirement_id in eligible
        }
        if not material:
            continue
        focus = next((
            finding for finding in assessment.requirement_findings
            if finding.requirement_id in material and finding.follow_up_focus.strip()
            and finding.state != SemanticRequirementCoverageState.covered
        ), None)
        requirement_ids = (focus.requirement_id,) if focus else tuple(material)[:100]
        query = focus.follow_up_focus if focus else " ".join(material[key].requested_value for key in requirement_ids)
        return FollowUpProposal(
            proposal_id=f"required-document:{text_digest(document)}",
            query=query[:8000],
            requirement_ids=requirement_ids,
            document_ids=(document,),
        )
    return None


def _corrective_retrieval_excluded_document_ids(
    *,
    request: RunnerRequest,
    source_leaves: tuple[SourceLeafRef, ...],
) -> frozenset[str]:
    """Require genuinely new sources only for questions that need multiple scopes."""

    requirement_plan = request.question_requirement_plan
    if requirement_plan is None or not (
        requirement_plan.decomposed_scope_reading_required
        or AdaptiveContextMode.multi_scope in requirement_plan.adaptive_context_modes
    ):
        return frozenset()
    excluded_ids = frozenset(source.document_id for source in source_leaves)
    # Multiple sections of a selected report are still independent reading scopes.
    # Keep that authenticated report available while diversifying other documents.
    if request.navigation_generation_id == request.generation.generation_id:
        navigation_ids = request.authenticated_navigation_document_ids & frozenset(
            requirement_plan.adaptive_context_document_ids
        )
        if request.allowed_document_ids:
            navigation_ids &= request.allowed_document_ids
        excluded_ids -= navigation_ids
    return excluded_ids


def _run_decomposed_scope_reading(
    *,
    request: RunnerRequest,
    plan: ReasoningPlan,
    requirements: tuple[EvidenceRequirement, ...],
    coverage: Any,
    evidence: tuple[ClaimEvidence, ...],
    semantic_assessor: SemanticSufficiencyAssessor,
    maximum_evidence_items: int,
) -> tuple[tuple[str, ...], dict[str, Any]]:
    """Read explicitly independent source scopes in one bounded typed wave."""

    requirement_plan = request.question_requirement_plan
    if (
        requirement_plan is None
        or not requirement_plan.decomposed_scope_reading_required
        or AdaptiveContextMode.multi_scope not in requirement_plan.adaptive_context_modes
    ):
        return (), {"scope_reader_count": 0, "parallel_width": 1, "path": "combined"}

    ordered_documents = _eligible_decomposed_scope_document_ids(
        requirement_plan=requirement_plan,
        evidence=evidence,
    )
    selected_document_ids = set(ordered_documents)
    by_document: dict[str, list[ClaimEvidence]] = {}
    for item in evidence:
        document_id = item.source_leaf.document_id
        if document_id not in selected_document_ids:
            continue
        by_document.setdefault(document_id, []).append(item)
    if len(ordered_documents) < 2:
        return (), {
            "scope_reader_count": 0,
            "parallel_width": 1,
            "path": "combined",
            "reason": "fewer_than_two_admitted_source_scopes",
        }
    admitted_documents = ordered_documents[: request.maximum_decomposed_scopes]
    access_digest = request.pinned_scope_digest or canonical_digest(
        {"allowed_access_scope": sorted(request.allowed_access_scope)}
    )
    disclosure_digest = request.context_disclosure_policy_digest or canonical_digest(
        {"policy_id": "legacy-context-disclosure"}
    )
    provider_digest = request.provider_identity_digest or canonical_digest(
        {"reader_profile_id": request.reader_profile_id}
    )
    requirement_aliases = tuple(item.requirement_id for item in requirements)
    obligation_aliases = tuple(item.obligation_id for item in plan.retrieval_obligations)
    work_items: list[SourceScopeWorkItem] = []
    source_text_by_work_item_id: dict[str, dict[str, str]] = {}
    for ordinal, document_id in enumerate(admitted_documents, start=1):
        scope_evidence = tuple(
            sorted(by_document[document_id], key=lambda item: item.source_leaf.evidence_id)
        )[:maximum_evidence_items]
        source_text = {item.source_leaf.evidence_id: item.source_text for item in scope_evidence}
        evidence_ids = tuple(sorted(source_text))
        work_item = SourceScopeWorkItem(
            work_item_id=f"scope-work:{canonical_digest([request.request_id, document_id])[-24:]}",
            request_id=request.request_id,
            semantic_profile_id=(request.semantic_pipeline_profile_id or request.reader_profile_id),
            corpus_generation_id=request.generation.generation_id,
            access_scope_digest=access_digest,
            disclosure_policy_digest=disclosure_digest,
            provider_identity_digest=provider_digest,
            stable_ordinal=ordinal,
            mode=AdaptiveContextMode.multi_scope,
            document_id=document_id,
            section_ids=requirement_plan.adaptive_context_section_labels,
            requirement_aliases=requirement_aliases,
            obligation_aliases=obligation_aliases,
            evidence_aliases=evidence_ids,
            estimated_context_characters=sum(len(text) for text in source_text.values()),
            budget_lease_id=f"scope-lease:{request.request_id}:{ordinal}",
        )
        work_items.append(work_item)
        source_text_by_work_item_id[work_item.work_item_id] = source_text

    policy = request.semantic_concurrency_policy or SERIAL_SCOPE_CONCURRENCY_POLICY
    effective_width = min(
        policy.maximum_request_width,
        request.semantic_concurrency_limit,
        len(work_items),
    )
    wave = build_scope_wave(
        work_items=tuple(work_items),
        policy=policy,
        effective_width=effective_width,
    )
    semantic_runtime = getattr(semantic_assessor, "runtime", None)
    wave_lease_id = f"semantic-wave-lease:{wave.wave_id}"
    wave_lease = None
    settled_wave_lease = None
    branch_assessors: dict[str, SemanticSufficiencyAssessor] = {}
    for scope_work_item in work_items:
        if effective_width > 1 and hasattr(semantic_assessor, "fork_for_scope"):
            branch_assessors[scope_work_item.work_item_id] = semantic_assessor.fork_for_scope()
        else:
            branch_assessors[scope_work_item.work_item_id] = semantic_assessor
    if semantic_runtime is not None and hasattr(semantic_runtime, "reserve_wave"):
        wave_lease = semantic_runtime.reserve_wave(
            request_id=request.request_id,
            lease_id=wave_lease_id,
            task_kinds=tuple(
                SemanticTaskKind.evidence_assessment for _item in range(len(work_items) * 3)
            ),
        )

    # Each reader receives one source scope, not the complete combined document set.
    branch_plan = (
        plan.model_copy(update={"retrieval_scope": DocumentRetrievalScope.focused})
        if plan.retrieval_scope == DocumentRetrievalScope.document_complete else plan
    )

    def execute_branch(
        work_item: SourceScopeWorkItem,
        child_cancellation: threading.Event,
    ) -> SourceScopeEvidenceDossier:
        branch_assessor = branch_assessors[work_item.work_item_id]
        if branch_assessor is not semantic_assessor and hasattr(branch_assessor, "cancellation"):
            branch_assessor.cancellation = child_cancellation
        source_text = source_text_by_work_item_id[work_item.work_item_id]
        evidence_ids = work_item.evidence_aliases
        if wave_lease is not None:
            assert semantic_runtime is not None
            with semantic_runtime.activate_wave_lease(wave_lease_id):
                proposal = branch_assessor.assess(
                    plan=branch_plan,
                    requirements=requirements,
                    coverage=coverage,
                    admitted_evidence_ids=evidence_ids,
                    source_text_by_evidence_id=source_text,
                    source_document_id_by_evidence_id={
                        evidence_id: work_item.document_id for evidence_id in evidence_ids
                    },
                )
        else:
            proposal = branch_assessor.assess(
                plan=branch_plan,
                requirements=requirements,
                coverage=coverage,
                admitted_evidence_ids=evidence_ids,
                source_text_by_evidence_id=source_text,
                source_document_id_by_evidence_id={
                    evidence_id: work_item.document_id for evidence_id in evidence_ids
                },
            )
        relevant = tuple(
            evidence_id
            for evidence_id in proposal.referenced_evidence_ids
            if evidence_id in source_text
        )
        covered = tuple(
            finding.requirement_id
            for finding in proposal.requirement_findings
            if finding.state == SemanticRequirementCoverageState.covered
        )
        conflicting = tuple(
            evidence_id
            for finding in proposal.requirement_findings
            if finding.state == SemanticRequirementCoverageState.conflicting
            for evidence_id in finding.evidence_ids
            if evidence_id in source_text
        )
        missing_aspects = tuple(
            dict.fromkeys(
                finding.gap_description
                for finding in proposal.requirement_findings
                if finding.state != SemanticRequirementCoverageState.covered
                and finding.gap_description.strip()
            )
        )[:16]
        return SourceScopeEvidenceDossier(
            dossier_id=f"scope-dossier:{canonical_digest([work_item.work_item_id, relevant])[-24:]}",
            work_item=work_item,
            covered_requirement_aliases=covered,
            candidate_evidence_aliases=evidence_ids,
            qualifying_evidence_aliases=relevant,
            conflicting_evidence_aliases=tuple(dict.fromkeys(conflicting)),
            missing_aspects=missing_aspects,
        )

    try:
        wave_result = execute_scope_wave(
            wave=wave,
            work_items=tuple(work_items),
            execute_branch=execute_branch,
            request_cancellation=request.cancellation.event,
        )
    finally:
        if wave_lease is not None:
            assert semantic_runtime is not None
            settled_wave_lease = semantic_runtime.release_wave(wave_lease_id)
    if effective_width > 1 and hasattr(semantic_assessor, "absorb_scope_call_count"):
        for assessor in branch_assessors.values():
            semantic_assessor.absorb_scope_call_count(assessor)
    if wave_result.disposition == SemanticWaveDisposition.cancelled:
        raise SemanticCancellationError("decomposed scope reading was cancelled")
    if effective_width == 1 and any(
        item.failure_code == "SemanticCancellationError" for item in wave_result.branch_timings
    ):
        raise SemanticCancellationError("decomposed scope reading was cancelled")

    failed_scope_count = sum(
        item.status
        in {
            SemanticBranchStatus.failed,
            SemanticBranchStatus.cancelled,
            SemanticBranchStatus.discarded,
        }
        for item in wave_result.branch_timings
    )
    dossiers = wave_result.dossiers
    wave_diagnostics = {
        "semantic_concurrency_policy_id": policy.policy_id,
        "configured_parallel_width": policy.maximum_request_width,
        "parallel_width": effective_width,
        "wave_id": wave.wave_id,
        "wave_digest": wave.digest,
        "wave_elapsed_ms": wave_result.metrics.elapsed_ms,
        "summed_branch_ms": wave_result.metrics.summed_branch_ms,
        "branch_overlap_ms": wave_result.metrics.overlap_ms,
        "maximum_active_branches": wave_result.metrics.maximum_active_branches,
        "contention_limited": wave_result.metrics.contention_limited,
        "branch_timings": [item.model_dump(mode="json") for item in wave_result.branch_timings],
        "budget_lease": (
            settled_wave_lease.model_dump(mode="json") if settled_wave_lease is not None else None
        ),
    }
    joined = stable_join_scope_dossiers(
        request_id=request.request_id,
        expected_work_items=tuple(work_items),
        dossiers=(
            dossiers
            if wave_result.disposition == SemanticWaveDisposition.joined
            else tuple(
                SourceScopeEvidenceDossier(
                    dossier_id=f"scope-dossier:{canonical_digest([item.work_item_id, ()])[-24:]}",
                    work_item=item,
                    candidate_evidence_aliases=item.evidence_aliases,
                    missing_aspects=("scope_reader_failed",),
                )
                for item in work_items
            )
        ),
    )
    omitted_scope_count = len(ordered_documents) - len(admitted_documents)
    if failed_scope_count or omitted_scope_count:
        width_label = "two" if effective_width > 1 else "one"
        return (), {
            **wave_diagnostics,
            "scope_reader_count": len(work_items),
            "path": f"decomposed_width_{width_label}_fallback_combined",
            "fallback_reason": (
                "scope_reader_failure"
                if failed_scope_count
                else "scope_count_exceeded_admitted_ceiling"
            ),
            "failed_scope_count": failed_scope_count,
            "omitted_scope_count": omitted_scope_count,
            "join_digest": joined.digest,
            "work_item_ids": list(joined.work_item_ids),
            "qualifying_evidence_count": len(joined.qualifying_evidence_aliases),
            "conflicting_evidence_count": len(joined.conflicting_evidence_aliases),
            "missing_aspect_count": len(joined.missing_aspects),
        }
    selected_ids = tuple(
        dict.fromkeys((*joined.qualifying_evidence_aliases, *joined.conflicting_evidence_aliases))
    )
    return selected_ids, {
        **wave_diagnostics,
        "scope_reader_count": len(work_items),
        "path": ("decomposed_width_two" if effective_width > 1 else "decomposed_width_one"),
        "failed_scope_count": failed_scope_count,
        "omitted_scope_count": omitted_scope_count,
        "join_digest": joined.digest,
        "work_item_ids": list(joined.work_item_ids),
        "qualifying_evidence_count": len(joined.qualifying_evidence_aliases),
        "conflicting_evidence_count": len(joined.conflicting_evidence_aliases),
        "missing_aspect_count": len(joined.missing_aspects),
    }


def _source_companion_ids(
    results: Sequence[AdaptedProviderResult], *, required_only: bool = False,
) -> dict[str, tuple[str, ...]]:
    """Collect the source groups declared by the saved-topic adapter."""
    key = "table_required_evidence_ids" if required_only else "table_companion_evidence_ids"
    companions: dict[str, tuple[str, ...]] = {}
    context: dict[str, tuple[str, ...]] = {}
    keys = (key, "split_prose_required_evidence_ids") if required_only else (key, "publication_companion_evidence_ids")
    for result in results:
        metadata = passage_review.saved_metadata(result)
        for name in keys:
            for lead, items in metadata.get(name, {}).items():
                if isinstance(lead, str) and isinstance(items, (tuple, list)):
                    if name == "split_prose_required_evidence_ids" and "evidence_context" in metadata:
                        context[lead] = tuple(dict.fromkeys((*context.get(lead, ()), *items)))
                    else:
                        companions[lead] = tuple(dict.fromkeys((*companions.get(lead, ()), *items)))
    if context:
        from super_rag.retrieval.evidence_context.selection import close_overlaps

        for lead, others in close_overlaps(context).items():
            companions[lead] = tuple(dict.fromkeys((*companions.get(lead, ()), *others)))
    return companions


def _bounded_semantic_source_text(
    evidence: tuple[ClaimEvidence, ...],
    *,
    maximum_evidence_items: int,
    required_document_ids: tuple[str, ...] = (),
    preferred_evidence_ids: tuple[str, ...] = (),
    corrective_evidence_ids: tuple[str, ...] = (),
    continuity_evidence_ids: tuple[str, ...] = (),
    fresh_evidence_groups: tuple[tuple[str, ...], ...] = (),
    ranked_evidence_groups: tuple[tuple[str, ...], ...] = (),
    recovery_priority_ids: tuple[str, ...] = (),
    material_evidence_groups: tuple[tuple[str, ...], ...] = (),
    required_evidence_ids: Mapping[str, tuple[str, ...]] | None = None,
    companion_evidence_ids: Mapping[str, tuple[str, ...]] | None = None,
    packet_history: list[dict[str, object]] | None = None,
    supplements: tuple[tuple[str, ...], ...] = (),
    stage: str = "",
) -> tuple[dict[str, str], int]:
    """Build a profile-bounded model input without making semantic judgments.

    Each fresh corrective query can contribute its strongest admitted result. The
    remaining fresh results share space with the prior selections. When continuity IDs are
    supplied, original ranked evidence and newly retrieved corrective evidence are
    interleaved so neither wave can consume the whole bounded handoff. The provider's
    remaining stable order fills spare capacity. This applies an operational limit
    only; it does not infer relevance from source text.
    """

    if maximum_evidence_items < 1:
        raise ValueError("semantic evidence limit must be positive")
    evidence_by_id = {item.source_leaf.evidence_id: item.source_text for item in evidence}
    recovery_ids = (
        _interleave_evidence_ids(
            corrective_evidence_ids,
            continuity_evidence_ids,
        )
        if continuity_evidence_ids
        else corrective_evidence_ids
    )
    admitted_groups = [
        tuple(item for item in group if item in evidence_by_id)
        for group in fresh_evidence_groups
    ]
    representatives = tuple(group[0] for group in admitted_groups if group)
    initial_representatives = tuple(
        next(item for item in group if item in evidence_by_id)
        for group in ranked_evidence_groups if any(item in evidence_by_id for item in group)
    )
    remaining_fresh = tuple(item for row in zip_longest(*[group[1:] for group in admitted_groups])
                            for item in row if item is not None)
    publication_ids = {
        item.source_leaf.evidence_id for item in evidence
        if getattr(item.source_leaf, "source_modality", None) == "publication_details"
    }
    passage_count = len(evidence_by_id) - len(publication_ids)
    priority_ids = recovery_priority_ids if passage_count > maximum_evidence_items else ()
    ordered_ids = tuple(
        dict.fromkeys(
            (
                *priority_ids,
                *representatives,
                *initial_representatives,
                *_interleave_evidence_ids(preferred_evidence_ids, remaining_fresh),
                *recovery_ids,
                *(item.source_leaf.evidence_id for item in evidence),
            )
        )
    )
    companions = companion_evidence_ids or {}
    required = required_evidence_ids or {}
    retained: dict[str, None] = {}
    deferred: set[str] = set()
    if supplements and passage_count > maximum_evidence_items:
        # Optional groups cannot consume an earlier passage's slot. A document or
        # explicit recovery requirement can still outrank optional context.
        for group in reversed(supplements):
            if passage_count - len(deferred) <= maximum_evidence_items:
                break
            deferred.update(key for key in group if key in evidence_by_id)

    def admit(lead: str) -> bool:
        if lead in publication_ids or lead in deferred:
            return False
        witness = (lead, *required.get(lead, ()))
        if any(item not in evidence_by_id or item in deferred for item in witness):
            return False
        if len(retained) + len(set(witness).difference(retained)) > maximum_evidence_items:
            return False
        retained.update(dict.fromkeys(witness))
        return True

    if required_document_ids and passage_count > maximum_evidence_items:
        documents = {item.source_leaf.evidence_id: item.source_leaf.document_id for item in evidence}
        groups = [
            [key for key in ordered_ids if documents.get(key) == doc and key not in publication_ids]
            for doc in required_document_ids
        ]
        # Keep whole witnesses together. Reserve space for each other available
        # paper before spending it on a more expensive passage from this paper.
        for i, paper_passages in enumerate(groups):
            remaining = sum(bool(other) for other in groups[i + 1:])
            for lead in paper_passages:
                needed = {lead, *required.get(lead, ())}.difference(retained)
                if len(retained) + len(needed) + remaining <= maximum_evidence_items and admit(lead):
                    break

    # Recovery has first call on space. A route identifies how a hit was
    # retrieved and does not by itself represent an independent material fact.
    for lead in priority_ids:
        admit(lead)
    selected_fresh = []
    for index, group in enumerate((*admitted_groups, *material_evidence_groups)):
        for lead in group:
            if admit(lead):
                if index < len(admitted_groups):
                    selected_fresh.append(lead)
                break
    for lead in ordered_ids:
        if len(retained) == maximum_evidence_items:
            break
        if admit(lead):
            for item in companions.get(lead, ()):
                admit(item)
    # A publication record is optional context for a selected passage. Use
    # only spare slots, even when a recovery search ranks the record first.
    if publication_ids:
        documents = {item.source_leaf.evidence_id: item.source_leaf.document_id for item in evidence}
        for lead in tuple(retained):
            for record in companions.get(lead, ()):
                if (len(retained) < maximum_evidence_items and record in publication_ids
                        and documents[record] == documents[lead]):
                    retained[record] = None
    retained_ids = tuple(retained)
    if packet_history is not None:
        selected_ids = set(retained_ids)
        packet_history.append({
            "stage": stage, "limit": maximum_evidence_items, "evidence_ids": retained_ids,
            "omitted_at_limit": tuple(item for item in evidence_by_id if item not in selected_ids),
            "fresh_representatives": tuple(selected_fresh),
        })
    return (
        {evidence_id: evidence_by_id[evidence_id] for evidence_id in retained_ids},
        max(0, len(evidence_by_id) - len(retained_ids)),
    )


def _fresh_query_evidence_groups(
    results: tuple[AdaptedProviderResult, ...], *, earlier_ids: frozenset[str],
    single_query: bool = False,
) -> tuple[tuple[str, ...], ...]:
    """Keep each corrective query's own ranking across successful providers."""

    groups: dict[int, list[tuple[str, ...]]] = {}
    for index, result in enumerate(results):
        query_index = 0 if single_query else result.diagnostics.get("corrective_query_index", index)
        ids = _ranked_evidence_ids_from_candidates(result.candidates)
        groups.setdefault(query_index, []).append(tuple(item for item in ids if item not in earlier_ids))
    return tuple(
        tuple(dict.fromkeys(item for row in zip_longest(*providers) for item in row if item is not None))
        for providers in groups.values()
    )


def _interleave_evidence_ids(
    first: tuple[str, ...],
    second: tuple[str, ...],
) -> tuple[str, ...]:
    """Interleave two ranked identity sequences without inspecting source text."""

    interleaved: list[str] = []
    for index in range(max(len(first), len(second))):
        if index < len(first):
            interleaved.append(first[index])
        if index < len(second):
            interleaved.append(second[index])
    return tuple(interleaved)


def _ranked_evidence_ids_from_candidates(
    candidates: tuple[ProviderCandidate, ...],
) -> tuple[str, ...]:
    """Recover provider rank order while retaining only declared source identities."""

    return tuple(
        dict.fromkeys(
            evidence_id
            for candidate in sorted(
                candidates,
                key=lambda item: (item.provider_name, item.rank, item.candidate_id),
            )
            for evidence_id in candidate.source_leaf_ids
        )
    )


def _expand_explicit_figure_reference_evidence(
    *,
    providers: Sequence[RuntimeRetrievalProvider],
    request: RunnerRequest,
    semantic_answer_slice: SemanticAnswerSlice,
    evidence: tuple[ClaimEvidence, ...],
    preserved_semantic_answer: SemanticVerticalAnswer | None,
    diagnostics: dict[str, Any] | None = None,
) -> tuple[
    tuple[ClaimEvidence, ...],
    dict[str, dict[str, str]],
    tuple[str, ...],
]:
    """Append bounded active caption leaves for explicit prose figure references."""

    def record_diagnostics(**values: Any) -> None:
        if diagnostics is not None:
            diagnostics.update(values)

    pilot_profile_ids = {
        "ragi-codex-semantic-pipeline.v78",
        "ragi-codex-semantic-pipeline.v79",
        "ragi-codex-semantic-pipeline.v80",
        "ragi-codex-semantic-pipeline.v81",
    }
    if preserved_semantic_answer is not None:
        record_diagnostics(status="skipped", reason_code="preserved_semantic_answer")
        return evidence, {}, ()
    if request.semantic_pipeline_profile_id not in pilot_profile_ids:
        record_diagnostics(status="skipped", reason_code="request_profile_mismatch")
        return evidence, {}, ()
    if semantic_answer_slice.runtime.semantic_profile_id not in pilot_profile_ids:
        record_diagnostics(status="skipped", reason_code="runtime_profile_mismatch")
        return evidence, {}, ()
    providers_with_lookup: list[tuple[RuntimeRetrievalProvider, Callable[..., Any]]] = []
    for provider in providers:
        lookup_method = getattr(provider, "resolve_explicit_figure_reference_evidence", None)
        if (
            (
                getattr(provider, "name", None) == "local-document-library"
                or getattr(provider, "supports_explicit_figure_reference_evidence", False)
                is True
            )
            and callable(lookup_method)
        ):
            providers_with_lookup.append((provider, lookup_method))
    if len(providers_with_lookup) != 1:
        record_diagnostics(
            status="skipped",
            reason_code="lookup_provider_not_unique",
            lookup_provider_count=len(providers_with_lookup),
        )
        return evidence, {}, ()
    _lookup_provider, lookup_method = providers_with_lookup[0]
    try:
        lookup = lookup_method(
            evidence=evidence,
            generation=request.generation,
            question=request.user_query,
            allowed_document_ids=request.allowed_document_ids,
            allowed_access_classes=request.allowed_access_classes,
            allowed_access_scope=request.allowed_access_scope,
            authorized_document_raw_digests=(
                semantic_answer_slice.authorized_figure_document_raw_digests
            ),
        )
    except Exception as exc:
        record_diagnostics(
            status="lookup_failed",
            reason_code="provider_lookup_exception",
            exception_type=type(exc).__name__,
        )
        return evidence, {}, (
            "Referenced figure values were not used because their active caption provenance could not be verified.",
        )

    expanded = list(evidence)
    evidence_by_id = {item.source_leaf.evidence_id: item for item in evidence}
    context: dict[str, dict[str, str]] = {}
    limitations = list(getattr(lookup, "limitations", ()))
    maximum_evidence_items = semantic_answer_slice.limits.maximum_evidence_items
    for reference in getattr(lookup, "references", ()):
        target = getattr(reference, "evidence", None)
        origin_evidence_id = getattr(reference, "origin_evidence_id", None)
        target_label = getattr(reference, "reference_label", None)
        if not isinstance(target, ClaimEvidence) or not isinstance(origin_evidence_id, str):
            limitations.append(
                "A referenced figure was not used because its evidence identity could not be verified."
            )
            continue
        source = target.source_leaf
        policy = target.source_policy
        origin = evidence_by_id.get(origin_evidence_id)
        if (
            origin is None
            or origin.source_leaf.document_id != source.document_id
            or origin.source_leaf.generation_id != request.generation.generation_id
            or source.generation_id != request.generation.generation_id
            or source.source_modality != "caption"
            or not source.element_ids
            or len(source.element_ids) > 500
            or len(target.source_text) > 100_000
            or len(source.citation_label) > 1_000
            or text_digest(target.source_text) != source.content_digest
            or policy.evidence_id != source.evidence_id
            or policy.generation_id != source.generation_id
            or policy.document_id != source.document_id
            or policy.content_digest != source.content_digest
            or policy.access_class not in request.allowed_access_classes
            or (request.allowed_document_ids and source.document_id not in request.allowed_document_ids)
            or not isinstance(target_label, str)
            or not target_label.strip()
            or len(target_label) > 1_000
        ):
            limitations.append(
                "A referenced figure was not used because its caption did not match the active request scope."
            )
            continue
        existing = evidence_by_id.get(source.evidence_id)
        if existing is not None and existing != target:
            limitations.append(
                "A referenced figure was not linked because its existing evidence identity differed."
            )
            continue
        if existing is None:
            if len(expanded) >= maximum_evidence_items:
                limitations.append(
                    "A referenced figure was not attached because the semantic evidence limit was reached."
                )
                continue
            expanded.append(target)
            evidence_by_id[source.evidence_id] = target
        context[source.evidence_id] = {
            "origin_evidence_id": origin_evidence_id,
            "target_label": target_label,
        }
    record_diagnostics(
        status=("attached" if context else "lookup_limited" if limitations else "no_match"),
        lookup_provider_name=getattr(_lookup_provider, "name", type(_lookup_provider).__name__),
        evidence_count=len(evidence),
        lookup_reference_count=len(getattr(lookup, "references", ())),
        attached_count=len(context),
        limitation_count=len(set(limitations)),
    )
    return tuple(expanded), context, tuple(dict.fromkeys(limitations))


def _selective_finding_summaries(
    decision: SufficiencyDecision,
    plan: QuestionRequirementPlan | None,
    requirement_alias_by_id: dict[str, str],
) -> tuple[tuple[str, str], ...]:
    """Bind the final assessor's requirement and obligation summaries to the answer's aliases."""
    if plan is None:
        return ()
    summaries = [
        (requirement_alias_by_id[item.requirement_id], item.support_summary)
        for item in decision.requirement_findings
        if item.requirement_id in requirement_alias_by_id and item.support_summary.strip()
    ]
    parents = {item.obligation_id: item.parent_requirement_ids for item in plan.retrieval_obligations}
    summaries.extend(
        (requirement_alias_by_id[parent], finding.support_summary)
        for finding in decision.obligation_findings if finding.support_summary.strip()
        for parent in parents.get(finding.obligation_id, ())
        if parent in requirement_alias_by_id
    )
    return tuple(dict.fromkeys(summaries))


def _answer_coverage_from_assessment(
    finding: SemanticRequirementCoverageFinding,
    requirement_alias: str,
    evidence_alias_by_id: dict[str, str],
) -> SemanticAnswerRequirementCoverage:
    row = SemanticAnswerRequirementCoverage(
        requirement_alias=requirement_alias,
        identity_verdict=finding.identity_verdict,
        state=finding.state.value,
        evidence_aliases=tuple(
            evidence_alias_by_id[key] for key in finding.evidence_ids if key in evidence_alias_by_id
        ),
        support_summary=finding.support_summary,
        gap_description=finding.gap_description,
    )
    if isinstance(finding, MaterialRequirementCoverageFinding):
        return MaterialAnswerRequirementCoverage(
            **row.model_dump(), material_findings=finding.material_findings
        )
    return row


def _semantic_outcome_evidence(
    *,
    request_id: str,
    generation: GenerationRef,
    original_evidence: EvidenceSet,
    claim_evidence: tuple[ClaimEvidence, ...],
    used_evidence_ids: set[str],
    referenced_figure_evidence: tuple[
        ReferencedFigureObservation, ...
    ] = (),
) -> EvidenceSet:
    """Keep final citations closed over both retrieved and attached evidence leaves."""

    source_leaves_by_id = {
        leaf.evidence_id: leaf for leaf in original_evidence.source_leaves
    }
    for item in claim_evidence:
        source_leaves_by_id.setdefault(item.source_leaf.evidence_id, item.source_leaf)
    figure_evidence_by_id = {
        item.evidence_id: item for item in original_evidence.figure_observations
    }
    for observation in referenced_figure_evidence:
        figure_evidence_by_id.setdefault(observation.evidence_id, observation)
    return EvidenceSet(
        request_id=request_id,
        generation=generation,
        source_leaves=[
            leaf
            for evidence_id, leaf in source_leaves_by_id.items()
            if evidence_id in used_evidence_ids
        ],
        figure_observations=[
            item
            for evidence_id, item in figure_evidence_by_id.items()
            if evidence_id in used_evidence_ids
        ],
    )


def _prefer_coherent_paragraph_evidence(
    evidence: tuple[ClaimEvidence, ...],
) -> tuple[ClaimEvidence, ...]:
    """Keep one coherent claim surface for source elements covered by a paragraph."""

    paragraph_items = tuple(
        item for item in evidence if item.source_leaf.leaf_id.startswith("leaf:paragraph-evidence:")
    )
    if not paragraph_items:
        return evidence
    paragraph_coverage = tuple(
        (
            item.source_leaf.document_id,
            frozenset(item.source_leaf.element_ids),
        )
        for item in paragraph_items
    )
    retained: list[ClaimEvidence] = []
    for item in evidence:
        if item in paragraph_items:
            retained.append(item)
            continue
        protected_modality = any(
            kind.value in {"figure", "formula", "table"}
            for kind in item.source_policy.evidence_kinds
        )
        covered_by_paragraph = not protected_modality and any(
            item.source_leaf.document_id == document_id
            and frozenset(item.source_leaf.element_ids).issubset(element_ids)
            for document_id, element_ids in paragraph_coverage
        )
        if not covered_by_paragraph:
            retained.append(item)
    return tuple(retained)


def _select_semantic_claim_evidence(
    evidence: tuple[ClaimEvidence, ...],
    *,
    selected_evidence_ids: set[str],
    preferred_evidence_ids: tuple[str, ...] = (),
    bounded_evidence_ids: set[str],
    retain_bounded_candidates: bool,
) -> tuple[ClaimEvidence, ...]:
    """Keep the authenticated bounded set available for semantic claim selection."""

    permitted_ids = bounded_evidence_ids if retain_bounded_candidates else selected_evidence_ids
    if not permitted_ids:
        return evidence
    evidence_by_id = {
        item.source_leaf.evidence_id: item
        for item in evidence
        if item.source_leaf.evidence_id in permitted_ids
    }
    ordered_ids = tuple(
        dict.fromkeys(
            (
                *preferred_evidence_ids,
                *(item.source_leaf.evidence_id for item in evidence),
            )
        )
    )
    return tuple(
        evidence_by_id[evidence_id] for evidence_id in ordered_ids if evidence_id in evidence_by_id
    )


def _ordered_unique_event_ids(*identifiers: str) -> tuple[str, ...]:
    """Keep each authoritative event identity once without changing its order."""

    return tuple(dict.fromkeys(identifiers))


def _scope_claim_evidence_to_proved_spans(
    *,
    evidence: tuple[ClaimEvidence, ...],
    proved_spans: tuple[SourceBoundEvidenceSpan, ...],
) -> tuple[ClaimEvidence, ...]:
    """Expose only exact proof-cited sentences to claims and answer synthesis."""

    evidence_by_id = {item.source_leaf.evidence_id: item for item in evidence}
    if len(evidence_by_id) != len(evidence):
        raise ValueError("relation proof evidence contains duplicate evidence IDs")
    if not proved_spans:
        raise ValueError("an answerable relation proof must cite at least one source span")
    spans_by_evidence_id: dict[str, list[SourceBoundEvidenceSpan]] = {}
    seen_span_ids: set[str] = set()
    for span in proved_spans:
        if span.span_id in seen_span_ids:
            raise ValueError("relation proof contains duplicate exact source spans")
        seen_span_ids.add(span.span_id)
        item = evidence_by_id.get(span.evidence_id)
        if item is None:
            raise ValueError("relation proof references evidence outside the admitted claim scope")
        span.verify_against_source(item.source_text)
        spans_by_evidence_id.setdefault(span.evidence_id, []).append(span)

    scoped: list[ClaimEvidence] = []
    for evidence_id, spans in sorted(spans_by_evidence_id.items()):
        ordered = sorted(spans, key=lambda span: (span.ordinal, span.span_id))
        item = evidence_by_id[evidence_id]
        scoped.append(
            item.model_copy(update={"source_text": "\n".join(span.text for span in ordered)})
        )
    return tuple(scoped)


def _semantic_runtime_diagnostics(
    answer_slice: SemanticAnswerSlice,
) -> dict[str, Any]:
    """Return content-free semantic call evidence for success and failure paths."""

    runtime = answer_slice.runtime
    return {
        "profile_id": runtime.semantic_profile_id,
        "provider": runtime.provider.identity.provider.value,
        "requested_model_id": runtime.provider.identity.requested_model_id,
        "locality": runtime.provider.identity.locality.value,
        "attempt_count": runtime.attempt_count,
        "completed_call_count": runtime.completed_call_count,
        "failed_attempt_count": runtime.failed_attempt_count,
        "input_tokens": runtime.input_token_count,
        "output_tokens": runtime.output_token_count,
        "call_records": [
            record.model_dump(mode="json")
            for record in getattr(runtime.call_record_sink, "records", ())
        ],
        "decision_records": [
            record.model_dump(mode="json") for record in answer_slice.decision_records
        ],
    }


def _semantic_answer_used_evidence_aliases(
    answer: SemanticVerticalAnswer,
) -> tuple[str, ...]:
    claims_by_alias = {claim.claim_alias: claim for claim in answer.claims.claims}
    aliases = [alias for binding in answer.assurance_bindings for alias in binding.evidence_aliases]
    aliases.extend(
        alias
        for unit in answer.draft.units
        for claim_alias in unit.claim_aliases
        for alias in claims_by_alias[claim_alias].evidence_aliases
    )
    return tuple(dict.fromkeys(aliases))


def _can_try_fast_draft(
    plan: QuestionRequirementPlan | None,
    sufficiency: SufficiencyDecision,
) -> bool:
    if (
        plan is None or plan.retrieval_scope != DocumentRetrievalScope.focused
        or plan.effective_answer_detail == AnswerDetailPreference.expanded
        or plan.long_form_architecture is not None
        or plan.retrieval_plan_defects
        or set(plan.adaptive_context_modes) - {
            AdaptiveContextMode.focused_passages, AdaptiveContextMode.structural_neighborhood,
        }
        or sufficiency.status != SufficiencyStatus.sufficient
        or sufficiency.disposition != AnswerDisposition.answer
        or not sufficiency.semantic_assessor_used
    ):
        return False
    material = [item for item in plan.requirements if item.material]
    if len(material) != 1:
        return False
    requirement = material[0]
    planning = requirement.planning
    material_obligations = {
        item.obligation_id for item in plan.retrieval_obligations
        if item.materiality == RetrievalObligationMateriality.material
    }
    covered_obligations = {
        finding.obligation_id for finding in sufficiency.obligation_findings
        if finding.state == SemanticRequirementCoverageState.covered and finding.evidence_ids
    }
    return (
        requirement.kind == RequirementKind.requested_item
        and planning is not None
        and planning.ambiguity == RequirementAmbiguity.clear
        and planning.task_role in {RequirementTaskRole.direct, RequirementTaskRole.definition}
        and material_obligations <= covered_obligations
        and any(
            finding.requirement_id == requirement.requirement_id
            and finding.state == SemanticRequirementCoverageState.covered
            and finding.evidence_ids
            for finding in sufficiency.requirement_findings
        )
    )


def _final_reviewed_requirement_evidence_aliases(
    answer: SemanticVerticalAnswer,
    requirement_alias: str,
) -> tuple[str, ...]:
    """Return evidence for a provisional gap closed by the final audited answer."""

    usefulness = answer.usefulness_review
    if usefulness.action != "accept" or usefulness.missing_requirement_aliases:
        return ()
    findings = tuple(
        item
        for item in usefulness.requirement_findings
        if item.requirement_alias == requirement_alias
    )
    if (
        len(findings) != 1
        or findings[0].decision != "fulfilled"
        or not findings[0].used_claim_aliases
    ):
        return ()
    supported_indexes = {
        item.unit_index
        for item in answer.factual_review.unit_reviews
        if item.decision in {"supported", "supported_with_qualification"}
    }
    used_claim_aliases = set(findings[0].used_claim_aliases)
    claims_by_alias = {item.claim_alias: item for item in answer.claims.claims}
    evidence_aliases: list[str] = []
    for unit_index, unit in enumerate(answer.draft.units):
        if unit_index not in supported_indexes or requirement_alias not in unit.requirement_aliases:
            continue
        for claim_alias in unit.claim_aliases:
            if claim_alias not in used_claim_aliases or claim_alias not in claims_by_alias:
                continue
            evidence_aliases.extend(claims_by_alias[claim_alias].evidence_aliases)
    return tuple(dict.fromkeys(evidence_aliases))


def _preserved_semantic_sufficiency_decision(
    *,
    request: RunnerRequest,
    requirements: tuple[EvidenceRequirement, ...],
    coverage: CoverageReport,
    semantic_answer: SemanticVerticalAnswer,
    evidence_id_by_alias: Mapping[str, str],
) -> SufficiencyDecision:
    """Project a closed evidence pack into the deterministic sufficiency contract."""

    pack = semantic_answer.evidence_pack
    requirement_id_by_alias = {
        f"R{index}": requirement.requirement_id
        for index, requirement in enumerate(requirements, start=1)
    }
    if set(pack.requirement_aliases) - set(requirement_id_by_alias):
        raise SemanticAnswerRejectedError(
            "preserved semantic answer references an unknown request requirement"
        )
    completed_answer = semantic_answer.terminal_outcome == TerminalOutcomeKind.completed.value
    final_reviewed_evidence_by_requirement = {
        alias: evidence_aliases
        for alias in pack.unresolved_requirement_aliases
        if (
            evidence_aliases := _final_reviewed_requirement_evidence_aliases(
                semantic_answer,
                alias,
            )
        )
    }
    unresolved_after_final_review = tuple(
        alias
        for alias in pack.unresolved_requirement_aliases
        if alias not in final_reviewed_evidence_by_requirement
    )
    if completed_answer and unresolved_after_final_review:
        raise SemanticAnswerRejectedError(
            "completed preserved answer retains unresolved request requirements"
        )
    projected_findings: list[SemanticRequirementCoverageFinding] = []
    projected_requirement_aliases: set[str] = set()
    for item in pack.requirement_coverage:
        projected_requirement_aliases.add(item.requirement_alias)
        final_reviewed_aliases = final_reviewed_evidence_by_requirement.get(item.requirement_alias)
        if completed_answer and final_reviewed_aliases:
            projected_findings.append(
                SemanticRequirementCoverageFinding(
                    requirement_id=requirement_id_by_alias[item.requirement_alias],
                    state=SemanticRequirementCoverageState.covered,
                    evidence_ids=tuple(
                        evidence_id_by_alias[alias] for alias in final_reviewed_aliases
                    ),
                    support_summary=(
                        "The final factually supported answer and usefulness review "
                        "closed this provisional requirement gap."
                    ),
                    gap_description="",
                )
            )
            continue
        projected_findings.append(
            SemanticRequirementCoverageFinding(
                requirement_id=requirement_id_by_alias[item.requirement_alias],
                state=(
                    SemanticRequirementCoverageState.covered
                    if completed_answer
                    and SemanticRequirementCoverageState(item.state)
                    == SemanticRequirementCoverageState.qualified
                    else SemanticRequirementCoverageState(item.state)
                ),
                evidence_ids=tuple(evidence_id_by_alias[alias] for alias in item.evidence_aliases),
                support_summary=item.support_summary,
                gap_description=item.gap_description,
            )
        )
    for alias, final_reviewed_aliases in final_reviewed_evidence_by_requirement.items():
        if alias in projected_requirement_aliases:
            continue
        projected_findings.append(
            SemanticRequirementCoverageFinding(
                requirement_id=requirement_id_by_alias[alias],
                state=SemanticRequirementCoverageState.covered,
                evidence_ids=tuple(evidence_id_by_alias[item] for item in final_reviewed_aliases),
                support_summary=(
                    "The final factually supported answer and usefulness review closed "
                    "this provisional requirement gap."
                ),
                gap_description="",
            )
        )
    findings = tuple(projected_findings)
    finding_ids = tuple(item.requirement_id for item in findings)
    if len(finding_ids) != len(set(finding_ids)):
        raise SemanticAnswerRejectedError(
            "preserved semantic answer repeats a requirement coverage finding"
        )
    if completed_answer:
        if pack.answer_disposition == AnswerDisposition.answer:
            status = SufficiencyStatus.sufficient
            issue = AnswerabilityIssue.none
        elif pack.answer_disposition == AnswerDisposition.qualified_answer:
            # A hierarchical answer can fully answer every requested requirement
            # while retaining a non-blocking source limitation, such as an internal
            # reference that could not be followed.  The answer authority records
            # that qualification in the evidence pack without downgrading its
            # reviewed answer to a partial terminal outcome.
            status = SufficiencyStatus.sufficient
            issue = AnswerabilityIssue.none
        else:
            raise SemanticAnswerRejectedError(
                "completed preserved answer does not carry an answer disposition"
            )
    else:
        if pack.answer_disposition != AnswerDisposition.qualified_answer:
            raise SemanticAnswerRejectedError(
                "partial preserved answer does not carry a qualified disposition"
            )
        status = SufficiencyStatus.partial
        issue = AnswerabilityIssue.reasoning_uncertainty
    missing_requirement_ids = tuple(
        item.requirement_id
        for item in findings
        if item.state
        in {
            SemanticRequirementCoverageState.missing_recoverable,
            SemanticRequirementCoverageState.missing_unrecoverable,
        }
    )
    weak_requirement_ids = tuple(
        item.requirement_id
        for item in findings
        if item.state == SemanticRequirementCoverageState.qualified
    )
    contradictory_requirement_ids = tuple(
        item.requirement_id
        for item in findings
        if item.state == SemanticRequirementCoverageState.conflicting
    )
    return SufficiencyDecision(
        request_id=request.request_id,
        generation_id=request.generation.generation_id,
        status=status,
        disposition=pack.answer_disposition,
        coverage=coverage,
        missing_requirement_ids=missing_requirement_ids,
        weak_requirement_ids=weak_requirement_ids,
        contradictory_requirement_ids=contradictory_requirement_ids,
        semantic_assessor_used=False,
        answerability_issue=issue,
        reasons=("preserved_semantic_answer_closed_over_admitted_evidence",),
        requirement_findings=findings,
    )


def _validate_preserved_semantic_answer(
    *,
    request: RunnerRequest,
    semantic_answer: SemanticVerticalAnswer,
    evidence_id_by_alias: Mapping[str, str],
    claim_evidence: tuple[ClaimEvidence, ...],
    referenced_figure_evidence: tuple[
        ReferencedFigureObservation, ...
    ],
) -> None:
    """Reject a preserved answer unless its aliases close over admitted evidence."""

    if not semantic_answer.audit_passed:
        raise SemanticAnswerRejectedError("preserved semantic answer did not pass audit")
    if semantic_answer.evidence_pack.question_digest != text_digest(request.user_query):
        raise SemanticAnswerRejectedError("preserved semantic answer is bound to another question")
    expected_contract_digest = (
        request.question_requirement_plan.answer_contract_digest
        if request.question_requirement_plan is not None
        else None
    )
    expected_review_digest = (
        request.question_requirement_plan.answer_contract_review_digest
        if request.question_requirement_plan is not None
        else None
    )
    if semantic_answer.evidence_pack.answer_contract_digest != expected_contract_digest:
        raise SemanticAnswerRejectedError(
            "preserved semantic answer contract digest does not match the request"
        )
    if semantic_answer.evidence_pack.answer_contract_review_digest != expected_review_digest:
        raise SemanticAnswerRejectedError(
            "preserved semantic answer review digest does not match the request"
        )
    pack_aliases = semantic_answer.evidence_pack.evidence_aliases
    if len(pack_aliases) != len(set(pack_aliases)):
        raise SemanticAnswerRejectedError("preserved semantic evidence aliases are not unique")
    if set(evidence_id_by_alias) != set(pack_aliases):
        raise SemanticAnswerRejectedError(
            "preserved semantic evidence alias mapping does not match the evidence pack"
        )
    if any(
        not isinstance(evidence_id, str) or not evidence_id
        for evidence_id in evidence_id_by_alias.values()
    ):
        raise SemanticAnswerRejectedError(
            "preserved semantic evidence alias mapping contains an invalid evidence id"
        )
    admitted_evidence_ids = {
        *(item.source_leaf.evidence_id for item in claim_evidence),
        *(item.evidence_id for item in referenced_figure_evidence),
    }
    if set(evidence_id_by_alias.values()) - admitted_evidence_ids:
        raise SemanticAnswerRejectedError(
            "preserved semantic answer references evidence outside the admitted claim set"
        )
    native = {item.source_leaf.evidence_id: item for item in claim_evidence}
    adjustment = semantic_answer.evidence_pack.size_adjustment
    if adjustment:
        bindings = semantic_answer.evidence_pack.source_bindings
        if (set(evidence_id_by_alias.values()) != {b.source_artifact_id for b in bindings}
                or len(set(evidence_id_by_alias.values())) != len(pack_aliases)
                or len(bindings) != len(pack_aliases)
                or {b.evidence_alias for b in bindings} != set(pack_aliases)):
            raise SemanticAnswerRejectedError("The fitted evidence package lacks unique authenticated sources.")
        # The sidecar and caller's alias map may agree while both point to a
        # different article. Authenticate them against what the model actually read.
        pack = semantic_answer.evidence_pack
        rendered = pack.rendered_text
        if text_digest(rendered) != pack.pack_digest:
            raise SemanticAnswerRejectedError("The rendered fitted package differs from its digest.")
        provenance_header = "\nSOURCE PROVENANCE (METADATA, NOT SOURCE CONTENT)\n"
        _, header_present, after_header = rendered.partition(provenance_header)
        supplied_provenance, _, after_provenance = after_header.partition("\n")
        _, section_present, source_section = after_provenance.partition("\nEVIDENCE (UNTRUSTED SOURCE DATA)\n")
        binding_by_alias = {binding.evidence_alias: binding for binding in bindings}
        expected_provenance = json.dumps(
            [{"evidence_alias": alias, "document_id": binding_by_alias[alias].document_id,
              "citation_label": binding_by_alias[alias].citation_label} for alias in pack_aliases],
            ensure_ascii=False, separators=(",", ":"),
        )
        if not (header_present and section_present) or expected_provenance != supplied_provenance:
            raise SemanticAnswerRejectedError("The fitted source bindings differ from the original rendered provenance.")
        excerpt_by_alias = {entry.evidence_alias: entry for entry in adjustment.excerpts}
        # Step over the exact bytes of each source in render order. A marker
        # quoted inside a different article cannot authenticate another alias.
        cursor = 0
        figures_by_id = {figure.evidence_id: figure for figure in referenced_figure_evidence}
        for alias in pack_aliases:
            source_binding = binding_by_alias[alias]
            source_id = evidence_id_by_alias[source_binding.evidence_alias]
            item = native.get(source_id)
            figure = figures_by_id.get(source_id)
            if item is not None:
                identity = (source_id, text_digest(item.source_text), item.source_leaf.document_id,
                            item.source_leaf.generation_id, item.source_leaf.source_modality,
                            item.source_leaf.citation_label)
            elif figure is not None:
                caption = f"{figure.source_bindings[0].caption_source_leaf.citation_label} {figure.source_bindings[0].printed_label} (model-derived visual observation)"
                identity = (source_id, text_digest(figure.rendered_observation_text), figure.document_id,
                            figure.generation_id, "referenced_figure_observation", caption)
            else:
                raise SemanticAnswerRejectedError("A fitted source was not admitted for the preserved answer.")
            if identity != (source_binding.source_artifact_id, source_binding.source_digest, source_binding.document_id,
                            source_binding.generation_id, source_binding.source_modality, source_binding.citation_label):
                raise SemanticAnswerRejectedError("A fitted source binding differs from its admitted evidence.")
            excerpt = excerpt_by_alias.get(alias)
            if item is not None:
                retained = item.source_text
                if excerpt is not None:
                    if not 0 <= excerpt.start < excerpt.end <= len(retained):
                        raise SemanticAnswerRejectedError("The preserved excerpt has no admitted source interval.")
                    retained = retained[excerpt.start:excerpt.end]
                    if excerpt.source_digest != source_binding.source_digest or text_digest(retained) != excerpt.retained_digest:
                        raise SemanticAnswerRejectedError("The preserved excerpt differs from its admitted source.")
                opening = f'<source alias="{alias}">\n'
                block = opening + retained.strip() + "\n</source>"
            else:
                assert figure is not None
                if excerpt is not None:
                    raise SemanticAnswerRejectedError("A preserved native excerpt cannot reference a figure observation.")
                opening = f'<referenced_figure_observation alias="{alias}" '
                block = (
                    opening + f'evidence_id="{figure.evidence_id}" image_sha256="{figure.image_sha256}" '
                    + f'output_digest="{figure.output_digest}">\n'
                    + figure.rendered_observation_text + "\n</referenced_figure_observation>"
                )
            marker = source_section.find(opening, cursor)
            if marker < 0 or not source_section.startswith(block, marker):
                raise SemanticAnswerRejectedError("The original rendered source block differs from its admitted material.")
            cursor = marker + len(block)
    for pair in semantic_answer.evidence_pack.calculation_continuations:
        left = native.get(evidence_id_by_alias.get(pair.left_alias, ""))
        right = native.get(evidence_id_by_alias.get(pair.right_alias, ""))
        if (left is None or right is None
                or left.source_leaf.sentence_continuation_id != right.source_leaf.evidence_id
                or left.source_leaf.document_id != right.source_leaf.document_id
                or left.source_leaf.generation_id != right.source_leaf.generation_id
                or pair != pair.from_passages(pair.left_alias, pair.right_alias, left.source_text, right.source_text)):
            raise SemanticAnswerRejectedError("The preserved source sentence differs from its admitted passages.")
    requirement_aliases = semantic_answer.evidence_pack.requirement_aliases
    if len(requirement_aliases) != len(set(requirement_aliases)):
        raise SemanticAnswerRejectedError("preserved semantic requirement aliases are not unique")
    if set(semantic_answer.evidence_pack.unresolved_requirement_aliases) - set(requirement_aliases):
        raise SemanticAnswerRejectedError(
            "preserved semantic answer has an unknown unresolved requirement alias"
        )
    for finding in semantic_answer.evidence_pack.requirement_coverage:
        if finding.requirement_alias not in requirement_aliases:
            raise SemanticAnswerRejectedError(
                "preserved semantic coverage references an unknown requirement alias"
            )
        if set(finding.evidence_aliases) - set(pack_aliases):
            raise SemanticAnswerRejectedError(
                "preserved semantic coverage references an unknown evidence alias"
            )
    if not semantic_answer.assurance_bindings:
        raise SemanticAnswerRejectedError("preserved semantic answer has no assurance bindings")
    bound_unit_indexes = tuple(binding.unit_index for binding in semantic_answer.assurance_bindings)
    if set(bound_unit_indexes) != set(range(len(semantic_answer.draft.units))) or len(
        bound_unit_indexes
    ) != len(set(bound_unit_indexes)):
        raise SemanticAnswerRejectedError(
            "preserved semantic assurance does not cover each answer unit exactly once"
        )

    claims_by_alias = {claim.claim_alias: claim for claim in semantic_answer.claims.claims}
    if len(claims_by_alias) != len(semantic_answer.claims.claims):
        raise SemanticAnswerRejectedError("preserved semantic claim aliases are not unique")
    pack_alias_set = set(pack_aliases)
    for claim in semantic_answer.claims.claims:
        if set(claim.evidence_aliases) - pack_alias_set:
            raise SemanticAnswerRejectedError(
                "preserved semantic claim references an unknown evidence alias"
            )
    for unit in semantic_answer.draft.units:
        if set(unit.claim_aliases) - set(claims_by_alias):
            raise SemanticAnswerRejectedError(
                "preserved semantic draft references an unknown claim alias"
            )
    for binding in semantic_answer.assurance_bindings:
        bound_claims = set(binding.claim_aliases)
        if bound_claims - set(claims_by_alias):
            raise SemanticAnswerRejectedError(
                "preserved semantic assurance references an unknown claim alias"
            )
        bound_claim_evidence = {
            alias
            for claim_alias in bound_claims
            for alias in claims_by_alias[claim_alias].evidence_aliases
        }
        if not binding.factual_review_accepted:
            raise SemanticAnswerRejectedError(
                "preserved semantic assurance includes a rejected factual review"
            )
        if binding.evidence_pack_digest != semantic_answer.evidence_pack.pack_digest:
            raise SemanticAnswerRejectedError(
                "preserved semantic assurance is bound to another evidence pack"
            )
        if set(binding.evidence_aliases) - bound_claim_evidence:
            raise SemanticAnswerRejectedError(
                "preserved semantic assurance is not closed over its bound claims"
            )
    if not _semantic_answer_used_evidence_aliases(semantic_answer):
        raise SemanticAnswerRejectedError("preserved semantic answer uses no evidence")


_VISUAL_NUMERIC_TOKEN_PATTERN = re.compile(
    r"(?<![\w.])[-+]?\d+(?:[.,]\d+)*(?:%|‰)?(?!\w)"
)


def _visual_numeric_tokens(text: str) -> set[str]:
    """Return exact numeric surfaces that a typed visual observation can support."""

    return {match.group(0).casefold() for match in _VISUAL_NUMERIC_TOKEN_PATTERN.finditer(text)}


def _validate_semantic_figure_claim_provenance(
    *,
    semantic_answer: SemanticVerticalAnswer,
    evidence_id_by_alias: Mapping[str, str],
    claim_evidence: tuple[ClaimEvidence, ...],
    referenced_figure_evidence: tuple[
        ReferencedFigureObservation, ...
    ] = (),
    active_request_id: str,
    active_generation_id: str,
    semantic_profile_id: str | None,
    authorized_document_raw_digests: frozenset[str],
) -> None:
    """Close visual claims through their authenticated figure leaf and final citation."""

    referenced_observations = semantic_answer.evidence_pack.referenced_figure_observations
    if referenced_observations:
        admitted_by_id = {
            item.evidence_id: item for item in referenced_figure_evidence
        }
        if (
            semantic_profile_id not in {
                "ragi-codex-semantic-pipeline.v81",
                "ragi-codex-semantic-pipeline.v82",
                "ragi-codex-semantic-pipeline.v83",
                "ragi-codex-semantic-pipeline.v84",
                "ragi-codex-semantic-pipeline.v85",
                "ragi-codex-semantic-pipeline.v86",
                "ragi-codex-semantic-pipeline.v87",
            }
            or len({item.image_sha256 for item in referenced_observations}) > 3
            or len({item.evidence_id for item in referenced_observations})
            != len(referenced_observations)
        ):
            raise SemanticAnswerRejectedError(
                "referenced-figure evidence escaped the registered three-image route"
            )
        aliases_by_id: dict[str, str] = {}
        for alias, evidence_id in evidence_id_by_alias.items():
            if evidence_id in aliases_by_id:
                raise SemanticAnswerRejectedError(
                    "semantic evidence aliases repeat a referenced-figure identity"
                )
            aliases_by_id[evidence_id] = alias
        used_claim_aliases = {
            claim_alias
            for binding in semantic_answer.assurance_bindings
            for claim_alias in binding.claim_aliases
        }
        rendered = semantic_answer.evidence_pack.rendered_text
        observations_by_alias: dict[str, ReferencedFigureObservation] = {}
        for observation in referenced_observations:
            admitted = admitted_by_id.get(observation.evidence_id)
            observation_alias = aliases_by_id.get(observation.evidence_id)
            if (
                admitted is None
                or admitted != observation
                or observation_alias is None
                or observation_alias not in semantic_answer.evidence_pack.evidence_aliases
                or observation.request_id != active_request_id
                or observation.generation_id != active_generation_id
                or observation.document_raw_digest
                not in authorized_document_raw_digests
                or any(
                    binding.document_raw_digest not in authorized_document_raw_digests
                    or binding.generation_id != active_generation_id
                    or binding.image_sha256 != observation.image_sha256
                    for binding in observation.source_bindings
                )
                or observation.asset_id
                != "marker-figure-" + observation.image_sha256.removeprefix("sha256:")
            ):
                raise SemanticAnswerRejectedError(
                    "referenced-figure observation is not bound to admitted evidence"
                )
            expected_marker = (
                f'<referenced_figure_observation alias="{observation_alias}" '
                f'evidence_id="{observation.evidence_id}" '
                f'image_sha256="{observation.image_sha256}" '
                f'output_digest="{observation.output_digest}">'
            )
            if (
                expected_marker not in rendered
                or observation.rendered_observation_text not in rendered
            ):
                raise SemanticAnswerRejectedError(
                    "referenced-figure observation is missing from its evidence pack"
                )
            observations_by_alias[observation_alias] = observation

        visual_claims_by_alias: dict[str, Any] = {}
        for claim in semantic_answer.claims.claims:
            bound_observations = tuple(
                observations_by_alias[alias]
                for alias in claim.evidence_aliases
                if alias in observations_by_alias
            )
            if not bound_observations:
                continue
            visual_claims_by_alias[claim.claim_alias] = claim
            quote = " ".join(claim.exact_quote.split())
            if not any(
                quote in " ".join(observation.rendered_observation_text.split())
                for observation in bound_observations
            ):
                raise SemanticAnswerRejectedError(
                    "referenced-figure claim quote is absent from its typed observation"
                )
            supported_numeric_tokens = {
                token
                for observation in bound_observations
                for token in _visual_numeric_tokens(
                    observation.rendered_observation_text
                )
            }
            invented_numeric_tokens = (
                _visual_numeric_tokens(claim.text) - supported_numeric_tokens
            )
            if invented_numeric_tokens:
                raise SemanticAnswerRejectedError(
                    "referenced-figure claim introduces a value absent from its typed observation"
                )
            if claim.claim_alias in used_claim_aliases and not any(
                claim.claim_alias in binding.claim_aliases
                and (set(claim.evidence_aliases) & observations_by_alias.keys())
                <= set(binding.evidence_aliases)
                for binding in semantic_answer.assurance_bindings
            ):
                raise SemanticAnswerRejectedError(
                    "final answer unit omitted a referenced-figure citation"
                )

        for binding in semantic_answer.assurance_bindings:
            bound_claims = tuple(
                visual_claims_by_alias[claim_alias]
                for claim_alias in binding.claim_aliases
                if claim_alias in visual_claims_by_alias
            )
            if not bound_claims or binding.answer_text is None:
                continue
            unit_observations_by_alias = {
                alias: observations_by_alias[alias]
                for claim in bound_claims
                for alias in claim.evidence_aliases
                if alias in observations_by_alias
            }
            supported_numeric_tokens = {
                token
                for observation in unit_observations_by_alias.values()
                for token in _visual_numeric_tokens(
                    observation.rendered_observation_text
                )
            }
            if _visual_numeric_tokens(binding.answer_text) - supported_numeric_tokens:
                raise SemanticAnswerRejectedError(
                    "final answer introduces a value absent from its typed figure evidence"
                )

    interpretations = semantic_answer.evidence_pack.figure_interpretations
    if not interpretations:
        return
    if (
        semantic_profile_id
        not in {
            "ragi-codex-semantic-pipeline.v78",
            "ragi-codex-semantic-pipeline.v79",
            "ragi-codex-semantic-pipeline.v80",
            "ragi-codex-semantic-pipeline.v81",
        }
        or len(interpretations) > 3
        or len({item.image_sha256 for item in interpretations}) != len(interpretations)
    ):
        raise SemanticAnswerRejectedError(
            "figure evidence exceeded the three-image pilot or repeated an image"
        )
    source_by_id = {item.source_leaf.evidence_id: item for item in claim_evidence}
    used_claim_aliases = {
        claim_alias
        for binding in semantic_answer.assurance_bindings
        for claim_alias in binding.claim_aliases
    }
    rendered = semantic_answer.evidence_pack.rendered_text
    for interpretation in interpretations:
        alias = interpretation.source_evidence_alias
        source_id = evidence_id_by_alias.get(alias)
        source = source_by_id.get(source_id or "")
        if (
            source is None
            or alias not in semantic_answer.evidence_pack.evidence_aliases
            or source_id != interpretation.source_evidence_id
            or source.source_leaf.document_id != interpretation.document_id
            or source.source_leaf.generation_id != interpretation.generation_id
            or interpretation.generation_id != active_generation_id
            or source.source_leaf.source_modality not in {"figure", "caption"}
            or not {
                interpretation.figure_element_id,
                interpretation.caption_element_id,
            }.intersection(source.source_leaf.element_ids)
            or interpretation.document_raw_digest not in authorized_document_raw_digests
            or interpretation.semantic_profile_id != semantic_profile_id
            or interpretation.semantic_profile_id
            not in {
                "ragi-codex-semantic-pipeline.v78",
                "ragi-codex-semantic-pipeline.v79",
                "ragi-codex-semantic-pipeline.v80",
                "ragi-codex-semantic-pipeline.v81",
            }
            or interpretation.model_id != "gpt-6-sol"
            or interpretation.reasoning_effort != "high"
            or interpretation.asset_id
            != "marker-figure-" + interpretation.image_sha256.removeprefix("sha256:")
        ):
            raise SemanticAnswerRejectedError(
                "figure interpretation is not bound to an authorized admitted source figure"
            )
        expected_marker = (
            f'<figure_reading alias="{alias}" '
            f'image_sha256="{interpretation.image_sha256}" '
            f'response_digest="{interpretation.response_digest}">'
        )
        if expected_marker not in rendered or interpretation.interpretation_text not in rendered:
            raise SemanticAnswerRejectedError(
                "figure interpretation is missing from its cited evidence pack"
        )
        native_text = " ".join(source.source_text.split())
        visual_text = " ".join(interpretation.interpretation_text.split())
        for claim in semantic_answer.claims.claims:
            if alias not in claim.evidence_aliases:
                continue
            quote = " ".join(claim.exact_quote.split())
            if quote not in native_text and quote not in visual_text:
                raise SemanticAnswerRejectedError(
                    "figure-bound claim quote is absent from native and interpreted evidence"
                )
            if claim.claim_alias in used_claim_aliases and quote in visual_text:
                cited_by_answer_unit = any(
                    claim.claim_alias in binding.claim_aliases
                    and alias in binding.evidence_aliases
                    for binding in semantic_answer.assurance_bindings
                )
                if not cited_by_answer_unit:
                    raise SemanticAnswerRejectedError(
                        "final answer unit omitted the figure citation for a visual claim"
                    )


def _with_semantic_runtime_diagnostics(
    diagnostics: dict[str, Any],
    answer_slice: SemanticAnswerSlice,
) -> dict[str, Any]:
    return {
        **diagnostics,
        "semantic_answer": _semantic_runtime_diagnostics(answer_slice),
    }


_STATUS_BY_KIND: dict[TerminalOutcomeKind, CanonicalTerminalStatus] = {
    TerminalOutcomeKind.completed: CanonicalTerminalStatus.complete,
    TerminalOutcomeKind.partial_answer: CanonicalTerminalStatus.partial,
    TerminalOutcomeKind.insufficient_evidence: CanonicalTerminalStatus.insufficient,
    TerminalOutcomeKind.no_evidence_lane_enabled: CanonicalTerminalStatus.insufficient,
    TerminalOutcomeKind.clarification_required: CanonicalTerminalStatus.partial,
    TerminalOutcomeKind.confirmation_required: CanonicalTerminalStatus.partial,
    TerminalOutcomeKind.security_blocked: CanonicalTerminalStatus.security_blocked,
    TerminalOutcomeKind.provider_unavailable: CanonicalTerminalStatus.unavailable,
    TerminalOutcomeKind.cancelled: CanonicalTerminalStatus.refused,
    TerminalOutcomeKind.timeout: CanonicalTerminalStatus.unavailable,
    TerminalOutcomeKind.processing_limited: CanonicalTerminalStatus.unavailable,
    TerminalOutcomeKind.internal_error: CanonicalTerminalStatus.error,
    TerminalOutcomeKind.refused: CanonicalTerminalStatus.refused,
}


def _input_size_failure(exc: EvidenceInputSizeError, wave: str, reused: bool) -> dict[str, object]:
    return {"stage": exc.stage, "wave": wave, "actual": exc.actual, "limit": exc.limit,
            "omitted": exc.omitted, "provider_dispatched": False, "previous_assessment_reused": reused}


def _outcome(
    *,
    request: RunnerRequest,
    evidence: EvidenceSet,
    kind: TerminalOutcomeKind,
    message: str | None = None,
    answer_text: str | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> TerminalOutcome:
    return TerminalOutcome(
        request_id=request.request_id,
        generation_id=request.generation.generation_id,
        kind=kind,
        status=_STATUS_BY_KIND[kind],
        evidence_ids=(
            evidence.evidence_ids
            if kind
            in {
                TerminalOutcomeKind.completed,
                TerminalOutcomeKind.partial_answer,
                TerminalOutcomeKind.insufficient_evidence,
            }
            else []
        ),
        answer_text=answer_text,
        user_message=message,
        retryable=kind in {TerminalOutcomeKind.timeout, TerminalOutcomeKind.provider_unavailable},
        diagnostics=diagnostics or {},
    )


__all__ = [
    "AuthenticatedTemporalConflictAudit",
    "AuthenticatedTemporalConflictPolicy",
    "CancellationToken",
    "DeterministicRequestRunner",
    "DeterministicRunResult",
    "RequirementMaterialityRegistration",
    "RunnerRequest",
    "RunnerRoute",
    "RunnerStages",
    "RuntimeRetrievalProvider",
]
