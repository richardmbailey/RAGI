"""Application workflows from PDF inbox through verified wiki memory."""

from __future__ import annotations

import inspect
import json
import logging
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import monotonic, perf_counter_ns
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

from super_rag.corpus.canonical import HashDomain, hash_content
from super_rag.ingestion.components import ReconstructionRegistryProfile
from super_rag.ingestion.contracts import (
    DocumentIR,
    DocumentPreflightRecord,
    DocumentReconstructionRecord,
    MarkdownProjectionRecord,
    ReconstructionLimits,
    WorkerOperation,
    WorkerStatus,
)
from super_rag.ingestion.isolation import (
    ContainedWorkerOutcome,
    DocumentReconstructionCoordinator,
    ReconstructionEnvironmentUnavailableError,
    ReconstructionWorkerCancelledError,
)
from super_rag.ingestion.marker_native import MarkerUnrepresentedListError
from super_rag.ingestion.marker_runtime import MarkerConversionTimeoutError
from super_rag.ingestion.preparation import (
    PDF_ORIGINAL_FALLBACK_ARTIFACT,
    PdfOriginalFallbackReceipt,
    PdfPreparationPolicy,
)
from super_rag.ingestion.progress import (
    DocumentPreparationStage,
    DocumentPreparationUnit,
    DocumentPreparationUpdate,
)
from super_rag.ingestion.projection import MarkdownProjection, validate_projection_round_trip
from super_rag.ingestion.serialization import reconstruction_json_bytes
from super_rag.library.citation_presentation import (
    reviewed_passage_projections,
    reviewed_source_context_ranges,
    run_citation_bindings,
)
from super_rag.library.contracts import (
    CorpusSnapshot,
    InboxRunReport,
    IngestReceipt,
    IngestStatus,
    QuestionAnswerShortfall,
    QuestionCitationBinding,
    QuestionCitationPassage,
    QuestionPerformanceObservation,
    QuestionPlan,
    QuestionResult,
    QuestionRunReport,
    QuestionSessionResult,
    QuestionSessionSpec,
    QuestionSpec,
    QuestionStructuralRecoveryObservation,
)
from super_rag.library.provider import (
    PRODUCTION_LIBRARY_EFFICIENCY,
    RAGI_TABLE_ROUTING_PROFILE,
    CaptionDiscoveryResolution,
    JointEvidencePlanner,
    LibraryEfficiencyProfile,
    LibraryRetrievalProfile,
    LocalLibraryIndexCache,
    LocalLibraryProvider,
    RawFigureReferenceResolution,
    RetrievalQueryPlanner,
    caption_discovery_enabled_for_profile,
)
from super_rag.library.publication import SourcePublication
from super_rag.library.question_planning import (
    create_semantic_question_planner,
    plan_reviewed_question,
    report_question_plan,
)
from super_rag.library.store import DocumentLibraryStore
from super_rag.library.structure_discovery import discover_structure_records
from super_rag.library.table_routing import RetainedTableCompositeGuard
from super_rag.retrieval.admission import (
    AccessClass,
    DocumentLineageBasis,
    SourceAuthority,
    SourceAuthorityBasis,
    TemporalMetadataBasis,
)
from super_rag.retrieval.answer_detail import (
    AdaptiveContextMode,
    ContextBudgetDisposition,
    decide_remote_context_disclosure,
)
from super_rag.retrieval.answer_pipeline import (
    BoundedAnswerRepairer,
    ReaderVariant,
    SemanticAnswerReviewer,
    SemanticRequirementGrounder,
)
from super_rag.retrieval.contracts import (
    GenerationRef,
    SourceLeafRef,
    TerminalOutcomeKind,
    canonical_digest,
    canonical_json_bytes,
    text_digest,
)
from super_rag.retrieval.contracts.requirements import QuestionRequirementPlan
from super_rag.retrieval.evidence_limitations import merge_evidence_limitations
from super_rag.retrieval.internal_reference_contracts import ReferenceRecoveryDiagnostic
from super_rag.retrieval.query_planning import (
    QueryClarificationRequiredError,
    QuestionRequirementPlanner,
    StructureDiscoveryRecord,
    pinned_request_scope_digest,
)
from super_rag.retrieval.referenced_figure_dispatch import (
    ReferencedFigureAssetResolver,
    ReferencedFigureCaptionDiscoveryResolver,
    ReferencedFigureDispatchBatch,
    ReferencedFigureRawRosterResolver,
    run_referenced_figure_dispatch,
    run_referenced_figure_dispatch_v2,
)
from super_rag.retrieval.referenced_figure_shortlist import (
    AnswerTraceReferencedFigureShortlistSink,
)
from super_rag.retrieval.referenced_figure_trace import (
    AnswerTraceReferencedFigureLifecycleSink,
)
from super_rag.retrieval.semantic_answer_slice import (
    FigureAssetResolver,
    SemanticAnswerSlice,
    SemanticVerticalAnswer,
)
from super_rag.retrieval.semantic_capabilities import (
    QuestionPlanContractError,
    SemanticEvidenceAssessor,
    SemanticFollowUpProposer,
    SemanticQuestionPlanner,
    SemanticReferenceResolver,
)
from super_rag.retrieval.sufficiency import (
    FollowUpProposer,
    SemanticSufficiencyAssessor,
)
from super_rag.runner import RetrievalObservation
from super_rag.runtime import passage_review
from super_rag.runtime.budget import RequestBudget
from super_rag.runtime.executor import (
    CancellationToken,
    DeterministicRunResult,
    ReferencedFigureDispatcher,
    RunnerRequest,
    RuntimeRetrievalProvider,
)
from super_rag.runtime.integrated_profile import (
    PRODUCTION_INTEGRATED_PROFILE,
    IntegratedComponent,
    IntegratedRagiProfile,
)
from super_rag.runtime.profiles import ChatExecutionPolicy, EffortMode
from super_rag.runtime.progress import (
    QuestionProgressCallback,
    QuestionProgressStage,
    QuestionProgressStatus,
    report_question_progress,
)
from super_rag.semantic.codex_cli import (
    CodexClientAdmissionPolicy,
    CodexCliSemanticProvider,
)
from super_rag.semantic.concurrency import ProviderConcurrencyGovernor
from super_rag.semantic.contracts import SemanticDecisionRecord, SemanticTaskKind
from super_rag.semantic.durability import ApplicationEffectKind
from super_rag.semantic.profiles import (
    BOUNDED_HANDOFF_POLICIES,
    CODEX_SEMANTIC_PROFILE_V81_ID,
    CODEX_SEMANTIC_PROFILE_V82_ID,
    CODEX_SEMANTIC_PROFILE_V83_ID,
    CODEX_SEMANTIC_PROFILE_V84_ID,
    CODEX_SEMANTIC_PROFILE_V85_ID,
    CODEX_SEMANTIC_PROFILE_V86_ID,
    CODEX_SEMANTIC_PROFILE_V87_ID,
    DISTRIBUTED_SYNTHESIS_POLICIES,
    SemanticPipelineProfile,
    SemanticPipelineSession,
    WriterInputPolicy,
    build_semantic_pipeline_session,
)
from super_rag.semantic.providers import SemanticProviderUnavailableError
from super_rag.semantic.runtime import (
    DurableSemanticAttemptRunner,
    SemanticCallRecord,
    SemanticCancellationError,
    SemanticDisclosureAuthority,
    SemanticInvalidOutputError,
    SemanticInvocationAuditLimits,
    SemanticInvocationAuditSink,
)
from super_rag.wiki.admission import (
    LEGACY_DEVELOPMENT_LOGICAL_BODY_ID,
    WikiAdmissionBundle,
    WikiRetentionPolicy,
    admit_verified_answer,
    normalize_query,
)
from super_rag.wiki.contracts import (
    WIKI_GENERATION_POLICY_VERSION,
    ExactAnswerCandidateDecision,
    ExactAnswerCandidateOutcome,
    ExactAnswerCandidateReason,
    WikiAdmissionDecision,
    WikiAdmissionStatus,
    WikiKnowledgeBodyProvenance,
    WikiSealedAuditRecord,
    current_answer_semantics_compatibility,
)
from super_rag.wiki.memory import (
    CallableSourceResolver,
    WikiMemoryCoordinator,
    WikiMemoryRunResult,
    graph_allows_exact_answer_reuse,
)
from super_rag.wiki.retrieval import (
    CurrentSourceState,
    WikiEmbeddingCandidateSelector,
    decide_exact_answer_contract_candidate,
    load_compatible_exact_answer_contract,
)
from super_rag.wiki.routing_contracts import (
    PRODUCTION_EVIDENCE_LANES,
    EvidenceLaneProfile,
    evidence_lane_profile_by_id,
)
from super_rag.wiki.routing_store import QuestionGraphStore
from super_rag.wiki.semantic import SemanticWikiQueryRelationshipClassifier
from super_rag.wiki.store import WikiStore

if TYPE_CHECKING:
    from super_rag.answer_trace import AnswerTrace
    from super_rag.ingestion.marker_services import MarkerServiceBatch
    from super_rag.retrieval.hierarchical_document_runtime import (
        HierarchicalDocumentExecution,
    )

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class OrdinaryHierarchicalQuestionContext:
    """Authenticated inputs available after ordinary planning and focused retrieval."""

    snapshot: CorpusSnapshot
    question: QuestionSpec
    question_plan: QuestionRequirementPlan
    request_id: str
    allowed_access_scope: frozenset[str]
    pinned_scope_digest: str
    baseline_observation: RetrievalObservation
    semantic_runtime: object
    answer_slice: SemanticAnswerSlice
    cancellation: CancellationToken
    progress: QuestionProgressCallback | None


@dataclass(frozen=True, slots=True)
class OrdinaryHierarchicalAnswerBridge:
    """A composed hierarchical answer awaiting canonical evidence admission."""

    semantic_answer: SemanticVerticalAnswer
    execution: HierarchicalDocumentExecution
    semantic_evidence_id_by_alias: Mapping[str, str]
    technical_details: Mapping[str, object]


class OrdinaryHierarchicalQuestionExecutor(Protocol):
    def __call__(
        self,
        context: OrdinaryHierarchicalQuestionContext,
    ) -> OrdinaryHierarchicalAnswerBridge | None: ...


class _ProviderWithQATrace(Protocol):
    qa_trace: AnswerTrace | None


@dataclass(frozen=True, slots=True)
class _PreservedHierarchicalEvidenceProvider:
    """Replay current canonical evidence selected by hierarchical reading."""

    observation: RetrievalObservation
    name: str = "preserved-hierarchical-evidence"
    reference_owner: object | None = field(default=None, repr=False, compare=False)

    def __getattr__(self, name: str) -> Any:
        """Expose reference recovery only when its snapshot-bound owner supports it."""

        if name not in {"prepare_reference_resolution", "recover_reference_context"}:
            raise AttributeError(name)
        owner = object.__getattribute__(self, "reference_owner")
        method = getattr(owner, name, None)
        if not callable(method):
            raise AttributeError(name)
        return method

    def retrieve(
        self,
        query: str,
        *,
        generation: GenerationRef,
    ) -> RetrievalObservation:
        del query
        if any(
            leaf.generation_id != generation.generation_id
            for leaf in self.observation.source_leaves
        ):
            raise ValueError("preserved hierarchical evidence belongs to another generation")
        return self.observation


def _preserved_hierarchical_observation(
    bridge: OrdinaryHierarchicalAnswerBridge,
    states: Mapping[str, CurrentSourceState],
) -> RetrievalObservation:
    evidence_ids = tuple(dict.fromkeys(bridge.semantic_evidence_id_by_alias.values()))
    missing = tuple(evidence_id for evidence_id in evidence_ids if evidence_id not in states)
    if missing:
        raise ValueError("hierarchical answer evidence is absent from current source state")
    selected = tuple(states[evidence_id] for evidence_id in evidence_ids)
    return RetrievalObservation(
        provider_name="preserved-hierarchical-evidence",
        source_leaves=tuple(item.source_leaf for item in selected),
        answer_text="",
        diagnostics={
            "preserved_hierarchical_evidence": True,
            "selected_evidence_count": len(selected),
        },
        returned_text_by_evidence_id={
            item.source_leaf.evidence_id: item.source_text for item in selected
        },
        source_policy_records=tuple(item.source_policy for item in selected),
    )


class DurableApplicationEffectRunner(Protocol):
    """Question-bound owner for crash-safe local publication effects."""

    def apply(
        self,
        *,
        effect_kind: ApplicationEffectKind,
        effect_ordinal: int,
        payload: bytes,
        payload_schema_id: str,
        prerequisite_effect_digests: tuple[str, ...] = (),
        critical: bool = True,
        apply_effect: Callable[[], str],
        reconcile_effect: Callable[[], str | None],
    ) -> str: ...

    def stable_timestamp(self) -> str: ...

    def prepared_payload(
        self,
        *,
        effect_kind: ApplicationEffectKind,
        effect_ordinal: int,
    ) -> bytes | None: ...

    def applied_receipt_digests(self) -> tuple[str, ...]: ...


@dataclass(frozen=True)
class ReconstructedDocument:
    document_ir: DocumentIR
    projection: MarkdownProjectionRecord
    reconstruction: DocumentReconstructionRecord
    artifact_payloads: Mapping[str, bytes]


class PdfReconstructor(Protocol):
    def reconstruct(
        self,
        source: Path,
        *,
        run_id: str,
        document_id: str,
        document_version: str,
        progress: Callable[[DocumentPreparationUpdate], None] | None = None,
    ) -> ReconstructedDocument: ...


class ContainedPdfReconstructor:
    """Use the existing disposable macOS reconstruction worker."""

    def __init__(
        self,
        *,
        scratch_root: Path,
        limits: ReconstructionLimits | None = None,
        allow_http_link_annotations: bool = True,
        native_layout_cross_check: bool = True,
        cancel_requested: Callable[[], bool] | None = None,
        component_registry_profile: ReconstructionRegistryProfile = "reference.v1",
        pdf_tool_library_root: Path | None = None,
    ) -> None:
        self.coordinator = DocumentReconstructionCoordinator(
            scratch_root=scratch_root, component_registry_profile=component_registry_profile,
            pdf_tool_library_root=pdf_tool_library_root,
        )
        self.limits = limits
        self.allow_http_link_annotations = allow_http_link_annotations
        self.native_layout_cross_check = native_layout_cross_check
        self.cancel_requested = cancel_requested

    def reconstruct(
        self,
        source: Path,
        *,
        run_id: str,
        document_id: str,
        document_version: str,
        progress: Callable[[DocumentPreparationUpdate], None] | None = None,
    ) -> ReconstructedDocument:
        outcome = self.coordinator.run(
            source,
            operation=WorkerOperation.reconstruct,
            run_id=run_id,
            document_id=document_id,
            document_version=document_version,
            limits=self.limits,
            allow_http_link_annotations=self.allow_http_link_annotations,
            native_layout_cross_check=self.native_layout_cross_check,
            cancel_requested=self.cancel_requested,
            progress=progress,
        )
        if outcome.result.status != WorkerStatus.completed:
            raise ValueError(
                "PDF reconstruction did not complete: " + _worker_failure_detail(outcome)
            )
        payloads = outcome.artifact_payloads
        return ReconstructedDocument(
            document_ir=DocumentIR.model_validate_json(payloads["document-ir"]),
            projection=MarkdownProjectionRecord.model_validate_json(payloads["projection"]),
            reconstruction=DocumentReconstructionRecord.model_validate_json(
                payloads["reconstruction"]
            ),
            artifact_payloads=payloads,
        )


def _report_document_progress(
    progress: Callable[[DocumentPreparationUpdate], None] | None,
    update: DocumentPreparationUpdate,
) -> None:
    if progress is None:
        return
    try:
        progress(update)
    except Exception:
        LOGGER.warning("document preparation progress callback failed")


def _worker_failure_detail(outcome: ContainedWorkerOutcome) -> str:
    summary = ", ".join(outcome.result.reason_codes) or outcome.result.status.value
    diagnostics = "; ".join(outcome.result.diagnostic_messages)
    if diagnostics:
        summary = f"{summary}: {diagnostics}"[:3_500]
    payload = outcome.artifact_payloads.get("preflight")
    if payload is None:
        return summary
    try:
        preflight = DocumentPreflightRecord.model_validate_json(payload)
    except ValueError:
        return summary
    findings = "; ".join(f"{item.code}: {item.detail}" for item in preflight.findings)
    if not findings:
        return summary
    return f"{summary} ({findings})"[:3_500]


class DocumentLibraryApplication:
    def __init__(
        self,
        store: DocumentLibraryStore,
        *,
        reconstructor: PdfReconstructor | None = None,
        marker_service_batch: MarkerServiceBatch | None = None,
        pdf_tool_library_root: Path | None = None,
        now: Callable[[], datetime] | None = None,
        follow_up_proposer: FollowUpProposer | None = None,
        semantic_sufficiency_assessor: SemanticSufficiencyAssessor | None = None,
        semantic_answer_reviewer: SemanticAnswerReviewer | None = None,
        answer_repairer: BoundedAnswerRepairer | None = None,
        reader_variant: ReaderVariant = ReaderVariant.legacy,
        semantic_requirement_grounder: SemanticRequirementGrounder | None = None,
        question_requirement_planner: QuestionRequirementPlanner | None = None,
        retrieval_profile: LibraryRetrievalProfile = RAGI_TABLE_ROUTING_PROFILE,
        joint_evidence_planner: JointEvidencePlanner | None = None,
        retrieval_query_planner: RetrievalQueryPlanner | None = None,
        evidence_lane_profile: EvidenceLaneProfile = PRODUCTION_EVIDENCE_LANES,
        library_namespace: str = "local-document-library",
        logical_body_id: str = LEGACY_DEVELOPMENT_LOGICAL_BODY_ID,
        retrieval_index_cache: LocalLibraryIndexCache | None = None,
        efficiency_profile: LibraryEfficiencyProfile = PRODUCTION_LIBRARY_EFFICIENCY,
        integrated_profile: IntegratedRagiProfile | None = None,
        request_budget: RequestBudget | None = None,
        semantic_pipeline_profile: SemanticPipelineProfile | None = None,
        writer_input_policy: WriterInputPolicy | None = None,
        semantic_disclosure_authority: SemanticDisclosureAuthority | None = None,
        semantic_invocation_audit_sink_factory: (
            Callable[[], SemanticInvocationAuditSink] | None
        ) = None,
        semantic_invocation_audit_limits: SemanticInvocationAuditLimits | None = None,
        retrieval_provider_factory: Callable[..., object] | None = None,
        verified_admission_observer: Callable[[WikiAdmissionBundle], None] | None = None,
        application_runtime_profile_id: str | None = None,
        application_runtime_profile_digest: str | None = None,
        codex_client_admission_policy: CodexClientAdmissionPolicy = "exact-digest",
        codex_item_type_allowlist: frozenset[str] | None = None,
        authorized_figure_document_raw_digests: frozenset[str] = frozenset(),
        semantic_concurrency_limit: int | None = None,
        ordinary_hierarchical_executor: OrdinaryHierarchicalQuestionExecutor | None = None,
        knowledge_body_provenance_provider: (
            Callable[[], WikiKnowledgeBodyProvenance | None] | None
        ) = None,
        qa_trace_root: Path | None = None,
    ) -> None:
        self.store = store
        self.qa_trace_root = qa_trace_root
        self.reconstructor = reconstructor
        self.marker_service_batch = marker_service_batch
        self.pdf_tool_library_root = pdf_tool_library_root
        self.now = now or (lambda: datetime.now(UTC))
        self.follow_up_proposer = follow_up_proposer
        self.semantic_sufficiency_assessor = semantic_sufficiency_assessor
        self.semantic_answer_reviewer = semantic_answer_reviewer
        self.answer_repairer = answer_repairer
        self.reader_variant = reader_variant
        self.semantic_requirement_grounder = semantic_requirement_grounder
        self.question_requirement_planner = question_requirement_planner
        self.request_budget = request_budget or RequestBudget()
        self.semantic_pipeline_profile = semantic_pipeline_profile
        self.writer_input_policy = writer_input_policy
        self.semantic_disclosure_authority = semantic_disclosure_authority
        self.semantic_invocation_audit_sink_factory = semantic_invocation_audit_sink_factory
        self.semantic_invocation_audit_limits = semantic_invocation_audit_limits
        self.retrieval_provider_factory = retrieval_provider_factory
        self.verified_admission_observer = verified_admission_observer
        self.application_runtime_profile_id = application_runtime_profile_id
        self.application_runtime_profile_digest = application_runtime_profile_digest
        self.codex_client_admission_policy = codex_client_admission_policy
        self.codex_item_type_allowlist = codex_item_type_allowlist
        self.authorized_figure_document_raw_digests = frozenset(
            authorized_figure_document_raw_digests
        )
        self.ordinary_hierarchical_executor = ordinary_hierarchical_executor
        concurrency_policy = (
            semantic_pipeline_profile.concurrency_policy
            if semantic_pipeline_profile is not None
            else None
        )
        if semantic_concurrency_limit is not None and semantic_concurrency_limit < 1:
            raise ValueError("semantic concurrency limit must be positive")
        self.semantic_concurrency_limit = (
            min(
                concurrency_policy.maximum_request_width,
                semantic_concurrency_limit
                if semantic_concurrency_limit is not None
                else concurrency_policy.maximum_request_width,
            )
            if concurrency_policy is not None
            else 1
        )
        self.semantic_provider_governor = (
            ProviderConcurrencyGovernor(
                min(
                    concurrency_policy.process_provider_capacity,
                    semantic_concurrency_limit
                    if semantic_concurrency_limit is not None
                    else concurrency_policy.process_provider_capacity,
                )
            )
            if concurrency_policy is not None
            else None
        )
        self.retrieval_profile = retrieval_profile
        self.joint_evidence_planner = joint_evidence_planner
        self.retrieval_query_planner = retrieval_query_planner
        self.evidence_lane_profile = evidence_lane_profile
        self.library_namespace = library_namespace
        self.logical_body_id = logical_body_id
        self.knowledge_body_provenance_provider = knowledge_body_provenance_provider
        self.efficiency_profile = efficiency_profile
        self.integrated_profile = _resolve_application_integrated_profile(
            integrated_profile,
            retrieval_profile=retrieval_profile,
            evidence_lane_profile=evidence_lane_profile,
            efficiency_profile=efficiency_profile,
            reader_variant=reader_variant,
            query_planning_enabled=(
                question_requirement_planner is not None or semantic_pipeline_profile is not None
            ),
            semantic_pipeline_profile_id=(
                semantic_pipeline_profile.profile_id
                if semantic_pipeline_profile is not None
                else None
            ),
        )
        if (
            retrieval_index_cache is not None
            and not efficiency_profile.generation_index_cache_enabled
        ):
            raise ValueError("disabled index-cache profile cannot accept an index cache")
        self.retrieval_index_cache = (
            retrieval_index_cache
            or LocalLibraryIndexCache(max_entries=efficiency_profile.maximum_cached_generations)
            if efficiency_profile.generation_index_cache_enabled
            else None
        )

    def initialize(self) -> None:
        self.store.initialize()
        WikiStore(self.store.wiki_root).initialize()
        QuestionGraphStore(self.store.question_graph_root).initialize()

    def process_inbox(self, *, run_id: str | None = None) -> InboxRunReport:
        self.initialize()
        started = self.now()
        selected_run_id = run_id or _time_id("inbox-run", started)
        receipts: list[IngestReceipt] = []
        with self.store.mutation_lock(actor=selected_run_id) as mutation:
            for source in self.store.inbox_pdfs():
                receipts.append(
                    self._process_source(source, run_id=selected_run_id, ordinal=len(receipts))
                )
            if all(receipt.status == IngestStatus.quarantined for receipt in receipts):
                mutation.mark_excluded_only()
            elif any(receipt.status == IngestStatus.ingested for receipt in receipts):
                mutation.mark_incremental_document_append()
        completed = self.now()
        snapshot = self.store.active_generation_metadata()
        report = InboxRunReport(
            run_id=selected_run_id,
            started_at=_timestamp(started),
            completed_at=_timestamp(completed),
            receipts=tuple(receipts),
            active_generation_id=(snapshot.generation.generation_id if snapshot else None),
        )
        self.store.write_inbox_report(selected_run_id, canonical_json_bytes(report))
        return report

    def process_document(
        self,
        source: Path,
        *,
        run_id: str | None = None,
        original_name: str | None = None,
        source_authority: SourceAuthority = SourceAuthority.secondary,
        authority_basis: SourceAuthorityBasis = SourceAuthorityBasis.local_unassessed,
        publication: SourcePublication | None = None,
        published_at: datetime | None = None,
        publication_time_basis: TemporalMetadataBasis | None = None,
        effective_from: datetime | None = None,
        effective_until: datetime | None = None,
        effective_time_basis: TemporalMetadataBasis | None = None,
        source_series_id: str | None = None,
        replaces_document_id: str | None = None,
        lineage_basis: DocumentLineageBasis | None = None,
        declared_language: str | None = None,
        preparation: PdfPreparationPolicy | None = None,
        cancel_requested: Callable[[], bool] | None = None,
        progress: Callable[[DocumentPreparationUpdate], None] | None = None,
    ) -> InboxRunReport:
        """Process exactly one admitted PDF from this library's inbox."""

        self.initialize()
        selected = source.expanduser().absolute()
        if selected.is_symlink():
            raise ValueError("document source cannot be a symbolic link")
        resolved = selected.resolve(strict=True)
        if resolved.parent != self.store.inbox.resolve():
            raise ValueError("document source must be directly inside the library inbox")
        if resolved.suffix.casefold() != ".pdf":
            raise ValueError("document source must have a PDF extension")
        started = self.now()
        selected_run_id = run_id or _time_id("inbox-run", started)
        with self.store.mutation_lock(actor=selected_run_id) as mutation:
            receipt = self._process_source(
                resolved,
                run_id=selected_run_id,
                ordinal=0,
                original_name=original_name,
                source_authority=source_authority,
                authority_basis=authority_basis,
                publication=publication,
                published_at=published_at,
                publication_time_basis=publication_time_basis,
                effective_from=effective_from,
                effective_until=effective_until,
                effective_time_basis=effective_time_basis,
                source_series_id=source_series_id,
                replaces_document_id=replaces_document_id,
                lineage_basis=lineage_basis,
                declared_language=declared_language,
                preparation=preparation,
                cancel_requested=cancel_requested,
                progress=progress,
            )
            if receipt.status == IngestStatus.quarantined:
                mutation.mark_excluded_only()
            elif receipt.status == IngestStatus.ingested:
                mutation.mark_incremental_document_append()
        if progress is not None:
            _report_document_progress(
                progress,
                DocumentPreparationUpdate(
                    run_id=f"{selected_run_id}:document:0",
                    stage=DocumentPreparationStage.finalizing_ingestion,
                    completed_units=0,
                    total_units=1,
                    unit=DocumentPreparationUnit.steps,
                ),
            )
        active_generation_id = receipt.corpus_generation_id
        if active_generation_id is None:
            snapshot = self.store.active_snapshot()
            active_generation_id = snapshot.generation.generation_id if snapshot else None
        report = InboxRunReport(
            run_id=selected_run_id,
            started_at=_timestamp(started),
            completed_at=_timestamp(self.now()),
            receipts=(receipt,),
            active_generation_id=active_generation_id,
        )
        self.store.write_inbox_report(selected_run_id, canonical_json_bytes(report))
        return report

    def _process_source(
        self,
        source: Path,
        *,
        run_id: str,
        ordinal: int,
        original_name: str | None = None,
        source_authority: SourceAuthority = SourceAuthority.secondary,
        authority_basis: SourceAuthorityBasis = SourceAuthorityBasis.local_unassessed,
        publication: SourcePublication | None = None,
        published_at: datetime | None = None,
        publication_time_basis: TemporalMetadataBasis | None = None,
        effective_from: datetime | None = None,
        effective_until: datetime | None = None,
        effective_time_basis: TemporalMetadataBasis | None = None,
        source_series_id: str | None = None,
        replaces_document_id: str | None = None,
        lineage_basis: DocumentLineageBasis | None = None,
        declared_language: str | None = None,
        preparation: PdfPreparationPolicy | None = None,
        cancel_requested: Callable[[], bool] | None = None,
        progress: Callable[[DocumentPreparationUpdate], None] | None = None,
    ) -> IngestReceipt:
        processed_at = _timestamp(self.now())
        display_name = original_name or source.name
        prefix = f"{run_id}:{ordinal}:{display_name}"
        try:
            if source.is_symlink() or not source.is_file():
                raise ValueError("inbox entries must be regular non-symlink PDF files")
            raw_identity = hash_content(
                source.read_bytes(),
                domain=HashDomain.raw_bytes,
                canonicalization_version="raw-bytes.v1",
            )
            raw_digest = raw_identity.digest
        except Exception as exc:
            receipt_id = _receipt_id(prefix, None, IngestStatus.quarantined)
            quarantined = self.store.quarantine_input(source, receipt_id=receipt_id)
            receipt = IngestReceipt(
                receipt_id=receipt_id,
                source_name=display_name,
                status=IngestStatus.quarantined,
                processed_at=processed_at,
                archived_relative_path=quarantined.as_posix(),
                reason=_bounded_failure_reason("source_admission_failed", exc),
                declared_language=declared_language,
            )
            self.store.write_receipt(receipt_id, canonical_json_bytes(receipt))
            return receipt

        receipt_id = _receipt_id(prefix, raw_digest, IngestStatus.ingested)
        if self.store.contains_raw_digest(raw_digest):
            duplicate_id = _receipt_id(prefix, raw_digest, IngestStatus.duplicate)
            archived = self.store.archive_original(
                source,
                raw_digest=raw_digest,
                receipt_id=duplicate_id,
                duplicate=True,
            )
            duplicate_snapshot = self.store.active_generation_metadata()
            assert duplicate_snapshot is not None
            document = next(
                item for item in duplicate_snapshot.documents if item.raw_digest == raw_digest
            )
            receipt = IngestReceipt(
                receipt_id=duplicate_id,
                source_name=display_name,
                raw_digest=raw_digest,
                status=IngestStatus.duplicate,
                processed_at=processed_at,
                archived_relative_path=archived.as_posix(),
                document_id=document.document_id,
                corpus_generation_id=duplicate_snapshot.generation.generation_id,
                reason="content digest already exists; reconstruction was skipped",
                declared_language=declared_language,
            )
            self.store.write_receipt(duplicate_id, canonical_json_bytes(receipt))
            return receipt

        digest_key = raw_digest.removeprefix("sha256:")
        document_id = f"document:library:{digest_key[:40]}"
        document_version = f"raw:{digest_key[:24]}"
        try:
            if cancel_requested is not None and cancel_requested():
                raise ReconstructionWorkerCancelledError("Document preparation cancelled")
            reconstructor = self.reconstructor
            if preparation is not None and preparation.extractor == "marker":
                from super_rag.ingestion.marker_reconstructor import LocalOcrMarkerReconstructor

                reconstructor = LocalOcrMarkerReconstructor(
                    policy=preparation,
                    service_batch=self.marker_service_batch,
                    pdf_tool_library_root=self.pdf_tool_library_root,
                    scratch_root=self.store.scratch / "marker",
                    cancel_requested=cancel_requested,
                )
            else:
                if reconstructor is None:
                    reconstructor = ContainedPdfReconstructor(
                        scratch_root=self.store.scratch / "reconstruction"
                    )
                if isinstance(reconstructor, ContainedPdfReconstructor):
                    shutdown = reconstructor.cancel_requested
                    reconstructor = ContainedPdfReconstructor(
                        scratch_root=self.store.scratch / "reconstruction",
                        pdf_tool_library_root=self.pdf_tool_library_root,
                        limits=preparation.limits
                        if preparation is not None
                        else reconstructor.limits,
                        component_registry_profile=(
                            preparation.registry_profile
                            if preparation is not None
                            else reconstructor.coordinator.component_registry_profile
                        ),
                        allow_http_link_annotations=(preparation.allow_http_link_annotations if preparation is not None else reconstructor.allow_http_link_annotations),
                        native_layout_cross_check=(preparation.native_layout_cross_check if preparation is not None else reconstructor.native_layout_cross_check),
                        cancel_requested=lambda: bool(
                            (cancel_requested and cancel_requested()) or (shutdown and shutdown())
                        ),
                    )
            def reconstruct_with(selected: PdfReconstructor) -> ReconstructedDocument:
                options: dict[str, Any] = {}
                if "progress" in inspect.signature(selected.reconstruct).parameters:
                    options["progress"] = (
                        (lambda update: _report_document_progress(progress, update)) if progress is not None else None
                    )
                return selected.reconstruct(
                    source,
                    run_id=f"{run_id}:document:{ordinal}",
                    document_id=document_id,
                    document_version=document_version,
                    **options,
                )

            fallback_receipt = None
            try:
                reconstructed = reconstruct_with(reconstructor)
            except (MarkerConversionTimeoutError, MarkerUnrepresentedListError) as marker_failure:
                if preparation is None or not preparation.marker_original_fallback:
                    raise
                if cancel_requested is not None and cancel_requested():
                    raise ReconstructionWorkerCancelledError(
                        "Document preparation cancelled before Original fallback"
                    ) from marker_failure
                original = ContainedPdfReconstructor(
                    scratch_root=self.store.scratch / "reconstruction",
                    pdf_tool_library_root=self.pdf_tool_library_root,
                    limits=preparation.limits,
                    component_registry_profile=preparation.registry_profile,
                    allow_http_link_annotations=preparation.allow_http_link_annotations,
                    native_layout_cross_check=preparation.native_layout_cross_check,
                    cancel_requested=cancel_requested,
                )
                try:
                    reconstructed = reconstruct_with(original)
                except (ReconstructionWorkerCancelledError, ReconstructionEnvironmentUnavailableError):
                    raise
                except Exception as fallback_error:
                    raise ValueError(
                        _bounded_failure_reason("Marker", marker_failure)
                        + "; " + _bounded_failure_reason("Original fallback", fallback_error)
                    ) from fallback_error
                record = reconstructed.reconstruction
                fallback_receipt = PdfOriginalFallbackReceipt(
                    reason=(
                        "marker_wall_clock_limit"
                        if isinstance(marker_failure, MarkerConversionTimeoutError)
                        else "marker_unrepresented_list_structure"
                    ),
                    marker_failure=_bounded_failure_reason("Marker", marker_failure),
                    document_id=document_id,
                    document_version=document_version,
                    raw_digest=raw_digest,
                    reconstruction_id=record.reconstruction_id,
                    coverage_status=record.coverage_status,
                    review_page_indexes=tuple(sorted({
                        element.page_index for element in reconstructed.document_ir.elements if element.requires_review
                    })),
                    excluded_page_indexes=tuple(record.excluded_page_indexes),
                    prohibited_claim_scopes=tuple(record.prohibited_claim_scopes),
                    marker_unrepresented_page_index=(
                        marker_failure.page_index if isinstance(marker_failure, MarkerUnrepresentedListError) else None
                    ),
                )
            if (
                reconstructed.document_ir.document_id != document_id
                or reconstructed.document_ir.document_version != document_version
            ):
                raise ValueError("reconstruction returned another document identity")
            if reconstructed.document_ir.raw_file_hash != raw_identity:
                raise ValueError("reconstruction raw identity differs from the inbox file")
            markdown_payload = reconstructed.artifact_payloads.get("markdown")
            if markdown_payload is None:
                raise ValueError("reconstruction omitted its Markdown projection")
            validate_projection_round_trip(
                reconstructed.document_ir,
                MarkdownProjection(
                    markdown=markdown_payload.decode("utf-8"),
                    record=reconstructed.projection,
                ),
            )
            if progress is not None:
                _report_document_progress(
                    progress,
                    DocumentPreparationUpdate(
                        run_id=f"{run_id}:document:{ordinal}",
                        stage=DocumentPreparationStage.publishing_corpus,
                        completed_units=0,
                        total_units=1,
                        unit=DocumentPreparationUnit.steps,
                    ),
                )
            if cancel_requested is not None and cancel_requested():
                raise ReconstructionWorkerCancelledError(
                    "Document preparation cancelled before publication"
                )
            publication_artifacts = dict(reconstructed.artifact_payloads)
            if fallback_receipt is not None:
                publication_artifacts[PDF_ORIGINAL_FALLBACK_ARTIFACT] = reconstruction_json_bytes(fallback_receipt)
            if preparation is not None:
                publication_artifacts["pdf-preparation-policy"] = reconstruction_json_bytes(
                    preparation
                )
                if (
                    sum(map(len, publication_artifacts.values()))
                    > preparation.limits.max_output_bytes
                    or len(publication_artifacts) > preparation.limits.max_output_files
                ):
                    raise ValueError("Preparation artifacts exceed accepted output limits")
            published = self.store.publish_document(
                document_ir=reconstructed.document_ir,
                projection=reconstructed.projection,
                reconstruction=reconstructed.reconstruction,
                artifact_payloads=publication_artifacts,
                original_name=display_name,
                ingested_at=processed_at,
                source_authority=source_authority,
                authority_basis=authority_basis,
                publication=publication,
                published_at=published_at,
                publication_time_basis=publication_time_basis,
                effective_from=effective_from,
                effective_until=effective_until,
                effective_time_basis=effective_time_basis,
                source_series_id=source_series_id,
                replaces_document_id=replaces_document_id,
                lineage_basis=lineage_basis,
                declared_language=declared_language,
            )
            if progress is not None:
                _report_document_progress(
                    progress,
                    DocumentPreparationUpdate(
                        run_id=f"{run_id}:document:{ordinal}",
                        stage=DocumentPreparationStage.publishing_corpus,
                        completed_units=1,
                        total_units=1,
                        unit=DocumentPreparationUnit.steps,
                    ),
                )
        except ReconstructionWorkerCancelledError:
            raise
        except ReconstructionEnvironmentUnavailableError:
            # Host containment is an infrastructure condition. Keep the source in the
            # inbox so a durable worker can retry it on a capable host.
            raise
        except Exception as exc:
            # A completed corpus pointer is authoritative even if a later archive action failed.
            if self.store.contains_raw_digest(raw_digest):
                raise
            quarantine_id = _receipt_id(prefix, raw_digest, IngestStatus.quarantined)
            quarantined = self.store.quarantine_input(source, receipt_id=quarantine_id)
            receipt = IngestReceipt(
                receipt_id=quarantine_id,
                source_name=display_name,
                raw_digest=raw_digest,
                status=IngestStatus.quarantined,
                processed_at=processed_at,
                archived_relative_path=quarantined.as_posix(),
                reason=_bounded_failure_reason("reconstruction_failed", exc),
                declared_language=declared_language,
            )
            self.store.write_receipt(quarantine_id, canonical_json_bytes(receipt))
            return receipt

        if progress is not None:
            _report_document_progress(
                progress,
                DocumentPreparationUpdate(
                    run_id=f"{run_id}:document:{ordinal}",
                    stage=DocumentPreparationStage.saving_original,
                    completed_units=0,
                    total_units=1,
                    unit=DocumentPreparationUnit.steps,
                ),
            )
        archived = self.store.archive_original(
            source,
            raw_digest=raw_digest,
            receipt_id=receipt_id,
            duplicate=False,
        )
        if progress is not None:
            _report_document_progress(
                progress,
                DocumentPreparationUpdate(
                    run_id=f"{run_id}:document:{ordinal}",
                    stage=DocumentPreparationStage.saving_original,
                    completed_units=1,
                    total_units=1,
                    unit=DocumentPreparationUnit.steps,
                ),
            )
        receipt = IngestReceipt(
            receipt_id=receipt_id,
            source_name=display_name,
            raw_digest=raw_digest,
            status=IngestStatus.ingested,
            processed_at=processed_at,
            archived_relative_path=archived.as_posix(),
            document_id=document_id,
            corpus_generation_id=published.generation.generation_id,
            declared_language=declared_language,
        )
        if progress is not None:
            _report_document_progress(
                progress,
                DocumentPreparationUpdate(
                    run_id=f"{run_id}:document:{ordinal}",
                    stage=DocumentPreparationStage.recording_ingestion,
                    completed_units=0,
                    total_units=1,
                    unit=DocumentPreparationUnit.steps,
                ),
            )
        self.store.write_receipt(receipt_id, canonical_json_bytes(receipt))
        if progress is not None:
            _report_document_progress(
                progress,
                DocumentPreparationUpdate(
                    run_id=f"{run_id}:document:{ordinal}",
                    stage=DocumentPreparationStage.recording_ingestion,
                    completed_units=1,
                    total_units=1,
                    unit=DocumentPreparationUnit.steps,
                ),
            )
        return receipt

    def run_questions(
        self,
        plan: QuestionPlan,
        *,
        run_id: str | None = None,
        progress: QuestionProgressCallback | None = None,
        cancellation: CancellationToken | None = None,
        durable_attempt_runner: DurableSemanticAttemptRunner | None = None,
        durable_publication_runner: DurableApplicationEffectRunner | None = None,
    ) -> QuestionRunReport:
        self.initialize()
        snapshot = self.store.active_snapshot()
        if snapshot is None:
            raise RuntimeError("question execution requires an active document corpus")
        started = self.now()
        active_cancellation = cancellation or CancellationToken()
        selected_run_id = run_id or _time_id("question-run", started)
        question_count = sum(len(session.questions) for session in plan.sessions)
        if durable_publication_runner is not None and question_count != 1:
            raise ValueError(
                "durable publication requires exactly one independently bound question"
            )
        if durable_publication_runner is not None and self.verified_admission_observer:
            raise ValueError(
                "inline verified-admission observers are not durable publication effects"
            )
        wiki = WikiStore(self.store.wiki_root)
        graph = QuestionGraphStore(self.store.question_graph_root)
        session_results: list[QuestionSessionResult] = []

        def execute_question(session_id: str, question: QuestionSpec) -> QuestionResult:
            from super_rag.answer_trace import (
                AnswerTrace,
                active_trace,
                bind_trace,
                unbind_trace,
                use_trace,
            )

            inherited_trace = active_trace()
            owns_trace = inherited_trace is None and self.qa_trace_root is not None
            trace = inherited_trace or (
                AnswerTrace.create(
                    self.qa_trace_root, question.question,
                    historical_pilot=(
                        self.semantic_pipeline_profile is not None
                        and self.semantic_pipeline_profile.profile_id in _TWENTY_STAGE_TRACE_PROFILES
                    ),
                )
                if self.qa_trace_root is not None
                else None
            )
            if trace is None:
                return self._execute_question(
                    snapshot,
                    wiki,
                    graph,
                    selected_run_id=selected_run_id,
                    session_id=session_id,
                    question=question,
                    progress=progress,
                    cancellation=active_cancellation,
                    durable_attempt_runner=durable_attempt_runner,
                    durable_publication_runner=durable_publication_runner,
                )
            request_id = (
                f"request:{_short(selected_run_id)}:{_short(session_id)}:"
                f"{_short(question.question_id)}"
            )
            bind_trace(request_id, trace)
            try:
                with use_trace(trace):
                    trace.record(
                        "conversation_resolution",
                        "Question delivered to the answer workflow",
                        question.question,
                    )
                    result = self._execute_question(
                        snapshot,
                        wiki,
                        graph,
                        selected_run_id=selected_run_id,
                        session_id=session_id,
                        question=question,
                        progress=progress,
                        cancellation=active_cancellation,
                        durable_attempt_runner=durable_attempt_runner,
                        durable_publication_runner=durable_publication_runner,
                    )
                    trace.record(
                        "final_request",
                        "Final answer model request",
                        "No separate final-answer model request was dispatched. "
                        "The exact answer-draft requests, including retries and revisions, "
                        "are recorded in 11_draft_model_requests.txt.",
                    )
                    trace.record("final_answer", "Released answer", result.answer_text)
                    trace.record(
                        "execution_log",
                        "Question outcome",
                        result.terminal_outcome,
                    )
                    if owns_trace:
                        trace.finish(
                            "cancelled"
                            if result.terminal_outcome == TerminalOutcomeKind.cancelled
                            else "completed"
                        )
                    return result
            except BaseException as exc:
                trace.record(
                    "execution_log",
                    "Question execution stopped",
                    f"{type(exc).__name__}: {exc}",
                )
                if owns_trace:
                    trace.finish("failed")
                raise
            finally:
                unbind_trace(request_id)

        for session in plan.sessions:
            results = tuple(
                execute_question(session.session_id, question)
                for question in session.questions
            )
            session_results.append(
                QuestionSessionResult(session_id=session.session_id, questions=results)
            )
        report = QuestionRunReport(
            run_id=selected_run_id,
            plan_id=plan.plan_id,
            corpus_generation_id=snapshot.generation.generation_id,
            started_at=_timestamp(started),
            completed_at=_timestamp(self.now()),
            sessions=tuple(session_results),
            final_wiki_generation_id=wiki.active_generation_id(),
            final_question_graph_generation_id=graph.active_generation_id(),
        )
        report_payload = canonical_json_bytes(report)
        if durable_publication_runner is not None:
            retained = durable_publication_runner.prepared_payload(
                effect_kind=ApplicationEffectKind.question_report,
                effect_ordinal=1,
            )
            if retained is not None:
                report = QuestionRunReport.model_validate_json(retained)
                if report.run_id != selected_run_id:
                    raise ValueError("durable question report belongs to another run")
                report_payload = retained
            report_receipt = canonical_digest(
                {
                    "effect_kind": ApplicationEffectKind.question_report.value,
                    "run_id": selected_run_id,
                    "report_digest": canonical_digest(report),
                }
            )

            def write_report() -> str:
                self.store.write_question_report(selected_run_id, report_payload)
                return report_receipt

            def reconcile_report() -> str | None:
                path = self.store.question_report_path(selected_run_id)
                if not path.exists():
                    return write_report()
                if path.is_symlink() or not path.is_file():
                    return None
                if path.read_bytes() != report_payload:
                    return None
                QuestionRunReport.model_validate_json(path.read_bytes())
                return report_receipt

            durable_publication_runner.apply(
                effect_kind=ApplicationEffectKind.question_report,
                effect_ordinal=1,
                payload=report_payload,
                payload_schema_id="super-rag-question-run.v1",
                prerequisite_effect_digests=(durable_publication_runner.applied_receipt_digests()),
                apply_effect=write_report,
                reconcile_effect=reconcile_report,
            )
        else:
            self.store.write_question_report(selected_run_id, report_payload)
        return report

    def question_semantic_session(
        self,
        *,
        figure_image_budget: int,
        execution_policy: ChatExecutionPolicy | None = None,
        cancellation: CancellationToken | None = None,
        durable_attempt_runner: DurableSemanticAttemptRunner | None = None,
    ) -> SemanticPipelineSession | None:
        invocation_audit_sink = (
            self.semantic_invocation_audit_sink_factory()
            if self.semantic_pipeline_profile is not None
            and self.semantic_invocation_audit_sink_factory is not None
            else None
        )
        extension = cancellation.time_extension if cancellation else None
        semantic_session = (
            build_semantic_pipeline_session(
                self.semantic_pipeline_profile,
                clock=(lambda: extension.active_clock_ns() / 1_000_000_000) if extension else monotonic,
                writer_input_policy=self.writer_input_policy,
                invocation_audit_sink=invocation_audit_sink,
                invocation_audit_limits=self.semantic_invocation_audit_limits,
                codex_client_admission_policy=self.codex_client_admission_policy,
                provider_governor=self.semantic_provider_governor,
                disclosure_authority=self.semantic_disclosure_authority,
                authorized_figure_document_raw_digests=(
                    self.authorized_figure_document_raw_digests
                ),
                maximum_figure_images_per_request=figure_image_budget,
                durable_attempt_runner=durable_attempt_runner,
            )
            if self.semantic_pipeline_profile is not None
            else None
        )
        if semantic_session is not None and self.codex_item_type_allowlist is not None:
            semantic_provider = semantic_session.runtime.provider
            if not isinstance(semantic_provider, CodexCliSemanticProvider):
                raise ValueError("Codex item allowlist requires the Codex provider")
            semantic_provider.item_type_allowlist = self.codex_item_type_allowlist
        if semantic_session is not None:
            runtime = semantic_session.runtime
            if execution_policy is not None and execution_policy.semantic_wall_seconds is not None:
                runtime.budget = runtime.budget.model_copy(update={
                    "maximum_wall_seconds": execution_policy.semantic_wall_seconds,
                })
            if cancellation is not None and cancellation.time_extension:
                runtime.request_wall_extension = cancellation.time_extension.wait
        return semantic_session

    def question_reasoning_services(
        self, semantic_session: SemanticPipelineSession | None, cancellation: CancellationToken,
    ) -> tuple[FollowUpProposer | None, SemanticSufficiencyAssessor | None, SemanticReferenceResolver | None]:
        """Configure coverage recovery and reference interpretation for either source scope."""
        active_follow_up_proposer = (
            SemanticFollowUpProposer(
                semantic_session.runtime,
                limits=semantic_session.profile.workload_limits,
                cancellation=cancellation.event,
                reuse_semantic_follow_up_focus=(
                    semantic_session.profile.semantic_follow_up_focus_reuse_enabled
                ),
            )
            if semantic_session is not None
            else self.follow_up_proposer
        )
        active_sufficiency_assessor = (
            SemanticEvidenceAssessor(
                semantic_session.runtime,
                limits=semantic_session.profile.workload_limits,
                cancellation=cancellation.event,
                conservative_structured_closure=(
                    semantic_session.profile.conservative_evidence_closure_enabled
                ),
                immediate_structured_closure=(
                    semantic_session.profile.immediate_typed_evidence_closure_enabled
                ),
                requirement_coverage_required=(
                    True if semantic_session.profile.single_pass_question_contract_enabled else None
                ),
            )
            if semantic_session is not None
            else self.semantic_sufficiency_assessor
        )
        active_reference_resolver = (
            SemanticReferenceResolver(
                semantic_session.runtime,
                cancellation=cancellation.event,
            )
            if semantic_session is not None
            and SemanticTaskKind.reference_resolution in semantic_session.runtime.registrations
            else None
        )
        return active_follow_up_proposer, active_sufficiency_assessor, active_reference_resolver

    def question_answer_slice(
        self,
        semantic_session: SemanticPipelineSession,
        *,
        progress: QuestionProgressCallback | None,
        cancellation: CancellationToken,
        allow_figures: bool = True,
        scoped_figure_asset_resolver: FigureAssetResolver | None = None,
        focused_review_correction: bool = False,
    ) -> SemanticAnswerSlice:
        return SemanticAnswerSlice(
            semantic_session.runtime,
            review_external_qualifications=semantic_session.profile.independent_claim_requirement_review_enabled,
            focused_review_correction=focused_review_correction,
            limits=semantic_session.profile.workload_limits,
            progress=(
                lambda stage, status, message: (
                    report_question_progress(
                        progress,
                        stage=QuestionProgressStage(stage),
                        status=QuestionProgressStatus(status),
                        safe_message=message,
                    )
                    if progress is not None
                    else None
                )
            ),
            cancellation=cancellation.event,
            figure_asset_resolver=(
                (scoped_figure_asset_resolver or self.store.resolve_marker_figure_asset)
                if allow_figures else None
            ),
            authorized_figure_document_raw_digests=(
                self.authorized_figure_document_raw_digests if allow_figures else frozenset()
            ),
            preserve_supported_checkpoint_on_scope_gap=(
                semantic_session.profile.preserve_supported_checkpoint_on_scope_gap
            ),
            use_minimal_final_draft=(semantic_session.profile.minimal_final_draft_enabled),
            independent_claim_requirement_review=(
                semantic_session.profile.independent_claim_requirement_review_enabled
            ),
            preserve_answer_layout=(semantic_session.profile.preserve_answer_layout_enabled),
            compositional_inference=(semantic_session.profile.compositional_inference_enabled),
            preserve_checkpoint_on_rebuild_failure=(
                semantic_session.profile.preserve_checkpoint_on_rebuild_failure_enabled
            ),
            recover_qualified_named_gap_before_draft=(
                semantic_session.profile.recover_qualified_named_gap_before_draft_enabled
            ),
            retain_bounded_candidate_evidence=(
                semantic_session.profile.retain_bounded_candidate_evidence_enabled
            ),
            accumulate_source_closed_claims_across_repairs=(
                semantic_session.profile.accumulate_source_closed_claims_enabled
            ),
            deterministic_claim_closure_recovery=(
                semantic_session.profile.deterministic_claim_closure_recovery_enabled
            ),
            balance_evidence_continuity_across_recovery=(
                semantic_session.profile.balance_evidence_continuity_enabled
            ),
            recover_omitted_claims_same_evidence=(
                semantic_session.profile.recover_omitted_claims_same_evidence_enabled
            ),
            maximum_claim_closure_attempts=(
                semantic_session.profile.maximum_claim_closure_attempts
            ),
            maximum_claim_expansion_rounds=(
                semantic_session.profile.maximum_claim_expansion_rounds
            ),
            targeted_claim_expansion=(
                semantic_session.profile.targeted_claim_expansion_enabled
            ),
            premise_complete_claim_inventory=(
                semantic_session.profile.premise_complete_claim_inventory_enabled
            ),
            preserve_ranked_claim_handoff=(
                semantic_session.profile.preserve_ranked_claim_handoff_enabled
            ),
            preserve_supported_units_across_revisions=(
                semantic_session.profile.preserve_supported_units_across_revisions_enabled
            ),
            concise_semantic_review=(semantic_session.profile.concise_semantic_review_enabled),
            source_disciplined_first_draft=(
                semantic_session.profile.source_disciplined_first_draft_enabled
            ),
            typed_derived_explanations=(
                semantic_session.profile.typed_derived_explanations_enabled
            ),
            claim_bound_draft_evidence=(
                semantic_session.profile.claim_bound_draft_evidence_enabled
                or semantic_session.writer_input_policy is not None
            ),
            require_complete_post_draft_recovery_reserve=(
                semantic_session.profile.complete_post_draft_recovery_reserve_enabled
            ),
            proportionate_usefulness_review=(
                semantic_session.profile.proportionate_usefulness_review_enabled
            ),
            concise_standard_answer=(
                semantic_session.profile.concise_standard_answer_enabled
            ),
            distributed_narrow_synthesis=(
                semantic_session.writer_input_policy in DISTRIBUTED_SYNTHESIS_POLICIES
            ),
            bounded_material_handoffs=(
                semantic_session.writer_input_policy in BOUNDED_HANDOFF_POLICIES
            ),
            material_conflict_review=(
                semantic_session.profile.material_conflict_review_enabled
            ),
            metric_binding_review=(
                semantic_session.profile.metric_binding_review_enabled
            ),
            paired_subject_measure_review=(
                semantic_session.profile.paired_subject_measure_review_enabled
            ),
        )

    def _execute_question(
        self,
        snapshot: CorpusSnapshot,
        wiki: WikiStore,
        graph: QuestionGraphStore,
        *,
        selected_run_id: str,
        session_id: str,
        question: QuestionSpec,
        progress: QuestionProgressCallback | None = None,
        cancellation: CancellationToken,
        durable_attempt_runner: DurableSemanticAttemptRunner | None = None,
        durable_publication_runner: DurableApplicationEffectRunner | None = None,
    ) -> QuestionResult:
        question_started_ns = perf_counter_ns()
        figure_image_budget, figure_selection_contract_version = (
            _question_figure_image_contract(question)
        )
        caption_discovery_enabled = _caption_discovery_contract(
            semantic_profile_id=(
                self.semantic_pipeline_profile.profile_id
                if self.semantic_pipeline_profile is not None
                else None
            ),
            retrieval_profile=self.retrieval_profile,
            question=question,
        )
        semantic_session = self.question_semantic_session(
            figure_image_budget=figure_image_budget, durable_attempt_runner=durable_attempt_runner,
            execution_policy=question.chat_execution_policy, cancellation=cancellation,
        )
        answer_contract_prompt_version = (
            semantic_session.runtime.registrations[
                SemanticTaskKind.question_plan
            ].binding.prompt_version
            if semantic_session is not None
            else None
        )
        active_question_planner = (
            create_semantic_question_planner(semantic_session, cancellation.event)
            if semantic_session is not None
            else self.question_requirement_planner
        )
        active_follow_up_proposer, active_sufficiency_assessor, active_reference_resolver = (
            self.question_reasoning_services(semantic_session, cancellation)
        )
        active_answer_slice = (
            self.question_answer_slice(semantic_session, progress=progress, cancellation=cancellation)
            if semantic_session is not None
            else None
        )
        semantic_component_names = (
            *(("question_requirement_planner",) if active_question_planner else ()),
            "follow_up_proposer",
            "sufficiency_assessor",
            "answer_reviewer",
            "answer_repairer",
            "requirement_grounder",
        )
        semantic_components = (
            *((active_question_planner,) if active_question_planner else ()),
            active_follow_up_proposer,
            active_sufficiency_assessor,
            self.semantic_answer_reviewer,
            self.answer_repairer,
            self.semantic_requirement_grounder,
        )
        component_calls_before = tuple(
            _component_call_count(component) for component in semantic_components
        )
        active_lane_profile = (
            evidence_lane_profile_by_id(question.evidence_lane_profile_id)
            if question.evidence_lane_profile_id is not None
            else self.evidence_lane_profile
        )
        execution_policy = question.chat_execution_policy
        thorough = execution_policy is not None and execution_policy.effective_effort == EffortMode.thorough
        observed_integrated_profile = _matching_integrated_profile(
            self.integrated_profile,
            retrieval_profile_id=self.retrieval_profile.profile_id,
            evidence_lane_profile_id=active_lane_profile.profile_id,
            efficiency_profile_id=self.efficiency_profile.profile_id,
        )
        request_id = (
            f"request:{_short(selected_run_id)}:{_short(session_id)}:{_short(question.question_id)}"
        )
        allowed_access_scope = frozenset({"public"})
        pinned_scope_digest = pinned_request_scope_digest(
            generation=snapshot.generation,
            tenant_scope="public",
            allowed_access_scope=allowed_access_scope,
        )
        answer_detail_bundle = (
            semantic_session.profile.answer_detail_policy_bundle
            if semantic_session is not None
            else None
        )
        requested_answer_shape = (
            f"source-grounded answer; answer-detail={question.answer_detail_preference.value}"
            if answer_detail_bundle is not None
            else "source-grounded answer"
        )
        requested_answer_detail_policy_id = (
            answer_detail_bundle.policy_for(question.answer_detail_preference).policy_id
            if answer_detail_bundle is not None
            else None
        )
        report_question_progress(
            progress,
            stage=QuestionProgressStage.understanding_question,
            status=QuestionProgressStatus.started,
            safe_message=(
                "Expanding the previous answer through a new source-checked run "
                f"at {question.answer_detail_preference.value} detail."
                if question.expansion_predecessor_request_id is not None
                else f"Understanding the question and its requested {question.answer_detail_preference.value} answer shape."
            ),
        )
        report_question_progress(
            progress,
            stage=QuestionProgressStage.understanding_question,
            status=QuestionProgressStatus.completed,
            safe_message="The question is bound to the active corpus and access scope.",
        )
        linked_answer_review = getattr(active_answer_slice, "linked_answer_review", False) is True
        exact_candidate_enabled = (
            not thorough and active_lane_profile.answer_memory_enabled
            and active_lane_profile.exact_memory_shortcut_enabled
        )
        preplan_contract_reuse_enabled = active_question_planner is not None
        exact_candidate_lookup_started_ns = perf_counter_ns()
        if exact_candidate_enabled:
            report_question_progress(
                progress,
                stage=QuestionProgressStage.checking_exact_answer,
                status=QuestionProgressStatus.started,
                safe_message="Checking for the same completed answer contract before planning.",
            )
            exact_candidate_decision = decide_exact_answer_contract_candidate(
                store=wiki,
                query=question.question,
                requested_answer_shape=requested_answer_shape,
                logical_body_id=self.logical_body_id,
                requested_answer_detail=question.answer_detail_preference.value,
                requested_answer_detail_policy_id=requested_answer_detail_policy_id,
                linked_answer_review=linked_answer_review,
                cancellation=cancellation.event,
            )
            exact_candidate_status = (
                QuestionProgressStatus.cancelled
                if exact_candidate_decision.outcome == ExactAnswerCandidateOutcome.cancelled
                else QuestionProgressStatus.completed
            )
            exact_candidate_messages = {
                ExactAnswerCandidateReason.candidate_found: (
                    "A matching answer contract was found; current sources and policies must still pass the full reuse audit."
                ),
                ExactAnswerCandidateReason.answer_detail_changed: (
                    "The wording matches a prior answer, but the requested detail changed, so a new answer must be planned."
                ),
                ExactAnswerCandidateReason.logical_body_changed: (
                    "A prior answer belongs to a different knowledge body, so it cannot skip planning."
                ),
                ExactAnswerCandidateReason.cancelled: "The exact-answer check was cancelled.",
            }
            report_question_progress(
                progress,
                stage=QuestionProgressStage.checking_exact_answer,
                status=exact_candidate_status,
                safe_message=exact_candidate_messages.get(
                    exact_candidate_decision.reason_code,
                    "No compatible exact answer contract was found; ordinary planning will continue.",
                ),
            )
        else:
            compatibility_identity = current_answer_semantics_compatibility(
                logical_body_id=self.logical_body_id,
                effective_answer_shape=requested_answer_shape,
                effective_answer_detail=question.answer_detail_preference.value,
                answer_detail_policy_id=requested_answer_detail_policy_id,
                linked_answer_review=linked_answer_review,
            )
            exact_candidate_decision = ExactAnswerCandidateDecision.create(
                outcome=ExactAnswerCandidateOutcome.not_eligible,
                reason_code=ExactAnswerCandidateReason.shortcut_disabled,
                normalized_query_digest=text_digest(normalize_query(question.question)),
                requested_answer_detail=question.answer_detail_preference.value,
                logical_body_id=self.logical_body_id,
                compatibility_identity_digest=compatibility_identity.identity_digest,
                inspected_revision_count=0,
            )
            report_question_progress(
                progress,
                stage=QuestionProgressStage.checking_exact_answer,
                status=QuestionProgressStatus.skipped,
                safe_message="Exact-answer reuse is disabled for this evidence profile.",
            )
        exact_candidate_lookup_ms = max(
            0.0,
            (perf_counter_ns() - exact_candidate_lookup_started_ns) / 1_000_000,
        )
        paragraph_bundles = (
            self.store.load_paragraph_bundles(snapshot)
            if self.retrieval_provider_factory is None
            and self.retrieval_profile.paragraph_mode != "none"
            else ()
        )

        def build_provider(
            question_plan: QuestionRequirementPlan | None,
        ) -> LocalLibraryProvider:
            from super_rag.answer_trace import trace_for

            if self.retrieval_provider_factory is not None:
                provider = cast(
                    LocalLibraryProvider,
                    self.retrieval_provider_factory(
                        snapshot=snapshot,
                        question=question,
                        question_plan=question_plan,
                        request_started_ns=question_started_ns,
                    ),
                )
                if isinstance(provider, LocalLibraryProvider):
                    if provider.caption_discovery_enabled != caption_discovery_enabled:
                        raise ValueError(
                            "retrieval provider caption-discovery mode differs from its sealed profile"
                        )
                    provider.progress = progress
                    provider.cancellation = cancellation.event
                    provider.pdf_original_fallback = self.store.pdf_original_fallback
                    if provider.learned_dense_runtime is not None:
                        provider.learned_dense_runtime = replace(
                            provider.learned_dense_runtime, cancellation=cancellation.event,
                        )
                    reranker = getattr(provider, "learned_reranker_runtime", None)
                    if reranker is not None:
                        provider.learned_reranker_runtime = replace(
                            reranker, cancellation=cancellation.event,
                        )
                    cast(_ProviderWithQATrace, provider).qa_trace = trace_for(request_id)
                return provider
            provider = LocalLibraryProvider(
                snapshot,
                top_k=question.top_k,
                profile=self.retrieval_profile,
                joint_evidence_planner=self.joint_evidence_planner,
                query_planner=self.retrieval_query_planner,
                index_cache=self.retrieval_index_cache,
                request_started_ns=question_started_ns,
                paragraph_bundles=paragraph_bundles,
                question_requirement_plan=question_plan,
                semantic_authoritative=self.semantic_pipeline_profile is not None,
                caption_discovery_enabled=caption_discovery_enabled,
                table_composite_guard=RetainedTableCompositeGuard(self.store, snapshot),
                pdf_original_fallback=self.store.pdf_original_fallback,
                progress=progress,
                cancellation=cancellation.event,
            )
            cast(_ProviderWithQATrace, provider).qa_trace = trace_for(request_id)
            return provider

        continuation_checkpoint = question.partial_continuation_checkpoint
        question_requirement_plan = question.precomputed_question_requirement_plan or (
            continuation_checkpoint.question_plan if continuation_checkpoint is not None else None
        )
        continuation_question_plan = question_requirement_plan
        preloaded_states: dict[str, CurrentSourceState] | None = None
        preplan_exact_contract_loaded = False
        exact_source_audit_ms = 0.0
        if (
            exact_candidate_enabled
            and preplan_contract_reuse_enabled
            and exact_candidate_decision.outcome == ExactAnswerCandidateOutcome.candidate_found
        ):
            exact_source_audit_started_ns = perf_counter_ns()
            try:
                preplan_provider = build_provider(None)
                preloaded_states = preplan_provider.current_source_states(
                    tenant_scope="public",
                    access_scope=tuple(sorted(allowed_access_scope)),
                )
                question_requirement_plan = load_compatible_exact_answer_contract(
                    store=wiki,
                    query=question.question,
                    requested_answer_shape=requested_answer_shape,
                    generation_id=snapshot.generation.generation_id,
                    manifest_digest=snapshot.generation.manifest_digest,
                    source_states=preloaded_states,
                    tenant_scope="public",
                    allowed_access_scope=allowed_access_scope,
                    now=_timestamp(self.now()),
                    logical_body_id=self.logical_body_id,
                    requested_answer_detail=question.answer_detail_preference.value,
                    requested_answer_detail_policy_id=requested_answer_detail_policy_id,
                    linked_answer_review=linked_answer_review,
                    graph_compatibility=lambda revision: (
                        not active_lane_profile.graph_routing_enabled
                        or graph_allows_exact_answer_reuse(
                            graph.active_snapshot(),
                            revision,
                            graph_store=graph,
                        )
                    ),
                )
                preplan_exact_contract_loaded = question_requirement_plan is not None
            except (OSError, RuntimeError, ValueError):
                question_requirement_plan = continuation_question_plan
            finally:
                exact_source_audit_ms = max(
                    0.0,
                    (perf_counter_ns() - exact_source_audit_started_ns) / 1_000_000,
                )
        planning_terminal_kind = None
        planning_terminal_message = None
        planning_terminal_diagnostic = None
        planning_required = (
            active_question_planner is not None and question_requirement_plan is None
        )
        report_question_plan(
            progress,
            plan=question_requirement_plan,
            status=(
                QuestionProgressStatus.started
                if planning_required
                else QuestionProgressStatus.skipped
            ),
            safe_message=(
                "Planning the information needed for this answer."
                if planning_required
                else (
                    (
                        "Continuing from the reviewed answer scope of a compatible prior partial run."
                        if continuation_checkpoint is not None
                        else "Loaded the reviewed answer contract from compatible verified memory."
                    )
                    if question_requirement_plan is not None
                    else "Pre-retrieval requirement planning is disabled for this profile."
                )
            ),
        )
        if planning_required:
            try:
                structure_records: tuple[StructureDiscoveryRecord, ...] = ()
                classify = getattr(active_question_planner, "classify", None)
                classification = (
                    classify(user_query=question.question) if callable(classify) else None
                )
                if classification is not None and classification.structure_discovery_permitted:
                    report_question_progress(
                        progress,
                        stage=QuestionProgressStage.discovering_structure,
                        status=QuestionProgressStatus.started,
                        safe_message="Finding relevant titles and sections in the pinned corpus.",
                    )
                    structure_records = discover_structure_records(
                        snapshot=snapshot,
                        user_query=question.question,
                        allowed_access_scope=allowed_access_scope,
                        limit=12,
                    )
                    report_question_progress(
                        progress,
                        stage=QuestionProgressStage.discovering_structure,
                        status=QuestionProgressStatus.completed,
                        safe_message=(
                            f"Found {len(structure_records)} relevant structure records."
                        ),
                    )
                elif isinstance(active_question_planner, SemanticQuestionPlanner):
                    report_question_progress(
                        progress,
                        stage=QuestionProgressStage.discovering_structure,
                        status=QuestionProgressStatus.started,
                        safe_message="Finding bounded document titles and sections for retrieval planning.",
                    )
                    structure_records = discover_structure_records(
                        snapshot=snapshot,
                        user_query=question.question,
                        allowed_access_scope=allowed_access_scope,
                        limit=12,
                    )
                    report_question_progress(
                        progress,
                        stage=QuestionProgressStage.discovering_structure,
                        status=QuestionProgressStatus.completed,
                        safe_message=(
                            f"Found {len(structure_records)} authenticated structure records."
                        ),
                    )
                else:
                    report_question_progress(
                        progress,
                        stage=QuestionProgressStage.discovering_structure,
                        status=QuestionProgressStatus.skipped,
                        safe_message="Structure discovery is not needed for this question.",
                    )
                if isinstance(active_question_planner, SemanticQuestionPlanner):
                    question_requirement_plan = plan_reviewed_question(
                        active_question_planner,
                        progress=progress,
                        user_query=question.question,
                        request_id=request_id,
                        structure_records=structure_records,
                        corpus_document_names=tuple(
                            document.original_name for document in snapshot.documents
                        ),
                        corpus_document_ids=tuple(
                            document.document_id for document in snapshot.documents
                        ),
                        requested_answer_detail=question.answer_detail_preference,
                    )
                    report_question_progress(
                        progress,
                        stage=QuestionProgressStage.reviewing_answer_contract,
                        status=QuestionProgressStatus.completed,
                        safe_message=("The reviewed answer contract is bound to this question."),
                    )
                else:
                    assert active_question_planner is not None
                    question_requirement_plan = active_question_planner.plan(
                        user_query=question.question,
                        structure_records=structure_records,
                    )
            except QuestionPlanContractError as exc:
                planning_terminal_kind = TerminalOutcomeKind.internal_error
                planning_terminal_message = (
                    "Question planning could not produce a valid query-bound plan after "
                    "one bounded repair. No sources were retrieved."
                )
                planning_terminal_diagnostic = f"planning_contract_repair_exhausted: {exc.code}"
            except QueryClarificationRequiredError as exc:
                planning_terminal_kind = TerminalOutcomeKind.clarification_required
                planning_terminal_message = str(exc)
            except SemanticCancellationError:
                planning_terminal_kind = TerminalOutcomeKind.cancelled
                planning_terminal_message = "The question was cancelled during planning."
            except SemanticInvalidOutputError as exc:
                planning_terminal_kind = TerminalOutcomeKind.provider_unavailable
                planning_terminal_message = (
                    "Question planning returned invalid structured output after one bounded "
                    "repair. No sources were retrieved."
                )
                planning_terminal_diagnostic = (
                    f"planning_invalid_output_exhausted: {type(exc).__name__}"
                )
            except TimeoutError as exc:
                planning_terminal_kind = TerminalOutcomeKind.timeout
                planning_terminal_message = "Question planning timed out before source retrieval."
                planning_terminal_diagnostic = f"planning_timeout: {type(exc).__name__}"
            except SemanticProviderUnavailableError as exc:
                planning_terminal_kind = TerminalOutcomeKind.provider_unavailable
                planning_terminal_message = (
                    "The question-planning provider was unavailable before source retrieval."
                )
                planning_terminal_diagnostic = (
                    f"planning_provider_unavailable: {type(exc).__name__}"
                )
            except Exception as exc:
                planning_terminal_kind = TerminalOutcomeKind.provider_unavailable
                planning_terminal_message = (
                    "Question planning was unavailable before source retrieval."
                )
                planning_terminal_diagnostic = (f"{type(exc).__name__}: {exc}")[:1_000]
            report_question_plan(
                progress,
                plan=question_requirement_plan,
                status=QuestionProgressStatus.completed,
            )
        if (
            question_requirement_plan is not None
            and semantic_session is not None
            and semantic_session.profile.answer_detail_policy_bundle is not None
        ):
            detail_policy = semantic_session.profile.answer_detail_policy_bundle.policy_for(
                question_requirement_plan.effective_answer_detail
                or question.answer_detail_preference
            )
            disclosure_decision = decide_remote_context_disclosure(
                request_id=request_id,
                modes=question_requirement_plan.adaptive_context_modes,
                access_scopes=allowed_access_scope,
                requested_characters=detail_policy.maximum_reader_context_characters,
                policy=(
                    semantic_session.profile.answer_detail_policy_bundle.remote_context_disclosure
                ),
            )
            if disclosure_decision.disposition == ContextBudgetDisposition.rejected:
                planning_terminal_kind = TerminalOutcomeKind.security_blocked
                planning_terminal_message = (
                    "The requested source-reading scope is not permitted by the active "
                    "remote-content policy. No source content was transmitted."
                )
                planning_terminal_diagnostic = disclosure_decision.reason_code
            elif question_requirement_plan.adaptive_context_modes:
                scope_names = {
                    AdaptiveContextMode.section_complete: "a complete section",
                    AdaptiveContextMode.document_complete: "a complete document",
                    AdaptiveContextMode.multi_scope: "several source scopes",
                    AdaptiveContextMode.structural_neighborhood: "structural neighbours",
                    AdaptiveContextMode.focused_passages: "focused passages",
                }
                readable = ", ".join(
                    scope_names[mode] for mode in question_requirement_plan.adaptive_context_modes
                )
                report_question_progress(
                    progress,
                    stage=QuestionProgressStage.planning_requirements,
                    status=QuestionProgressStatus.completed,
                    safe_message=f"The reviewed plan will read {readable} within policy bounds.",
                )
        navigation_ids = (
            frozenset(question_requirement_plan.adaptive_context_document_ids)
            & frozenset(document.document_id for document in snapshot.documents)
            if question_requirement_plan is not None
            and allowed_access_scope == frozenset({"public"})
            else frozenset()
        )
        runner_request = RunnerRequest(
            request_id=request_id,
            user_query=question.question,
            generation=snapshot.generation,
            budget=execution_policy.budget if execution_policy else self.request_budget,
            allow_search_shortcuts=not thorough,
            passage_informed_search=bool(execution_policy and execution_policy.passage_informed_search),
            passage_fresh_enabled=active_lane_profile.fresh_retrieval_enabled,
            passage_evidence_limit=active_lane_profile.final_evidence_limit,
            configured_settings=(
                {"chat_execution_policy": execution_policy.model_dump(mode="json")}
                if execution_policy else {}
            ),
            question_requirement_plan=question_requirement_plan,
            authenticated_navigation_document_ids=navigation_ids,
            navigation_generation_id=(snapshot.generation.generation_id if navigation_ids else None),
            allowed_access_scope=allowed_access_scope,
            pinned_scope_digest=pinned_scope_digest,
            planning_terminal_kind=planning_terminal_kind,
            planning_terminal_message=planning_terminal_message,
            planning_terminal_diagnostic=planning_terminal_diagnostic,
            minimum_query_term_overlap=(0.0 if self.semantic_pipeline_profile is not None else 0.2),
            reader_profile_id=(
                self.semantic_pipeline_profile.profile_id
                if self.semantic_pipeline_profile is not None
                else "reader:deterministic-extractive.v1"
            ),
            semantic_pipeline_profile_id=(
                self.semantic_pipeline_profile.profile_id
                if self.semantic_pipeline_profile is not None
                else None
            ),
            context_disclosure_policy_digest=(
                canonical_digest(
                    semantic_session.profile.answer_detail_policy_bundle.remote_context_disclosure
                )
                if semantic_session is not None
                and semantic_session.profile.answer_detail_policy_bundle is not None
                else None
            ),
            provider_identity_digest=(
                canonical_digest(semantic_session.profile.execution_identity)
                if semantic_session is not None
                else None
            ),
            maximum_decomposed_scopes=(
                semantic_session.profile.answer_detail_policy_bundle.policy_for(
                    question_requirement_plan.effective_answer_detail
                    or question.answer_detail_preference
                ).maximum_decomposed_scopes
                if semantic_session is not None
                and semantic_session.profile.answer_detail_policy_bundle is not None
                and question_requirement_plan is not None
                else 1
            ),
            semantic_authoritative=self.semantic_pipeline_profile is not None,
            allow_qualified_unresolved_answers=(
                semantic_session.profile.qualified_unresolved_answers_enabled
                if semantic_session is not None
                else False
            ),
            semantic_concurrency_policy=(
                semantic_session.profile.concurrency_policy
                if semantic_session is not None
                else None
            ),
            semantic_concurrency_limit=self.semantic_concurrency_limit,
            cancellation=cancellation,
        )
        from super_rag.answer_trace import trace_for

        qa_trace = trace_for(request_id)
        if qa_trace is not None:
            qa_trace.record(
                "question_decomposition",
                "Validated question requirements and retrieval obligations",
                (
                    question_requirement_plan.model_dump_json(indent=2)
                    if question_requirement_plan is not None
                    else f"Planning ended before a valid contract: {planning_terminal_kind}"
                ),
            )
        provider: LocalLibraryProvider | None = None
        hierarchical_bridge: OrdinaryHierarchicalAnswerBridge | None = None
        hierarchical_modes = {
            AdaptiveContextMode.document_complete,
            AdaptiveContextMode.multi_scope,
        }
        hierarchical_eligible = bool(
            self.ordinary_hierarchical_executor is not None
            and question_requirement_plan is not None
            # A compatible exact contract has already passed the current-source audit.
            # Running hierarchical reading here would perform fresh retrieval before
            # the Wiki coordinator can release that verified answer.
            and not preplan_exact_contract_loaded
            and planning_terminal_kind is None
            and semantic_session is not None
            and active_answer_slice is not None
            and hierarchical_modes.intersection(question_requirement_plan.adaptive_context_modes)
        )
        if hierarchical_eligible:
            assert self.ordinary_hierarchical_executor is not None
            assert question_requirement_plan is not None
            assert semantic_session is not None
            assert active_answer_slice is not None
            focused_provider = build_provider(None)
            try:
                baseline_observation = focused_provider.retrieve(
                    question.question,
                    generation=snapshot.generation,
                )
                hierarchical_bridge = self.ordinary_hierarchical_executor(
                    OrdinaryHierarchicalQuestionContext(
                        snapshot=snapshot,
                        question=question,
                        question_plan=question_requirement_plan,
                        request_id=request_id,
                        allowed_access_scope=allowed_access_scope,
                        pinned_scope_digest=pinned_scope_digest,
                        baseline_observation=baseline_observation,
                        semantic_runtime=semantic_session.runtime,
                        answer_slice=active_answer_slice,
                        cancellation=cancellation,
                        progress=progress,
                    )
                )
            except (OSError, RuntimeError, TypeError, ValueError):
                LOGGER.exception("ordinary hierarchical request path failed")
                hierarchical_bridge = None
                report_question_progress(
                    progress,
                    stage=QuestionProgressStage.choosing_reading_strategy,
                    status=QuestionProgressStatus.failed,
                    safe_message=(
                        "Document reading was unavailable, so the protected focused "
                        "answer path is continuing."
                    ),
                )
            if hierarchical_bridge is not None:
                provider = focused_provider
        if provider is None:
            provider = build_provider(question_requirement_plan)
        states: dict[str, CurrentSourceState] | None = preloaded_states
        continuation_states: tuple[CurrentSourceState, ...] = ()
        invalidated_continuation_evidence_count = 0
        if continuation_checkpoint is not None:
            if states is None:
                states = provider.current_source_states(
                    tenant_scope="public",
                    access_scope=tuple(sorted(allowed_access_scope)),
                )
            retained_states: list[CurrentSourceState] = []
            for binding in continuation_checkpoint.evidence_bindings:
                state = states.get(binding.source_leaf_id)
                if (
                    state is not None
                    and not state.withdrawn
                    and not state.licence_expired
                    and not state.legal_deletion
                    and not state.quarantined
                    and state.source_leaf.evidence_id == binding.evidence_id
                    and state.source_leaf.document_id == binding.document_id
                    and state.source_leaf.content_digest == binding.content_digest
                ):
                    retained_states.append(state)
                else:
                    invalidated_continuation_evidence_count += 1
            continuation_states = tuple(retained_states)

        hierarchical_provider: _PreservedHierarchicalEvidenceProvider | None = None
        if hierarchical_bridge is not None:
            if states is None:
                states = provider.current_source_states(
                    tenant_scope="public",
                    access_scope=tuple(sorted(allowed_access_scope)),
                )
            hierarchical_provider = _PreservedHierarchicalEvidenceProvider(
                _preserved_hierarchical_observation(hierarchical_bridge, states),
                reference_owner=provider,
            )

        def resolve_sources(
            generation: GenerationRef,
            tenant: str,
            access: frozenset[str],
        ) -> dict[str, CurrentSourceState]:
            nonlocal states
            if generation != snapshot.generation:
                raise ValueError("source resolution crossed the pinned corpus generation")
            if tenant != "public" or access != allowed_access_scope:
                raise ValueError("source resolution crossed the pinned access scope")
            if states is None:
                states = provider.current_source_states(
                    tenant_scope=tenant,
                    access_scope=tuple(sorted(access)),
                )
            return states

        referenced_figure_dispatcher: ReferencedFigureDispatcher | None = None
        referenced_figure_trace_sink = (
            AnswerTraceReferencedFigureLifecycleSink(qa_trace)
            if qa_trace is not None
            else None
        )
        if (
            semantic_session is not None
            and semantic_session.profile.profile_id
            in {
                CODEX_SEMANTIC_PROFILE_V81_ID,
                CODEX_SEMANTIC_PROFILE_V82_ID,
                CODEX_SEMANTIC_PROFILE_V83_ID,
                CODEX_SEMANTIC_PROFILE_V84_ID,
                CODEX_SEMANTIC_PROFILE_V85_ID,
                CODEX_SEMANTIC_PROFILE_V86_ID,
                CODEX_SEMANTIC_PROFILE_V87_ID,
            }
        ):
            if not isinstance(provider, LocalLibraryProvider):
                raise ValueError(
                    "semantic referenced-figure dispatch requires a local library provider"
                )

            def resolve_referenced_figure_roster(
                *,
                authorized_document_raw_digests: frozenset[str],
                allowed_access_classes: frozenset[AccessClass],
                allowed_access_scope: frozenset[str],
            ) -> tuple[RawFigureReferenceResolution, ...]:
                return provider.resolve_raw_figure_reference_roster(
                    authorized_document_raw_digests=authorized_document_raw_digests,
                    allowed_access_classes=allowed_access_classes,
                    allowed_access_scope=allowed_access_scope,
                    figure_target_resolver=self.store.resolve_marker_figure_target,
                    figure_asset_resolver=self.store.resolve_marker_figure_asset,
                )

            def resolve_caption_discovery_roster(
                *,
                authorized_document_raw_digests: frozenset[str],
                allowed_access_classes: frozenset[AccessClass],
                allowed_access_scope: frozenset[str],
            ) -> tuple[CaptionDiscoveryResolution, ...]:
                return provider.resolve_caption_discovery_roster(
                    authorized_document_raw_digests=authorized_document_raw_digests,
                    allowed_access_classes=allowed_access_classes,
                    allowed_access_scope=allowed_access_scope,
                    figure_target_resolver=self.store.resolve_marker_figure_target,
                    figure_asset_resolver=self.store.resolve_marker_figure_asset,
                )

            referenced_figure_dispatcher = build_referenced_figure_dispatcher(
                semantic_session,
                figure_image_budget=figure_image_budget,
                figure_selection_contract_version=figure_selection_contract_version,
                authorized_document_raw_digests=self.authorized_figure_document_raw_digests,
                resolve_referenced_figure_roster=resolve_referenced_figure_roster,
                resolve_caption_discovery_roster=resolve_caption_discovery_roster,
                asset_revalidator=self.store.resolve_marker_figure_asset,
                zero_image_budget_trace=provider.record_zero_budget_figure_asset_resolution,
                qa_trace=qa_trace,
            )

        coordinator = WikiMemoryCoordinator(
            store=wiki,
            corpus_providers=(
                cast(
                    RuntimeRetrievalProvider,
                    hierarchical_provider if hierarchical_provider is not None else provider,
                ),
            ),
            source_resolver=CallableSourceResolver(resolve_sources),
            now=lambda: _timestamp(self.now()),
            graph_store=graph,
            evidence_lane_profile=active_lane_profile,
            library_namespace=self.library_namespace,
            logical_body_id=self.logical_body_id,
            follow_up_proposer=active_follow_up_proposer,
            semantic_sufficiency_assessor=active_sufficiency_assessor,
            semantic_answer_reviewer=self.semantic_answer_reviewer,
            answer_repairer=self.answer_repairer,
            reader_variant=self.reader_variant,
            semantic_requirement_grounder=self.semantic_requirement_grounder,
            semantic_answer_slice=active_answer_slice,
            progress=progress,
            structural_recovery_policy=(self.retrieval_profile.structural_recovery_policy),
            reference_traversal_policy=(self.retrieval_profile.reference_traversal_policy),
            semantic_reference_resolver=active_reference_resolver,
            referenced_figure_dispatcher=referenced_figure_dispatcher,
            referenced_figure_trace_sink=referenced_figure_trace_sink,
            partial_continuation_states=continuation_states,
            semantic_candidate_selector=(
                WikiEmbeddingCandidateSelector(provider.learned_dense_runtime)
                if isinstance(provider, LocalLibraryProvider)
                and provider.learned_dense_runtime is not None
                else None
            ),
            query_relationship_classifier=(
                SemanticWikiQueryRelationshipClassifier(
                    semantic_session.runtime,
                    cancellation=cancellation.event,
                )
                if semantic_session is not None
                and SemanticTaskKind.reuse_equivalence in semantic_session.runtime.registrations
                else None
            ),
        )
        if hierarchical_bridge is not None:
            memory_result = coordinator.run_preserved_fresh_answer(
                runner_request,
                semantic_answer=hierarchical_bridge.semantic_answer,
                semantic_evidence_id_by_alias=(hierarchical_bridge.semantic_evidence_id_by_alias),
                allowed_access_scope=allowed_access_scope,
                requested_answer_shape=requested_answer_shape,
                requested_answer_detail=question.answer_detail_preference.value,
            )
        else:
            memory_result = coordinator.run(
                runner_request,
                allowed_access_scope=allowed_access_scope,
                requested_answer_shape=requested_answer_shape,
                requested_answer_detail=question.answer_detail_preference.value,
            )
        run = memory_result.run
        passage_record = passage_review.receipt(
            execution_policy, run.provider_diagnostics.get("passage_search"),
            memory_result.released_outcome.evidence_ids, preserved=memory_result.exact_memory_shortcut_used,
            answer_released=bool(memory_result.released_outcome.answer_text),
        )
        if qa_trace is not None:
            if passage_record:
                qa_trace.record("retrieval_queries", "Passage-informed search", json.dumps(passage_record))
            qa_trace.record(
                "evidence_assessment",
                "Sufficiency and admission diagnostics",
                json.dumps(
                    {
                        "sufficiency_decision": run.provider_diagnostics.get(
                            "sufficiency_decision"
                        ),
                        "admitted_evidence_ids": run.admitted_evidence_ids,
                        "candidate_count": len(run.candidates),
                    },
                    indent=2,
                    ensure_ascii=False,
                    default=str,
                ),
            )
            if run.semantic_answer is not None:
                qa_trace.record(
                    "quality_checks",
                    "Final factual and usefulness reviews",
                    json.dumps(
                        {
                            "factual_review": (
                                run.semantic_answer.factual_review.model_dump(mode="json")
                            ),
                            "usefulness_review": (
                                run.semantic_answer.usefulness_review.model_dump(mode="json")
                            ),
                            "audit_passed": run.semantic_answer.audit_passed,
                            "shortfalls": [
                                item.model_dump(mode="json")
                                for item in run.semantic_answer.shortfalls
                            ],
                        },
                        indent=2,
                        ensure_ascii=False,
                    ),
                )
            qa_trace.record(
                "execution_log",
                "Runner transitions and decisions",
                json.dumps(
                    {
                        "events": [item.model_dump(mode="json") for item in run.events],
                        "terminal_outcome": memory_result.released_outcome.model_dump(mode="json"),
                    },
                    indent=2,
                    ensure_ascii=False,
                    default=str,
                ),
            )
        released_outcome = memory_result.released_outcome
        answer = released_outcome.answer_text or ""
        expected_passed = (
            all(term.casefold() in answer.casefold() for term in question.expected_answer_terms)
            if question.expected_answer_terms
            else None
        )
        admission_status = "not_eligible"
        revision_id: str | None = None
        graph_publication_status = "not_requested"
        graph_successor_generation_id: str | None = None
        report_question_progress(
            progress,
            stage=QuestionProgressStage.publishing_memory,
            status=QuestionProgressStatus.started,
            safe_message="Checking whether this verified answer should update local memory.",
        )
        if memory_result.exact_memory_shortcut_used and released_outcome.kind in {
            TerminalOutcomeKind.completed,
            TerminalOutcomeKind.partial_answer,
        }:
            admission_status = "already_in_wiki"
            revision_id = (
                memory_result.selected_revision.revision_id
                if memory_result.selected_revision is not None
                else None
            )
        elif (
            not memory_result.exact_memory_shortcut_used
            and released_outcome.kind == TerminalOutcomeKind.completed
            and expected_passed is not False
            and (
                memory_result.answer_memory_mutation_allowed
                or self.verified_admission_observer is not None
            )
        ):
            verified_at = (
                _datetime_from_timestamp(durable_publication_runner.stable_timestamp())
                if durable_publication_runner is not None
                else self.now()
            )
            verified_at_text = _timestamp(verified_at)
            try:
                bundle = admit_verified_answer(
                    result=run,
                    title=question.wiki_title,
                    tenant_scope="public",
                    access_scope=("public",),
                    verified_at=verified_at_text,
                    expires_at=_timestamp(verified_at + timedelta(days=365)),
                    retention_policy=WikiRetentionPolicy(),
                    answer_shape=requested_answer_shape,
                    semantic_pipeline_profile_digest=(
                        semantic_session.profile.profile_digest
                        if semantic_session is not None
                        else None
                    ),
                    integrated_profile_digest=(
                        self.integrated_profile.profile_digest
                        if semantic_session is not None and self.integrated_profile is not None
                        else None
                    ),
                    answer_contract_planner_prompt_version=(answer_contract_prompt_version),
                    logical_body_id=self.logical_body_id,
                    knowledge_body_provenance=(
                        self.knowledge_body_provenance_provider()
                        if self.knowledge_body_provenance_provider is not None
                        else None
                    ),
                )
            except (KeyError, ValueError) as exc:
                # The verified response is the primary user-facing result. A malformed
                # optional memory projection must be visible in local logs and rejected
                # from memory, but it must not erase the already reviewed answer.
                LOGGER.exception("verified answer could not be projected into local memory")
                failure_reason = f"memory_projection_failed:{type(exc).__name__}"
                originating_request_id = (
                    run.canonical_run.request.request_id
                    if run.canonical_run is not None
                    else run.terminal_outcome.request_id
                )
                bundle = WikiAdmissionBundle(
                    decision=WikiAdmissionDecision(
                        decision_id=(
                            "wiki-decision:"
                            + canonical_digest(
                                {
                                    "request_id": originating_request_id,
                                    "reason": failure_reason,
                                    "decided_at": verified_at_text,
                                }
                            ).removeprefix("sha256:")[:32]
                        ),
                        status=WikiAdmissionStatus.rejected,
                        originating_request_id=originating_request_id,
                        reasons=[failure_reason],
                        policy_version=WikiRetentionPolicy().policy_version,
                        decided_at=verified_at_text,
                    )
                )
            admission_status = bundle.decision.status.value
            if self.verified_admission_observer is not None:
                self.verified_admission_observer(bundle)
            if (
                bundle.decision.status == WikiAdmissionStatus.accepted
                and memory_result.answer_memory_mutation_allowed
            ):
                revision_id = bundle.decision.revision_id
                publication_time = _timestamp(verified_at)
                wiki_receipt = canonical_digest(
                    {
                        "effect_kind": ApplicationEffectKind.wiki_publication.value,
                        "revision_id": revision_id,
                        "entry_id": (
                            bundle.revision.entry_id if bundle.revision is not None else None
                        ),
                    }
                )

                def publish_wiki() -> str:
                    self._publish_wiki_bundle(
                        wiki,
                        bundle,
                        actor=selected_run_id,
                        created_at=publication_time,
                    )
                    return wiki_receipt

                def reconcile_wiki() -> str | None:
                    active_generation = wiki.active_generation_id()
                    if active_generation is not None and revision_id is not None:
                        manifest = wiki.load_manifest(active_generation)
                        if revision_id in {
                            item
                            for history in manifest.entry_revision_history.values()
                            for item in history
                        }:
                            return wiki_receipt
                    return publish_wiki()

                if durable_publication_runner is not None:
                    durable_publication_runner.apply(
                        effect_kind=ApplicationEffectKind.wiki_publication,
                        effect_ordinal=1,
                        payload=canonical_json_bytes(bundle),
                        payload_schema_id="ragi-wiki-admission-bundle.v1",
                        apply_effect=publish_wiki,
                        reconcile_effect=reconcile_wiki,
                    )
                else:
                    publish_wiki()
                if (
                    bundle.revision is not None
                    and memory_result.graph_mutation_allowed
                    and active_lane_profile.graph_routing_enabled
                ):
                    graph_revision = bundle.revision
                    graph_source_leaves = _graph_publication_source_leaves(
                        run,
                        states
                        if states is not None
                        else resolve_sources(snapshot.generation, "public", allowed_access_scope),
                    )
                    contributing_seeds = (
                        memory_result.graph_traversal.contributing_seed_ids_by_leaf
                        if memory_result.graph_traversal is not None
                        else {}
                    )
                    routing_safety_scope = memory_result.routing_safety_scope
                    if routing_safety_scope is None:
                        raise ValueError("graph publication requires a routing safety scope")
                    graph_payload = canonical_json_bytes(
                        {
                            "revision": graph_revision.model_dump(mode="json"),
                            "source_leaves": [
                                leaf.model_dump(mode="json") for leaf in graph_source_leaves
                            ],
                            "profile": active_lane_profile.model_dump(mode="json"),
                            "library_namespace": self.library_namespace,
                            "request_constraints_digest": (
                                memory_result.request_constraints_digest
                            ),
                            "routing_safety_scope": routing_safety_scope.model_dump(mode="json"),
                            "pinned_graph_generation_id": (
                                memory_result.pinned_graph_generation_id
                            ),
                            "contributing_seed_ids_by_leaf": contributing_seeds,
                            "created_at": publication_time,
                            "actor": selected_run_id,
                        }
                    )
                    graph_receipt = canonical_digest(
                        {
                            "effect_kind": (ApplicationEffectKind.question_graph_publication.value),
                            "revision_id": graph_revision.revision_id,
                            "payload_digest": text_digest(graph_payload.decode("utf-8")),
                        }
                    )

                    def publish_graph() -> str:
                        nonlocal graph_successor_generation_id
                        successor = graph.publish_answer(
                            revision=graph_revision,
                            source_leaves=graph_source_leaves,
                            profile=active_lane_profile,
                            library_namespace=self.library_namespace,
                            request_constraints_digest=(memory_result.request_constraints_digest),
                            routing_safety_scope=routing_safety_scope,
                            pinned_graph_generation_id=(memory_result.pinned_graph_generation_id),
                            contributing_seed_ids_by_leaf=contributing_seeds,
                            created_at=publication_time,
                            actor=selected_run_id,
                        )
                        graph_successor_generation_id = successor.generation_id
                        return graph_receipt

                    def reconcile_graph() -> str | None:
                        nonlocal graph_successor_generation_id
                        active = graph.active_snapshot()
                        if active is not None:
                            published_node = next(
                                (
                                    item
                                    for item in active.nodes
                                    if item.active_revision_id == graph_revision.revision_id
                                ),
                                None,
                            )
                            audit = next(
                                (
                                    item
                                    for item in active.answer_audits
                                    if item.revision_id == graph_revision.revision_id
                                ),
                                None,
                            )
                            if (
                                audit is not None
                                and published_node is not None
                                and published_node.routing_safety_scope == routing_safety_scope
                                and audit.evidence_lane_profile_id == active_lane_profile.profile_id
                                and tuple(audit.final_used_source_leaf_ids)
                                == tuple(
                                    binding.source_leaf_id
                                    for binding in graph_revision.citation_bindings
                                )
                            ):
                                graph_successor_generation_id = active.generation_id
                                return graph_receipt
                        return publish_graph()

                    try:
                        if durable_publication_runner is not None:
                            durable_publication_runner.apply(
                                effect_kind=(ApplicationEffectKind.question_graph_publication),
                                effect_ordinal=1,
                                payload=graph_payload,
                                payload_schema_id="ragi-question-graph-effect.v1",
                                prerequisite_effect_digests=(
                                    durable_publication_runner.applied_receipt_digests()
                                ),
                                critical=False,
                                apply_effect=publish_graph,
                                reconcile_effect=reconcile_graph,
                            )
                        else:
                            publish_graph()
                        graph_publication_status = "published"
                    except (OSError, RuntimeError, ValueError) as exc:
                        graph_publication_status = f"failed:{type(exc).__name__}"
            elif bundle.decision.status == WikiAdmissionStatus.accepted:
                admission_status = "deferred_verified"
        elif expected_passed is False:
            admission_status = "evaluation_failed"
        memory_updated = admission_status == WikiAdmissionStatus.accepted.value
        completed_memory_used = admission_status == "already_in_wiki"
        partial_working_state = released_outcome.kind == TerminalOutcomeKind.partial_answer
        report_question_progress(
            progress,
            stage=QuestionProgressStage.publishing_memory,
            status=(
                QuestionProgressStatus.completed
                if memory_updated or completed_memory_used or partial_working_state
                else QuestionProgressStatus.skipped
            ),
            safe_message=(
                "Saved the verified answer to local memory."
                if memory_updated
                else "Used a current verified answer already held in local memory."
                if completed_memory_used
                else (
                    "Verified answer memory was not updated; RAGI will seal reusable "
                    "partial working state after durable chat finalization."
                )
                if partial_working_state
                else "This result was not eligible for a verified memory update."
            ),
        )
        limitations: tuple[str, ...] = ()
        evidence_limitations: tuple[str, ...] = ()
        processing_notes: tuple[str, ...] = ()
        answer_shortfalls: tuple[QuestionAnswerShortfall, ...] = ()
        release_checkpoint_digest: str | None = None
        checkpoint_recovery_decision = None
        if run.semantic_answer is not None:
            evidence_limitations = run.semantic_answer.evidence_limitations
            limitations = evidence_limitations
            processing_notes = run.semantic_answer.processing_notes
            answer_shortfalls = tuple(
                QuestionAnswerShortfall.model_validate(item.model_dump(mode="json"))
                for item in run.semantic_answer.shortfalls
            )
            release_checkpoint_digest = run.semantic_answer.release_checkpoint_digest
            checkpoint_recovery_decision = run.semantic_answer.checkpoint_recovery_decision
        elif run.final_answer_artifacts is not None and run.verified_claim_graph is not None:
            claims = {claim.claim_id: claim.text for claim in run.verified_claim_graph.claims}
            limitations = tuple(
                claims[claim_id]
                for claim_id in run.final_answer_artifacts.answer_plan.limitation_claim_ids
                if claim_id in claims
            )
            evidence_limitations = limitations
        sufficiency = run.provider_diagnostics.get("sufficiency_decision")
        sufficiency_record = sufficiency if isinstance(sufficiency, dict) else {}
        if run.semantic_answer is None:
            finding_records = sufficiency_record.get("requirement_findings")
            findings = finding_records if isinstance(finding_records, list) else []
            evidence_limitations = merge_evidence_limitations(
                evidence_limitations,
                (
                    gap.strip()
                    for finding in findings
                    if isinstance(finding, dict)
                    for gap in (finding.get("gap_description"),)
                    if isinstance(gap, str) and gap.strip()
                ),
                maximum_items=500,
            )
            # Unassigned claims say nothing about whether the sources themselves
            # are sufficient. Preserve actual gaps, never prior assessment codes.
            describe_insufficiency = (
                released_outcome.kind == TerminalOutcomeKind.insufficient_evidence
                and run.provider_diagnostics.get("semantic_answer_rejection_code") != "no_claim_for_requirement"
            )
            if not evidence_limitations and describe_insufficiency:
                reason_records = sufficiency_record.get("reasons")
                reasons = reason_records if isinstance(reason_records, list) else []
                evidence_limitations = tuple(
                    dict.fromkeys(
                        reason.strip()
                        for reason in reasons
                        if isinstance(reason, str) and reason.strip()
                    )
                )
            if not evidence_limitations and describe_insufficiency:
                evidence_limitations = _planned_requirement_limitations(
                    run.question_requirement_plan
                )
            if not evidence_limitations and describe_insufficiency:
                evidence_limitations = (
                    "The admitted sources did not contain enough relevant support "
                    "to answer this question safely.",
                )
            limitations = evidence_limitations
            if released_outcome.kind in {
                TerminalOutcomeKind.processing_limited,
                TerminalOutcomeKind.provider_unavailable,
                TerminalOutcomeKind.timeout,
                TerminalOutcomeKind.internal_error,
            }:
                note = (released_outcome.user_message or "").strip()
                if note:
                    processing_notes = (note,)
        if completed_memory_used and (
            memory_limits := memory_result.released_memory_limitations(released_outcome)
        ):
            evidence_limitations = merge_evidence_limitations(
                memory_limits,
                evidence_limitations,
                maximum_items=500,
            )
            limitations = evidence_limitations
        question_contract = run.question_requirement_plan
        material_requirement_count, covered_requirement_count = _requirement_coverage_counts(
            run.provider_diagnostics, question_contract,
        )
        semantic_answer_review = (
            run.semantic_answer.usefulness_review.action
            if run.semantic_answer is not None
            else None
        )
        structural_recovery = _question_structural_recovery_observation(run.provider_diagnostics)
        learned_retrieval = _question_learned_retrieval_observation(run.provider_diagnostics)
        total_latency_ms = (perf_counter_ns() - question_started_ns) / 1_000_000
        provider_performance = provider.performance_observation()
        component_calls_after = tuple(
            _component_call_count(component) for component in semantic_components
        )
        semantic_model_call_breakdown = _model_call_deltas(
            semantic_component_names,
            component_calls_before,
            component_calls_after,
        )
        retrieval_query_planner_calls = int(
            provider_performance["retrieval_query_planner_calls"] or 0
        )
        retrieval_evidence_planner_calls = int(
            provider_performance["retrieval_evidence_planner_calls"] or 0
        )
        model_call_breakdown = {
            "retrieval_query_planner": retrieval_query_planner_calls,
            "retrieval_evidence_planner": retrieval_evidence_planner_calls,
            **semantic_model_call_breakdown,
        }
        semantic_answer_diagnostics = run.provider_diagnostics.get("semantic_answer")
        semantic_call_records = tuple(
            getattr(semantic_session.runtime.call_record_sink, "records", ())
            if semantic_session is not None
            else ()
        )
        if not semantic_call_records and isinstance(semantic_answer_diagnostics, dict):
            diagnostic_records = semantic_answer_diagnostics.get("call_records")
            if isinstance(diagnostic_records, list):
                semantic_call_records = tuple(
                    SemanticCallRecord.model_validate(record)
                    for record in diagnostic_records
                    if isinstance(record, dict)
                )
        semantic_decision_records: tuple[SemanticDecisionRecord, ...] = ()
        if isinstance(semantic_answer_diagnostics, dict):
            diagnostic_decisions = semantic_answer_diagnostics.get("decision_records")
            if isinstance(diagnostic_decisions, list):
                semantic_decision_records = tuple(
                    SemanticDecisionRecord.model_validate(record)
                    for record in diagnostic_decisions
                    if isinstance(record, dict)
                )
        semantic_failure_codes: dict[str, int] = {}
        for record in semantic_call_records:
            if record.failure_code:
                semantic_failure_codes[record.failure_code] = (
                    semantic_failure_codes.get(record.failure_code, 0) + 1
                )
        if semantic_call_records:
            task_counts: dict[str, int] = {}
            for record in semantic_call_records:
                if record.completed and record.provider_call:
                    task_kind = record.task_kind.value
                    task_counts[task_kind] = task_counts.get(task_kind, 0) + 1
            model_call_breakdown = {
                "retrieval_query_planner": retrieval_query_planner_calls,
                "retrieval_evidence_planner": retrieval_evidence_planner_calls,
                **{f"semantic_{key}": value for key, value in sorted(task_counts.items())},
            }
        elif isinstance(semantic_answer_diagnostics, dict):
            diagnostic_task_counts: dict[str, int] = {}
            records = semantic_answer_diagnostics.get("call_records")
            if isinstance(records, list):
                for record in records:
                    if (
                        not isinstance(record, dict)
                        or not record.get("completed")
                        or record.get("provider_call", True) is False
                    ):
                        continue
                    task_kind = record.get("task_kind")
                    if isinstance(task_kind, str):
                        diagnostic_task_counts[task_kind] = (
                            diagnostic_task_counts.get(task_kind, 0) + 1
                        )
            model_call_breakdown = {
                "retrieval_query_planner": retrieval_query_planner_calls,
                "retrieval_evidence_planner": retrieval_evidence_planner_calls,
                **{
                    f"semantic_{key}": value
                    for key, value in sorted(diagnostic_task_counts.items())
                },
            }
        retrieval_planner_calls = retrieval_query_planner_calls + retrieval_evidence_planner_calls
        index_build_ms = float(provider_performance["index_build_ms"] or 0.0)
        retrieval_latency_ms = float(provider_performance["retrieval_latency_ms"] or 0.0)
        context_chars = (
            len(run.semantic_answer.evidence_pack.rendered_text)
            if run.semantic_answer is not None
            else len(run.final_answer_artifacts.context.rendered_context)
            if run.final_answer_artifacts is not None
            else 0
        )
        adaptive_scope_diagnostics = run.provider_diagnostics.get("adaptive_scope_reading", {})
        if not isinstance(adaptive_scope_diagnostics, dict):
            adaptive_scope_diagnostics = {}
        scope_branch_status_counts: dict[str, int] = {}
        scope_branch_timings = adaptive_scope_diagnostics.get("branch_timings", [])
        if isinstance(scope_branch_timings, list):
            for item in scope_branch_timings:
                if not isinstance(item, dict):
                    continue
                status = item.get("status")
                if isinstance(status, str) and status:
                    scope_branch_status_counts[status] = (
                        scope_branch_status_counts.get(status, 0) + 1
                    )
        scope_budget_lease = adaptive_scope_diagnostics.get("budget_lease")
        if not isinstance(scope_budget_lease, dict):
            scope_budget_lease = {}
        known_stage_ms = min(
            total_latency_ms,
            index_build_ms
            + retrieval_latency_ms
            + exact_candidate_lookup_ms
            + exact_source_audit_ms,
        )
        stage_latency_ms = {
            "exact_candidate_lookup": exact_candidate_lookup_ms,
            "exact_source_audit": exact_source_audit_ms,
            "local_index_build": index_build_ms,
            "fresh_retrieval": retrieval_latency_ms,
            "routing_verification_and_publication": total_latency_ms - known_stage_ms,
        }
        stage_latency_semantics = _stage_latency_semantics(
            total_latency_ms=total_latency_ms,
            stage_latency_ms=stage_latency_ms,
        )
        exposed_evidence_ids = tuple(released_outcome.evidence_ids)
        if (
            run.final_answer_artifacts is not None
            and released_outcome.answer_text == run.final_answer_artifacts.binding.answer_text
        ):
            exposed_evidence_ids = tuple(
                dict.fromkeys(
                    evidence_id
                    for sentence in run.final_answer_artifacts.binding.sentences
                    for evidence_id in sentence.evidence_ids
                )
            )
        diagnostic_cause = _optional_string(released_outcome.diagnostics.get("cause"))
        planning_diagnostic = run.provider_diagnostics.get("planning_terminal_diagnostic")
        if diagnostic_cause == "pre_retrieval_planning_terminal" and isinstance(
            planning_diagnostic, str
        ):
            diagnostic_cause = f"{diagnostic_cause}: {planning_diagnostic}"[:1_000]
        semantic_rejection = run.provider_diagnostics.get("semantic_answer_rejection")
        if diagnostic_cause == "semantic_answer_rejected" and isinstance(semantic_rejection, str):
            diagnostic_cause = f"{diagnostic_cause}: {semantic_rejection}"[:1_000]
        citation_passages = (
            _question_citation_passages(
                run,
                exposed_evidence_ids,
                resolve_sources(snapshot.generation, "public", allowed_access_scope),
            )
            if (
                released_outcome == run.terminal_outcome
                and released_outcome.kind in {
                    TerminalOutcomeKind.completed, TerminalOutcomeKind.partial_answer,
                }
                and not memory_result.exact_memory_shortcut_used
                and exposed_evidence_ids
                and (
                    run.semantic_answer is not None
                    or (
                        run.final_answer_artifacts is not None
                        and run.final_answer_artifacts.audit.passed
                        and run.verified_claim_graph is not None
                        and answer == run.final_answer_artifacts.binding.answer_text
                    )
                )
            )
            else {}
        )
        return QuestionResult(
            question_id=question.question_id,
            request_id=request_id,
            terminal_outcome=released_outcome.kind.value,
            answer_text=answer,
            evidence_ids=exposed_evidence_ids,
            citation_bindings=_question_citation_bindings(memory_result),
            citation_passages=citation_passages,
            wiki_lane_used=memory_result.wiki_lane_used,
            full_corpus_search_avoided=memory_result.full_corpus_search_avoided,
            expected_terms_passed=expected_passed,
            wiki_admission_status=admission_status,
            wiki_revision_id=revision_id,
            user_message=released_outcome.user_message,
            diagnostic_cause=diagnostic_cause,
            limitations=limitations,
            evidence_limitations=evidence_limitations,
            processing_notes=(processing_notes + passage_review.processing_notes(passage_record))[:500],
            answer_shortfalls=answer_shortfalls,
            release_checkpoint_digest=release_checkpoint_digest,
            checkpoint_recovery_decision=checkpoint_recovery_decision,
            sufficiency_status=_optional_string(sufficiency_record.get("status")),
            answer_disposition=_optional_string(sufficiency_record.get("disposition")),
            answerability_issue=_optional_string(sufficiency_record.get("answerability_issue")),
            evidence_lane_profile_id=active_lane_profile.profile_id,
            candidate_lanes_ran=memory_result.candidate_lanes_ran,
            exact_answer_candidate_decision=exact_candidate_decision,
            exact_memory_shortcut_used=memory_result.exact_memory_shortcut_used,
            exact_memory_audit=memory_result.exact_memory_audit,
            wiki_contribution=memory_result.wiki_contribution,
            answer_semantics_compatibility=(memory_result.answer_semantics_compatibility),
            routing_safety_scope=memory_result.routing_safety_scope,
            partial_continuation_route=(
                ("completed_memory" if answer else "not_checked")
                if memory_result.exact_memory_shortcut_used
                else ("continued" if continuation_checkpoint is not None else "fresh")
            ),
            partial_continuation_predecessor_checkpoint_id=(
                continuation_checkpoint.checkpoint_id
                if continuation_checkpoint is not None
                else None
            ),
            partial_continuation_predecessor_message_id=(
                continuation_checkpoint.predecessor_message_id
                if continuation_checkpoint is not None
                else None
            ),
            partial_continuation_reused_evidence_count=len(continuation_states),
            partial_continuation_invalidated_evidence_count=(
                invalidated_continuation_evidence_count
            ),
            partial_continuation_rejection_reasons=(
                question.partial_continuation_rejection_reasons
            ),
            pinned_graph_generation_id=memory_result.pinned_graph_generation_id,
            graph_publication_status=graph_publication_status,
            graph_successor_generation_id=graph_successor_generation_id,
            question_requirement_plan_id=(
                run.question_requirement_plan.plan_id
                if run.question_requirement_plan is not None
                else None
            ),
            question_requirement_plan=run.question_requirement_plan,
            requirement_ids=(
                tuple(item.requirement_id for item in run.question_requirement_plan.requirements)
                if run.question_requirement_plan is not None
                else ()
            ),
            answer_contract_version=(
                question_contract.answer_contract_version if question_contract is not None else None
            ),
            answer_contract_digest=(
                question_contract.answer_contract_digest if question_contract is not None else None
            ),
            answer_contract_review_digest=(
                question_contract.answer_contract_review_digest
                if question_contract is not None
                else None
            ),
            material_requirement_count=material_requirement_count,
            covered_requirement_count=covered_requirement_count,
            corrective_retrieval_count=max(0, run.snapshot.retrieval_rounds - 1),
            final_review_action=_optional_enum_string(semantic_answer_review),
            semantic_pipeline_profile_id=(
                self.semantic_pipeline_profile.profile_id
                if self.semantic_pipeline_profile is not None
                else None
            ),
            pinned_scope_digest=(
                pinned_scope_digest if question_requirement_plan is not None else None
            ),
            requested_answer_detail=question.answer_detail_preference,
            effective_answer_detail=(
                question_contract.effective_answer_detail
                if question_contract is not None
                and question_contract.effective_answer_detail is not None
                else question.answer_detail_preference
            ),
            answer_detail_policy_id=(
                question_contract.answer_detail_policy_id if question_contract is not None else None
            ),
            answer_detail_resolution_reason=(
                question_contract.answer_detail_resolution_reason
                if question_contract is not None
                else None
            ),
            adaptive_context_modes=(
                question_contract.adaptive_context_modes if question_contract is not None else ()
            ),
            expansion_predecessor_request_id=(question.expansion_predecessor_request_id),
            expansion_predecessor_answer_digest=(question.expansion_predecessor_answer_digest),
            performance=QuestionPerformanceObservation(
                application_runtime_profile_id=self.application_runtime_profile_id,
                application_runtime_profile_digest=(self.application_runtime_profile_digest),
                integrated_profile_id=(
                    observed_integrated_profile.profile_id
                    if observed_integrated_profile is not None
                    else None
                ),
                integrated_profile_digest=(
                    observed_integrated_profile.profile_digest
                    if observed_integrated_profile is not None
                    else None
                ),
                component_profile_ids=_observed_component_profile_ids(
                    observed_integrated_profile,
                    retrieval_profile_id=self.retrieval_profile.profile_id,
                    evidence_lane_profile_id=active_lane_profile.profile_id,
                    efficiency_profile_id=self.efficiency_profile.profile_id,
                ),
                reader_variant=(
                    ReaderVariant.legacy.value
                    if memory_result.exact_memory_shortcut_used
                    else self.reader_variant.value
                ),
                efficiency_profile_id=self.efficiency_profile.profile_id,
                total_latency_ms=total_latency_ms,
                time_to_first_evidence_ms=(
                    float(provider_performance["time_to_first_evidence_ms"])
                    if provider_performance["time_to_first_evidence_ms"] is not None
                    else None
                ),
                time_to_first_token_ms=None,
                stage_latency_semantics=stage_latency_semantics,
                stage_latency_ms=stage_latency_ms,
                retrieval_calls=provider.search_calls,
                retrieval_planner_calls=retrieval_planner_calls,
                model_calls=_known_model_call_total(model_call_breakdown),
                model_call_breakdown=model_call_breakdown,
                semantic_model_attempts=(
                    sum(record.provider_call for record in semantic_call_records)
                    if semantic_session is not None
                    else None
                ),
                semantic_failed_attempts=(
                    sum(
                        record.provider_call and not record.completed
                        for record in semantic_call_records
                    )
                    if semantic_session is not None
                    else None
                ),
                semantic_failure_codes=semantic_failure_codes,
                semantic_call_records=semantic_call_records,
                semantic_decision_records=semantic_decision_records,
                context_chars=context_chars,
                adaptive_scope_path=_optional_string(adaptive_scope_diagnostics.get("path")),
                scope_reader_count=int(adaptive_scope_diagnostics.get("scope_reader_count", 0)),
                scope_parallel_width=int(adaptive_scope_diagnostics.get("parallel_width", 1)),
                scope_join_digest=_optional_string(adaptive_scope_diagnostics.get("join_digest")),
                scope_wave_id=_optional_string(adaptive_scope_diagnostics.get("wave_id")),
                scope_elapsed_ms=_optional_float(adaptive_scope_diagnostics.get("wave_elapsed_ms")),
                scope_summed_branch_ms=_optional_float(
                    adaptive_scope_diagnostics.get("summed_branch_ms")
                ),
                scope_overlap_ms=_optional_float(
                    adaptive_scope_diagnostics.get("branch_overlap_ms")
                ),
                scope_maximum_active_branches=int(
                    adaptive_scope_diagnostics.get("maximum_active_branches", 0)
                ),
                scope_contention_limited=bool(
                    adaptive_scope_diagnostics.get("contention_limited", False)
                ),
                scope_branch_status_counts=scope_branch_status_counts,
                scope_budget_lease_status=_optional_string(scope_budget_lease.get("state")),
                input_tokens=(
                    _semantic_call_record_token_total(
                        semantic_call_records,
                        field_name="input_tokens",
                    )
                    if semantic_call_records
                    else semantic_session.runtime.input_token_count
                    if semantic_session is not None
                    else int(semantic_answer_diagnostics["input_tokens"])
                    if isinstance(semantic_answer_diagnostics, dict)
                    and isinstance(semantic_answer_diagnostics.get("input_tokens"), int)
                    else None
                ),
                output_tokens=(
                    _semantic_call_record_token_total(
                        semantic_call_records,
                        field_name="output_tokens",
                    )
                    if semantic_call_records
                    else semantic_session.runtime.output_token_count
                    if semantic_session is not None
                    else int(semantic_answer_diagnostics["output_tokens"])
                    if isinstance(semantic_answer_diagnostics, dict)
                    and isinstance(semantic_answer_diagnostics.get("output_tokens"), int)
                    else None
                ),
                index_build_ms=index_build_ms,
                index_cache_hit=(
                    bool(provider_performance["index_cache_hit"])
                    if provider_performance["index_cache_hit"] is not None
                    else None
                ),
                dense_index_built=(
                    bool(provider_performance["dense_index_built"])
                    if provider_performance["dense_index_built"] is not None
                    else None
                ),
                retrieval_methods=learned_retrieval.retrieval_methods,
                learned_index_id=learned_retrieval.learned_index_id,
                learned_model_profile_digest=(learned_retrieval.learned_model_profile_digest),
                learned_dense_lane_count=learned_retrieval.learned_dense_lane_count,
                fusion_profile_id=learned_retrieval.fusion_profile_id,
                fusion_profile_digest=learned_retrieval.fusion_profile_digest,
                fused_result_count=learned_retrieval.fused_result_count,
                fused_bm25_result_count=learned_retrieval.fused_bm25_result_count,
                fused_dense_result_count=learned_retrieval.fused_dense_result_count,
            ),
            structural_recovery=structural_recovery,
            reference_recovery_diagnostic=(
                ReferenceRecoveryDiagnostic.model_validate(reference_diagnostic)
                if isinstance(
                    reference_diagnostic := run.provider_diagnostics.get(
                        "reference_recovery_diagnostic"
                    ),
                    dict,
                )
                else None
            ),
            hierarchical_document_reading=(
                dict(hierarchical_bridge.technical_details)
                if hierarchical_bridge is not None
                else None
            ),
        )

    def _publish_wiki_bundle(
        self,
        wiki: WikiStore,
        bundle: WikiAdmissionBundle,
        *,
        actor: str,
        created_at: str | None = None,
    ) -> None:
        publication_time = created_at or _timestamp(self.now())
        with self.store.wiki_publication_lock(actor=f"{actor}:wiki-publication"):
            if bundle.revision is not None:
                revision = bundle.revision
                if revision.sealed_audit_relative_path is None:
                    raise ValueError("Wiki publication requires sealed audit provenance")
                sealed = WikiSealedAuditRecord(
                    revision_id=revision.revision_id,
                    audit_report_id=revision.audit_report_id,
                    originating_request_id=revision.originating_request_id,
                    corpus_generation_id=revision.corpus_generation_id,
                    corpus_manifest_digest=revision.corpus_manifest_digest,
                    disclosure_decision_id=revision.disclosure_decision_id,
                    citation_bindings=revision.citation_bindings,
                    knowledge_body_provenance=revision.knowledge_body_provenance,
                )
                self.store.write_sealed_wiki_audit(
                    revision.sealed_audit_relative_path,
                    canonical_json_bytes(sealed),
                )
            for attempt in range(2):
                predecessor = wiki.active_generation_id()
                try:
                    build = wiki.build_generation(
                        admissions=(bundle,),
                        expected_predecessor_generation_id=predecessor,
                        created_at=publication_time,
                        policy_version=WIKI_GENERATION_POLICY_VERSION,
                        actor=actor,
                    )
                    wiki.activate(
                        build=build,
                        expected_predecessor_generation_id=predecessor,
                        actor=actor,
                        authority="verified-question-runner",
                        activated_at=publication_time,
                    )
                    return
                except RuntimeError as exc:
                    if "predecessor" not in str(exc) or attempt:
                        raise
        raise AssertionError("wiki publication retry loop did not return")

    def run_question(
        self,
        question: QuestionSpec,
        *,
        session_id: str,
        run_id: str | None = None,
        progress: QuestionProgressCallback | None = None,
        cancellation: CancellationToken | None = None,
        durable_attempt_runner: DurableSemanticAttemptRunner | None = None,
        durable_publication_runner: DurableApplicationEffectRunner | None = None,
    ) -> QuestionRunReport:
        """Run one independently grounded question through the canonical path."""

        selected_run_id = run_id or _time_id("question-run", self.now())
        return self.run_questions(
            QuestionPlan(
                plan_id=f"interactive-plan:{_short(selected_run_id)}",
                sessions=(
                    QuestionSessionSpec(
                        session_id=session_id,
                        questions=(question,),
                    ),
                ),
            ),
            run_id=selected_run_id,
            progress=progress,
            cancellation=cancellation,
            durable_attempt_runner=durable_attempt_runner,
            durable_publication_runner=durable_publication_runner,
        )


def _graph_publication_source_leaves(
    run: DeterministicRunResult,
    states: Mapping[str, CurrentSourceState],
) -> tuple[SourceLeafRef, ...]:
    """Use the final admitted evidence, including derived paragraph representations."""

    if run.canonical_run is not None:
        return tuple(run.canonical_run.evidence.source_leaves)
    return tuple(state.source_leaf for state in states.values())


# These closed pilots validate the complete directory against the original trace format.
_TWENTY_STAGE_TRACE_PROFILES = frozenset({
    CODEX_SEMANTIC_PROFILE_V81_ID,
    CODEX_SEMANTIC_PROFILE_V82_ID,
    CODEX_SEMANTIC_PROFILE_V83_ID,
    CODEX_SEMANTIC_PROFILE_V84_ID,
    CODEX_SEMANTIC_PROFILE_V85_ID,
    CODEX_SEMANTIC_PROFILE_V86_ID,
    CODEX_SEMANTIC_PROFILE_V87_ID,
})

REFERENCED_FIGURE_CAPTION_PROFILES = frozenset({
    CODEX_SEMANTIC_PROFILE_V82_ID,
    CODEX_SEMANTIC_PROFILE_V83_ID,
    CODEX_SEMANTIC_PROFILE_V84_ID,
    CODEX_SEMANTIC_PROFILE_V85_ID,
    CODEX_SEMANTIC_PROFILE_V86_ID,
    CODEX_SEMANTIC_PROFILE_V87_ID,
})


def build_referenced_figure_dispatcher(
    semantic_session: SemanticPipelineSession,
    *,
    figure_image_budget: int,
    figure_selection_contract_version: Literal["v1", "v2"],
    authorized_document_raw_digests: frozenset[str],
    resolve_referenced_figure_roster: ReferencedFigureRawRosterResolver,
    resolve_caption_discovery_roster: ReferencedFigureCaptionDiscoveryResolver,
    asset_revalidator: ReferencedFigureAssetResolver,
    zero_image_budget_trace: Callable[[], None],
    qa_trace: AnswerTrace | None = None,
) -> ReferencedFigureDispatcher | None:
    if semantic_session.profile.profile_id not in REFERENCED_FIGURE_CAPTION_PROFILES | {CODEX_SEMANTIC_PROFILE_V81_ID}:
        return None
    caption_discovery = semantic_session.profile.profile_id in REFERENCED_FIGURE_CAPTION_PROFILES
    if caption_discovery and figure_selection_contract_version != "v2":
        raise ValueError("caption discovery requires explicit image permission")
    referenced_figure_trace_sink = AnswerTraceReferencedFigureLifecycleSink(qa_trace) if qa_trace else None

    def dispatch_referenced_figures(
        *,
        request_id: str,
        question: str,
        requirement_plan: QuestionRequirementPlan,
        active_generation_id: str,
        cancellation: threading.Event,
    ) -> ReferencedFigureDispatchBatch:
        if caption_discovery:
            return run_referenced_figure_dispatch_v2(
                runtime=semantic_session.runtime,
                request_id=request_id,
                question=question,
                requirement_plan=requirement_plan,
                active_generation_id=active_generation_id,
                image_budget=figure_image_budget,
                authorized_document_raw_digests=authorized_document_raw_digests,
                raw_roster_resolver=resolve_referenced_figure_roster,
                caption_discovery_resolver=resolve_caption_discovery_roster,
                asset_revalidator=asset_revalidator,
                zero_image_budget_trace=zero_image_budget_trace,
                cancellation=cancellation,
                shortlist_trace_sink=(
                    AnswerTraceReferencedFigureShortlistSink(qa_trace)
                    if qa_trace is not None
                    else None
                ),
                lifecycle_trace_sink=referenced_figure_trace_sink,
            )
        return run_referenced_figure_dispatch(
            runtime=semantic_session.runtime,
            request_id=request_id,
            question=question,
            requirement_plan=requirement_plan,
            active_generation_id=active_generation_id,
            image_budget=figure_image_budget,
            selection_contract_version=figure_selection_contract_version,
            authorized_document_raw_digests=authorized_document_raw_digests,
            raw_roster_resolver=resolve_referenced_figure_roster,
            asset_revalidator=asset_revalidator,
            cancellation=cancellation,
            shortlist_trace_sink=(
                AnswerTraceReferencedFigureShortlistSink(qa_trace)
                if qa_trace is not None
                else None
            ),
            lifecycle_trace_sink=referenced_figure_trace_sink,
        )

    return dispatch_referenced_figures


def _question_figure_image_contract(
    question: QuestionSpec,
) -> tuple[int, Literal["v1", "v2"]]:
    """Bind one question's image permission to its selection contract version."""

    if question.maximum_figure_images_per_request is None:
        return 3, "v1"
    return question.maximum_figure_images_per_request, "v2"


def _caption_discovery_contract(
    *,
    semantic_profile_id: str | None,
    retrieval_profile: LibraryRetrievalProfile,
    question: QuestionSpec,
) -> bool:
    """Require the exact successor pair and explicit per-question image permission."""

    semantic_successor = semantic_profile_id in REFERENCED_FIGURE_CAPTION_PROFILES
    retrieval_successor = caption_discovery_enabled_for_profile(retrieval_profile)
    if semantic_successor and not retrieval_successor:
        assert semantic_profile_id is not None
        pilot_version = semantic_profile_id.rsplit(".", 1)[-1]
        raise ValueError(f"semantic {pilot_version} requires the exact successor retrieval profile")
    if retrieval_successor and not semantic_successor:
        raise ValueError("caption discovery requires the successor semantic profile")
    if semantic_successor and question.maximum_figure_images_per_request is None:
        raise ValueError("caption discovery requires explicit image permission")
    return semantic_successor


def _resolve_application_integrated_profile(
    selected: IntegratedRagiProfile | None,
    *,
    retrieval_profile: LibraryRetrievalProfile,
    evidence_lane_profile: EvidenceLaneProfile,
    efficiency_profile: LibraryEfficiencyProfile,
    reader_variant: ReaderVariant,
    query_planning_enabled: bool,
    semantic_pipeline_profile_id: str | None = None,
) -> IntegratedRagiProfile | None:
    expected = {
        IntegratedComponent.retrieval: retrieval_profile.profile_id,
        IntegratedComponent.memory: evidence_lane_profile.profile_id,
        IntegratedComponent.efficiency: efficiency_profile.profile_id,
    }
    production_matches = all(
        PRODUCTION_INTEGRATED_PROFILE.binding(component).active_profile_id == profile_id
        for component, profile_id in expected.items()
    )
    active = selected or (
        PRODUCTION_INTEGRATED_PROFILE
        if production_matches and reader_variant == ReaderVariant.legacy
        else None
    )
    if active is None:
        return None
    mismatches = sorted(
        component.value
        for component, profile_id in expected.items()
        if active.binding(component).active_profile_id != profile_id
    )
    if mismatches:
        raise ValueError(
            f"integrated profile does not match application component profiles: {mismatches}"
        )
    expected_synthesis_profile = (
        semantic_pipeline_profile_id
        if semantic_pipeline_profile_id is not None
        else PRODUCTION_INTEGRATED_PROFILE.binding(IntegratedComponent.synthesis).active_profile_id
        if reader_variant == ReaderVariant.legacy
        else "ragi-query-planned-semantic-claim-plan.v1"
        if query_planning_enabled
        else "ragi-semantic-requirement-claim-plan.v1"
    )
    if (
        active.binding(IntegratedComponent.synthesis).active_profile_id
        != expected_synthesis_profile
    ):
        raise ValueError("integrated profile does not match the selected reader variant")
    if semantic_pipeline_profile_id is not None:
        for component in (
            IntegratedComponent.evidence_selection,
            IntegratedComponent.factuality,
        ):
            if active.binding(component).active_profile_id != semantic_pipeline_profile_id:
                raise ValueError(
                    "integrated semantic profile does not bind every answer-facing component"
                )
    return active


def _question_citation_passages(
    run: DeterministicRunResult,
    evidence_ids: tuple[str, ...],
    states: dict[str, CurrentSourceState],
) -> dict[str, QuestionCitationPassage | None]:
    """Bind display ranges to the reviewed, pinned source without retaining text."""

    passages: dict[str, QuestionCitationPassage | None] = dict.fromkeys(evidence_ids)
    sources = {}
    digests = {}
    for evidence_id in evidence_ids:
        try:
            state = states.get(evidence_id)
        except (OSError, ValueError):
            continue
        if (
            state is None or state.source_leaf.evidence_id != evidence_id
            or state.source_leaf.generation_id != run.terminal_outcome.generation_id
        ):
            continue
        sources[evidence_id] = state.source_text
        digests[evidence_id] = state.source_leaf.content_digest
    projections = reviewed_passage_projections(run, sources)
    contexts = reviewed_source_context_ranges(run, sources)
    for eid in projections.keys() | contexts.keys():
        view = projections.get(eid)
        passages[eid] = QuestionCitationPassage(
            content_digest=digests[eid], ranges=view.ranges if view else (),
            reviewed_context_range=contexts.get(eid),
        )
    return passages


def _question_citation_bindings(
    memory_result: WikiMemoryRunResult,
) -> tuple[QuestionCitationBinding, ...]:
    """Expose text-free answer-unit evidence bindings without scorer interpretation."""

    run = memory_result.run
    revision = memory_result.selected_revision
    if memory_result.exact_memory_shortcut_used:
        if revision is None or not memory_result.released_outcome.answer_text:
            # The provisional extractive audit can complete even when the
            # current disclosure or final reuse check withholds the answer.
            return ()
        if revision.answer_unit_bindings:
            return tuple(
                QuestionCitationBinding(
                    unit_index=binding.unit_index,
                    unit_text=binding.unit_text,
                    unit_digest=binding.unit_digest,
                    evidence_ids=tuple(binding.evidence_ids),
                )
                for binding in revision.answer_unit_bindings
            )
        # Historical revisions can predate typed answer units. Keep their answer
        # readable through the legacy answer/source view instead of projecting the
        # exact-memory audit runner's extractive working text as the saved answer.
        return (
            QuestionCitationBinding(
                unit_index=0,
                unit_digest=text_digest(revision.answer_text),
                evidence_ids=tuple(binding.evidence_id for binding in revision.citation_bindings),
            ),
        )
    if run.semantic_answer is not None or run.final_answer_artifacts is not None:
        return run_citation_bindings(run)
    if revision is not None and revision.citation_bindings:
        return (
            QuestionCitationBinding(
                unit_index=0,
                unit_digest=text_digest(revision.answer_text),
                evidence_ids=tuple(binding.evidence_id for binding in revision.citation_bindings),
            ),
        )
    return ()


def _timestamp(value: datetime) -> str:
    if value.tzinfo is None:
        raise ValueError("application clocks must return timezone-aware datetimes")
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _datetime_from_timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("durable publication timestamp must include a timezone")
    return parsed.astimezone(UTC)


def _time_id(prefix: str, value: datetime) -> str:
    return f"{prefix}:{value.astimezone(UTC).strftime('%Y%m%dT%H%M%S%fZ')}"


def _receipt_id(prefix: str, digest: str | None, status: IngestStatus) -> str:
    identity = canonical_digest(
        {"source": prefix, "raw_digest": digest, "status": status.value}
    ).removeprefix("sha256:")[:40]
    return f"ingest-receipt:{identity}"


def _bounded_failure_reason(stage: str, exc: Exception) -> str:
    value = f"{stage}:{type(exc).__name__}:{exc}"
    marker = "...[truncated]"
    if len(value) <= 4_000:
        return value
    return value[: 4_000 - len(marker)] + marker


def _short(value: str) -> str:
    return canonical_digest({"value": value}).removeprefix("sha256:")[:16]


def _optional_string(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _optional_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _optional_enum_string(value: object) -> str | None:
    return _optional_string(getattr(value, "value", value))


@dataclass(frozen=True, slots=True)
class _LearnedRetrievalObservation:
    retrieval_methods: tuple[str, ...]
    learned_index_id: str | None
    learned_model_profile_digest: str | None
    learned_dense_lane_count: int
    fusion_profile_id: str | None
    fusion_profile_digest: str | None
    fused_result_count: int
    fused_bm25_result_count: int
    fused_dense_result_count: int


def _question_learned_retrieval_observation(
    provider_diagnostics: dict[str, object],
) -> _LearnedRetrievalObservation:
    learned_payloads = tuple(
        item
        for item in _nested_diagnostic_mappings(provider_diagnostics)
        if "learned_dense_observations" in item or "fusion_profile" in item
    )
    dense_records = [
        item
        for payload in learned_payloads
        for item in _diagnostic_list(payload, "learned_dense_observations")
        if isinstance(item, dict)
    ]
    index_ids = {
        value
        for item in dense_records
        for value in (item.get("index_id"),)
        if isinstance(value, str) and value
    }
    model_digests = {
        value
        for item in dense_records
        for value in (item.get("model_profile_digest"),)
        if isinstance(value, str) and value
    }
    fusions = [
        item
        for payload in learned_payloads
        for item in (payload.get("fusion_profile"),)
        if isinstance(item, dict)
    ]
    fusion_digests = {canonical_digest(item) for item in fusions}
    fusion = fusions[0] if len(fusion_digests) == 1 else None
    hits = [
        item
        for payload in learned_payloads
        for item in _diagnostic_list(payload, "fused_retrieval_hits")
        if isinstance(item, dict)
    ]

    def contributes(hit: dict[str, object], method: str) -> bool:
        contributions = hit.get("contributions")
        return isinstance(contributions, list) and any(
            isinstance(item, dict) and item.get("method") == method for item in contributions
        )

    methods = tuple(
        method
        for method in ("bm25", "learned_dense")
        if any(contributes(hit, method) for hit in hits)
    )
    return _LearnedRetrievalObservation(
        retrieval_methods=methods,
        learned_index_id=next(iter(index_ids)) if len(index_ids) == 1 else None,
        learned_model_profile_digest=(
            next(iter(model_digests)) if len(model_digests) == 1 else None
        ),
        learned_dense_lane_count=len(dense_records),
        fusion_profile_id=(
            _optional_string(fusion.get("profile_id")) if fusion is not None else None
        ),
        fusion_profile_digest=canonical_digest(fusion) if fusion is not None else None,
        fused_result_count=len(hits),
        fused_bm25_result_count=sum(contributes(hit, "bm25") for hit in hits),
        fused_dense_result_count=sum(contributes(hit, "learned_dense") for hit in hits),
    )


def _nested_diagnostic_mappings(root: dict[str, object]) -> tuple[dict[str, object], ...]:
    """Return every nested diagnostic mapping once, in deterministic depth-first order."""

    found: list[dict[str, object]] = []
    pending: list[object] = [root]
    seen: set[int] = set()
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            identity = id(value)
            if identity in seen:
                continue
            seen.add(identity)
            found.append(value)
            pending.extend(reversed(tuple(value.values())))
        elif isinstance(value, list | tuple):
            pending.extend(reversed(value))
    return tuple(found)


def _diagnostic_list(payload: dict[str, object], key: str) -> list[object]:
    value = payload.get(key)
    return value if isinstance(value, list) else []


def _question_structural_recovery_observation(
    provider_diagnostics: dict[str, object],
) -> QuestionStructuralRecoveryObservation | None:
    summary = provider_diagnostics.get("structural_context_recovery_summary")
    records = provider_diagnostics.get("structural_context_recovery")
    if not isinstance(summary, dict):
        return None
    record_payloads = records if isinstance(records, list) else []
    reference_payloads = provider_diagnostics.get("reference_context_recovery")
    reference_records = reference_payloads if isinstance(reference_payloads, list) else []
    traversals = [item.get("traversal", {}) for item in reference_records if isinstance(item, dict)]
    steps = [
        step
        for traversal in traversals
        if isinstance(traversal, dict)
        for step in traversal.get("steps", ())
        if isinstance(step, dict)
    ]
    attachments = [
        attachment
        for item in reference_records
        if isinstance(item, dict)
        for attachment in item.get("attachments", ())
        if isinstance(attachment, dict)
    ]
    limitations = [
        limitation
        for item in reference_records
        if isinstance(item, dict)
        for limitation in item.get("limitations", ())
        if isinstance(limitation, dict)
    ]
    return QuestionStructuralRecoveryObservation.model_validate(
        {
            **summary,
            "records": record_payloads,
            "error_code": _optional_string(provider_diagnostics.get("structural_recovery_error")),
            "structural_selected_evidence_ids": tuple(
                str(item)
                for item in _diagnostic_list(
                    provider_diagnostics,
                    "structural_context_selected_evidence_ids",
                )
            ),
            "reference_request_count": len(reference_records),
            "reference_followed_count": sum(
                step.get("disposition") == "selected" for step in steps
            ),
            "reference_selected_evidence_ids": tuple(
                str(item)
                for item in _diagnostic_list(
                    provider_diagnostics,
                    "reference_context_selected_evidence_ids",
                )
            ),
            "reference_target_kinds": tuple(
                str(kind)
                for item in reference_records
                if isinstance(item, dict)
                for kind in item.get("target_kinds", ())
            ),
            "reference_resolution_methods": tuple(
                str(method)
                for item in reference_records
                if isinstance(item, dict)
                for method in item.get("resolution_methods", ())
            ),
            "reference_directions": tuple(
                str(step["direction"]) for step in steps if "direction" in step
            ),
            "reference_dispositions": tuple(
                str(step["disposition"]) for step in steps if "disposition" in step
            ),
            "reference_relation_labels": tuple(
                str(envelope["relation_label"])
                for attachment in attachments
                if isinstance((envelope := attachment.get("envelope")), dict)
                and "relation_label" in envelope
            ),
            "reference_limitation_reasons": tuple(
                str(item["reason"]) for item in limitations if "reason" in item
            ),
        }
    )


def _requirement_coverage_counts(
    provider_diagnostics: dict[str, object], question_contract: QuestionRequirementPlan | None,
) -> tuple[int, int]:
    """Use the same reviewed material requirements in both displayed counts."""
    if question_contract is None:
        return 0, _covered_requirement_count(provider_diagnostics)
    material_ids = frozenset(
        item.requirement_id for item in question_contract.requirements if item.material
    )
    return len(material_ids), _covered_requirement_count(
        provider_diagnostics, material_requirement_ids=material_ids,
    )


def _covered_requirement_count(
    provider_diagnostics: dict[str, object], *,
    material_requirement_ids: frozenset[str] | None = None,
) -> int:
    sufficiency = provider_diagnostics.get("sufficiency_decision")
    findings = sufficiency.get("requirement_findings", ()) if isinstance(sufficiency, dict) else ()
    if not findings:
        coverage = provider_diagnostics.get("coverage_at_failure")
        findings = coverage.get("requirements", ()) if isinstance(coverage, dict) else ()
    if not isinstance(findings, (list, tuple)):
        return 0
    if material_requirement_ids is not None:
        return len({
            item["requirement_id"] for item in findings
            if isinstance(item, dict) and item.get("state") == "covered"
            and isinstance(item.get("requirement_id"), str)
            and item["requirement_id"] in material_requirement_ids
        })
    return sum(isinstance(item, dict) and item.get("state") == "covered" for item in findings)


def _planned_requirement_limitations(question_contract: object | None) -> tuple[str, ...]:
    """Describe unfulfilled model-planned requirements without inventing source meaning."""

    requirements = getattr(question_contract, "requirements", ())
    if not isinstance(requirements, (list, tuple)):
        return ()
    limitations: list[str] = []
    for requirement in requirements:
        if getattr(requirement, "material", True) is False:
            continue
        requested_value = getattr(requirement, "requested_value", None)
        if not isinstance(requested_value, str) or not requested_value.strip():
            continue
        description = requested_value.strip().rstrip(".?!")
        message = (
            f"The admitted sources did not establish this part of the question: {description}."
        )
        if message not in limitations:
            limitations.append(message)
    return tuple(limitations)


def _stage_latency_semantics(
    *,
    total_latency_ms: float,
    stage_latency_ms: Mapping[str, float],
) -> Literal["disjoint.v1"] | None:
    """Claim disjoint timing only when the measurements prove that invariant.

    Some cold-path component observations overlap an enclosing source-audit timer.
    The raw measurements remain useful, but labelling them disjoint would make the
    performance record internally inconsistent and must not erase the terminal run.
    """

    tolerance = max(1e-6, total_latency_ms * 1e-9)
    return "disjoint.v1" if sum(stage_latency_ms.values()) <= total_latency_ms + tolerance else None


def _component_call_count(component: object | None) -> int | None:
    if component is None:
        return 0
    value = getattr(component, "call_count", None)
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _model_call_deltas(
    names: tuple[str, ...],
    before: tuple[int | None, ...],
    after: tuple[int | None, ...],
) -> dict[str, int | None]:
    if len(names) != len(before) or len(before) != len(after):
        raise ValueError("model-call components and observations must have equal lengths")
    return {
        name: (end - start if start is not None and end is not None and end >= start else None)
        for name, start, end in zip(names, before, after, strict=True)
    }


def _known_model_call_total(breakdown: dict[str, int | None]) -> int | None:
    if any(value is None for value in breakdown.values()):
        return None
    return sum(value for value in breakdown.values() if value is not None)


def _semantic_call_record_token_total(
    records: tuple[SemanticCallRecord, ...],
    *,
    field_name: str,
) -> int | None:
    """Sum provider-call usage, preserving unknown usage as unknown."""

    values = [getattr(record, field_name) for record in records if record.provider_call]
    if any(value is None for value in values):
        return None
    return sum(cast(int, value) for value in values)


def _observed_component_profile_ids(
    integrated_profile: IntegratedRagiProfile | None,
    *,
    retrieval_profile_id: str,
    evidence_lane_profile_id: str,
    efficiency_profile_id: str,
) -> dict[str, str]:
    observed = (
        {
            binding.component.value: binding.active_profile_id
            for binding in integrated_profile.bindings
        }
        if integrated_profile is not None
        else {}
    )
    observed.update(
        {
            IntegratedComponent.retrieval.value: retrieval_profile_id,
            IntegratedComponent.memory.value: evidence_lane_profile_id,
            IntegratedComponent.efficiency.value: efficiency_profile_id,
        }
    )
    return observed


def _matching_integrated_profile(
    integrated_profile: IntegratedRagiProfile | None,
    *,
    retrieval_profile_id: str,
    evidence_lane_profile_id: str,
    efficiency_profile_id: str,
) -> IntegratedRagiProfile | None:
    if integrated_profile is None:
        return None
    observed = {
        IntegratedComponent.retrieval: retrieval_profile_id,
        IntegratedComponent.memory: evidence_lane_profile_id,
        IntegratedComponent.efficiency: efficiency_profile_id,
    }
    return (
        integrated_profile
        if all(
            integrated_profile.binding(component).active_profile_id == profile_id
            for component, profile_id in observed.items()
        )
        else None
    )


__all__ = [
    "ContainedPdfReconstructor",
    "DocumentLibraryApplication",
    "PdfReconstructor",
    "ReconstructedDocument",
]
