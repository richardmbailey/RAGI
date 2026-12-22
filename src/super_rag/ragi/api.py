"""Loopback ASGI boundary for the local RAGI application."""

from __future__ import annotations

import asyncio
import gc
import hashlib
import hmac
import logging
import os
import secrets
import sqlite3
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from threading import Event, Lock
from typing import Annotated, Literal, cast
from urllib.parse import urlsplit
from uuid import uuid4

from fastapi import (
    BackgroundTasks,
    Body,
    Cookie,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    UploadFile,
)
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import SecretStr
from starlette.requests import Request
from starlette.responses import Response

from super_rag.ingestion.contracts import ReconstructionLimits
from super_rag.ingestion.preparation import DEFAULT_MARKER_POLICY, PdfExtractor
from super_rag.library.learned_runtime import (
    PUBLIC_LEARNED_ACCESS_DOMAIN_DIGEST,
    authenticated_internal_reference_structure_digest,
    effective_internal_reference_profile_digest,
    learned_index_job_handlers,
    open_internal_reference_runtime,
    open_learned_dense_runtime,
    open_learned_reranker_runtime,
)
from super_rag.library.provider import (
    PRODUCTION_LIBRARY_EFFICIENCY,
    RAGI_OPTIONAL_RERANKER_PROFILE,
    RAGI_TABLE_ROUTING_PROFILE,
    InternalReferenceRuntime,
    LibraryEfficiencyProfile,
    LibraryRetrievalProfile,
    LocalLibraryIndexCache,
    LocalLibraryProvider,
    caption_discovery_enabled_for_profile,
    persistent_lexical_profile_digest,
    persistent_lexical_status,
    prepare_persistent_lexical_index,
)
from super_rag.library.reader_factory import ReaderAssembly
from super_rag.library.services import DocumentLibraryServices
from super_rag.library.store import DocumentLibraryStore
from super_rag.library.table_routing import RetainedTableCompositeGuard
from super_rag.library.workflow import ContainedPdfReconstructor, DocumentLibraryApplication
from super_rag.ragi.chat_preferences import (
    CHAT_ADDITIONAL_REVIEW_PATH,
    CHAT_PASSAGE_SEARCH_PATH,
    CHAT_PREFERENCES_PATH,
    CHAT_TIME_BUDGETS_PATH,
    ChatSwitchAvailability,
    install_chat_preference_routes,
)
from super_rag.ragi.chat_sources import SelectionChangedError
from super_rag.ragi.chat_time_budgets import ChatTimeBudgetSettingsError
from super_rag.ragi.contracts import (
    AnswerDetailModePresentation,
    ApiError,
    BrowserSessionView,
    CallExtensionGrant,
    ChatMessagePage,
    ChatMessageView,
    ChatSessionPage,
    ChatSessionView,
    ChatSubmission,
    CorpusMutationView,
    DocumentPage,
    DocumentPreparationView,
    DocumentRoutingHardeningReadinessView,
    HealthView,
    HierarchicalDocumentReadingCapabilityView,
    IndexingOutcome,
    IngestionQueueItem,
    JobEventPage,
    JobKind,
    JobRecord,
    JobState,
    LearnedArtifactAction,
    LearnedArtifactActionSubmission,
    LearnedArtifactActionView,
    LearnedArtifactKind,
    LearnedComponentReadinessView,
    LearnedProviderReadinessView,
    LearnedRetrievalReadinessView,
    OllamaCompatibilityAcceptanceSubmission,
    OperationsHealthView,
    PreparationProgressStage,
    PreparationProgressUnit,
    PreparationProgressUpdate,
    ProjectId,
    RepositorySummary,
    SavedProjectVersion,
    SpecialisationStatusView,
    TimeExtensionGrant,
    UnprocessedDocumentPage,
    UploadAdmissionView,
    WikiEntryPage,
    WikiEntryView,
    WikiGraphView,
)
from super_rag.ragi.corpus_mutations import (
    CorpusMutationBusyError,
    CorpusMutationManager,
)
from super_rag.ragi.database import (
    IdempotencyConflictError,
    RagiDatabase,
    StateConflictError,
)
from super_rag.ragi.document_routing_readiness import (
    document_routing_readiness,
    validate_document_routing_profiles,
)
from super_rag.ragi.knowledge_body import (
    NO_TOPIC_WORKSPACE_ID,
    ActiveKnowledgeBodyPointer,
    KnowledgeBodyInventoryTooLargeError,
    KnowledgeBodyManifest,
    KnowledgeBodyStore,
    VerifiedKnowledgeBodyManifestMetadata,
)
from super_rag.ragi.knowledge_body_lifecycle import (
    ActiveBodyResourceController,
    CancelLifecycleSubmission,
    DeleteWikiStateSubmission,
    InitializeKnowledgeBodySubmission,
    KnowledgeBodyDisplayNameConflictError,
    KnowledgeBodyDisplayNameImmutableError,
    KnowledgeBodyLifecycleResult,
    KnowledgeBodyLifecycleService,
    KnowledgeBodyOverview,
    KnowledgeBodyStartupView,
    LifecycleProgressStatus,
    LifecycleResourceBusyError,
    LifecycleTransactionView,
    LoadKnowledgeBodySubmission,
    NewKnowledgeBodySubmission,
    SavedKnowledgeBodyView,
    SaveKnowledgeBodySubmission,
    WikiStateBundle,
)
from super_rag.ragi.operations import RagiOperations
from super_rag.ragi.pdf_tool_api import (
    PDF_TOOL_SETTINGS_PATHS,
    install_extractor_routes,
    install_pdf_tool_routes,
)
from super_rag.ragi.preparation_progress import present_corpus_preparation
from super_rag.ragi.reconcile import RagiReconciler
from super_rag.ragi.recovery import DocumentRecovery
from super_rag.ragi.recycle_bin import MacOSRecycleBinAdapter, RecycleBinAdapter
from super_rag.ragi.repository import CursorError, RepositoryReader
from super_rag.ragi.reranker_settings import RERANKER_PATH, RerankerSetup, RerankerUpdate
from super_rag.ragi.runtime import RagiRuntime
from super_rag.ragi.security import LocalMutationLimiter
from super_rag.ragi.selected_wiki import (
    MAX_GRAPH_NODES,
    MAX_SELECTED_WIKI_TOPICS,
    SelectedWikiAnswer,
    SelectedWikiOverview,
    SelectedWikiReader,
)
from super_rag.ragi.session_history import SessionHistoryChangedError, SessionHistoryCursorError
from super_rag.ragi.supervisor import RagiSupervisor
from super_rag.ragi.topic_library import (
    TopicCardProjector,
    TopicCountsView,
    TopicLibraryView,
    TopicProjectionError,
)
from super_rag.ragi.topic_preview import (
    ConfiguredTopicPreviewProvider,
    GraphPreviewRenderer,
    RingSvgGraphPreviewRenderer,
    SavedTopicPreviewProjector,
    TopicPreviewStore,
)
from super_rag.ragi.uploads import UploadManager, UploadRejectedError
from super_rag.ragi.wiki_reader import WikiCursorError, WikiReader
from super_rag.retrieval.answer_detail import (
    LONG_FORM_ANSWER_DETAIL_BUNDLE_ID,
    AnswerDetailPreference,
)
from super_rag.retrieval.artifact_io import _safe_read
from super_rag.retrieval.contracts import canonical_digest
from super_rag.retrieval.file_backed_representations import (
    FileBackedRepresentationCatalogue,
)
from super_rag.retrieval.internal_reference_contracts import (
    InternalReferenceArtifactManifest,
)
from super_rag.retrieval.internal_reference_store import InternalReferenceArtifactStore
from super_rag.retrieval.learned_index_jobs import (
    DerivedArtifactJobHandler,
    LearnedIndexJobQueue,
    LearnedIndexJobResult,
)
from super_rag.retrieval.learned_index_store import PersistentLearnedDenseIndexStore
from super_rag.retrieval.learned_profiles import LearnedIndexProfileBundle
from super_rag.retrieval.learned_retrieval_contracts import (
    EmbeddingReadinessState,
    LearnedRetrievalFailureCode,
)
from super_rag.runtime.profiles import ChatExecutionPolicy, ChatStudyOptions
from super_rag.wiki.admission import LEGACY_DEVELOPMENT_LOGICAL_BODY_ID
from super_rag.wiki.contracts import (
    WikiKnowledgeBodyComponentRoots,
    WikiKnowledgeBodyProvenance,
)
from super_rag.wiki.routing_contracts import (
    ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
    QUERY_PLANNED_EVIDENCE_LANES,
    EvidenceLaneProfile,
    SemanticSeedMode,
    UtilitySeedMode,
    evidence_lane_profile_by_id,
    named_evidence_lane_profiles,
)

STATIC_ROOT = Path(__file__).with_name("static")
LOGGER = logging.getLogger(__name__)
WEB_RECONSTRUCTION_LIMITS = ReconstructionLimits(
    max_file_bytes=100_000_000,
    max_pages=2_500,
    max_output_bytes=256_000_000,
    max_output_files=100_000,
    max_wall_seconds=600,
    max_cpu_seconds=300,
)


def _paragraph_lexical_job_handler(
    store: DocumentLibraryStore,
    *,
    retrieval_profile: LibraryRetrievalProfile,
    lexical_root: Path,
) -> DerivedArtifactJobHandler:
    def prepare(
        job: JobRecord,
        cancellation: Event,
        progress: Callable[[PreparationProgressUpdate], None],
    ) -> LearnedIndexJobResult:
        snapshot = store.active_snapshot()
        if snapshot is None or snapshot.generation.generation_id != job.generation_id:
            raise ValueError("paragraph lexical job does not match the active generation")
        bundles = store.load_paragraph_bundles(snapshot)
        profile_digest = persistent_lexical_profile_digest(
            snapshot,
            retrieval_profile,
        )
        if job.component_profile_digest != profile_digest:
            raise ValueError("paragraph lexical job profile differs from the selected application")
        existing = persistent_lexical_status(
            snapshot,
            retrieval_profile,
            root=lexical_root,
        )
        passage_count = sum(
            len(bundle.parents if retrieval_profile.paragraph_mode == "parent" else bundle.children)
            for bundle in bundles
        )
        latest_completed = 0

        def report_index_progress(completed: int, total: int) -> None:
            nonlocal latest_completed
            latest_completed = max(latest_completed, completed)
            progress(
                PreparationProgressUpdate(
                    stage=PreparationProgressStage.indexing_paragraphs,
                    completed_units=latest_completed,
                    total_units=total,
                    unit=PreparationProgressUnit.passages,
                )
            )

        progress(
            PreparationProgressUpdate(
                stage=PreparationProgressStage.indexing_paragraphs,
                completed_units=0,
                total_units=passage_count,
                unit=PreparationProgressUnit.passages,
            )
        )
        receipt = prepare_persistent_lexical_index(
            snapshot,
            retrieval_profile,
            paragraph_bundles=bundles,
            root=lexical_root,
            cancellation=cancellation,
            progress=report_index_progress,
        )
        progress(
            PreparationProgressUpdate(
                stage=PreparationProgressStage.finalizing_lexical_index,
                completed_units=1,
                total_units=1,
                unit=PreparationProgressUnit.steps,
            )
        )
        return LearnedIndexJobResult(
            receipt.index_digest,
            IndexingOutcome.validated if existing is not None else IndexingOutcome.published,
        )

    return cast(DerivedArtifactJobHandler, prepare)


def create_app(
    library_root: Path,
    *,
    pdf_extractor: PdfExtractor = "original",
    marker_original_fallback: bool = False,
    marker_policy: Path = DEFAULT_MARKER_POLICY,
    runtime: RagiRuntime | None = None,
    upload_manager: UploadManager | None = None,
    repository: RepositoryReader | None = None,
    wiki_reader: WikiReader | None = None,
    reader_assembly: ReaderAssembly | None = None,
    retrieval_profile: LibraryRetrievalProfile = RAGI_TABLE_ROUTING_PROFILE,
    evidence_lane_profile: EvidenceLaneProfile | None = None,
    efficiency_profile: LibraryEfficiencyProfile = PRODUCTION_LIBRARY_EFFICIENCY,
    document_routing_profiles: LearnedIndexProfileBundle | None = None,
    document_routing_hardening: DocumentRoutingHardeningReadinessView | None = None,
    hierarchical_document_capability: HierarchicalDocumentReadingCapabilityView | None = None,
    semantic_concurrency_limit: int | None = None,
    qa_trace_root: Path | None = None,
    run_workers: bool = True,
    project_selection_enabled: bool = False,
    rollback_unified_chat: bool = False,
    single_chat_enabled: bool = False,
    full_text_chat: bool = False,
    chat_study_options: ChatStudyOptions | None = None,
    recycle_bin: RecycleBinAdapter | None = None,
    lifecycle_service: KnowledgeBodyLifecycleService | None = None,
    saved_body_root: Path | None = None,
    topic_card_projector: TopicCardProjector | None = None,
    graph_preview_renderer: GraphPreviewRenderer | None = None,
    reasoning_settings_enabled: bool = False,
    reranked_reader: ReaderAssembly | None = None,
) -> FastAPI:
    selected_chat_enabled = project_selection_enabled and not rollback_unified_chat
    if full_text_chat:
        if chat_study_options is not None:
            raise ValueError("the application reader cannot use a study configuration")
        single_chat_enabled = True
    if single_chat_enabled and not selected_chat_enabled:
        raise ValueError("single Chat requires topic selection")
    if chat_study_options is not None and (runtime is not None or not single_chat_enabled):
        raise ValueError("set study options on the single Chat worker at construction")
    if runtime is not None and single_chat_enabled:
        runtime.single_chat_enabled = True
    if hierarchical_document_capability is not None and not isinstance(
        hierarchical_document_capability, HierarchicalDocumentReadingCapabilityView
    ):
        raise ValueError("injected hierarchical document capability must be a legacy v1-v3 view")
    if semantic_concurrency_limit not in {None, 1, 2}:
        raise ValueError("semantic concurrency limit must be one or two")
    if runtime is not None and qa_trace_root is not None:
        if runtime.qa_trace_root != qa_trace_root:
            raise ValueError("injected runtime uses a different answer trace root")
    if document_routing_profiles is not None:
        validate_document_routing_profiles(document_routing_profiles)
    if document_routing_hardening is not None and document_routing_profiles is None:
        raise ValueError("document-routing hardening requires the explicit routing profile bundle")
    if (
        document_routing_hardening is not None
        and document_routing_profiles is not None
        and document_routing_hardening.routing_index_profile_digest
        != document_routing_profiles.index.digest
    ):
        raise ValueError("document-routing hardening profile identity differs")
    root = library_root.expanduser().absolute()
    ordinary_reader = reader_assembly
    ordinary_retrieval = retrieval_profile
    reranker_setup = RerankerSetup(root) if reranked_reader is not None else None
    reasoning_base_reader = reader_assembly
    reasoning_selection = None
    if reasoning_settings_enabled:
        from super_rag.ragi.reasoning_settings import load_selection, selected_reader

        if reader_assembly is None or runtime is not None:
            raise ValueError("reasoning settings require an application reader")
        reasoning_selection = load_selection(root)
        reader_assembly = selected_reader(reader_assembly, reasoning_selection)
    if runtime is not None:
        knowledge_bodies = runtime.knowledge_bodies
    elif lifecycle_service is not None:
        knowledge_bodies = lifecycle_service.store
    else:
        knowledge_bodies = KnowledgeBodyStore(root, saved_body_root=saved_body_root)
    if knowledge_bodies.root != root.resolve():
        raise ValueError("knowledge-body store belongs to another application root")
    if lifecycle_service is not None and (
        lifecycle_service.store.root != knowledge_bodies.root
        or lifecycle_service.store.saved_body_root != knowledge_bodies.saved_body_root
    ):
        raise ValueError("lifecycle service and runtime use different knowledge-body stores")
    if saved_body_root is not None and knowledge_bodies.saved_body_root != (
        saved_body_root.expanduser().absolute().resolve(strict=False)
    ):
        raise ValueError("configured saved-body store differs from supplied runtime state")
    active_body_pointer = knowledge_bodies.read_active_pointer()
    body_root = (
        knowledge_bodies.active_body_root
        if active_body_pointer is not None
        else knowledge_bodies.state_root / "uninitialized-body"
    )
    if runtime is not None:
        if runtime.store.root != body_root.resolve():
            raise ValueError("runtime document store is not the active knowledge body")
        store = runtime.store
    else:
        store = DocumentLibraryStore(body_root)
    store.initialize()

    def active_wiki_body_provenance() -> WikiKnowledgeBodyProvenance | None:
        pointer = knowledge_bodies.read_active_pointer()
        if pointer is None:
            return None
        roots = pointer.component_roots
        return WikiKnowledgeBodyProvenance(
            body_id=pointer.body_id,
            working_instance_id=pointer.working_instance_id,
            base_saved_body_version_id=pointer.base_saved_body_version_id,
            parent_version_id=pointer.parent_version_id,
            active_epoch=pointer.active_epoch,
            mutation_sequence=pointer.mutation_sequence,
            component_roots=WikiKnowledgeBodyComponentRoots(
                corpus=roots.corpus,
                sources=roots.sources,
                retrieval_artifacts=roots.retrieval_artifacts,
                wiki=roots.wiki,
                question_graph=roots.question_graph,
                sealed_provenance=roots.sealed_provenance,
            ),
        )

    database = runtime.database if runtime is not None else RagiDatabase(root)
    preview_renderer = graph_preview_renderer or RingSvgGraphPreviewRenderer()
    preview_store = TopicPreviewStore(
        knowledge_bodies.saved_body_root / "presentation" / "topic-previews"
    )
    preview_projector = SavedTopicPreviewProjector(
        knowledge_bodies,
        preview_store,
        preview_renderer,
    )
    card_projector = topic_card_projector or TopicCardProjector(
        preview_provider=ConfiguredTopicPreviewProvider(preview_store, preview_renderer)
    )
    database.initialize()
    stop_event = Event()
    csrf_secret = secrets.token_bytes(32)
    mutation_limiter = LocalMutationLimiter()
    admission_lock = Lock()
    end_modifications_lock = Lock()
    integrity_check_lock = Lock()
    provider_readiness_lock = Lock()
    learned_preparation_lock = Lock()
    saved_search_build_lock = Lock()
    representation_catalogue_lock = Lock()
    representation_catalogues: dict[str, FileBackedRepresentationCatalogue] = {}
    internal_reference_runtime_lock = Lock()
    internal_reference_runtimes: dict[tuple[str, str, str], InternalReferenceRuntime] = {}
    learned_profiles = None
    embedding_provider = None
    reranker_provider = None
    learned_dense_index_store = None
    if retrieval_profile.learned_index_profile_id is not None:
        from super_rag.retrieval.learned_profiles import (
            learned_index_profile_bundle_by_id,
        )
        from super_rag.retrieval.ollama_embedding import (
            OllamaEmbeddingProvider,
            OllamaRuntimeCompatibilityStore,
        )

        learned_profiles = learned_index_profile_bundle_by_id(
            retrieval_profile.learned_index_profile_id
        )
        learned_dense_index_store = PersistentLearnedDenseIndexStore(store.root)
        embedding_provider = OllamaEmbeddingProvider(
            learned_profiles.model,
            compatibility_store=OllamaRuntimeCompatibilityStore(
                root / "state" / "ollama-runtime-acceptance.json"
            ),
        )
        if retrieval_profile.reranker_profile is not None:
            from super_rag.retrieval.learned_profiles import QWEN3_RERANKER_4B_MODEL
            from super_rag.retrieval.local_reranker import LoopbackRerankerProvider

            reranker_provider = LoopbackRerankerProvider(QWEN3_RERANKER_4B_MODEL)
    observed_provider_readiness = None
    observed_reranker_ready: bool | None = None
    observed_reranker_reason: str | None = None
    configured_application_profile_id = (
        reader_assembly.application_runtime_profile_id if reader_assembly is not None else None
    )
    hierarchical_inventory_store = None
    hierarchical_inventory_profile = None
    if configured_application_profile_id == "ragi-application-v0.1":
        from super_rag.retrieval.context_inventory import (
            CODEX_LUNA_BYTE_BOUND_CONTEXT_INVENTORY_PROFILE_V2,
            ContextInventoryArtifactStore,
        )

        hierarchical_inventory_profile = CODEX_LUNA_BYTE_BOUND_CONTEXT_INVENTORY_PROFILE_V2
        hierarchical_inventory_store = ContextInventoryArtifactStore(
            store.root / "derived" / "hierarchical-document-reading"
        )

    def observe_learned_providers(*, startup: bool = False) -> None:
        nonlocal observed_provider_readiness, observed_reranker_ready
        nonlocal observed_reranker_reason
        if learned_profiles is None or embedding_provider is None:
            return
        with provider_readiness_lock:
            if startup:
                try:
                    observed_provider_readiness = embedding_provider.prepare_startup(
                        timeout_seconds=30.0,
                    )
                except OSError:
                    LOGGER.exception("Could not save Ollama runtime verification")
            if not startup or observed_provider_readiness is None:
                current_readiness = embedding_provider.readiness(
                    learned_profiles.model,
                    timeout_seconds=5.0,
                )
                same_rejected_runtime = (
                    current_readiness.reason_code == LearnedRetrievalFailureCode.runtime_version_unaccepted
                    and observed_provider_readiness is not None
                    and observed_provider_readiness.reason_code == LearnedRetrievalFailureCode.runtime_behavior_mismatch
                    and current_readiness.observed_provider_runtime_version
                    == observed_provider_readiness.observed_provider_runtime_version
                )
                if not same_rejected_runtime:
                    observed_provider_readiness = current_readiness
            if reranker_provider is not None:
                try:
                    observed_reranker_ready = reranker_provider.readiness(timeout_seconds=5.0)
                    observed_reranker_reason = None
                except Exception:
                    observed_reranker_ready = False
                    observed_reranker_reason = "reranker_provider_unavailable"

    def schedule_learned_preparation(
        expected_generation_id: str | None = None,
        *,
        observe_providers: bool = True,
    ) -> tuple[JobRecord, ...]:
        """Queue missing generation-bound search artifacts after corpus changes."""

        with learned_preparation_lock:
            pending_ingestion = any(
                job.state in {JobState.queued, JobState.leased, JobState.running}
                for job in database.list_jobs(kind=JobKind.ingestion)
            )
            if pending_ingestion:
                # The ingestion worker is a single durable lane. Waiting for its final
                # queued document avoids building artifacts for intermediate generations.
                return ()
            metadata = store.active_generation_metadata()
            if metadata is None:
                return ()
            generation_id = metadata.generation.generation_id
            if expected_generation_id is not None and expected_generation_id != generation_id:
                return ()
            if (
                observe_providers
                and learned_profiles is not None
                and embedding_provider is not None
            ):
                observe_learned_providers()

            existing_subjects = {
                (job.kind, job.generation_id, job.component_profile_digest)
                for job in database.list_jobs()
                if not (
                    job.state == JobState.terminal_failure
                    and (
                        job.error_code == "knowledge_body_binding_mismatch"
                        or job.kind == JobKind.paragraph_lexical_index
                    )
                )
            }
            queue = LearnedIndexJobQueue(database)
            scheduled: list[JobRecord] = []

            def submit_missing(
                kind: JobKind,
                profile_digest: str,
                *,
                idempotency_suffix: str | None = None,
                allow_existing_subject: bool = False,
            ) -> None:
                subject = (kind, generation_id, profile_digest)
                if subject in existing_subjects and not allow_existing_subject:
                    return
                suffix = idempotency_suffix or (
                    "v3" if kind == JobKind.paragraph_lexical_index else "v2"
                )
                idempotency_key = (
                    f"automatic:{kind.value}:{generation_id}:{profile_digest}:{suffix}"
                )
                if (
                    allow_existing_subject
                    and database.get_job_by_idempotency(kind, idempotency_key) is not None
                ):
                    return
                scheduled.append(
                    queue.submit(
                        kind=kind,
                        generation_id=generation_id,
                        component_profile_digest=profile_digest,
                        idempotency_key=idempotency_key,
                    )
                )
                existing_subjects.add(subject)

            if retrieval_profile.paragraph_mode != "none":
                lexical_digest = persistent_lexical_profile_digest(
                    metadata,
                    retrieval_profile,
                )
                lexical_root = store.root / "indexes" / "paragraph-bm25"
                if (
                    persistent_lexical_status(
                        metadata,
                        retrieval_profile,
                        root=lexical_root,
                    )
                    is None
                ):
                    lexical_jobs = tuple(
                        job
                        for job in database.list_jobs(kind=JobKind.paragraph_lexical_index)
                        if (
                            job.generation_id == generation_id
                            and job.component_profile_digest == lexical_digest
                        )
                    )
                    lexical_is_active_or_retryable = any(
                        job.state
                        in {
                            JobState.queued,
                            JobState.leased,
                            JobState.running,
                            JobState.retryable_failure,
                        }
                        for job in lexical_jobs
                    )
                    if not lexical_is_active_or_retryable:
                        # A completed v3 job may have written the artifact before
                        # the cache-key revision. Queue one v4 mapping repair for
                        # that bounded case; other terminal failures retain the
                        # ordinary v3 retry path below.
                        lexical_needs_cache_key_repair = any(
                            job.state == JobState.completed
                            and job.idempotency_key is not None
                            and job.idempotency_key.endswith(":v3")
                            for job in lexical_jobs
                        )
                        lexical_suffix = "v4" if lexical_needs_cache_key_repair else "v3"
                        allow_existing_lexical = lexical_needs_cache_key_repair
                        pointer = knowledge_bodies.read_active_pointer()
                        if pointer is not None:
                            for previous_job in lexical_jobs:
                                if previous_job.state != JobState.completed:
                                    continue
                                previous_binding = database.get_operational_body_binding(
                                    "job", previous_job.job_id
                                ).binding
                                if previous_binding is not None and (
                                    previous_binding.body_id != pointer.body_id
                                    or previous_binding.working_instance_id
                                    != pointer.working_instance_id
                                ):
                                    # Restoring a topic retains global job history,
                                    # but may predate that other instance's index.
                                    # One stable key bounds repair across restarts
                                    # and later publication mutations or failures.
                                    instance_digest = canonical_digest(
                                        {
                                            "body_id": pointer.body_id,
                                            "working_instance_id": pointer.working_instance_id,
                                        }
                                    ).removeprefix("sha256:")
                                    lexical_suffix = f"restored-{instance_digest}:v1"
                                    allow_existing_lexical = True
                                    break
                        submit_missing(
                            JobKind.paragraph_lexical_index,
                            lexical_digest,
                            idempotency_suffix=lexical_suffix,
                            allow_existing_subject=allow_existing_lexical,
                        )

            if learned_profiles is None or embedding_provider is None:
                return tuple(scheduled)

            if retrieval_profile.reference_traversal_policy is not None:
                reference_path = InternalReferenceArtifactStore(store.root).manifest_path(
                    generation_id,
                    effective_internal_reference_profile_digest(store),
                )
                if not reference_path.exists():
                    submit_missing(
                        JobKind.internal_reference_projection,
                        effective_internal_reference_profile_digest(store),
                    )

            dense_status = PersistentLearnedDenseIndexStore(store.root).status(
                generation_id,
                learned_profiles.index.digest,
            )
            provider_ready = (
                observed_provider_readiness is not None
                and observed_provider_readiness.state == EmbeddingReadinessState.ready
            )
            if provider_ready and dense_status.state == EmbeddingReadinessState.not_ready:
                submit_missing(JobKind.dense_index, learned_profiles.index.digest)
            if (
                hierarchical_inventory_profile is not None
                and hierarchical_inventory_store is not None
                and not hierarchical_inventory_store.manifest_path(
                    generation_id,
                    hierarchical_inventory_profile.digest,
                    canonical_digest({"access_scope": ["public"]}),
                ).exists()
                and (
                    JobKind.context_inventory,
                    generation_id,
                    hierarchical_inventory_profile.digest,
                )
                not in existing_subjects
            ):
                from super_rag.retrieval.context_inventory import ContextInventoryJobQueue

                scheduled.append(
                    ContextInventoryJobQueue(database).submit(
                        generation_id=generation_id,
                        profile_digest=hierarchical_inventory_profile.digest,
                        idempotency_key=(
                            f"automatic:context-inventory:{generation_id}:"
                            f"{hierarchical_inventory_profile.digest}:v2"
                        ),
                        created_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                    )
                )
            return tuple(scheduled)

    def schedule_learned_preparation_for_open_topic(active_runtime: RagiRuntime) -> None:
        with active_runtime.body_operation() as lease:
            if (
                lease is not None
                and lease.binding.body_id != NO_TOPIC_WORKSPACE_ID
                and not active_runtime.active_topic_paused.is_set()
            ):
                schedule_learned_preparation(observe_providers=False)

    shared_retrieval_index_cache: LocalLibraryIndexCache | None = None
    if runtime is None:
        if reader_assembly is None:
            from super_rag.library.reader_factory import build_reader_assembly
            from super_rag.retrieval.answer_pipeline import ReaderVariant

            reader_assembly = build_reader_assembly(reader_variant=ReaderVariant.legacy)
        integrated_profile = reader_assembly.integrated_profile
        if (
            evidence_lane_profile is None
            and reader_assembly.question_requirement_planner is not None
        ):
            from super_rag.runtime.integrated_profile import (
                QUERY_PLANNED_REQUIREMENT_WAVE_PROFILE,
                QUERY_PLANNED_WALKING_SKELETON_PROFILE,
            )

            if retrieval_profile.profile_id == "ragi-bm25-paragraph-child-parent.v1":
                integrated_profile = QUERY_PLANNED_WALKING_SKELETON_PROFILE
            elif retrieval_profile.profile_id == "ragi-bm25-paragraph-requirement-wave.v1":
                integrated_profile = QUERY_PLANNED_REQUIREMENT_WAVE_PROFILE
        if (
            evidence_lane_profile is None
            and retrieval_profile.profile_id == "ragi-bm25-paragraph-child-parent.v1"
        ):
            from super_rag.runtime.integrated_profile import (
                PARAGRAPH_CHILD_PARENT_SEMANTIC_READER_PROFILE,
                SEMANTIC_READER_CANDIDATE_PROFILE,
            )

            if integrated_profile.profile_id == SEMANTIC_READER_CANDIDATE_PROFILE.profile_id:
                integrated_profile = PARAGRAPH_CHILD_PARENT_SEMANTIC_READER_PROFILE
        shared_retrieval_index_cache = (
            LocalLibraryIndexCache(
                max_entries=efficiency_profile.maximum_cached_generations,
                persistent_root=store.root / "indexes" / "paragraph-bm25",
            )
            if efficiency_profile.generation_index_cache_enabled
            else None
        )

        def runtime_representation_catalogue(snapshot) -> FileBackedRepresentationCatalogue:
            generation_id = snapshot.generation.generation_id
            with representation_catalogue_lock:
                cached = representation_catalogues.get(generation_id)
                if cached is not None:
                    store.release_paragraph_bundle_cache(snapshot)
                    return cached
                bundles = store.load_paragraph_bundles(snapshot)
                catalogue = FileBackedRepresentationCatalogue(
                    root=store.root,
                    references=snapshot.paragraph_artifacts,
                    bundles=bundles,
                    source_order_by_leaf_id={
                        leaf.leaf_id: leaf.source_order for leaf in snapshot.leaves
                    },
                    document_id_by_leaf_id={
                        leaf.leaf_id: leaf.document_id for leaf in snapshot.leaves
                    },
                    maximum_cached_artifacts=128,
                )
                representation_catalogues.clear()
                representation_catalogues[generation_id] = catalogue
                store.release_paragraph_bundle_cache(snapshot)
                del bundles
                gc.collect()
                return catalogue

        def runtime_internal_references(snapshot) -> InternalReferenceRuntime:
            generation_id = snapshot.generation.generation_id
            # Authenticate current inputs before accepting even an in-memory hit.
            # A reviewed association can change identity within one generation.
            cache_key = (
                generation_id,
                effective_internal_reference_profile_digest(store),
                authenticated_internal_reference_structure_digest(store),
            )
            with internal_reference_runtime_lock:
                cached = internal_reference_runtimes.get(cache_key)
                if cached is not None:
                    return cached
                opened = open_internal_reference_runtime(
                    store,
                    retrieval_profile=retrieval_profile,
                    resolver_profile_digest=resolver_profile_digest,
                )
                internal_reference_runtimes.clear()
                internal_reference_runtimes[cache_key] = opened
                return opened

        retrieval_provider_factory = None
        index_job_handlers: dict[JobKind, DerivedArtifactJobHandler] | None = None
        if retrieval_profile.learned_index_profile_id is not None:
            assert learned_profiles is not None
            assert embedding_provider is not None
            if (
                retrieval_profile.reference_traversal_policy is not None
                and reader_assembly.semantic_pipeline_profile is None
            ):
                raise ValueError(
                    "semantic reference traversal requires a semantic pipeline profile"
                )
            resolver_profile_digest = (
                reader_assembly.semantic_pipeline_profile.profile_digest
                if reader_assembly.semantic_pipeline_profile is not None
                else ""
            )

            def retrieval_provider_factory(
                *, snapshot, question, question_plan, request_started_ns
            ):
                active_snapshot = store.active_snapshot()
                if (
                    active_snapshot is None
                    or snapshot.generation.generation_id != active_snapshot.generation.generation_id
                ):
                    raise ValueError("learned retrieval snapshot is no longer active")
                representation_catalogue = runtime_representation_catalogue(snapshot)
                learned_dense_runtime = open_learned_dense_runtime(
                    store,
                    retrieval_profile=retrieval_profile,
                    provider=embedding_provider,
                    index_store=learned_dense_index_store,
                )
                return LocalLibraryProvider(
                    snapshot,
                    top_k=question.top_k,
                    profile=retrieval_profile,
                    index_cache=shared_retrieval_index_cache,
                    request_started_ns=request_started_ns,
                    representation_catalogue=representation_catalogue,
                    question_requirement_plan=question_plan,
                    semantic_authoritative=(reader_assembly.semantic_pipeline_profile is not None),
                    caption_discovery_enabled=(
                        caption_discovery_enabled_for_profile(retrieval_profile)
                    ),
                    learned_dense_runtime=learned_dense_runtime,
                    table_composite_guard=RetainedTableCompositeGuard(store, snapshot),
                    learned_reranker_runtime=(
                        open_learned_reranker_runtime(retrieval_profile=retrieval_profile)
                        if retrieval_profile.reranker_profile is not None
                        else None
                    ),
                    internal_reference_runtime_factory=lambda: (
                        runtime_internal_references(snapshot)
                        if retrieval_profile.reference_traversal_policy is not None
                        else None
                    ),
                )

            index_job_handlers = {
                kind: cast(DerivedArtifactJobHandler, handler)
                for kind, handler in learned_index_job_handlers(
                    store,
                    retrieval_profile=retrieval_profile,
                    provider=embedding_provider,
                ).items()
            }
        if (
            retrieval_profile.paragraph_mode != "none"
            and shared_retrieval_index_cache is not None
            and shared_retrieval_index_cache.persistent_root is not None
        ):
            index_job_handlers = dict(index_job_handlers or {})
            index_job_handlers[JobKind.paragraph_lexical_index] = _paragraph_lexical_job_handler(
                store,
                retrieval_profile=retrieval_profile,
                lexical_root=shared_retrieval_index_cache.persistent_root,
            )
        ordinary_hierarchical_executor = None
        if configured_application_profile_id == "ragi-application-v0.1":
            from super_rag.library.ordinary_hierarchical import (
                build_ordinary_hierarchical_question_executor,
            )

            ordinary_hierarchical_executor = build_ordinary_hierarchical_question_executor(
                store=store,
                retrieval_profile_id=retrieval_profile.profile_id,
                retrieval_profile_digest=canonical_digest(
                    retrieval_profile.model_dump(mode="json")
                ),
            )
            from super_rag.retrieval.context_inventory import context_inventory_job_handler

            index_job_handlers = dict(index_job_handlers or {})
            assert hierarchical_inventory_store is not None
            assert hierarchical_inventory_profile is not None
            index_job_handlers[JobKind.context_inventory] = context_inventory_job_handler(
                library_store=store,
                artifact_store=hierarchical_inventory_store,
                access_partition_digest=canonical_digest({"access_scope": ["public"]}),
                profile=hierarchical_inventory_profile,
            )
        application = DocumentLibraryApplication(
            store,
            pdf_tool_library_root=root,
            reconstructor=ContainedPdfReconstructor(
                scratch_root=store.scratch / "reconstruction",
                limits=WEB_RECONSTRUCTION_LIMITS,
                cancel_requested=stop_event.is_set,
                component_registry_profile=(
                    reader_assembly.reconstruction_registry_profile
                    if reader_assembly is not None
                    else "reference.v1"
                ),
            ),
            reader_variant=reader_assembly.reader_variant,
            semantic_requirement_grounder=(reader_assembly.semantic_requirement_grounder),
            question_requirement_planner=reader_assembly.question_requirement_planner,
            follow_up_proposer=reader_assembly.follow_up_proposer,
            integrated_profile=integrated_profile,
            request_budget=reader_assembly.request_budget,
            semantic_pipeline_profile=reader_assembly.semantic_pipeline_profile,
            writer_input_policy=reader_assembly.writer_input_policy,
            semantic_disclosure_authority=(reader_assembly.semantic_disclosure_authority),
            retrieval_profile=retrieval_profile,
            evidence_lane_profile=evidence_lane_profile
            or (
                ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES
                if reader_assembly.semantic_pipeline_profile is not None
                and reader_assembly.semantic_pipeline_profile.profile_id.endswith(
                    "semantic-pipeline.v2"
                )
                else QUERY_PLANNED_EVIDENCE_LANES
                if reader_assembly.question_requirement_planner is not None
                or reader_assembly.semantic_pipeline_profile is not None
                else named_evidence_lane_profiles()["ragi-evidence-lanes-production.v1"]
            ),
            efficiency_profile=efficiency_profile,
            retrieval_index_cache=shared_retrieval_index_cache,
            application_runtime_profile_id=(reader_assembly.application_runtime_profile_id),
            application_runtime_profile_digest=(reader_assembly.application_runtime_profile_digest),
            codex_client_admission_policy=(reader_assembly.codex_client_admission_policy),
            semantic_concurrency_limit=semantic_concurrency_limit,
            logical_body_id=(
                active_body_pointer.body_id
                if active_body_pointer is not None
                else LEGACY_DEVELOPMENT_LOGICAL_BODY_ID
            ),
            knowledge_body_provenance_provider=active_wiki_body_provenance,
            retrieval_provider_factory=retrieval_provider_factory,
            ordinary_hierarchical_executor=ordinary_hierarchical_executor,
            qa_trace_root=qa_trace_root,
        )
        runtime = RagiRuntime(
            root,
            database,
            DocumentLibraryServices(application),
            default_evidence_lane_profile_id=application.evidence_lane_profile.profile_id,
            single_chat_enabled=single_chat_enabled,
            chat_study_options=chat_study_options,
            answer_detail_supported=bool(
                reader_assembly.semantic_pipeline_profile is not None
                and reader_assembly.semantic_pipeline_profile.answer_detail_policy_bundle
                is not None
            ),
            index_job_handlers=index_job_handlers,
            learned_preparation=schedule_learned_preparation,
            knowledge_body_store=knowledge_bodies,
            document_store=store,
            qa_trace_root=qa_trace_root,
            saved_search_budget=reader_assembly.request_budget,
        )
    elif reader_assembly is not None:
        raise ValueError("reader assembly cannot be supplied with an existing runtime")
    elif learned_profiles is not None and runtime.learned_preparation is None:
        runtime.learned_preparation = schedule_learned_preparation
    semantic_profile = (
        reader_assembly.semantic_pipeline_profile if reader_assembly is not None else None
    )
    semantic_concurrency_policy = (
        semantic_profile.concurrency_policy if semantic_profile is not None else None
    )
    configured_semantic_width = (
        semantic_concurrency_policy.maximum_request_width
        if semantic_concurrency_policy is not None
        else 1
    )
    effective_semantic_width = min(
        configured_semantic_width,
        semantic_concurrency_limit
        if semantic_concurrency_limit is not None
        else configured_semantic_width,
    )

    def learned_readiness() -> LearnedRetrievalReadinessView:
        metadata = store.active_generation_metadata()
        routing_view = (
            document_routing_readiness(
                library_root=store.root,
                database=database,
                generation_id=(metadata.generation.generation_id if metadata is not None else None),
                profiles=document_routing_profiles,
            )
            if document_routing_profiles is not None
            else None
        )
        hardening_view = document_routing_hardening
        if (
            hardening_view is not None
            and routing_view is not None
            and (
                hardening_view.generation_id != routing_view.generation_id
                or hardening_view.routing_index_profile_digest
                != routing_view.component_profile_digest
                or hardening_view.routing_manifest_digest != routing_view.manifest_digest
                or routing_view.state != "ready"
            )
        ):
            hardening_view = hardening_view.model_copy(
                update={
                    "overall_state": (
                        "deactivated"
                        if routing_view.state == "deactivated"
                        else "failed"
                        if routing_view.state == "failed"
                        else "not_ready"
                    ),
                    "route_state": (
                        "deactivated"
                        if routing_view.state == "deactivated"
                        else "corrupt"
                        if routing_view.state == "failed"
                        and routing_view.reason_code == "document_routing_artifact_invalid"
                        else "failed"
                        if routing_view.state == "failed"
                        else "indexing"
                        if routing_view.state == "indexing"
                        else "stale"
                    ),
                    "local_retrieval_state": "not_ready",
                    "recovery_state": "not_ready",
                    "routing_manifest_digest": routing_view.manifest_digest,
                    "measurement_id": None,
                    "measurement": None,
                    "limitation_code": "document_routing_hardening_identity_stale",
                }
            )
        if learned_profiles is None:
            disabled = LearnedComponentReadinessView(
                kind=LearnedArtifactKind.dense,
                required=False,
                state="disabled",
            )
            return LearnedRetrievalReadinessView(
                selected=False,
                retrieval_profile_id=retrieval_profile.profile_id,
                overall_state="disabled",
                provider=LearnedProviderReadinessView(required=False, state="disabled"),
                dense_index=disabled,
                internal_references=LearnedComponentReadinessView(
                    kind=LearnedArtifactKind.internal_references,
                    required=False,
                    state="disabled",
                ),
                document_routing=routing_view,
                document_routing_hardening=hardening_view,
                rollback_command=(
                    "SUPER_RAG_APPLICATION_PROFILE=ragi-application-codex-semantic-v2 ./run.sh"
                ),
            )
        provider_observation = observed_provider_readiness
        setup_command: str | None = f"ollama pull {learned_profiles.model.install_name}"
        provider_recovery = None
        if provider_observation is not None:
            version = provider_observation.observed_provider_runtime_version
            reason = provider_observation.reason_code
            if reason == LearnedRetrievalFailureCode.runtime_behavior_mismatch:
                setup_command = None
                provider_recovery = (
                    f"Ollama {version} returned different embeddings. Switch to Ollama "
                    f"{learned_profiles.model.admitted_provider_runtime_version} and restart RAGI."
                )
            elif reason == LearnedRetrievalFailureCode.runtime_version_unaccepted:
                setup_command = None
                provider_recovery = (
                    "Check Ollama compatibility in Settings. Semantic search requires "
                    "an Ollama release that returns the verified embeddings."
                )
        provider_view = LearnedProviderReadinessView(
            required=True,
            state=(
                "unchecked"
                if provider_observation is None
                else "ready"
                if provider_observation.state == EmbeddingReadinessState.ready
                else "not_ready"
            ),
            model_profile_id=learned_profiles.model.profile_id,
            model_profile_digest=learned_profiles.model.digest,
            install_name=learned_profiles.model.install_name,
            output_dimensions=learned_profiles.model.output_dimensions,
            observed_runtime_version=(
                provider_observation.observed_provider_runtime_version
                if provider_observation is not None
                else None
            ),
            reason_code=(
                provider_observation.reason_code.value
                if provider_observation is not None and provider_observation.reason_code is not None
                else None
            ),
            recovery_message=provider_recovery,
        )
        reranker_required = retrieval_profile.reranker_profile is not None
        reranker_view = LearnedProviderReadinessView(
            required=reranker_required,
            state=(
                "disabled"
                if not reranker_required
                else "unchecked"
                if observed_reranker_ready is None
                else "ready"
                if observed_reranker_ready
                else "not_ready"
            ),
            model_profile_id=(
                reranker_provider.profile.profile_id if reranker_provider is not None else None
            ),
            model_profile_digest=(
                reranker_provider.profile.digest if reranker_provider is not None else None
            ),
            install_name=(
                reranker_provider.profile.model_id if reranker_provider is not None else None
            ),
            reason_code=observed_reranker_reason,
            recovery_message=(
                "Check that the local reranker service is running with the model and revision "
                "selected for this search profile. Then open Recovery and diagnostics and "
                "choose Recheck local models."
                if reranker_required and observed_reranker_ready is False else None
            ),
        )
        if metadata is None:
            return LearnedRetrievalReadinessView(
                selected=True,
                retrieval_profile_id=retrieval_profile.profile_id,
                overall_state="corpus_not_ready",
                fusion_profile_id=(
                    retrieval_profile.learned_fusion_profile.profile_id
                    if retrieval_profile.learned_fusion_profile is not None
                    else None
                ),
                provider=provider_view,
                reranker_provider=reranker_view,
                dense_index=LearnedComponentReadinessView(
                    kind=LearnedArtifactKind.dense,
                    required=True,
                    state="corpus_not_ready",
                ),
                internal_references=LearnedComponentReadinessView(
                    kind=LearnedArtifactKind.internal_references,
                    required=True,
                    state="corpus_not_ready",
                ),
                document_routing=routing_view,
                document_routing_hardening=hardening_view,
                setup_command=setup_command,
                rollback_command=(
                    "SUPER_RAG_APPLICATION_PROFILE=ragi-application-codex-semantic-v2 ./run.sh"
                ),
            )
        generation_id = metadata.generation.generation_id

        def active_job(kind: JobKind, profile_digest: str) -> JobRecord | None:
            return next(
                (
                    job
                    for job in database.list_jobs(kind=kind)
                    if job.generation_id == generation_id
                    and job.component_profile_digest == profile_digest
                    and job.state in {JobState.queued, JobState.leased, JobState.running}
                ),
                None,
            )

        def retryable_job(kind: JobKind, profile_digest: str) -> JobRecord | None:
            return next(
                (
                    job
                    for job in database.list_jobs(kind=kind)
                    if job.generation_id == generation_id
                    and job.component_profile_digest == profile_digest
                    and job.state == JobState.retryable_failure
                ),
                None,
            )

        def terminal_job(kind: JobKind, profile_digest: str) -> JobRecord | None:
            return next(
                (
                    job
                    for job in database.list_jobs(kind=kind)
                    if job.generation_id == generation_id
                    and job.component_profile_digest == profile_digest
                    and job.state == JobState.terminal_failure
                ),
                None,
            )

        lexical_digest = persistent_lexical_profile_digest(
            metadata,
            retrieval_profile,
        )
        lexical_artifact = persistent_lexical_status(
            metadata,
            retrieval_profile,
            root=store.root / "indexes" / "paragraph-bm25",
        )
        lexical_job = active_job(JobKind.paragraph_lexical_index, lexical_digest)
        lexical_retry = retryable_job(JobKind.paragraph_lexical_index, lexical_digest)
        lexical_terminal = terminal_job(JobKind.paragraph_lexical_index, lexical_digest)
        lexical_state: Literal["not_ready", "indexing", "ready", "failed"]
        if lexical_job is not None:
            lexical_state = "indexing"
        elif lexical_artifact is not None:
            lexical_state = "ready"
        elif lexical_retry is not None or lexical_terminal is not None:
            lexical_state = "failed"
        else:
            lexical_state = "not_ready"
        lexical_view = LearnedComponentReadinessView(
            kind=LearnedArtifactKind.lexical,
            required=True,
            state=lexical_state,
            generation_id=generation_id,
            component_profile_digest=lexical_digest,
            manifest_digest=(
                lexical_artifact.index_digest if lexical_artifact is not None else None
            ),
            active_job=lexical_job,
            progress=database.running_job_progress(lexical_job),
            retryable_job=lexical_retry,
            terminal_job=(
                lexical_terminal if lexical_state == "failed" and lexical_retry is None else None
            ),
            reason_code=("paragraph_lexical_build_failed" if lexical_state == "failed" else None),
        )

        dense_status = PersistentLearnedDenseIndexStore(store.root).status(
            generation_id,
            learned_profiles.index.digest,
        )
        dense_job = active_job(JobKind.dense_index, learned_profiles.index.digest)
        dense_retry = retryable_job(JobKind.dense_index, learned_profiles.index.digest)
        dense_terminal = terminal_job(JobKind.dense_index, learned_profiles.index.digest)
        dense_state: Literal["not_ready", "indexing", "ready", "deactivated", "failed"]
        if dense_job is not None:
            dense_state = "indexing"
        elif dense_status.state == EmbeddingReadinessState.ready:
            dense_state = "ready"
        elif dense_status.state == EmbeddingReadinessState.deactivated:
            dense_state = "deactivated"
        elif dense_retry is not None:
            dense_state = "failed"
        elif dense_terminal is not None:
            dense_state = "failed"
        elif dense_status.state == EmbeddingReadinessState.failed:
            dense_state = "failed"
        else:
            dense_state = "not_ready"
        dense_reason = None
        if dense_state == "failed":
            dense_reason = (
                "dense_index_build_failed"
                if dense_retry is not None or dense_terminal is not None
                else "dense_index_invalid"
            )
        dense_view = LearnedComponentReadinessView(
            kind=LearnedArtifactKind.dense,
            required=True,
            state=dense_state,
            generation_id=generation_id,
            component_profile_digest=learned_profiles.index.digest,
            manifest_digest=(
                dense_status.manifest_digest if dense_state in {"ready", "deactivated"} else None
            ),
            active_job=dense_job,
            progress=database.running_job_progress(dense_job),
            retryable_job=dense_retry,
            terminal_job=(
                dense_terminal if dense_state == "failed" and dense_retry is None else None
            ),
            reason_code=dense_reason,
        )
        reference_required = retrieval_profile.reference_traversal_policy is not None
        reference_manifest_path = InternalReferenceArtifactStore(store.root).manifest_path(
            generation_id,
            effective_internal_reference_profile_digest(store),
        )
        reference_job = active_job(
            JobKind.internal_reference_projection,
            effective_internal_reference_profile_digest(store),
        )
        reference_retry = retryable_job(
            JobKind.internal_reference_projection,
            effective_internal_reference_profile_digest(store),
        )
        reference_terminal = terminal_job(
            JobKind.internal_reference_projection,
            effective_internal_reference_profile_digest(store),
        )
        reference_manifest_digest = None
        reference_state: Literal[
            "disabled", "not_ready", "indexing", "ready", "deactivated", "failed"
        ] = "not_ready"
        reference_reason = None
        if not reference_required:
            reference_state = "disabled"
        elif reference_job is not None:
            reference_state = "indexing"
        elif reference_manifest_path.exists():
            try:
                reference_manifest = InternalReferenceArtifactManifest.model_validate_json(
                    _safe_read(reference_manifest_path, 256 * 1024)
                )
                reference_manifest_digest = reference_manifest.manifest_digest
                reference_state = (
                    "deactivated"
                    if (reference_manifest_path.parent / "DEACTIVATED").exists()
                    else "ready"
                )
            except (OSError, ValueError):
                reference_state = "failed"
                reference_reason = "internal_reference_artifact_invalid"
        elif reference_retry is not None:
            reference_state = "failed"
            reference_reason = "internal_reference_build_failed"
        elif reference_terminal is not None:
            reference_state = "failed"
            reference_reason = "internal_reference_build_failed"
        reference_view = LearnedComponentReadinessView(
            kind=LearnedArtifactKind.internal_references,
            required=reference_required,
            state=reference_state,
            generation_id=(generation_id if reference_required else None),
            component_profile_digest=(
                effective_internal_reference_profile_digest(store) if reference_required else None
            ),
            manifest_digest=reference_manifest_digest,
            active_job=reference_job,
            progress=database.running_job_progress(reference_job),
            retryable_job=reference_retry,
            terminal_job=(
                reference_terminal
                if reference_state == "failed" and reference_retry is None
                else None
            ),
            reason_code=reference_reason,
        )
        required_states = [lexical_view.state, dense_view.state]
        if reference_required:
            required_states.append(reference_view.state)
        overall_state: Literal["not_ready", "indexing", "ready"]
        if "indexing" in required_states:
            overall_state = "indexing"
        elif (
            all(state == "ready" for state in required_states)
            and provider_view.state == "ready"
            and (not reranker_required or reranker_view.state == "ready")
        ):
            overall_state = "ready"
        else:
            overall_state = "not_ready"
        return LearnedRetrievalReadinessView(
            selected=True,
            retrieval_profile_id=retrieval_profile.profile_id,
            overall_state=overall_state,
            fusion_profile_id=(
                retrieval_profile.learned_fusion_profile.profile_id
                if retrieval_profile.learned_fusion_profile is not None
                else None
            ),
            provider=provider_view,
            reranker_provider=reranker_view,
            lexical_index=lexical_view,
            dense_index=dense_view,
            internal_references=reference_view,
            preparation=present_corpus_preparation(
                generation_id=generation_id,
                overall_state=overall_state,
                provider=provider_view,
                components=(lexical_view, dense_view, reference_view),
                revision=database.latest_event_id(),
            ),
            document_routing=routing_view,
            document_routing_hardening=hardening_view,
            setup_command=setup_command,
            rollback_command=(
                "SUPER_RAG_APPLICATION_PROFILE=ragi-application-codex-semantic-v2 ./run.sh"
            ),
        )

    semantic_provider_capacity = min(
        semantic_concurrency_policy.process_provider_capacity
        if semantic_concurrency_policy is not None
        else 1,
        semantic_concurrency_limit
        if semantic_concurrency_limit is not None
        else configured_semantic_width,
    )
    answer_detail_supported = (
        bool(
            semantic_profile is not None
            and semantic_profile.answer_detail_policy_bundle is not None
        )
        or runtime.answer_detail_supported
    )
    application_runtime_profile_id = (
        reader_assembly.application_runtime_profile_id if reader_assembly is not None else None
    )
    application_runtime_profile_digest = (
        reader_assembly.application_runtime_profile_digest if reader_assembly is not None else None
    )
    configured_hierarchical_capability = hierarchical_document_capability

    def current_hierarchical_capability() -> HierarchicalDocumentReadingCapabilityView | None:
        """Return persisted inventory and actual ordinary-executor readiness."""

        if configured_hierarchical_capability is not None:
            return configured_hierarchical_capability
        if application_runtime_profile_id != "ragi-application-v0.1":
            return None
        snapshot = store.active_snapshot()
        generation_id = (
            snapshot.generation.generation_id if snapshot is not None else "generation:unavailable"
        )
        from super_rag.library.application_profiles import application_runtime_profile_by_id
        from super_rag.ragi.hierarchical_document_readiness import (
            build_hierarchical_document_reading_capability,
        )
        from super_rag.retrieval.context_inventory import (
            CODEX_LUNA_BYTE_BOUND_CONTEXT_INVENTORY_PROFILE_V2,
            ContextInventoryReadiness,
            ContextInventoryState,
        )

        access_partition_digest = canonical_digest({"access_scope": ["public"]})
        profile = CODEX_LUNA_BYTE_BOUND_CONTEXT_INVENTORY_PROFILE_V2
        if snapshot is None or hierarchical_inventory_store is None:
            readiness = ContextInventoryReadiness(
                generation_id=generation_id,
                profile_digest=profile.digest,
                access_partition_digest=access_partition_digest,
                state=ContextInventoryState.unavailable,
                closed_reason="missing_or_invalid",
            )
        else:
            readiness = hierarchical_inventory_store.readiness(
                generation_id=generation_id,
                profile_digest=profile.digest,
                access_partition_digest=access_partition_digest,
                corpus_manifest_digest=snapshot.generation.manifest_digest,
                corpus_root_digest=snapshot.generation.corpus_root_digest,
                paragraph_artifacts_digest=canonical_digest(
                    [item.model_dump(mode="json") for item in snapshot.paragraph_artifacts]
                ),
            )
        baseline = application_runtime_profile_by_id("ragi-application-codex-semantic-v47")
        provider_data_use_allowed = bool(
            semantic_profile is not None
            and semantic_profile.execution_identity.provider.value == "codex-cli"
        )
        application_service = getattr(runtime.services, "application", None)
        ordinary_executor_connected = bool(
            getattr(application_service, "ordinary_hierarchical_executor", None)
        )
        return build_hierarchical_document_reading_capability(
            inventory=readiness,
            accounting_profile=profile,
            baseline_application_profile_id="ragi-application-codex-semantic-v47",
            baseline_application_profile_digest=baseline.profile_digest,
            selected_for_ordinary_questions=True,
            ordinary_executor_connected=ordinary_executor_connected,
            remote_disclosure_authorized=provider_data_use_allowed,
        )

    upload_manager = upload_manager or UploadManager(
        root,
        database,
        default_extractor=pdf_extractor,
        marker_policy=marker_policy,
        marker_original_fallback=marker_original_fallback,
        reconstruction_limits=WEB_RECONSTRUCTION_LIMITS,
        registry_profile=(
            reader_assembly.reconstruction_registry_profile
            if reader_assembly is not None
            else "reference.v1"
        ),
    )
    repository = repository or RepositoryReader(
        body_root,
        database,
        document_store=store,
    )
    wiki_reader = wiki_reader or WikiReader(body_root, document_store=store)
    reconciler = RagiReconciler(
        root,
        database,
        upload_manager,
        now=datetime.now(UTC),
        runtime=runtime,
        document_store=store,
    )
    supervisor = RagiSupervisor(
        runtime,
        reconciler,
        stop_event=stop_event,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        startup = lifecycle.reconcile_startup(updated_at=_now_timestamp())
        if reranker_setup is not None and reranker_setup.requested():
            try:
                await asyncio.to_thread(reranker_setup.ensure_ready, consent=False)
                apply_reranker(True, startup=True)
            except (HTTPException, OSError) as exc:
                reranker_setup.error = str(exc.detail) if isinstance(exc, HTTPException) else "reranker_start_failed"
        await asyncio.to_thread(observe_learned_providers, startup=True)
        workers_started = False
        if startup.workers_admitted:
            try:
                preview_projector.recover(lifecycle.list_saved())
            except (OSError, ValueError, sqlite3.DatabaseError):
                LOGGER.warning("Saved topic previews could not be checked during startup")
            if run_workers:
                schedule_learned_preparation_for_open_topic(runtime)
                supervisor.start()
                workers_started = True
            else:
                reconciler.run()
        try:
            yield
        finally:
            if workers_started:
                supervisor.stop()
            if reranker_setup is not None:
                reranker_setup.close()
            if learned_dense_index_store is not None:
                learned_dense_index_store.close()
            with representation_catalogue_lock:
                representation_catalogues.clear()
            with internal_reference_runtime_lock:
                internal_reference_runtimes.clear()

    app = FastAPI(
        title="RAGI",
        version="1.0.0",
        docs_url=None,
        redoc_url=None,
        openapi_url="/api/v1/openapi.json",
        lifespan=lifespan,
    )
    app.state.library_root = root
    from super_rag.ragi import topic_guidance

    if full_text_chat:
        runtime.enable_full_text_chat()
    runtime.guidance_enabled = selected_chat_enabled and os.environ.get(
        "RAGI_TOPIC_GUIDANCE", "1" if full_text_chat else "0"
    ) == "1"
    has_guidance = topic_guidance.initialize(database, runtime.guidance_enabled)
    if runtime.guidance_enabled:
        topic_guidance.install(app, database)
    app.state.runtime = runtime
    app.state.upload_manager = upload_manager
    app.state.repository = repository
    app.state.wiki_reader = wiki_reader
    app.state.knowledge_bodies = knowledge_bodies
    app.state.learned_dense_index_store = learned_dense_index_store
    app.state.run_workers = run_workers
    app.state.supervisor = supervisor
    operations = RagiOperations(root, database)
    corpus_mutations = CorpusMutationManager(
        body_root,
        database,
        document_store=store,
    )
    assert runtime is not None
    assert upload_manager is not None
    lifecycle_runtime = runtime
    lifecycle_upload_manager = upload_manager

    def body_work_pending() -> bool:
        counts = database.operational_counts(now=_now_timestamp(), exclude_queued_saved_search=True)
        return bool(counts.queued or counts.active_leases or counts.receiving_uploads)

    class _ApplicationBodyResources(ActiveBodyResourceController):
        def close_for_switch(self, pointer: ActiveKnowledgeBodyPointer | None) -> None:
            del pointer
            if body_work_pending():
                raise LifecycleResourceBusyError(
                    "queued or active body work prevents lifecycle maintenance"
                )
            if run_workers and not supervisor.stop():
                raise LifecycleResourceBusyError("body workers did not stop for maintenance")
            if learned_dense_index_store is not None:
                learned_dense_index_store.close()
            with representation_catalogue_lock:
                representation_catalogues.clear()
            with internal_reference_runtime_lock:
                internal_reference_runtimes.clear()

        def reopen_after_switch(self, pointer: ActiveKnowledgeBodyPointer) -> None:
            nonlocal store, repository, wiki_reader, reconciler, supervisor
            nonlocal corpus_mutations, hierarchical_inventory_store, stop_event
            nonlocal learned_dense_index_store
            nonlocal shared_retrieval_index_cache
            if run_workers:
                stop_event = Event()
            store = DocumentLibraryStore(knowledge_bodies.active_body_root)
            store.initialize()
            shared_retrieval_index_cache = (
                LocalLibraryIndexCache(
                    max_entries=efficiency_profile.maximum_cached_generations,
                    persistent_root=store.root / "indexes" / "paragraph-bm25",
                )
                if efficiency_profile.generation_index_cache_enabled
                else None
            )
            learned_dense_index_store = (
                PersistentLearnedDenseIndexStore(store.root)
                if learned_profiles is not None
                else None
            )
            app.state.learned_dense_index_store = learned_dense_index_store
            lifecycle_runtime.store = store
            services = getattr(lifecycle_runtime, "services", None)
            application = getattr(services, "application", None)
            if application is not None:
                application.store = store
                application.retrieval_index_cache = shared_retrieval_index_cache
                application.logical_body_id = pointer.body_id
                coordinator = getattr(application.reconstructor, "coordinator", None)
                if coordinator is not None:
                    coordinator.scratch_root = (store.scratch / "reconstruction").resolve()
                    coordinator.scratch_root.mkdir(parents=True, exist_ok=True)
                if run_workers and isinstance(application.reconstructor, ContainedPdfReconstructor):
                    application.reconstructor.cancel_requested = stop_event.is_set
            rebound_handlers: dict[JobKind, DerivedArtifactJobHandler] = {}
            if learned_profiles is not None and embedding_provider is not None:
                rebound_handlers.update(
                    {
                        kind: cast(DerivedArtifactJobHandler, handler)
                        for kind, handler in learned_index_job_handlers(
                            store,
                            retrieval_profile=retrieval_profile,
                            provider=embedding_provider,
                        ).items()
                    }
                )
            if (
                retrieval_profile.paragraph_mode != "none"
                and shared_retrieval_index_cache is not None
                and shared_retrieval_index_cache.persistent_root is not None
            ):
                rebound_handlers[JobKind.paragraph_lexical_index] = _paragraph_lexical_job_handler(
                    store,
                    retrieval_profile=retrieval_profile,
                    lexical_root=shared_retrieval_index_cache.persistent_root,
                )
            if configured_application_profile_id == "ragi-application-v0.1":
                from super_rag.library.ordinary_hierarchical import (
                    build_ordinary_hierarchical_question_executor,
                )
                from super_rag.retrieval.context_inventory import (
                    ContextInventoryArtifactStore,
                    context_inventory_job_handler,
                )

                assert hierarchical_inventory_profile is not None
                hierarchical_inventory_store = ContextInventoryArtifactStore(
                    store.root / "derived" / "hierarchical-document-reading"
                )
                rebound_handlers[JobKind.context_inventory] = context_inventory_job_handler(
                    library_store=store,
                    artifact_store=hierarchical_inventory_store,
                    access_partition_digest=canonical_digest({"access_scope": ["public"]}),
                    profile=hierarchical_inventory_profile,
                )
                if application is not None:
                    application.ordinary_hierarchical_executor = (
                        build_ordinary_hierarchical_question_executor(
                            store=store,
                            retrieval_profile_id=retrieval_profile.profile_id,
                            retrieval_profile_digest=canonical_digest(
                                retrieval_profile.model_dump(mode="json")
                            ),
                        )
                    )
            if lifecycle_runtime.saved_hybrid_profile is not None:
                rebound_handlers[JobKind.saved_topic_search_index] = handle_saved_search_index
            lifecycle_runtime.index_job_handlers = rebound_handlers
            repository = RepositoryReader(
                knowledge_bodies.active_body_root,
                database,
                document_store=store,
            )
            wiki_reader = WikiReader(
                knowledge_bodies.active_body_root,
                document_store=store,
            )
            corpus_mutations = CorpusMutationManager(
                knowledge_bodies.active_body_root,
                database,
                document_store=store,
            )
            reconciler = RagiReconciler(
                root,
                database,
                lifecycle_upload_manager,
                now=datetime.now(UTC),
                runtime=lifecycle_runtime,
                document_store=store,
            )
            app.state.repository = repository
            app.state.wiki_reader = wiki_reader
            if run_workers:
                supervisor = RagiSupervisor(
                    lifecycle_runtime,
                    reconciler,
                    stop_event=stop_event,
                )
                supervisor.start()
                app.state.supervisor = supervisor

    def rebuild_body_registry(projected_at: str) -> None:
        database.rebuild_knowledge_body_package_projections(
            knowledge_bodies,
            projected_at=projected_at,
        )

    def project_body_registry_package(
        package_path: Path,
        manifest: KnowledgeBodyManifest | VerifiedKnowledgeBodyManifestMetadata,
        projected_at: str,
    ) -> None:
        database.project_knowledge_body_package(
            package_path=package_path,
            manifest=manifest,
            projected_at=projected_at,
        )

    def read_saved_body_registry() -> tuple[SavedKnowledgeBodyView, ...]:
        return tuple(
            SavedKnowledgeBodyView(
                body_id=record.body_id,
                version_id=record.version_id,
                display_name=record.display_name,
                created_at=record.published_at,
                parent_version_id=record.parent_version_id,
                branch_point_version_id=record.branch_point_version_id,
                byte_size=record.total_bytes,
                document_count=record.document_count,
                wiki_entry_count=record.wiki_entry_count,
                corpus_generation_id=record.corpus_generation_id,
                wiki_generation_id=record.wiki_generation_id,
                question_graph_generation_id=record.question_graph_generation_id,
                manifest_digest=record.manifest_digest,
            )
            for record in database.list_knowledge_body_version_projections()
        )

    if project_selection_enabled and embedding_provider is not None:
        runtime.saved_hybrid_profile = retrieval_profile
        runtime.saved_embedding_provider = embedding_provider

    def saved_search_project(version: SavedKnowledgeBodyView) -> SavedProjectVersion:
        return SavedProjectVersion(
            project_id=version.body_id,
            title=version.display_name,
            version_id=version.version_id,
            manifest_digest=version.manifest_digest,
            corpus_generation_id=version.corpus_generation_id,
        )

    def saved_search_missing(version: SavedKnowledgeBodyView) -> bool:
        from super_rag.ragi.saved_project_search import saved_project_index_missing

        return (
            version.document_count > 0
            and version.corpus_generation_id is not None
            and saved_project_index_missing(
                knowledge_bodies, saved_search_project(version),
                runtime.saved_hybrid_profile or runtime.saved_search_profile,
            )
        )

    def build_saved_search(version: SavedKnowledgeBodyView) -> None:
        from super_rag.ragi.saved_project_search import prepare_saved_project_index

        prepare_saved_project_index(
            knowledge_bodies, saved_search_project(version), runtime.saved_search_profile,
        )

    def saved_search_job_subject(version: SavedKnowledgeBodyView) -> str:
        profile = runtime.saved_hybrid_profile
        if profile is None:
            raise ValueError("saved hybrid search is not configured")
        return canonical_digest({
            "version": saved_search_project(version).model_dump(mode="json"),
            "profile": profile.model_dump(mode="json"),
        })

    def queue_saved_search(version: SavedKnowledgeBodyView) -> JobRecord:
        stamp = _now_timestamp()
        token = uuid4().hex
        return database.create_or_replay_active_index_job(JobRecord(
            job_id=f"job:saved-topic-search-index:{token}",
            kind=JobKind.saved_topic_search_index, state=JobState.queued,
            created_at=stamp, updated_at=stamp, attempt_count=0,
            generation_id=version.version_id, component_profile_digest=saved_search_job_subject(version),
            idempotency_key=f"saved-topic-search-index:{token}",
        ))

    def handle_saved_search_index(job: JobRecord, cancellation: Event) -> LearnedIndexJobResult:
        from super_rag.ragi.saved_project_search import prepare_saved_project_index

        version = next((item for item in read_saved_body_registry() if item.version_id == job.generation_id), None)
        if (
            version is None or job.component_profile_digest != saved_search_job_subject(version)
            or runtime.saved_hybrid_profile is None or runtime.saved_embedding_provider is None
        ):
            raise ValueError("the saved topic preparation subject no longer matches its exact version")
        prepare_saved_project_index(
            knowledge_bodies, saved_search_project(version), runtime.saved_hybrid_profile,
            embedding_provider=runtime.saved_embedding_provider, cancellation=cancellation,
        )
        return LearnedIndexJobResult(
            outcome=IndexingOutcome.published, result_id=f"saved-topic-search-index:{job.component_profile_digest}",
        )

    if runtime.saved_hybrid_profile is not None:
        runtime.index_job_handlers[JobKind.saved_topic_search_index] = handle_saved_search_index

    def project_new_saved_version(version: SavedKnowledgeBodyView) -> None:
        if selected_chat_enabled and version.corpus_generation_id is not None:
            try:
                if runtime.saved_hybrid_profile is not None:
                    queue_saved_search(version)
                else:
                    with saved_search_build_lock:
                        build_saved_search(version)
            except (OSError, RuntimeError, ValueError, sqlite3.DatabaseError):
                LOGGER.exception("saved-project search preparation failed for %s", version.version_id)
        preview_projector.project(version)

    lifecycle = lifecycle_service or KnowledgeBodyLifecycleService(
        knowledge_bodies,
        recycle_bin or MacOSRecycleBinAdapter(),
        resources=_ApplicationBodyResources(),
        registry_rebuilder=rebuild_body_registry,
        registry_projector=project_body_registry_package,
        saved_version_reader=read_saved_body_registry,
        saved_version_projector=project_new_saved_version,
        operation_guard=runtime.saved_search_admission_barrier,
    )
    app.state.knowledge_body_lifecycle = lifecycle

    def require_idle_for_reranking() -> None:
        counts = database.operational_counts(now=_now_timestamp())
        if counts.queued or counts.active_leases or counts.receiving_uploads:
            raise HTTPException(409, detail="reranker_change_busy")

    def apply_reranker(enabled: bool, *, startup: bool = False) -> None:
        nonlocal reader_assembly, reasoning_base_reader, retrieval_profile, reranker_provider
        nonlocal observed_reranker_ready, observed_reranker_reason
        nonlocal application_runtime_profile_id, application_runtime_profile_digest
        from super_rag.ragi.reasoning_settings import selected_application_digest

        assert reranker_setup is not None and isinstance(runtime.services, DocumentLibraryServices)
        target = reranked_reader if enabled else ordinary_reader
        assert target is not None and reader_assembly is not None
        with knowledge_bodies.exclusive_body_transaction(actor="reranker-settings"), admission_lock:
            if not startup:
                require_idle_for_reranking()
                reranker_setup.save(enabled)
            with provider_readiness_lock:
                retrieval_profile = RAGI_OPTIONAL_RERANKER_PROFILE if enabled else ordinary_retrieval
                reranker_provider = reranker_setup.provider if enabled else None
                observed_reranker_ready = True if enabled else None
                observed_reranker_reason = None
            application = runtime.services.application
            application.retrieval_profile = retrieval_profile
            application.integrated_profile = target.integrated_profile
            if runtime.saved_hybrid_profile is not None:
                runtime.saved_hybrid_profile = retrieval_profile
            reasoning_base_reader = target
            application_runtime_profile_id = target.application_runtime_profile_id
            assert reader_assembly.semantic_pipeline_profile is not None
            application_runtime_profile_digest = selected_application_digest(target, reader_assembly.semantic_pipeline_profile)
            application.application_runtime_profile_id = application_runtime_profile_id
            application.application_runtime_profile_digest = application_runtime_profile_digest
            reader_assembly = replace(
                reader_assembly, integrated_profile=target.integrated_profile,
                application_runtime_profile_id=application_runtime_profile_id,
                application_runtime_profile_digest=application_runtime_profile_digest,
            )

    @app.get(RERANKER_PATH)
    def reranker_settings() -> dict[str, object]:
        if reranker_setup is None:
            return {"supported": False}
        return {
            "supported": True, "enabled": retrieval_profile == RAGI_OPTIONAL_RERANKER_PROFILE,
            "requested": reranker_setup.requested(),
            "busy": reranker_setup.lock.locked(), "error": reranker_setup.error,
            "ready": reranker_setup.ready() if retrieval_profile == RAGI_OPTIONAL_RERANKER_PROFILE else False,
        }

    @app.patch(RERANKER_PATH)
    def set_reranker(update: RerankerUpdate) -> dict[str, object]:
        if reranker_setup is None:
            raise HTTPException(409, detail="reranker_switch_unavailable")
        if not reranker_setup.lock.acquire(blocking=False):
            raise HTTPException(409, detail="reranker_setup_in_progress")
        try:
            require_idle_for_reranking()
            if update.enabled:
                reranker_setup.ensure_ready(consent=update.consent_to_install)
            apply_reranker(update.enabled)
            reranker_setup.error = None
        except HTTPException as exc:
            if exc.status_code >= 500:
                reranker_setup.error = str(exc.detail)
            raise
        except OSError as exc:
            reranker_setup.error = "reranker_setup_unavailable"
            raise HTTPException(503, detail=reranker_setup.error) from exc
        finally:
            if retrieval_profile != RAGI_OPTIONAL_RERANKER_PROFILE:
                reranker_setup.close()
            reranker_setup.lock.release()
        return reranker_settings()

    if reasoning_settings_enabled:
        from super_rag.ragi.reasoning_api import install_reasoning_routes
        from super_rag.ragi.reasoning_settings import (
            ReasoningSelection,
            save_selection,
            selected_reader,
        )

        assert reasoning_base_reader is not None

        def reasoning_state(refresh: bool = False) -> dict[str, object]:
            snapshot = reader_assembly
            assert snapshot is not None and snapshot.semantic_pipeline_profile is not None
            profile = snapshot.semantic_pipeline_profile
            ready, failure = snapshot.provider_status(refresh=refresh)
            identity = profile.execution_identity
            selection = ReasoningSelection(
                provider=cast(Literal["codex-cli", "ollama", "openai-compatible"], identity.provider.value),
                reported_model=profile.compatible_options.reported_model if profile.compatible_options else None,
                api_key_required=bool(profile.compatible_options and profile.compatible_options.api_key_required),
                model=identity.requested_model_id,
                model_digest=identity.local_model_digest,
                endpoint=identity.endpoint or "http://127.0.0.1:11434",
                context_tokens=profile.ollama_options.context_tokens if profile.ollama_options else 32768,
                output_mode=(
                    profile.compatible_options.output_mode if profile.compatible_options
                    else profile.ollama_options.output_mode if profile.ollama_options else "schema"
                ),
            )
            return {
                "supported": True,
                "selection": selection.model_dump(mode="json"),
                "ready": ready,
                "failure_code": failure,
                "client_compatible": snapshot.semantic_provider_ready if selection.provider == "codex-cli" else None,
                "model_access": "unverified" if selection.provider == "codex-cli" else None,
                "profile_digest": profile.profile_digest,
                "local_only": identity.provider.value == "ollama",
                "loopback_endpoint": identity.locality.value == "loopback-local",
            }

        def apply_reasoning(
            selection: ReasoningSelection, expected_digest: str, api_key: SecretStr | None,
        ) -> dict[str, object]:
            nonlocal reader_assembly, semantic_profile
            nonlocal application_runtime_profile_digest
            assert reasoning_base_reader is not None
            checked_base = reasoning_base_reader
            candidate = selected_reader(checked_base, selection, api_key=api_key)
            ready, failure = candidate.provider_status(refresh=True)
            if not ready:
                raise HTTPException(409, detail=failure or "reasoning_model_unavailable")

            def require_idle() -> None:
                counts = database.operational_counts(now=_now_timestamp())
                if counts.queued or counts.active_leases or counts.receiving_uploads:
                    raise HTTPException(409, detail="reasoning_model_change_busy")
                if any(view.status in {LifecycleProgressStatus.pending, LifecycleProgressStatus.running}
                       for view in lifecycle.transaction_views()):
                    raise HTTPException(409, detail="reasoning_model_change_busy")

            require_idle()
            with knowledge_bodies.exclusive_body_transaction(actor="reasoning-model-change"), admission_lock:
                require_idle()
                if checked_base is not reasoning_base_reader or semantic_profile is None or semantic_profile.profile_digest != expected_digest:
                    raise HTTPException(409, detail="reasoning_settings_changed")
                if not isinstance(runtime.services, DocumentLibraryServices):
                    raise HTTPException(409, detail="reasoning_settings_unavailable")
                application_service = runtime.services.application
                save_selection(root, selection)
                application_service.semantic_pipeline_profile = candidate.semantic_pipeline_profile
                application_service.application_runtime_profile_digest = candidate.application_runtime_profile_digest
                reader_assembly = candidate
                semantic_profile = candidate.semantic_pipeline_profile
                application_runtime_profile_digest = candidate.application_runtime_profile_digest
            return reasoning_state()

        install_reasoning_routes(app, base=reasoning_base_reader, state=reasoning_state, apply=apply_reasoning)
    else:
        @app.get("/api/v1/reasoning-model")
        def unavailable_reasoning_settings() -> dict[str, object]:
            return {"supported": False}

    install_pdf_tool_routes(app, root=root)
    install_extractor_routes(app, root=root, manager=upload_manager)
    def chat_profile_minutes() -> float | None:
        application = getattr(runtime.services, "application", None)
        profile = getattr(application, "semantic_pipeline_profile", None)
        if full_text_chat and profile is not None:
            from super_rag.ragi.chat_time_budgets import FULL_TEXT_CHAT_MINUTES

            return FULL_TEXT_CHAT_MINUTES
        return profile.budget.maximum_wall_seconds / 60 if profile is not None else None

    def passage_availability() -> ChatSwitchAvailability:
        if rollback_unified_chat:
            return "legacy_chat"
        if chat_profile_minutes() is None:
            return "needs_model"
        if reader_assembly is not None and reader_assembly.provider_status()[0] is False:
            return "unavailable"
        return "ready"

    install_chat_preference_routes(
        app, root=root, profile_minutes=chat_profile_minutes, passage_availability=passage_availability,
        review_availability=lambda: passage_availability() if runtime.full_text_chat else "legacy_chat",
    )

    @app.middleware("http")
    async def pin_active_body_epoch(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        path = request.url.path
        provider_operation = path in {
            RERANKER_PATH,
            "/api/v1/learned-retrieval/preflight",
            "/api/v1/learned-retrieval/ollama-compatibility/check",
            "/api/v1/learned-retrieval/ollama-compatibility/status",
            "/api/v1/learned-retrieval/ollama-compatibility/accept",
        }
        lifecycle_path = (
            provider_operation
            or path in {CHAT_PREFERENCES_PATH, CHAT_TIME_BUDGETS_PATH, CHAT_PASSAGE_SEARCH_PATH, CHAT_ADDITIONAL_REVIEW_PATH}
            or path.startswith("/api/v1/knowledge-bodies")
            or path.startswith("/api/v1/reasoning-model")
            or path in PDF_TOOL_SETTINGS_PATHS
            or path.startswith("/api/v1/topics")
            or path == "/api/v1/wiki/state"
        )
        independent_operation = (
            provider_operation
            or path in {"/api/v1/chat/sessions", CHAT_PREFERENCES_PATH, CHAT_TIME_BUDGETS_PATH, CHAT_PASSAGE_SEARCH_PATH, CHAT_ADDITIONAL_REVIEW_PATH}
            or path.startswith("/api/v1/reasoning-model")
            or path in PDF_TOOL_SETTINGS_PATHS
            or path.startswith("/api/v1/chat/sessions/")
            or (path.startswith("/api/v1/jobs/") and path.endswith(("/cancel", "/extend-time")))
            or (path.startswith("/api/v1/topics/") and path.endswith(("/prepare-search", "/guidance")))
            or path in {
                "/api/v1/knowledge-bodies/pause",
                "/api/v1/knowledge-bodies/cancel",
                "/api/v1/knowledge-bodies/end-modifications",
                "/api/v1/knowledge-bodies/save",
            }
        )
        active_topic_change = (
            request.method in {"POST", "PUT", "PATCH", "DELETE"} and not independent_operation
        )

        def paused_response() -> JSONResponse:
            return _api_error_response(
                code="active_topic_paused",
                message="Resume modifications in Topics before continuing.",
                status_code=409,
                correlation_id=request.state.correlation_id,
            )

        if lifecycle_path:
            if active_topic_change and runtime.active_topic_paused.is_set():
                return paused_response()
            request.state.knowledge_body_binding = None
            return await call_next(request)
        startup = lifecycle.classify_runtime()
        uninitialized_allowed = {
            "/",
            "/api/v1/openapi.json",
            "/api/v1/browser-session",
            "/api/v1/health",
            "/api/v1/repository/summary",
        }
        if (
            not startup.workers_admitted
            and request.url.path not in uninitialized_allowed
            and not request.url.path.startswith("/static/")
        ):
            return _api_error_response(
                code="fresh_initialization_required",
                message="Initialize a clean body of knowledge before using documents or questions.",
                status_code=409,
                correlation_id=getattr(request.state, "correlation_id", _correlation_id(None)),
            )
        with runtime.body_operation() as lease:
            if active_topic_change and runtime.active_topic_paused.is_set():
                return paused_response()
            if (
                active_topic_change and lease is not None
                and lease.binding.body_id == NO_TOPIC_WORKSPACE_ID
            ):
                return _api_error_response(
                    code="topic_not_open_for_editing",
                    message="Open a topic for editing before changing the working copy.",
                    status_code=409,
                    correlation_id=request.state.correlation_id,
                )
            request.state.knowledge_body_binding = lease.binding if lease is not None else None
            return await call_next(request)

    @app.middleware("http")
    async def security_headers(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request.state.correlation_id = _correlation_id(request.headers.get("X-Correlation-ID"))
        if request.url.path == "/api/v1/uploads" or (
            request.url.path.startswith("/api/v1/documents/unprocessed/")
            and request.url.path.endswith("/replacement")
        ):
            content_length = request.headers.get("Content-Length")
            if content_length is not None:
                try:
                    declared_bytes = int(content_length)
                except ValueError:
                    declared_bytes = -1
                if (
                    declared_bytes < 0
                    or declared_bytes > upload_manager.maximum_bytes + 2 * 1024 * 1024
                ):
                    return _api_error_response(
                        code="upload_too_large",
                        message="The selected PDF exceeds the configured upload limit.",
                        status_code=413,
                        correlation_id=request.state.correlation_id,
                    )
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            if (
                integrity_check_lock.locked()
                and request.url.path != "/api/v1/knowledge-bodies/integrity-check"
            ):
                return _api_error_response(
                    code="knowledge_body_integrity_check_active",
                    message="Wait for the local data integrity check to finish.",
                    status_code=409,
                    correlation_id=request.state.correlation_id,
                    retryable=True,
                )
            origin = request.headers.get("Origin")
            host = request.headers.get("Host")
            if not _same_origin(origin, request.url.scheme, host):
                return _api_error_response(
                    code="same_origin_required",
                    message="The request did not come from this RAGI page.",
                    status_code=403,
                    correlation_id=request.state.correlation_id,
                )
            session_cookie = request.cookies.get("ragi_session")
            supplied_token = request.headers.get("X-CSRF-Token")
            if not _valid_csrf(
                csrf_secret,
                session_cookie=session_cookie,
                supplied_token=supplied_token,
            ):
                return _api_error_response(
                    code="csrf_invalid",
                    message="The browser session token is missing or invalid.",
                    status_code=403,
                    correlation_id=request.state.correlation_id,
                )
            assert session_cookie is not None
            if not mutation_limiter.allow(session_cookie):
                return _api_error_response(
                    code="mutation_rate_limited",
                    message="Too many local changes were submitted in a short period.",
                    status_code=429,
                    correlation_id=request.state.correlation_id,
                    retryable=True,
                )
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "img-src 'self' data:; connect-src 'self'; object-src 'none'; "
            "base-uri 'none'; frame-ancestors 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        if "/guidance" in request.url.path:
            response.headers["Cache-Control"] = "no-store"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = (
            "camera=(), microphone=(), geolocation=(), payment=(), usb=()"
        )
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        response.headers["X-Correlation-ID"] = request.state.correlation_id
        return response

    @app.exception_handler(ChatTimeBudgetSettingsError)
    async def chat_time_budget_settings_error(request: Request, _exc: ChatTimeBudgetSettingsError) -> Response:
        return _api_error_response(
            code="chat_time_budgets_unavailable", message="Could not read the saved Chat time defaults.",
            status_code=503, correlation_id=request.state.correlation_id, retryable=True,
        )

    @app.exception_handler(KnowledgeBodyInventoryTooLargeError)
    async def topic_inventory_too_large(request: Request, _exc: KnowledgeBodyInventoryTooLargeError) -> Response:
        return _api_error_response(
            code="knowledge_body_inventory_too_large",
            message=(
                "The file list for this version is too large to save. Your working Topic remains open. "
                "Save a smaller group of papers or divide the collection into separate Topics."
            ),
            status_code=422, correlation_id=request.state.correlation_id, retryable=False,
        )

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
        code = str(exc.detail) if isinstance(exc.detail, str) else "request_rejected"
        return _api_error_response(
            code=code,
            message=_safe_error_message(code),
            status_code=exc.status_code,
            correlation_id=request.state.correlation_id,
            retryable=exc.status_code >= 500,
        )

    @app.exception_handler(OSError)
    async def operating_system_error(request: Request, _exc: OSError) -> JSONResponse:
        return _api_error_response(
            code="local_storage_unavailable",
            message="RAGI could not write to its local library storage.",
            status_code=507,
            correlation_id=request.state.correlation_id,
            retryable=True,
        )

    app.mount("/static", StaticFiles(directory=STATIC_ROOT), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_ROOT / "index.html")

    @app.get("/api/v1/browser-session", response_model=BrowserSessionView)
    def browser_session(
        response: Response,
        ragi_session: Annotated[str | None, Cookie()] = None,
    ) -> BrowserSessionView:
        session_id = ragi_session if _valid_session_id(ragi_session) else None
        if session_id is None:
            session_id = secrets.token_hex(32)
        response.set_cookie(
            "ragi_session",
            session_id,
            httponly=True,
            samesite="strict",
            secure=False,
            path="/",
            max_age=8 * 60 * 60,
        )
        response.headers["Cache-Control"] = "no-store"
        return BrowserSessionView(csrf_token=_csrf_token(csrf_secret, session_id))

    @app.get("/api/v1/health", response_model=HealthView)
    def health() -> HealthView:
        startup = lifecycle.classify_runtime()
        summary = (
            repository.summary()
            if startup.workers_admitted
            else RepositorySummary(
                document_count=0,
                source_leaf_count=0,
                wiki_entry_count=0,
                verified_claim_count=0,
                waiting_ingestion_count=0,
                processing_ingestion_count=0,
                attention_ingestion_count=0,
                degraded_reasons=(startup.reason_code,),
            )
        )
        retrieval_readiness = learned_readiness()
        corpus_ready = summary.active_corpus_generation_id is not None
        wiki_ready = summary.active_wiki_generation_id is not None
        paused = runtime.active_topic_paused.is_set()
        ingestion_worker_ready = run_workers and not paused and supervisor.ready_for(JobKind.ingestion)
        query_worker_ready = (
            run_workers and (not paused or project_selection_enabled) and supervisor.ready_for(JobKind.chat)
        )
        reasons = list(summary.degraded_reasons)
        reasons.extend(startup.degraded_reasons)
        if paused:
            reasons.append("active_topic_paused")
        else:
            if not ingestion_worker_ready:
                reasons.append("ingestion_worker_not_ready")
            if not query_worker_ready:
                reasons.append("query_worker_not_ready")
        reasons.extend(supervisor.failure_reasons())
        editing_closed = startup.workers_admitted and startup.active_body_id == NO_TOPIC_WORKSPACE_ID
        waiting_for_editing = editing_closed and retrieval_readiness.overall_state == "corpus_not_ready"
        provider_unavailable = any(
            provider.required and provider.state == "not_ready"
            for provider in (retrieval_readiness.provider, retrieval_readiness.reranker_provider)
        )
        if retrieval_readiness.selected and retrieval_readiness.overall_state != "ready" and (
            not waiting_for_editing or provider_unavailable
        ):
            reasons.append("retrieval_not_ready")
        if (
            retrieval_readiness.document_routing is not None
            and retrieval_readiness.document_routing.state != "ready"
        ):
            reasons.append("document_routing_not_ready")
        if (
            retrieval_readiness.document_routing_hardening is not None
            and retrieval_readiness.document_routing_hardening.overall_state != "ready"
        ):
            reasons.append("document_routing_hardening_not_ready")
        snapshot = reader_assembly
        current_profile = snapshot.semantic_pipeline_profile if snapshot is not None else None
        current_digest = application_runtime_profile_digest
        semantic_provider_ready, semantic_provider_failure_code = (
            snapshot.provider_status() if snapshot is not None else (None, None)
        )
        if semantic_provider_ready is False and "semantic_provider_unavailable" not in reasons:
            reasons.append("semantic_provider_unavailable")
        status: Literal["ready", "degraded"] = "degraded" if reasons else "ready"
        answer_detail_bundle = (
            current_profile.answer_detail_policy_bundle if current_profile is not None else None
        )
        long_form_expanded = bool(
            answer_detail_bundle is not None
            and answer_detail_bundle.bundle_id == LONG_FORM_ANSWER_DETAIL_BUNDLE_ID
        )
        answer_detail_presentations = (
            tuple(
                AnswerDetailModePresentation(
                    mode=mode,
                    label=(
                        "Expanded — Long-form, structured analysis"
                        if mode is AnswerDetailPreference.expanded and long_form_expanded
                        else "Expanded — Fuller supported explanation"
                        if mode is AnswerDetailPreference.expanded
                        else "Brief — Concise answer"
                        if mode is AnswerDetailPreference.brief
                        else "Standard — Balanced answer"
                    ),
                    description=answer_detail_bundle.policy_for(mode).semantic_guidance,
                    policy_id=answer_detail_bundle.policy_for(mode).policy_id,
                    long_form_structured_analysis=(
                        mode is AnswerDetailPreference.expanded and long_form_expanded
                    ),
                )
                for mode in answer_detail_bundle.policies
            )
            if answer_detail_bundle is not None
            else None
        )
        return HealthView(
            editing_closed=editing_closed,
            status=status,
            api_ready=True,
            database_ready=True,
            ingestion_worker_ready=ingestion_worker_ready,
            query_worker_ready=query_worker_ready,
            corpus_ready=corpus_ready,
            wiki_ready=wiki_ready,
            reasons=tuple(reasons),
            semantic_profile_id=(current_profile.profile_id if current_profile else None),
            semantic_configured_backend=(
                current_profile.execution_identity.provider.value if current_profile else None
            ),
            reasoning_profile_digest=(
                current_profile.profile_digest if reasoning_settings_enabled and current_profile else None
            ),
            reasoning_endpoint=(
                current_profile.execution_identity.endpoint if reasoning_settings_enabled and current_profile else None
            ),
            semantic_effective_backend=(
                current_profile.execution_identity.provider.value
                if current_profile and semantic_provider_ready
                else None
            ),
            semantic_requested_model_id=(
                current_profile.execution_identity.requested_model_id if current_profile else None
            ),
            semantic_locality=(
                current_profile.execution_identity.locality.value if current_profile else None
            ),
            semantic_provider_ready=semantic_provider_ready,
            semantic_provider_failure_code=semantic_provider_failure_code,
            semantic_scope_width_configured=configured_semantic_width,
            semantic_scope_width_effective=effective_semantic_width,
            semantic_provider_capacity=semantic_provider_capacity,
            semantic_concurrency_policy_id=(
                semantic_concurrency_policy.policy_id
                if semantic_concurrency_policy is not None
                else None
            ),
            semantic_observed_client_digest=snapshot.semantic_observed_client_digest if snapshot else None,
            application_runtime_profile_id=application_runtime_profile_id,
            application_runtime_profile_digest=current_digest,
            answer_detail_supported=answer_detail_supported,
            chat_execution_rollback=rollback_unified_chat,
            answer_detail_modes=(
                tuple(current_profile.answer_detail_policy_bundle.policies)
                if current_profile is not None
                and current_profile.answer_detail_policy_bundle is not None
                else tuple(AnswerDetailPreference)
                if runtime.answer_detail_supported
                else (AnswerDetailPreference.standard,)
            ),
            answer_detail_presentations=answer_detail_presentations,
            learned_retrieval=retrieval_readiness,
            hierarchical_document_reading=current_hierarchical_capability(),
            specialisation=_specialisation_status(
                profile=evidence_lane_profile_by_id(runtime.default_evidence_lane_profile_id),
                wiki_ready=wiki_ready,
                semantic_provider_ready=semantic_provider_ready,
            ),
        )

    @app.get(
        "/api/v1/hierarchical-document-reading",
        response_model=HierarchicalDocumentReadingCapabilityView,
    )
    def hierarchical_document_reading_status() -> HierarchicalDocumentReadingCapabilityView:
        capability = current_hierarchical_capability()
        if capability is None:
            raise HTTPException(
                status_code=404,
                detail="hierarchical_document_reading_not_configured",
            )
        return capability

    @app.get(
        "/api/v1/learned-retrieval",
        response_model=LearnedRetrievalReadinessView,
    )
    def learned_retrieval_status() -> LearnedRetrievalReadinessView:
        return learned_readiness()

    @app.post(
        "/api/v1/learned-retrieval/preflight",
        response_model=LearnedRetrievalReadinessView,
    )
    def learned_retrieval_preflight() -> LearnedRetrievalReadinessView:
        if learned_profiles is None or embedding_provider is None:
            raise HTTPException(status_code=409, detail="learned_retrieval_not_selected")
        observe_learned_providers()
        schedule_learned_preparation_for_open_topic(runtime)
        return learned_readiness()

    @app.post("/api/v1/learned-retrieval/ollama-compatibility/check")
    def check_ollama_compatibility() -> object:
        if learned_profiles is None or embedding_provider is None:
            raise HTTPException(status_code=409, detail="learned_retrieval_not_selected")
        try:
            return embedding_provider.check_runtime_compatibility(timeout_seconds=120.0)
        except Exception as exc:
            LOGGER.exception("Ollama compatibility check failed")
            raise HTTPException(
                status_code=409,
                detail="ollama_compatibility_check_failed",
            ) from exc

    @app.get("/api/v1/learned-retrieval/ollama-compatibility/status")
    def ollama_compatibility_status() -> object:
        if learned_profiles is None or embedding_provider is None:
            raise HTTPException(status_code=409, detail="learned_retrieval_not_selected")
        return embedding_provider.runtime_compatibility_status(timeout_seconds=5.0)

    @app.post("/api/v1/learned-retrieval/ollama-compatibility/accept")
    def accept_ollama_compatibility(
        submission: OllamaCompatibilityAcceptanceSubmission,
    ) -> object:
        if learned_profiles is None or embedding_provider is None:
            raise HTTPException(status_code=409, detail="learned_retrieval_not_selected")
        try:
            candidate = embedding_provider.check_runtime_compatibility(timeout_seconds=120.0)
        except Exception as exc:
            LOGGER.exception("Ollama compatibility acceptance check failed")
            raise HTTPException(
                status_code=409,
                detail="ollama_compatibility_check_failed",
            ) from exc
        expected_confirmation = (
            f"accept Ollama {candidate.observed_runtime_version} {candidate.profile_digest}"
        )
        if submission.confirmation != expected_confirmation:
            raise HTTPException(
                status_code=409,
                detail="ollama_compatibility_confirmation_mismatch",
            )
        if candidate.state != "compatible":
            raise HTTPException(
                status_code=409,
                detail=f"ollama_runtime_is_{candidate.state}",
            )
        if embedding_provider.compatibility_store is None:
            raise HTTPException(
                status_code=409,
                detail="ollama_compatibility_persistence_unavailable",
            )
        receipt = embedding_provider.compatibility_store.write(
            candidate,
            accepted_at=datetime.now(UTC).isoformat(),
        )
        observe_learned_providers()
        schedule_learned_preparation_for_open_topic(runtime)
        return {
            "candidate": candidate,
            "receipt": receipt,
            "readiness": learned_readiness(),
        }

    @app.post(
        "/api/v1/learned-retrieval/actions",
        response_model=LearnedArtifactActionView,
        status_code=202,
    )
    def learned_retrieval_action(
        submission: LearnedArtifactActionSubmission,
        background_tasks: BackgroundTasks,
    ) -> LearnedArtifactActionView:
        if learned_profiles is None:
            raise HTTPException(status_code=409, detail="learned_retrieval_not_selected")
        snapshot = store.active_snapshot()
        if snapshot is None:
            raise HTTPException(status_code=409, detail="active_corpus_unavailable")
        generation_id = snapshot.generation.generation_id
        if submission.kind == LearnedArtifactKind.lexical:
            raise HTTPException(status_code=409, detail="paragraph_lexical_index_is_automatic")
        if submission.kind == LearnedArtifactKind.dense:
            kind = JobKind.dense_index
            profile_digest = learned_profiles.index.digest
            dense_store = PersistentLearnedDenseIndexStore(store.root)
            reference_store = None
        else:
            if retrieval_profile.reference_traversal_policy is None:
                raise HTTPException(status_code=409, detail="reference_traversal_not_selected")
            kind = JobKind.internal_reference_projection
            profile_digest = effective_internal_reference_profile_digest(store)
            dense_store = None
            reference_store = InternalReferenceArtifactStore(store.root)
        if submission.action in {LearnedArtifactAction.rebuild, LearnedArtifactAction.deactivate}:
            expected = (
                f"{submission.action.value} {submission.kind.value} "
                f"{generation_id} {profile_digest}"
            )
            if submission.confirmation != expected:
                raise HTTPException(status_code=409, detail="learned_action_confirmation_mismatch")
        job = None
        try:
            if submission.action == LearnedArtifactAction.validate:
                if submission.kind == LearnedArtifactKind.dense:
                    assert dense_store is not None
                    dense_store.validate_stored_files(generation_id, profile_digest)
                else:
                    assert reference_store is not None
                    reference_store.open(
                        generation_id=generation_id,
                        profile_digest=profile_digest,
                        corpus_manifest_digest=snapshot.generation.manifest_digest,
                        structure_artifact_digest=(
                            authenticated_internal_reference_structure_digest(store)
                        ),
                        access_domain_digest=PUBLIC_LEARNED_ACCESS_DOMAIN_DIGEST,
                    )
            elif submission.action == LearnedArtifactAction.deactivate:
                if dense_store is not None:
                    dense_store.deactivate(generation_id, profile_digest)
                else:
                    assert reference_store is not None
                    reference_store.deactivate(generation_id, profile_digest)
            else:
                if submission.action == LearnedArtifactAction.rebuild:
                    selected_store = dense_store or reference_store
                    assert selected_store is not None
                    manifest_path = selected_store.manifest_path(generation_id, profile_digest)
                    if manifest_path.exists():
                        selected_store.deactivate(generation_id, profile_digest)
                        selected_store.remove(generation_id, profile_digest)
                job = LearnedIndexJobQueue(database).submit(
                    kind=kind,
                    generation_id=generation_id,
                    component_profile_digest=profile_digest,
                    idempotency_key=(
                        f"browser:{submission.action.value}:{kind.value}:"
                        f"{generation_id}:{profile_digest}:"
                        f"{uuid4().hex if submission.action == LearnedArtifactAction.rebuild else 'v1'}"
                    ),
                )
                if run_workers and job.state == JobState.queued:
                    background_tasks.add_task(runtime.process_one, kind)
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=409, detail="learned_action_failed") from exc
        return LearnedArtifactActionView(
            action=submission.action,
            kind=submission.kind,
            readiness=learned_readiness(),
            job=job,
        )

    @app.get("/api/v1/repository/summary", response_model=RepositorySummary)
    def summary(request: Request) -> RepositorySummary:
        startup = lifecycle.classify_runtime()
        if startup.workers_admitted:
            current = repository.summary(active_binding=request.state.knowledge_body_binding)
            return current.model_copy(
                update={
                    "degraded_reasons": tuple(
                        dict.fromkeys((*current.degraded_reasons, *startup.degraded_reasons))
                    )
                }
            )
        return RepositorySummary(
            document_count=0,
            source_leaf_count=0,
            wiki_entry_count=0,
            verified_claim_count=0,
            waiting_ingestion_count=0,
            processing_ingestion_count=0,
            attention_ingestion_count=0,
            degraded_reasons=(startup.reason_code,),
        )

    @app.get("/api/v1/operations/health", response_model=OperationsHealthView)
    def operations_health() -> OperationsHealthView:
        workers_active = run_workers and not runtime.active_topic_paused.is_set()
        ingestion_worker_ready = workers_active and supervisor.ready_for(JobKind.ingestion)
        query_worker_ready = (
            run_workers and (workers_active or project_selection_enabled) and supervisor.ready_for(JobKind.chat)
        )
        return operations.health(
            ingestion_worker_ready=ingestion_worker_ready,
            query_worker_ready=query_worker_ready,
        )

    @app.get("/api/v1/knowledge-bodies", response_model=KnowledgeBodyOverview)
    def knowledge_body_overview() -> KnowledgeBodyOverview:
        try:
            return lifecycle.overview()
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(
                status_code=503,
                detail="knowledge_body_state_unavailable",
            ) from exc

    @app.post(
        "/api/v1/knowledge-bodies/integrity-check",
        response_model=KnowledgeBodyStartupView,
    )
    def check_knowledge_body_integrity() -> KnowledgeBodyStartupView:
        active_states = {JobState.queued, JobState.leased, JobState.running}
        if any(job.state in active_states for job in database.list_jobs(limit=10_000)):
            raise HTTPException(status_code=409, detail="knowledge_body_integrity_check_busy")
        if not integrity_check_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="knowledge_body_integrity_check_active")
        try:
            return lifecycle.check_data_integrity()
        finally:
            integrity_check_lock.release()

    @app.put("/api/v1/knowledge-bodies/pause")
    def set_active_topic_pause(
        paused: Annotated[bool, Body(embed=True)],
        expected_body_id: Annotated[ProjectId | None, Body()] = None,
    ) -> dict[str, bool]:
        def require_idle() -> None:
            counts = database.operational_counts(now=_now_timestamp(), exclude_queued_saved_search=True)
            in_progress = {LifecycleProgressStatus.pending, LifecycleProgressStatus.running}
            if (
                counts.queued or counts.active_leases or counts.receiving_uploads
                or any(view.status in in_progress for view in lifecycle.transaction_views())
            ):
                raise HTTPException(status_code=409, detail="active_topic_pause_busy")

        if paused and not runtime.active_topic_paused.is_set():
            require_idle()
        with knowledge_bodies.exclusive_body_transaction(actor="active-topic-pause"):
            pointer = knowledge_bodies.read_active_pointer()
            if expected_body_id is not None and (pointer is None or pointer.body_id != expected_body_id):
                raise HTTPException(status_code=409, detail="active_topic_changed")
            if runtime.active_topic_paused.is_set() == paused:
                return {"paused": paused}
            if pointer is None:
                raise HTTPException(status_code=409, detail="fresh_initialization_required")
            if pointer.body_id == NO_TOPIC_WORKSPACE_ID:
                raise HTTPException(status_code=409, detail="topic_not_open_for_editing")
            if paused:
                require_idle()
                application = getattr(runtime.services, "application", None)
                index_cache = getattr(application, "retrieval_index_cache", shared_retrieval_index_cache)
                if isinstance(index_cache, LocalLibraryIndexCache):
                    index_cache.clear()
                if learned_dense_index_store is not None:
                    learned_dense_index_store.close()
                with representation_catalogue_lock:
                    representation_catalogues.clear()
                with internal_reference_runtime_lock:
                    internal_reference_runtimes.clear()
                store.clear_retrieval_caches()
                gc.collect()
                runtime.active_topic_paused.set()
            else:
                runtime.active_topic_paused.clear()
        return {"paused": paused}

    @app.get("/api/v1/topics", response_model=TopicLibraryView)
    def topic_library() -> TopicLibraryView:
        try:
            overview = lifecycle.overview()
            active_summary = repository.summary() if overview.active_pointer is not None else None
            view = card_projector.project(
                overview.saved_versions,
                active_pointer=overview.active_pointer,
                modified=overview.modified,
                saved_search_missing=saved_search_missing if selected_chat_enabled else None,
                active_counts=(
                    TopicCountsView(
                        document_count=active_summary.document_count,
                        wiki_entry_count=active_summary.wiki_entry_count,
                        byte_size=0,
                    )
                    if active_summary is not None
                    else None
                ),
            ).model_copy(update={
                "project_selection_enabled": selected_chat_enabled,
                "single_chat_enabled": runtime.single_chat_enabled and selected_chat_enabled,
                "full_text_chat": runtime.full_text_chat and selected_chat_enabled,
                "selected_wiki_enabled": project_selection_enabled,
                "active_topic_paused": runtime.active_topic_paused.is_set(),
            })
            if has_guidance:
                with database.connect() as conn:
                    conn.execute("BEGIN")
                    cards = []
                    for card in view.cards:
                        try:
                            item = topic_guidance.read(conn, card.body_id)
                        except topic_guidance.DamagedGuidanceError:
                            # No invented revision zero. Admission still authenticates every selection.
                            cards.append(card.model_copy(update={"guidance_damaged": True}))
                            continue
                        cards.append(card.model_copy(update={
                            "guidance_revision": item.revision,
                            "guidance_active": item.enabled,
                            "guidance_available": runtime.guidance_enabled,
                        }))
                    view = view.model_copy(update={"cards": tuple(cards)})
            profile = runtime.saved_hybrid_profile
            if profile is None:
                return view
            from super_rag.ragi.saved_project_search import saved_hybrid_readiness

            versions = {version.version_id: version for version in overview.saved_versions}
            jobs = database.list_jobs(kind=JobKind.saved_topic_search_index)
            subjects = {version.version_id: saved_search_job_subject(version) for version in overview.saved_versions}
            current_jobs = {
                job.generation_id: job for job in reversed(jobs)
                if job.generation_id is not None and subjects.get(job.generation_id) == job.component_profile_digest
            }
            return view.model_copy(update={
                "cards": tuple(
                    card.model_copy(update={
                        "saved_search_components": saved_hybrid_readiness(
                            knowledge_bodies, saved_search_project(versions[card.selected_version_id]), profile,
                        ),
                        "saved_search_preparation": (
                            current_jobs[card.selected_version_id].state
                            if card.saved_search_missing and card.selected_version_id in current_jobs else None
                        ),
                    })
                    if versions[card.selected_version_id].corpus_generation_id is not None else card
                    for card in view.cards
                ),
            })
        except (RuntimeError, TopicProjectionError, ValueError) as exc:
            raise HTTPException(status_code=503, detail="topic_library_unavailable") from exc

    @app.get("/api/v1/topics/{body_id}/{version_id}/documents")
    def saved_topic_documents(body_id: ProjectId, version_id: str) -> list[str]:
        from super_rag.ragi.saved_project_search import saved_document_names

        if not project_selection_enabled:
            raise HTTPException(409, detail="topic_selection_unavailable")
        version = next((item for item in read_saved_body_registry()
                        if item.body_id == body_id and item.version_id == version_id), None)
        if version is None:
            raise HTTPException(404, detail="saved_project_version_unavailable")
        try:
            return saved_document_names(knowledge_bodies, saved_search_project(version))
        except (OSError, ValueError) as exc:
            raise HTTPException(503, detail="saved_document_inventory_unavailable") from exc

    @app.post("/api/v1/topics/{body_id}/{version_id}/prepare-search", status_code=204)
    def prepare_saved_search(body_id: str, version_id: str) -> Response:
        if not selected_chat_enabled:
            raise HTTPException(status_code=409, detail="saved_project_questions_unavailable")
        if runtime.saved_hybrid_profile is not None:
            version = next((item for item in read_saved_body_registry()
                            if item.version_id == version_id and item.body_id == body_id), None)
            if version is None or version.corpus_generation_id is None:
                raise HTTPException(status_code=409, detail="saved_project_version_unavailable")
            if saved_search_missing(version):
                queue_saved_search(version)
            return Response(status_code=204)
        with saved_search_build_lock:
            latest = max(
                (version for version in lifecycle.list_saved() if version.body_id == body_id),
                key=lambda version: (version.created_at, version.version_id),
                default=None,
            )
            if latest is None or latest.version_id != version_id:
                raise HTTPException(status_code=409, detail="saved_project_version_unavailable")
            if saved_search_missing(latest):
                try:
                    build_saved_search(latest)
                except (OSError, RuntimeError, ValueError, sqlite3.DatabaseError) as exc:
                    LOGGER.exception("saved-project search preparation failed for %s", version_id)
                    raise HTTPException(status_code=409, detail="saved_search_preparation_failed") from exc
        return Response(status_code=204)

    @app.get("/api/v1/topics/{body_id}/{version_id}/preview")
    def topic_preview(body_id: str, version_id: str) -> Response:
        try:
            saved = next(
                item
                for item in lifecycle.list_saved()
                if item.body_id == body_id and item.version_id == version_id
            )
            content = preview_store.read_ready_artifact(saved, renderer=preview_renderer)
            return Response(
                content=content,
                media_type="image/svg+xml",
                headers={
                    "Content-Security-Policy": "default-src 'none'; sandbox",
                    "X-Content-Type-Options": "nosniff",
                },
            )
        except StopIteration as exc:
            raise HTTPException(status_code=404, detail="topic_preview_not_found") from exc
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=503, detail="topic_preview_unavailable") from exc

    @app.get(
        "/api/v1/knowledge-bodies/transactions",
        response_model=tuple[LifecycleTransactionView, ...],
    )
    def knowledge_body_transactions() -> tuple[LifecycleTransactionView, ...]:
        return lifecycle.transaction_views()

    @app.post("/api/v1/knowledge-bodies/cancel", status_code=202)
    def cancel_knowledge_body_lifecycle(
        submission: CancelLifecycleSubmission,
    ) -> dict[str, str]:
        lifecycle.request_cancellation(
            submission.cancellation_token,
            updated_at=_now_timestamp(),
        )
        return {"status": "cancellation_requested"}

    @app.post(
        "/api/v1/knowledge-bodies/initialize",
        response_model=KnowledgeBodyLifecycleResult,
    )
    def initialize_knowledge_body(
        submission: InitializeKnowledgeBodySubmission,
    ) -> KnowledgeBodyLifecycleResult:
        try:
            return lifecycle.initialize_clean(
                submission.command,
                updated_at=_now_timestamp(),
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=422, detail="knowledge_body_confirmation_invalid"
            ) from exc
        except (LifecycleResourceBusyError, RuntimeError) as exc:
            raise HTTPException(
                status_code=409, detail="knowledge_body_lifecycle_conflict"
            ) from exc

    @app.post(
        "/api/v1/knowledge-bodies/save",
        response_model=KnowledgeBodyLifecycleResult,
    )
    def save_knowledge_body(
        submission: SaveKnowledgeBodySubmission,
    ) -> KnowledgeBodyLifecycleResult:
        try:
            return lifecycle.save(
                submission.command,
                display_name=submission.display_name,
                updated_at=_now_timestamp(),
            )
        except KnowledgeBodyDisplayNameConflictError as exc:
            raise HTTPException(
                status_code=422,
                detail="knowledge_body_display_name_conflict",
            ) from exc
        except KnowledgeBodyDisplayNameImmutableError as exc:
            raise HTTPException(
                status_code=422,
                detail="knowledge_body_display_name_immutable",
            ) from exc
        except ValueError as exc:
            LOGGER.exception("knowledge-body save validation failed")
            raise HTTPException(status_code=422, detail="knowledge_body_save_invalid") from exc
        except (LifecycleResourceBusyError, RuntimeError) as exc:
            LOGGER.exception("knowledge-body save lifecycle failed")
            raise HTTPException(
                status_code=409, detail="knowledge_body_lifecycle_conflict"
            ) from exc

    @app.post(
        "/api/v1/knowledge-bodies/load",
        response_model=KnowledgeBodyLifecycleResult,
    )
    def load_knowledge_body(
        submission: LoadKnowledgeBodySubmission,
    ) -> KnowledgeBodyLifecycleResult:
        try:
            return lifecycle.load(
                submission.command,
                body_id=submission.body_id,
                version_id=submission.version_id,
                updated_at=_now_timestamp(),
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="knowledge_body_load_invalid") from exc
        except (LifecycleResourceBusyError, RuntimeError) as exc:
            raise HTTPException(
                status_code=409, detail="knowledge_body_lifecycle_conflict"
            ) from exc

    @app.post(
        "/api/v1/knowledge-bodies/new",
        response_model=KnowledgeBodyLifecycleResult,
    )
    def create_new_knowledge_body(
        submission: NewKnowledgeBodySubmission,
    ) -> KnowledgeBodyLifecycleResult:
        try:
            return lifecycle.new_body(
                submission.command,
                updated_at=_now_timestamp(),
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="knowledge_body_new_invalid") from exc
        except (LifecycleResourceBusyError, RuntimeError) as exc:
            raise HTTPException(
                status_code=409, detail="knowledge_body_lifecycle_conflict"
            ) from exc

    @app.post(
        "/api/v1/knowledge-bodies/end-modifications",
        response_model=KnowledgeBodyLifecycleResult,
    )
    def end_topic_modifications(
        submission: NewKnowledgeBodySubmission,
    ) -> KnowledgeBodyLifecycleResult:
        if not end_modifications_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="ending_topic_modifications")
        try:
            # Finish any in-progress admission before checking for work. Release
            # the admission lock before the lifecycle asks for the exclusive body lease.
            with admission_lock:
                pointer = knowledge_bodies.read_active_pointer()
                if (
                    pointer is not None
                    and pointer.pointer_digest == submission.command.expected_pointer_digest
                    and body_work_pending()
                ):
                    raise HTTPException(status_code=409, detail="topic_modifications_busy")
            result = lifecycle.new_body(
                submission.command, updated_at=_now_timestamp(), end_modifications=True,
            )
            # A replay from an earlier editing session must leave the current pause in place.
            if result.active_pointer is not None and result.active_pointer.body_id == NO_TOPIC_WORKSPACE_ID:
                with knowledge_bodies.optional_read_lease() as lease:
                    if lease is not None and lease.binding.body_id == NO_TOPIC_WORKSPACE_ID:
                        runtime.active_topic_paused.clear()
            return result
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="knowledge_body_end_invalid") from exc
        except (LifecycleResourceBusyError, RuntimeError) as exc:
            LOGGER.exception("ending topic modifications failed")
            raise HTTPException(status_code=409, detail="knowledge_body_lifecycle_conflict") from exc
        finally:
            end_modifications_lock.release()

    @app.get("/api/v1/wiki/state", response_model=WikiStateBundle)
    def wiki_state() -> WikiStateBundle:
        try:
            return lifecycle.inspect_wiki_bundle()
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=503, detail="active_wiki_unavailable") from exc

    @app.delete(
        "/api/v1/wiki/state",
        response_model=KnowledgeBodyLifecycleResult,
    )
    def delete_wiki_state(
        submission: DeleteWikiStateSubmission,
    ) -> KnowledgeBodyLifecycleResult:
        try:
            return lifecycle.delete_wiki(
                submission.command,
                expected_entry_count=submission.expected_entry_count,
                updated_at=_now_timestamp(),
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="wiki_delete_confirmation_invalid") from exc
        except (LifecycleResourceBusyError, RuntimeError) as exc:
            raise HTTPException(
                status_code=409, detail="knowledge_body_lifecycle_conflict"
            ) from exc

    @app.get("/api/v1/documents", response_model=DocumentPage)
    def documents(
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
        cursor: str | None = None,
    ) -> DocumentPage:
        try:
            page = repository.documents(limit=limit, cursor=cursor)
            routing_view = (
                document_routing_readiness(
                    library_root=store.root,
                    database=database,
                    generation_id=page.generation_id,
                    profiles=document_routing_profiles,
                )
                if document_routing_profiles is not None
                else None
            )
            return page.model_copy(update={"document_routing": routing_view})
        except CursorError as exc:
            raise HTTPException(status_code=409, detail="document_cursor_stale") from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail="active_corpus_unavailable") from exc

    @app.get("/api/v1/documents/unprocessed", response_model=UnprocessedDocumentPage)
    def unprocessed_documents(
        request: Request,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
        cursor: Annotated[str | None, Query(max_length=2_000)] = None,
    ) -> UnprocessedDocumentPage:
        try:
            return repository.unprocessed_documents(
                limit=limit, cursor=cursor, active_binding=request.state.knowledge_body_binding
            )
        except CursorError as exc:
            raise HTTPException(status_code=409, detail="document_cursor_stale") from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail="active_corpus_unavailable") from exc

    def admit_document_recovery(
        request: Request,
        upload_id: str,
        idempotency_key: str,
        file: UploadFile | None = None,
    ) -> UploadAdmissionView:
        try:
            with admission_lock:
                admission = DocumentRecovery(repository.store, database).admit(
                    upload_id,
                    upload_manager,
                    active_binding=request.state.knowledge_body_binding,
                    idempotency_key=idempotency_key,
                    replacement=file.file if file else None,
                    original_name=(file.filename or "document.pdf") if file else None,
                )
            return UploadAdmissionView(upload=admission.upload, job=admission.job)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="unprocessed_document_not_found") from exc
        except IdempotencyConflictError as exc:
            raise HTTPException(status_code=409, detail="idempotency_conflict") from exc
        except UploadRejectedError as exc:
            raise HTTPException(status_code=422, detail=exc.upload.reason_code) from exc
        except (StateConflictError, OSError, ValueError) as exc:
            raise HTTPException(status_code=409, detail="document_recovery_unavailable") from exc

    @app.post(
        "/api/v1/documents/unprocessed/{upload_id}/retry",
        response_model=UploadAdmissionView,
        status_code=202,
    )
    def retry_unprocessed_document(
        request: Request,
        upload_id: str,
        idempotency_key: Annotated[str, Header(alias="Idempotency-Key")],
    ) -> UploadAdmissionView:
        return admit_document_recovery(request, upload_id, idempotency_key)

    @app.post(
        "/api/v1/documents/unprocessed/{upload_id}/replacement",
        response_model=UploadAdmissionView,
        status_code=202,
    )
    def replace_unprocessed_document(
        request: Request,
        upload_id: str,
        file: Annotated[UploadFile, File()],
        idempotency_key: Annotated[str, Header(alias="Idempotency-Key")],
    ) -> UploadAdmissionView:
        return admit_document_recovery(request, upload_id, idempotency_key, file)

    @app.delete(
        "/api/v1/documents/{document_id}",
        response_model=CorpusMutationView,
    )
    def remove_document(document_id: str) -> CorpusMutationView:
        try:
            with admission_lock:
                mutation = corpus_mutations.remove_document(document_id)
            if mutation.active_corpus_generation_id is not None:
                schedule_learned_preparation(mutation.active_corpus_generation_id)
            return mutation
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="document_not_found") from exc
        except CorpusMutationBusyError as exc:
            raise HTTPException(status_code=409, detail="corpus_mutation_busy") from exc
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=409, detail="corpus_mutation_conflict") from exc

    @app.delete("/api/v1/corpus", response_model=CorpusMutationView)
    def reset_corpus() -> CorpusMutationView:
        try:
            with admission_lock:
                return corpus_mutations.reset()
        except CorpusMutationBusyError as exc:
            raise HTTPException(status_code=409, detail="corpus_mutation_busy") from exc
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=409, detail="corpus_mutation_conflict") from exc

    @app.post("/api/v1/uploads", response_model=UploadAdmissionView, status_code=202)
    def upload_pdf(
        file: Annotated[UploadFile, File()],
        idempotency_key: Annotated[str, Header(alias="Idempotency-Key")],
        declared_language: Annotated[str | None, Form()] = None,
        extractor: Annotated[PdfExtractor | None, Form()] = None,
    ) -> UploadAdmissionView:
        try:
            with admission_lock:
                admission = upload_manager.admit_stream(
                    file.filename or "document.pdf",
                    file.file,
                    idempotency_key=idempotency_key,
                    declared_language=declared_language,
                    extractor=extractor,
                )
        except UploadRejectedError as exc:
            raise HTTPException(status_code=422, detail=exc.upload.reason_code) from exc
        except IdempotencyConflictError as exc:
            raise HTTPException(status_code=409, detail="idempotency_conflict") from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return UploadAdmissionView(upload=admission.upload, job=admission.job)

    @app.get("/api/v1/jobs", response_model=tuple[JobRecord, ...])
    def jobs(
        limit: Annotated[int, Query(ge=1, le=1_000)] = 200,
    ) -> tuple[JobRecord, ...]:
        return database.list_jobs(limit=limit)

    @app.get(
        "/api/v1/ingestion-queue",
        response_model=tuple[IngestionQueueItem, ...],
    )
    def ingestion_queue(
        limit: Annotated[int, Query(ge=1, le=1_000)] = 200,
    ) -> tuple[IngestionQueueItem, ...]:
        return repository.ingestion_queue(limit=limit)

    @app.get("/api/v1/preparation", response_model=DocumentPreparationView)
    def document_preparation() -> DocumentPreparationView:
        readiness = learned_readiness()
        corpus = readiness.preparation
        return DocumentPreparationView(
            generation_id=(corpus.generation_id if corpus is not None else None),
            documents=repository.ingestion_queue(limit=200),
            corpus=corpus,
            readiness_state=readiness.overall_state,
            revision=database.latest_event_id(),
        )

    selected_wiki = SelectedWikiReader(database, knowledge_bodies, search_profile=runtime.saved_hybrid_profile)

    @app.get("/api/v1/wiki/selected-graph", response_model=SelectedWikiOverview)
    def selected_wiki_graph(
        project_ids: Annotated[list[ProjectId], Query(min_length=1, max_length=MAX_SELECTED_WIKI_TOPICS)],
        limit: Annotated[int | None, Query(ge=1, le=MAX_GRAPH_NODES)] = None,
        semantic: bool = False,
        after: Annotated[str | None, Query(max_length=128)] = None,
    ) -> SelectedWikiOverview:
        if not project_selection_enabled:
            raise HTTPException(status_code=409, detail="saved_project_questions_unavailable")
        try:
            return selected_wiki.overview(tuple(project_ids), limit=limit, semantic=semantic, after=after)
        except ValueError as exc:
            if str(exc) == "selected_wiki_page_changed":
                raise HTTPException(409, detail=str(exc)) from exc
            if str(exc) == "selected_wiki_preview_has_no_pages":
                raise HTTPException(422, detail=str(exc)) from exc
            if str(exc) == "saved_project_version_unavailable":
                raise HTTPException(status_code=404, detail="saved_project_version_unavailable") from exc
            if str(exc) in {"selected_wiki_limit_too_small", "selected_wiki_topic_limit"}:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            raise

    @app.get("/api/v1/wiki/selected-answers/{message_id}", response_model=SelectedWikiAnswer)
    def selected_wiki_answer(message_id: str, semantic: bool = False) -> SelectedWikiAnswer:
        if not project_selection_enabled:
            raise HTTPException(status_code=409, detail="saved_project_questions_unavailable")
        try:
            return selected_wiki.answer(message_id, semantic=semantic)
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=404, detail="reviewed_answer_not_found") from exc

    @app.get("/api/v1/wiki/graph", response_model=WikiGraphView)
    def wiki_graph(
        limit: Annotated[int, Query(ge=2, le=10_000)] = 1_000,
        query: str | None = None,
        entry_id: str | None = None,
        semantic: bool = False,
    ) -> WikiGraphView:
        try:
            return wiki_reader.graph(
                limit=limit,
                query=query,
                entry_id=entry_id,
                include_semantic_positions=semantic,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="wiki_entry_not_found") from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail="active_wiki_unavailable") from exc

    @app.get("/api/v1/wiki/entries", response_model=WikiEntryPage)
    def wiki_entries(
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
        cursor: str | None = None,
        query: str | None = None,
    ) -> WikiEntryPage:
        try:
            return wiki_reader.entries(limit=limit, cursor=cursor, query=query)
        except WikiCursorError as exc:
            raise HTTPException(status_code=409, detail="wiki_cursor_stale") from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail="active_wiki_unavailable") from exc

    @app.get("/api/v1/wiki/entries/{entry_id}", response_model=WikiEntryView)
    def wiki_entry(entry_id: str) -> WikiEntryView:
        try:
            return wiki_reader.entry(entry_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="wiki_entry_not_found") from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail="active_wiki_unavailable") from exc

    @app.get("/api/v1/events", response_model=None)
    async def events(
        request: Request,
        after: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=1_000)] = 1_000,
        last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
    ) -> JobEventPage | StreamingResponse:
        cursor = after
        if last_event_id is not None:
            try:
                cursor = max(cursor, int(last_event_id))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail="invalid_event_cursor") from exc
        if "text/event-stream" in request.headers.get("accept", ""):
            return StreamingResponse(
                _event_stream(request, database, cursor),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        items = database.events_after(cursor, limit=limit)
        return JobEventPage(
            items=items,
            latest_event_id=database.latest_event_id(),
        )

    @app.get("/api/v1/jobs/{job_id}", response_model=JobRecord)
    def job(job_id: str) -> JobRecord:
        try:
            return database.get_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="job_not_found") from exc

    @app.get("/api/v1/jobs/{job_id}/events", response_model=JobEventPage)
    def job_events(
        job_id: str,
        limit: Annotated[int, Query(ge=1, le=1_000)] = 1_000,
    ) -> JobEventPage:
        try:
            items = database.events_for_job(job_id, limit=limit)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="job_not_found") from exc
        return JobEventPage(
            items=items,
            latest_event_id=(items[-1].event_id if items else database.latest_event_id()),
        )

    @app.post("/api/v1/jobs/{job_id}/retry", response_model=JobRecord, status_code=202)
    def retry_job(job_id: str) -> JobRecord:
        try:
            return runtime.retry_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="job_not_found") from exc
        except StateConflictError as exc:
            raise HTTPException(status_code=409, detail="job_not_retryable") from exc

    @app.post("/api/v1/jobs/{job_id}/acknowledge", response_model=JobRecord)
    def acknowledge_job(job_id: str) -> JobRecord:
        try:
            database.acknowledge_job(
                job_id,
                actor="local-operator",
                acknowledged_at=_now_timestamp(),
            )
            return database.get_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="job_not_found") from exc

    @app.post("/api/v1/jobs/{job_id}/extend-time")
    def extend_chat_time(job_id: str, grant: TimeExtensionGrant | CallExtensionGrant) -> dict[str, int]:
        if isinstance(grant, CallExtensionGrant):
            from super_rag.runtime.time_extension import CALL_INCREMENT

            if not runtime.extend_chat_calls(job_id, grant.request_id):
                raise HTTPException(status_code=409, detail="call_extension_not_pending")
            return {"added_calls": CALL_INCREMENT}
        if not runtime.extend_chat_time(job_id, grant.request_id, grant.minutes):
            raise HTTPException(status_code=409, detail="time_extension_not_pending")
        return {"added_minutes": grant.minutes}

    @app.post("/api/v1/jobs/{job_id}/cancel", response_model=JobRecord, status_code=202)
    def cancel_job(job_id: str) -> JobRecord:
        try:
            selected = database.get_job(job_id)
            if (
                selected.kind not in {JobKind.chat, JobKind.saved_topic_search_index}
                and runtime.active_topic_paused.is_set()
            ):
                raise HTTPException(status_code=409, detail="active_topic_paused")
            if selected.kind == JobKind.ingestion:
                return runtime.cancel_ingestion_job(job_id)
            if selected.kind == JobKind.chat:
                return runtime.cancel_chat_job(job_id)
            return runtime.cancel_index_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="job_not_found") from exc
        except StateConflictError as exc:
            raise HTTPException(status_code=409, detail="job_not_cancellable") from exc

    @app.get("/api/v1/chat/sessions", response_model=ChatSessionPage)
    def list_sessions(
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
        cursor: Annotated[str | None, Query(max_length=2_000)] = None,
    ) -> ChatSessionPage:
        try:
            return runtime.list_sessions(limit=limit, cursor=cursor)
        except SessionHistoryChangedError as exc:
            raise HTTPException(status_code=409, detail="session_history_changed") from exc
        except SessionHistoryCursorError as exc:
            raise HTTPException(status_code=422, detail="invalid_session_cursor") from exc

    @app.delete("/api/v1/chat/sessions/{session_id}", status_code=204, response_class=Response)
    def delete_session(session_id: str) -> Response:
        try:
            with admission_lock:
                database.delete_session(session_id, deleted_at=_now_timestamp())
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="session_not_found") from exc
        except StateConflictError as exc:
            raise HTTPException(status_code=409, detail="session_message_active") from exc
        return Response(status_code=204)

    @app.post("/api/v1/chat/sessions", response_model=ChatSessionView, status_code=201)
    def create_session() -> ChatSessionView:
        return runtime.create_session()

    def with_reviewed_claim_links(
        messages: tuple[ChatMessageView, ...], stored: tuple[ChatMessageView, ...],
    ) -> tuple[ChatMessageView, ...]:
        if not project_selection_enabled:
            return messages
        available = database.messages_with_reviewed_claims(messages)
        offers = (
            # Availability comes from the current view. The identity must agree
            # with the stored answer even if its old layout was rebuilt for display.
            database.partial_follow_up_offers(tuple(
                view.model_copy(update={"answer_presentation": raw.answer_presentation})
                for view, raw in zip(messages, stored, strict=True)
                if view.answer_shortfalls and view.message_id == raw.message_id
            ))
            if selected_chat_enabled and not runtime.chat_study_options.isolated_study else {}
        )
        return tuple(
            message.model_copy(update={
                "reviewed_claims_available": message.message_id in available,
                "follow_up_offer": offers.get(message.message_id),
            }) if message.message_id in available or message.message_id in offers else message
            for message in messages
        )

    def present_chat_session(session: ChatSessionView) -> ChatSessionView:
        presented = runtime.present_session(session)
        return presented.model_copy(update={"messages": with_reviewed_claim_links(presented.messages, session.messages)})

    @app.get("/api/v1/chat/sessions/{session_id}", response_model=ChatSessionView)
    def get_session(
        session_id: str,
        limit: Annotated[int, Query(ge=1, le=500)] = 200,
    ) -> ChatSessionView:
        try:
            session = database.get_session_message_page(session_id, limit=limit)
            return present_chat_session(session)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="session_not_found") from exc
        except IdempotencyConflictError as exc:
            raise HTTPException(status_code=409, detail="idempotency_conflict") from exc

    @app.get("/api/v1/chat/sessions/{session_id}/messages", response_model=ChatMessagePage)
    def get_session_messages(
        session_id: str,
        cursor: Annotated[str | None, Query(max_length=2_000)] = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
    ) -> ChatMessagePage:
        try:
            session = database.get_session_message_page(session_id, limit=limit, cursor=cursor)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="session_not_found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="invalid_message_cursor") from exc
        presented = present_chat_session(session)
        return ChatMessagePage(
            items=presented.messages, next_cursor=presented.earlier_messages_cursor
        )

    @app.post(
        "/api/v1/chat/sessions/{session_id}/messages",
        response_model=ChatMessageView,
        status_code=202,
    )
    def submit_message(
        session_id: str,
        submission: ChatSubmission,
        idempotency_key: Annotated[str, Header(alias="Idempotency-Key")],
        expected_reader: Annotated[str | None, Header(alias="X-RAGI-Reasoning-Profile", max_length=80)] = None,
    ) -> ChatMessageView:
        if not answer_detail_supported and (
            submission.answer_detail != AnswerDetailPreference.standard
            or submission.expand_from_message_id is not None
        ):
            raise HTTPException(status_code=422, detail="answer_detail_not_supported")
        try:
            with admission_lock:
                if end_modifications_lock.locked():
                    raise HTTPException(status_code=409, detail="ending_topic_modifications")
                # An accepted request already has its own immutable source selection.
                # The transaction still compares the whole request before replay.
                replay = database.get_job_by_idempotency(JobKind.chat, f"{session_id}:{idempotency_key}")
                # Signing out must not hide an existing answer or turn a retry into
                # a new submission. Only a new request needs fresh credentials.
                if replay is None and reasoning_settings_enabled and reader_assembly is not None:
                    # A draft from another window must not silently go to a different provider.
                    if expected_reader is not None and (
                        semantic_profile is None or semantic_profile.profile_digest != expected_reader
                    ):
                        raise HTTPException(409, detail="reasoning_settings_changed")
                    ready, failure = reader_assembly.provider_status(refresh=True)
                    if not ready:
                        raise HTTPException(409, detail=failure or "reasoning_model_unavailable")
                scoped = submission.selection is not None
                if replay is None and (project_selection_enabled or rollback_unified_chat or submission.working_topic_id is not None):
                    session = database.get_session(session_id, message_limit=1)
                    scoped = scoped or submission.project_ids is not None or session.selected_project_ids is not None
                    if submission.working_topic_id is not None:
                        if scoped:
                            raise HTTPException(status_code=422, detail="working_topic_requires_regular_chat")
                        pointer = knowledge_bodies.read_active_pointer()
                        if pointer is None or pointer.body_id != submission.working_topic_id:
                            raise HTTPException(status_code=409, detail="active_topic_changed")
                        database.latest_saved_projects((submission.working_topic_id,))
                    elif not scoped and selected_chat_enabled:
                        raise HTTPException(status_code=422, detail="topic_selection_required")
                if replay is None and not scoped:
                    if runtime.active_topic_paused.is_set():
                        raise HTTPException(status_code=409, detail="active_topic_paused")
                    pointer = knowledge_bodies.read_active_pointer()
                    if pointer is not None and pointer.body_id == NO_TOPIC_WORKSPACE_ID:
                        raise HTTPException(status_code=409, detail="topic_not_open_for_editing")
                    retrieval_readiness = learned_readiness()
                    if retrieval_readiness.selected and retrieval_readiness.overall_state != "ready":
                        raise HTTPException(status_code=409, detail="learned_retrieval_not_ready")
                message = runtime.submit_question(
                    session_id,
                    submission.question,
                    idempotency_key=idempotency_key,
                    evidence_lane_profile_id=submission.evidence_lane_profile_id,
                    answer_detail=submission.answer_detail,
                    effort=submission.effort,
                    interactive_time_budget=submission.interactive_time_budget,
                    expand_from_message_id=submission.expand_from_message_id,
                    follow_up_to=submission.follow_up_to,
                    project_ids=submission.project_ids,
                    selection=submission.selection,
                    working_topic_id=submission.working_topic_id,
                    guidance_revisions=submission.guidance_revisions,
                    disable_guidance=submission.disable_guidance,
                    project_selection_enabled=selected_chat_enabled,
                    unified_chat_enabled=not rollback_unified_chat,
                )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="session_not_found") from exc
        except IdempotencyConflictError as exc:
            raise HTTPException(status_code=409, detail="idempotency_conflict") from exc
        except SelectionChangedError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except StateConflictError as exc:
            raise HTTPException(status_code=409, detail="session_message_active") from exc
        # A completed reply may have lost access to its sources since the original POST.
        current = runtime.present_message(message) if replay is not None and message.answer_shortfalls else message
        return with_reviewed_claim_links((current,), (message,))[0]

    @app.get("/api/v1/evidence-lane-profiles")
    def evidence_lane_profiles() -> dict[str, object]:
        return {
            "default_profile_id": runtime.default_evidence_lane_profile_id,
            "profiles": [
                profile.model_dump(mode="json")
                for profile in named_evidence_lane_profiles().values()
            ],
        }

    @app.get("/api/v1/chat/messages/{message_id}/execution-policy")
    def get_chat_execution_policy(message_id: str) -> ChatExecutionPolicy | None:
        try:
            message = database.get_message(message_id)
            database.require_visible_session(message.session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="message_not_found") from exc
        return database.chat_execution_policy(message_id)

    @app.get("/api/v1/chat/messages/{message_id}", response_model=ChatMessageView)
    def get_message(message_id: str) -> ChatMessageView:
        try:
            message = database.get_message(message_id)
            database.require_visible_session(message.session_id)
            presented = with_reviewed_claim_links((runtime.present_message(message),), (message,))[0]
            if presented.active_body_context and presented.interactive_time_budget:
                presented = presented.model_copy(update={"time_extension": runtime.pending_time_extension(message.job.job_id)})
            return presented
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="message_not_found") from exc

    return app


def build_default_app(library_root: Path) -> FastAPI:
    configured = os.environ.get("RAGI_SAVED_BODY_ROOT")
    return create_app(
        library_root,
        pdf_extractor="marker",
        saved_body_root=Path(configured).expanduser() if configured else None,
    )


def _now_timestamp() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _specialisation_status(
    *,
    profile: EvidenceLaneProfile,
    wiki_ready: bool,
    semantic_provider_ready: bool | None,
) -> SpecialisationStatusView:
    mode: Literal[
        "disabled",
        "semantic_shadow",
        "semantic_evaluation",
        "utility_shadow",
        "utility_evaluation",
        "default_active",
        "integrity_fallback",
    ]
    if profile.utility_seed_mode == UtilitySeedMode.active:
        mode = "default_active"
        label = "Semantic graph routes and bounded use-based ordering are active."
    elif profile.semantic_seed_mode == SemanticSeedMode.active:
        mode = "default_active"
        label = "Semantic graph routes are active; fresh search remains available."
    elif profile.utility_seed_mode == UtilitySeedMode.evaluation:
        mode = "utility_evaluation"
        label = "Semantic graph routes and bounded use-based ordering are active for evaluation."
    elif profile.utility_seed_mode == UtilitySeedMode.shadow:
        mode = "utility_shadow"
        label = "Use-based graph ordering is being observed without changing answers."
    elif profile.semantic_seed_mode == SemanticSeedMode.evaluation:
        mode = "semantic_evaluation"
        label = "Semantic graph routes are active for evaluation; fresh search remains available."
    elif profile.semantic_seed_mode == SemanticSeedMode.shadow:
        mode = "semantic_shadow"
        label = "Semantic graph routes are being observed without changing answers."
    else:
        return SpecialisationStatusView(
            mode="disabled",
            readiness="ready" if wiki_ready else "warming",
            graph_growth_enabled=profile.graph_mutation.value == "read_write",
            message=(
                "Specialisation ranking is disabled. The verified question graph can still grow."
                if profile.graph_mutation.value == "read_write"
                else "Specialisation ranking is disabled. The question graph is read-only."
            ),
        )
    readiness: Literal["ready", "warming", "unavailable"] = (
        "ready"
        if wiki_ready and semantic_provider_ready is True
        else "warming"
        if wiki_ready
        else "unavailable"
    )
    return SpecialisationStatusView(
        mode=mode,
        readiness=readiness,
        graph_growth_enabled=profile.graph_mutation.value == "read_write",
        message=label,
    )


def _valid_session_id(value: str | None) -> bool:
    return bool(
        value and len(value) == 64 and all(character in "0123456789abcdef" for character in value)
    )


def _correlation_id(value: str | None) -> str:
    if (
        value
        and len(value) <= 300
        and all(character.isalnum() or character in "-_:" for character in value)
    ):
        return value
    return uuid4().hex


def _csrf_token(secret: bytes, session_id: str) -> str:
    return hmac.new(secret, session_id.encode("ascii"), hashlib.sha256).hexdigest()


def _valid_csrf(
    secret: bytes,
    *,
    session_cookie: str | None,
    supplied_token: str | None,
) -> bool:
    if not _valid_session_id(session_cookie) or supplied_token is None:
        return False
    assert session_cookie is not None
    return hmac.compare_digest(_csrf_token(secret, session_cookie), supplied_token)


def _same_origin(origin: str | None, scheme: str, host: str | None) -> bool:
    if origin is None or host is None:
        return False
    parsed = urlsplit(origin)
    return (
        parsed.scheme.casefold() == scheme.casefold()
        and parsed.netloc.casefold() == host.casefold()
        and not parsed.path
        and not parsed.query
        and not parsed.fragment
    )


def _api_error_response(
    *,
    code: str,
    message: str,
    status_code: int,
    correlation_id: str,
    retryable: bool = False,
) -> JSONResponse:
    error = ApiError(
        code=code,
        message=message,
        retryable=retryable,
        correlation_id=correlation_id,
    )
    response = JSONResponse(status_code=status_code, content=error.model_dump(mode="json"))
    response.headers["Content-Security-Policy"] = (
        "default-src 'none'; frame-ancestors 'none'; base-uri 'none'"
    )
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Correlation-ID"] = correlation_id
    return response


def _safe_error_message(code: str) -> str:
    messages = {
        "guidance_changed": "Check the latest guidance for the selected Topics and submit again.",
        "guidance_paused": "Topic guidance is paused. Disable guidance for this question to continue.",
        "guidance_too_long": "Shorten the combined guidance to 8,000 characters or disable it for this question.",
        "guidance_record_damaged": "The saved guidance could not be verified.",
        "expansion_inherits_guidance": "Expanding an answer retains its original guidance.",
        "follow_up_sources_changed": "Restore the original sources and versions before asking a follow-up.",
        "follow_up_unavailable": "Check the original answer in this chat before asking a follow-up.",
        "active_topic_changed": "The loaded topic changed before Pause or Resume could be applied.",
        "active_topic_pause_busy": "Wait for the current topic work to finish before pausing.",
        "topic_not_open_for_editing": "Open a topic in Topics before changing its working copy.",
        "knowledge_body_end_invalid": "RAGI could not end modifications with the selected option.",
        "recovery_original_changed": "The retained original changed before it could be admitted. Choose a replacement PDF.",
        "unprocessed_document_not_found": "That unprocessed document is unavailable in this topic.",
        "document_recovery_unavailable": "This document cannot be retried now. Reload the list or choose a replacement PDF.",
        "invalid_pdf_magic": "The selected file does not have a valid PDF header.",
        "upload_too_large": "The selected PDF exceeds the configured upload limit.",
        "tested_pdf_tools_unavailable": "The RAGI-tested PDF tools are unavailable on this computer.",
        "installed_pdf_tools_unavailable": "RAGI could not select the installed PDF tools. Check the current tool status.",
        "empty_upload": "The selected PDF is empty.",
        "active_corpus_unavailable": "No authenticated active corpus is available.",
        "active_wiki_unavailable": "No authenticated active wiki is available.",
        "idempotency_conflict": "This request key was already used for different content.",
        "session_history_changed": "Chat activity changed. Reload the recent-chat list.",
        "invalid_message_cursor": "That earlier-message page is unavailable. Reopen the chat.",
        "invalid_session_cursor": "That chat-history page is no longer available. Reload the list.",
        "session_message_active": "Wait for the active question in this session to finish.",
        "saved_project_questions_unavailable": "Questions across saved projects are not available yet.",
        "topic_selection_required": "Tick at least one topic before asking a question.",
        "working_topic_requires_regular_chat": "Start a new chat to use the working copy of the loaded topic.",
        "saved_project_selection_empty": "Select at least one saved project.",
        "thorough_unavailable_during_rollback": "Standard search is available during Chat rollback.",
        "saved_project_version_unavailable": "A selected project has no available saved version.",
        "saved_search_preparation_failed": "RAGI could not prepare search for this saved topic.",
        "answer_detail_not_supported": (
            "The selected application profile supports Standard answers only."
        ),
        "document_not_found": "That document is not present in the active corpus.",
        "corpus_mutation_busy": (
            "Wait for active or retryable document and question jobs to finish first."
        ),
        "corpus_mutation_conflict": (
            "The corpus changed while RAGI was preparing the removal. Refresh and try again."
        ),
        "knowledge_body_integrity_check_busy": (
            "Wait for document preparation and questions to finish before checking data integrity."
        ),
        "knowledge_body_integrity_check_active": (
            "Wait for the local data integrity check to finish."
        ),
    }
    return messages.get(code, "RAGI rejected the request safely.")


async def _event_stream(
    request: Request,
    database: RagiDatabase,
    cursor: int,
) -> AsyncIterator[str]:
    heartbeat_at = asyncio.get_running_loop().time() + 15
    while not await request.is_disconnected():
        events = database.events_after(cursor)
        if events:
            for event in events:
                cursor = event.event_id
                yield (f"id: {event.event_id}\nevent: job\ndata: {event.model_dump_json()}\n\n")
            heartbeat_at = asyncio.get_running_loop().time() + 15
        elif asyncio.get_running_loop().time() >= heartbeat_at:
            yield ": heartbeat\n\n"
            heartbeat_at = asyncio.get_running_loop().time() + 15
        await asyncio.sleep(0.5)


__all__ = ["build_default_app", "create_app"]
