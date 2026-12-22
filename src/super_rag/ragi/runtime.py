"""Durable worker lanes joining RAGI state to verified library workflows."""

from __future__ import annotations

import inspect
import json
import logging
import sqlite3
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event as ThreadEvent
from threading import Lock
from time import monotonic
from typing import Any, Protocol
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from super_rag.ingestion.isolation import (
    ReconstructionEnvironmentUnavailableError,
    ReconstructionWorkerCancelledError,
)
from super_rag.ingestion.preparation import PdfPreparationPolicy
from super_rag.ingestion.progress import (
    DocumentPreparationStage,
    DocumentPreparationUnit,
    DocumentPreparationUpdate,
)
from super_rag.library.citation_presentation import (
    CitationPresentationSource,
    QuestionAnswerPresentation,
    build_question_answer_presentation,
)
from super_rag.library.contracts import (
    CorpusSnapshot,
    InboxRunReport,
    QuestionCitationBinding,
    QuestionCitationPassage,
    QuestionResult,
    QuestionRunReport,
    QuestionSessionResult,
    QuestionSpec,
)
from super_rag.library.partial_continuation import (
    PARTIAL_CONTINUATION_MAXIMUM_LINEAGE_DEPTH,
    ContinuationEvidenceBinding,
    PartialAnswerWorkingCheckpoint,
    PartialContinuationIdentity,
    PartialContinuationRejection,
    partial_continuation_discovery_key,
    select_partial_continuation,
)
from super_rag.library.provider import (
    RAGI_PARAGRAPH_REQUIREMENT_WAVE_PROFILE,
    LibraryRetrievalProfile,
    paragraph_evidence_leaves,
    reconstruct_retrieval_evidence,
)
from super_rag.library.store import DocumentLibraryStore
from super_rag.ragi.chat_continuation import checkpoint_for
from super_rag.ragi.chat_memory import ChatMemory, MemoryPublication
from super_rag.ragi.chat_passage_search import passage_search_choice
from super_rag.ragi.chat_sources import ChatSourceBinding, SelectionChangedError, bind_sources
from super_rag.ragi.chat_switches import additional_review_choice
from super_rag.ragi.chat_time_budgets import FULL_TEXT_CHAT_MINUTES, load_chat_time_budgets
from super_rag.ragi.citation_excerpts import render_citation
from super_rag.ragi.citation_windows import render_citation_windows
from super_rag.ragi.contracts import (
    PASSAGE_UNAVAILABLE,
    AnswerShortfallView,
    ChatMessageView,
    ChatProjectScope,
    ChatSelection,
    ChatSessionPage,
    ChatSessionView,
    CitationView,
    FollowUpReference,
    HierarchicalDocumentTechnicalDetailsView,
    IngestionOutcome,
    JobKind,
    JobProgressSnapshot,
    JobRecord,
    JobState,
    PreparationProgressStage,
    PreparationProgressStatus,
    PreparationProgressUnit,
    PreparationProgressUpdate,
    ProjectSearchOutcome,
    SavedProjectVersion,
    TimeExtensionRequest,
    preparation_progress_percent,
)
from super_rag.ragi.conversation import (
    AnswerMemoryValidity,
    ConversationalReuseDecision,
    ConversationContextSelection,
    ConversationRelationship,
    ConversationResolutionBinding,
    ConversationReuseRoute,
    SessionAnswerMemoryProjection,
    ValidatedConversationResolution,
    build_conversation_context,
    same_selected_versions,
)
from super_rag.ragi.database import (
    RagiDatabase,
    StateConflictError,
    is_transient_database_contention,
)
from super_rag.ragi.durable_publication import DurablePublicationCoordinator
from super_rag.ragi.durable_semantic import (
    DurableExternalExecutionIndeterminateError,
    DurableSemanticAttemptRunner,
)
from super_rag.ragi.invocation_ledger import DurableInvocationLedger
from super_rag.ragi.knowledge_body import KnowledgeBodyBinding, KnowledgeBodyStore
from super_rag.ragi.preparation_progress import LatestValueProgressRelay
from super_rag.ragi.protected_artifacts import ProtectedArtifactStore
from super_rag.ragi.reasoning_failures import reasoning_failure
from super_rag.ragi.reviewed_claims import ReviewedAnswerClaims
from super_rag.retrieval.answer_detail import AnswerDetailPreference
from super_rag.retrieval.contracts import (
    GenerationRef,
    TerminalOutcomeKind,
    canonical_digest,
    canonical_json_bytes,
    text_digest,
)
from super_rag.retrieval.learned_index_jobs import DerivedArtifactJobHandler
from super_rag.retrieval.learned_retrieval_contracts import EmbeddingProvider
from super_rag.retrieval.local_index import IndexedLeaf
from super_rag.runtime import passage_review
from super_rag.runtime.budget import RequestBudget
from super_rag.runtime.executor import CancellationToken
from super_rag.runtime.profiles import (
    ChatEffort,
    ChatExecutionPolicy,
    ChatStudyOptions,
    EffortMode,
    chat_execution_policy,
)
from super_rag.runtime.progress import (
    QuestionProgressCallback,
    QuestionProgressStage,
    QuestionProgressStatus,
    QuestionProgressUpdate,
    report_question_progress,
)
from super_rag.runtime.time_extension import (
    CALL_INCREMENT,
    QuestionTimeExtension,
    TimeExtensionPhase,
)
from super_rag.semantic.durability import (
    ApplicationEffectKind,
    ApplicationEffectRecord,
    ApplicationEffectState,
    DurableQuestionExecution,
    DurableQuestionExecutionState,
    SemanticProviderOutputReceipt,
    make_application_effect_id,
    make_question_execution_id,
)
from super_rag.wiki.contracts import answer_release_policy
from super_rag.wiki.routing_contracts import (
    PRODUCTION_EVIDENCE_LANES,
    evidence_lane_profile_by_id,
)

RAGI_INTERACTIVE_RETRIEVAL_DEPTH = 15
RAGI_CONVERSATION_MAXIMUM_TURNS = 6
RAGI_CONVERSATION_MAXIMUM_CHARACTERS = 80_000
_MAXIMUM_DATABASE_CONTENTION_ATTEMPTS = 3
LOGGER = logging.getLogger(__name__)


class LibraryServices(Protocol):
    def ingest_document(
        self,
        source: Path,
        *,
        run_id: str,
        original_name: str | None = None,
        declared_language: str | None = None,
        preparation: PdfPreparationPolicy | None = None,
        cancel_requested: Callable[[], bool] | None = None,
        progress: Callable[[DocumentPreparationUpdate], None] | None = None,
    ) -> InboxRunReport: ...

    def answer_question(
        self,
        question: QuestionSpec,
        *,
        session_id: str,
        run_id: str,
        progress: QuestionProgressCallback | None = None,
        cancellation: CancellationToken | None = None,
    ) -> QuestionRunReport: ...


_SAVED_CHAT_PUBLICATION_SCHEMA = "ragi-saved-chat-prepublication.v1"


class _SavedChatPublication(BaseModel):
    """The checked result to publish atomically to history, including claim bindings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    message: ChatMessageView
    reviewed_claims: ReviewedAnswerClaims | None
    checkpoint: PartialAnswerWorkingCheckpoint | None = Field(default=None, exclude_if=lambda item: item is None)
    observation: str | None = Field(default=None, exclude_if=lambda item: item is None)
    origin_revisions: tuple[str, ...] = Field(default=(), exclude_if=lambda item: not item)
    memory: MemoryPublication | None = Field(default=None, exclude_if=lambda item: item is None)



class RagiRuntime:
    def __init__(
        self,
        library_root: Path,
        database: RagiDatabase,
        services: LibraryServices,
        *,
        now: Callable[[], datetime] | None = None,
        identity: Callable[[], str] | None = None,
        worker_identity: str = "ragi-local-worker",
        default_evidence_lane_profile_id: str = PRODUCTION_EVIDENCE_LANES.profile_id,
        answer_detail_supported: bool = False,
        index_job_handlers: Mapping[JobKind, DerivedArtifactJobHandler] | None = None,
        learned_preparation: Callable[[str], object] | None = None,
        knowledge_body_store: KnowledgeBodyStore | None = None,
        document_store: DocumentLibraryStore | None = None,
        qa_trace_root: Path | None = None,
        saved_search_profile: LibraryRetrievalProfile = RAGI_PARAGRAPH_REQUIREMENT_WAVE_PROFILE,
        saved_search_budget: RequestBudget | None = None,
        single_chat_enabled: bool = False,
        chat_study_options: ChatStudyOptions | None = None,
    ) -> None:
        self.application_root = library_root.expanduser().absolute().resolve()
        self.knowledge_bodies = knowledge_body_store or KnowledgeBodyStore(self.application_root)
        if self.knowledge_bodies.root != self.application_root:
            raise ValueError("runtime knowledge-body store belongs to another application root")
        active_pointer = self.knowledge_bodies.read_active_pointer()
        body_root = (
            self.knowledge_bodies.active_body_root
            if active_pointer is not None
            else self.knowledge_bodies.state_root / "uninitialized-body"
        )
        if document_store is not None:
            selected_store_root = document_store.root.resolve()
            if active_pointer is not None and selected_store_root != body_root.resolve():
                raise ValueError("runtime document store is not the active knowledge body")
            if active_pointer is None and selected_store_root not in {
                self.application_root,
                body_root.resolve(),
            }:
                raise ValueError("runtime document store is outside the selected body layout")
            self.store = document_store
        else:
            self.store = DocumentLibraryStore(body_root)
        self.store.initialize()
        self.database = database
        self.database.initialize()
        self.invocation_ledger = DurableInvocationLedger(database)
        self.protected_artifacts = ProtectedArtifactStore(self.application_root)
        self.services = services
        self.saved_search_profile = saved_search_profile
        # Admission only. Queued and interrupted jobs keep their recorded workflow.
        self.guidance_enabled = False
        self.single_chat_enabled = single_chat_enabled
        self.chat_study_options = chat_study_options or ChatStudyOptions()
        self.full_text_chat = False
        self.saved_hybrid_profile: LibraryRetrievalProfile | None = None
        self.saved_embedding_provider: EmbeddingProvider | None = None
        self.saved_search_budget = saved_search_budget or RequestBudget()
        evidence_lane_profile_by_id(default_evidence_lane_profile_id)
        self.default_evidence_lane_profile_id = default_evidence_lane_profile_id
        self.answer_detail_supported = answer_detail_supported
        self.index_job_handlers = dict(index_job_handlers or {})
        self.learned_preparation = learned_preparation
        if set(self.index_job_handlers) - {
            JobKind.paragraph_lexical_index,
            JobKind.dense_index,
            JobKind.internal_reference_projection,
            JobKind.context_inventory,
            JobKind.saved_topic_search_index,
        }:
            raise ValueError("derived-artifact handlers contain an unsupported job kind")
        self.now = now or (lambda: datetime.now(UTC))
        self.identity = identity or (lambda: uuid4().hex)
        self.worker_identity = worker_identity
        self.qa_trace_root = qa_trace_root
        self.active_topic_paused = ThreadEvent()
        self._lane_locks = {kind: Lock() for kind in JobKind}
        self._cancellation_lock = Lock()
        self._chat_cancellations: dict[str, CancellationToken] = {}
        self._index_cancellations: dict[str, ThreadEvent] = {}
        self._body_binding_context: ContextVar[KnowledgeBodyBinding | None] = ContextVar(
            f"ragi_body_binding_{id(self)}",
            default=None,
        )
        self.database.set_active_body_binding_provider(self._current_body_binding)

    def _current_body_binding(self) -> KnowledgeBodyBinding | None:
        return self._body_binding_context.get()

    def _require_record_in_current_body(self, record_kind: str, record_id: str) -> None:
        current = self._current_body_binding()
        projection = self.database.get_operational_body_binding(record_kind, record_id)
        if current is None:
            if not projection.legacy_view_only:
                raise StateConflictError("body-bound record has no selected knowledge body")
            return
        binding = projection.binding
        if (
            binding is None
            or binding.body_id != current.body_id
            or binding.working_instance_id != current.working_instance_id
        ):
            raise StateConflictError("record belongs to another knowledge body")

    @contextmanager
    def body_operation(self):
        """Pin one body binding across a request, command, or worker operation."""

        with self.knowledge_bodies.optional_read_lease() as lease:
            if lease is None:
                token = self._body_binding_context.set(None)
                try:
                    yield None
                finally:
                    self._body_binding_context.reset(token)
                return
            if self.store.root != lease.body_root.resolve():
                raise RuntimeError("body-backed runtime resources require reopening")
            token = self._body_binding_context.set(lease.binding)
            try:
                yield lease
            finally:
                self._body_binding_context.reset(token)

    def list_sessions(self, *, limit: int = 50, cursor: str | None = None) -> ChatSessionPage:
        with self.body_operation():
            return self.database.list_sessions(
                limit=limit, cursor=cursor, active_binding=self._current_body_binding(),
            )

    def create_session(self) -> ChatSessionView:
        with self.body_operation():
            return self._create_session_in_body()

    def _create_session_in_body(self) -> ChatSessionView:
        timestamp = _timestamp(self.now())
        binding = self._current_body_binding()
        body_id = binding.body_id if binding is not None else None
        return self.database.create_session(
            ChatSessionView(
                session_id=f"session:{self.identity()}",
                created_at=timestamp,
                updated_at=timestamp,
                originating_body_id=body_id,
                originating_working_instance_id=(
                    binding.working_instance_id if binding is not None else None
                ),
                originating_body_label=(
                    self.database.knowledge_body_display_name(body_id) or body_id
                    if body_id is not None
                    else "Historical body (identity unavailable)"
                ),
            )
        )

    def submit_question(
        self,
        session_id: str,
        question: str,
        *,
        idempotency_key: str,
        evidence_lane_profile_id: str | None = None,
        answer_detail: AnswerDetailPreference = AnswerDetailPreference.standard,
        effort: ChatEffort = EffortMode.standard,
        interactive_time_budget: bool = False,
        expand_from_message_id: str | None = None,
        follow_up_to: FollowUpReference | None = None,
        project_ids: tuple[str, ...] | None = None,
        selection: ChatSelection | None = None,
        working_topic_id: str | None = None,
        guidance_revisions: dict[str, int] | None = None,
        disable_guidance: bool = False,
        project_selection_enabled: bool = False,
        unified_chat_enabled: bool = True,
    ) -> ChatMessageView:
        with self.body_operation():
            return self._submit_question_in_body(
                session_id,
                question,
                idempotency_key=idempotency_key,
                evidence_lane_profile_id=evidence_lane_profile_id,
                answer_detail=answer_detail,
                effort=effort,
                interactive_time_budget=interactive_time_budget,
                expand_from_message_id=expand_from_message_id,
                follow_up_to=follow_up_to,
                project_ids=project_ids,
                selection=selection,
                working_topic_id=working_topic_id,
                guidance_revisions=guidance_revisions,
                disable_guidance=disable_guidance,
                project_selection_enabled=project_selection_enabled,
                unified_chat_enabled=unified_chat_enabled,
            )

    def _submit_question_in_body(
        self,
        session_id: str,
        question: str,
        *,
        idempotency_key: str,
        evidence_lane_profile_id: str | None = None,
        answer_detail: AnswerDetailPreference = AnswerDetailPreference.standard,
        effort: ChatEffort = EffortMode.standard,
        interactive_time_budget: bool = False,
        expand_from_message_id: str | None = None,
        follow_up_to: FollowUpReference | None = None,
        project_ids: tuple[str, ...] | None = None,
        selection: ChatSelection | None = None,
        working_topic_id: str | None = None,
        guidance_revisions: dict[str, int] | None = None,
        disable_guidance: bool = False,
        project_selection_enabled: bool = False,
        unified_chat_enabled: bool = True,
    ) -> ChatMessageView:
        self.database.require_visible_session(session_id)
        self.database.get_session(session_id, message_limit=1)
        self._require_record_in_current_body("chat_session", session_id)
        if self.chat_study_options.isolated_study and not (
            unified_chat_enabled and self.single_chat_enabled and project_selection_enabled
        ):
            raise ValueError("associative evidence requires single Chat and selected sources")
        normalized = " ".join(question.split())
        if not normalized:
            raise ValueError("question must contain visible text")
        selected_evidence_lane_profile_id = (
            evidence_lane_profile_id or self.default_evidence_lane_profile_id
        )
        evidence_lane_profile_by_id(selected_evidence_lane_profile_id)
        predecessor: ChatMessageView | None = None
        predecessor_answer_digest: str | None = None
        predecessor_request_id: str | None = None
        if follow_up_to is not None and (
            expand_from_message_id is not None or self.chat_study_options.isolated_study
            or not unified_chat_enabled or not project_selection_enabled
        ):
            raise SelectionChangedError("follow_up_unavailable")
        if expand_from_message_id is not None:
            if self.chat_study_options.isolated_study or self.database.associative_evidence_messages(
                (expand_from_message_id,)
            ):
                raise ValueError("the evidence study requires a fresh question")
            predecessor = self.database.get_message(expand_from_message_id)
            if predecessor.session_id != session_id:
                raise ValueError("answer expansion predecessor belongs to another session")
            if (
                predecessor.job.state != JobState.completed
                or predecessor.job.chat_outcome
                not in {TerminalOutcomeKind.completed, TerminalOutcomeKind.partial_answer}
                or not predecessor.answer_text
                or predecessor.request_id is None
            ):
                raise ValueError("answer expansion requires a completed answer")
            detail_rank = {
                AnswerDetailPreference.brief: 0,
                AnswerDetailPreference.standard: 1,
                AnswerDetailPreference.expanded: 2,
            }
            predecessor_detail = (
                predecessor.effective_answer_detail or AnswerDetailPreference.standard
            )
            if detail_rank[answer_detail] < detail_rank[predecessor_detail]:
                raise ValueError("answer expansion cannot request less detail")
            if answer_detail == predecessor_detail and not predecessor.evidence_limitations:
                raise ValueError("same-detail expansion requires a recoverable evidence limitation")
            predecessor_answer_digest = text_digest(predecessor.answer_text)
            predecessor_request_id = predecessor.request_id
        scoped_key = f"{session_id}:{idempotency_key}"
        token = self.identity()
        timestamp = _timestamp(self.now())
        message_id = f"message:{token}"
        job = JobRecord(
            job_id=f"job:chat:{token}",
            kind=JobKind.chat,
            state=JobState.queued,
            created_at=timestamp,
            updated_at=timestamp,
            attempt_count=0,
            message_id=message_id,
            idempotency_key=scoped_key,
        )
        message = ChatMessageView(
            message_id=message_id,
            session_id=session_id,
            question=normalized,
            full_text_chat=self.full_text_chat,
            interactive_time_budget=interactive_time_budget,
            evidence_lane_profile_id=selected_evidence_lane_profile_id,
            requested_answer_detail=answer_detail,
            effective_answer_detail=answer_detail,
            follow_up_to=follow_up_to,
            expansion_predecessor_message_id=expand_from_message_id,
            expansion_predecessor_request_id=predecessor_request_id,
            expansion_predecessor_answer_digest=predecessor_answer_digest,
            job=job,
            created_at=timestamp,
        )

        def bind_admitted_sources(scope: ChatProjectScope) -> ChatSourceBinding:
            bound = bind_sources(
                message_id=message_id, scope=scope, selection=selection,
                working_topic_id=working_topic_id, bodies=self.knowledge_bodies,
                store=self.store, paused=self.active_topic_paused.is_set(),
            )
            if follow_up_to is not None:
                bound.verify_saved(self.knowledge_bodies, set(bound.scope.projects))
            if self.full_text_chat and not bound.working and len(bound.scope.projects) == 1:
                from super_rag.ragi.saved_project_search import saved_project_index_missing

                # The direct reader requires the configured index and refuses
                # a lexical fallback. Edited copies open their own generation.
                if saved_project_index_missing(
                    self.knowledge_bodies, bound.scope.projects[0],
                    self.saved_hybrid_profile or self.saved_search_profile,
                ):
                    raise SelectionChangedError("saved_text_not_ready")
            return bound

        return self.database.create_chat_submission(
            message,
            conversation_context=lambda admitted, pinned: self._conversation_context_for_submission(
                admitted, limit_factual_history_to_scope=unified_chat_enabled,
                strict_scope=pinned,
            ).binding,
            project_ids=project_ids,
            selection=selection,
            working_topic_id=working_topic_id,
            guidance_revisions=guidance_revisions,
            disable_guidance=disable_guidance,
            guidance_available=self.guidance_enabled,
            single_chat_enabled=self.single_chat_enabled and unified_chat_enabled and project_selection_enabled,
            bind_scope=bind_admitted_sources,
            project_selection_enabled=project_selection_enabled,
            requested_effort=effort,
            unified_chat_enabled=unified_chat_enabled,
            execution_policy=(
                (lambda admitted: self._chat_policy(admitted, effort=effort))
                if unified_chat_enabled else None
            ),
        )

    def enable_full_text_chat(self) -> None:
        """Bind the main server to the direct reader before admitting any questions."""
        if not self.single_chat_enabled or self.chat_study_options != ChatStudyOptions():
            raise ValueError("full-text Chat needs versioned selection and no experimental overrides")
        self.chat_study_options = ChatStudyOptions(answer_verification=True, direct_answer="primary")
        self.full_text_chat = True

    def _retrieval_profile_for_chat(self, message: ChatMessageView) -> LibraryRetrievalProfile | None:
        if message.project_scope is not None:
            return self.saved_hybrid_profile or self.saved_search_profile
        application = getattr(self.services, "application", None)
        profile = getattr(application, "retrieval_profile", None)
        return profile if isinstance(profile, LibraryRetrievalProfile) else None

    def _chat_policy(self, message: ChatMessageView, *, effort: ChatEffort) -> ChatExecutionPolicy:
        application = getattr(self.services, "application", None)
        profile = self._retrieval_profile_for_chat(message)
        lane = evidence_lane_profile_by_id(message.evidence_lane_profile_id)
        reader = None
        if self.full_text_chat:
            from super_rag.retrieval.associative_evidence.policy import reader_digest

            if not self.single_chat_enabled or self.chat_study_options.direct_answer != "primary":
                raise SelectionChangedError("direct_chat_policy_missing")
            if not message.project_scope or len(message.project_scope.projects) != 1:
                raise ValueError("Select one Topic for full-text reading.")
            if not lane.fresh_retrieval_enabled:
                raise ValueError("Full-text reading requires permission to read the selected documents.")
            if message.guidance_fingerprint and (
                not self.guidance_enabled or not message.guidance_binding_digest
                or message.guidance_skipped or len(message.guidance_applied) != 1
            ):
                raise SelectionChangedError("guidance_unavailable")
            reader = reader_digest(
                getattr(application, "semantic_pipeline_profile", None),
                getattr(application, "semantic_disclosure_authority", None), full_text_chat=True,
            )
        elif self.chat_study_options.isolated_study:
            from super_rag.ragi.associative_evidence import study_reader

            if not self.single_chat_enabled or message.project_scope is None or not lane.fresh_retrieval_enabled:
                raise ValueError("associative evidence requires fresh search within a selection")
            reader = study_reader(
                application, self.application_root, message,
                direct=self.chat_study_options.direct_answer != "off",
            )
        methods: list[str] = []
        if self.full_text_chat:
            methods.append("full_text")
            if profile and profile.learned_index_profile_id:
                methods.extend(("learned_dense", "bm25"))
        elif lane.fresh_retrieval_enabled:
            fusion = profile.learned_fusion_profile if profile else None
            if fusion is None:
                methods.append("bm25")
            else:
                methods.extend(weight.method.value for weight in fusion.method_weights)
        if not reader and not message.guidance_fingerprint and (
            message.project_scope is None or self.single_chat_enabled
        ):
            if lane.answer_memory_enabled:
                methods.append("answer_memory")
            if lane.graph_routing_enabled:
                methods.append("graph")
        minutes = load_chat_time_budgets(self.application_root).minutes_for(
            message.requested_answer_detail or AnswerDetailPreference.standard, effort,
        )
        if self.full_text_chat:
            enabled, skipped = False, None
            if minutes is None:
                minutes = FULL_TEXT_CHAT_MINUTES
        else:
            enabled, skipped = passage_search_choice(
                self.application_root, semantic=getattr(application, "semantic_pipeline_profile", None) is not None,
                fresh=lane.fresh_retrieval_enabled,
            )
        study = self.chat_study_options if (
            self.single_chat_enabled and message.project_scope is not None
            and getattr(application, "semantic_pipeline_profile", None) is not None
        ) else None
        return chat_execution_policy(
            study=study, evidence_reader_digest=reader, full_text_chat=self.full_text_chat,
            additional_scientific_review=additional_review_choice(self.application_root) if self.full_text_chat else None,
            passage_informed_search=enabled, passage_search_skipped=skipped,
            semantic_wall_seconds=minutes * 60 if minutes is not None else None,
            effort=effort,
            base_budget=getattr(application, "request_budget", self.saved_search_budget),
            retrieval_depth=RAGI_INTERACTIVE_RETRIEVAL_DEPTH,
            evidence_lane_profile_id=message.evidence_lane_profile_id,
            retrieval_profile_id=profile.profile_id if profile else None,
            retrieval_profile_digest=canonical_digest(profile.model_dump(mode="json")) if profile else None,
            configured_search_methods=tuple(methods),
        )

    def _reader_for_policy(self, application: Any, message: ChatMessageView, policy: ChatExecutionPolicy) -> str:
        if policy.full_text_chat:
            from super_rag.retrieval.associative_evidence.policy import reader_digest

            return reader_digest(
                application.semantic_pipeline_profile, application.semantic_disclosure_authority,
                full_text_chat=True,
            )
        from super_rag.ragi.associative_evidence import study_reader

        return study_reader(application, self.application_root, message, direct=policy.direct_answer != "off")

    def _bound_chat_policy(self, message: ChatMessageView) -> ChatExecutionPolicy | None:
        policy = self.database.chat_execution_policy(message.message_id)
        if self.full_text_chat != bool(policy and policy.full_text_chat):
            raise SelectionChangedError("direct_chat_policy_changed")
        if self.chat_study_options.direct_answer != "off" and (not policy or policy.direct_answer == "off"):
            raise SelectionChangedError("direct_chat_policy_missing")
        if policy is not None and policy.isolated_study:
            application = getattr(self.services, "application", None)
            if (
                self.chat_study_options.associative_mode != policy.associative_mode or not self.single_chat_enabled
                or message.project_scope is None
                or self.chat_study_options.answer_verification != policy.answer_verification
                or self.chat_study_options.evidence_context != policy.evidence_context
                or self.chat_study_options.scientific_synthesis != policy.scientific_synthesis
                or self.chat_study_options.direct_answer != policy.direct_answer
                or self.chat_study_options.direct_order != policy.direct_order
                or policy.evidence_policy_digest != self.chat_study_options.study_digest()
                or self._reader_for_policy(application, message, policy) != policy.evidence_reader_digest
            ):
                raise ValueError("the evidence reader or study policy changed")
        if policy is None or policy.retrieval_profile_digest is None:
            return policy
        profile = self._retrieval_profile_for_chat(message)
        if profile is None or canonical_digest(profile.model_dump(mode="json")) != policy.retrieval_profile_digest:
            raise ValueError("configured retrieval profile changed after this Chat request was admitted")
        return policy

    @contextmanager
    def saved_search_admission_barrier(self) -> Iterator[None]:
        """Keep newly queued saved-topic indexing outside a lifecycle operation."""

        lock = self._lane_locks[JobKind.saved_topic_search_index]
        if not lock.acquire(blocking=False):
            raise RuntimeError("active saved-topic preparation prevents lifecycle maintenance")
        try:
            yield
        finally:
            lock.release()

    def process_one(self, kind: JobKind) -> JobRecord | None:
        if kind == JobKind.saved_topic_search_index:
            # Do not wait for maintenance while holding a body read lease: the
            # switch needs exclusive access and must be able to stop workers.
            lock = self._lane_locks[kind]
            if not lock.acquire(blocking=False):
                return None
            try:
                with self.body_operation():
                    return self._process_one_unlocked(kind)
            finally:
                lock.release()
        continues_when_paused = kind in {JobKind.chat, JobKind.saved_topic_search_index}
        if self.active_topic_paused.is_set() and not continues_when_paused:
            return None
        with self.body_operation():
            paused = self.active_topic_paused.is_set()
            if paused and not continues_when_paused:
                return None
            with self._lane_locks[kind]:
                return self._process_one_unlocked(kind, saved_topic_only=paused and kind == JobKind.chat)

    def retry_job(self, job_id: str) -> JobRecord:
        with self.body_operation():
            return self._retry_job_in_body(job_id)

    def _retry_job_in_body(self, job_id: str) -> JobRecord:
        job = self.database.get_job(job_id)
        if job.kind != JobKind.saved_topic_search_index:
            self._require_record_in_current_body("job", job_id)
        if job.kind == JobKind.chat:
            assert job.message_id is not None
            message = self.database.get_message(job.message_id)
            if self.database.has_active_chat_message(
                message.session_id,
                exclude_message_id=message.message_id,
            ):
                raise StateConflictError("session already has an active chat message")
        return self.database.requeue_retryable_job(
            job_id,
            now=_timestamp(self.now()),
        )

    def pending_time_extension(self, job_id: str) -> TimeExtensionRequest | None:
        with self._cancellation_lock:
            token = self._chat_cancellations.get(job_id)
            pending = token.time_extension.pending() if token and token.time_extension else None
        if not pending:
            return None
        return TimeExtensionRequest(
            request_id=pending[0], minimum_minutes=pending[1], phase=pending[2],
            additional_calls=CALL_INCREMENT if pending[2] == "calls" else None,
        )

    def extend_chat_calls(self, job_id: str, request_id: str) -> bool:
        with self._cancellation_lock:
            token = self._chat_cancellations.get(job_id)
            return bool(token and token.time_extension and token.time_extension.grant_calls(request_id))

    def extend_chat_time(self, job_id: str, request_id: str, minutes: int) -> bool:
        with self._cancellation_lock:
            token = self._chat_cancellations.get(job_id)
            return bool(token and token.time_extension and token.time_extension.grant(request_id, minutes))

    def cancel_chat_job(self, job_id: str) -> JobRecord:
        """Request bounded cooperative cancellation for one chat job."""

        with self.body_operation():
            return self._cancel_chat_job_in_body(job_id)

    def _cancel_chat_job_in_body(self, job_id: str) -> JobRecord:
        self._require_record_in_current_body("job", job_id)

        job = self.database.get_job(job_id)
        if job.kind != JobKind.chat:
            raise StateConflictError("only chat jobs can be cancelled")
        if job.state in {JobState.completed, JobState.terminal_failure}:
            return job
        self.database.record_cancellation_requested(
            job_id,
            occurred_at=_timestamp(self.now()),
        )
        if job.state in {JobState.queued, JobState.retryable_failure}:
            cancelled = JobRecord.model_validate(
                job.model_copy(
                    update={
                        "state": JobState.terminal_failure,
                        "updated_at": _timestamp(self.now()),
                        "error_code": "cancelled",
                        "retryable": False,
                        "lease_owner": None,
                        "lease_expires_at": None,
                    }
                ).model_dump()
            )
            try:
                self.database.replace_job(
                    cancelled,
                    expected_state=job.state,
                    event_type="cancelled",
                    safe_message="The question was cancelled before execution.",
                )
            except StateConflictError:
                job = self.database.get_job(job_id)
            else:
                self._replace_message_job(cancelled)
                return cancelled
        with self._cancellation_lock:
            cancellation = self._chat_cancellations.get(job_id)
        if cancellation is not None:
            cancellation.cancel()
        return self.database.get_job(job_id)

    def cancel_ingestion_job(self, job_id: str) -> JobRecord:
        with self.body_operation():
            self._require_record_in_current_body("job", job_id)
            if self.database.get_job(job_id).kind != JobKind.ingestion:
                raise StateConflictError("only ingestion jobs can use this cancellation route")
            return self._cancel_preparation_job(job_id)

    def cancel_index_job(self, job_id: str) -> JobRecord:
        if self.database.get_job(job_id).kind == JobKind.ingestion:
            raise StateConflictError("use document cancellation for ingestion")
        return self._cancel_preparation_job(job_id)

    def _cancel_preparation_job(self, job_id: str) -> JobRecord:
        """Request bounded cooperative cancellation for one derived-artifact job."""

        job = self.database.get_job(job_id)
        if job.kind not in {
            JobKind.ingestion,
            JobKind.paragraph_lexical_index,
            JobKind.dense_index,
            JobKind.internal_reference_projection,
            JobKind.context_inventory,
            JobKind.saved_topic_search_index,
        }:
            raise StateConflictError("only derived-artifact jobs can use this cancellation route")
        if job.state in {JobState.completed, JobState.terminal_failure}:
            return job
        self.database.record_cancellation_requested(
            job_id,
            occurred_at=_timestamp(self.now()),
        )
        if job.state in {JobState.queued, JobState.retryable_failure}:
            cancelled = JobRecord.model_validate(
                job.model_copy(
                    update={
                        "state": JobState.terminal_failure,
                        "updated_at": _timestamp(self.now()),
                        "error_code": "cancelled",
                        "retryable": False,
                        "lease_owner": None,
                        "lease_expires_at": None,
                    }
                ).model_dump()
            )
            try:
                return self.database.replace_job(
                    cancelled,
                    expected_state=job.state,
                    event_type="cancelled",
                    safe_message="Document preparation was cancelled before execution.",
                )
            except StateConflictError:
                job = self.database.get_job(job_id)
        with self._cancellation_lock:
            cancellation = self._index_cancellations.get(job_id)
        if cancellation is not None:
            cancellation.set()
        return self.database.get_job(job_id)

    def cancel_active_chat_executions(self) -> int:
        """Cooperatively stop every chat call owned by this runtime process."""

        with self._cancellation_lock:
            tokens = tuple(self._chat_cancellations.values())
        for token in tokens:
            token.cancel()
        return len(tokens)

    def cancel_active_index_executions(self) -> int:
        """Cooperatively stop every derived-artifact job owned by this process."""

        with self._cancellation_lock:
            cancellations = tuple(self._index_cancellations.values())
        for cancellation in cancellations:
            cancellation.set()
        return len(cancellations)

    def garbage_collect_protected_artifacts(
        self,
        *,
        retention: timedelta = timedelta(hours=24),
    ) -> int:
        """Remove old orphan payloads without touching any durable live reference."""

        referenced: set[str] = set()
        for execution in self.invocation_ledger.all_question_executions():
            if execution.prepublication_artifact is not None:
                referenced.add(execution.prepublication_artifact.relative_path)
        for invocation in self.invocation_ledger.all_invocations():
            for reference in (
                invocation.prompt_artifact,
                invocation.output_receipt,
                invocation.typed_result,
            ):
                if reference is not None:
                    referenced.add(reference.relative_path)
            if invocation.output_receipt is not None:
                try:
                    receipt = SemanticProviderOutputReceipt.model_validate_json(
                        self.protected_artifacts.read(invocation.output_receipt)
                    )
                except (OSError, ValueError):
                    continue
                referenced.add(receipt.raw_output.relative_path)
        referenced.update(
            effect.payload.relative_path
            for effect in self.invocation_ledger.all_application_effects()
        )
        cutoff = (self.now() - retention).timestamp()
        return self.protected_artifacts.garbage_collect_unreferenced(
            referenced_relative_paths=frozenset(referenced),
            older_than_epoch=cutoff,
        )

    def _process_one_unlocked(self, kind: JobKind, *, saved_topic_only: bool = False) -> JobRecord | None:
        claimed_at = self.now()
        lease_duration = timedelta(
            minutes=30 if kind in {JobKind.chat, JobKind.ingestion} else 5
        )
        job = self.database.claim_next_job(
            kind,
            owner=f"{self.worker_identity}:{kind.value}",
            now=_timestamp(claimed_at),
            lease_expires_at=_timestamp(claimed_at + lease_duration),
            saved_topic_only=saved_topic_only,
        )
        if job is None:
            return None
        try:
            if kind != JobKind.saved_topic_search_index:
                self._require_record_in_current_body("job", job.job_id)
        except StateConflictError:
            rejected = JobRecord.model_validate(
                job.model_copy(
                    update={
                        "state": JobState.terminal_failure,
                        "updated_at": _timestamp(self.now()),
                        "lease_owner": None,
                        "lease_expires_at": None,
                        "error_code": "knowledge_body_binding_mismatch",
                        "retryable": False,
                    }
                ).model_dump()
            )
            self.database.replace_job(
                rejected,
                expected_state=JobState.leased,
                event_type="knowledge_body_binding_mismatch",
            )
            if kind == JobKind.chat:
                self._replace_message_job(rejected)
            return rejected
        cancellation: CancellationToken | None = None
        index_cancellation: ThreadEvent | None = None
        if kind == JobKind.chat:
            cancellation = CancellationToken()
            with self._cancellation_lock:
                self._chat_cancellations[job.job_id] = cancellation
            if self.database.has_job_event(job.job_id, "cancellation_requested"):
                cancellation.cancel()
        elif kind in {
            JobKind.ingestion,
            JobKind.paragraph_lexical_index,
            JobKind.dense_index,
            JobKind.internal_reference_projection,
            JobKind.context_inventory,
            JobKind.saved_topic_search_index,
        }:
            index_cancellation = ThreadEvent()
            with self._cancellation_lock:
                self._index_cancellations[job.job_id] = index_cancellation
            if self.database.has_job_event(job.job_id, "cancellation_requested"):
                index_cancellation.set()
        running = JobRecord.model_validate(
            job.model_copy(
                update={"state": JobState.running, "updated_at": _timestamp(self.now())}
            ).model_dump()
        )
        self.database.replace_job(running, expected_state=JobState.leased, event_type="running")
        if kind == JobKind.chat:
            self._replace_message_job(running)
        try:
            if kind == JobKind.ingestion:
                assert index_cancellation is not None
                if index_cancellation.is_set():
                    return self._complete_cancelled_index(running)
                return self._process_ingestion(running, cancellation=index_cancellation)
            if kind in {
                JobKind.ingestion,
                JobKind.paragraph_lexical_index,
                JobKind.dense_index,
                JobKind.internal_reference_projection,
                JobKind.context_inventory,
                JobKind.saved_topic_search_index,
            }:
                assert index_cancellation is not None
                if index_cancellation.is_set():
                    return self._complete_cancelled_index(running)
                return self._process_index_job(running, cancellation=index_cancellation)
            assert cancellation is not None
            if cancellation.cancelled:
                return self._complete_cancelled_chat(running)
            return self._process_chat(running, cancellation=cancellation)
        except ReconstructionWorkerCancelledError:
            return self._complete_cancelled_index(running)
        except Exception as exc:
            if kind == JobKind.saved_topic_search_index and index_cancellation is not None:
                if index_cancellation.is_set():
                    return self._complete_cancelled_index(running)
            LOGGER.exception(
                "RAGI %s job %s failed during worker execution",
                kind.value,
                running.job_id,
            )
            indeterminate = isinstance(
                exc,
                DurableExternalExecutionIndeterminateError,
            )
            if indeterminate and kind == JobKind.chat:
                return self.complete_indeterminate_chat(
                    running,
                    event_type="external_execution_indeterminate",
                )
            if kind == JobKind.chat and cancellation is not None and cancellation.cancelled and not cancellation.deadline_expired:
                return self._complete_cancelled_chat(running)
            retryable_failure = running.attempt_count < 3 and isinstance(
                exc, (OSError, RuntimeError, sqlite3.OperationalError)
            )
            error_code = (
                "reconstruction_environment_unavailable"
                if kind == JobKind.ingestion
                and isinstance(exc, ReconstructionEnvironmentUnavailableError)
                else "worker_execution_failed"
            )
            failure_details = reasoning_failure(exc) if kind == JobKind.chat else None
            safe_message = "The local worker could not complete this job."
            if isinstance(exc, SelectionChangedError) and kind == JobKind.chat:
                return self._reject_changed_sources(running)
            if failure_details is not None:
                error_code, safe_message = failure_details
                # These failures will not improve by replaying the unchanged job.
                # Schema repair has already run inside the semantic runtime.
                retryable_failure = False
            failed = JobRecord.model_validate(
                running.model_copy(
                    update={
                        "state": (
                            JobState.retryable_failure
                            if retryable_failure
                            else JobState.terminal_failure
                        ),
                        "updated_at": _timestamp(self.now()),
                        "lease_owner": None,
                        "lease_expires_at": None,
                        "error_code": error_code,
                        "retryable": retryable_failure,
                    }
                ).model_dump()
            )
            self.database.replace_job(
                failed,
                expected_state=JobState.running,
                event_type=("retryable_failure" if retryable_failure else "terminal_failure"),
                safe_message=safe_message,
                terminal_progress=self._failed_index_progress(
                    running,
                    updated_at=failed.updated_at,
                ),
            )
            if kind == JobKind.chat:
                self._replace_message_job(failed, user_message=safe_message)
            return failed
        finally:
            if kind == JobKind.chat:
                with self._cancellation_lock:
                    self._chat_cancellations.pop(job.job_id, None)
            elif kind in {
                JobKind.ingestion,
                JobKind.paragraph_lexical_index,
                JobKind.dense_index,
                JobKind.internal_reference_projection,
                JobKind.context_inventory,
                JobKind.saved_topic_search_index,
            }:
                with self._cancellation_lock:
                    self._index_cancellations.pop(job.job_id, None)

    def _process_ingestion(self, running: JobRecord, *, cancellation: ThreadEvent) -> JobRecord:
        assert running.upload_id is not None
        upload = self.database.get_upload(running.upload_id)
        if upload.admitted_relative_path is None:
            raise RuntimeError("ingestion job does not name an admitted upload")
        source = (self.application_root / upload.admitted_relative_path).resolve(strict=True)
        if source.parent != self.store.inbox.resolve() or source.is_symlink():
            raise ValueError("ingestion job source escaped the raw inbox")
        revision = 0

        def persist_progress(snapshot: JobProgressSnapshot) -> None:
            self.database.record_job_progress(snapshot)

        supports_progress = (
            "progress" in inspect.signature(self.services.ingest_document).parameters
        )
        relay: LatestValueProgressRelay[JobProgressSnapshot] | None = (
            LatestValueProgressRelay(
                persist_progress,
                thread_name=f"ragi-ingestion-progress-{running.job_id[-24:]}",
            )
            if supports_progress
            else None
        )

        def report_progress(update: DocumentPreparationUpdate) -> None:
            nonlocal revision
            revision += 1
            stage = PreparationProgressStage(update.stage.value)
            unit = PreparationProgressUnit(update.unit.value)
            assert relay is not None
            relay.publish(
                JobProgressSnapshot(
                    job_id=running.job_id,
                    job_kind=running.kind,
                    attempt_number=running.attempt_count,
                    stage=stage,
                    status=PreparationProgressStatus.running,
                    completed_units=update.completed_units,
                    total_units=update.total_units,
                    unit=unit,
                    percent=(
                        preparation_progress_percent(
                            stage=stage,
                            completed_units=update.completed_units,
                            total_units=update.total_units,
                        )
                        if update.total_units is not None
                        else None
                    ),
                    revision=revision,
                    updated_at=_timestamp(self.now()),
                )
            )

        if supports_progress:
            report_progress(
                DocumentPreparationUpdate(
                    run_id=_run_id(running),
                    stage=DocumentPreparationStage.checking_document,
                    completed_units=0,
                    unit=DocumentPreparationUnit.steps,
                )
            )
        ingestion_arguments: dict[str, object] = {
            "run_id": _run_id(running),
            "original_name": upload.original_name,
        }
        if upload.declared_language is not None:
            ingestion_arguments["declared_language"] = upload.declared_language
        if supports_progress:
            ingestion_arguments["progress"] = report_progress
        parameters = inspect.signature(self.services.ingest_document).parameters
        if upload.preparation is not None:
            if "preparation" in parameters:
                ingestion_arguments["preparation"] = upload.preparation
            elif upload.preparation.extractor == "marker":
                raise ValueError("ingestion service does not support selected Marker preparation")
        if "cancel_requested" in parameters:
            ingestion_arguments["cancel_requested"] = cancellation.is_set
        if cancellation.is_set():
            raise ReconstructionWorkerCancelledError("Document preparation cancelled")
        try:
            report = self.services.ingest_document(source, **ingestion_arguments)  # type: ignore[arg-type]
        finally:
            if relay is not None:
                try:
                    relay.close(timeout=5.0)
                except TimeoutError:
                    LOGGER.warning("progress recorder did not close before ingestion finalization")
        if len(report.receipts) != 1:
            raise RuntimeError("one-document service returned an ambiguous receipt set")
        receipt = report.receipts[0]
        self._retry_database_contention(
            lambda: self.database.bind_related_operational_record(
                source_kind="job",
                source_id=running.job_id,
                target_kind="ingestion_receipt",
                target_id=receipt.receipt_id,
                bound_at=receipt.processed_at,
            ),
            label="bind ingestion receipt",
        )
        completed = JobRecord.model_validate(
            running.model_copy(
                update={
                    "state": JobState.completed,
                    "updated_at": _timestamp(self.now()),
                    "lease_owner": None,
                    "lease_expires_at": None,
                    "ingestion_outcome": IngestionOutcome(receipt.status.value),
                    "result_id": receipt.receipt_id,
                }
            ).model_dump()
        )
        persisted = self._retry_database_contention(
            lambda: self.database.replace_job(
                completed,
                expected_state=JobState.running,
                event_type="completed",
                terminal_progress=self._completed_ingestion_progress(
                    running,
                    updated_at=completed.updated_at,
                ),
            ),
            label="complete ingestion job",
        )
        if self.learned_preparation is not None and report.active_generation_id is not None:
            try:
                self.learned_preparation(report.active_generation_id)
            except Exception:
                # The corpus is already durably admitted. A preparation failure must not
                # relabel that successful ingestion or crash its worker lane; startup
                # reconciliation and the recovery controls can request the same
                # generation-pinned work again.
                LOGGER.exception("automatic learned retrieval preparation could not be scheduled")
        return persisted

    def _retry_database_contention(
        self,
        operation: Callable[[], Any],
        *,
        label: str,
    ) -> Any:
        """Retry an idempotent final SQLite write after transient contention."""

        for attempt in range(1, _MAXIMUM_DATABASE_CONTENTION_ATTEMPTS + 1):
            try:
                return operation()
            except sqlite3.OperationalError as exc:
                if (
                    not is_transient_database_contention(exc)
                    or attempt == _MAXIMUM_DATABASE_CONTENTION_ATTEMPTS
                ):
                    raise
                LOGGER.warning(
                    "%s encountered transient SQLite contention; retrying (%s/%s)",
                    label,
                    attempt,
                    _MAXIMUM_DATABASE_CONTENTION_ATTEMPTS - 1,
                )
        raise AssertionError("database contention retry loop did not return")

    def _completed_ingestion_progress(
        self,
        running: JobRecord,
        *,
        updated_at: str,
    ) -> JobProgressSnapshot:
        prior = self.database.get_job_progress(running.job_id)
        return JobProgressSnapshot(
            job_id=running.job_id,
            job_kind=running.kind,
            attempt_number=running.attempt_count,
            stage=PreparationProgressStage.finalizing_ingestion,
            status=PreparationProgressStatus.completed,
            completed_units=1,
            total_units=1,
            unit=PreparationProgressUnit.steps,
            percent=100,
            revision=(prior.revision + 1 if prior else 1),
            updated_at=updated_at,
        )

    def _process_index_job(
        self,
        running: JobRecord,
        *,
        cancellation: ThreadEvent,
    ) -> JobRecord:
        handler = self.index_job_handlers.get(running.kind)
        if handler is None:
            raise RuntimeError(f"{running.kind.value} handler is unavailable")
        revision = 0
        revision_lock = Lock()

        def report(update: PreparationProgressUpdate) -> None:
            nonlocal revision
            with revision_lock:
                revision += 1
                current_revision = revision
            percent = (
                preparation_progress_percent(
                    update.stage,
                    completed_units=update.completed_units,
                    total_units=update.total_units,
                )
                if update.total_units is not None
                else None
            )
            relay.publish(
                JobProgressSnapshot(
                    job_id=running.job_id,
                    job_kind=running.kind,
                    attempt_number=running.attempt_count,
                    stage=update.stage,
                    status=update.status,
                    completed_units=update.completed_units,
                    total_units=update.total_units,
                    unit=update.unit,
                    percent=percent,
                    safe_message=update.safe_message,
                    revision=current_revision,
                    updated_at=_timestamp(self.now()),
                )
            )

        def persist_progress(snapshot: JobProgressSnapshot) -> None:
            self.database.record_job_progress(snapshot)

        relay: LatestValueProgressRelay[JobProgressSnapshot] = LatestValueProgressRelay(
            persist_progress,
            thread_name=f"ragi-progress-{running.job_id[-32:]}",
        )
        try:
            if _handler_accepts_progress(handler):
                result = handler(running, cancellation, report)
            else:
                result = handler(running, cancellation)
        finally:
            try:
                relay.close(timeout=5.0)
            except TimeoutError:
                LOGGER.warning("progress recorder did not close before index finalization")
        if cancellation.is_set():
            return self._complete_cancelled_index(running)
        # Identical index contents may be published by several working copies.
        # Bind this publication, while retaining the canonical result identity.
        publication_id = "retrieval-artifact-publication:" + canonical_digest({
            "job_id": running.job_id,
            "result_id": result.result_id,
        }).removeprefix("sha256:")
        self.database.bind_related_operational_record(
            source_kind="job",
            source_id=running.job_id,
            target_kind="retrieval_artifact",
            target_id=publication_id,
            bound_at=_timestamp(self.now()),
        )
        completed = JobRecord.model_validate(
            running.model_copy(
                update={
                    "state": JobState.completed,
                    "updated_at": _timestamp(self.now()),
                    "lease_owner": None,
                    "lease_expires_at": None,
                    "indexing_outcome": result.outcome,
                    "result_id": result.result_id,
                }
            ).model_dump()
        )
        return self.database.replace_job(
            completed,
            expected_state=JobState.running,
            event_type="completed",
            safe_message="The learned retrieval artifact is ready.",
            terminal_progress=self._completed_index_progress(
                running,
                updated_at=completed.updated_at,
            ),
        )

    def _completed_index_progress(
        self,
        running: JobRecord,
        *,
        updated_at: str,
    ) -> JobProgressSnapshot | None:
        stage = _final_index_stage(running.kind)
        if stage is None:
            return None
        prior = self.database.get_job_progress(running.job_id)
        return JobProgressSnapshot(
            job_id=running.job_id,
            job_kind=running.kind,
            attempt_number=running.attempt_count,
            stage=stage,
            status=PreparationProgressStatus.completed,
            completed_units=1,
            total_units=1,
            unit=PreparationProgressUnit.steps,
            percent=100,
            revision=(prior.revision + 1 if prior else 1),
            updated_at=updated_at,
        )

    def _failed_index_progress(
        self,
        running: JobRecord,
        *,
        updated_at: str,
    ) -> JobProgressSnapshot | None:
        if running.kind not in {
            JobKind.ingestion,
            JobKind.paragraph_lexical_index,
            JobKind.dense_index,
            JobKind.internal_reference_projection,
        }:
            return None
        prior = self.database.get_job_progress(running.job_id)
        stage = (
            prior.stage
            if prior
            else (
                PreparationProgressStage.checking_document
                if running.kind == JobKind.ingestion
                else _initial_index_stage(running.kind)
            )
        )
        assert stage is not None
        return JobProgressSnapshot(
            job_id=running.job_id,
            job_kind=running.kind,
            attempt_number=running.attempt_count,
            stage=stage,
            status=PreparationProgressStatus.failed,
            completed_units=prior.completed_units if prior else 0,
            total_units=prior.total_units if prior else None,
            unit=prior.unit if prior else PreparationProgressUnit.steps,
            percent=prior.percent if prior else None,
            revision=(prior.revision + 1 if prior else 1),
            updated_at=updated_at,
        )

    def _complete_cancelled_index(self, running: JobRecord) -> JobRecord:
        cancelled = JobRecord.model_validate(
            running.model_copy(
                update={
                    "state": JobState.terminal_failure,
                    "updated_at": _timestamp(self.now()),
                    "lease_owner": None,
                    "lease_expires_at": None,
                    "error_code": "cancelled",
                    "retryable": False,
                }
            ).model_dump()
        )
        return self.database.replace_job(
            cancelled,
            expected_state=JobState.running,
            event_type="cancelled",
            safe_message=("Document preparation was cancelled." if running.kind == JobKind.ingestion else "The learned index job was cancelled."),
            terminal_progress=self._failed_index_progress(
                running,
                updated_at=cancelled.updated_at,
            ),
        )

    def complete_cancelled_chat_after_restart(self, active: JobRecord) -> JobRecord:
        """Close a durably cancelled chat whose original worker no longer exists."""

        if active.kind != JobKind.chat or active.state not in {
            JobState.leased,
            JobState.running,
            JobState.retryable_failure,
        }:
            raise ValueError("restart cancellation requires an active chat job")
        if not self.database.has_job_event(active.job_id, "cancellation_requested"):
            raise StateConflictError("chat cancellation was not durably requested")
        return self._complete_cancelled_chat(
            active,
            event_type="recovered_cancelled",
            safe_message="The question was cancelled during restart recovery.",
        )

    def _complete_cancelled_chat(
        self,
        running: JobRecord,
        *,
        event_type: str = "cancelled",
        safe_message: str = "The question was cancelled before provider execution.",
    ) -> JobRecord:
        cancelled = JobRecord.model_validate(
            running.model_copy(
                update={
                    "state": JobState.completed,
                    "updated_at": _timestamp(self.now()),
                    "lease_owner": None,
                    "lease_expires_at": None,
                    "chat_outcome": TerminalOutcomeKind.cancelled,
                    "result_id": _run_id(running),
                }
            ).model_dump()
        )
        assert cancelled.message_id is not None
        message = self.database.get_message(cancelled.message_id)
        finished_message = ChatMessageView.model_validate(
            message.model_copy(
                update={
                    "job": cancelled,
                    "user_message": "The question was cancelled before processing completed.",
                }
            ).model_dump()
        )
        self.database.finalize_chat(
            cancelled, finished_message, expected_state=running.state, event_type=event_type,
            terminal_progress=None, reject_if_cancellation_requested=False, safe_message=safe_message,
        )
        self.complete_durable_chat_publication(cancelled)
        return cancelled

    def _process_chat(
        self,
        running: JobRecord,
        *,
        cancellation: CancellationToken,
    ) -> JobRecord:
        assert running.message_id is not None
        message = self.database.get_message(running.message_id)

        if message.interactive_time_budget:
            def report_time_decision(phase: TimeExtensionPhase, amount: int | None) -> None:
                activity = "search" if phase == "search" else "reasoning"
                if phase == "calls":
                    if amount is None:
                        status = QuestionProgressStatus.started
                        text = "Waiting for your decision on further model calls."
                    elif amount:
                        status = QuestionProgressStatus.completed
                        text = f"You allowed up to {amount} more model calls for this answer."
                    else:
                        status = QuestionProgressStatus.cancelled
                        text = "Question stopped while waiting for permission to continue."
                elif amount is None:
                    status = QuestionProgressStatus.started
                    text = f"Waiting for your decision on additional {activity} time."
                elif amount:
                    status = QuestionProgressStatus.completed
                    minutes = amount // 60
                    unit = "minute" if minutes == 1 else "minutes"
                    text = f"You granted {minutes} more {unit} of {activity} time."
                else:
                    status = QuestionProgressStatus.cancelled
                    text = "Question stopped while waiting for additional time."

                def record_progress(update: QuestionProgressUpdate) -> None:
                    self.database.record_chat_progress(running.job_id, update, occurred_at=_timestamp(self.now()))

                report_question_progress(
                    record_progress,
                    stage=QuestionProgressStage.waiting_for_time_extension,
                    status=status, safe_message=text,
                )

            cancellation.time_extension = QuestionTimeExtension(cancellation.event, report=report_time_decision)

        def execute() -> JobRecord:
            if message.guidance_binding_digest or message.guidance_fingerprint:
                self._check_guidance(message)
            binding = self.database.chat_source_binding(message.message_id)
            if binding is not None:
                if message.project_scope is not None and message.project_scope != binding.scope:
                    raise SelectionChangedError("chat_source_binding_changed")
                if binding.working is not None:
                    binding.working.verify(
                        self.knowledge_bodies, self.store, paused=self.active_topic_paused.is_set()
                    )
            if message.project_scope is not None:
                return self._process_saved_project_chat(running, message, cancellation=cancellation)
            return self._process_chat_body(running, cancellation=cancellation)

        if self.qa_trace_root is None or message.guidance_fingerprint:
            return execute()

        from super_rag.answer_trace import AnswerTrace, bind_trace, unbind_trace, use_trace

        trace = AnswerTrace.create(
            self.qa_trace_root,
            message.question,
            timestamp=self.now(),
        )
        run_id = _run_id(running)
        bind_trace(run_id, trace)
        try:
            with use_trace(trace):
                trace.record("execution_log", "Chat job started", f"Run ID: {run_id}")
                completed = execute()
                published = self.database.get_message(running.message_id)
                trace.record(
                    "conversation_resolution",
                    "Published conversation route",
                    (
                        f"Resolved question: {published.resolved_question or published.question}\n"
                        f"Reuse route: {published.conversation_reuse_route or 'none'}"
                    ),
                )
                if not trace.has_record("final_request"):
                    trace.record(
                        "final_request",
                        "Final answer model request",
                        "No separate final-answer model request was dispatched by this chat route. "
                        "Any answer-draft requests are recorded in "
                        "11_draft_model_requests.txt.",
                    )
                trace.record(
                    "final_answer",
                    "Chat answer after publication",
                    published.answer_text or published.user_message or "No answer text was published.",
                )
                trace.finish(
                    "cancelled"
                    if completed.chat_outcome == TerminalOutcomeKind.cancelled
                    else "completed" if completed.chat_outcome in {
                        TerminalOutcomeKind.completed, TerminalOutcomeKind.partial_answer,
                        TerminalOutcomeKind.clarification_required,
                    } else "failed"
                )
                return completed
        except BaseException as exc:
            trace.record(
                "execution_log",
                "Chat job stopped before publication",
                f"{type(exc).__name__}: {exc}",
            )
            trace.finish("cancelled" if cancellation.cancelled else "failed")
            raise
        finally:
            unbind_trace(run_id)
            trace.close()

    def _check_guidance(self, message: ChatMessageView) -> None:
        try:
            items = self.database.guidance_for(message)
            if items:
                binding = self.database.chat_source_binding(message.message_id)
                if (not self.guidance_enabled or not binding or not binding.single_chat
                        or not message.project_scope or message.project_scope != binding.scope
                        or (message.guidance_working_topic and not binding.working)):
                    raise ValueError("guidance_unavailable")
        except (KeyError, ValueError) as exc:
            raise SelectionChangedError("guidance_unavailable") from exc

    def _process_saved_project_chat(
        self,
        running: JobRecord,
        message: ChatMessageView,
        *,
        cancellation: CancellationToken,
    ) -> JobRecord:
        from super_rag.answer_trace import active_trace
        from super_rag.ragi.saved_project_search import answer_saved_projects, saved_chat_generation

        started = monotonic()
        assert message.project_scope is not None
        binding = self.database.chat_source_binding(message.message_id)
        from super_rag.ragi.guided_question import GuidedQuestion

        revisions = self.database.guidance_for(message)
        if recovered := self.recover_saved_chat_publication(running):
            return recovered
        execution_policy = self._bound_chat_policy(message)
        guidance = None
        full_text_guidance = None
        if revisions:
            if execution_policy and execution_policy.full_text_chat:
                from super_rag.retrieval.direct_scientific_answers.science import Guidance

                if len(revisions) != 1 or not message.guidance_fingerprint:
                    raise SelectionChangedError("guidance_scope_changed")
                item = revisions[0]
                full_text_guidance = Guidance(
                    item.body_id, item.revision, message.guidance_fingerprint,
                    tuple(sorted(item.sections.items())),
                )
            else:
                guidance = GuidedQuestion(revisions, message.project_scope)
        scope = binding.execution_scope if binding else message.project_scope
        generation = saved_chat_generation(scope)
        resolver = self._chat_conversation_resolver()
        context = self._conversation_context_for_message(message)
        if binding and binding.single_chat and context.requires_resolution:
            binding.verify_saved(self.knowledge_bodies, set(binding.scope.projects))
        isolated = bool(execution_policy and execution_policy.isolated_study)

        def current_selection() -> None:
            if binding is None or not binding.single_chat or binding != self.database.chat_source_binding(message.message_id):
                raise SelectionChangedError("associative_evidence_scope_changed")
            self._check_guidance(message)
            try:
                if self._bound_chat_policy(message) != execution_policy:
                    raise SelectionChangedError("associative_evidence_policy_changed")
            except ValueError as exc:
                raise SelectionChangedError("associative_evidence_policy_changed") from exc
            binding.verify_saved(self.knowledge_bodies, set(binding.scope.projects))
            if binding.working:
                binding.working.verify(self.knowledge_bodies, self.store, paused=self.active_topic_paused.is_set())

        if isolated:
            if context.requires_resolution:
                raise SelectionChangedError("associative_evidence_requires_fresh_session")
            current_selection()
        identity_getter = getattr(self.services, "durable_semantic_identity", None)
        identity = identity_getter() if identity_getter is not None else None
        attempt_runner = None
        if identity is not None:
            attempt_runner, _ = self._prepare_durable_question_execution(
                running=running, message=message, generation=generation,
                context_digest=context.context_digest if resolver is not None else None,
                durable_identity=identity, execution_policy=execution_policy,
            )
        resolution = self._resolve_chat_context(
            running=running, message=message, context=context, resolver=resolver,
            cancellation=cancellation, attempt_runner=attempt_runner,
        )

        def progress(update: QuestionProgressUpdate) -> None:
            self.database.record_chat_progress(running.job_id, update, occurred_at=_timestamp(self.now()))

        answer = answer_saved_projects(
            self.knowledge_bodies,
            scope,
            working=binding.working if binding else None,
            graph_check=current_selection if isolated else None,
            guidance=guidance,
            full_text_guidance=full_text_guidance,
            single_chat=bool(binding and binding.single_chat),
            history_db=self.database,
            question=resolution.resolved_question if resolution else message.question,
            request_id=_run_id(running),
            durable_attempt_runner=attempt_runner,
            clarification_question=(
                resolution.clarification_question if resolution
                and resolution.relationship == ConversationRelationship.clarify else None
            ),
            profile=self.saved_hybrid_profile or self.saved_search_profile,
            embedding_provider=self.saved_embedding_provider,
            fallback_profile=self.saved_search_profile if self.saved_hybrid_profile is not None else None,
            top_k=execution_policy.retrieval_depth if execution_policy else RAGI_INTERACTIVE_RETRIEVAL_DEPTH,
            budget=execution_policy.budget if execution_policy else self.saved_search_budget,
            execution_policy=execution_policy,
            evidence_lane_profile_id=message.evidence_lane_profile_id,
            cancellation=cancellation,
            progress=progress,
            application=getattr(self.services, "application", None),
            answer_detail=message.requested_answer_detail or AnswerDetailPreference.standard,
        )
        outcome, citations, searches = answer.outcome, answer.citations, answer.searches
        passage_record = passage_review.receipt(
            execution_policy, answer.passage_diagnostics, outcome.evidence_ids,
            preserved=bool(answer.memory_result and answer.memory_result.exact_memory_shortcut_used),
            answer_released=bool(outcome.answer_text),
        )
        if passage_record and (trace := active_trace()) is not None:
            trace.record("retrieval_queries", "Passage-informed search", json.dumps(passage_record))
        if searches and scope != message.project_scope:
            by_id = {item.project_id: item for item in searches}
            searches = tuple(by_id[item.project_id] for item in message.project_scope.projects)
        if (
            (cancellation.cancelled and not cancellation.deadline_expired)
            or outcome.kind == TerminalOutcomeKind.cancelled
        ):
            return self._complete_cancelled_chat(running)
        titles = {project.project_id: project.title for project in message.project_scope.projects}
        gaps = tuple(
            f"{titles[search.project_id]}: {search.outcome.value.replace('_', ' ')}."
            for search in searches
            if search.outcome in {
                ProjectSearchOutcome.unavailable, ProjectSearchOutcome.budget_exhausted
            }
        )
        gaps += answer.search_limitations
        terminal_kind = outcome.kind
        if terminal_kind == TerminalOutcomeKind.completed and gaps:
            terminal_kind = TerminalOutcomeKind.partial_answer
        user_message = outcome.user_message
        if gaps:
            user_message = " ".join(filter(None, (user_message, *gaps)))
        if isolated and not outcome.answer_text:
            from dataclasses import replace as replace_answer

            from super_rag.retrieval.associative_evidence.policy import withheld_notice

            # Only the host status and separately identified inspection passages may be shown.
            # A reviewer may quote an unsupported draft in notes or reasons.
            user_message = withheld_notice(terminal_kind, full_text_chat=bool(execution_policy and execution_policy.full_text_chat))
            gaps = ()
            answer = replace_answer(
                answer, evidence_limitations=(), processing_notes=(), answer_shortfalls=(),
                citation_bindings=(), release_checkpoint_digest=None, checkpoint_recovery_decision=None,
            )
        completed = JobRecord.model_validate(running.model_copy(update={
            "state": JobState.completed,
            "updated_at": _timestamp(self.now()),
            "lease_owner": None,
            "lease_expires_at": None,
            "chat_outcome": terminal_kind,
            "result_id": outcome.request_id,
        }).model_dump())
        if isolated:
            from super_rag.ragi.associative_evidence import search_notes

            passage_notes = search_notes(passage_record, bool(outcome.answer_text))
        else:
            passage_notes = passage_review.processing_notes(passage_record)
        history = answer.memory_result
        pending = answer.memory_publication if terminal_kind == TerminalOutcomeKind.completed else None
        plan = answer.plan
        if isolated and answer.restore_display:
            try:
                presentation = self._answer_presentation(answer.citation_bindings, citations)
            except ValueError:
                presentation = None
            presentation = answer.restore_display(presentation)
        else:
            presentation = self._answer_presentation(answer.citation_bindings, citations)
        finished = ChatMessageView.model_validate(message.model_copy(update={
            "job": completed,
            "request_id": outcome.request_id,
            "guidance_notes": guidance.notes(
                released=terminal_kind == TerminalOutcomeKind.completed and bool(outcome.answer_text and citations)
            ) if guidance and not isolated else answer.guidance_notes,
            "answer_text": outcome.answer_text,
            **_answer_counts(outcome.answer_text, len(citations)),
            "answer_presentation": presentation,
            "resolved_question": resolution.resolved_question if resolution else None,
            "conversation_relationship": resolution.relationship.value if resolution else None,
            "conversation_resolution_digest": resolution.resolution_digest if resolution else None,
            "conversation_referenced_message_count": len(resolution.referenced_message_ids) if resolution else 0,
            "effective_answer_detail": (plan.effective_answer_detail or message.effective_answer_detail)
            if plan else message.effective_answer_detail,
            "answer_detail_policy_id": plan.answer_detail_policy_id if plan else None,
            "answer_detail_resolution_reason": plan.answer_detail_resolution_reason if plan and not isolated else None,
            "adaptive_context_modes": plan.adaptive_context_modes if plan else (),
            "candidate_lanes_ran": history.candidate_lanes_ran if history else (
                ("fresh_retrieval",) if any(item.search_count for item in searches) else ()
            ),
            "wiki_lane_used": bool(history and history.wiki_lane_used),
            "wiki_contribution": history.wiki_contribution if history else None,
            "full_corpus_search_avoided": bool(history and history.full_corpus_search_avoided),
            "exact_memory_shortcut_used": bool(history and history.exact_memory_shortcut_used),
            "exact_memory_audit": history.exact_memory_audit if history else None,
            "answer_semantics_compatibility": history.answer_semantics_compatibility if history else None,
            "routing_safety_scope": history.routing_safety_scope if history else None,
            "corpus_generation_id": generation.generation_id if binding and binding.single_chat else None,
            "wiki_revision_id": (
                history.selected_revision.revision_id
                if history and history.selected_revision and outcome.answer_text else None
            ),
            "wiki_admission_status": "pending" if pending else (
                "already_in_wiki" if history and history.exact_memory_shortcut_used and outcome.answer_text else None
            ),
            "graph_publication_status": "pending" if pending and pending.graph_enabled else None,
            "corrective_retrieval_count": min(3, answer.corrective_searches),
            "evidence_ids": tuple(outcome.evidence_ids),
            "citations": citations,
            "user_message": user_message,
            "limitations": tuple(dict.fromkeys((*gaps, *answer.evidence_limitations))),
            "evidence_limitations": answer.evidence_limitations,
            "processing_notes": (answer.processing_notes + passage_notes)[:500],
            "answer_shortfalls": answer.answer_shortfalls,
            "release_checkpoint_digest": answer.release_checkpoint_digest,
            "checkpoint_recovery_decision": answer.checkpoint_recovery_decision,
            "final_review_action": answer.final_review_action,
            "project_searches": searches,
        }).model_dump())
        checkpoint = None
        prior_work = answer.continuation
        if prior_work or answer.rejection_reasons:
            finished = finished.model_copy(update={
                "partial_continuation_route": "continued" if prior_work else "fresh",
                "partial_continuation_predecessor_message_id": prior_work.predecessor_message_id if prior_work else None,
                "partial_continuation_predecessor_checkpoint_id": prior_work.checkpoint_id if prior_work else None,
                "partial_continuation_reused_evidence_count": len(answer.resumed_ids),
                "partial_continuation_rejection_reasons": answer.rejection_reasons,
            })
        if (terminal_kind == TerminalOutcomeKind.partial_answer and answer.identity and plan
                and history and history.answer_memory_mutation_allowed):
            checkpoint = checkpoint_for(finished, answer.identity, plan, prior_work)
            if checkpoint:
                finished = finished.model_copy(update={"partial_continuation_checkpoint_id":checkpoint.checkpoint_id})
        claims = answer.reviewed_claims
        if history and history.selected_revision and outcome.answer_text:
            original = self.database.chat_memory_origins(generation.generation_id).get(history.selected_revision.revision_id)
            if original is None:
                raise SelectionChangedError("withdrawn_history")
            prior = self.database.get_reviewed_answer_claims(original.message_id)
            if prior:
                claims = prior.model_copy(update={"request_id": outcome.request_id})
                claims.validate_message_binding(finished)
        observation = None
        if binding and binding.single_chat:
            execution = self.invocation_ledger.question_execution_for_job(running.job_id)
            calls = self.invocation_ledger.invocations_for_question(execution.question_execution_id) if execution else ()
            # Inspected sources are retained on insufficient evidence. They must
            # not receive credit for an answer that was never released.
            cited_ids = set(finished.evidence_ids) if finished.answer_text else set()
            contribution = finished.wiki_contribution
            prior_ids = set(contribution.routed_surviving_evidence_ids) if contribution else set()
            if contribution:
                prior_ids.update(contribution.answer_memory_surviving_evidence_ids)
                if contribution.exact_reused_revision_id:
                    prior_ids.update(cited_ids)
            decision = (
                "withheld" if not finished.answer_text and (
                    finished.exact_memory_shortcut_used or terminal_kind == TerminalOutcomeKind.insufficient_evidence
                ) else
                "exact" if finished.exact_memory_shortcut_used else
                "revalidated_evidence" if prior_ids.intersection(cited_ids) else
                "no_eligible_history" if history else
                "unavailable" if answer.processing_notes else "disabled"
            )
            observation = json.dumps({
                "scope_digest": generation.manifest_digest, "search_calls": dict(answer.search_calls),
                "fallback": bool(answer.search_limitations), "reuse": decision,
                **({"passage_search": passage_record} if passage_record else {}),
                "prior_cited": sorted(prior_ids.intersection(cited_ids)),
                "new_cited": sorted(cited_ids - prior_ids),
                "model_dispatches": sum(item.provider_started_at is not None for item in calls),
                "durable_execution": execution is not None, "terminal": terminal_kind.value,
                "worker_ms_before_publication": round((monotonic()-started)*1000),
            }, sort_keys=True)
        publication = _SavedChatPublication(
            message=finished, reviewed_claims=claims, memory=pending, origin_revisions=answer.memory_origins,
            checkpoint=checkpoint, observation=observation,
        )
        if isolated:
            def verify_display(view: ChatMessageView) -> None:
                from super_rag.ragi.full_text_progress import report_step

                if answer.check_display is None:
                    raise SelectionChangedError("associative_evidence_review_missing")
                with report_step(progress if view.full_text_chat else None, "display"):
                    answer.check_display(view, gaps, passage_notes)

            return self._finalize_saved_chat(
                running, publication, event_type="completed",
                check_display=verify_display if answer.check_display else None,
            )
        return self._finalize_saved_chat(running, publication, event_type="completed")

    def recover_saved_chat_publication(self, running: JobRecord) -> JobRecord | None:
        if running.state != JobState.running:
            return None
        execution = self.invocation_ledger.question_execution_for_job(running.job_id)
        artifact = execution.prepublication_artifact if execution is not None else None
        if artifact is None or artifact.schema_id != _SAVED_CHAT_PUBLICATION_SCHEMA:
            return None
        publication = _SavedChatPublication.model_validate_json(self.protected_artifacts.read(artifact))
        try:
            return self._finalize_saved_chat(running, publication, event_type="repaired_from_receipt")
        except SelectionChangedError:
            return self._reject_changed_sources(running)

    def _reject_changed_sources(self, running: JobRecord) -> JobRecord:
        assert running.message_id is not None
        reason = "The selected sources changed or are unavailable. Check the topic versions and ask again."
        if self.database.get_message(running.message_id).guidance_fingerprint:
            reason = "The Topic guidance or sources are unavailable. Check the revisions and ask again."
        failed = JobRecord.model_validate({
            **running.model_dump(), "state": JobState.terminal_failure, "updated_at": _timestamp(self.now()),
            "lease_owner": None, "lease_expires_at": None, "error_code": "chat_source_unavailable",
            "retryable": False,
        })
        message = self.database.get_message(running.message_id)
        self.database.replace_job(
            failed, expected_state=JobState.running, event_type="terminal_failure", safe_message=reason,
            failed_chat=message.model_copy(update={"job": failed, "user_message": reason}),
        )
        self.retire_source_failure(failed)
        return failed

    def retire_source_failure(self, job: JobRecord) -> None:
        if job.state != JobState.terminal_failure or job.error_code != "chat_source_unavailable":
            return
        execution = self.invocation_ledger.question_execution_for_job(job.job_id)
        if execution is not None:
            self._retire_cancelled_execution(execution, reason="chat_source_unavailable")

    def _finalize_saved_chat(
        self, running: JobRecord, publication: _SavedChatPublication, *, event_type: str,
        check_display: Callable[[ChatMessageView], None] | None = None,
    ) -> JobRecord:
        finished = publication.message
        assert running.message_id is not None
        admitted = self.database.get_message(running.message_id)
        self._check_guidance(admitted)
        policy = self.database.chat_execution_policy(running.message_id)
        if check_display is not None and not (policy and policy.isolated_study):
            raise SelectionChangedError("associative_evidence_policy_changed")
        if policy and policy.isolated_study:
            # No reusable receipt outlives an isolated study. Even a recovered
            # publication must never manufacture an answer or a Wiki operation.
            if (
                event_type != "completed" or publication.memory or publication.reviewed_claims
                or publication.origin_revisions or publication.checkpoint or finished.exact_memory_shortcut_used
            ):
                raise SelectionChangedError("associative_evidence_history_forbidden")
            try:
                self._bound_chat_policy(admitted)
            except ValueError as exc:
                raise SelectionChangedError("associative_evidence_policy_changed") from exc
        binding = self.database.chat_source_binding(running.message_id)
        if (
            admitted.guidance_binding_digest != finished.guidance_binding_digest
            or admitted.guidance_fingerprint != finished.guidance_fingerprint
            or admitted.guidance_applied != finished.guidance_applied
            or admitted.guidance_working_topic != finished.guidance_working_topic
            or admitted.guidance_skipped != finished.guidance_skipped
            or admitted.full_text_chat != finished.full_text_chat
        ):
            raise SelectionChangedError("guidance_binding_changed")
        if finished.partial_continuation_predecessor_message_id:
            earlier = self.database.get_message(finished.partial_continuation_predecessor_message_id)
            if self.database.session_is_deleted(earlier.session_id):
                raise SelectionChangedError("withdrawn_partial_history")
        if publication.origin_revisions and (
            not finished.corpus_generation_id or not set(publication.origin_revisions).issubset(
                self.database.chat_memory_origins(finished.corpus_generation_id)
            )
        ):
            raise SelectionChangedError("withdrawn_history")
        if binding and binding.single_chat:
            binding.verify_saved(self.knowledge_bodies, {
                item.saved_project for item in finished.citations if item.saved_project is not None
            })
        if binding and binding.working:
            binding.working.verify(
                self.knowledge_bodies, self.store, paused=self.active_topic_paused.is_set()
            )
        if (
            admitted.project_scope is None
            or admitted.project_scope != finished.project_scope
            or admitted.message_id != finished.message_id
            or admitted.session_id != finished.session_id
            or admitted.question != finished.question
            or admitted.evidence_lane_profile_id != finished.evidence_lane_profile_id
            or admitted.requested_answer_detail != finished.requested_answer_detail
            or admitted.follow_up_to != finished.follow_up_to
            or admitted.expansion_predecessor_request_id != finished.expansion_predecessor_request_id
            or finished.job.job_id != running.job_id
        ):
            raise StateConflictError("saved Chat result differs from its admitted question")
        if publication.reviewed_claims is not None:
            publication.reviewed_claims.validate_message_binding(finished)
        completed = finished.job.model_copy(update={"attempt_count": running.attempt_count})
        finished = finished.model_copy(update={"job": completed})
        if policy and policy.isolated_study:
            if finished.answer_text:
                if check_display is None:
                    raise SelectionChangedError("associative_evidence_review_missing")
                check_display(finished)
            else:
                from super_rag.ragi.associative_evidence import check_withheld

                check_withheld(finished, full_text_chat=policy.full_text_chat)
            if policy.full_text_chat:
                # The final display check emits its own events. Timestamp delivery
                # afterwards so history cannot put the response before that check.
                completed = completed.model_copy(update={"updated_at": _timestamp(self.now())})
                finished = finished.model_copy(update={"job": completed})
                publication = publication.model_copy(update={"message": finished})
        self.prepare_durable_chat_publication(running, publication)
        try:
            finalized = self.database.finalize_chat(
                completed, finished, expected_state=JobState.running, event_type=event_type,
                terminal_progress=QuestionProgressUpdate(
                    stage=QuestionProgressStage.providing_response,
                    status=QuestionProgressStatus.completed,
                    safe_message=(
                        "RAGI finished without a verified answer."
                        if finished.full_text_chat and not finished.answer_text
                        else "The final response is ready to display."
                    ),
                ),
                reject_if_cancellation_requested=True,
                terminal_application_effect=self._terminal_chat_effect(completed),
                reviewed_claims=publication.reviewed_claims,
                memory_payload=publication.memory.model_dump_json() if publication.memory else None,
                origin_revisions=publication.origin_revisions,
                partial_checkpoint=publication.checkpoint, observation=publication.observation,
            )
        except StateConflictError:
            if self.database.has_job_event(running.job_id, "cancellation_requested"):
                return self._complete_cancelled_chat(running)
            raise
        self.complete_durable_chat_publication(finalized)
        if publication.memory:
            self.recover_chat_memory(finished.message_id)
        return finalized

    def recover_chat_memory(self, message_id: str | None = None) -> None:
        """Resume each effect from its own receipt without rerunning the question."""
        with self.database.connect() as db:
            rows = db.execute(
                "SELECT message_id FROM chat_memory_publications WHERE payload IS NOT NULL "
                "AND (? IS NULL OR message_id=?) ORDER BY rowid", (message_id, message_id),
            ).fetchall()
        for row in rows:
            try:
                self._publish_chat_memory(row["message_id"])
            except (KeyError, OSError, RuntimeError, ValueError, sqlite3.DatabaseError) as exc:
                LOGGER.warning("Chat history update deferred (%s)", type(exc).__name__)

    def _publish_chat_memory(self, message_id: str) -> None:
        policy = self.database.chat_execution_policy(message_id)
        if policy and policy.isolated_study:
            raise ValueError("associative evidence has no reusable memory publication")
        from super_rag.ragi.saved_project_search import saved_chat_generation

        binding = self.database.chat_source_binding(message_id)
        if not binding or not binding.single_chat:
            raise ValueError("missing scope for history")
        generation = saved_chat_generation(binding.execution_scope)
        for step in ("wiki", "graph"):
            with self.database.connect() as db:
                db.execute("BEGIN IMMEDIATE")
                row = db.execute(
                    "SELECT p.*,m.record_json FROM chat_memory_publications p JOIN chat_messages m "
                    "ON m.message_id=p.message_id WHERE p.message_id=?", (message_id,),
                ).fetchone()
                if not row or not row["payload"]:
                    return
                if step == "wiki" and row["wiki_generation"]:
                    continue
                if text_digest(row["payload"]) != row["digest"]:
                    raise ValueError("chat memory receipt changed")
                answer = ChatMessageView.model_validate_json(row["record_json"])
                pending = MemoryPublication.model_validate_json(row["payload"])
                epoch = self.database.chat_memory_epoch(generation.generation_id)
                if (epoch != pending.epoch or db.execute(
                    "SELECT 1 FROM chat_session_deletions WHERE session_id=?", (answer.session_id,)
                ).fetchone()):
                    db.execute("UPDATE chat_memory_publications SET payload=NULL WHERE message_id=?", (message_id,))
                    db.execute("UPDATE chat_messages SET record_json=? WHERE message_id=?",
                               (answer.model_copy(update={"wiki_admission_status":"withdrawn",
                                                         "graph_publication_status":"withdrawn"}).model_dump_json(),
                                message_id))
                    return
                memory = ChatMemory(self.knowledge_bodies.root, generation, epoch)
                revision = pending.admission.revision
                if (not revision or answer.job.chat_outcome != TerminalOutcomeKind.completed
                        or revision.originating_request_id != answer.request_id
                        or revision.answer_text != answer.answer_text or binding.scope != answer.project_scope):
                    raise ValueError("chat memory does not match released answer")
                binding.verify_saved(self.knowledge_bodies, set(binding.scope.projects))
                if binding.working:
                    binding.working.verify(self.knowledge_bodies, self.store, paused=self.active_topic_paused.is_set())
                if step == "wiki":
                    wiki_id = memory.publish_wiki(pending)
                    update: dict[str, object] = (
                        {"wiki_generation_id": wiki_id, "wiki_admission_status": "accepted",
                         "wiki_revision_id": revision.revision_id}
                        if wiki_id else
                        {"wiki_admission_status": "stale_predecessor", "graph_publication_status": "stale_predecessor"}
                    )
                    db.execute("UPDATE chat_memory_publications SET wiki_generation=?, payload=? WHERE message_id=?",
                               (wiki_id, row["payload"] if wiki_id and pending.graph_enabled else None, message_id))
                else:
                    graph_id = memory.publish_graph(pending)
                    update = {"graph_publication_status": "published" if graph_id else "stale_predecessor",
                              "question_graph_generation_id": graph_id}
                    db.execute("UPDATE chat_memory_publications SET graph_generation=?, payload=NULL WHERE message_id=?",
                               (graph_id, message_id))
                db.execute("UPDATE chat_messages SET record_json=? WHERE message_id=?",
                           (answer.model_copy(update=update).model_dump_json(), message_id))


    def _chat_conversation_resolver(self) -> Any:
        capability = getattr(self.services, "conversation_resolution_enabled", None)
        return None if capability is not None and not capability() else getattr(
            self.services, "resolve_conversation", None,
        )

    def _resolve_chat_context(
        self, *, running: JobRecord, message: ChatMessageView, context: ConversationContextSelection,
        resolver: Any, cancellation: CancellationToken, attempt_runner: DurableSemanticAttemptRunner | None,
    ) -> ValidatedConversationResolution | None:
        if not context.requires_resolution or resolver is None:
            return None
        resolution = resolver(
            request_id=_run_id(running), raw_question=message.question, context=context,
            cancellation=cancellation, durable_attempt_runner=attempt_runner,
        )
        if not isinstance(resolution, ValidatedConversationResolution):
            raise TypeError("conversation resolver returned an unvalidated resolution")
        if resolution.context_digest != context.context_digest:
            raise ValueError("conversation resolution differs from the selected context")
        self.database.bind_conversation_resolution(
            message_id=message.message_id, binding=ConversationResolutionBinding.from_resolution(resolution),
        )
        return resolution

    def _process_chat_body(
        self,
        running: JobRecord,
        *,
        cancellation: CancellationToken,
    ) -> JobRecord:
        assert running.message_id is not None
        message = self.database.get_message(running.message_id)

        def record_progress(update: QuestionProgressUpdate) -> None:
            self.database.record_chat_progress(
                running.job_id,
                update,
                occurred_at=_timestamp(self.now()),
            )

        durable_identity_getter = getattr(
            self.services,
            "durable_semantic_identity",
            None,
        )
        durable_answer = getattr(self.services, "answer_question_durable", None)
        durable_identity = (
            durable_identity_getter()
            if durable_identity_getter is not None and durable_answer is not None
            else None
        )
        snapshot = self.store.active_snapshot()
        execution_policy = self._bound_chat_policy(message)
        resolved_question = message.question
        resolution: ValidatedConversationResolution | None = None
        conversation_context = self._conversation_context_for_message(message)
        from super_rag.answer_trace import active_trace

        qa_trace = active_trace()
        if qa_trace is not None:
            qa_trace.record(
                "conversation_resolution",
                "Selected conversation context",
                json.dumps(
                    {
                        "binding": conversation_context.binding.model_dump(mode="json"),
                        "turns": [
                            {
                                "binding": turn.binding.model_dump(mode="json"),
                                "question": turn.question,
                                "answer_text": turn.answer_text,
                                "outcome_message": turn.outcome_message,
                                "limitations": turn.limitations,
                            }
                            for turn in conversation_context.turns
                        ],
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
            )
        conversation_resolver = self._chat_conversation_resolver()
        attempt_runner: DurableSemanticAttemptRunner | None = None
        publication_runner: DurablePublicationCoordinator | None = None
        if durable_identity is not None:
            if snapshot is None:
                raise RuntimeError("durable question execution requires an active corpus")
            attempt_runner, publication_runner = self._prepare_durable_question_execution(
                running=running,
                message=message,
                generation=snapshot.generation,
                execution_policy=execution_policy,
                context_digest=(
                    conversation_context.context_digest
                    if conversation_resolver is not None
                    else None
                ),
                durable_identity=durable_identity,
            )
        resolution = self._resolve_chat_context(
            running=running, message=message, context=conversation_context, resolver=conversation_resolver,
            cancellation=cancellation, attempt_runner=attempt_runner,
        )
        if resolution is not None:
            resolved_question = resolution.resolved_question
            if qa_trace is not None:
                qa_trace.record(
                    "conversation_resolution", "Validated conversation resolution", resolution.model_dump_json(indent=2),
                )
        execution_message = ChatMessageView.model_validate(
            message.model_copy(update={"question": resolved_question}).model_dump()
        )
        reuse_decision: ConversationalReuseDecision | None = None
        report: QuestionRunReport | None = None
        if resolution is not None and snapshot is not None:
            if resolution.relationship == ConversationRelationship.clarify:
                report, reuse_decision = self._conversation_clarification_report(
                    running=running,
                    message=message,
                    resolution=resolution,
                    snapshot=snapshot,
                    publication_runner=publication_runner,
                )
            elif execution_policy is None or execution_policy.effective_effort != EffortMode.thorough:
                report, reuse_decision = self._try_exact_conversational_repeat(
                    running=running,
                    message=message,
                    resolution=resolution,
                    snapshot=snapshot,
                    publication_runner=publication_runner,
                )
        continuation_checkpoint, continuation_rejections = (
            self._partial_continuation_for_message(execution_message, snapshot)
            if snapshot is not None and (execution_policy is None or execution_policy.effective_effort != EffortMode.thorough)
            else (None, ())
        )
        question_spec = QuestionSpec(
            question_id=message.message_id,
            question=resolved_question,
            wiki_title=_wiki_title(resolved_question),
            top_k=execution_policy.retrieval_depth if execution_policy else RAGI_INTERACTIVE_RETRIEVAL_DEPTH,
            chat_execution_policy=execution_policy,
            evidence_lane_profile_id=message.evidence_lane_profile_id,
            answer_detail_preference=(
                message.requested_answer_detail or AnswerDetailPreference.standard
            ),
            expansion_predecessor_request_id=(message.expansion_predecessor_request_id),
            expansion_predecessor_answer_digest=(message.expansion_predecessor_answer_digest),
            partial_continuation_checkpoint=continuation_checkpoint,
            partial_continuation_rejection_reasons=continuation_rejections,
        )
        if report is not None:
            pass
        elif attempt_runner is not None and publication_runner is not None:
            assert callable(durable_answer)
            report = durable_answer(
                question_spec,
                durable_attempt_runner=attempt_runner,
                durable_publication_runner=publication_runner,
                session_id=message.session_id,
                run_id=_run_id(running),
                progress=record_progress,
                cancellation=cancellation,
            )
        else:
            report = self.services.answer_question(
                question_spec,
                session_id=message.session_id,
                run_id=_run_id(running),
                progress=record_progress,
                cancellation=cancellation,
            )
        self.prepare_durable_chat_publication(running, report)
        completed = self.complete_chat_from_report(
            running,
            report,
            resolved_question=(resolved_question if resolution is not None else None),
            resolution_binding=(
                ConversationResolutionBinding.from_resolution(resolution)
                if resolution is not None
                else None
            ),
            reuse_decision=reuse_decision,
        )
        self.complete_durable_chat_publication(completed)
        return completed

    def _conversation_clarification_report(
        self,
        *,
        running: JobRecord,
        message: ChatMessageView,
        resolution: ValidatedConversationResolution,
        snapshot: CorpusSnapshot,
        publication_runner: DurablePublicationCoordinator | None,
    ) -> tuple[QuestionRunReport, ConversationalReuseDecision]:
        if resolution.clarification_question is None:
            raise ValueError("clarification resolution lacks its user question")
        decision = ConversationalReuseDecision.create(
            route=ConversationReuseRoute.clarification_required,
            predecessor_message_id=None,
            answer_memory_projection_digest=None,
            resolution_digest=resolution.resolution_digest,
            current_evidence_digest=None,
            direct_prose_reuse=False,
            partial_status_preserved=False,
            reason_code=resolution.reason_code,
        )
        timestamp = _timestamp(self.now())
        semantic_profile = getattr(
            getattr(self.services, "application", None),
            "semantic_pipeline_profile",
            None,
        )
        result = QuestionResult(
            question_id=message.message_id,
            request_id=(
                "conversation-clarification:"
                + decision.decision_digest.removeprefix("sha256:")
            ),
            terminal_outcome=TerminalOutcomeKind.clarification_required.value,
            answer_text="",
            evidence_ids=(),
            wiki_lane_used=False,
            full_corpus_search_avoided=True,
            expected_terms_passed=None,
            wiki_admission_status="not_applicable",
            user_message=resolution.clarification_question,
            evidence_lane_profile_id=message.evidence_lane_profile_id,
            semantic_pipeline_profile_id=getattr(semantic_profile, "profile_id", None),
            requested_answer_detail=message.requested_answer_detail,
            effective_answer_detail=message.effective_answer_detail,
        )
        report = QuestionRunReport(
            run_id=_run_id(running),
            plan_id=(
                "conversation-clarification:"
                + decision.decision_digest.removeprefix("sha256:")
            ),
            corpus_generation_id=snapshot.generation.generation_id,
            started_at=timestamp,
            completed_at=timestamp,
            sessions=(
                QuestionSessionResult(
                    session_id=message.session_id,
                    questions=(result,),
                ),
            ),
        )
        self._publish_conversational_reuse_report(
            report,
            publication_runner=publication_runner,
        )
        return report, decision

    def _try_exact_conversational_repeat(
        self,
        *,
        running: JobRecord,
        message: ChatMessageView,
        resolution: ValidatedConversationResolution,
        snapshot: CorpusSnapshot,
        publication_runner: DurablePublicationCoordinator | None,
    ) -> tuple[QuestionRunReport | None, ConversationalReuseDecision | None]:
        if (
            resolution.relationship != ConversationRelationship.repeat
            or len(resolution.factual_candidate_message_ids) != 1
        ):
            return None, None
        predecessor_id = resolution.factual_candidate_message_ids[0]
        predecessor = self.database.get_message(predecessor_id)
        projection = self.database.get_session_answer_memory(predecessor_id)
        if (
            (projection is not None and projection.validity != AnswerMemoryValidity.available)
            or predecessor.session_id != message.session_id
            or text_digest(predecessor.question) != resolution.resolved_question_digest
            or predecessor.requested_answer_detail != message.requested_answer_detail
        ):
            return None, None
        current = self._project_conversation_message(
            self.revalidate_message_sources(predecessor)
        )
        if (
            not current.citations
            or any(not citation.current for citation in current.citations)
            or set(current.evidence_ids)
            != {citation.evidence_id for citation in current.citations}
        ):
            if projection is not None:
                self.database.invalidate_session_answer_memory(
                    predecessor_id,
                    reason="current_source_revalidation_failed",
                )
            return None, None
        report_run_id = (
            projection.report_run_id
            if projection is not None
            else predecessor.job.result_id
        )
        if report_run_id is None:
            return None, None
        report_path = self.store.question_report_path(report_run_id)
        try:
            if report_path.is_symlink() or not report_path.is_file():
                return None, None
            authority = QuestionRunReport.model_validate_json(report_path.read_bytes())
        except (OSError, ValueError):
            return None, None
        authority_results = tuple(
            item
            for session in authority.sessions
            for item in session.questions
            if item.request_id
            == (projection.request_id if projection is not None else predecessor.request_id)
        )
        if len(authority_results) != 1:
            return None, None
        authority_result = authority_results[0]
        # An older fallback can have selected an earlier, longer draft even
        # after rejection. That draft need not carry the later omission record.
        if authority_result.terminal_outcome == TerminalOutcomeKind.partial_answer and (
            authority_result.checkpoint_recovery_decision is not None
            or any(issue.validated_action == "omit_unit" or issue.category == "unit_rejected"
                   for issue in authority_result.answer_shortfalls)
        ):
            return None, None
        # Older conversational reports predate the linked assurance checks.
        identity = authority_result.answer_semantics_compatibility
        recorded_policy = (
            identity.release_policy_version if identity is not None
            else answer_release_policy(linked_answer_review=False)
        )
        application = getattr(self.services, "application", None)
        saved = predecessor.answer_semantics_compatibility
        saved_policy = (
            saved.release_policy_version if saved is not None
            else answer_release_policy(linked_answer_review=False)
        )
        if recorded_policy != saved_policy or recorded_policy != answer_release_policy(
            linked_answer_review=getattr(application, "writer_input_policy", None) == "approved-claims.v5-linked",
        ):
            return None, None
        try:
            authenticated = SessionAnswerMemoryProjection.create(
                message=current,
                report=authority,
                result=authority_result,
                partial_checkpoint_id=(
                    projection.partial_checkpoint_id
                    if projection is not None
                    else predecessor.partial_continuation_checkpoint_id
                ),
            )
        except ValueError:
            if projection is not None:
                self.database.invalidate_session_answer_memory(
                    predecessor_id,
                    reason="immutable_authority_incomplete",
                )
            return None, None
        if projection is None:
            projection = self.database.reconcile_session_answer_memory(authenticated)
        elif authenticated != projection:
            self.database.invalidate_session_answer_memory(
                predecessor_id,
                reason="immutable_authority_mismatch",
            )
            return None, None
        current_evidence_digest = canonical_digest(
            [
                {
                    "evidence_id": citation.evidence_id,
                    "source_leaf_id": citation.source_leaf_id,
                    "content_digest": citation.content_digest,
                }
                for citation in current.citations
            ]
        )
        outcome = TerminalOutcomeKind(authority_result.terminal_outcome)
        route = (
            ConversationReuseRoute.partial_repeat
            if outcome == TerminalOutcomeKind.partial_answer
            else ConversationReuseRoute.complete_repeat
        )
        decision = ConversationalReuseDecision.create(
            route=route,
            predecessor_message_id=predecessor_id,
            answer_memory_projection_digest=projection.projection_digest,
            resolution_digest=resolution.resolution_digest,
            current_evidence_digest=current_evidence_digest,
            direct_prose_reuse=True,
            partial_status_preserved=(outcome == TerminalOutcomeKind.partial_answer),
            reason_code="authenticated_exact_repeat",
        )
        result = QuestionResult.model_validate(
            authority_result.model_copy(
                update={
                    "question_id": message.message_id,
                    "request_id": (
                        "conversation-reuse:"
                        + decision.decision_digest.removeprefix("sha256:")
                    ),
                    "full_corpus_search_avoided": True,
                    "performance": None,
                }
            ).model_dump()
        )
        timestamp = _timestamp(self.now())
        report = QuestionRunReport(
            run_id=_run_id(running),
            plan_id="conversation-repeat:" + decision.decision_digest.removeprefix("sha256:"),
            corpus_generation_id=snapshot.generation.generation_id,
            started_at=timestamp,
            completed_at=timestamp,
            sessions=(
                QuestionSessionResult(
                    session_id=message.session_id,
                    questions=(result,),
                ),
            ),
            final_wiki_generation_id=authority.final_wiki_generation_id,
            final_question_graph_generation_id=authority.final_question_graph_generation_id,
        )
        self._publish_conversational_reuse_report(
            report,
            publication_runner=publication_runner,
        )
        return report, decision

    def _publish_conversational_reuse_report(
        self,
        report: QuestionRunReport,
        *,
        publication_runner: DurablePublicationCoordinator | None,
    ) -> None:
        payload = canonical_json_bytes(report)
        receipt = canonical_digest(
            {
                "run_id": report.run_id,
                "report_digest": canonical_digest(report),
            }
        )

        def write_report() -> str:
            self.store.write_question_report(report.run_id, payload)
            return receipt

        def reconcile_report() -> str | None:
            path = self.store.question_report_path(report.run_id)
            if not path.is_file() or path.is_symlink() or path.read_bytes() != payload:
                return None
            QuestionRunReport.model_validate_json(path.read_bytes())
            return receipt

        if publication_runner is None:
            write_report()
            return
        publication_runner.apply(
            effect_kind=ApplicationEffectKind.question_report,
            effect_ordinal=1,
            payload=payload,
            payload_schema_id="super-rag-question-run.v1",
            apply_effect=write_report,
            reconcile_effect=reconcile_report,
        )

    def _prepare_durable_question_execution(
        self,
        *,
        running: JobRecord,
        message: ChatMessageView,
        generation: GenerationRef,
        execution_policy: ChatExecutionPolicy | None,
        context_digest: str | None,
        durable_identity: Any,
    ) -> tuple[DurableSemanticAttemptRunner, DurablePublicationCoordinator]:
        execution = DurableQuestionExecution(
            question_execution_id=make_question_execution_id(
                running.job_id,
                message.message_id,
            ),
            job_id=running.job_id,
            message_id=message.message_id,
            session_id=message.session_id,
            submission_digest=canonical_digest(
                {
                    "question": message.question,
                    **({"follow_up_to": message.follow_up_to.model_dump(mode="json")} if message.follow_up_to else {}),
                    **({"topic_guidance": message.guidance_fingerprint} if message.guidance_fingerprint else {}),
                    **({"saved_projects": message.project_scope.model_dump(mode="json")}
                       if message.project_scope is not None else {}),
                    **({"chat_execution_policy": execution_policy.model_dump(mode="json")}
                       if execution_policy is not None else {}),
                    **(
                        {"conversation_context_digest": context_digest}
                        if context_digest is not None
                        else {}
                    ),
                    "evidence_lane_profile_id": message.evidence_lane_profile_id,
                    "requested_answer_detail": (
                        message.requested_answer_detail.value
                        if message.requested_answer_detail is not None
                        else None
                    ),
                }
            ),
            question_digest=text_digest(message.question),
            corpus_generation_id=generation.generation_id,
            corpus_root_digest=generation.corpus_root_digest,
            access_scope_digest=canonical_digest(
                {
                    "library_root": str(self.knowledge_bodies.saved_body_root if message.project_scope else self.store.root),
                    "corpus_generation_id": generation.generation_id,
                }
            ),
            application_profile_id=durable_identity.application_profile_id,
            application_profile_digest=durable_identity.application_profile_digest,
            semantic_profile_id=durable_identity.semantic_profile_id,
            semantic_profile_digest=durable_identity.semantic_profile_digest,
            disclosure_authority_digest=durable_identity.disclosure_authority_digest,
            state=DurableQuestionExecutionState.prepared,
            payload_retention_state="retained",
            revision=0,
            created_at=message.created_at,
            updated_at=_timestamp(self.now()),
        )
        bound_execution = self.invocation_ledger.bind_question_execution(execution)
        if bound_execution.state not in {
            DurableQuestionExecutionState.prepared,
            DurableQuestionExecutionState.running,
        }:
            raise DurableExternalExecutionIndeterminateError(
                "durable question execution cannot be resumed"
            )
        if bound_execution.state == DurableQuestionExecutionState.prepared:
            running_execution = DurableQuestionExecution.model_validate(
                {
                    **bound_execution.model_dump(mode="json"),
                    "state": DurableQuestionExecutionState.running,
                    "revision": bound_execution.revision + 1,
                    "updated_at": _timestamp(self.now()),
                }
            )
            bound_execution = self.invocation_ledger.transition_question_execution(
                running_execution,
                expected_state=DurableQuestionExecutionState.prepared,
                expected_revision=bound_execution.revision,
            )
        return (
            DurableSemanticAttemptRunner(
                question_execution=bound_execution,
                ledger=self.invocation_ledger,
                artifacts=self.protected_artifacts,
            ),
            DurablePublicationCoordinator(
                question_execution=bound_execution,
                ledger=self.invocation_ledger,
                artifacts=self.protected_artifacts,
                timestamp=lambda: _timestamp(self.now()),
            ),
        )

    def _conversation_context_for_message(
        self,
        message: ChatMessageView,
    ) -> ConversationContextSelection:
        """Select bounded, active-body predecessors for semantic resolution."""

        frozen = self.database.get_conversation_context_binding(message.message_id)
        limit_scope = self.database.chat_execution_policy(message.message_id) is not None
        if frozen is not None:
            predecessors = tuple(self.database.get_message(item) for item in frozen.predecessor_message_ids)
            candidates = (*predecessors, message)
        else:
            candidates = self.database.get_session(
                message.session_id, message_limit=RAGI_CONVERSATION_MAXIMUM_TURNS + 2,
            ).messages
        excluded = self.database.associative_evidence_messages(tuple(
            item.message_id for item in candidates if item.message_id != message.message_id
        ))
        candidates = tuple(item for item in candidates if item.message_id not in excluded)
        for candidate in candidates:
            self._require_record_in_current_body("chat_message", candidate.message_id)
        selected = build_conversation_context(
            messages=tuple(self._project_conversation_message(candidate) for candidate in candidates),
            current_message_id=message.message_id,
            maximum_turns=frozen.maximum_turns if frozen else RAGI_CONVERSATION_MAXIMUM_TURNS,
            maximum_characters=frozen.maximum_characters if frozen else RAGI_CONVERSATION_MAXIMUM_CHARACTERS,
            limit_factual_history_to_scope=limit_scope,
        )
        if frozen is None:
            return selected
        # The receipt records whether earlier turns were omitted. Rehydrating only
        # the admitted turns preserves their exact order even if timestamps tie.
        fields_to_compare = {"context_digest", "truncated"}
        if selected.binding.model_dump(exclude=fields_to_compare) != frozen.model_dump(exclude=fields_to_compare):
            raise StateConflictError("conversation context differs from its submission binding")
        return ConversationContextSelection(binding=frozen, turns=selected.turns)

    def _conversation_context_for_submission(
        self,
        message: ChatMessageView,
        *,
        limit_factual_history_to_scope: bool = True,
        strict_scope: bool = False,
    ) -> ConversationContextSelection:
        session = self.database.get_session(
            message.session_id,
            message_limit=RAGI_CONVERSATION_MAXIMUM_TURNS + 1,
        )
        predecessors: list[ChatMessageView] = []
        # This is the self-contained question approved by the reader.
        # Never expand it from other turns or the earlier answer.
        previous = () if message.follow_up_to or self.full_text_chat else session.messages
        excluded = self.database.associative_evidence_messages(tuple(
            item.message_id for item in previous
        ))
        for candidate in previous:
            if candidate.message_id in excluded:
                continue
            if strict_scope and not same_selected_versions(candidate, message):
                continue
            self._require_record_in_current_body("chat_message", candidate.message_id)
            predecessors.append(self._project_conversation_message(candidate))
        return build_conversation_context(
            messages=(*predecessors, self._project_conversation_message(message)),
            current_message_id=message.message_id,
            maximum_turns=RAGI_CONVERSATION_MAXIMUM_TURNS,
            maximum_characters=RAGI_CONVERSATION_MAXIMUM_CHARACTERS,
            limit_factual_history_to_scope=limit_factual_history_to_scope,
        )

    def _project_conversation_message(
        self,
        message: ChatMessageView,
    ) -> ChatMessageView:
        current_binding = self._current_body_binding()
        return ChatMessageView.model_validate(
            message.model_copy(
                update={
                    "originating_body_id": (
                        current_binding.body_id
                        if current_binding is not None
                        else message.originating_body_id
                    ),
                    "originating_working_instance_id": (
                        current_binding.working_instance_id
                        if current_binding is not None
                        else message.originating_working_instance_id
                    ),
                    "active_body_context": True,
                }
            ).model_dump()
        )

    def _partial_continuation_for_message(
        self,
        message: ChatMessageView,
        snapshot: CorpusSnapshot,
    ) -> tuple[PartialAnswerWorkingCheckpoint | None, tuple[str, ...]]:
        """Select content-safe prior work without interpreting or reusing answer prose."""

        application: Any = getattr(self.services, "application", None)
        semantic_profile: Any = getattr(application, "semantic_pipeline_profile", None)
        integrated_profile: Any = getattr(application, "integrated_profile", None)
        retrieval_profile: Any = getattr(application, "retrieval_profile", None)
        library_namespace = getattr(application, "library_namespace", None)
        if (
            semantic_profile is None
            or integrated_profile is None
            or retrieval_profile is None
            or not isinstance(library_namespace, str)
        ):
            return None, ()

        requested_detail = message.requested_answer_detail or AnswerDetailPreference.standard
        library_namespace_digest = canonical_digest({"library_namespace": library_namespace})
        access_scope_digest = canonical_digest(
            {"tenant_scope": "public", "allowed_access_scope": ["public"]}
        )
        discovery_key = partial_continuation_discovery_key(
            question_digest=text_digest(message.question),
            requested_answer_detail=requested_detail,
            library_namespace_digest=library_namespace_digest,
            access_scope_digest=access_scope_digest,
        )
        try:
            candidates = self.database.partial_answer_checkpoints(discovery_key)
        except (OSError, ValueError):
            return None, (PartialContinuationRejection.predecessor_corrupt.value,)
        if not candidates:
            return None, (PartialContinuationRejection.no_partial_predecessor.value,)

        anchor = candidates[0].identity
        application_profile_id = (
            getattr(application, "application_runtime_profile_id", None)
            or integrated_profile.profile_id
        )
        application_profile_digest = (
            getattr(application, "application_runtime_profile_digest", None)
            or integrated_profile.profile_digest
        )
        current_identity = PartialContinuationIdentity(
            question_digest=text_digest(message.question),
            requested_answer_detail=requested_detail,
            library_namespace_digest=library_namespace_digest,
            access_scope_digest=access_scope_digest,
            corpus_generation_id=snapshot.generation.generation_id,
            corpus_manifest_digest=snapshot.generation.manifest_digest,
            corpus_root_digest=snapshot.generation.corpus_root_digest,
            application_profile_id=application_profile_id,
            application_profile_digest=application_profile_digest,
            retrieval_profile_id=retrieval_profile.profile_id,
            evidence_lane_profile_id=message.evidence_lane_profile_id,
            semantic_profile_id=semantic_profile.profile_id,
            semantic_profile_digest=semantic_profile.profile_digest,
            integrated_profile_id=integrated_profile.profile_id,
            integrated_profile_digest=integrated_profile.profile_digest,
            answer_contract_version=anchor.answer_contract_version,
            answer_contract_digest=anchor.answer_contract_digest,
            answer_contract_review_digest=anchor.answer_contract_review_digest,
        )
        try:
            projection = self.store.load_citation_projection(snapshot.generation.generation_id)
            projected = {item.evidence_id: item for item in projection.expanded_entries()}
        except (OSError, ValueError):
            return None, (PartialContinuationRejection.predecessor_corrupt.value,)
        current_evidence: dict[str, ContinuationEvidenceBinding] = {}
        for candidate in candidates:
            for binding in candidate.evidence_bindings:
                entry = projected.get(binding.evidence_id)
                if (
                    entry is not None
                    and entry.source_leaf_id == binding.source_leaf_id
                    and entry.document_id == binding.document_id
                    and entry.content_digest == binding.content_digest
                ):
                    current_evidence[binding.evidence_id] = binding
        selection = select_partial_continuation(
            candidates=candidates,
            current_identity=current_identity,
            current_evidence_by_id=current_evidence,
        )
        rejection_reasons = tuple(
            dict.fromkeys(
                decision.reason.value
                for decision in selection.decisions
                if decision.reason is not None
            )
        )
        return selection.selected, rejection_reasons

    def prepare_durable_chat_publication(
        self,
        job: JobRecord,
        report: QuestionRunReport | _SavedChatPublication,
    ) -> None:
        execution = self.invocation_ledger.question_execution_for_job(job.job_id)
        if execution is None or execution.state == DurableQuestionExecutionState.completed:
            return
        if execution.state == DurableQuestionExecutionState.external_execution_indeterminate:
            raise DurableExternalExecutionIndeterminateError(
                "The model invocation was interrupted before its result could be confirmed"
            )
        if execution.state not in {
            DurableQuestionExecutionState.running,
            DurableQuestionExecutionState.prepublication_ready,
            DurableQuestionExecutionState.publishing,
        }:
            raise StateConflictError("durable question is not ready for publication")
        report_payload = canonical_json_bytes(report)
        if execution.state == DurableQuestionExecutionState.running:
            payload = self.protected_artifacts.write(
                category="question-execution-results",
                artifact_id=f"{execution.question_execution_id}:prepublication",
                payload=report_payload,
                schema_id=_SAVED_CHAT_PUBLICATION_SCHEMA if isinstance(report, _SavedChatPublication)
                else "ragi-prepublication-result.v1",
            )
            prepublication = DurableQuestionExecution.model_validate(
                {
                    **execution.model_dump(mode="json"),
                    "state": DurableQuestionExecutionState.prepublication_ready,
                    "revision": execution.revision + 1,
                    "prepublication_artifact": payload.model_dump(mode="json"),
                    "updated_at": _timestamp(self.now()),
                }
            )
            execution = self.invocation_ledger.transition_question_execution(
                prepublication,
                expected_state=DurableQuestionExecutionState.running,
                expected_revision=execution.revision,
            )
        else:
            retained_payload = execution.prepublication_artifact
            if retained_payload is None:
                raise StateConflictError(
                    "durable publication state has no pre-publication artifact"
                )
            payload = retained_payload
            if self.protected_artifacts.read(payload) != report_payload:
                raise StateConflictError(
                    "durable pre-publication result differs from the question report"
                )
        prerequisite_effect_digests = tuple(
            item.receipt_digest
            for item in self.invocation_ledger.application_effects_for_question(
                execution.question_execution_id
            )
            if item.effect_kind != ApplicationEffectKind.chat_finalization
            and item.state == ApplicationEffectState.applied
            and item.receipt_digest is not None
        )
        effect = ApplicationEffectRecord(
            application_effect_id=make_application_effect_id(
                question_execution_id=execution.question_execution_id,
                effect_kind=ApplicationEffectKind.chat_finalization,
                effect_ordinal=1,
                payload_digest=payload.content_digest,
                prerequisite_effect_digests=prerequisite_effect_digests,
            ),
            question_execution_id=execution.question_execution_id,
            effect_kind=ApplicationEffectKind.chat_finalization,
            effect_ordinal=1,
            critical=True,
            payload=payload,
            prerequisite_effect_digests=prerequisite_effect_digests,
            state=ApplicationEffectState.prepared,
            revision=0,
            created_at=_timestamp(self.now()),
            updated_at=_timestamp(self.now()),
        )
        existing_effect = next(
            (
                item
                for item in self.invocation_ledger.application_effects_for_question(
                    execution.question_execution_id
                )
                if item.effect_kind == ApplicationEffectKind.chat_finalization
            ),
            None,
        )
        if existing_effect is None:
            existing_effect = self.invocation_ledger.prepare_application_effect(effect)
        elif existing_effect.application_effect_id != effect.application_effect_id:
            raise StateConflictError("durable chat finalization effect identity differs")
        if existing_effect.state == ApplicationEffectState.prepared:
            applying = ApplicationEffectRecord.model_validate(
                {
                    **existing_effect.model_dump(mode="json"),
                    "state": ApplicationEffectState.applying,
                    "revision": existing_effect.revision + 1,
                    "updated_at": _timestamp(self.now()),
                }
            )
            existing_effect = self.invocation_ledger.transition_application_effect(
                applying,
                expected_state=ApplicationEffectState.prepared,
                expected_revision=existing_effect.revision,
                occurred_at=applying.updated_at,
                reason_code="atomic_chat_finalization_started",
            )
        if existing_effect.state not in {
            ApplicationEffectState.applying,
            ApplicationEffectState.applied,
        }:
            raise StateConflictError("durable chat finalization effect is not resumable")
        if execution.state == DurableQuestionExecutionState.publishing:
            return
        publishing = DurableQuestionExecution.model_validate(
            {
                **execution.model_dump(mode="json"),
                "state": DurableQuestionExecutionState.publishing,
                "revision": execution.revision + 1,
                "updated_at": _timestamp(self.now()),
            }
        )
        self.invocation_ledger.transition_question_execution(
            publishing,
            expected_state=DurableQuestionExecutionState.prepublication_ready,
            expected_revision=execution.revision,
        )

    def _terminal_chat_effect(self, completed: JobRecord) -> ApplicationEffectRecord | None:
        execution = self.invocation_ledger.question_execution_for_job(completed.job_id)
        if execution is None or execution.state != DurableQuestionExecutionState.publishing:
            return None

        effect = next(
            (
                item
                for item in self.invocation_ledger.application_effects_for_question(
                    execution.question_execution_id
                )
                if item.effect_kind == ApplicationEffectKind.chat_finalization
            ),
            None,
        )
        if effect is None or effect.state != ApplicationEffectState.applying:
            raise StateConflictError("durable chat finalization effect is not applying")
        receipt_digest = canonical_digest(
            {
                "job_id": completed.job_id,
                "state": completed.state.value,
                "result_id": completed.result_id,
                "updated_at": completed.updated_at,
            }
        )
        return ApplicationEffectRecord.model_validate(
            {
                **effect.model_dump(mode="json"),
                "state": ApplicationEffectState.applied,
                "revision": effect.revision + 1,
                "receipt_digest": receipt_digest,
                "updated_at": completed.updated_at,
            }
        )

    def complete_durable_chat_publication(self, job: JobRecord) -> None:
        execution = self.invocation_ledger.question_execution_for_job(job.job_id)
        if execution is None:
            return
        if execution.state == DurableQuestionExecutionState.completed:
            self._purge_terminal_question_payloads(execution)
            return
        if job.chat_outcome == TerminalOutcomeKind.cancelled:
            self._retire_cancelled_execution(execution)
            return
        if execution.state != DurableQuestionExecutionState.publishing:
            raise StateConflictError("durable question publication state is inconsistent")
        effect = next(
            (
                item
                for item in self.invocation_ledger.application_effects_for_question(
                    execution.question_execution_id
                )
                if item.effect_kind == ApplicationEffectKind.chat_finalization
            ),
            None,
        )
        if effect is None:
            raise StateConflictError("durable chat finalization effect is missing")
        receipt_digest = canonical_digest(
            {
                "job_id": job.job_id,
                "state": job.state.value,
                "result_id": job.result_id,
                "updated_at": job.updated_at,
            }
        )
        if effect.state == ApplicationEffectState.applying:
            applied = ApplicationEffectRecord.model_validate(
                {
                    **effect.model_dump(mode="json"),
                    "state": ApplicationEffectState.applied,
                    "revision": effect.revision + 1,
                    "receipt_digest": receipt_digest,
                    "updated_at": _timestamp(self.now()),
                }
            )
            self.invocation_ledger.transition_application_effect(
                applied,
                expected_state=ApplicationEffectState.applying,
                expected_revision=effect.revision,
                occurred_at=applied.updated_at,
                reason_code="atomic_chat_finalization_committed",
            )
        elif effect.state != ApplicationEffectState.applied:
            raise StateConflictError("durable chat finalization effect is not reconcilable")
        final_digest = canonical_digest(
            {
                "prepublication_digest": effect.payload.content_digest,
                "chat_receipt_digest": receipt_digest,
            }
        )
        completed = DurableQuestionExecution.model_validate(
            {
                **execution.model_dump(mode="json"),
                "state": DurableQuestionExecutionState.completed,
                "revision": execution.revision + 1,
                "payload_retention_state": "purged_after_finalization",
                "prepublication_artifact": None,
                "final_result_digest": final_digest,
                "updated_at": _timestamp(self.now()),
            }
        )
        self.invocation_ledger.transition_question_execution(
            completed,
            expected_state=DurableQuestionExecutionState.publishing,
            expected_revision=execution.revision,
        )
        self._purge_terminal_question_payloads(completed)

    def _retire_cancelled_execution(
        self, execution: DurableQuestionExecution, *, reason: str = "cancelled_before_chat_publication",
    ) -> None:
        if execution.state in {
            DurableQuestionExecutionState.terminal_failure,
            DurableQuestionExecutionState.external_execution_indeterminate,
        }:
            self._purge_terminal_question_payloads(execution)
            return
        for effect in self.invocation_ledger.application_effects_for_question(execution.question_execution_id):
            if effect.effect_kind != ApplicationEffectKind.chat_finalization or effect.state not in {
                ApplicationEffectState.prepared, ApplicationEffectState.applying,
            }:
                continue
            stopped = effect.model_copy(update={
                "state": ApplicationEffectState.failed, "revision": effect.revision + 1,
                "updated_at": _timestamp(self.now()),
            })
            self.invocation_ledger.transition_application_effect(
                stopped, expected_state=effect.state, expected_revision=effect.revision,
                occurred_at=stopped.updated_at, reason_code=reason,
            )
        retired = execution.model_copy(update={
            "state": DurableQuestionExecutionState.terminal_failure,
            "revision": execution.revision + 1,
            "prepublication_artifact": None,
            "payload_retention_state": "purged_after_finalization",
            "updated_at": _timestamp(self.now()),
        })
        self.invocation_ledger.transition_question_execution(
            retired, expected_state=execution.state, expected_revision=execution.revision,
        )
        self._purge_terminal_question_payloads(execution)

    def _purge_terminal_question_payloads(
        self,
        execution: DurableQuestionExecution,
    ) -> None:
        invocations = self.invocation_ledger.invocations_for_question(
            execution.question_execution_id
        )
        references = [
            reference
            for invocation in invocations
            for reference in (invocation.prompt_artifact, invocation.typed_result)
            if reference is not None
        ]
        if execution.prepublication_artifact is not None:
            references.append(execution.prepublication_artifact)
        for invocation in invocations:
            if invocation.output_receipt is None:
                continue
            try:
                receipt = SemanticProviderOutputReceipt.model_validate_json(
                    self.protected_artifacts.read(invocation.output_receipt)
                )
            except (OSError, ValueError):
                continue
            references.append(receipt.raw_output)
        references.extend(
            effect.payload
            for effect in self.invocation_ledger.application_effects_for_question(
                execution.question_execution_id
            )
        )
        seen: set[str] = set()
        for reference in references:
            if reference.relative_path in seen:
                continue
            seen.add(reference.relative_path)
            try:
                path = self.protected_artifacts.resolve(reference)
                if path.exists() or path.is_symlink():
                    self.protected_artifacts.delete(reference)
            except (OSError, ValueError):
                # Startup reconciliation repeats this bounded authenticated cleanup.
                continue

    def complete_indeterminate_chat(
        self,
        job: JobRecord,
        *,
        event_type: str,
    ) -> JobRecord:
        if job.kind != JobKind.chat or job.state not in {
            JobState.leased,
            JobState.running,
            JobState.retryable_failure,
        }:
            raise ValueError("indeterminate completion requires an active chat job")
        terminal = JobRecord.model_validate(
            {
                **job.model_dump(mode="json"),
                "state": JobState.terminal_failure,
                "updated_at": _timestamp(self.now()),
                "lease_owner": None,
                "lease_expires_at": None,
                "error_code": "external_execution_indeterminate",
                "retryable": False,
            }
        )
        user_message = (
            "RAGI stopped while an external model request may still have been running. "
            "To avoid sending the same source material twice automatically, this run "
            "was not resumed. You can start a new independently grounded run."
        )
        self.database.replace_job(
            terminal,
            expected_state=job.state,
            event_type=event_type,
            safe_message=user_message,
        )
        self._replace_message_job(terminal, user_message=user_message)
        execution = self.invocation_ledger.question_execution_for_job(job.job_id)
        if execution is not None:
            self._purge_terminal_question_payloads(execution)
        return terminal

    def complete_chat_from_report(
        self,
        running: JobRecord,
        report: QuestionRunReport,
        *,
        event_type: str = "completed",
        resolved_question: str | None = None,
        resolution_binding: ConversationResolutionBinding | None = None,
        reuse_decision: ConversationalReuseDecision | None = None,
    ) -> JobRecord:
        if running.kind != JobKind.chat or running.state != JobState.running:
            raise ValueError("chat completion requires a running chat job")
        assert running.message_id is not None
        message = self.database.get_message(running.message_id)
        if len(report.sessions) != 1 or len(report.sessions[0].questions) != 1:
            raise RuntimeError("one-question service returned an ambiguous result set")
        result = report.sessions[0].questions[0]
        self.database.bind_related_operational_record(
            source_kind="job",
            source_id=running.job_id,
            target_kind="question_report",
            target_id=report.run_id,
            bound_at=report.completed_at,
        )
        outcome = TerminalOutcomeKind(result.terminal_outcome)
        if outcome != TerminalOutcomeKind.cancelled and self.database.has_job_event(
            running.job_id, "cancellation_requested"
        ):
            return self._complete_cancelled_chat(running)

        def response_progress(update: QuestionProgressUpdate) -> None:
            self.database.record_chat_progress(
                running.job_id,
                update,
                occurred_at=_timestamp(self.now()),
            )

        report_question_progress(
            response_progress,
            stage=QuestionProgressStage.providing_response,
            status=QuestionProgressStatus.started,
            safe_message="Preparing the final response for the chat.",
        )
        completed = JobRecord.model_validate(
            running.model_copy(
                update={
                    "state": JobState.completed,
                    "updated_at": _timestamp(self.now()),
                    "lease_owner": None,
                    "lease_expires_at": None,
                    "chat_outcome": outcome,
                    "result_id": report.run_id,
                }
            ).model_dump()
        )
        exposes_answer = outcome in {
            TerminalOutcomeKind.completed,
            TerminalOutcomeKind.partial_answer,
        }
        exposes_evidence = exposes_answer or outcome == TerminalOutcomeKind.insufficient_evidence
        performance = (
            result.performance.model_copy(
                update={"queue_latency_ms": _elapsed_ms(running.created_at, running.updated_at)}
            )
            if result.performance is not None
            else None
        )
        citations = (
            self._citations(
                result.evidence_ids,
                report.corpus_generation_id,
                result.citation_passages if exposes_answer else {},
            )
            if exposes_evidence and result.evidence_ids
            else ()
        )
        answer_presentation = self._answer_presentation(result.citation_bindings, citations)
        if not exposes_answer:
            answer_presentation = None
        checkpoint_message = (
            ChatMessageView.model_validate(
                message.model_copy(update={"question": resolved_question}).model_dump()
            )
            if resolved_question is not None
            else message
        )
        partial_checkpoint = self._build_partial_checkpoint(
            message=checkpoint_message,
            completed=completed,
            result=result,
            report=report,
            citations=citations,
        )
        finished_message = ChatMessageView.model_validate(
            message.model_copy(
                update={
                    "job": completed,
                    "resolved_question": resolved_question,
                    "conversation_relationship": (
                        resolution_binding.relationship.value
                        if resolution_binding is not None
                        else None
                    ),
                    "conversation_referenced_message_count": (
                        len(resolution_binding.referenced_message_ids)
                        if resolution_binding is not None
                        else 0
                    ),
                    "conversation_resolution_digest": (
                        resolution_binding.resolution_digest
                        if resolution_binding is not None
                        else None
                    ),
                    "conversation_reuse_route": (
                        reuse_decision.route.value if reuse_decision is not None else None
                    ),
                    "conversation_reuse_predecessor_message_id": (
                        reuse_decision.predecessor_message_id
                        if reuse_decision is not None
                        else None
                    ),
                    "conversation_reuse_decision_digest": (
                        reuse_decision.decision_digest
                        if reuse_decision is not None
                        else None
                    ),
                    "request_id": result.request_id,
                    "answer_text": result.answer_text if exposes_answer else None,
                    "answer_presentation": answer_presentation,
                    "evidence_ids": result.evidence_ids if exposes_evidence else (),
                    "citations": citations,
                    "user_message": result.user_message,
                    "limitations": result.limitations,
                    "evidence_limitations": result.evidence_limitations,
                    "processing_notes": result.processing_notes,
                    "answer_shortfalls": tuple(
                        AnswerShortfallView.model_validate(item.model_dump(mode="json"))
                        for item in result.answer_shortfalls
                    ),
                    "release_checkpoint_digest": result.release_checkpoint_digest,
                    "checkpoint_recovery_decision": result.checkpoint_recovery_decision,
                    "wiki_lane_used": result.wiki_lane_used,
                    "full_corpus_search_avoided": result.full_corpus_search_avoided,
                    "wiki_admission_status": result.wiki_admission_status,
                    "wiki_revision_id": result.wiki_revision_id,
                    "corpus_generation_id": report.corpus_generation_id,
                    "wiki_generation_id": report.final_wiki_generation_id,
                    "evidence_lane_profile_id": result.evidence_lane_profile_id,
                    "candidate_lanes_ran": result.candidate_lanes_ran,
                    "exact_answer_candidate_decision": (
                        result.exact_answer_candidate_decision
                    ),
                    "exact_memory_shortcut_used": result.exact_memory_shortcut_used,
                    "exact_memory_audit": result.exact_memory_audit,
                    "wiki_contribution": result.wiki_contribution,
                    "answer_semantics_compatibility": (result.answer_semantics_compatibility),
                    "routing_safety_scope": result.routing_safety_scope,
                    "question_graph_generation_id": (report.final_question_graph_generation_id),
                    "graph_publication_status": result.graph_publication_status,
                    "answer_contract_version": result.answer_contract_version,
                    "answer_contract_digest": result.answer_contract_digest,
                    "answer_contract_review_digest": (result.answer_contract_review_digest),
                    "material_requirement_count": result.material_requirement_count,
                    "covered_requirement_count": result.covered_requirement_count,
                    "corrective_retrieval_count": result.corrective_retrieval_count,
                    "final_review_action": result.final_review_action,
                    "semantic_pipeline_profile_id": (result.semantic_pipeline_profile_id),
                    "requested_answer_detail": (
                        result.requested_answer_detail or message.requested_answer_detail
                    ),
                    "effective_answer_detail": (
                        result.effective_answer_detail
                        or message.effective_answer_detail
                        or message.requested_answer_detail
                    ),
                    "answer_detail_policy_id": result.answer_detail_policy_id,
                    "answer_detail_resolution_reason": (result.answer_detail_resolution_reason),
                    "long_form_architecture_digest": (
                        result.question_requirement_plan.long_form_architecture_digest
                        if result.question_requirement_plan is not None
                        else None
                    ),
                    "long_form_disposition": (
                        result.question_requirement_plan.long_form_architecture.disposition
                        if result.question_requirement_plan is not None
                        and result.question_requirement_plan.long_form_architecture is not None
                        else None
                    ),
                    "long_form_movement_count": (
                        len(result.question_requirement_plan.long_form_architecture.movements)
                        if result.question_requirement_plan is not None
                        and result.question_requirement_plan.long_form_architecture is not None
                        else 0
                    ),
                    **_answer_counts(result.answer_text if exposes_answer else None, len(citations)),
                    "adaptive_context_modes": result.adaptive_context_modes,
                    "expansion_predecessor_request_id": (result.expansion_predecessor_request_id),
                    "expansion_predecessor_answer_digest": (
                        result.expansion_predecessor_answer_digest
                    ),
                    "partial_continuation_route": result.partial_continuation_route,
                    "partial_continuation_predecessor_checkpoint_id": (
                        result.partial_continuation_predecessor_checkpoint_id
                    ),
                    "partial_continuation_predecessor_message_id": (
                        result.partial_continuation_predecessor_message_id
                    ),
                    "partial_continuation_reused_evidence_count": (
                        result.partial_continuation_reused_evidence_count
                    ),
                    "partial_continuation_invalidated_evidence_count": (
                        result.partial_continuation_invalidated_evidence_count
                    ),
                    "partial_continuation_rejection_reasons": (
                        result.partial_continuation_rejection_reasons
                    ),
                    "partial_continuation_checkpoint_id": (
                        partial_checkpoint.checkpoint_id if partial_checkpoint is not None else None
                    ),
                    "performance": performance,
                    "structural_recovery": result.structural_recovery,
                    "hierarchical_document_reading": (
                        HierarchicalDocumentTechnicalDetailsView.model_validate(
                            result.hierarchical_document_reading
                        )
                        if result.hierarchical_document_reading is not None
                        else None
                    ),
                }
            ).model_dump()
        )
        answer_memory = (
            SessionAnswerMemoryProjection.create(
                message=self._project_conversation_message(finished_message),
                report=report,
                result=result,
                partial_checkpoint_id=(
                    partial_checkpoint.checkpoint_id
                    if partial_checkpoint is not None
                    else None
                ),
            )
            if exposes_answer
            else None
        )
        terminal_effect = self._terminal_chat_effect(completed)
        try:
            self.database.finalize_chat(
                completed,
                finished_message,
                expected_state=JobState.running,
                event_type=event_type,
                terminal_progress=QuestionProgressUpdate(
                    stage=QuestionProgressStage.providing_response,
                    status=QuestionProgressStatus.completed,
                    safe_message="The final response is ready to display.",
                ),
                reject_if_cancellation_requested=(outcome != TerminalOutcomeKind.cancelled),
                terminal_application_effect=terminal_effect,
                partial_checkpoint=partial_checkpoint,
                answer_memory=answer_memory,
                reuse_decision=reuse_decision,
            )
        except StateConflictError:
            if self.database.has_job_event(running.job_id, "cancellation_requested"):
                return self._complete_cancelled_chat(running)
            raise
        return completed

    def _build_partial_checkpoint(
        self,
        *,
        message: ChatMessageView,
        completed: JobRecord,
        result: QuestionResult,
        report: QuestionRunReport,
        citations: tuple[CitationView, ...],
    ) -> PartialAnswerWorkingCheckpoint | None:
        """Seal reusable planning and evidence state after a partial answer closes."""

        if (
            completed.chat_outcome != TerminalOutcomeKind.partial_answer
            or result.question_requirement_plan is None
            or result.release_checkpoint_digest is None
            or result.answer_contract_version is None
            or result.answer_contract_digest is None
            or result.answer_contract_review_digest is None
            or not citations
        ):
            return None
        application: Any = getattr(self.services, "application", None)
        semantic_profile: Any = getattr(application, "semantic_pipeline_profile", None)
        integrated_profile: Any = getattr(application, "integrated_profile", None)
        retrieval_profile: Any = getattr(application, "retrieval_profile", None)
        library_namespace = getattr(application, "library_namespace", None)
        if (
            semantic_profile is None
            or integrated_profile is None
            or retrieval_profile is None
            or not isinstance(library_namespace, str)
        ):
            return None
        active_metadata = self.store.active_generation_metadata()
        if (
            active_metadata is None
            or active_metadata.generation.generation_id != report.corpus_generation_id
        ):
            return None
        generation = active_metadata.generation
        requested_detail = result.requested_answer_detail or (
            message.requested_answer_detail or AnswerDetailPreference.standard
        )
        identity = PartialContinuationIdentity(
            question_digest=text_digest(message.question),
            requested_answer_detail=requested_detail,
            library_namespace_digest=canonical_digest({"library_namespace": library_namespace}),
            access_scope_digest=canonical_digest(
                {"tenant_scope": "public", "allowed_access_scope": ["public"]}
            ),
            corpus_generation_id=generation.generation_id,
            corpus_manifest_digest=generation.manifest_digest,
            corpus_root_digest=generation.corpus_root_digest,
            application_profile_id=(
                getattr(application, "application_runtime_profile_id", None)
                or integrated_profile.profile_id
            ),
            application_profile_digest=(
                getattr(application, "application_runtime_profile_digest", None)
                or integrated_profile.profile_digest
            ),
            retrieval_profile_id=retrieval_profile.profile_id,
            evidence_lane_profile_id=result.evidence_lane_profile_id,
            semantic_profile_id=semantic_profile.profile_id,
            semantic_profile_digest=semantic_profile.profile_digest,
            integrated_profile_id=integrated_profile.profile_id,
            integrated_profile_digest=integrated_profile.profile_digest,
            answer_contract_version=result.answer_contract_version,
            answer_contract_digest=result.answer_contract_digest,
            answer_contract_review_digest=result.answer_contract_review_digest,
        )
        requirements = tuple(result.question_requirement_plan.requirements)
        requirement_by_alias = {
            f"R{index}": requirement.requirement_id
            for index, requirement in enumerate(requirements, start=1)
        }
        unresolved_requirement_ids = tuple(
            dict.fromkeys(
                requirement_by_alias[alias]
                for shortfall in result.answer_shortfalls
                for alias in shortfall.requirement_aliases
                if alias in requirement_by_alias
            )
        )
        covered_requirement_ids = (
            tuple(
                requirement.requirement_id
                for requirement in requirements
                if requirement.requirement_id not in set(unresolved_requirement_ids)
            )
            if unresolved_requirement_ids
            else ()
        )
        evidence_bindings = tuple(
            ContinuationEvidenceBinding(
                evidence_id=citation.evidence_id,
                source_leaf_id=citation.source_leaf_id,
                document_id=citation.document_id,
                content_digest=citation.content_digest,
                requirement_ids=covered_requirement_ids,
            )
            for citation in citations
        )
        predecessor: PartialAnswerWorkingCheckpoint | None = None
        if result.partial_continuation_predecessor_checkpoint_id is not None:
            try:
                predecessor = next(
                    (
                        candidate
                        for candidate in self.database.partial_answer_checkpoints(
                            identity.discovery_key
                        )
                        if candidate.checkpoint_id
                        == result.partial_continuation_predecessor_checkpoint_id
                    ),
                    None,
                )
            except (OSError, ValueError):
                return None
            if predecessor is None:
                return None
            gained_evidence = {item.evidence_id for item in evidence_bindings} - {
                item.evidence_id for item in predecessor.evidence_bindings
            }
            gained_coverage = set(covered_requirement_ids) - set(
                predecessor.covered_requirement_ids
            )
            if not gained_evidence and not gained_coverage:
                return None
            lineage_depth = predecessor.lineage_depth + 1
        else:
            lineage_depth = 1
        if lineage_depth > PARTIAL_CONTINUATION_MAXIMUM_LINEAGE_DEPTH:
            return None
        return PartialAnswerWorkingCheckpoint.create(
            checkpoint_id=f"partial-checkpoint:{self.identity()}",
            discovery_key=identity.discovery_key,
            predecessor_message_id=message.message_id,
            predecessor_request_id=result.request_id,
            predecessor_run_id=report.run_id,
            predecessor_checkpoint_digest=result.release_checkpoint_digest,
            identity=identity,
            question_plan=result.question_requirement_plan,
            evidence_bindings=evidence_bindings,
            covered_requirement_ids=covered_requirement_ids,
            unresolved_requirement_ids=unresolved_requirement_ids,
            shortfall_ids=tuple(item.shortfall_id for item in result.answer_shortfalls),
            corrective_retrieval_count=result.corrective_retrieval_count,
            lineage_depth=lineage_depth,
            created_at=completed.updated_at,
        )

    def _replace_message_job(
        self,
        job: JobRecord,
        *,
        user_message: str | None = None,
    ) -> None:
        assert job.message_id is not None
        message = self.database.get_message(job.message_id)
        updates: dict[str, object] = {"job": job}
        if user_message is not None:
            updates["user_message"] = user_message
        updated = ChatMessageView.model_validate(message.model_copy(update=updates).model_dump())
        self.database.replace_message(updated)

    def _citations(
        self,
        evidence_ids: tuple[str, ...],
        corpus_generation_id: str,
        passages: Mapping[str, QuestionCitationPassage | None] | None = None,
    ) -> tuple[CitationView, ...]:
        projection = self.store.load_citation_projection(corpus_generation_id)
        citations = tuple(
            CitationView(**entry.model_dump(mode="json"), current=True)
            for entry in projection.resolve(evidence_ids)
        )
        if not passages:
            return citations
        sources = self._citation_sources(
            corpus_generation_id,
            tuple(
                citation for citation in citations
                if (passage := passages.get(citation.evidence_id)) is not None
                and (passage.ranges or passage.reviewed_context_range)
                and passage.content_digest == citation.content_digest
            ),
        )
        presented: list[CitationView] = []
        for citation in citations:
            if citation.evidence_id not in passages:
                presented.append(citation)
                continue
            passage = passages[citation.evidence_id]
            source = sources.get(citation.source_leaf_id)
            if (
                passage is not None and source is not None
                and source.document_id == citation.document_id
                and source.page_index == citation.page_index
                and source.content_digest == citation.content_digest == passage.content_digest
                and text_digest(source.text) == citation.content_digest
                and (not passage.ranges or passage.ranges[-1][1] <= len(source.text))
            ):
                excerpt = render_citation_windows(source.text, passage.ranges)
                if len(excerpt) <= 4_000:
                    presented.append(render_citation(
                        citation, source.text, passage.ranges,
                        reviewed_range=passage.reviewed_context_range,
                    ))
                    continue
            presented.append(citation.model_copy(update={
                "excerpt": PASSAGE_UNAVAILABLE, "passage_unavailable": True,
            }))
        return tuple(presented)

    def _citation_sources(
        self, generation_id: str, citations: tuple[CitationView, ...],
    ) -> dict[str, IndexedLeaf]:
        if not citations:
            return {}
        resolved: dict[str, IndexedLeaf] = {}
        try:
            snapshot = self.store.active_snapshot()
            if snapshot is None or snapshot.generation.generation_id != generation_id:
                snapshot = self.store.load_snapshot(generation_id)
            document_ids = {citation.document_id for citation in citations}
            leaf_ids = {citation.source_leaf_id for citation in citations}
            leaves = tuple(leaf for leaf in snapshot.leaves if leaf.document_id in document_ids)
            resolved.update(
                (leaf.leaf_id, leaf)
                for leaf in reconstruct_retrieval_evidence(leaves)
                if leaf.leaf_id in leaf_ids
            )
            if resolved.keys() != leaf_ids:
                unresolved_documents = frozenset(
                    citation.document_id for citation in citations
                    if citation.source_leaf_id not in resolved
                )
                bundles = self.store.load_paragraph_bundles(
                    snapshot, document_ids=unresolved_documents,
                )
                resolved.update(
                    (leaf.leaf_id, leaf)
                    for leaf in paragraph_evidence_leaves(leaves, bundles)
                    if leaf.leaf_id in leaf_ids
                )
        except (KeyError, OSError, ValueError):
            LOGGER.warning("Could not authenticate the corpus citation sources", exc_info=True)
        return resolved

    @staticmethod
    def _answer_presentation(
        bindings: tuple[QuestionCitationBinding, ...],
        citations: tuple[CitationView, ...],
    ) -> QuestionAnswerPresentation | None:
        if not bindings or not all(binding.unit_text is not None for binding in bindings):
            return None
        return build_question_answer_presentation(
            bindings=bindings,
            sources=tuple(
                CitationPresentationSource(
                    evidence_id=citation.evidence_id,
                    document_id=citation.document_id,
                    document_name=citation.document_name,
                    page_index=citation.page_index,
                    source_leaf_id=citation.source_leaf_id,
                    saved_project_version_id=(
                        citation.saved_project.version_id if citation.saved_project is not None else None
                    ),
                )
                for citation in citations
            ),
        )

    def revalidate_message_sources(self, message: ChatMessageView) -> ChatMessageView:
        """Project current-source status without changing the durable answer record."""

        return self.revalidate_messages_sources((message,))[0]

    def present_session(self, session: ChatSessionView) -> ChatSessionView:
        """Present current or historical chat without cross-body source validation."""

        with self.body_operation():
            active, body_id, instance_id, label = self._record_presentation_context(
                "chat_session",
                session.session_id,
            )
            messages = (
                self.revalidate_messages_sources(session.messages)
                if active
                else self._mark_historical_messages(session.messages)
            )
            messages = tuple(
                message.model_copy(
                    update={
                        "originating_body_id": body_id,
                        "originating_working_instance_id": instance_id,
                        "originating_body_label": label,
                        "active_body_context": active,
                    }
                )
                for message in messages
            )
            return ChatSessionView.model_validate(
                session.model_copy(
                    update={
                        "originating_body_id": body_id,
                        "originating_working_instance_id": instance_id,
                        "originating_body_label": label,
                        "active": active,
                        "read_only": not active,
                        "messages": messages,
                    }
                ).model_dump()
            )

    def present_message(self, message: ChatMessageView) -> ChatMessageView:
        """Present one message without resolving historical citations in another body."""

        with self.body_operation():
            active, body_id, instance_id, label = self._record_presentation_context(
                "chat_message",
                message.message_id,
            )
            projected = (
                self.revalidate_message_sources(message)
                if active
                else self._mark_historical_messages((message,))[0]
            )
            return ChatMessageView.model_validate(
                projected.model_copy(
                    update={
                        "originating_body_id": body_id,
                        "originating_working_instance_id": instance_id,
                        "originating_body_label": label,
                        "active_body_context": active,
                    }
                ).model_dump()
            )

    def _record_presentation_context(
        self,
        record_kind: str,
        record_id: str,
    ) -> tuple[bool, str | None, str | None, str]:
        projection = self.database.get_operational_body_binding(record_kind, record_id)
        binding = projection.binding
        current = self._current_body_binding()
        active = (
            binding is not None
            and current is not None
            and binding.body_id == current.body_id
            and binding.working_instance_id == current.working_instance_id
        )
        body_id = binding.body_id if binding is not None else None
        instance_id = binding.working_instance_id if binding is not None else None
        label = (
            self.database.knowledge_body_display_name(body_id) or body_id
            if body_id is not None
            else "Historical body (identity unavailable)"
        )
        return active, body_id, instance_id, label

    def _mark_historical_messages(
        self,
        messages: Sequence[ChatMessageView],
    ) -> tuple[ChatMessageView, ...]:
        availability: dict[SavedProjectVersion, bool] = {}
        return tuple(
            ChatMessageView.model_validate(
                message.model_copy(
                    update={
                        "active_body_context": False,
                        "citations": tuple(
                            citation.model_copy(update={"current": False})
                            for citation in message.citations
                        ),
                    }
                ).model_dump()
            )
            if message.project_scope is None else self._project_saved_citation_availability(message, availability)
            for message in messages
        )

    def _project_saved_citation_availability(
        self, message: ChatMessageView, availability: dict[SavedProjectVersion, bool],
    ) -> ChatMessageView:
        from super_rag.ragi.saved_project_search import legacy_saved_citation_bindings

        presentation = message.answer_presentation
        if presentation is None and message.answer_text and message.citations:
            try:
                bindings = legacy_saved_citation_bindings(message.answer_text, message.citations)
                presentation = self._answer_presentation(bindings, message.citations)
            except ValueError:
                # A historical format without exact bindings retains its original display.
                pass

        # Saved citations keep their original identities even after archive or switch.
        # Resolve availability once per cited version in this response.
        for citation in message.citations:
            project = citation.saved_project
            if project is None or project in availability:
                continue
            binding = self.database.chat_source_binding(message.message_id)
            if (binding and binding.working and binding.working.project_id == project.project_id
                    and binding.working.as_project(project).manifest_digest == project.manifest_digest):
                try:
                    binding.working.verify(
                        self.knowledge_bodies, self.store, paused=self.active_topic_paused.is_set()
                    )
                    availability[project] = (
                        binding.scope == message.project_scope and project in binding.scope.projects
                    )
                except (OSError, ValueError, RuntimeError):
                    availability[project] = False
                continue
            path = self.knowledge_bodies._package_path(project.project_id, project.version_id)
            try:
                if path.resolve(strict=True) != path:
                    raise ValueError("saved project resolves through a symbolic link")
                lineage = self.knowledge_bodies.package_storage_lineage_metadata(path)
                _, manifest = lineage[0]
                availability[project] = (
                    manifest.digest == project.manifest_digest
                    and manifest.corpus_generation_id == project.corpus_generation_id
                    and all(package.resolve(strict=True) == package for package, _ in lineage)
                )
            except (OSError, ValueError, RuntimeError):
                availability[project] = False
        return message.model_copy(update={
            "answer_presentation": presentation,
            "citations": tuple(
                citation.model_copy(update={
                    "current": citation.saved_project is not None and availability.get(citation.saved_project, False),
                })
                for citation in message.citations
            ),
        })

    def revalidate_messages_sources(
        self,
        messages: Sequence[ChatMessageView],
    ) -> tuple[ChatMessageView, ...]:
        """Project current-source status for messages using one corpus index."""

        availability: dict[SavedProjectVersion, bool] = {}
        if not any(message.citations and message.project_scope is None for message in messages):
            return tuple(
                self._project_saved_citation_availability(message, availability)
                if message.project_scope is not None else message
                for message in messages
            )
        try:
            active_metadata = self.store.active_generation_metadata()
        except (OSError, ValueError):
            active_metadata = None
        if active_metadata is None:
            active_generation_id = None
        else:
            active_generation_id = active_metadata.generation.generation_id
        needs_digest_index = any(
            message.citations
            and message.project_scope is None
            and message.corpus_generation_id != active_generation_id
            for message in messages
        )
        current_digests: dict[str, str] = {}
        if active_generation_id is not None and needs_digest_index:
            try:
                active_projection = self.store.active_citation_projection()
            except (OSError, ValueError):
                active_projection = None
            if active_projection is not None:
                _generation_id, projection = active_projection
                current_digests = projection.source_digest_by_leaf_id()
        return tuple(
            ChatMessageView.model_validate(
                message.model_copy(
                    update={
                        "citations": tuple(
                            citation.model_copy(
                                update={
                                    "current": (
                                        (
                                            active_generation_id is not None
                                            and message.corpus_generation_id == active_generation_id
                                        )
                                        or (
                                            current_digests.get(citation.source_leaf_id)
                                            == citation.content_digest
                                        )
                                    )
                                }
                            )
                            for citation in message.citations
                        )
                    }
                ).model_dump()
            )
            if message.project_scope is None else self._project_saved_citation_availability(message, availability)
            for message in messages
        )


def _answer_counts(answer_text: str | None, citations: int) -> dict[str, int]:
    """Count the released answer, excluding sources displayed for inspection only."""
    text = answer_text or ""
    return {
        "answer_character_count": len(text),
        "answer_word_count": len(text.split()),
        "answer_paragraph_count": sum(bool(p.strip()) for p in text.split("\n\n")),
        "answer_heading_count": sum(line.lstrip().startswith("#") for line in text.splitlines()),
        "answer_citation_count": citations if text else 0,
    }


def _wiki_title(question: str) -> str:
    normalized = " ".join(question.split())
    return normalized if len(normalized) <= 500 else normalized[:497].rstrip() + "..."


def _handler_accepts_progress(handler: Callable[..., object]) -> bool:
    try:
        inspect.signature(handler).bind_partial(None, None, None)
    except (TypeError, ValueError):
        return False
    return True


def _initial_index_stage(kind: JobKind) -> PreparationProgressStage | None:
    return {
        JobKind.paragraph_lexical_index: PreparationProgressStage.indexing_paragraphs,
        JobKind.dense_index: PreparationProgressStage.inventorying_passages,
        JobKind.internal_reference_projection: PreparationProgressStage.mapping_references,
    }.get(kind)


def _final_index_stage(kind: JobKind) -> PreparationProgressStage | None:
    return {
        JobKind.paragraph_lexical_index: PreparationProgressStage.finalizing_lexical_index,
        JobKind.dense_index: PreparationProgressStage.finalizing_dense_index,
        JobKind.internal_reference_projection: PreparationProgressStage.finalizing_reference_map,
    }.get(kind)


def _run_id(job: JobRecord) -> str:
    return f"ragi-run:{job.job_id}:{job.attempt_count}"


def _timestamp(value: datetime) -> str:
    if value.tzinfo is None:
        raise ValueError("RAGI clock must return timezone-aware values")
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _elapsed_ms(started_at: str, completed_at: str) -> float:
    start = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
    completed = datetime.fromisoformat(completed_at.replace("Z", "+00:00"))
    return max(0.0, (completed - start).total_seconds() * 1_000)


__all__ = ["LibraryServices", "RagiRuntime"]
