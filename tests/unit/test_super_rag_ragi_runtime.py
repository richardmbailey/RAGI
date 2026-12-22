"""Worker-lane tests joining RAGI jobs to document-library services."""

from __future__ import annotations

import shutil
import sqlite3
import warnings
from collections.abc import Callable
from datetime import UTC, datetime
from io import BytesIO
from itertools import count
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep
from types import SimpleNamespace

import pytest

from super_rag.ingestion.isolation import ReconstructionEnvironmentUnavailableError
from super_rag.ingestion.progress import (
    DocumentPreparationStage,
    DocumentPreparationUnit,
    DocumentPreparationUpdate,
)
from super_rag.library.application_profiles import (
    SELECTED_LEARNED_HYBRID_APPLICATION_PROFILE_ID,
    application_runtime_profile_by_id,
    integrated_profile_for_application,
)
from super_rag.library.citation_projection import build_citation_projection
from super_rag.library.contracts import (
    InboxRunReport,
    IngestReceipt,
    IngestStatus,
    QuestionAnswerShortfall,
    QuestionCitationBinding,
    QuestionPerformanceObservation,
    QuestionResult,
    QuestionRunReport,
    QuestionSessionResult,
    QuestionSpec,
    QuestionStructuralRecoveryObservation,
)
from super_rag.library.provider import (
    library_retrieval_profile_by_id,
    paragraph_evidence_leaves,
    reconstruct_retrieval_evidence,
)
from super_rag.library.services import DocumentLibraryServices
from super_rag.library.store import DocumentLibraryStore
from super_rag.library.workflow import DocumentLibraryApplication
from super_rag.ragi.contracts import (
    PASSAGE_UNAVAILABLE,
    AnswerShortfallView,
    ChatMessageView,
    HierarchicalDocumentTechnicalDetailsView,
    JobKind,
    JobRecord,
    JobState,
    TerminalOutcomeKind,
)
from super_rag.ragi.database import (
    IdempotencyConflictError,
    RagiDatabase,
    StateConflictError,
)
from super_rag.ragi.knowledge_body import (
    KnowledgeBodyStore,
    build_active_body_closure,
    make_active_pointer,
    new_body_id,
    new_body_instance_id,
)
from super_rag.ragi.reconcile import RagiReconciler
from super_rag.ragi.runtime import RagiRuntime
from super_rag.ragi.supervisor import RagiSupervisor
from super_rag.ragi.uploads import UploadManager
from super_rag.retrieval.answer_detail import AnswerDetailPreference
from super_rag.retrieval.contracts import (
    AnswerRequirement,
    CitationDecision,
    QuestionRequirementPlan,
    RequirementKind,
    canonical_digest,
    canonical_json_bytes,
    text_digest,
)
from super_rag.retrieval.semantic_answer_slice import (
    CheckpointRecoveryAction,
    CheckpointRecoveryDecision,
    CheckpointRecoveryFailureCategory,
    CheckpointRecoveryReason,
    CheckpointRecoveryStage,
)
from super_rag.runtime.progress import (
    QuestionProgressCallback,
    QuestionProgressStage,
    QuestionProgressStatus,
    QuestionProgressUpdate,
)
from super_rag.semantic.durability import (
    ApplicationEffectState,
    DurableQuestionExecution,
    DurableQuestionExecutionState,
    make_question_execution_id,
)
from super_rag.semantic.profiles import semantic_pipeline_profile_by_id
from super_rag.wiki.contracts import (
    AnswerSemanticsCompatibilityIdentity,
    ExactAnswerCandidateDecision,
    ExactAnswerCandidateOutcome,
    ExactAnswerCandidateReason,
    ExactMemoryAudit,
    WikiKnowledgeBodyComponentRoots,
    WikiKnowledgeBodyProvenance,
)
from super_rag.wiki.routing_contracts import RoutingSafetyScope
from super_rag.wiki.store import WikiStore
from tests.unit.test_super_rag_document_library import (
    SOURCE,
    _Clock,
    _FixtureReconstructor,
)


class _Services:
    def __init__(self, *, corpus_generation_id: str, evidence_id: str) -> None:
        self.ingested: list[Path] = []
        self.questions: list[QuestionSpec] = []
        self.corpus_generation_id = corpus_generation_id
        self.evidence_id = evidence_id
        self.terminal_outcome = TerminalOutcomeKind.completed
        self.answer_text = "A supported answer [paper.pdf, page 1, text]."
        self.clean_answer_unit = "A supported answer."
        self.user_message: str | None = None
        self.evidence_ids = (evidence_id,)
        self.limitations: tuple[str, ...] = ()
        self.answer_shortfalls: tuple[QuestionAnswerShortfall, ...] = ()
        self.structural_recovery: QuestionStructuralRecoveryObservation | None = None
        self.question_requirement_plan: QuestionRequirementPlan | None = None
        self.release_checkpoint_digest: str | None = None
        self.checkpoint_recovery_decision: CheckpointRecoveryDecision | None = None
        self.exact_memory_shortcut_used = False
        self.exact_answer_candidate_decision: ExactAnswerCandidateDecision | None = None
        self.answer_semantics_compatibility: AnswerSemanticsCompatibilityIdentity | None = None
        self.exact_memory_audit: ExactMemoryAudit | None = None
        self.routing_safety_scope: RoutingSafetyScope | None = None
        self.hierarchical_document_reading: HierarchicalDocumentTechnicalDetailsView | None = None

    def ingest_document(
        self,
        source: Path,
        *,
        run_id: str,
        original_name: str | None = None,
    ) -> InboxRunReport:
        del original_name
        self.ingested.append(source)
        source.unlink()
        return InboxRunReport(
            run_id=run_id,
            started_at="2026-07-28T12:00:00Z",
            completed_at="2026-07-28T12:00:01Z",
            receipts=(
                IngestReceipt(
                    receipt_id="receipt:one",
                    source_name=source.name,
                    raw_digest=f"sha256:{'a' * 64}",
                    status=IngestStatus.ingested,
                    processed_at="2026-07-28T12:00:01Z",
                    archived_relative_path="filestore/originals/accepted/one.pdf",
                    document_id="document:one",
                    corpus_generation_id="corpus:one",
                ),
            ),
            active_generation_id="corpus:one",
        )

    def answer_question(
        self,
        question: QuestionSpec,
        *,
        session_id: str,
        run_id: str,
        progress: QuestionProgressCallback | None = None,
        cancellation=None,
    ) -> QuestionRunReport:
        del cancellation
        self.questions.append(question)
        if progress is not None:
            progress(
                QuestionProgressUpdate(
                    stage=QuestionProgressStage.searching_documents,
                    status=QuestionProgressStatus.started,
                    safe_message="Searching paragraph chunks in the active corpus.",
                )
            )
            progress(
                QuestionProgressUpdate(
                    stage=QuestionProgressStage.searching_documents,
                    status=QuestionProgressStatus.completed,
                    safe_message="Found 3 candidate passages in the active corpus.",
                )
            )
        return QuestionRunReport(
            run_id=run_id,
            plan_id="plan:one",
            corpus_generation_id=self.corpus_generation_id,
            started_at="2026-07-28T12:00:00Z",
            completed_at="2026-07-28T12:00:01Z",
            sessions=(
                QuestionSessionResult(
                    session_id=session_id,
                    questions=(
                        QuestionResult(
                            question_id=question.question_id,
                            request_id="request:one",
                            terminal_outcome=self.terminal_outcome.value,
                            answer_text=self.answer_text,
                            evidence_ids=self.evidence_ids,
                            citation_bindings=(
                                (
                                    QuestionCitationBinding(
                                        unit_index=0,
                                        unit_text=self.clean_answer_unit,
                                        unit_digest=text_digest(self.clean_answer_unit),
                                        evidence_ids=self.evidence_ids,
                                    ),
                                )
                                if self.evidence_ids
                                else ()
                            ),
                            wiki_lane_used=False,
                            full_corpus_search_avoided=False,
                            expected_terms_passed=None,
                            wiki_admission_status="accepted",
                            wiki_revision_id="wiki-revision:one",
                            user_message=self.user_message,
                            limitations=self.limitations,
                            answer_shortfalls=self.answer_shortfalls,
                            release_checkpoint_digest=self.release_checkpoint_digest,
                            checkpoint_recovery_decision=self.checkpoint_recovery_decision,
                            exact_answer_candidate_decision=(
                                self.exact_answer_candidate_decision
                            ),
                            exact_memory_shortcut_used=self.exact_memory_shortcut_used,
                            exact_memory_audit=self.exact_memory_audit,
                            answer_semantics_compatibility=(
                                self.answer_semantics_compatibility
                            ),
                            routing_safety_scope=self.routing_safety_scope,
                            hierarchical_document_reading=(
                                self.hierarchical_document_reading.model_dump(mode="python")
                                if self.hierarchical_document_reading is not None
                                else None
                            ),
                            question_requirement_plan_id=(
                                self.question_requirement_plan.plan_id
                                if self.question_requirement_plan is not None
                                else None
                            ),
                            question_requirement_plan=self.question_requirement_plan,
                            requirement_ids=(
                                tuple(
                                    item.requirement_id
                                    for item in self.question_requirement_plan.requirements
                                )
                                if self.question_requirement_plan is not None
                                else ()
                            ),
                            answer_contract_version=(
                                self.question_requirement_plan.answer_contract_version
                                if self.question_requirement_plan is not None
                                else None
                            ),
                            answer_contract_digest=(
                                self.question_requirement_plan.answer_contract_digest
                                if self.question_requirement_plan is not None
                                else None
                            ),
                            answer_contract_review_digest=(
                                self.question_requirement_plan.answer_contract_review_digest
                                if self.question_requirement_plan is not None
                                else None
                            ),
                            material_requirement_count=(
                                len(self.question_requirement_plan.requirements)
                                if self.question_requirement_plan is not None
                                else 0
                            ),
                            covered_requirement_count=(
                                1 if self.question_requirement_plan is not None else 0
                            ),
                            semantic_pipeline_profile_id=(
                                getattr(
                                    getattr(self, "application", None),
                                    "semantic_pipeline_profile",
                                    None,
                                ).profile_id
                                if getattr(
                                    getattr(self, "application", None),
                                    "semantic_pipeline_profile",
                                    None,
                                ) is not None
                                else None
                            ),
                            requested_answer_detail=question.answer_detail_preference,
                            effective_answer_detail=question.answer_detail_preference,
                            partial_continuation_route=(
                                "continued"
                                if question.partial_continuation_checkpoint is not None
                                else "fresh"
                            ),
                            partial_continuation_predecessor_checkpoint_id=(
                                question.partial_continuation_checkpoint.checkpoint_id
                                if question.partial_continuation_checkpoint is not None
                                else None
                            ),
                            partial_continuation_predecessor_message_id=(
                                question.partial_continuation_checkpoint.predecessor_message_id
                                if question.partial_continuation_checkpoint is not None
                                else None
                            ),
                            partial_continuation_reused_evidence_count=(
                                len(question.partial_continuation_checkpoint.evidence_bindings)
                                if question.partial_continuation_checkpoint is not None
                                else 0
                            ),
                            partial_continuation_rejection_reasons=(
                                question.partial_continuation_rejection_reasons
                            ),
                            performance=QuestionPerformanceObservation(
                                total_latency_ms=12.0,
                                time_to_first_evidence_ms=2.0,
                                stage_latency_ms={"fresh_retrieval": 2.0},
                                retrieval_calls=1,
                                model_calls=0,
                                context_chars=120,
                                index_build_ms=3.0,
                                index_cache_hit=False,
                                dense_index_built=False,
                            ),
                            structural_recovery=self.structural_recovery,
                        ),
                    ),
                ),
            ),
            final_wiki_generation_id="wiki-generation:one",
        )


class _ProgressServices(_Services):
    def ingest_document(
        self,
        source: Path,
        *,
        run_id: str,
        original_name: str | None = None,
        progress: Callable[[DocumentPreparationUpdate], None] | None = None,
    ) -> InboxRunReport:
        if progress is not None:
            progress(
                DocumentPreparationUpdate(
                    run_id=f"{run_id}:document:0",
                    stage=DocumentPreparationStage.reading_pages,
                    completed_units=1,
                    total_units=2,
                    unit=DocumentPreparationUnit.pages,
                )
            )
            sleep(0.05)
            progress(
                DocumentPreparationUpdate(
                    run_id=f"{run_id}:document:0",
                    stage=DocumentPreparationStage.reading_pages,
                    completed_units=2,
                    total_units=2,
                    unit=DocumentPreparationUnit.pages,
                )
            )
        return super().ingest_document(
            source,
            run_id=run_id,
            original_name=original_name,
        )


def _runtime(
    tmp_path: Path,
    *,
    learned_preparation: Callable[[str], None] | None = None,
) -> tuple[RagiRuntime, UploadManager, _Services]:
    root = tmp_path / "library"
    database = RagiDatabase(root)
    bodies = KnowledgeBodyStore(root)
    bodies.active_body_root.mkdir(parents=True)
    store = DocumentLibraryStore(bodies.active_body_root)
    store.initialize()
    empty_closure = build_active_body_closure(bodies.active_body_root)
    bodies.bootstrap_active_pointer(
        make_active_pointer(
            body_id=new_body_id(),
            working_instance_id=new_body_instance_id(),
            active_epoch=1,
            mutation_sequence=0,
            component_roots=empty_closure.component_roots,
            body_root_digest=empty_closure.root_digest,
            activated_at="2026-07-28T11:59:00Z",
        )
    )
    application = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(),
        now=_Clock(),
    )
    application.initialize()
    shutil.copyfile(SOURCE, store.inbox / "citation-source.pdf")
    application.process_inbox(run_id="runtime-fixture:corpus")
    snapshot = store.active_snapshot()
    assert snapshot is not None
    leaf = snapshot.leaves[0]
    services = _Services(
        corpus_generation_id=snapshot.generation.generation_id,
        evidence_id=f"source-leaf:{leaf.leaf_id.removeprefix('leaf:')}",
    )
    identities = count(1)
    runtime = RagiRuntime(
        root,
        database,
        services,  # type: ignore[arg-type]
        now=lambda: datetime(2026, 7, 28, 12, 0, tzinfo=UTC),
        identity=lambda: f"runtime-identity-{next(identities)}",
        learned_preparation=learned_preparation,
    )
    manager = UploadManager(
        root,
        database,
        now=lambda: datetime(2026, 7, 28, 12, 0, tzinfo=UTC),
        identity=lambda: "upload-identity",
    )
    return runtime, manager, services


def test_runtime_reuses_the_durable_saved_topic_registry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "durable-registry"
    database = RagiDatabase(root)

    def reject_registry_rebuild(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("runtime startup must not rebuild durable topic projections")

    monkeypatch.setattr(
        database,
        "rebuild_knowledge_body_package_projections",
        reject_registry_rebuild,
    )

    RagiRuntime(root, database, SimpleNamespace())  # type: ignore[arg-type]


def test_ingestion_lane_completes_with_separate_domain_outcome(tmp_path: Path) -> None:
    runtime, manager, services = _runtime(tmp_path)
    with runtime.body_operation():
        admitted = manager.admit_stream(
            "paper.pdf",
            BytesIO(b"%PDF-1.4\nfixture\n%%EOF"),
            idempotency_key="upload:one",
        )

    completed = runtime.process_one(JobKind.ingestion)

    assert completed is not None
    assert completed.state == JobState.completed
    assert completed.ingestion_outcome is not None
    assert completed.ingestion_outcome.value == "ingested"
    assert completed.result_id == "receipt:one"
    assert services.ingested == [manager.library_root / admitted.upload.admitted_relative_path]
    assert [event.event_type for event in manager.database.events_after(0)] == [
        "queued",
        "leased",
        "running",
        "completed",
    ]


def test_ingestion_completion_retries_transient_database_contention(tmp_path: Path) -> None:
    runtime, manager, _services = _runtime(tmp_path)
    with runtime.body_operation():
        manager.admit_stream(
            "paper.pdf",
            BytesIO(b"%PDF-1.4\nfixture\n%%EOF"),
            idempotency_key="upload:completion-contention",
        )
    original_bind = runtime.database.bind_related_operational_record
    attempts = 0

    def transient_bind(**kwargs: str):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise sqlite3.OperationalError("database is locked")
        return original_bind(**kwargs)

    runtime.database.bind_related_operational_record = transient_bind  # type: ignore[method-assign]

    completed = runtime.process_one(JobKind.ingestion)

    assert completed is not None and completed.state == JobState.completed
    assert completed.ingestion_outcome is not None
    assert completed.ingestion_outcome.value == "ingested"
    assert attempts == 2


def test_ingestion_job_lease_covers_corpus_publication(tmp_path: Path) -> None:
    runtime, manager, _services = _runtime(tmp_path)
    with runtime.body_operation():
        manager.admit_stream(
            "paper.pdf",
            BytesIO(b"%PDF-1.4\nfixture\n%%EOF"),
            idempotency_key="upload:lease-duration",
        )
    observed: dict[str, str] = {}
    original_claim = runtime.database.claim_next_job

    def observing_claim(
        kind: JobKind,
        *,
        owner: str,
        now: str,
        lease_expires_at: str,
        saved_topic_only: bool = False,
    ) -> JobRecord | None:
        observed["now"] = now
        observed["lease_expires_at"] = lease_expires_at
        return original_claim(
            kind,
            owner=owner,
            now=now,
            lease_expires_at=lease_expires_at,
            saved_topic_only=saved_topic_only,
        )

    runtime.database.claim_next_job = observing_claim  # type: ignore[method-assign]

    completed = runtime.process_one(JobKind.ingestion)

    assert completed is not None and completed.state == JobState.completed
    assert observed == {
        "now": "2026-07-28T12:00:00Z",
        "lease_expires_at": "2026-07-28T12:30:00Z",
    }


def test_ingestion_lane_persists_page_progress_and_completes_atomically(
    tmp_path: Path,
) -> None:
    runtime, manager, original_services = _runtime(tmp_path)
    services = _ProgressServices(
        corpus_generation_id=original_services.corpus_generation_id,
        evidence_id=original_services.evidence_id,
    )
    runtime.services = services
    with runtime.body_operation():
        manager.admit_stream(
            "multi-page.pdf",
            BytesIO(b"%PDF-1.4\nfixture\n%%EOF"),
            idempotency_key="upload:progress",
        )

    completed = runtime.process_one(JobKind.ingestion)

    assert completed is not None
    progress = runtime.database.get_job_progress(completed.job_id)
    assert progress is not None
    assert progress.status.value == "completed"
    assert progress.stage.value == "finalizing_ingestion"
    assert progress.percent == 100
    progress_events = [
        event.preparation_progress
        for event in runtime.database.events_for_job(completed.job_id)
        if event.preparation_progress is not None
    ]
    assert any(item.stage.value == "reading_pages" for item in progress_events)
    assert progress_events[-1] == progress


def test_chat_job_lease_covers_the_bounded_semantic_workflow(tmp_path: Path) -> None:
    runtime, _manager, _services = _runtime(tmp_path)
    session = runtime.create_session()
    runtime.submit_question(
        session.session_id,
        "What does the source say?",
        idempotency_key="question:lease-duration",
    )
    observed: dict[str, str] = {}
    original_claim = runtime.database.claim_next_job

    def observing_claim(
        kind: JobKind,
        *,
        owner: str,
        now: str,
        lease_expires_at: str,
        saved_topic_only: bool = False,
    ) -> JobRecord | None:
        observed["now"] = now
        observed["lease_expires_at"] = lease_expires_at
        return original_claim(
            kind,
            owner=owner,
            now=now,
            lease_expires_at=lease_expires_at,
            saved_topic_only=saved_topic_only,
        )

    runtime.database.claim_next_job = observing_claim  # type: ignore[method-assign]

    completed = runtime.process_one(JobKind.chat)

    assert completed is not None and completed.state == JobState.completed
    assert observed == {
        "now": "2026-07-28T12:00:00Z",
        "lease_expires_at": "2026-07-28T12:30:00Z",
    }


def test_chat_message_projects_hierarchical_document_execution_details(tmp_path: Path) -> None:
    runtime, _manager, services = _runtime(tmp_path)
    services.hierarchical_document_reading = HierarchicalDocumentTechnicalDetailsView(
        execution_trace_digest="sha256:" + "a" * 64,
        disposition="answer_complete",
        reason_code="routed_complete_reading_admitted",
        accounting_disposition="conservative_upper_bound",
        input_scope_complete=True,
        document_count=1,
        scope_count=1,
        source_unit_count=3,
        admitted_input_tokens=120,
        disclosed_source_characters=480,
        checkpoint_count=1,
        finding_count=2,
        expected_scope_count=1,
        successful_scope_count=1,
        validated_finding_count=2,
    )
    session = runtime.create_session()
    submitted = runtime.submit_question(
        session.session_id,
        "What does the complete document say?",
        idempotency_key="question:hierarchical-details",
    )

    runtime.process_one(JobKind.chat)

    message = runtime.database.get_message(submitted.message_id)
    assert message.hierarchical_document_reading == services.hierarchical_document_reading


def test_active_body_ingestion_reads_operational_inbox_and_mutates_body_owned_corpus(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library"
    bodies = KnowledgeBodyStore(root)
    body_store = DocumentLibraryStore(bodies.active_body_root)
    body_store.initialize()
    closure = build_active_body_closure(bodies.active_body_root)
    pointer = make_active_pointer(
        body_id=new_body_id(),
        working_instance_id=new_body_instance_id(),
        active_epoch=1,
        mutation_sequence=0,
        component_roots=closure.component_roots,
        body_root_digest=closure.root_digest,
        activated_at="2026-07-28T12:00:00Z",
    )
    bodies.bootstrap_active_pointer(pointer)

    def provenance() -> WikiKnowledgeBodyProvenance:
        active = bodies.read_active_pointer()
        assert active is not None
        roots = active.component_roots
        return WikiKnowledgeBodyProvenance(
            body_id=active.body_id,
            working_instance_id=active.working_instance_id,
            base_saved_body_version_id=active.base_saved_body_version_id,
            parent_version_id=active.parent_version_id,
            active_epoch=active.active_epoch,
            mutation_sequence=active.mutation_sequence,
            component_roots=WikiKnowledgeBodyComponentRoots(
                corpus=roots.corpus,
                sources=roots.sources,
                retrieval_artifacts=roots.retrieval_artifacts,
                wiki=roots.wiki,
                question_graph=roots.question_graph,
                sealed_provenance=roots.sealed_provenance,
            ),
        )

    application = DocumentLibraryApplication(
        body_store,
        reconstructor=_FixtureReconstructor(),
        now=_Clock(),
        logical_body_id=pointer.body_id,
        knowledge_body_provenance_provider=provenance,
    )
    application.initialize()
    database = RagiDatabase(root)
    runtime = RagiRuntime(
        root,
        database,
        DocumentLibraryServices(application),
        now=lambda: datetime(2026, 7, 28, 12, 0, tzinfo=UTC),
        identity=lambda: "active-ingestion-runtime",
    )
    manager = UploadManager(
        root,
        database,
        now=lambda: datetime(2026, 7, 28, 12, 0, tzinfo=UTC),
        identity=lambda: "active-ingestion-upload",
    )
    with runtime.body_operation():
        admitted = manager.admit_stream(
            "source.pdf",
            BytesIO(SOURCE.read_bytes()),
            idempotency_key="active-ingestion",
        )

    completed = runtime.process_one(JobKind.ingestion)

    assert completed is not None
    assert completed.state == JobState.completed, completed.model_dump(mode="json")
    assert (root / admitted.upload.admitted_relative_path).exists() is False
    snapshot = body_store.active_snapshot()
    assert snapshot is not None
    assert snapshot.documents
    assert any(path.is_file() for path in body_store.originals.rglob("*"))
    updated = bodies.read_active_pointer()
    assert updated is not None
    assert updated.mutation_sequence > pointer.mutation_sequence
    assert updated.component_roots.corpus != pointer.component_roots.corpus
    assert database.get_operational_body_binding(
        "ingestion_receipt", completed.result_id or ""
    ).binding == pointer.binding

    session = runtime.create_session()
    runtime.submit_question(
        session.session_id,
        "What is the synthetic source entry?",
        idempotency_key="active-body-question",
    )
    answered = runtime.process_one(JobKind.chat)

    assert answered is not None
    assert answered.state == JobState.completed, answered.model_dump(mode="json")
    wiki = WikiStore(body_store.wiki_root)
    assert wiki.active_generation_id() is not None
    assert any(path.is_file() for path in body_store.sealed_wiki_audit_root.rglob("*.json"))
    published_closure = build_active_body_closure(bodies.active_body_root)
    assert published_closure.component_roots.wiki != closure.component_roots.wiki
    assert (
        published_closure.component_roots.sealed_provenance
        != closure.component_roots.sealed_provenance
    )


def test_ingestion_completion_automatically_starts_generation_preparation(
    tmp_path: Path,
) -> None:
    observed: list[tuple[str, JobState]] = []
    runtime: RagiRuntime

    def prepare(generation_id: str) -> None:
        ingestion = runtime.database.list_jobs(kind=JobKind.ingestion)[0]
        observed.append((generation_id, ingestion.state))

    runtime, manager, _services = _runtime(
        tmp_path,
        learned_preparation=prepare,
    )
    with runtime.body_operation():
        manager.admit_stream(
            "paper.pdf",
            BytesIO(b"%PDF-1.4\nfixture\n%%EOF"),
            idempotency_key="upload:auto-prepare",
        )

    completed = runtime.process_one(JobKind.ingestion)

    assert completed is not None and completed.state == JobState.completed
    assert observed == [("corpus:one", JobState.completed)]


def test_indeterminate_external_call_is_terminal_and_never_retryable(
    tmp_path: Path,
) -> None:
    runtime, _manager, _services = _runtime(tmp_path)
    session = runtime.create_session()
    submitted = runtime.submit_question(
        session.session_id,
        "What does the source say?",
        idempotency_key="question:indeterminate",
    )
    leased = runtime.database.claim_next_job(
        JobKind.chat,
        owner="worker:test",
        now="2026-07-28T12:00:00Z",
        lease_expires_at="2026-07-28T12:05:00Z",
    )
    assert leased is not None
    running = JobRecord.model_validate(
        {
            **leased.model_dump(mode="json"),
            "state": JobState.running,
        }
    )
    runtime.database.replace_job(
        running,
        expected_state=JobState.leased,
        event_type="running",
    )
    runtime._replace_message_job(running)

    terminal = runtime.complete_indeterminate_chat(
        running,
        event_type="external_execution_indeterminate",
    )

    assert terminal.state == JobState.terminal_failure
    assert terminal.error_code == "external_execution_indeterminate"
    assert terminal.retryable is False
    message = runtime.database.get_message(submitted.message_id)
    assert "not resumed" in (message.user_message or "")
    with pytest.raises(StateConflictError):
        runtime.retry_job(terminal.job_id)


def test_ingestion_lane_retries_unavailable_containment_without_moving_pdf(
    tmp_path: Path,
) -> None:
    runtime, manager, services = _runtime(tmp_path)
    with runtime.body_operation():
        admitted = manager.admit_stream(
            "retry.pdf",
            BytesIO(b"%PDF-1.4\nfixture\n%%EOF"),
            idempotency_key="upload:containment-unavailable",
        )
    source = manager.library_root / admitted.upload.admitted_relative_path

    def unavailable(*args: object, **kwargs: object) -> InboxRunReport:
        del args, kwargs
        raise ReconstructionEnvironmentUnavailableError("sandbox capability unavailable")

    services.ingest_document = unavailable  # type: ignore[method-assign]

    failed = runtime.process_one(JobKind.ingestion)

    assert failed is not None
    assert failed.state == JobState.retryable_failure
    assert failed.error_code == "reconstruction_environment_unavailable"
    assert failed.retryable is True
    assert source.is_file()
    progress = runtime.database.get_job_progress(failed.job_id)
    assert progress is not None
    assert progress.status.value == "failed"
    assert progress.stage.value == "checking_document"
    assert progress.percent is None


def test_chat_lane_persists_answer_and_replays_submission(tmp_path: Path) -> None:
    runtime, _manager, services = _runtime(tmp_path)
    services.structural_recovery = QuestionStructuralRecoveryObservation(
        status="no_eligible_neighbour",
        considered_count=1,
        selected_count=0,
        admitted_count=0,
        rejected_count=0,
        duplicate_count=1,
        omitted_by_limit_count=0,
        reassessment_performed=False,
        second_adjacent_requests_ignored=0,
    )
    session = runtime.create_session()
    submitted = runtime.submit_question(
        session.session_id,
        "  What does the paper establish?  ",
        idempotency_key="chat:one",
    )
    replay = runtime.submit_question(
        session.session_id,
        "What does the paper establish?",
        idempotency_key="chat:one",
    )

    assert replay == submitted
    with pytest.raises(IdempotencyConflictError, match="different question"):
        runtime.submit_question(
            session.session_id,
            "A different question",
            idempotency_key="chat:one",
        )
    other_session = runtime.create_session()
    other = runtime.submit_question(
        other_session.session_id,
        "A different session may reuse the browser key",
        idempotency_key="chat:one",
    )
    assert other.job.idempotency_key != submitted.job.idempotency_key
    completed = runtime.process_one(JobKind.chat)

    assert completed is not None and completed.state == JobState.completed
    message = runtime.database.get_message(submitted.message_id)
    assert message.answer_text == "A supported answer [paper.pdf, page 1, text]."
    assert message.answer_presentation is not None
    assert message.answer_presentation.plain_text == (
        "A supported answer. [1]\n\nReferences\n[1] citation-source.pdf, p. 1."
    )
    assert message.evidence_ids == (services.evidence_id,)
    assert message.citations[0].document_name == "citation-source.pdf"
    assert message.citations[0].current is True
    assert message.wiki_revision_id == "wiki-revision:one"
    assert message.corpus_generation_id == services.corpus_generation_id
    assert message.wiki_generation_id == "wiki-generation:one"
    assert message.structural_recovery == services.structural_recovery
    with runtime.database.connect() as connection:
        persisted = connection.execute(
            "SELECT structural_recovery_json FROM chat_messages WHERE message_id = ?",
            (submitted.message_id,),
        ).fetchone()
    assert persisted is not None
    assert QuestionStructuralRecoveryObservation.model_validate_json(
        persisted["structural_recovery_json"]
    ) == services.structural_recovery
    assert services.questions[0].expected_answer_terms == ()
    assert services.questions[0].wiki_title == "What does the paper establish?"
    assert services.questions[0].top_k == 15
    assert runtime.database.get_session(session.session_id).messages == (message,)
    progress_events = runtime.database.events_for_job(completed.job_id)
    assert [
        (event.progress_stage, event.progress_status)
        for event in progress_events
        if event.progress_stage
    ] == [
        (QuestionProgressStage.searching_documents, QuestionProgressStatus.started),
        (QuestionProgressStage.searching_documents, QuestionProgressStatus.completed),
        (QuestionProgressStage.providing_response, QuestionProgressStatus.started),
        (QuestionProgressStage.providing_response, QuestionProgressStatus.completed),
    ]
    assert progress_events[-1].progress_stage == QuestionProgressStage.providing_response


def test_chat_trace_records_published_answer_and_conversation_context(
    tmp_path: Path,
) -> None:
    runtime, _manager, _services = _runtime(tmp_path)
    runtime.qa_trace_root = tmp_path / "qa-traces"
    session = runtime.create_session()
    submitted = runtime.submit_question(
        session.session_id,
        "What does the paper establish?",
        idempotency_key="chat:trace",
    )

    completed = runtime.process_one(JobKind.chat)

    assert completed is not None and completed.state == JobState.completed
    trace_dirs = list(runtime.qa_trace_root.iterdir())
    assert len(trace_dirs) == 1
    trace_dir = trace_dirs[0]
    assert "What does the paper establish?" in (
        trace_dir / "1_original_question.txt"
    ).read_text()
    assert "What does the paper establish?" in (
        trace_dir / "3_conversation_resolution.txt"
    ).read_text()
    assert "A supported answer [paper.pdf, page 1, text]." in (
        trace_dir / "17_final_answer.txt"
    ).read_text()
    assert "completed" in (trace_dir / "18_execution_log.txt").read_text()
    assert runtime.database.get_message(submitted.message_id).answer_text is not None


def test_chat_trace_marks_normally_returned_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime, _manager, _services = _runtime(tmp_path)
    runtime.qa_trace_root = tmp_path / "qa-traces"
    session = runtime.create_session()
    runtime.submit_question(
        session.session_id,
        "A cancelled question",
        idempotency_key="chat:trace-cancel",
    )
    monkeypatch.setattr(
        runtime,
        "_process_chat_body",
        lambda running, cancellation: runtime._complete_cancelled_chat(running),
    )

    completed = runtime.process_one(JobKind.chat)

    assert completed is not None
    assert completed.chat_outcome == TerminalOutcomeKind.cancelled
    folder = next(runtime.qa_trace_root.iterdir())
    assert "Terminal status: cancelled" in (
        folder / "18_execution_log.txt"
    ).read_text(encoding="utf-8")


def test_chat_lane_preserves_typed_answer_shortfalls_without_serializer_warnings(
    tmp_path: Path,
) -> None:
    runtime, _manager, services = _runtime(tmp_path)
    services.answer_shortfalls = (
        QuestionAnswerShortfall(
            shortfall_id=f"shortfall:sha256:{'1' * 64}",
            category="missing-evidence",
            requirement_aliases=("R1",),
            message="The source does not identify the requested value.",
            recoverable=False,
            origin_task="semantic_factual-review",
            validated_action="publish_partial",
            evidence_pack_digest=f"sha256:{'2' * 64}",
            answer_contract_digest=f"sha256:{'3' * 64}",
            visibility="evidence",
        ),
    )
    session = runtime.create_session()
    submitted = runtime.submit_question(
        session.session_id,
        "Question with an evidence shortfall",
        idempotency_key="chat:typed-shortfall",
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        runtime.process_one(JobKind.chat)
        message = runtime.database.get_message(submitted.message_id)
        message.model_dump(mode="json")

    assert caught == []
    assert isinstance(message.answer_shortfalls[0], AnswerShortfallView)
    assert message.answer_shortfalls[0].message == (
        "The source does not identify the requested value."
    )


def test_chat_lane_persists_typed_checkpoint_recovery_decision(tmp_path: Path) -> None:
    runtime, _manager, services = _runtime(tmp_path)
    services.terminal_outcome = TerminalOutcomeKind.partial_answer
    services.user_message = "A verified checkpoint was returned after later processing stopped."
    services.release_checkpoint_digest = "sha256:" + "1" * 64
    services.checkpoint_recovery_decision = CheckpointRecoveryDecision.create(
        failing_stage=CheckpointRecoveryStage.usefulness_review,
        failure_category=CheckpointRecoveryFailureCategory.provider_unavailable,
        checkpoint_digest=services.release_checkpoint_digest,
        action=CheckpointRecoveryAction.return_supported_partial,
        reason_codes=(CheckpointRecoveryReason.later_stage_provider_unavailable,),
    )
    session = runtime.create_session()
    submitted = runtime.submit_question(
        session.session_id,
        "Question that reaches a verified checkpoint",
        idempotency_key="chat:typed-checkpoint-recovery",
    )
    queued_replay = runtime.submit_question(
        session.session_id,
        "Question that reaches a verified checkpoint",
        idempotency_key="chat:typed-checkpoint-recovery",
    )
    assert queued_replay == submitted

    runtime.process_one(JobKind.chat)
    message = runtime.database.get_message(submitted.message_id)
    completed_replay = runtime.submit_question(
        session.session_id,
        "Question that reaches a verified checkpoint",
        idempotency_key="chat:typed-checkpoint-recovery",
    )

    assert completed_replay.job.state == JobState.completed
    assert len(services.questions) == 1
    assert message.checkpoint_recovery_decision == services.checkpoint_recovery_decision
    assert (
        runtime.database.get_session(session.session_id)
        .messages[0]
        .checkpoint_recovery_decision
        == services.checkpoint_recovery_decision
    )


def test_unfinished_chat_rejects_checkpoint_recovery_projection() -> None:
    decision = CheckpointRecoveryDecision.create(
        failing_stage=CheckpointRecoveryStage.usefulness_review,
        failure_category=CheckpointRecoveryFailureCategory.provider_unavailable,
        checkpoint_digest="sha256:" + "1" * 64,
        action=CheckpointRecoveryAction.return_supported_partial,
        reason_codes=(CheckpointRecoveryReason.later_stage_provider_unavailable,),
    )
    job = JobRecord(
        job_id="job:chat:unfinished-recovery",
        kind=JobKind.chat,
        state=JobState.queued,
        created_at="2026-08-17T12:00:00Z",
        updated_at="2026-08-17T12:00:00Z",
        attempt_count=0,
        message_id="message:unfinished-recovery",
    )

    with pytest.raises(ValueError, match="completed chat job"):
        ChatMessageView(
            message_id="message:unfinished-recovery",
            session_id="session:unfinished-recovery",
            question="Can an unfinished job claim recovery?",
            job=job,
            release_checkpoint_digest=decision.checkpoint_digest,
            checkpoint_recovery_decision=decision,
            created_at="2026-08-17T12:00:00Z",
        )


def test_chat_lane_persists_answer_and_routing_identities(tmp_path: Path) -> None:
    runtime, _manager, services = _runtime(tmp_path)
    services.answer_semantics_compatibility = AnswerSemanticsCompatibilityIdentity.create(
        logical_body_id="knowledge-body:synthetic",
        effective_answer_shape="source-grounded answer",
        effective_answer_detail="standard",
        answer_contract_policy_version="ragi-answer-contract.v2",
        factual_support_policy_version="semantic-factual-review.v2",
        release_policy_version="semantic-release-checkpoint.v1",
        citation_assurance_policy_version="citation-assurance.v1",
        semantic_standard_version="ragi-answer-standard.v1",
    )
    services.routing_safety_scope = RoutingSafetyScope.create(
        logical_body_id="knowledge-body:synthetic",
        tenant_scope="public",
        library_namespace="test-library",
        corpus_generation_id="generation:synthetic",
        corpus_manifest_digest="sha256:" + "4" * 64,
        allowed_access_scope=("public",),
        allowed_access_classes=(),
        allowed_document_ids=(),
        minimum_source_authority=0,
        allow_unverified_extraction=False,
        temporal_policy_digest="sha256:" + "5" * 64,
        conflict_policy_digest="sha256:" + "6" * 64,
        pinned_scope_digest=None,
        effective_answer_shape="source-grounded answer",
        disclosure_capability_class="synthetic_test",
    )
    assert services.answer_semantics_compatibility is not None
    services.exact_memory_audit = ExactMemoryAudit(
        passed=True,
        revision_id="wiki-revision:synthetic",
        evidence_ids=("source-leaf:1",),
        reasons=(),
        stored_answer_semantics_digest=(
            services.answer_semantics_compatibility.identity_digest
        ),
        current_answer_semantics_digest=(
            services.answer_semantics_compatibility.identity_digest
        ),
    )
    services.exact_memory_shortcut_used = True
    services.exact_answer_candidate_decision = ExactAnswerCandidateDecision.create(
        outcome=ExactAnswerCandidateOutcome.candidate_found,
        reason_code=ExactAnswerCandidateReason.candidate_found,
        normalized_query_digest="sha256:" + "7" * 64,
        requested_answer_detail="standard",
        logical_body_id="knowledge-body:synthetic",
        compatibility_identity_digest=(
            services.answer_semantics_compatibility.identity_digest
        ),
        candidate_revision_id="wiki-revision:synthetic",
        inspected_revision_count=3,
    )
    session = runtime.create_session()
    submitted = runtime.submit_question(
        session.session_id,
        "Question with typed compatibility identities",
        idempotency_key="chat:typed-compatibility-identities",
    )

    runtime.process_one(JobKind.chat)
    message = runtime.database.get_message(submitted.message_id)

    assert message.answer_semantics_compatibility == services.answer_semantics_compatibility
    assert (
        message.exact_answer_candidate_decision
        == services.exact_answer_candidate_decision
    )
    assert message.exact_memory_audit == services.exact_memory_audit
    assert message.routing_safety_scope == services.routing_safety_scope
    replayed = runtime.submit_question(
        session.session_id,
        "Question with typed compatibility identities",
        idempotency_key="chat:typed-compatibility-identities",
    )
    assert (
        replayed.exact_answer_candidate_decision
        == services.exact_answer_candidate_decision
    )
    reopened_message = RagiDatabase(tmp_path / "library").get_message(
        submitted.message_id
    )
    assert (
        reopened_message.exact_answer_candidate_decision
        == services.exact_answer_candidate_decision
    )


def test_session_rejects_a_second_active_question(tmp_path: Path) -> None:
    runtime, _manager, _services = _runtime(tmp_path)
    session = runtime.create_session()
    runtime.submit_question(
        session.session_id,
        "First independently grounded question",
        idempotency_key="chat:first",
    )

    with pytest.raises(StateConflictError, match="active chat message"):
        runtime.submit_question(
            session.session_id,
            "Second independently grounded question",
            idempotency_key="chat:second",
        )


def test_queued_chat_job_can_be_cancelled_without_provider_execution(tmp_path: Path) -> None:
    runtime, _manager, services = _runtime(tmp_path)
    session = runtime.create_session()
    submitted = runtime.submit_question(
        session.session_id,
        "Question that should not run",
        idempotency_key="chat:cancel-queued",
    )

    cancelled = runtime.cancel_chat_job(submitted.job.job_id)

    assert cancelled.state == JobState.terminal_failure
    assert cancelled.error_code == "cancelled"
    assert runtime.database.get_message(submitted.message_id).job == cancelled
    assert services.questions == []
    assert runtime.process_one(JobKind.chat) is None
    assert [
        event.event_type
        for event in runtime.database.events_for_job(submitted.job.job_id)
    ][-2:] == ["cancellation_requested", "cancelled"]


def test_running_chat_job_receives_cooperative_cancellation(tmp_path: Path) -> None:
    runtime, _manager, services = _runtime(tmp_path)
    session = runtime.create_session()
    submitted = runtime.submit_question(
        session.session_id,
        "Question with an in-flight provider call",
        idempotency_key="chat:cancel-running",
    )
    original = services.answer_question
    started = Event()

    def blocking_answer(question, *, session_id, run_id, progress=None, cancellation=None):
        assert cancellation is not None
        started.set()
        assert cancellation.event.wait(timeout=2)
        services.terminal_outcome = TerminalOutcomeKind.cancelled
        services.answer_text = ""
        services.user_message = "The question was cancelled."
        services.evidence_ids = ()
        return original(
            question,
            session_id=session_id,
            run_id=run_id,
            progress=progress,
            cancellation=cancellation,
        )

    services.answer_question = blocking_answer  # type: ignore[method-assign]
    worker = Thread(target=lambda: runtime.process_one(JobKind.chat))
    worker.start()
    assert started.wait(timeout=2)

    running = runtime.cancel_chat_job(submitted.job.job_id)
    worker.join(timeout=3)

    assert running.state == JobState.running
    assert not worker.is_alive()
    message = runtime.database.get_message(submitted.message_id)
    assert message.job.state == JobState.completed
    assert message.job.chat_outcome == TerminalOutcomeKind.cancelled
    assert message.answer_text is None
    response_progress = [
        event.progress_status
        for event in runtime.database.events_for_job(submitted.job.job_id)
        if event.progress_stage == QuestionProgressStage.providing_response
    ]
    assert response_progress == [
        QuestionProgressStatus.started,
        QuestionProgressStatus.completed,
    ]
    assert runtime.database.has_job_event(
        submitted.job.job_id,
        "cancellation_requested",
    )


def test_startup_reconciliation_closes_a_durably_cancelled_chat_before_lease_expiry(
    tmp_path: Path,
) -> None:
    runtime, manager, services = _runtime(tmp_path)
    session = runtime.create_session()
    submitted = runtime.submit_question(
        session.session_id,
        "Question cancelled after its worker disappears",
        idempotency_key="chat:cancelled-before-restart",
    )
    leased = runtime.database.claim_next_job(
        JobKind.chat,
        owner="worker-that-disappeared",
        now="2026-07-28T12:00:00Z",
        lease_expires_at="2026-07-28T12:30:00Z",
    )
    assert leased is not None
    running = JobRecord.model_validate(
        leased.model_copy(
            update={"state": JobState.running, "updated_at": "2026-07-28T12:00:01Z"}
        ).model_dump()
    )
    runtime.database.replace_job(running, expected_state=JobState.leased, event_type="running")
    runtime.cancel_chat_job(running.job_id)

    RagiReconciler(
        manager.library_root,
        runtime.database,
        manager,
        now=datetime(2026, 7, 28, 12, 2, tzinfo=UTC),
        runtime=runtime,
    ).run()

    cancelled = runtime.database.get_job(running.job_id)
    assert cancelled.state == JobState.completed
    assert cancelled.chat_outcome == TerminalOutcomeKind.cancelled
    assert cancelled.lease_owner is None
    assert cancelled.lease_expires_at is None
    assert services.questions == []
    assert runtime.database.get_message(submitted.message_id).job == cancelled
    assert [
        event.event_type for event in runtime.database.events_for_job(running.job_id)
    ][-2:] == ["cancellation_requested", "recovered_cancelled"]


def test_cancellation_wins_when_provider_returns_an_ordinary_answer(tmp_path: Path) -> None:
    runtime, _manager, services = _runtime(tmp_path)
    session = runtime.create_session()
    submitted = runtime.submit_question(
        session.session_id,
        "Question whose provider races cancellation",
        idempotency_key="chat:cancel-provider-race",
    )
    original = services.answer_question
    started = Event()
    release = Event()

    def racing_answer(question, *, session_id, run_id, progress=None, cancellation=None):
        started.set()
        assert release.wait(timeout=2)
        return original(
            question,
            session_id=session_id,
            run_id=run_id,
            progress=progress,
            cancellation=cancellation,
        )

    services.answer_question = racing_answer  # type: ignore[method-assign]
    worker = Thread(target=lambda: runtime.process_one(JobKind.chat))
    worker.start()
    assert started.wait(timeout=2)
    runtime.cancel_chat_job(submitted.job.job_id)
    release.set()
    worker.join(timeout=3)

    message = runtime.database.get_message(submitted.message_id)
    assert message.job.state == JobState.completed
    assert message.job.chat_outcome == TerminalOutcomeKind.cancelled
    assert message.answer_text is None
    assert not any(
        event.progress_stage == QuestionProgressStage.providing_response
        for event in runtime.database.events_for_job(submitted.job.job_id)
    )


def test_cancellation_between_claim_and_token_registration_skips_provider(
    tmp_path: Path,
) -> None:
    runtime, _manager, services = _runtime(tmp_path)
    session = runtime.create_session()
    submitted = runtime.submit_question(
        session.session_id,
        "Question cancelled during claim",
        idempotency_key="chat:cancel-claim-race",
    )
    claimed = Event()
    release = Event()
    original_claim = runtime.database.claim_next_job

    def delayed_claim(*args, **kwargs):
        job = original_claim(*args, **kwargs)
        claimed.set()
        assert release.wait(timeout=2)
        return job

    runtime.database.claim_next_job = delayed_claim  # type: ignore[method-assign]
    worker = Thread(target=lambda: runtime.process_one(JobKind.chat))
    worker.start()
    assert claimed.wait(timeout=2)

    cancelling = runtime.cancel_chat_job(submitted.job.job_id)
    release.set()
    worker.join(timeout=3)

    assert cancelling.state == JobState.leased
    assert not worker.is_alive()
    message = runtime.database.get_message(submitted.message_id)
    assert message.job.state == JobState.completed
    assert message.job.chat_outcome == TerminalOutcomeKind.cancelled
    assert services.questions == []


@pytest.mark.parametrize(
    ("outcome", "answer_text", "user_message"),
    [
        (
            TerminalOutcomeKind.partial_answer,
            "Only part of the question is supported.",
            "The available documents do not support the remaining part.",
        ),
        (
            TerminalOutcomeKind.insufficient_evidence,
            "",
            "The active corpus does not contain enough evidence.",
        ),
        (
            TerminalOutcomeKind.security_blocked,
            "",
            "The request was blocked by the evidence-security policy.",
        ),
    ],
)
def test_chat_preserves_typed_outcome_and_safe_user_message(
    tmp_path: Path,
    outcome: TerminalOutcomeKind,
    answer_text: str,
    user_message: str,
) -> None:
    runtime, _manager, services = _runtime(tmp_path)
    services.terminal_outcome = outcome
    services.answer_text = answer_text
    services.user_message = user_message
    services.evidence_ids = (
        () if outcome == TerminalOutcomeKind.security_blocked else (services.evidence_id,)
    )
    services.limitations = (
        ("The available documents cover only part of the question.",)
        if outcome == TerminalOutcomeKind.partial_answer
        else ()
    )
    session = runtime.create_session()
    submitted = runtime.submit_question(
        session.session_id,
        "Question with a controlled outcome",
        idempotency_key=f"chat:{outcome.value}",
    )

    runtime.process_one(JobKind.chat)
    message = runtime.database.get_message(submitted.message_id)

    assert message.job.chat_outcome == outcome
    assert message.answer_text == (answer_text or None)
    assert message.user_message == user_message
    assert message.evidence_ids == services.evidence_ids
    assert bool(message.citations) is bool(services.evidence_ids)
    assert message.limitations == services.limitations
    assert message.performance is not None
    assert message.performance.queue_latency_ms == 0
    assert message.performance.time_to_first_evidence_ms == 2
    response_progress = [
        event
        for event in runtime.database.events_for_job(message.job.job_id)
        if event.progress_stage == QuestionProgressStage.providing_response
    ]
    assert [event.progress_status for event in response_progress] == [
        QuestionProgressStatus.started,
        QuestionProgressStatus.completed,
    ]


def test_exact_repeat_continues_from_atomic_partial_checkpoint_without_reusing_prose(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime, _manager, services = _runtime(tmp_path)
    assert runtime.store.active_snapshot() is not None

    def reject_redundant_snapshot_reload(_generation_id: str):
        raise AssertionError("partial checkpoint finalization reloaded the full corpus snapshot")

    monkeypatch.setattr(runtime.store, "load_snapshot", reject_redundant_snapshot_reload)
    application_profile = application_runtime_profile_by_id(
        SELECTED_LEARNED_HYBRID_APPLICATION_PROFILE_ID
    )
    services.application = SimpleNamespace(
        semantic_pipeline_profile=semantic_pipeline_profile_by_id(
            application_profile.semantic_pipeline_profile_id
        ),
        integrated_profile=integrated_profile_for_application(application_profile),
        retrieval_profile=library_retrieval_profile_by_id(
            application_profile.retrieval_profile_id
        ),
        library_namespace="runtime-partial-fixture",
        application_runtime_profile_id=application_profile.profile_id,
        application_runtime_profile_digest=application_profile.profile_digest,
    )
    question = "Explain the supported mechanism and its remaining limitation."
    contract_digest = canonical_digest({"contract": question})
    review_digest = canonical_digest({"review": question})
    services.question_requirement_plan = QuestionRequirementPlan(
        plan_id="plan:partial-runtime",
        query_digest=text_digest(question),
        answer_shape="Explain the supported mechanism and limitation.",
        requirements=[
            AnswerRequirement(
                requirement_id="requirement:mechanism",
                kind=RequirementKind.requested_item,
                query_anchor="mechanism",
                requested_value="Supported mechanism",
                slot=1,
                citation_decision=CitationDecision.required,
            ),
            AnswerRequirement(
                requirement_id="requirement:limitation",
                kind=RequirementKind.requested_item,
                query_anchor="limitation",
                requested_value="Remaining limitation",
                slot=2,
                citation_decision=CitationDecision.required,
            ),
        ],
        planner_version="runtime-fixture-planner.v1",
        proposal_version="runtime-fixture-proposal.v1",
        answer_contract_version="runtime-fixture-contract.v1",
        answer_contract_digest=contract_digest,
        answer_contract_review_digest=review_digest,
        requested_answer_detail=AnswerDetailPreference.expanded,
        effective_answer_detail=AnswerDetailPreference.expanded,
        answer_detail_policy_id="runtime-fixture-detail.v1",
    )
    services.terminal_outcome = TerminalOutcomeKind.partial_answer
    services.answer_text = "The mechanism is supported, but the limitation is unresolved."
    services.clean_answer_unit = services.answer_text
    services.user_message = "The source does not fully resolve the limitation."
    services.limitations = (services.user_message,)
    services.release_checkpoint_digest = canonical_digest({"release": question})
    services.answer_shortfalls = (
        QuestionAnswerShortfall(
            shortfall_id="shortfall:sha256:" + "a" * 64,
            category="missing_detail",
            requirement_aliases=("R2",),
            message="The limitation remains unresolved.",
            recoverable=True,
            origin_task="usefulness_review",
            validated_action="publish_partial",
            evidence_pack_digest=canonical_digest({"evidence": question}),
            answer_contract_digest=contract_digest,
            visibility="evidence",
        ),
    )
    session = runtime.create_session()

    first = runtime.submit_question(
        session.session_id,
        question,
        idempotency_key="partial:first",
        answer_detail=AnswerDetailPreference.expanded,
    )
    runtime.process_one(JobKind.chat)
    first_message = runtime.database.get_message(first.message_id)
    assert first_message.partial_continuation_route == "fresh"
    assert first_message.partial_continuation_checkpoint_id is not None
    assert services.questions[0].partial_continuation_checkpoint is None
    with runtime.database.connect() as connection:
        assert connection.execute(
            "SELECT count(*) FROM partial_answer_checkpoints"
        ).fetchone()[0] == 1

    second = runtime.submit_question(
        session.session_id,
        question,
        idempotency_key="partial:second",
        answer_detail=AnswerDetailPreference.expanded,
    )
    runtime.process_one(JobKind.chat)
    second_message = runtime.database.get_message(second.message_id)
    selected = services.questions[1].partial_continuation_checkpoint
    assert selected is not None
    assert selected.checkpoint_id == first_message.partial_continuation_checkpoint_id
    assert "answer_text" not in selected.model_dump(mode="json")
    assert second_message.partial_continuation_route == "continued"
    assert second_message.partial_continuation_predecessor_message_id == first.message_id
    assert second_message.partial_continuation_reused_evidence_count == 1
    assert second_message.partial_continuation_checkpoint_id is None
    with runtime.database.connect() as connection:
        assert connection.execute(
            "SELECT count(*) FROM partial_answer_checkpoints"
        ).fetchone()[0] == 1


def test_saved_chat_citation_is_revalidated_against_the_active_corpus(
    tmp_path: Path,
) -> None:
    runtime, _manager, _services = _runtime(tmp_path)
    session = runtime.create_session()
    submitted = runtime.submit_question(
        session.session_id,
        "Question with a saved citation",
        idempotency_key="chat:revalidate",
    )
    runtime.process_one(JobKind.chat)
    message = runtime.database.get_message(submitted.message_id)
    assert runtime.revalidate_message_sources(message).citations[0].current is True

    active_pointer = runtime.store.active_corpus_path
    active_pointer.rename(active_pointer.with_suffix(".withdrawn"))

    revalidated = runtime.revalidate_message_sources(message)
    assert revalidated.citations[0].current is False
    assert runtime.database.get_message(submitted.message_id).citations[0].current is True


def test_saved_chat_session_builds_the_current_source_index_once(
    tmp_path: Path,
    monkeypatch,
) -> None:
    runtime, _manager, _services = _runtime(tmp_path)
    session = runtime.create_session()
    submitted = runtime.submit_question(
        session.session_id,
        "Question with a saved citation",
        idempotency_key="chat:batch-revalidate",
    )
    runtime.process_one(JobKind.chat)
    message = runtime.database.get_message(submitted.message_id)
    monkeypatch.setattr(
        runtime.store,
        "load_snapshot",
        lambda _generation_id: pytest.fail(
            "current-generation citations should not reload the corpus snapshot"
        ),
    )
    monkeypatch.setattr(
        runtime.store,
        "load_paragraph_bundles",
        lambda _snapshot: pytest.fail(
            "current-generation citations should not rebuild paragraph evidence"
        ),
    )
    monkeypatch.setattr(
        runtime.store,
        "active_citation_projection",
        lambda: pytest.fail(
            "current-generation citations should not load the corpus-wide projection"
        ),
    )

    revalidated = runtime.revalidate_messages_sources((message, message))

    assert len(revalidated) == 2
    assert all(item.citations[0].current is True for item in revalidated)


def test_chat_projects_reconstructed_pdf_evidence_into_a_clickable_citation(
    tmp_path: Path,
    monkeypatch,
) -> None:
    runtime, _manager, services = _runtime(tmp_path)
    snapshot = runtime.store.active_snapshot()
    assert snapshot is not None
    base = snapshot.leaves[0]
    lines = tuple(
        base.model_copy(
            update={
                "leaf_id": f"leaf:visual-line-{index}",
                "text": text,
                "content_digest": text_digest(text),
                "element_ids": (f"element:visual-line-{index}",),
                "page_index": 37,
                "source_order": base.source_order + index,
                "modality": "paragraph",
            }
        )
        for index, text in enumerate(
            (
                "The answer might be",
                "to build microscopic rules and study the resulting macro-",
                "scopic behavior through simulation.",
            ),
            start=1,
        )
    )
    reconstructed_snapshot = snapshot.model_copy(
        update={"leaves": lines, "paragraph_artifacts": ()}
    )
    reconstructed = reconstruct_retrieval_evidence(lines)
    assert len(reconstructed) == 1
    services.evidence_ids = (
        f"source-leaf:{reconstructed[0].leaf_id.removeprefix('leaf:')}",
    )
    projection = build_citation_projection(
        reconstructed_snapshot,
        (),
        snapshot_digest=canonical_digest(
            reconstructed_snapshot.model_dump(mode="json")
        ),
    )
    monkeypatch.setattr(runtime.store, "load_citation_projection", lambda _generation_id: projection)
    monkeypatch.setattr(
        runtime.store,
        "active_citation_projection",
        lambda: (reconstructed_snapshot.generation.generation_id, projection),
    )

    session = runtime.create_session()
    submitted = runtime.submit_question(
        session.session_id,
        "How can we model complex systems?",
        idempotency_key="chat:reconstructed-citation",
    )
    runtime.process_one(JobKind.chat)
    message = runtime.database.get_message(submitted.message_id)

    assert len(message.citations) == 1
    citation = message.citations[0]
    assert citation.source_leaf_id == reconstructed[0].leaf_id
    assert citation.excerpt == reconstructed[0].text
    assert runtime.revalidate_message_sources(message).citations[0].current is True


@pytest.mark.parametrize("changed_identity", [None, "report", "original_source"])
def test_chat_finalization_shows_reviewed_passage_late_in_a_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed_identity: str | None,
) -> None:
    runtime, _manager, services = _runtime(tmp_path)
    snapshot = runtime.store.active_snapshot()
    assert snapshot is not None
    support = "The dam's lower sluice opened at 05:30 after two days of rain."
    unrelated = "The visitor centre has free parking. " * 180
    source_text = unrelated + support
    source = snapshot.leaves[0].model_copy(
        update={
            "text": source_text,
            "content_digest": text_digest(source_text),
            "modality": "table",
        }
    )
    snapshot = snapshot.model_copy(update={"leaves": (source,), "paragraph_artifacts": ()})
    projection = build_citation_projection(
        snapshot, (), snapshot_digest=canonical_digest(snapshot)
    )
    if changed_identity == "original_source":
        changed_text = "A newly uploaded edition describes a different event."
        changed_source = source.model_copy(
            update={"text": changed_text, "content_digest": text_digest(changed_text)}
        )
        snapshot = snapshot.model_copy(update={"leaves": (changed_source,)})
    monkeypatch.setattr(runtime.store, "active_snapshot", lambda: snapshot)
    monkeypatch.setattr(runtime.store, "load_citation_projection", lambda _generation_id: projection)
    monkeypatch.setattr(runtime.store, "load_paragraph_bundles", lambda _snapshot: ())
    services.clean_answer_unit = "The lower sluice opened at 05:30."
    services.answer_text = services.clean_answer_unit
    answer_question = services.answer_question

    def reviewed_report(*args, **kwargs):  # type: ignore[no-untyped-def]
        report = answer_question(*args, **kwargs)
        session, = report.sessions
        question, = session.questions
        question = QuestionResult.model_validate(
            {
                **question.model_dump(),
                "citation_passages": {
                    services.evidence_id: {
                        "content_digest": (
                            text_digest("another version")
                            if changed_identity == "report" else source.content_digest
                        ),
                        "ranges": ((len(unrelated), len(source_text)),),
                    }
                },
            }
        )
        report = report.model_copy(
            update={"sessions": (session.model_copy(update={"questions": (question,)}),)}
        )
        return QuestionRunReport.model_validate_json(report.model_dump_json())

    monkeypatch.setattr(services, "answer_question", reviewed_report)
    session = runtime.create_session()
    submitted = runtime.submit_question(
        session.session_id,
        "When was the lower sluice opened?",
        idempotency_key="chat:late-passage",
    )
    completed = runtime.process_one(JobKind.chat)

    assert completed is not None and completed.state == JobState.completed
    citation, = runtime.database.get_message(submitted.message_id).citations
    assert citation.content_digest == source.content_digest
    assert citation.passage_unavailable is (changed_identity is not None)
    if changed_identity is not None:
        assert citation.excerpt == PASSAGE_UNAVAILABLE
        assert not citation.excerpt_ranges
    else:
        assert citation.excerpt == support
        assert citation.excerpt_ranges == ((len(unrelated), len(source_text)),)


def test_chat_projects_mapped_paragraph_evidence_into_a_clickable_citation(
    tmp_path: Path,
) -> None:
    runtime, _manager, services = _runtime(tmp_path)
    snapshot = runtime.store.active_snapshot()
    assert snapshot is not None
    paragraph_leaves = paragraph_evidence_leaves(
        snapshot.leaves,
        runtime.store.load_paragraph_bundles(snapshot),
    )
    paragraph_leaf = next(
        leaf for leaf in paragraph_leaves if leaf.leaf_id.startswith("leaf:paragraph-evidence:")
    )
    services.evidence_ids = (
        f"source-leaf:{paragraph_leaf.leaf_id.removeprefix('leaf:')}",
    )

    session = runtime.create_session()
    submitted = runtime.submit_question(
        session.session_id,
        "What does the mapped paragraph establish?",
        idempotency_key="chat:paragraph-citation",
    )
    runtime.process_one(JobKind.chat)
    message = runtime.database.get_message(submitted.message_id)

    assert len(message.citations) == 1
    citation = message.citations[0]
    assert citation.source_leaf_id == paragraph_leaf.leaf_id
    assert citation.excerpt == paragraph_leaf.text
    assert runtime.revalidate_message_sources(message).citations[0].current is True


def test_retry_cannot_create_two_active_messages_in_one_session(tmp_path: Path) -> None:
    runtime, _manager, services = _runtime(tmp_path)
    session = runtime.create_session()
    first = runtime.submit_question(
        session.session_id,
        "Question whose first attempt fails",
        idempotency_key="chat:retry-first",
    )

    def fail_question(*args: object, **kwargs: object) -> QuestionRunReport:
        del args, kwargs
        raise RuntimeError("controlled provider failure")

    services.answer_question = fail_question  # type: ignore[method-assign]
    failed = runtime.process_one(JobKind.chat)
    assert failed is not None and failed.state == JobState.retryable_failure
    runtime.submit_question(
        session.session_id,
        "A newer active question",
        idempotency_key="chat:retry-second",
    )

    with pytest.raises(StateConflictError, match="active chat message"):
        runtime.retry_job(first.job.job_id)


@pytest.mark.parametrize("action", ["expired", "renewed", "cancelled", "completed"])
def test_quick_restart_checks_only_the_interrupted_index_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str,
) -> None:
    runtime, manager, _services = _runtime(tmp_path)
    db = runtime.database
    db.create_job(JobRecord(
        job_id="job:dense:restart", kind=JobKind.dense_index, state=JobState.queued,
        created_at="2026-07-28T12:00:00Z", updated_at="2026-07-28T12:00:00Z",
        attempt_count=0, generation_id="corpus-generation:one",
        component_profile_digest=f"sha256:{'d' * 64}", idempotency_key="request:dense:restart",
    ))
    leased = db.claim_next_job(
        JobKind.dense_index, owner="previous-index-worker", now="2026-07-28T12:00:01Z",
        lease_expires_at="2026-07-28T12:05:01Z",
    )
    assert leased is not None
    running = db.replace_job(
        leased.model_copy(update={"state": JobState.running, "updated_at": "2026-07-28T12:00:02Z"}),
        expected_state=JobState.leased, event_type="started",
    )
    # Keep the worker polling, but inspect the queue before a new claim.
    observed = Event()
    later = datetime(2026, 7, 28, 12, 6, tzinfo=UTC)
    now = datetime(2026, 7, 28, 12, 1, tzinfo=UTC)

    def poll(kind: JobKind) -> None:
        if kind == JobKind.dense_index:
            observed.set()

    monkeypatch.setattr(runtime, "now", lambda: now)
    monkeypatch.setattr(runtime, "process_one", poll)
    supervisor = RagiSupervisor(
        runtime, RagiReconciler(manager.library_root, db, manager, now=now),
        poll_seconds=0.01,
    )
    assert supervisor.start().recovered_leases == 0
    try:
        assert observed.wait(3)
        assert db.get_job(running.job_id) == running
        if action == "renewed":
            db.heartbeat(
                running.job_id, owner="previous-index-worker", now="2026-07-28T12:04:00Z",
                lease_expires_at="2026-07-28T12:09:00Z",
            )
        elif action == "cancelled":
            db.record_cancellation_requested(running.job_id, occurred_at="2026-07-28T12:03:00Z")
        elif action == "completed":
            db.replace_job(running.model_copy(update={
                "state": JobState.completed, "updated_at": "2026-07-28T12:04:00Z",
                "lease_owner": None, "lease_expires_at": None,
                "indexing_outcome": "published", "result_id": "dense-index:done",
            }), expected_state=JobState.running, event_type="completed")
        now = later
        for _ in range(3):
            observed.clear()
            assert observed.wait(3)
        current = db.get_job(running.job_id)
        if action == "expired":
            assert current.state == JobState.queued
            assert db.get_attempt(running.job_id, 1).error_code == "lease_expired"
            events = db.events_for_job(running.job_id)
            assert sum(e.event_type == "requeued" for e in events) == 1
        elif action == "renewed":
            assert current.state == JobState.running
            assert current.lease_expires_at == "2026-07-28T12:09:00Z"
        elif action == "cancelled":
            assert current.state == JobState.terminal_failure and current.error_code == "cancelled"
        else:
            assert current.state == JobState.completed
    finally:
        assert supervisor.stop(timeout_seconds=3)


def test_supervisor_reconciles_runs_both_lanes_and_stops_cleanly(tmp_path: Path) -> None:
    runtime, manager, _services = _runtime(tmp_path)
    with runtime.body_operation():
        admission = manager.admit_stream(
            "paper.pdf",
            BytesIO(b"%PDF-1.4\nfixture\n%%EOF"),
            idempotency_key="supervisor:upload",
        )
    supervisor = RagiSupervisor(
        runtime,
        RagiReconciler(
            manager.library_root,
            runtime.database,
            manager,
            now=datetime(2026, 7, 28, 12, 0, tzinfo=UTC),
        ),
        poll_seconds=0.01,
    )

    supervisor.start()
    deadline = monotonic() + 3
    while runtime.database.get_job(admission.job.job_id).state != JobState.completed:
        assert monotonic() < deadline
        sleep(0.01)

    assert supervisor.ready is True
    assert supervisor.stop(timeout_seconds=1) is True
    assert supervisor.ready is False


def test_supervisor_reports_one_failed_lane_without_hiding_the_healthy_lane(
    tmp_path: Path,
) -> None:
    runtime, manager, _services = _runtime(tmp_path)
    original_process_one = runtime.process_one

    def fail_chat_lane(kind: JobKind):
        if kind == JobKind.chat:
            raise RuntimeError("controlled chat worker failure")
        return original_process_one(kind)

    runtime.process_one = fail_chat_lane  # type: ignore[method-assign]
    supervisor = RagiSupervisor(
        runtime,
        RagiReconciler(
            manager.library_root,
            runtime.database,
            manager,
            now=datetime(2026, 7, 28, 12, 0, tzinfo=UTC),
        ),
        poll_seconds=0.01,
    )

    supervisor.start()
    deadline = monotonic() + 3
    while supervisor.ready_for(JobKind.chat):
        assert monotonic() < deadline
        sleep(0.01)

    assert supervisor.ready_for(JobKind.ingestion) is True
    assert supervisor.ready_for(JobKind.chat) is False
    assert supervisor.failure_reasons() == ("chat_worker_failed:RuntimeError",)
    assert supervisor.stop(timeout_seconds=1) is True


def test_supervisor_recovers_one_transient_sqlite_lock_without_losing_the_lane(
    tmp_path: Path,
) -> None:
    runtime, manager, _services = _runtime(tmp_path)
    original_process_one = runtime.process_one
    ingestion_attempts = 0
    recovered = Event()

    def contend_once(kind: JobKind):
        nonlocal ingestion_attempts
        if kind == JobKind.ingestion:
            ingestion_attempts += 1
            if ingestion_attempts == 1:
                raise sqlite3.OperationalError("database is locked")
            recovered.set()
        return original_process_one(kind)

    runtime.process_one = contend_once  # type: ignore[method-assign]
    supervisor = RagiSupervisor(
        runtime,
        RagiReconciler(
            manager.library_root,
            runtime.database,
            manager,
            now=datetime(2026, 7, 28, 12, 0, tzinfo=UTC),
        ),
        poll_seconds=0.01,
    )

    supervisor.start()
    assert recovered.wait(timeout=1)
    assert supervisor.ready_for(JobKind.ingestion) is True
    assert supervisor.failure_reasons() == ()
    assert supervisor.stop(timeout_seconds=1) is True


def test_startup_reconciliation_repairs_written_chat_report(tmp_path: Path) -> None:
    runtime, manager, services = _runtime(tmp_path)
    session = runtime.create_session()
    message = runtime.submit_question(
        session.session_id,
        "What does the paper establish?",
        idempotency_key="chat:repair",
    )
    leased = runtime.database.claim_next_job(
        JobKind.chat,
        owner="worker-that-crashed",
        now="2026-07-28T12:00:00Z",
        lease_expires_at="2026-07-28T12:05:00Z",
    )
    assert leased is not None
    running = JobRecord.model_validate(
        leased.model_copy(
            update={"state": JobState.running, "updated_at": "2026-07-28T12:00:01Z"}
        ).model_dump()
    )
    runtime.database.replace_job(running, expected_state=JobState.leased, event_type="running")
    run_id = f"ragi-run:{running.job_id}:1"
    report = services.answer_question(
        QuestionSpec(
            question_id=message.message_id,
            question=message.question,
            wiki_title=message.question,
        ),
        session_id=session.session_id,
        run_id=run_id,
    )
    runtime.store.write_question_report(run_id, canonical_json_bytes(report))

    repaired = RagiReconciler(
        manager.library_root,
        runtime.database,
        manager,
        now=datetime(2026, 7, 28, 12, 2, tzinfo=UTC),
        runtime=runtime,
    ).run()

    assert repaired.repaired_receipts == 1
    assert runtime.database.get_job(running.job_id).state == JobState.completed
    assert runtime.database.get_message(message.message_id).answer_text


def test_startup_reconciliation_does_not_requeue_attempted_pre_v6_chat(
    tmp_path: Path,
) -> None:
    runtime, manager, services = _runtime(tmp_path)
    session = runtime.create_session()
    submitted = runtime.submit_question(
        session.session_id,
        "Did the legacy external call finish?",
        idempotency_key="chat:legacy-indeterminate",
    )
    leased = runtime.database.claim_next_job(
        JobKind.chat,
        owner="legacy-worker-that-disappeared",
        now="2026-07-28T12:00:00Z",
        lease_expires_at="2026-07-28T12:01:00Z",
    )
    assert leased is not None and leased.attempt_count == 1
    with runtime.database.connect() as connection:
        connection.execute("DELETE FROM schema_migrations WHERE version = 6")
        for table in (
            "application_effect_events",
            "application_effects",
            "semantic_budget_reservations",
            "semantic_invocation_events",
            "semantic_invocations",
            "question_executions",
        ):
            connection.execute(f"DROP TABLE {table}")

    runtime.database.initialize()
    with runtime.database.connect() as connection:
        row = connection.execute(
            "SELECT state, record_json FROM question_executions WHERE job_id = ?",
            (leased.job_id,),
        ).fetchone()
    assert row is not None
    assert row["state"] == (
        DurableQuestionExecutionState.external_execution_indeterminate.value
    )
    assert row["record_json"] is None

    report = RagiReconciler(
        manager.library_root,
        runtime.database,
        manager,
        now=datetime(2026, 7, 28, 12, 2, tzinfo=UTC),
        runtime=runtime,
    ).run()

    terminal = runtime.database.get_job(leased.job_id)
    assert report.indeterminate_external_executions == 1
    assert terminal.state == JobState.terminal_failure
    assert terminal.error_code == "external_execution_indeterminate"
    assert terminal.retryable is False
    assert services.questions == []
    message = runtime.database.get_message(submitted.message_id)
    assert message.job.state == JobState.terminal_failure
    assert message.answer_text is None


def test_startup_reconciliation_repairs_attempted_pre_v6_chat_with_report(
    tmp_path: Path,
) -> None:
    runtime, manager, services = _runtime(tmp_path)
    session = runtime.create_session()
    submitted = runtime.submit_question(
        session.session_id,
        "Did the legacy run write a complete result?",
        idempotency_key="chat:legacy-complete-report",
    )
    leased = runtime.database.claim_next_job(
        JobKind.chat,
        owner="legacy-worker-after-report",
        now="2026-07-28T12:00:00Z",
        lease_expires_at="2026-07-28T12:01:00Z",
    )
    assert leased is not None and leased.attempt_count == 1
    running = JobRecord.model_validate(
        leased.model_copy(
            update={"state": JobState.running, "updated_at": "2026-07-28T12:00:01Z"}
        ).model_dump()
    )
    runtime.database.replace_job(
        running,
        expected_state=JobState.leased,
        event_type="running",
    )
    report = services.answer_question(
        QuestionSpec(
            question_id=submitted.message_id,
            question=submitted.question,
            wiki_title=submitted.question,
        ),
        session_id=session.session_id,
        run_id=f"ragi-run:{running.job_id}:1",
    )
    runtime.store.write_question_report(report.run_id, canonical_json_bytes(report))
    services.questions.clear()
    with runtime.database.connect() as connection:
        connection.execute("DELETE FROM schema_migrations WHERE version = 6")
        for table in (
            "application_effect_events",
            "application_effects",
            "semantic_budget_reservations",
            "semantic_invocation_events",
            "semantic_invocations",
            "question_executions",
        ):
            connection.execute(f"DROP TABLE {table}")

    runtime.database.initialize()
    reconciliation = RagiReconciler(
        manager.library_root,
        runtime.database,
        manager,
        now=datetime(2026, 7, 28, 12, 2, tzinfo=UTC),
        runtime=runtime,
    ).run()

    completed = runtime.database.get_job(running.job_id)
    assert reconciliation.repaired_receipts == 1
    assert reconciliation.indeterminate_external_executions == 0
    assert completed.state == JobState.completed
    assert services.questions == []
    message = runtime.database.get_message(submitted.message_id)
    assert message.answer_text == services.answer_text


def test_durable_indeterminate_execution_is_not_overridden_by_coincident_report(
    tmp_path: Path,
) -> None:
    runtime, manager, services = _runtime(tmp_path)
    session = runtime.create_session()
    submitted = runtime.submit_question(
        session.session_id,
        "Could an uncertain durable call be resumed?",
        idempotency_key="chat:durable-indeterminate-with-report",
    )
    leased = runtime.database.claim_next_job(
        JobKind.chat,
        owner="durable-worker-with-uncertain-call",
        now="2026-07-28T12:00:00Z",
        lease_expires_at="2026-07-28T12:01:00Z",
    )
    assert leased is not None
    running_job = JobRecord.model_validate(
        leased.model_copy(
            update={"state": JobState.running, "updated_at": "2026-07-28T12:00:01Z"}
        ).model_dump()
    )
    runtime.database.replace_job(
        running_job,
        expected_state=JobState.leased,
        event_type="running",
    )
    snapshot = runtime.store.active_snapshot()
    assert snapshot is not None
    prepared = DurableQuestionExecution(
        question_execution_id=make_question_execution_id(
            running_job.job_id,
            submitted.message_id,
        ),
        job_id=running_job.job_id,
        message_id=submitted.message_id,
        session_id=session.session_id,
        submission_digest=canonical_digest({"question": submitted.question}),
        question_digest=text_digest(submitted.question),
        corpus_generation_id=snapshot.generation.generation_id,
        corpus_root_digest=snapshot.generation.corpus_root_digest,
        access_scope_digest=canonical_digest({"scope": "test"}),
        application_profile_id="application:test",
        application_profile_digest=canonical_digest({"application": "test"}),
        semantic_profile_id="semantic:test",
        semantic_profile_digest=canonical_digest({"semantic": "test"}),
        disclosure_authority_digest=canonical_digest({"authority": "test"}),
        state=DurableQuestionExecutionState.prepared,
        payload_retention_state="retained",
        revision=0,
        created_at=submitted.created_at,
        updated_at="2026-07-28T12:00:01Z",
    )
    runtime.invocation_ledger.bind_question_execution(prepared)
    durable_running = DurableQuestionExecution.model_validate(
        {
            **prepared.model_dump(mode="json"),
            "state": DurableQuestionExecutionState.running,
            "revision": 1,
        }
    )
    runtime.invocation_ledger.transition_question_execution(
        durable_running,
        expected_state=DurableQuestionExecutionState.prepared,
        expected_revision=0,
    )
    indeterminate = DurableQuestionExecution.model_validate(
        {
            **durable_running.model_dump(mode="json"),
            "state": DurableQuestionExecutionState.external_execution_indeterminate,
            "revision": 2,
        }
    )
    runtime.invocation_ledger.transition_question_execution(
        indeterminate,
        expected_state=DurableQuestionExecutionState.running,
        expected_revision=1,
    )
    report = services.answer_question(
        QuestionSpec(
            question_id=submitted.message_id,
            question=submitted.question,
            wiki_title=submitted.question,
        ),
        session_id=session.session_id,
        run_id=f"ragi-run:{running_job.job_id}:1",
    )
    runtime.store.write_question_report(report.run_id, canonical_json_bytes(report))
    services.questions.clear()

    reconciliation = RagiReconciler(
        manager.library_root,
        runtime.database,
        manager,
        now=datetime(2026, 7, 28, 12, 2, tzinfo=UTC),
        runtime=runtime,
    ).run()

    terminal = runtime.database.get_job(running_job.job_id)
    assert reconciliation.repaired_receipts == 0
    assert reconciliation.indeterminate_external_executions == 1
    assert terminal.state == JobState.terminal_failure
    assert terminal.error_code == "external_execution_indeterminate"
    assert services.questions == []
    message = runtime.database.get_message(submitted.message_id)
    assert message.answer_text is None


def test_startup_reconciliation_restores_durable_publication_before_answer(
    tmp_path: Path,
) -> None:
    runtime, manager, services = _runtime(tmp_path)
    session = runtime.create_session()
    message = runtime.submit_question(
        session.session_id,
        "What does durable restart establish?",
        idempotency_key="chat:durable-repair",
    )
    leased = runtime.database.claim_next_job(
        JobKind.chat,
        owner="durable-worker-that-crashed",
        now="2026-07-28T12:00:00Z",
        lease_expires_at="2026-07-28T12:05:00Z",
    )
    assert leased is not None
    running = JobRecord.model_validate(
        leased.model_copy(
            update={"state": JobState.running, "updated_at": "2026-07-28T12:00:01Z"}
        ).model_dump()
    )
    runtime.database.replace_job(
        running,
        expected_state=JobState.leased,
        event_type="running",
    )
    snapshot = runtime.store.active_snapshot()
    assert snapshot is not None
    prepared = DurableQuestionExecution(
        question_execution_id=make_question_execution_id(
            running.job_id,
            message.message_id,
        ),
        job_id=running.job_id,
        message_id=message.message_id,
        session_id=session.session_id,
        submission_digest=canonical_digest({"question": message.question}),
        question_digest=text_digest(message.question),
        corpus_generation_id=snapshot.generation.generation_id,
        corpus_root_digest=snapshot.generation.corpus_root_digest,
        access_scope_digest=canonical_digest({"scope": "test"}),
        application_profile_id="application:test",
        application_profile_digest=canonical_digest({"application": "test"}),
        semantic_profile_id="semantic:test",
        semantic_profile_digest=canonical_digest({"semantic": "test"}),
        disclosure_authority_digest=canonical_digest({"authority": "test"}),
        state=DurableQuestionExecutionState.prepared,
        payload_retention_state="retained",
        revision=0,
        created_at=message.created_at,
        updated_at="2026-07-28T12:00:01Z",
    )
    runtime.invocation_ledger.bind_question_execution(prepared)
    durable_running = DurableQuestionExecution.model_validate(
        {
            **prepared.model_dump(mode="json"),
            "state": DurableQuestionExecutionState.running,
            "revision": 1,
        }
    )
    runtime.invocation_ledger.transition_question_execution(
        durable_running,
        expected_state=DurableQuestionExecutionState.prepared,
        expected_revision=0,
    )
    run_id = f"ragi-run:{running.job_id}:1"
    report = services.answer_question(
        QuestionSpec(
            question_id=message.message_id,
            question=message.question,
            wiki_title=message.question,
        ),
        session_id=session.session_id,
        run_id=run_id,
    )
    runtime.store.write_question_report(run_id, canonical_json_bytes(report))

    repaired = RagiReconciler(
        manager.library_root,
        runtime.database,
        manager,
        now=datetime(2026, 7, 28, 12, 2, tzinfo=UTC),
        runtime=runtime,
    ).run()

    assert repaired.repaired_receipts == 1
    assert runtime.database.get_job(running.job_id).state == JobState.completed
    execution = runtime.invocation_ledger.question_execution_for_job(running.job_id)
    assert execution is not None
    assert execution.state == DurableQuestionExecutionState.completed
    effect = runtime.invocation_ledger.application_effects_for_question(
        execution.question_execution_id
    )[-1]
    assert effect.state == ApplicationEffectState.applied


def test_queued_ingestion_cancellation_is_durable_and_preserves_input(tmp_path: Path) -> None:
    runtime, manager, services = _runtime(tmp_path)
    with runtime.body_operation():
        admission = manager.admit_stream(
            "cancel.pdf", BytesIO(b"%PDF-1.4 fixture"), idempotency_key="cancel-doc"
        )
    job = runtime.cancel_ingestion_job(admission.job.job_id)
    assert job.state == JobState.terminal_failure and job.error_code == "cancelled"
    assert runtime.database.has_job_event(job.job_id, "cancellation_requested")
    assert runtime.process_one(JobKind.ingestion) is None
    assert not services.ingested
    assert (manager.library_root / admission.upload.admitted_relative_path).exists()


def test_running_ingestion_cancellation_reaches_worker_and_preserves_input(
    tmp_path: Path, monkeypatch
) -> None:
    from super_rag.ingestion.isolation import ReconstructionWorkerCancelledError

    runtime, manager, services = _runtime(tmp_path)
    with runtime.body_operation():
        admission = manager.admit_stream(
            "cancel.pdf", BytesIO(b"%PDF-1.4 fixture"), idempotency_key="cancel-running"
        )
    entered = Event()

    def ingest(source, *, cancel_requested, **kwargs):
        entered.set()
        deadline = monotonic() + 3
        while not cancel_requested():
            assert monotonic() < deadline
            sleep(0.01)
        raise ReconstructionWorkerCancelledError("cancelled fixture")

    monkeypatch.setattr(services, "ingest_document", ingest)
    outcomes = []
    thread = Thread(target=lambda: outcomes.append(runtime.process_one(JobKind.ingestion)))
    thread.start()
    assert entered.wait(2)
    runtime.cancel_ingestion_job(admission.job.job_id)
    thread.join(3)
    assert not thread.is_alive()
    assert outcomes[0].error_code == "cancelled" and not outcomes[0].retryable
    assert (manager.library_root / admission.upload.admitted_relative_path).exists()
    assert not runtime._index_cancellations


@pytest.mark.parametrize("code", ["ollama_output_limit_reached", "ollama_context_capacity_exceeded", "semantic_invalid_output"])
def test_reasoning_failure_keeps_specific_error_without_repeating_job(tmp_path, monkeypatch, code):
    from super_rag.semantic.providers import SemanticProviderUnavailableError
    from super_rag.semantic.runtime import SemanticInvalidOutputError

    runtime, _, _ = _runtime(tmp_path)
    session = runtime.create_session()
    submitted = runtime.submit_question(session.session_id, "A question", idempotency_key="specific-error")

    def fail(*args, **kwargs):
        if code == "semantic_invalid_output":
            raise SemanticInvalidOutputError("private rejected model output")
        raise SemanticProviderUnavailableError(code)

    monkeypatch.setattr(runtime, "_process_chat", fail)
    failed = runtime.process_one(JobKind.chat)
    assert failed.state == JobState.terminal_failure
    assert failed.error_code == code
    assert not failed.retryable
    assert runtime.database.get_message(submitted.message_id).job.error_code == code
    assert runtime.process_one(JobKind.chat) is None


def test_saved_topic_route_gets_private_trace(tmp_path, monkeypatch):
    from super_rag.ragi.contracts import ChatProjectScope, SavedProjectVersion

    runtime, _, _ = _runtime(tmp_path)
    runtime.qa_trace_root = tmp_path / 'traces'
    session = runtime.create_session()
    submitted = runtime.submit_question(session.session_id, 'Trace selected topic', idempotency_key='saved-trace')
    message = runtime.database.get_message(submitted.message_id)
    scope = ChatProjectScope(projects=(SavedProjectVersion(
        project_id='knowledge-body:' + 'a' * 32, title='Test topic',
        version_id='knowledge-body-version:' + 'b' * 32,
        manifest_digest='sha256:' + 'c' * 64,
        corpus_generation_id=runtime.store.active_snapshot().generation.generation_id,
    ),), explicit_selection=True)
    runtime.database.replace_message(message.model_copy(update={'project_scope': scope}))
    monkeypatch.setattr(runtime, '_process_saved_project_chat', lambda running, message, cancellation: runtime._complete_cancelled_chat(running))
    completed = runtime.process_one(JobKind.chat)
    assert completed.chat_outcome == TerminalOutcomeKind.cancelled
    folder = next(runtime.qa_trace_root.iterdir())
    assert 'Terminal status: cancelled' in (folder / '18_execution_log.txt').read_text()


def test_unsearched_topic_does_not_claim_budget_exhaustion():
    from super_rag.ragi.contracts import ProjectSearchOutcome
    from super_rag.ragi.saved_project_search import SavedProjectSearch

    search = object.__new__(SavedProjectSearch)
    project = SimpleNamespace(project_id='knowledge-body:' + 'a' * 32)
    search._projects = (project,)
    search._status = {}
    search._counts = {}
    search.reading_report = None
    search.citations = {}
    unsearched, = search.statuses(set(), set())
    assert unsearched.outcome.value == 'not_searched'
    assert unsearched.reading is None
    search._status[project.project_id] = ProjectSearchOutcome.budget_exhausted
    assert search.statuses(set(), set())[0].outcome == ProjectSearchOutcome.budget_exhausted
