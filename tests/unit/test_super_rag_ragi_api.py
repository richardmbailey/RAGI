"""HTTP contract tests for the first runnable RAGI page."""

from __future__ import annotations

import hashlib
import shutil
import time
from datetime import UTC, datetime
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import super_rag.ragi.api as ragi_api
import super_rag.ragi.knowledge_body as knowledge_body_module
from super_rag.library.application_profiles import (
    application_runtime_profile_by_id,
    hierarchical_document_candidate_application_profile,
    integrated_profile_for_application,
)
from super_rag.library.contracts import (
    InboxRunReport,
    IngestReceipt,
    IngestStatus,
    QuestionResult,
    QuestionRunReport,
    QuestionSessionResult,
    QuestionSpec,
)
from super_rag.library.ordinary_hierarchical import (
    build_ordinary_hierarchical_question_executor,
)
from super_rag.library.provider import (
    RAGI_TABLE_ROUTING_PROFILE,
    LocalLibraryIndexCache,
    library_efficiency_profile_by_id,
    library_retrieval_profile_by_id,
)
from super_rag.library.reader_factory import ReaderAssembly
from super_rag.library.services import DocumentLibraryServices
from super_rag.library.store import DocumentLibraryStore
from super_rag.library.workflow import DocumentLibraryApplication
from super_rag.ragi.api import create_app
from super_rag.ragi.contracts import (
    DocumentRoutingHardeningMeasurementView,
    DocumentRoutingHardeningReadinessView,
    DocumentRoutingRollbackView,
    JobKind,
    JobProgressSnapshot,
    JobState,
    PreparationProgressStage,
    PreparationProgressStatus,
    PreparationProgressUnit,
)
from super_rag.ragi.database import RagiDatabase
from super_rag.ragi.knowledge_body import (
    KnowledgeBodyStore,
    build_active_body_closure,
    make_active_pointer,
    new_body_id,
    new_body_instance_id,
)
from super_rag.ragi.recycle_bin import FakeRecycleBinAdapter
from super_rag.ragi.repository import RepositoryReader
from super_rag.ragi.runtime import RagiRuntime
from super_rag.ragi.uploads import UploadManager
from super_rag.retrieval.answer_pipeline import ReaderVariant
from super_rag.retrieval.context_inventory import (
    CODEX_LUNA_BYTE_BOUND_CONTEXT_INVENTORY_PROFILE_V2,
    ContextInventoryArtifactStore,
    build_context_inventory,
)
from super_rag.retrieval.contracts import (
    TerminalOutcomeKind,
    canonical_digest,
    canonical_json_bytes,
    text_digest,
)
from super_rag.retrieval.hierarchical_document_runtime import (
    HierarchicalDocumentExecutionDisposition,
)
from super_rag.retrieval.learned_index_store import DenseIndexStatus
from super_rag.retrieval.learned_profiles import (
    QWEN3_8B_Q8_CHILD_BUNDLE,
    QWEN3_8B_Q8_DOCUMENT_ROUTING_BUNDLE,
)
from super_rag.retrieval.learned_retrieval_contracts import (
    EmbeddingModelProfile,
    EmbeddingProviderReadiness,
    EmbeddingReadinessState,
)
from super_rag.retrieval.ollama_embedding import (
    _RUNTIME_COMPATIBILITY_PROBE_SUITE_DIGEST,
    OllamaEmbeddingProvider,
    OllamaRuntimeCompatibilityCandidate,
)
from super_rag.runtime.integrated_profile import PRODUCTION_INTEGRATED_PROFILE
from super_rag.runtime.progress import (
    QuestionProgressCallback,
    QuestionProgressStage,
    QuestionProgressStatus,
    QuestionProgressUpdate,
)
from super_rag.semantic.profiles import semantic_pipeline_profile_by_id
from super_rag.semantic.runtime import SemanticDisclosureAuthority
from super_rag.version import RAGI_RELEASE_ID
from super_rag.wiki.routing_contracts import (
    QUERY_PLANNED_EVIDENCE_LANES,
    UTILITY_SEED_PRODUCTION_EVIDENCE_LANES,
    evidence_lane_profile_by_id,
)
from tests.unit.test_super_rag_document_library import (
    SOURCE,
    _Clock,
    _FixtureReconstructor,
)
from tests.unit.test_super_rag_ordinary_hierarchical import _document_plan
from tests.unit.test_super_rag_preserved_semantic_answer import (
    _answer as _preserved_answer,
)
from tests.unit.test_super_rag_preserved_semantic_answer import (
    _request as _preserved_request,
)


class _ApiServices:
    def __init__(self, *, corpus_generation_id: str, evidence_id: str) -> None:
        self.corpus_generation_id = corpus_generation_id
        self.evidence_id = evidence_id

    def ingest_document(
        self,
        source: Path,
        *,
        run_id: str,
        original_name: str | None = None,
        declared_language: str | None = None,
    ) -> InboxRunReport:
        del original_name, declared_language
        receipt = IngestReceipt(
            receipt_id="receipt:api",
            source_name=source.name,
            raw_digest=f"sha256:{'a' * 64}",
            status=IngestStatus.quarantined,
            processed_at="2026-07-28T12:00:01Z",
            archived_relative_path="quarantine/api/paper.pdf",
            reason="synthetic API boundary fixture",
        )
        application_root = source.parent.parent
        body_store = KnowledgeBodyStore(application_root)
        receipt_root = (
            body_store.active_body_root
            if body_store.read_active_pointer() is not None
            else application_root
        )
        DocumentLibraryStore(receipt_root).write_receipt(
            receipt.receipt_id,
            canonical_json_bytes(receipt),
        )
        source.unlink()
        return InboxRunReport(
            run_id=run_id,
            started_at="2026-07-28T12:00:00Z",
            completed_at="2026-07-28T12:00:01Z",
            receipts=(receipt,),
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
        if progress is not None:
            progress(
                QuestionProgressUpdate(
                    stage=QuestionProgressStage.checking_evidence,
                    status=QuestionProgressStatus.completed,
                    safe_message="The admitted evidence is sufficient for an answer.",
                )
            )
        return QuestionRunReport(
            run_id=run_id,
            plan_id="plan:api",
            corpus_generation_id=self.corpus_generation_id,
            started_at="2026-07-28T12:00:00Z",
            completed_at="2026-07-28T12:00:01Z",
            sessions=(
                QuestionSessionResult(
                    session_id=session_id,
                    questions=(
                        QuestionResult(
                            question_id=question.question_id,
                            request_id="request:api",
                            terminal_outcome=TerminalOutcomeKind.completed.value,
                            answer_text="The API answer is grounded.",
                            evidence_ids=(self.evidence_id,),
                            wiki_lane_used=False,
                            full_corpus_search_avoided=False,
                            expected_terms_passed=None,
                            wiki_admission_status="accepted",
                            wiki_revision_id="wiki-revision:api",
                            evidence_lane_profile_id=(
                                question.evidence_lane_profile_id
                                or "ragi-evidence-lanes-production.v1"
                            ),
                        ),
                    ),
                ),
            ),
            final_wiki_generation_id="wiki-generation:api",
        )


def _client(
    tmp_path: Path,
    *,
    with_corpus: bool = False,
    bootstrap_security: bool = True,
    run_workers: bool = True,
    answer_detail_supported: bool = False,
    project_selection_enabled: bool = False,
) -> TestClient:
    root = tmp_path / "library"
    identities = count(1)
    bodies = KnowledgeBodyStore(root)
    bodies.active_body_root.mkdir(parents=True)
    database = RagiDatabase(root)
    corpus_generation_id = "corpus:unused"
    evidence_id = "source-leaf:unused"
    if with_corpus:
        store = DocumentLibraryStore(bodies.active_body_root)
        application = DocumentLibraryApplication(
            store,
            reconstructor=_FixtureReconstructor(),
            now=_Clock(),
        )
        application.initialize()
        shutil.copyfile(SOURCE, store.inbox / "api-citation-source.pdf")
        application.process_inbox(run_id="api-fixture:corpus")
        snapshot = store.active_snapshot()
        assert snapshot is not None
        corpus_generation_id = snapshot.generation.generation_id
        evidence_id = f"source-leaf:{snapshot.leaves[0].leaf_id.removeprefix('leaf:')}"
    else:
        DocumentLibraryStore(bodies.active_body_root).initialize()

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

    def clock() -> datetime:
        return datetime(2026, 7, 28, 12, 0, tzinfo=UTC)

    runtime = RagiRuntime(
        root,
        database,
        _ApiServices(
            corpus_generation_id=corpus_generation_id,
            evidence_id=evidence_id,
        ),
        now=clock,
        identity=lambda: f"api-identity-{next(identities)}",
        answer_detail_supported=answer_detail_supported,
    )
    uploads = UploadManager(
        root,
        database,
        now=clock,
        identity=lambda: "api-upload",
    )
    app = create_app(
        root,
        runtime=runtime,
        upload_manager=uploads,
        repository=RepositoryReader(bodies.active_body_root, database),
        recycle_bin=FakeRecycleBinAdapter(tmp_path / "fake-trash"),
        run_workers=run_workers,
        project_selection_enabled=project_selection_enabled,
    )
    client = TestClient(app)
    if bootstrap_security:
        browser_session = client.get("/api/v1/browser-session")
        client.headers.update(
            {
                "Origin": "http://testserver",
                "X-CSRF-Token": browser_session.json()["csrf_token"],
            }
        )
    return client


def _bootstrap_empty_current_body(root: Path, *, body_id: str | None = None) -> DocumentLibraryStore:
    bodies = KnowledgeBodyStore(root)
    bodies.active_body_root.mkdir(parents=True)
    store = DocumentLibraryStore(bodies.active_body_root)
    store.initialize()
    closure = build_active_body_closure(bodies.active_body_root)
    bodies.bootstrap_active_pointer(
        make_active_pointer(
            body_id=body_id or new_body_id(),
            working_instance_id=new_body_instance_id(),
            active_epoch=1,
            mutation_sequence=0,
            component_roots=closure.component_roots,
            body_root_digest=closure.root_digest,
            activated_at="2026-07-28T12:00:00Z",
        )
    )
    return store


def test_create_app_reuses_one_authenticated_document_store(tmp_path: Path) -> None:
    root = tmp_path / "shared-document-store"
    _bootstrap_empty_current_body(root)

    app = create_app(root, run_workers=False)

    assert app.state.runtime.store is app.state.repository.store
    assert app.state.runtime.store is app.state.wiki_reader.library


def test_incremental_body_closure_reuses_the_shared_document_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "shared-closure-document-store"
    store = _bootstrap_empty_current_body(root)
    application = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(),
        now=_Clock(),
    )
    source = store.inbox / "shared-closure.pdf"
    shutil.copyfile(SOURCE, source)
    observed_stores: list[DocumentLibraryStore | None] = []
    build_roots = knowledge_body_module.build_incremental_document_append_roots

    def observe_roots(body_root: Path, **kwargs):  # type: ignore[no-untyped-def]
        observed_stores.append(kwargs.get("document_store"))
        return build_roots(body_root, **kwargs)

    monkeypatch.setattr(
        knowledge_body_module,
        "build_incremental_document_append_roots",
        observe_roots,
    )

    application.process_document(source, run_id="api-fixture:shared-closure")

    assert observed_stores[-1] is store


def test_ragi_shell_health_and_security_headers(tmp_path: Path) -> None:
    client = _client(tmp_path)

    page = client.get("/")
    health = client.get("/api/v1/health")

    assert page.status_code == 200
    assert "<title>RAGI</title>" in page.text
    assert "Expert evaluation controls" in page.text
    assert page.headers["cache-control"] == "no-cache"
    assert client.get("/static/app.js").headers["cache-control"] == "no-cache"
    assert "default-src 'self'" in page.headers["content-security-policy"]
    assert page.headers["x-content-type-options"] == "nosniff"
    assert health.json()["api_ready"] is True
    assert health.json()["release_id"] == RAGI_RELEASE_ID
    assert health.json()["corpus_ready"] is False
    assert health.json()["specialisation"] == {
        "schema_version": "ragi-api.v1",
        "mode": "disabled",
        "readiness": "warming",
        "graph_growth_enabled": True,
        "message": (
            "Specialisation ranking is disabled. The verified question graph can still grow."
        ),
    }
    operations = client.get("/api/v1/operations/health")
    assert operations.json()["database_integrity"] == "ok"
    assert operations.json()["filesystem_free_bytes"] > 0
    assert client.get("/api/v1/documents").json()["items"] == []
    assert client.get("/api/v1/wiki/graph").status_code == 503
    profiles = client.get("/api/v1/evidence-lane-profiles").json()
    assert profiles["default_profile_id"] == "ragi-evidence-lanes-production.v1"
    assert len(profiles["profiles"]) == 20
    assert "ragi-evidence-lanes-query-planned.v1" in {
        item["profile_id"] for item in profiles["profiles"]
    }


def test_production_specialisation_reports_default_active() -> None:
    status = ragi_api._specialisation_status(
        profile=UTILITY_SEED_PRODUCTION_EVIDENCE_LANES,
        wiki_ready=True,
        semantic_provider_ready=True,
    )

    assert status.mode == "default_active"
    assert status.readiness == "ready"
    assert status.graph_growth_enabled is True
    assert status.message == ("Semantic graph routes and bounded use-based ordering are active.")


def test_document_routing_surface_is_byte_absent_from_ordinary_route(
    tmp_path: Path,
) -> None:
    client = _client(tmp_path, run_workers=False)

    responses = {
        endpoint: client.get(endpoint).content
        for endpoint in (
            "/api/v1/health",
            "/api/v1/documents",
            "/api/v1/learned-retrieval",
        )
    }
    # Only the release label may differ from the historical wire response.
    health = responses["/api/v1/health"]
    release = f'"release_id":"{RAGI_RELEASE_ID}"'.encode()
    assert health.count(release) == 1
    unchanged = {
        **responses,
        "/api/v1/health": health.replace(release, b'"release_id":"v0.42"', 1),
    }
    response_digests = {
        endpoint: hashlib.sha256(body).hexdigest() for endpoint, body in unchanged.items()
    }

    assert response_digests == {
        "/api/v1/health": ("31f3661fda52005cbce24d7e8ab433f2e2becbf19107c5f7f344a15bb32e4b57"),
        "/api/v1/documents": ("f8b68fde764a6f8737a02c128e021bf90ddd7b9c31193816593a02636e4dc585"),
        "/api/v1/learned-retrieval": (
            "0cf33adedd6e892d06e8d3eb97bd3e7bf6fd01be8f68779e25e2139383026084"
        ),
    }
    assert all(b"document_routing" not in body for body in responses.values())


def test_explicit_document_routing_route_reports_safe_corpus_readiness(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library"
    _bootstrap_empty_current_body(root)
    app = create_app(
        root,
        document_routing_profiles=QWEN3_8B_Q8_DOCUMENT_ROUTING_BUNDLE,
        run_workers=False,
    )

    client = TestClient(app)
    health = client.get("/api/v1/health").json()
    documents = client.get("/api/v1/documents").json()
    retrieval = client.get("/api/v1/learned-retrieval").json()

    for payload in (health["learned_retrieval"], documents, retrieval):
        routing = payload["document_routing"]
        assert routing == {
            "schema_version": "ragi-api.v1",
            "kind": "dense",
            "required": True,
            "state": "corpus_not_ready",
            "generation_id": None,
            "component_profile_digest": (QWEN3_8B_Q8_DOCUMENT_ROUTING_BUNDLE.index.digest),
            "manifest_digest": None,
            "active_job": None,
            "retryable_job": None,
            "terminal_job": None,
            "reason_code": "document_routing_corpus_not_ready",
        }
    assert "document_routing_not_ready" in health["reasons"]
    serialized = str((health, documents, retrieval))
    assert "raw query" not in serialized.casefold()
    assert "source text" not in serialized.casefold()


def test_explicit_hardening_projection_fails_closed_when_its_generation_is_stale(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library"
    _bootstrap_empty_current_body(root)
    hardening = DocumentRoutingHardeningReadinessView(
        overall_state="ready",
        route_state="ready",
        local_retrieval_state="ready",
        recovery_state="ready",
        generation_id="generation:previous",
        access_scope_digest=canonical_digest({"access": "fixture"}),
        routing_index_profile_digest=(QWEN3_8B_Q8_DOCUMENT_ROUTING_BUNDLE.index.digest),
        route_profile_digest=canonical_digest({"profile": "route"}),
        local_profile_digest=canonical_digest({"profile": "local"}),
        recovery_profile_digest=canonical_digest({"profile": "recovery"}),
        routing_manifest_digest=canonical_digest({"manifest": "previous"}),
        measurement_id="measurement:previous",
        rollback_record_id="rollback:previous",
        measurement=DocumentRoutingHardeningMeasurementView(
            measurement_id="measurement:previous",
            indexing_duration_ms=1,
            index_byte_size=100,
            dense_matrix_byte_size=32,
            indexed_document_count=1,
            route_duration_ms=1,
            local_query_duration_ms=1,
            recovery_duration_ms=1,
            peak_traced_memory_bytes=1024,
            routed_document_count=1,
            recovery_document_count=1,
            route_lexical_candidate_count=1,
            route_learned_candidate_count=1,
            route_fused_candidate_count=1,
            phase4_local_candidate_work_count=1,
            phase4_local_candidate_count=1,
            phase5_local_candidate_count=1,
            pre_assessment_candidate_count=2,
            measured_request_count=1,
            fallback_count=0,
            local_embedding_input_count=1,
            local_embedding_computed_count=1,
            local_embedding_reused_count=0,
            local_embedding_batch_count=1,
            query_vector_dispatch_count=1,
            query_vector_reuse_count=2,
            added_query_vector_dispatch_count=0,
            service_semantic_call_count=0,
            added_service_semantic_call_count=0,
            semantic_input_count=1,
            provider_input_token_count=0,
            provider_output_token_count=0,
            disclosure_count=1,
            evidence_count=1,
            evidence_pack_character_count=100,
            citation_count=1,
            claim_count=1,
            composition_count=1,
            factual_review_count=0,
            usefulness_review_count=0,
        ),
        rollback=DocumentRoutingRollbackView(
            rollback_record_id="rollback:previous",
            action="deactivate_explicit_document_routing",
            retained_index=True,
            retained_observations=True,
            ordinary_profile_unchanged=True,
            baseline_application_profile_digest=canonical_digest({"profile": "application"}),
            baseline_retrieval_profile_digest=canonical_digest({"profile": "retrieval"}),
        ),
    )
    client = TestClient(
        create_app(
            root,
            document_routing_profiles=QWEN3_8B_Q8_DOCUMENT_ROUTING_BUNDLE,
            document_routing_hardening=hardening,
            run_workers=False,
        )
    )

    health = client.get("/api/v1/health").json()
    projected = health["learned_retrieval"]["document_routing_hardening"]

    assert projected["activation"] == "explicit_development_only"
    assert projected["overall_state"] == "not_ready"
    assert projected["route_state"] == "stale"
    assert projected["measurement_id"] is None
    assert projected["limitation_code"] == "document_routing_hardening_identity_stale"
    assert "document_routing_hardening_not_ready" in health["reasons"]
    assert (
        "document_routing_hardening"
        not in TestClient(create_app(root, run_workers=False)).get("/api/v1/health").text
    )


def test_document_routing_surface_rejects_a_passage_profile(tmp_path: Path) -> None:
    _bootstrap_empty_current_body(tmp_path)

    with pytest.raises(ValueError, match="routing-only projection"):
        create_app(
            tmp_path,
            document_routing_profiles=QWEN3_8B_Q8_CHILD_BUNDLE,
            run_workers=False,
        )


def test_explicit_document_routing_route_reports_generation_bound_missing_index(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library"
    store = _bootstrap_empty_current_body(root)
    application = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(),
        now=_Clock(),
    )
    application.initialize()
    shutil.copyfile(SOURCE, store.inbox / "routing-readiness.pdf")
    application.process_inbox(run_id="routing-readiness:corpus")
    snapshot = store.active_snapshot()
    assert snapshot is not None
    pointer = KnowledgeBodyStore(root).read_active_pointer()
    assert pointer is not None
    KnowledgeBodyStore(root).record_active_mutation(
        expected_binding=pointer.binding,
        updated_at="2026-07-28T12:00:01Z",
    )
    app = create_app(
        root,
        document_routing_profiles=QWEN3_8B_Q8_DOCUMENT_ROUTING_BUNDLE,
        run_workers=False,
    )

    client = TestClient(app)
    health_routing = client.get("/api/v1/health").json()["learned_retrieval"]["document_routing"]
    library_routing = client.get("/api/v1/documents").json()["document_routing"]

    assert health_routing == library_routing
    assert health_routing["state"] == "not_ready"
    assert health_routing["reason_code"] == "document_routing_index_missing"
    assert health_routing["generation_id"] == snapshot.generation.generation_id
    assert health_routing["component_profile_digest"] == (
        QWEN3_8B_Q8_DOCUMENT_ROUTING_BUNDLE.index.digest
    )


def test_health_reports_the_exact_application_runtime_profile(tmp_path: Path) -> None:
    profile_digest = "sha256:" + "a" * 64
    app = create_app(
        tmp_path,
        reader_assembly=ReaderAssembly(
            reader_variant=ReaderVariant.legacy,
            semantic_requirement_grounder=None,
            integrated_profile=PRODUCTION_INTEGRATED_PROFILE,
            application_runtime_profile_id="ragi-application-test.v1",
            application_runtime_profile_digest=profile_digest,
        ),
        run_workers=False,
    )

    health = TestClient(app).get("/api/v1/health").json()

    assert health["application_runtime_profile_id"] == "ragi-application-test.v1"
    assert health["application_runtime_profile_digest"] == profile_digest


def test_long_form_candidate_health_advertises_accurate_answer_detail_labels(
    tmp_path: Path,
) -> None:
    application_profile = application_runtime_profile_by_id("ragi-application-v0.4")
    semantic_profile = semantic_pipeline_profile_by_id(
        application_profile.semantic_pipeline_profile_id
    )
    app = create_app(
        tmp_path,
        reader_assembly=ReaderAssembly(
            reader_variant=ReaderVariant(application_profile.reader_variant),
            semantic_requirement_grounder=None,
            integrated_profile=integrated_profile_for_application(application_profile),
            semantic_pipeline_profile=semantic_profile,
            application_runtime_profile_id=application_profile.profile_id,
            application_runtime_profile_digest=application_profile.profile_digest,
        ),
        retrieval_profile=library_retrieval_profile_by_id(application_profile.retrieval_profile_id),
        evidence_lane_profile=evidence_lane_profile_by_id(
            application_profile.evidence_lane_profile_id
        ),
        efficiency_profile=library_efficiency_profile_by_id(
            application_profile.efficiency_profile_id
        ),
        run_workers=False,
    )

    health = TestClient(app).get("/api/v1/health").json()
    presentations = {item["mode"]: item for item in health["answer_detail_presentations"]}

    assert health["answer_detail_default"] == "standard"
    assert presentations["brief"]["long_form_structured_analysis"] is False
    assert presentations["standard"]["long_form_structured_analysis"] is False
    assert presentations["expanded"]["label"] == ("Expanded — Long-form, structured analysis")
    assert presentations["expanded"]["policy_id"] == ("ragi-answer-detail-expanded-long-form.v1")
    assert presentations["expanded"]["long_form_structured_analysis"] is True
    assert "1,500 to 3,000 words" in presentations["expanded"]["description"]


def test_v01_app_installs_the_ordinary_hierarchical_executor_and_inventory_job(
    tmp_path: Path,
) -> None:
    _bootstrap_empty_current_body(tmp_path)
    application_profile = application_runtime_profile_by_id("ragi-application-v0.1")
    semantic_profile = semantic_pipeline_profile_by_id(
        application_profile.semantic_pipeline_profile_id
    )
    app = create_app(
        tmp_path,
        reader_assembly=ReaderAssembly(
            reader_variant=ReaderVariant(application_profile.reader_variant),
            semantic_requirement_grounder=None,
            integrated_profile=integrated_profile_for_application(application_profile),
            semantic_pipeline_profile=semantic_profile,
            application_runtime_profile_id=application_profile.profile_id,
            application_runtime_profile_digest=application_profile.profile_digest,
        ),
        retrieval_profile=library_retrieval_profile_by_id(application_profile.retrieval_profile_id),
        evidence_lane_profile=evidence_lane_profile_by_id(
            application_profile.evidence_lane_profile_id
        ),
        efficiency_profile=library_efficiency_profile_by_id(
            application_profile.efficiency_profile_id
        ),
        run_workers=False,
    )

    application = app.state.runtime.services.application
    assert application.ordinary_hierarchical_executor is not None
    assert JobKind.context_inventory in app.state.runtime.index_job_handlers

    client = TestClient(app)
    capability = client.get("/api/v1/health").json()["hierarchical_document_reading"]
    assert capability["selected_for_ordinary_questions"] is True
    assert capability["state"] == "not_ready"
    assert capability["limitation_code"] == "missing_or_invalid"

    original_executor = application.ordinary_hierarchical_executor
    before = client.get("/api/v1/knowledge-bodies").json()["active_pointer"]
    browser_session = client.get("/api/v1/browser-session").json()
    client.headers.update(
        {
            "Origin": "http://testserver",
            "X-CSRF-Token": browser_session["csrf_token"],
        }
    )
    switched = client.post(
        "/api/v1/knowledge-bodies/new",
        json={
            "command": {
                "idempotency_key": "v01-hierarchical-new-body",
                "expected_pointer_digest": before["pointer_digest"],
                "expected_body_id": before["body_id"],
                "expected_working_instance_id": before["working_instance_id"],
                "dirty_decision": "discard_current",
            }
        },
    )

    assert switched.status_code == 200
    rebound_application = app.state.runtime.services.application
    rebound_executor = rebound_application.ordinary_hierarchical_executor
    assert rebound_executor is not None
    assert rebound_executor is not original_executor
    assert rebound_executor.store.root == app.state.knowledge_bodies.active_body_root
    assert rebound_executor.inventory_store.root == (
        app.state.knowledge_bodies.active_body_root / "derived" / "hierarchical-document-reading"
    )
    assert JobKind.context_inventory in app.state.runtime.index_job_handlers


def test_chat_worker_dispatches_to_the_production_hierarchical_bridge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "library"
    store = _bootstrap_empty_current_body(root)
    application_profile = application_runtime_profile_by_id("ragi-application-v0.1")
    semantic_profile = semantic_pipeline_profile_by_id(
        application_profile.semantic_pipeline_profile_id
    )
    candidate = hierarchical_document_candidate_application_profile()
    executor = build_ordinary_hierarchical_question_executor(
        store=store,
        retrieval_profile_id=candidate.base_retrieval_profile_id,
        retrieval_profile_digest=candidate.base_retrieval_profile_digest,
    )
    application = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(),
        now=_Clock(),
        reader_variant=ReaderVariant.claim_plan,
        semantic_pipeline_profile=semantic_profile,
        evidence_lane_profile=QUERY_PLANNED_EVIDENCE_LANES,
        application_runtime_profile_id=application_profile.profile_id,
        application_runtime_profile_digest=application_profile.profile_digest,
        ordinary_hierarchical_executor=executor,
    )
    application.initialize()
    shutil.copyfile(SOURCE, store.inbox / "api-hierarchical-source.pdf")
    application.process_inbox(run_id="api-hierarchical:corpus")
    snapshot = store.active_snapshot()
    assert snapshot is not None
    inventory = build_context_inventory(
        snapshot=snapshot,
        paragraph_structures=store.load_paragraph_structures(snapshot),
        paragraph_bundles=store.load_paragraph_bundles(snapshot),
        access_partition_digest=canonical_digest({"access_scope": ["public"]}),
        profile=CODEX_LUNA_BYTE_BOUND_CONTEXT_INVENTORY_PROFILE_V2,
    )
    ContextInventoryArtifactStore(store.root / "derived" / "hierarchical-document-reading").publish(
        inventory
    )
    question = "Read the whole document and explain the synthetic source entry."
    plan = _document_plan(question, document_id=snapshot.documents[0].document_id)

    def plan_question(self, **kwargs):
        del self, kwargs
        return plan

    monkeypatch.setattr(
        "super_rag.library.workflow.SemanticQuestionPlanner.plan",
        plan_question,
    )
    answer_template = _preserved_answer(_preserved_request())
    coordinator_calls: list[dict[str, object]] = []

    def execute_candidate(**kwargs):
        coordinator_calls.append(kwargs)
        answer_contract = kwargs["answer_contract"]
        answer = answer_template.model_copy(
            update={
                "evidence_pack": answer_template.evidence_pack.model_copy(
                    update={
                        "question_digest": text_digest(kwargs["question"]),
                        "answer_brief": answer_contract.answer_brief,
                        "answer_contract_digest": (answer_contract.answer_contract_digest),
                        "answer_contract_review_digest": (
                            answer_contract.answer_contract_review_digest
                        ),
                    }
                )
            }
        )
        source_leaf_id = kwargs["snapshot"].leaves[0].leaf_id
        source = SimpleNamespace(
            evidence_alias="E1",
            source_leaf_id=source_leaf_id,
            non_evidence=False,
        )
        duplicate_alias = SimpleNamespace(
            evidence_alias="E2",
            source_leaf_id=source_leaf_id,
            non_evidence=False,
        )
        return SimpleNamespace(
            trace=SimpleNamespace(
                disposition=HierarchicalDocumentExecutionDisposition.answer_complete
            ),
            answer=answer,
            compiled_work=(SimpleNamespace(sources=(source, duplicate_alias)),),
            consolidation=None,
        )

    technical_details = {
        "details_version": "ragi-hierarchical-document-technical-details.v3",
        "execution_trace_digest": "sha256:" + "a" * 64,
        "disposition": "answer_complete",
        "reason_code": "api_boundary_hierarchical_answer_complete",
        "accounting_disposition": "conservative_upper_bound",
        "input_scope_complete": True,
        "document_count": 1,
        "scope_count": 1,
        "source_unit_count": 1,
        "admitted_input_tokens": 10,
        "disclosed_source_characters": 20,
        "checkpoint_count": 1,
        "finding_count": 1,
        "expected_scope_count": 1,
        "successful_scope_count": 1,
        "failed_scope_count": 0,
        "validated_finding_count": 1,
        "rejected_finding_count": 0,
        "reduced_confidence_finding_count": 0,
        "source_content_recorded": False,
    }
    monkeypatch.setattr(
        "super_rag.library.ordinary_hierarchical.execute_hierarchical_document_candidate",
        execute_candidate,
    )
    monkeypatch.setattr(
        "super_rag.library.ordinary_hierarchical.project_hierarchical_document_technical_details",
        lambda **_kwargs: SimpleNamespace(model_dump=lambda **_dump_kwargs: technical_details),
    )

    bodies = KnowledgeBodyStore(root)
    pointer = bodies.read_active_pointer()
    assert pointer is not None
    bodies.record_active_mutation(
        expected_binding=pointer.binding,
        updated_at="2026-07-28T12:00:01Z",
    )
    database = RagiDatabase(root)
    identities = count(1)
    runtime = RagiRuntime(
        root,
        database,
        DocumentLibraryServices(application),
        now=lambda: datetime(2026, 7, 28, 12, 0, tzinfo=UTC),
        identity=lambda: f"api-hierarchical-{next(identities)}",
        default_evidence_lane_profile_id=QUERY_PLANNED_EVIDENCE_LANES.profile_id,
        answer_detail_supported=True,
        knowledge_body_store=bodies,
    )
    client = TestClient(create_app(root, runtime=runtime, run_workers=False))
    browser_session = client.get("/api/v1/browser-session").json()
    client.headers.update(
        {
            "Origin": "http://testserver",
            "X-CSRF-Token": browser_session["csrf_token"],
        }
    )
    session = client.post("/api/v1/chat/sessions").json()
    submitted = client.post(
        f"/api/v1/chat/sessions/{session['session_id']}/messages",
        headers={"Idempotency-Key": "api-chat:hierarchical-boundary"},
        json={"question": question},
    )

    assert submitted.status_code == 202
    runtime.process_one(JobKind.chat)
    message = client.get(f"/api/v1/chat/messages/{submitted.json()['message_id']}").json()
    assert message["job"]["state"] == "completed"
    events = client.get(f"/api/v1/jobs/{message['job']['job_id']}/events").json()
    assert len(coordinator_calls) == 1, [
        (
            item.get("progress_stage"),
            item.get("progress_status"),
            item.get("safe_message"),
        )
        for item in events["items"]
        if item.get("progress_stage")
        in {
            "planning_requirements",
            "choosing_reading_strategy",
            "reading_document_scopes",
        }
    ]
    assert message["candidate_lanes_ran"] == [
        "fresh_retrieval",
        "hierarchical_document_reading",
    ]
    assert message["hierarchical_document_reading"]["disposition"] == "answer_complete"
    assert message["performance"] is not None
    assert message["wiki_admission_status"] == "accepted"
    assert message["graph_publication_status"] == "published"
    assert coordinator_calls[0]["execution_mode"] == "authorized_service"
    answer_contract = coordinator_calls[0]["answer_contract"]
    assert answer_contract.answer_brief.startswith(plan.answer_shape)
    assert answer_contract.user_goal == "Answer the user's question."
    assert answer_contract.scope_and_depth == (
        "Use a proportionate level of source-grounded detail."
    )
    assert answer_contract.organization_guidance == (
        "Use the clearest organization for the answer."
    )
    assert answer_contract.answer_contract_digest == plan.answer_contract_digest
    assert answer_contract.answer_contract_review_digest == (plan.answer_contract_review_digest)
    assert answer_contract.maximum_output_characters == plan.max_output_characters


def test_health_reports_candidate_semantic_width_and_operational_lowering(
    tmp_path: Path,
) -> None:
    semantic_profile = semantic_pipeline_profile_by_id("ragi-codex-semantic-pipeline.v43")
    application_profile = application_runtime_profile_by_id("ragi-application-codex-semantic-v44")
    app = create_app(
        tmp_path,
        reader_assembly=ReaderAssembly(
            reader_variant=ReaderVariant(application_profile.reader_variant),
            semantic_requirement_grounder=None,
            integrated_profile=integrated_profile_for_application(application_profile),
            semantic_pipeline_profile=semantic_profile,
            application_runtime_profile_id=application_profile.profile_id,
            application_runtime_profile_digest=application_profile.profile_digest,
        ),
        retrieval_profile=library_retrieval_profile_by_id(application_profile.retrieval_profile_id),
        evidence_lane_profile=evidence_lane_profile_by_id(
            application_profile.evidence_lane_profile_id
        ),
        efficiency_profile=library_efficiency_profile_by_id(
            application_profile.efficiency_profile_id
        ),
        semantic_concurrency_limit=1,
        run_workers=False,
    )

    health = TestClient(app).get("/api/v1/health").json()

    assert health["semantic_scope_width_configured"] == 2
    assert health["semantic_scope_width_effective"] == 1
    assert health["semantic_provider_capacity"] == 1
    assert health["semantic_concurrency_policy_id"] == ("ragi-scope-concurrency-codex-width-two.v1")


def test_learned_hybrid_app_starts_without_index_and_installs_fail_closed_handlers(
    tmp_path: Path,
) -> None:
    _bootstrap_empty_current_body(tmp_path)
    application_profile = application_runtime_profile_by_id("ragi-application-codex-semantic-v45")
    semantic_profile = semantic_pipeline_profile_by_id(
        application_profile.semantic_pipeline_profile_id
    )
    app = create_app(
        tmp_path,
        reader_assembly=ReaderAssembly(
            reader_variant=ReaderVariant(application_profile.reader_variant),
            semantic_requirement_grounder=None,
            integrated_profile=integrated_profile_for_application(application_profile),
            semantic_pipeline_profile=semantic_profile,
            application_runtime_profile_id=application_profile.profile_id,
            application_runtime_profile_digest=application_profile.profile_digest,
        ),
        retrieval_profile=library_retrieval_profile_by_id(application_profile.retrieval_profile_id),
        evidence_lane_profile=evidence_lane_profile_by_id(
            application_profile.evidence_lane_profile_id
        ),
        efficiency_profile=library_efficiency_profile_by_id(
            application_profile.efficiency_profile_id
        ),
        run_workers=False,
    )

    application = app.state.runtime.services.application
    assert application.retrieval_provider_factory is not None
    assert isinstance(
        app.state.learned_dense_index_store,
        ragi_api.PersistentLearnedDenseIndexStore,
    )
    assert set(app.state.runtime.index_job_handlers) == {
        ragi_api.JobKind.paragraph_lexical_index,
        ragi_api.JobKind.dense_index,
        ragi_api.JobKind.internal_reference_projection,
    }
    client = TestClient(app)
    health = client.get("/api/v1/health")
    readiness = client.get("/api/v1/learned-retrieval")
    assert health.status_code == 200
    assert "retrieval_not_ready" in health.json()["reasons"]
    assert health.json()["learned_retrieval"]["overall_state"] == "corpus_not_ready"
    assert readiness.status_code == 200
    assert readiness.json()["selected"] is True
    assert readiness.json()["provider"]["state"] == "unchecked"
    assert readiness.json()["dense_index"]["state"] == "corpus_not_ready"
    assert readiness.json()["internal_references"]["state"] == "corpus_not_ready"
    assert readiness.json()["setup_command"].startswith("ollama pull ")
    browser_session = client.get("/api/v1/browser-session")
    client.headers.update(
        {
            "Origin": "http://testserver",
            "X-CSRF-Token": browser_session.json()["csrf_token"],
        }
    )
    session = client.post("/api/v1/chat/sessions")
    rejected = client.post(
        f"/api/v1/chat/sessions/{session.json()['session_id']}/messages",
        headers={"Idempotency-Key": "learned-not-ready:question"},
        json={"question": "What does the fixture explain?"},
    )
    assert rejected.status_code == 409
    assert rejected.json()["code"] == "learned_retrieval_not_ready"


@pytest.mark.parametrize(
    ("application_profile_id", "expected_caption_discovery"),
    (
        ("ragi-application-codex-semantic-v45", False),
        ("ragi-application-v0.45", True),
    ),
)
def test_learned_provider_releases_full_bundles_before_opening_dense_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    application_profile_id: str,
    expected_caption_discovery: bool,
) -> None:
    root = tmp_path / "bounded-provider"
    store = _bootstrap_empty_current_body(root)
    application = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(),
        now=_Clock(),
    )
    application.initialize()
    shutil.copyfile(SOURCE, store.inbox / "bounded-provider.pdf")
    application.process_inbox(run_id="learned-api:bounded-provider")
    application_profile = application_runtime_profile_by_id(application_profile_id)
    semantic_profile = semantic_pipeline_profile_by_id(
        application_profile.semantic_pipeline_profile_id
    )
    app = create_app(
        root,
        reader_assembly=ReaderAssembly(
            reader_variant=ReaderVariant(application_profile.reader_variant),
            semantic_requirement_grounder=None,
            integrated_profile=integrated_profile_for_application(application_profile),
            semantic_pipeline_profile=semantic_profile,
            application_runtime_profile_id=application_profile.profile_id,
            application_runtime_profile_digest=application_profile.profile_digest,
        ),
        retrieval_profile=library_retrieval_profile_by_id(
            application_profile.retrieval_profile_id
        ),
        evidence_lane_profile=evidence_lane_profile_by_id(
            application_profile.evidence_lane_profile_id
        ),
        efficiency_profile=library_efficiency_profile_by_id(
            application_profile.efficiency_profile_id
        ),
        run_workers=False,
    )
    runtime_store = app.state.runtime.store
    snapshot = runtime_store.active_snapshot()
    assert snapshot is not None
    assert runtime_store.load_paragraph_bundles(snapshot)
    events: list[str] = []
    original_release = runtime_store.release_paragraph_bundle_cache

    def release_bundles(subject) -> None:  # type: ignore[no-untyped-def]
        events.append("released")
        original_release(subject)

    def open_dense(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        assert runtime_store._cached_paragraph_bundles(snapshot) is None
        events.append("dense_opened")
        return object()

    captured: dict[str, object] = {}

    def provider(*_args, **kwargs):  # type: ignore[no-untyped-def]
        captured.update(kwargs)
        events.append("provider_created")
        return object()

    monkeypatch.setattr(runtime_store, "release_paragraph_bundle_cache", release_bundles)
    monkeypatch.setattr(ragi_api, "open_learned_dense_runtime", open_dense)
    monkeypatch.setattr(
        ragi_api, "open_learned_reranker_runtime", lambda **_kwargs: object()
    )
    monkeypatch.setattr(ragi_api, "open_internal_reference_runtime", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(ragi_api, "LocalLibraryProvider", provider)
    factory = app.state.runtime.services.application.retrieval_provider_factory
    assert factory is not None

    result = factory(
        snapshot=snapshot,
        question=SimpleNamespace(top_k=5),
        question_plan=None,
        request_started_ns=1,
    )

    assert result is not None
    assert events.index("released") < events.index("dense_opened")
    assert "representation_catalogue" in captured
    assert "paragraph_bundles" not in captured
    assert captured["caption_discovery_enabled"] is expected_caption_discovery


def test_learned_provider_reuses_internal_reference_runtime_across_questions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "reference-runtime-cache"
    store = _bootstrap_empty_current_body(root)
    application = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(),
        now=_Clock(),
    )
    application.initialize()
    shutil.copyfile(SOURCE, store.inbox / "reference-runtime-cache.pdf")
    application.process_inbox(run_id="learned-api:reference-runtime-cache")
    application_profile = application_runtime_profile_by_id("ragi-application-codex-semantic-v45")
    semantic_profile = semantic_pipeline_profile_by_id(
        application_profile.semantic_pipeline_profile_id
    )
    app = create_app(
        root,
        reader_assembly=ReaderAssembly(
            reader_variant=ReaderVariant(application_profile.reader_variant),
            semantic_requirement_grounder=None,
            integrated_profile=integrated_profile_for_application(application_profile),
            semantic_pipeline_profile=semantic_profile,
            application_runtime_profile_id=application_profile.profile_id,
            application_runtime_profile_digest=application_profile.profile_digest,
        ),
        retrieval_profile=library_retrieval_profile_by_id(application_profile.retrieval_profile_id),
        evidence_lane_profile=evidence_lane_profile_by_id(
            application_profile.evidence_lane_profile_id
        ),
        efficiency_profile=library_efficiency_profile_by_id(
            application_profile.efficiency_profile_id
        ),
        run_workers=False,
    )
    runtime_store = app.state.runtime.store
    snapshot = runtime_store.active_snapshot()
    assert snapshot is not None
    reference_runtime = object()
    open_calls = 0

    def open_references(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        nonlocal open_calls
        open_calls += 1
        return reference_runtime

    monkeypatch.setattr(ragi_api, "open_learned_dense_runtime", lambda *_a, **_kw: object())
    monkeypatch.setattr(ragi_api, "open_internal_reference_runtime", open_references)
    captured_reference_factories = []

    def provider(*_args, **kwargs):  # type: ignore[no-untyped-def]
        reference_factory = kwargs["internal_reference_runtime_factory"]
        assert callable(reference_factory)
        captured_reference_factories.append(reference_factory)
        return object()

    monkeypatch.setattr(ragi_api, "LocalLibraryProvider", provider)
    factory = app.state.runtime.services.application.retrieval_provider_factory
    assert factory is not None

    for request_started_ns in (1, 2):
        factory(
            snapshot=snapshot,
            question=SimpleNamespace(top_k=5),
            question_plan=None,
            request_started_ns=request_started_ns,
        )

    assert open_calls == 0
    captured_references = [
        reference_factory() for reference_factory in captured_reference_factories
    ]
    assert open_calls == 1
    assert captured_references == [reference_runtime, reference_runtime]

    # A newly committed reviewed association changes the effective profile while
    # preserving the corpus generation. No question or model execution is needed.
    reference_runtime = object()
    monkeypatch.setattr(
        ragi_api,
        "effective_internal_reference_profile_digest",
        lambda _store: canonical_digest({"reviewed": "new association"}),
    )
    assert captured_reference_factories[0]() is reference_runtime
    assert open_calls == 2
    assert captured_reference_factories[1]() is reference_runtime
    assert open_calls == 2

    reference_runtime = object()
    monkeypatch.setattr(
        ragi_api,
        "authenticated_internal_reference_structure_digest",
        lambda _store: canonical_digest({"structure": "changed"}),
    )
    assert captured_reference_factories[0]() is reference_runtime
    assert open_calls == 3

    def refuse_tampered_structure(_store):
        raise ValueError("authenticated structure was tampered")

    monkeypatch.setattr(
        ragi_api, "authenticated_internal_reference_structure_digest", refuse_tampered_structure
    )
    with pytest.raises(ValueError, match="tampered"):
        captured_reference_factories[0]()
    assert open_calls == 3


def test_preparation_and_readiness_use_runtime_metadata_without_loading_the_corpus(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "library"
    store = _bootstrap_empty_current_body(root)
    application = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(),
        now=_Clock(),
    )
    application.initialize()
    shutil.copyfile(SOURCE, store.inbox / "bounded-startup.pdf")
    application.process_inbox(run_id="learned-api:bounded-startup")
    pointer = KnowledgeBodyStore(root).read_active_pointer()
    assert pointer is not None
    KnowledgeBodyStore(root).record_active_mutation(
        expected_binding=pointer.binding,
        updated_at="2026-07-28T12:00:01Z",
    )
    application_profile = application_runtime_profile_by_id("ragi-application-codex-semantic-v45")
    semantic_profile = semantic_pipeline_profile_by_id(
        application_profile.semantic_pipeline_profile_id
    )
    app = create_app(
        root,
        reader_assembly=ReaderAssembly(
            reader_variant=ReaderVariant(application_profile.reader_variant),
            semantic_requirement_grounder=None,
            integrated_profile=integrated_profile_for_application(application_profile),
            semantic_pipeline_profile=semantic_profile,
            application_runtime_profile_id=application_profile.profile_id,
            application_runtime_profile_digest=application_profile.profile_digest,
        ),
        retrieval_profile=library_retrieval_profile_by_id(application_profile.retrieval_profile_id),
        evidence_lane_profile=evidence_lane_profile_by_id(
            application_profile.evidence_lane_profile_id
        ),
        efficiency_profile=library_efficiency_profile_by_id(
            application_profile.efficiency_profile_id
        ),
        run_workers=False,
    )

    def reject_snapshot_load(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("startup readiness materialised the complete corpus")

    monkeypatch.setattr(app.state.runtime.store, "active_snapshot", reject_snapshot_load)
    scheduled = app.state.runtime.learned_preparation()
    health = TestClient(app).get("/api/v1/health")

    assert {job.kind for job in scheduled} == {
        JobKind.paragraph_lexical_index,
        JobKind.internal_reference_projection,
    }
    assert health.status_code == 200
    assert health.json()["learned_retrieval"]["overall_state"] == "indexing"


def test_learned_provider_preflight_is_explicit_and_bounded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _bootstrap_empty_current_body(tmp_path)
    observed_timeouts: list[float | None] = []

    def readiness(
        self: OllamaEmbeddingProvider,
        profile: EmbeddingModelProfile,
        *,
        timeout_seconds: float | None = None,
    ) -> EmbeddingProviderReadiness:
        del self
        observed_timeouts.append(timeout_seconds)
        return EmbeddingProviderReadiness(
            provider=profile.provider,
            state=EmbeddingReadinessState.ready,
            model_profile_digest=profile.digest,
            observed_provider_runtime_version=profile.admitted_provider_runtime_version,
            admitted_model_manifest_digest=profile.model_manifest_digest,
            dimensions=profile.output_dimensions,
        )

    monkeypatch.setattr(OllamaEmbeddingProvider, "readiness", readiness)
    application_profile = application_runtime_profile_by_id("ragi-application-codex-semantic-v45")
    semantic_profile = semantic_pipeline_profile_by_id(
        application_profile.semantic_pipeline_profile_id
    )
    app = create_app(
        tmp_path,
        reader_assembly=ReaderAssembly(
            reader_variant=ReaderVariant(application_profile.reader_variant),
            semantic_requirement_grounder=None,
            integrated_profile=integrated_profile_for_application(application_profile),
            semantic_pipeline_profile=semantic_profile,
            application_runtime_profile_id=application_profile.profile_id,
            application_runtime_profile_digest=application_profile.profile_digest,
        ),
        retrieval_profile=library_retrieval_profile_by_id(application_profile.retrieval_profile_id),
        evidence_lane_profile=evidence_lane_profile_by_id(
            application_profile.evidence_lane_profile_id
        ),
        efficiency_profile=library_efficiency_profile_by_id(
            application_profile.efficiency_profile_id
        ),
        run_workers=False,
    )
    client = TestClient(app)
    browser_session = client.get("/api/v1/browser-session")
    client.headers.update(
        {
            "Origin": "http://testserver",
            "X-CSRF-Token": browser_session.json()["csrf_token"],
        }
    )

    response = client.post("/api/v1/learned-retrieval/preflight")

    assert response.status_code == 200
    assert response.json()["provider"]["state"] == "ready"
    assert observed_timeouts == [5.0]


@pytest.mark.parametrize("editing_closed", [False, True])
def test_ollama_compatibility_acceptance_is_server_probed_and_confirmation_bound(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    editing_closed: bool,
) -> None:
    _bootstrap_empty_current_body(
        tmp_path, body_id=ragi_api.NO_TOPIC_WORKSPACE_ID if editing_closed else None,
    )
    observed_runtime = ["0.33.3"]

    def check(
        self: OllamaEmbeddingProvider,
        *,
        timeout_seconds: float | None = None,
    ) -> OllamaRuntimeCompatibilityCandidate:
        assert timeout_seconds == 120.0
        fingerprint = OllamaEmbeddingProvider._baseline_vector_fingerprint(self.profile)
        assert fingerprint is not None
        return OllamaRuntimeCompatibilityCandidate(
            state="compatible",
            profile_digest=self.profile.digest,
            model_manifest_digest=self.profile.model_manifest_digest,
            configured_runtime_version=self.profile.admitted_provider_runtime_version,
            observed_runtime_version=observed_runtime[0],
            probe_suite_digest=_RUNTIME_COMPATIBILITY_PROBE_SUITE_DIGEST,
            expected_vector_fingerprint=fingerprint,
            observed_vector_fingerprint=fingerprint,
        )

    def readiness(
        self: OllamaEmbeddingProvider,
        profile: EmbeddingModelProfile,
        *,
        timeout_seconds: float | None = None,
    ) -> EmbeddingProviderReadiness:
        del self, timeout_seconds
        return EmbeddingProviderReadiness(
            provider=profile.provider,
            state=EmbeddingReadinessState.ready,
            model_profile_digest=profile.digest,
            observed_provider_runtime_version="0.33.3",
            admitted_model_manifest_digest=profile.model_manifest_digest,
            dimensions=profile.output_dimensions,
        )

    monkeypatch.setattr(OllamaEmbeddingProvider, "check_runtime_compatibility", check)
    monkeypatch.setattr(OllamaEmbeddingProvider, "readiness", readiness)
    monkeypatch.setattr(
        OllamaEmbeddingProvider,
        "_baseline_vector_fingerprint",
        staticmethod(lambda _profile: canonical_digest(["fixture-vectors"])),
    )
    application_profile = application_runtime_profile_by_id(
        "ragi-application-codex-semantic-v45"
    )
    semantic_profile = semantic_pipeline_profile_by_id(
        application_profile.semantic_pipeline_profile_id
    )
    app = create_app(
        tmp_path,
        reader_assembly=ReaderAssembly(
            reader_variant=ReaderVariant(application_profile.reader_variant),
            semantic_requirement_grounder=None,
            integrated_profile=integrated_profile_for_application(application_profile),
            semantic_pipeline_profile=semantic_profile,
            application_runtime_profile_id=application_profile.profile_id,
            application_runtime_profile_digest=application_profile.profile_digest,
        ),
        retrieval_profile=library_retrieval_profile_by_id(
            application_profile.retrieval_profile_id
        ),
        evidence_lane_profile=evidence_lane_profile_by_id(
            application_profile.evidence_lane_profile_id
        ),
        efficiency_profile=library_efficiency_profile_by_id(
            application_profile.efficiency_profile_id
        ),
        run_workers=False,
    )
    client = TestClient(app)
    browser_session = client.get("/api/v1/browser-session")
    client.headers.update(
        {
            "Origin": "http://testserver",
            "X-CSRF-Token": browser_session.json()["csrf_token"],
        }
    )

    initial_status = client.get(
        "/api/v1/learned-retrieval/ollama-compatibility/status"
    )
    assert initial_status.status_code == 200
    assert initial_status.json()["accepted_runtime_version"] is None
    assert initial_status.json()["candidate_runtime_version"] is None
    assert client.post("/api/v1/learned-retrieval/preflight").status_code == 200
    if editing_closed:
        blocked = client.delete("/api/v1/corpus")
        assert blocked.status_code == 409
        assert blocked.json()["code"] == "topic_not_open_for_editing"

    candidate = client.post(
        "/api/v1/learned-retrieval/ollama-compatibility/check"
    )
    assert candidate.status_code == 200
    assert candidate.json()["state"] == "compatible"
    wrong = client.post(
        "/api/v1/learned-retrieval/ollama-compatibility/accept",
        json={"confirmation": "accept Ollama"},
    )
    assert wrong.status_code == 409
    profile_digest = candidate.json()["profile_digest"]
    observed_runtime[0] = "0.33.4"
    stale = client.post(
        "/api/v1/learned-retrieval/ollama-compatibility/accept",
        json={"confirmation": f"accept Ollama 0.33.3 {profile_digest}"},
    )
    assert stale.status_code == 409
    assert not (tmp_path / "state" / "ollama-runtime-acceptance.json").exists()
    observed_runtime[0] = "0.33.3"
    accepted = client.post(
        "/api/v1/learned-retrieval/ollama-compatibility/accept",
        json={"confirmation": f"accept Ollama 0.33.3 {profile_digest}"},
    )
    assert accepted.status_code == 200
    assert accepted.json()["receipt"]["runtime_version"] == "0.33.3"
    assert (tmp_path / "state" / "ollama-runtime-acceptance.json").is_file()
    persisted_status = client.get(
        "/api/v1/learned-retrieval/ollama-compatibility/status"
    )
    assert persisted_status.json()["accepted_runtime_version"] == "0.33.3"
    assert app.state.runtime.database.list_jobs() == ()


@pytest.mark.parametrize("compatible", [True, False])
def test_learned_provider_startup_verifies_closed_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compatible: bool,
) -> None:
    from super_rag.retrieval import ollama_embedding
    from super_rag.retrieval.learned_profiles import QWEN3_4B_Q8_MODEL

    _bootstrap_empty_current_body(tmp_path, body_id=ragi_api.NO_TOPIC_WORKSPACE_ID)
    model = QWEN3_4B_Q8_MODEL
    installed_version = "0.40.21"
    probe_vectors = [[1.0] * model.output_dimensions] * 3
    monkeypatch.setitem(
        ollama_embedding._VERIFIED_RUNTIME_VECTOR_FINGERPRINTS,
        (model.digest, model.admitted_provider_runtime_version),
        canonical_digest(probe_vectors),
    )

    def transport(url, payload, timeout):
        if url.endswith("/api/version"):
            return {"version": installed_version}
        if url.endswith("/api/tags"):
            return {"models": [{"name": model.install_name, "digest": model.model_manifest_digest}]}
        if url.endswith("/api/show"):
            return {
                "capabilities": ["embedding"],
                "details": {"quantization_level": model.quantization},
                "model_info": {
                    "qwen.context_length": model.maximum_context_tokens,
                    "qwen.embedding_length": model.trained_dimensions,
                },
            }
        assert url.endswith("/api/embed")
        assert payload["input"] == list(ollama_embedding._RUNTIME_COMPATIBILITY_PROBES)
        assert timeout <= 30.0
        return {"embeddings": probe_vectors if compatible else [[2.0] * model.output_dimensions] * 3}

    monkeypatch.setattr(ollama_embedding, "_request_json", transport)
    application_profile = application_runtime_profile_by_id("ragi-application-v0.42")
    app = create_app(
        tmp_path,
        reader_assembly=ReaderAssembly(
            reader_variant=ReaderVariant(application_profile.reader_variant),
            semantic_requirement_grounder=None,
            integrated_profile=integrated_profile_for_application(application_profile),
            semantic_pipeline_profile=semantic_pipeline_profile_by_id(
                application_profile.semantic_pipeline_profile_id,
            ),
            application_runtime_profile_id=application_profile.profile_id,
            application_runtime_profile_digest=application_profile.profile_digest,
        ),
        retrieval_profile=library_retrieval_profile_by_id(application_profile.retrieval_profile_id),
        evidence_lane_profile=evidence_lane_profile_by_id(application_profile.evidence_lane_profile_id),
        efficiency_profile=library_efficiency_profile_by_id(application_profile.efficiency_profile_id),
        project_selection_enabled=True, run_workers=False,
    )
    with TestClient(app) as client:
        health = client.get("/api/v1/health").json()
        readiness = health["learned_retrieval"]["provider"]
        assert health["editing_closed"]
        assert readiness["observed_runtime_version"] == installed_version
        assert app.state.runtime.database.list_jobs() == ()
        assert app.state.runtime.saved_embedding_provider is not None
        if compatible:
            assert readiness["state"] == "ready"
            assert app.state.runtime.saved_embedding_provider.readiness(model).state == EmbeddingReadinessState.ready
        else:
            assert readiness["state"] == "not_ready"
            assert readiness["reason_code"] == "runtime_behavior_mismatch"
            assert readiness["recovery_message"] == (
                "Ollama 0.40.21 returned different embeddings. Switch to Ollama 0.33.1 and restart RAGI."
            )
            assert "retrieval_not_ready" in health["reasons"]
            browser_session = client.get("/api/v1/browser-session")
            refreshed = client.post(
                "/api/v1/learned-retrieval/preflight",
                headers={
                    "Origin": "http://testserver",
                    "X-CSRF-Token": browser_session.json()["csrf_token"],
                },
            )
            assert refreshed.status_code == 200
            assert refreshed.json()["provider"]["reason_code"] == "runtime_behavior_mismatch"
    assert (tmp_path / "state" / "ollama-runtime-acceptance.json").is_file() == compatible


@pytest.mark.parametrize("repair_end_state", [JobState.completed, JobState.terminal_failure])
def test_learned_provider_preflight_queues_missing_search_preparation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    repair_end_state: JobState,
) -> None:
    root = tmp_path / "library"
    store = _bootstrap_empty_current_body(root)
    application = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(),
        now=_Clock(),
    )
    application.initialize()
    shutil.copyfile(SOURCE, store.inbox / "automatic-preparation.pdf")
    application.process_inbox(run_id="learned-api:auto-preparation")
    snapshot = store.active_snapshot()
    assert snapshot is not None
    pointer = KnowledgeBodyStore(root).read_active_pointer()
    assert pointer is not None
    KnowledgeBodyStore(root).record_active_mutation(
        expected_binding=pointer.binding,
        updated_at="2026-07-28T12:00:01Z",
    )

    def readiness(
        self: OllamaEmbeddingProvider,
        profile: EmbeddingModelProfile,
        *,
        timeout_seconds: float | None = None,
    ) -> EmbeddingProviderReadiness:
        del self, timeout_seconds
        return EmbeddingProviderReadiness(
            provider=profile.provider,
            state=EmbeddingReadinessState.ready,
            model_profile_digest=profile.digest,
            observed_provider_runtime_version=profile.admitted_provider_runtime_version,
            admitted_model_manifest_digest=profile.model_manifest_digest,
            dimensions=profile.output_dimensions,
        )

    monkeypatch.setattr(OllamaEmbeddingProvider, "readiness", readiness)
    application_profile = application_runtime_profile_by_id("ragi-application-codex-semantic-v45")
    semantic_profile = semantic_pipeline_profile_by_id(
        application_profile.semantic_pipeline_profile_id
    )
    app = create_app(
        root,
        reader_assembly=ReaderAssembly(
            reader_variant=ReaderVariant(application_profile.reader_variant),
            semantic_requirement_grounder=None,
            integrated_profile=integrated_profile_for_application(application_profile),
            semantic_pipeline_profile=semantic_profile,
            application_runtime_profile_id=application_profile.profile_id,
            application_runtime_profile_digest=application_profile.profile_digest,
        ),
        retrieval_profile=library_retrieval_profile_by_id(application_profile.retrieval_profile_id),
        evidence_lane_profile=evidence_lane_profile_by_id(
            application_profile.evidence_lane_profile_id
        ),
        efficiency_profile=library_efficiency_profile_by_id(
            application_profile.efficiency_profile_id
        ),
        run_workers=False,
    )
    client = TestClient(app)
    browser_session = client.get("/api/v1/browser-session")
    client.headers.update(
        {
            "Origin": "http://testserver",
            "X-CSRF-Token": browser_session.json()["csrf_token"],
        }
    )

    response = client.post("/api/v1/learned-retrieval/preflight")

    assert response.status_code == 200
    assert response.json()["overall_state"] == "indexing"
    assert response.json()["preparation"]["generation_id"] == snapshot.generation.generation_id
    assert response.json()["preparation"]["state"] == "indexing"
    assert response.json()["preparation"]["percent"] is None
    jobs = app.state.runtime.database.list_jobs()
    assert {(job.kind, job.generation_id, job.state) for job in jobs} == {
        (
            ragi_api.JobKind.paragraph_lexical_index,
            snapshot.generation.generation_id,
            ragi_api.JobState.queued,
        ),
        (
            ragi_api.JobKind.dense_index,
            snapshot.generation.generation_id,
            ragi_api.JobState.queued,
        ),
        (
            ragi_api.JobKind.internal_reference_projection,
            snapshot.generation.generation_id,
            ragi_api.JobState.queued,
        ),
    }
    completed_lexical = app.state.runtime.process_one(JobKind.paragraph_lexical_index)
    assert completed_lexical is not None
    assert completed_lexical.state == JobState.completed
    lexical_readiness = client.get("/api/v1/learned-retrieval").json()["lexical_index"]
    assert lexical_readiness["state"] == "ready"
    assert lexical_readiness["manifest_digest"].startswith("sha256:")
    # When status reports a missing mapping despite a completed v3 build, queue
    # one repair job for the current generation. Repeated scheduler calls stay
    # idempotent across the repair lifecycle and a later ready status is quiet.
    database = app.state.runtime.database
    status_results = iter((None, None, None, None, object()))
    with monkeypatch.context() as lexical_patch:
        lexical_patch.setattr(
            ragi_api,
            "persistent_lexical_status",
            lambda *_args, **_kwargs: next(status_results),
        )
        repair = app.state.runtime.learned_preparation()
        lexical_repairs = [
            job
            for job in repair
            if job.kind == JobKind.paragraph_lexical_index
        ]
        assert len(lexical_repairs) == 1
        assert lexical_repairs[0].idempotency_key.endswith(":v4")
        assert lexical_repairs[0].state == JobState.queued
        assert app.state.runtime.learned_preparation() == ()

        leased_repair = database.claim_next_job(
            JobKind.paragraph_lexical_index,
            owner="lexical-repair-test",
            now="2026-08-28T12:00:00Z",
            lease_expires_at="2026-08-28T12:05:00Z",
        )
        assert leased_repair is not None
        retryable_repair = leased_repair.model_copy(
            update={
                "state": JobState.retryable_failure,
                "updated_at": "2026-08-28T12:00:01Z",
                "error_code": "test_retryable",
                "retryable": True,
                "lease_owner": None,
                "lease_expires_at": None,
            }
        )
        database.replace_job(
            retryable_repair,
            expected_state=JobState.leased,
            event_type="retryable_failure",
        )
        assert app.state.runtime.learned_preparation() == ()

        requeued_repair = database.requeue_retryable_job(
            retryable_repair.job_id,
            now="2026-08-28T12:00:02Z",
        )
        assert requeued_repair.state == JobState.queued
        leased_again = database.claim_next_job(
            JobKind.paragraph_lexical_index,
            owner="lexical-repair-test",
            now="2026-08-28T12:00:03Z",
            lease_expires_at="2026-08-28T12:05:00Z",
        )
        assert leased_again is not None
        running_repair = database.replace_job(
            leased_again.model_copy(update={"state": JobState.running}),
            expected_state=JobState.leased,
            event_type="running",
        )
        terminal_repair = database.replace_job(
            running_repair.model_copy(update={
                "state": repair_end_state,
                "retryable": False,
                "updated_at": "2026-08-28T12:00:04Z",
                "result_id": completed_lexical.result_id if repair_end_state == JobState.completed else None,
                "indexing_outcome": completed_lexical.indexing_outcome if repair_end_state == JobState.completed else None,
                "error_code": "test_terminal" if repair_end_state == JobState.terminal_failure else None,
                "lease_owner": None,
                "lease_expires_at": None,
            }),
            expected_state=JobState.running,
            event_type=repair_end_state.value,
        )
        assert terminal_repair.state == repair_end_state
        assert app.state.runtime.learned_preparation() == ()
        assert app.state.runtime.learned_preparation() == ()

    assert len(
        [
            job
            for job in database.list_jobs(kind=JobKind.paragraph_lexical_index)
            if job.idempotency_key == lexical_repairs[0].idempotency_key
        ]
    ) == 1

    leased = database.claim_next_job(
        JobKind.dense_index,
        owner="api-progress-worker",
        now="2026-08-28T12:00:00Z",
        lease_expires_at="2026-08-28T12:05:00Z",
    )
    assert leased is not None
    running = leased.model_copy(
        update={"state": JobState.running, "updated_at": "2026-08-28T12:00:01Z"}
    )
    running = database.replace_job(
        running,
        expected_state=JobState.leased,
        event_type="running",
    )
    database.record_job_progress(
        JobProgressSnapshot(
            job_id=running.job_id,
            job_kind=running.kind,
            attempt_number=running.attempt_count,
            stage=PreparationProgressStage.embedding_passages,
            status=PreparationProgressStatus.running,
            completed_units=25,
            total_units=100,
            unit=PreparationProgressUnit.passages,
            percent=27,
            revision=1,
            updated_at="2026-08-28T12:00:02Z",
        )
    )

    readiness_payload = client.get("/api/v1/learned-retrieval").json()
    assert readiness_payload["dense_index"]["progress"]["percent"] == 27
    preparation_payload = client.get("/api/v1/preparation").json()
    assert preparation_payload["generation_id"] == snapshot.generation.generation_id
    assert preparation_payload["corpus"]["generation_id"] == snapshot.generation.generation_id
    assert preparation_payload["corpus"]["percent"] is None
    assert preparation_payload["revision"] == preparation_payload["corpus"]["revision"]
    progress_event = client.get("/api/v1/events?after=0").json()["items"][-1]
    assert progress_event["preparation_progress"]["job_id"] == running.job_id

    # A restart can retain the last progress snapshot until the new attempt
    # reports its first unit. Health and preparation must still be available.
    previous_progress = database.get_job_progress(running.job_id)
    assert previous_progress is not None
    database.replace_job(
        running.model_copy(update={
            "state": JobState.retryable_failure, "updated_at": "2026-08-28T12:00:04Z",
            "lease_owner": None, "lease_expires_at": None,
            "error_code": "provider_unavailable", "retryable": True,
        }),
        expected_state=JobState.running,
        event_type="retryable_failure",
    )
    database.requeue_retryable_job(running.job_id, now="2026-08-28T12:00:05Z")
    queued = client.get("/api/v1/learned-retrieval").json()["dense_index"]
    retry = database.claim_next_job(
        JobKind.dense_index, owner="restarted-worker",
        now="2026-08-28T12:00:06Z", lease_expires_at="2026-08-28T12:05:06Z",
    )
    assert retry is not None and retry.job_id == running.job_id
    assert retry.attempt_count == running.attempt_count + 1
    assert client.get("/api/v1/health").status_code == 200
    assert queued.get("progress") is None
    database.replace_job(
        retry.model_copy(update={"state": JobState.running, "updated_at": "2026-08-28T12:00:07Z"}),
        expected_state=JobState.leased, event_type="running",
    )
    assert client.get("/api/v1/preparation").status_code == 200
    component = client.get("/api/v1/learned-retrieval").json()["dense_index"]
    assert component["active_job"]["attempt_count"] == retry.attempt_count
    assert component.get("progress") is None
    assert database.get_job_progress(running.job_id) == previous_progress
    database.record_job_progress(previous_progress.model_copy(update={
        "attempt_number": retry.attempt_count, "updated_at": "2026-08-28T12:00:08Z",
    }))
    current = client.get("/api/v1/learned-retrieval").json()["dense_index"]["progress"]
    assert current["attempt_number"] == retry.attempt_count

    # Restoring the same corpus into a new working copy must not replay old builds.
    historical_lexical_jobs = tuple(database.list_jobs(kind=JobKind.paragraph_lexical_index))
    historical_bindings = tuple(
        database.get_operational_body_binding("job", job.job_id)
        for job in historical_lexical_jobs
    )
    bodies = app.state.runtime.knowledge_bodies
    previous = bodies.read_active_pointer()
    assert previous is not None
    restored_closure = build_active_body_closure(bodies.active_body_root)
    restored_pointer = make_active_pointer(
        body_id=previous.body_id,
        working_instance_id=new_body_instance_id(),
        active_epoch=previous.active_epoch + 1,
        mutation_sequence=0,
        component_roots=restored_closure.component_roots,
        body_root_digest=restored_closure.root_digest,
        activated_at="2026-08-28T12:01:00Z",
    )
    bodies.active_pointer_path.write_bytes(canonical_json_bytes(restored_pointer))
    with monkeypatch.context() as restored_patch:
        restored_patch.setattr(ragi_api, "persistent_lexical_status", lambda *_a, **_k: None)
        restored_preflight = client.post("/api/v1/learned-retrieval/preflight")
        assert restored_preflight.status_code == 200
        restored_jobs = [
            job for job in database.list_jobs(kind=JobKind.paragraph_lexical_index)
            if job.job_id not in {old.job_id for old in historical_lexical_jobs}
        ]
        assert len(restored_jobs) == 1
        restored_job = restored_jobs[0]
        assert restored_job.state == JobState.queued
        assert (
            database.get_operational_body_binding("job", restored_job.job_id).binding
            == restored_pointer.binding
        )
        with app.state.runtime.body_operation():
            assert app.state.runtime.learned_preparation() == ()
        leased_restored = database.claim_next_job(
            JobKind.paragraph_lexical_index,
            owner="restored-lexical-test",
            now="2026-08-28T12:01:01Z",
            lease_expires_at="2026-08-28T12:06:01Z",
        )
        assert leased_restored is not None
        assert leased_restored.job_id == restored_job.job_id
        running_restored = database.replace_job(
            leased_restored.model_copy(update={"state": JobState.running}),
            expected_state=JobState.leased,
            event_type="running",
        )
        database.replace_job(
            running_restored.model_copy(update={
                "state": repair_end_state,
                "retryable": False,
                "updated_at": "2026-08-28T12:01:02Z",
                "result_id": completed_lexical.result_id if repair_end_state == JobState.completed else None,
                "indexing_outcome": completed_lexical.indexing_outcome if repair_end_state == JobState.completed else None,
                "error_code": "test_terminal" if repair_end_state == JobState.terminal_failure else None,
                "lease_owner": None,
                "lease_expires_at": None,
            }),
            expected_state=JobState.running,
            event_type=repair_end_state.value,
        )
        with app.state.runtime.body_operation():
            assert app.state.runtime.learned_preparation() == ()
            assert app.state.runtime.learned_preparation() == ()
    with app.state.runtime.body_operation():
        assert app.state.runtime.learned_preparation() == ()
    assert tuple(database.get_job(job.job_id) for job in historical_lexical_jobs) == historical_lexical_jobs
    assert tuple(
        database.get_operational_body_binding("job", job.job_id)
        for job in historical_lexical_jobs
    ) == historical_bindings


def test_learned_index_action_queues_generation_pinned_work_and_cancels_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "library"
    store = _bootstrap_empty_current_body(root)
    application = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(),
        now=_Clock(),
    )
    application.initialize()
    shutil.copyfile(SOURCE, store.inbox / "learned-api-source.pdf")
    application.process_inbox(run_id="learned-api:corpus")
    snapshot = store.active_snapshot()
    assert snapshot is not None
    pointer = KnowledgeBodyStore(root).read_active_pointer()
    assert pointer is not None
    KnowledgeBodyStore(root).record_active_mutation(
        expected_binding=pointer.binding,
        updated_at="2026-07-28T12:00:01Z",
    )
    application_profile = application_runtime_profile_by_id("ragi-application-codex-semantic-v45")
    semantic_profile = semantic_pipeline_profile_by_id(
        application_profile.semantic_pipeline_profile_id
    )
    app = create_app(
        root,
        reader_assembly=ReaderAssembly(
            reader_variant=ReaderVariant(application_profile.reader_variant),
            semantic_requirement_grounder=None,
            integrated_profile=integrated_profile_for_application(application_profile),
            semantic_pipeline_profile=semantic_profile,
            application_runtime_profile_id=application_profile.profile_id,
            application_runtime_profile_digest=application_profile.profile_digest,
        ),
        retrieval_profile=library_retrieval_profile_by_id(application_profile.retrieval_profile_id),
        evidence_lane_profile=evidence_lane_profile_by_id(
            application_profile.evidence_lane_profile_id
        ),
        efficiency_profile=library_efficiency_profile_by_id(
            application_profile.efficiency_profile_id
        ),
        run_workers=False,
    )
    client = TestClient(app)
    browser_session = client.get("/api/v1/browser-session")
    client.headers.update(
        {
            "Origin": "http://testserver",
            "X-CSRF-Token": browser_session.json()["csrf_token"],
        }
    )

    wrong_confirmation = client.post(
        "/api/v1/learned-retrieval/actions",
        json={"kind": "dense", "action": "deactivate", "confirmation": "deactivate"},
    )
    assert wrong_confirmation.status_code == 409
    assert wrong_confirmation.json()["code"] == "learned_action_confirmation_mismatch"

    queued = client.post(
        "/api/v1/learned-retrieval/actions",
        json={"kind": "dense", "action": "build"},
    )

    assert queued.status_code == 202
    payload = queued.json()
    assert payload["job"]["generation_id"] == snapshot.generation.generation_id
    assert payload["job"]["state"] == "queued"
    assert payload["readiness"]["overall_state"] == "indexing"
    cancelled = client.post(f"/api/v1/jobs/{payload['job']['job_id']}/cancel")
    assert cancelled.status_code == 202
    assert cancelled.json()["state"] == "terminal_failure"
    assert cancelled.json()["error_code"] == "cancelled"

    profile_digest = payload["job"]["component_profile_digest"]
    rebuilt = client.post(
        "/api/v1/learned-retrieval/actions",
        json={
            "kind": "dense",
            "action": "rebuild",
            "confirmation": (f"rebuild dense {snapshot.generation.generation_id} {profile_digest}"),
        },
    )
    assert rebuilt.status_code == 202

    def fail_build(job: object, cancellation: object) -> object:
        del job, cancellation
        raise RuntimeError("source-safe fixture build interruption")

    app.state.runtime.index_job_handlers[ragi_api.JobKind.dense_index] = fail_build
    failed = app.state.runtime.process_one(ragi_api.JobKind.dense_index)
    assert failed is not None and failed.state == ragi_api.JobState.retryable_failure
    failed_readiness = client.get("/api/v1/learned-retrieval").json()
    assert failed_readiness["dense_index"]["state"] == "failed"
    assert failed_readiness["dense_index"]["retryable_job"]["job_id"] == failed.job_id
    retried = client.post(f"/api/v1/jobs/{failed.job_id}/retry")
    assert retried.status_code == 202
    assert retried.json()["state"] == "queued"

    terminal = app.state.runtime.cancel_index_job(retried.json()["job_id"])
    assert terminal.state == ragi_api.JobState.terminal_failure
    terminal_readiness = client.get("/api/v1/learned-retrieval").json()
    assert terminal_readiness["dense_index"]["state"] == "failed"
    assert terminal_readiness["dense_index"]["retryable_job"] is None
    assert terminal_readiness["dense_index"]["terminal_job"]["job_id"] == terminal.job_id
    assert terminal_readiness["dense_index"]["reason_code"] == "dense_index_build_failed"

    monkeypatch.setattr(
        ragi_api.PersistentLearnedDenseIndexStore,
        "status",
        lambda _store, generation_id, profile_digest: DenseIndexStatus(
            EmbeddingReadinessState.ready,
            generation_id,
            profile_digest,
            "sha256:" + "f" * 64,
        ),
    )
    recovered_readiness = client.get("/api/v1/learned-retrieval").json()
    assert recovered_readiness["dense_index"]["state"] == "ready"
    assert recovered_readiness["dense_index"]["terminal_job"] is None
    assert recovered_readiness["dense_index"]["reason_code"] is None


def test_create_app_passes_disclosure_authority_to_the_question_application(
    tmp_path: Path,
) -> None:
    application_profile = application_runtime_profile_by_id("ragi-application-codex-semantic-v43")
    semantic_profile = semantic_pipeline_profile_by_id(
        application_profile.semantic_pipeline_profile_id
    )
    authority = SemanticDisclosureAuthority(
        authority_id="disclosure-authority:api-test",
        authority_digest="sha256:" + "a" * 64,
        session_nonce_digest="sha256:" + "b" * 64,
    )
    app = create_app(
        tmp_path,
        reader_assembly=ReaderAssembly(
            reader_variant=ReaderVariant(application_profile.reader_variant),
            semantic_requirement_grounder=None,
            integrated_profile=integrated_profile_for_application(application_profile),
            semantic_pipeline_profile=semantic_profile,
            semantic_disclosure_authority=authority,
        ),
        retrieval_profile=library_retrieval_profile_by_id(application_profile.retrieval_profile_id),
        evidence_lane_profile=evidence_lane_profile_by_id(
            application_profile.evidence_lane_profile_id
        ),
        efficiency_profile=library_efficiency_profile_by_id(
            application_profile.efficiency_profile_id
        ),
        run_workers=False,
    )

    application = app.state.runtime.services.application
    assert application.semantic_disclosure_authority == authority


def test_application_rejects_an_invalid_semantic_concurrency_limit(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="must be one or two"):
        create_app(
            tmp_path,
            semantic_concurrency_limit=0,
            run_workers=False,
        )


def test_document_can_be_removed_from_the_active_corpus(tmp_path: Path) -> None:
    client = _client(tmp_path, with_corpus=True)
    document = client.get("/api/v1/documents").json()["items"][0]

    response = client.delete(
        f"/api/v1/documents/{document['document_id']}",
    )

    assert response.status_code == 200
    assert response.json()["action"] == "document_removed"
    assert response.json()["removed_document_ids"] == [document["document_id"]]
    assert response.json()["active_corpus_generation_id"] is None
    assert client.get("/api/v1/repository/summary").json()["document_count"] == 0
    assert client.get("/api/v1/documents").json()["items"] == []


def test_corpus_reset_is_safe_and_idempotent(tmp_path: Path) -> None:
    client = _client(tmp_path, with_corpus=True)

    first = client.delete("/api/v1/corpus")
    second = client.delete("/api/v1/corpus")

    assert first.status_code == 200
    assert first.json()["action"] == "corpus_reset"
    assert len(first.json()["removed_document_ids"]) == 1
    assert second.status_code == 200
    assert second.json()["removed_document_ids"] == []
    assert client.get("/api/v1/repository/summary").json()["document_count"] == 0


def test_document_removal_requires_the_browser_security_token(tmp_path: Path) -> None:
    client = _client(tmp_path, with_corpus=True, bootstrap_security=False)
    document = client.get("/api/v1/documents").json()["items"][0]

    response = client.delete(f"/api/v1/documents/{document['document_id']}")

    assert response.status_code == 403
    assert response.json()["code"] == "same_origin_required"


def test_pause_releases_cached_search_data_and_preserves_unsaved_work(tmp_path: Path) -> None:
    client = _client(tmp_path, with_corpus=True, run_workers=False)
    runtime = client.app.state.runtime
    store = runtime.store
    pointer = runtime.knowledge_bodies.active_pointer_path.read_bytes()
    before = build_active_body_closure(store.root)
    snapshot = store.active_snapshot()
    assert snapshot is not None
    store.load_paragraph_bundles(snapshot)
    assert client.get("/api/v1/knowledge-bodies").json()["modified"]

    endpoint = "/api/v1/knowledge-bodies/pause"
    stale = client.put(endpoint, json={"paused": True, "expected_body_id": new_body_id()})
    assert stale.status_code == 409
    assert stale.json()["code"] == "active_topic_changed"
    assert not runtime.active_topic_paused.is_set()

    body_id = runtime.knowledge_bodies.read_active_pointer().body_id
    paused = client.put(endpoint, json={"paused": True, "expected_body_id": body_id})
    assert paused.status_code == 200
    assert paused.json() == {"paused": True}
    assert store._active_snapshot_cache is None
    assert store._paragraph_bundle_cache == ()
    assert runtime.active_topic_paused.is_set()
    assert runtime.process_one(JobKind.ingestion) is None
    assert client.get("/api/v1/topics").json()["active_topic_paused"] is True
    assert client.get("/api/v1/repository/summary").json()["document_count"] == 1

    document = client.get("/api/v1/documents").json()["items"][0]
    blocked = client.delete(f"/api/v1/documents/{document['document_id']}")
    assert blocked.status_code == 409
    assert blocked.json()["code"] == "active_topic_paused"
    assert runtime.knowledge_bodies.active_pointer_path.read_bytes() == pointer
    assert build_active_body_closure(store.root) == before

    resumed = client.put(endpoint, json={"paused": False})
    assert resumed.status_code == 200
    assert resumed.json() == {"paused": False}
    assert not runtime.active_topic_paused.is_set()
    assert client.get("/api/v1/knowledge-bodies").json()["modified"]
    assert store.active_snapshot() == snapshot
    assert runtime.knowledge_bodies.active_pointer_path.read_bytes() == pointer
    assert build_active_body_closure(store.root) == before

    upload = client.post(
        "/api/v1/uploads",
        headers={"Idempotency-Key": "api-upload:blocks-topic-pause"},
        files={"file": ("waiting.pdf", b"%PDF-1.4\nfixture\n%%EOF", "application/pdf")},
    )
    assert upload.status_code == 202
    rejected = client.put(endpoint, json={"paused": True})
    assert rejected.status_code == 409
    assert rejected.json()["code"] == "active_topic_pause_busy"
    assert not runtime.active_topic_paused.is_set()


def test_topic_save_rejects_an_inventory_too_large_to_reopen(tmp_path, monkeypatch):
    from super_rag.ragi import knowledge_body

    client = _client(tmp_path, with_corpus=True, run_workers=False, project_selection_enabled=True)
    bodies = client.app.state.runtime.knowledge_bodies
    before = bodies.read_active_pointer()
    command = {
        "idempotency_key": "large-inventory",
        "expected_pointer_digest": before.pointer_digest,
        "expected_body_id": before.body_id,
        "expected_working_instance_id": before.working_instance_id,
    }
    endpoint = "/api/v1/knowledge-bodies/save"
    payload = {"command": command, "display_name": "Estuary survey"}
    # Exercise the real writer and reader without creating a 256 MiB test file.
    with monkeypatch.context() as scoped:
        scoped.setattr(knowledge_body, "MAX_KNOWLEDGE_BODY_MANIFEST_BYTES", 128)
        response = client.post(endpoint, json=payload)
        assert response.status_code == 422
        assert response.json()["code"] == "knowledge_body_inventory_too_large"
        assert not bodies.discover_package_manifests()
        assert bodies.read_active_pointer() == before
        assert client.get("/api/v1/topics").status_code == 200
    command["idempotency_key"] = "save-after-inventory-check"
    retry = client.post(endpoint, json=payload)
    assert retry.status_code == 200, retry.text
    assert len(bodies.discover_package_manifests()) == 1


@pytest.mark.parametrize(("decision", "version_count", "document_count"), [
    ("save_current", 2, 0),
    ("discard_current", 1, 1),
])
def test_end_modifications_keeps_saved_topics_available_for_chat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decision: str, version_count: int, document_count: int,
) -> None:
    client = _client(tmp_path, with_corpus=True, run_workers=False, project_selection_enabled=True)
    runtime = client.app.state.runtime
    bodies = runtime.knowledge_bodies

    def command(key, **fields):
        pointer = bodies.read_active_pointer()
        assert pointer is not None
        return {
            "idempotency_key": key,
            "expected_pointer_digest": pointer.pointer_digest,
            "expected_body_id": pointer.body_id,
            "expected_working_instance_id": pointer.working_instance_id,
            **fields,
        }

    saved = client.post("/api/v1/knowledge-bodies/save", json={
        "command": command("original-save"), "display_name": "Agriculture",
    })
    assert saved.status_code == 200, saved.text
    original = saved.json()["saved_version"]
    topic_id = original["body_id"]
    original_package = bodies._package_path(topic_id, original["version_id"])
    manifest = bodies.read_package_manifest(original_package)

    document = client.get("/api/v1/documents").json()["items"][0]
    assert client.delete(f"/api/v1/documents/{document['document_id']}").status_code == 200
    dirty = bodies.active_pointer_path.read_bytes()
    assert client.get("/api/v1/topics").json()["cards"][0]["is_modified"]

    paused = client.put("/api/v1/knowledge-bodies/pause", json={"paused": True, "expected_body_id": topic_id})
    assert paused.status_code == 200, paused.text
    chat = client.post("/api/v1/chat/sessions")
    assert chat.status_code == 201, chat.text
    session_id = chat.json()["session_id"]
    messages = f"/api/v1/chat/sessions/{session_id}/messages"
    blocked = client.post(messages, headers={"Idempotency-Key": "blocked"}, json={
        "question": "Question about the working copy", "working_topic_id": topic_id,
    })
    assert blocked.status_code == 409 and blocked.json()["code"] == "active_topic_paused"
    selected = client.post(messages, headers={"Idempotency-Key": "paused-query"}, json={
        "question": "What does the synthetic saved source contain?", "project_ids": [topic_id],
    })
    assert selected.status_code == 202, selected.text
    assert selected.json()["project_scope"]["projects"][0]["version_id"] == original["version_id"]
    ending = "/api/v1/knowledge-bodies/end-modifications"
    busy = client.post(ending, json={"command": command("busy-end", dirty_decision=decision)})
    assert busy.status_code == 409 and busy.json()["code"] == "topic_modifications_busy"
    assert bodies.active_pointer_path.read_bytes() == dirty
    assert len(runtime.database.list_knowledge_body_version_projections()) == 1
    finished = runtime.process_one(JobKind.chat)
    assert finished is not None and finished.state == JobState.completed
    message_url = f"/api/v1/chat/messages/{selected.json()['message_id']}"
    prior = client.get(message_url).json()
    assert prior["job"]["state"] == "completed"
    assert runtime.active_topic_paused.is_set()

    cancelled = client.post(ending, json={"command": command("cancel-end", dirty_decision="cancel")})
    assert cancelled.json()["status"] == "cancelled"
    assert bodies.active_pointer_path.read_bytes() == dirty and runtime.active_topic_paused.is_set()
    assert len(runtime.database.list_knowledge_body_version_projections()) == 1

    lifecycle = client.app.state.knowledge_body_lifecycle
    new_body = lifecycle.new_body

    def try_question_while_ending(*args, **kwargs):
        concurrent = client.post(messages, headers={"Idempotency-Key": "concurrent-query"}, json={
            "question": "Search the saved topic", "project_ids": [topic_id],
        })
        assert concurrent.status_code == 409
        assert concurrent.json()["code"] == "ending_topic_modifications"
        return new_body(*args, **kwargs)

    monkeypatch.setattr(lifecycle, "new_body", try_question_while_ending)
    ended = client.post(ending, json={"command": command("end", dirty_decision=decision)})
    assert ended.status_code == 200, ended.text
    assert ended.json()["reason_code"] == "topic_modifications_ended"
    assert ended.json()["recycle_receipt"] is not None
    assert not runtime.active_topic_paused.is_set()
    assert bodies.read_package_manifest(original_package) == manifest
    topics = client.get("/api/v1/topics").json()
    assert topics["editing_closed"] and topics["unsaved_work"] is None
    health = client.get("/api/v1/health").json()
    assert health["editing_closed"] and not health["corpus_ready"]
    assert "retrieval_not_ready" not in health["reasons"]
    card, = topics["cards"]
    assert not card["is_active"] and card["body_id"] == topic_id
    assert card["saved_version_count"] == version_count
    assert card["counts"]["document_count"] == document_count
    reopened = client.get(message_url).json()
    assert reopened["question"] == prior["question"]
    assert reopened["answer_text"] == prior["answer_text"]
    assert reopened["project_scope"] == prior["project_scope"]
    assert reopened["citations"] == prior["citations"]
    assert client.delete("/api/v1/corpus").json()["code"] == "topic_not_open_for_editing"

    new_chat = client.post("/api/v1/chat/sessions").json()
    admitted = client.post(f"/api/v1/chat/sessions/{new_chat['session_id']}/messages",
        headers={"Idempotency-Key": "after-end"}, json={
            "question": "What is in the saved topic?", "project_ids": [topic_id],
        })
    assert admitted.status_code == 202, admitted.text
    assert admitted.json()["project_scope"]["projects"][0]["version_id"] == card["selected_version_id"]


@pytest.mark.parametrize("guard_enabled", [False, True])
def test_save_current_search_job_cannot_race_the_topic_switch(
    tmp_path: Path, guard_enabled: bool,
) -> None:
    from contextlib import nullcontext
    from queue import Queue
    from threading import Event, Thread

    from super_rag.ragi.contracts import IndexingOutcome, JobRecord
    from super_rag.retrieval.learned_index_jobs import LearnedIndexJobResult

    client = _client(tmp_path, with_corpus=True, run_workers=False, project_selection_enabled=True)
    runtime = client.app.state.runtime
    bodies = runtime.knowledge_bodies
    lifecycle = client.app.state.knowledge_body_lifecycle
    if not guard_enabled:
        lifecycle.operation_guard = nullcontext
    release = Event()
    observations: Queue[str] = Queue()
    threads: list[Thread] = []
    job_id = "job:saved-topic-search-index:" + "a" * 32

    def build_index(_job, _cancel):
        observations.put("claimed")
        assert release.wait(10)
        return LearnedIndexJobResult(outcome=IndexingOutcome.published, result_id="saved-search:test")

    def start_index(version):
        runtime.database.create_or_replay_active_index_job(JobRecord(
            job_id=job_id, kind=JobKind.saved_topic_search_index, state=JobState.queued,
            created_at="2026-08-17T15:00:00Z", updated_at="2026-08-17T15:00:00Z",
            attempt_count=0, generation_id=version.version_id,
            component_profile_digest="sha256:" + "a" * 64,
            idempotency_key="saved-search-race-test",
        ))
        runtime.index_job_handlers[JobKind.saved_topic_search_index] = build_index

        def worker():
            runtime.process_one(JobKind.saved_topic_search_index)
            observations.put("returned")

        thread = Thread(target=worker)
        threads.append(thread)
        thread.start()
        # Observe either a claimed job (the defect) or a deferred worker pass.
        observations.get(timeout=10)

    lifecycle.saved_version_projector = start_index
    pointer = bodies.read_active_pointer()
    assert pointer is not None
    try:
        response = client.post("/api/v1/knowledge-bodies/end-modifications", json={"command": {
            "idempotency_key": "save-and-end-with-search",
            "expected_pointer_digest": pointer.pointer_digest,
            "expected_body_id": pointer.body_id,
            "expected_working_instance_id": pointer.working_instance_id,
            "dirty_decision": "save_current", "save_current_display_name": "Archive",
        }})
    finally:
        release.set()
        for thread in threads:
            thread.join(timeout=10)
            assert not thread.is_alive()
    if not guard_enabled:
        # Controlled reproduction of the prior race, retaining its safe refusal.
        assert response.status_code == 409, response.text
        assert not client.get("/api/v1/topics").json().get("editing_closed", False)
        assert runtime.database.get_job(job_id).state == JobState.completed
        assert len(lifecycle.list_saved()) == 1
        return
    assert response.status_code == 200, response.text
    assert response.json()["reason_code"] == "topic_modifications_ended"
    assert runtime.database.get_job(job_id).state == JobState.queued
    assert client.get("/api/v1/topics").json()["editing_closed"]
    # Releasing the lifecycle guard makes the preserved job runnable again.
    runtime.index_job_handlers[JobKind.saved_topic_search_index] = build_index
    completed = runtime.process_one(JobKind.saved_topic_search_index)
    assert completed is not None and completed.state == JobState.completed


def test_pause_clears_warmed_provider_source_state(tmp_path: Path) -> None:
    root = tmp_path / "pause-provider-cache"
    store = _bootstrap_empty_current_body(root)
    application = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(),
        now=_Clock(),
    )
    source = store.inbox / "pause-cache-source.pdf"
    shutil.copyfile(SOURCE, source)
    application.process_document(source, run_id="api-fixture:pause-cache")

    app = create_app(root, run_workers=False)
    runtime = app.state.runtime
    cache = runtime.services.application.retrieval_index_cache
    assert isinstance(cache, LocalLibraryIndexCache)
    snapshot = runtime.store.active_snapshot()
    assert snapshot is not None
    bundle, cache_hit = cache.acquire(snapshot, RAGI_TABLE_ROUTING_PROFILE)
    assert not cache_hit
    assert cache.acquire(snapshot, RAGI_TABLE_ROUTING_PROFILE) == (bundle, True)
    assert cache.stats().entries == 1

    client = TestClient(app)
    browser_session = client.get("/api/v1/browser-session")
    client.headers.update({
        "Origin": "http://testserver",
        "X-CSRF-Token": browser_session.json()["csrf_token"],
    })
    pointer_path = runtime.knowledge_bodies.active_pointer_path
    active_pointer = pointer_path.read_bytes()
    endpoint = "/api/v1/knowledge-bodies/pause"

    paused = client.put(endpoint, json={"paused": True})
    assert paused.status_code == 200
    assert paused.json() == {"paused": True}
    assert cache.stats().entries == 0
    assert pointer_path.read_bytes() == active_pointer

    resumed = client.put(endpoint, json={"paused": False})
    assert resumed.status_code == 200
    assert resumed.json() == {"paused": False}
    assert pointer_path.read_bytes() == active_pointer
    resumed_snapshot = runtime.store.active_snapshot()
    assert resumed_snapshot is not None
    assert resumed_snapshot.generation.generation_id == snapshot.generation.generation_id
    rebuilt_bundle, cache_hit = cache.acquire(resumed_snapshot, RAGI_TABLE_ROUTING_PROFILE)
    assert not cache_hit
    assert rebuilt_bundle is not bundle
    assert cache.stats().entries == 1


def test_corpus_mutation_waits_for_queued_work(tmp_path: Path) -> None:
    client = _client(tmp_path, with_corpus=True, run_workers=False)
    document = client.get("/api/v1/documents").json()["items"][0]
    upload = client.post(
        "/api/v1/uploads",
        headers={"Idempotency-Key": "api-upload:blocks-corpus-mutation"},
        files={"file": ("waiting.pdf", b"%PDF-1.4\nfixture\n%%EOF", "application/pdf")},
    )
    assert upload.status_code == 202
    assert upload.json()["job"]["state"] == "queued"

    response = client.delete(f"/api/v1/documents/{document['document_id']}")

    assert response.status_code == 409
    assert response.json()["code"] == "corpus_mutation_busy"
    assert client.get("/api/v1/repository/summary").json()["document_count"] == 1


@pytest.mark.parametrize(
    "application_profile_id,selected_registry_profile",
    (
        (None, "reference.v1"),
        ("ragi-application-v0.41", "reference.v1"),
        ("ragi-application-v0.42", "reference.v1"),
        ("ragi-application-v0.42+resolved-untrusted", "reference.v1"),
        ("ragi-application-v0.42+resolved-fixture", "ragi-v0.42.local-20261014.v1"),
    ),
)
def test_default_web_app_gives_large_pdfs_a_bounded_reconstruction_window(
    tmp_path: Path,
    monkeypatch,
    application_profile_id: str | None,
    selected_registry_profile: str,
) -> None:
    captured = {}

    def build_reconstructor(*, scratch_root, limits, cancel_requested, component_registry_profile):
        captured["scratch_root"] = scratch_root
        captured["limits"] = limits
        captured["cancel_requested"] = cancel_requested
        captured["component_registry_profile"] = component_registry_profile
        return _FixtureReconstructor()

    monkeypatch.setattr(ragi_api, "ContainedPdfReconstructor", build_reconstructor)

    ragi_api.create_app(
        tmp_path / "library", run_workers=False,
        reader_assembly=(
            ReaderAssembly(
                reader_variant=ReaderVariant.legacy, semantic_requirement_grounder=None,
                integrated_profile=PRODUCTION_INTEGRATED_PROFILE,
                application_runtime_profile_id=application_profile_id,
                application_runtime_profile_digest="sha256:" + "a" * 64,
                reconstruction_registry_profile=selected_registry_profile,
            ) if application_profile_id is not None else None
        ),
    )
    assert captured["component_registry_profile"] == selected_registry_profile
    assert captured["limits"].max_file_bytes == 100_000_000
    assert captured["limits"].max_pages == 2_500
    assert captured["limits"].max_wall_seconds == 600
    assert captured["limits"].max_cpu_seconds == 300
    assert captured["limits"].max_output_bytes == 256_000_000
    assert captured["limits"].max_output_files == 100_000


def test_chat_accepts_one_named_read_only_ablation_profile(tmp_path: Path) -> None:
    client = _client(tmp_path, with_corpus=True)
    session = client.post("/api/v1/chat/sessions").json()
    profile_id = "ragi-evidence-lanes-evaluation-011-shortcut-0.v1"
    submitted = client.post(
        f"/api/v1/chat/sessions/{session['session_id']}/messages",
        headers={"Idempotency-Key": "api-chat:profile"},
        json={
            "question": "What is supported?",
            "evidence_lane_profile_id": profile_id,
        },
    )
    assert submitted.status_code == 202
    message = client.get(f"/api/v1/chat/messages/{submitted.json()['message_id']}").json()
    assert message["evidence_lane_profile_id"] == profile_id
    assert message["requested_answer_detail"] == "standard"
    assert message["effective_answer_detail"] == "standard"

    invalid = client.post(
        f"/api/v1/chat/sessions/{session['session_id']}/messages",
        headers={"Idempotency-Key": "api-chat:invalid-profile"},
        json={
            "question": "What is supported?",
            "evidence_lane_profile_id": "unregistered-profile",
        },
    )
    assert invalid.status_code == 422


def test_mutations_require_same_origin_session_bound_csrf(tmp_path: Path) -> None:
    client = _client(tmp_path, bootstrap_security=False)
    path = "/api/v1/chat/sessions"

    missing = client.post(path)
    browser_session = client.get("/api/v1/browser-session")
    token = browser_session.json()["csrf_token"]
    cross_origin = client.post(
        path,
        headers={"Origin": "https://attacker.invalid", "X-CSRF-Token": token},
    )
    wrong_token = client.post(
        path,
        headers={"Origin": "http://testserver", "X-CSRF-Token": "0" * 64},
    )
    accepted = client.post(
        path,
        headers={"Origin": "http://testserver", "X-CSRF-Token": token},
    )

    assert missing.status_code == 403
    assert missing.json()["code"] == "same_origin_required"
    assert cross_origin.status_code == 403
    assert cross_origin.json()["code"] == "same_origin_required"
    assert wrong_token.status_code == 403
    assert wrong_token.json()["code"] == "csrf_invalid"
    assert accepted.status_code == 201
    assert browser_session.cookies.get("ragi_session")


def test_declared_oversized_upload_is_rejected_before_multipart_parsing(
    tmp_path: Path,
) -> None:
    client = _client(tmp_path)

    response = client.post(
        "/api/v1/uploads",
        content=b"",
        headers={"Content-Length": str(300 * 1024 * 1024)},
    )

    assert response.status_code == 413
    assert response.json()["code"] == "upload_too_large"


def test_pdf_upload_is_queued_and_processed_by_the_ingestion_lane(tmp_path: Path) -> None:
    client = _client(tmp_path)

    response = client.post(
        "/api/v1/uploads",
        headers={"Idempotency-Key": "api-upload:one"},
        files={"file": ("paper.pdf", b"%PDF-1.4\nfixture\n%%EOF", "application/pdf")},
    )

    assert response.status_code == 202
    job_id = response.json()["job"]["job_id"]
    assert response.json()["job"]["state"] == "queued"
    client.app.state.runtime.process_one(JobKind.ingestion)
    job = client.get(f"/api/v1/jobs/{job_id}").json()
    assert job["state"] == "completed"
    assert job["ingestion_outcome"] == "quarantined"
    queue = client.get("/api/v1/ingestion-queue").json()
    assert queue[0]["upload"]["original_name"] == "paper.pdf"
    assert queue[0]["job"]["job_id"] == job_id
    assert queue[0]["reason"] == "synthetic API boundary fixture"
    events = client.get("/api/v1/events?after=0").json()
    assert events["latest_event_id"] >= events["items"][-1]["event_id"]
    assert [event["event_type"] for event in events["items"]] == [
        "queued",
        "leased",
        "running",
        "completed",
    ]
    resumed = client.get(
        "/api/v1/events?after=0",
        headers={"Last-Event-ID": str(events["items"][-2]["event_id"])},
    ).json()
    assert [event["event_type"] for event in resumed["items"]] == ["completed"]
    assert client.get("/api/v1/repository/summary").json()["attention_ingestion_count"] == 1
    acknowledged = client.post(f"/api/v1/jobs/{job_id}/acknowledge")
    assert acknowledged.status_code == 200
    # Acknowledgement hides the old warning; it does not make the PDF searchable.
    assert client.get("/api/v1/repository/summary").json()["attention_ingestion_count"] == 1
    assert client.get("/api/v1/ingestion-queue").json()[0]["acknowledged"] is True


def test_pdf_upload_leaves_processing_to_the_supervised_ingestion_lane(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _client(tmp_path)
    processed: list[JobKind] = []

    def record_process_one(kind: JobKind):
        processed.append(kind)
        return None

    monkeypatch.setattr(client.app.state.runtime, "process_one", record_process_one)

    response = client.post(
        "/api/v1/uploads",
        headers={"Idempotency-Key": "api-upload:supervisor-owned"},
        files={"file": ("paper.pdf", b"%PDF-1.4\nfixture\n%%EOF", "application/pdf")},
    )

    assert response.status_code == 202
    assert response.json()["job"]["state"] == "queued"
    assert processed == []


def test_active_body_http_upload_is_bound_to_the_pinned_working_instance(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library"
    bodies = KnowledgeBodyStore(root)
    bodies.active_body_root.mkdir(parents=True)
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
    database = RagiDatabase(root)
    runtime = RagiRuntime(
        root,
        database,
        _ApiServices(corpus_generation_id="corpus:unused", evidence_id="source-leaf:unused"),
        now=lambda: datetime(2026, 7, 28, 12, 0, tzinfo=UTC),
        identity=lambda: "active-api-identity",
    )
    uploads = UploadManager(
        root,
        database,
        now=lambda: datetime(2026, 7, 28, 12, 0, tzinfo=UTC),
        identity=lambda: "active-api-upload",
    )
    app = create_app(
        root,
        runtime=runtime,
        upload_manager=uploads,
        repository=RepositoryReader(bodies.active_body_root, database),
        run_workers=False,
    )
    client = TestClient(app)
    browser_session = client.get("/api/v1/browser-session")
    client.headers.update(
        {
            "Origin": "http://testserver",
            "X-CSRF-Token": browser_session.json()["csrf_token"],
        }
    )

    response = client.post(
        "/api/v1/uploads",
        headers={"Idempotency-Key": "active-body-upload"},
        files={"file": ("paper.pdf", b"%PDF-1.4\nfixture\n%%EOF", "application/pdf")},
    )

    assert response.status_code == 202
    payload = response.json()
    assert (
        database.get_operational_body_binding("upload", payload["upload"]["upload_id"]).binding
        == pointer.binding
    )
    assert (
        database.get_operational_body_binding("job", payload["job"]["job_id"]).binding
        == pointer.binding
    )
    admitted = root / payload["upload"]["admitted_relative_path"]
    assert admitted.parent == root / "inbox"
    assert admitted.is_file()


def test_knowledge_body_api_bypasses_shared_lease_and_saves_with_csrf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "knowledge-body-api"
    bodies = KnowledgeBodyStore(root)
    bodies.active_body_root.mkdir(parents=True)
    DocumentLibraryStore(bodies.active_body_root).initialize()
    closure = build_active_body_closure(bodies.active_body_root)
    pointer = make_active_pointer(
        body_id=new_body_id(),
        working_instance_id=new_body_instance_id(),
        active_epoch=1,
        mutation_sequence=0,
        component_roots=closure.component_roots,
        body_root_digest=closure.root_digest,
        activated_at="2026-08-17T15:00:00Z",
    )
    bodies.bootstrap_active_pointer(pointer)
    database = RagiDatabase(root)
    runtime = RagiRuntime(
        root,
        database,
        _ApiServices(corpus_generation_id="corpus:unused", evidence_id="source-leaf:unused"),
    )
    uploads = UploadManager(root, database)
    app = create_app(
        root,
        runtime=runtime,
        upload_manager=uploads,
        repository=RepositoryReader(bodies.active_body_root, database),
        recycle_bin=FakeRecycleBinAdapter(tmp_path / "trash"),
        run_workers=False,
    )
    client = TestClient(app)
    unsaved_topics = client.get("/api/v1/topics").json()
    assert unsaved_topics["unsaved_work"]["body_id"] == pointer.body_id
    assert unsaved_topics["unsaved_work"]["title"] == "Unsaved work"
    assert unsaved_topics["cards"] == []
    browser_session = client.get("/api/v1/browser-session")
    command = {
        "idempotency_key": "save-through-api",
        "expected_pointer_digest": pointer.pointer_digest,
        "expected_body_id": pointer.body_id,
        "expected_working_instance_id": pointer.working_instance_id,
    }

    forbidden = client.post(
        "/api/v1/knowledge-bodies/save",
        json={"command": command, "display_name": "API body"},
    )
    assert forbidden.status_code == 403
    forbidden_integrity = client.post("/api/v1/knowledge-bodies/integrity-check")
    assert forbidden_integrity.status_code == 403

    client.headers.update(
        {
            "Origin": "http://testserver",
            "X-CSRF-Token": browser_session.json()["csrf_token"],
        }
    )
    integrity = client.post("/api/v1/knowledge-bodies/integrity-check")
    assert integrity.status_code == 200
    assert integrity.json()["state"] == "current"
    assert integrity.json()["reason_code"] == "current_generation_ready"
    response = client.post(
        "/api/v1/knowledge-bodies/save",
        json={"command": command, "display_name": "API body"},
    )

    assert response.status_code == 200
    assert response.json()["saved_version"]["display_name"] == "API body"
    overview = client.get("/api/v1/knowledge-bodies").json()
    assert overview["modified"] is False
    assert len(overview["saved_versions"]) == 1
    topics = client.get("/api/v1/topics")
    assert topics.status_code == 200
    first_card = topics.json()["cards"][0]
    assert first_card["body_id"] == pointer.body_id
    assert first_card["title"] == "API body"
    assert first_card["is_active"] is True
    assert first_card["is_modified"] is False
    assert first_card["current_counts"] == first_card["counts"]
    assert first_card["preview"]["state"] == "unavailable"
    assert first_card["preview"]["reason_code"] == "saved_topic_has_no_wiki_graph"
    assert topics.json()["unsaved_work"] is None

    queued = client.post(
        "/api/v1/uploads",
        headers={"Idempotency-Key": "queued-before-body-save"},
        files={"file": ("waiting.pdf", b"%PDF-1.4\nfixture\n%%EOF", "application/pdf")},
    )
    assert queued.status_code == 202
    current = overview["active_pointer"]
    queued_work_save = client.post(
        "/api/v1/knowledge-bodies/save",
        json={
            "command": {
                "idempotency_key": "save-with-queued-work",
                "expected_pointer_digest": current["pointer_digest"],
                "expected_body_id": current["body_id"],
                "expected_working_instance_id": current["working_instance_id"],
            },
            "display_name": None,
        },
    )

    assert queued_work_save.status_code == 200
    assert len(client.get("/api/v1/knowledge-bodies").json()["saved_versions"]) == 2
    latest_topics = client.get("/api/v1/topics").json()["cards"]
    assert len(latest_topics) == 1
    assert latest_topics[0]["saved_version_count"] == 2
    assert (
        latest_topics[0]["selected_version_id"]
        == (queued_work_save.json()["saved_version"]["version_id"])
    )

    restarted = TestClient(
        create_app(
            root,
            recycle_bin=FakeRecycleBinAdapter(tmp_path / "restart-trash"),
            run_workers=False,
        )
    )
    assert restarted.get("/api/v1/topics").json() == client.get("/api/v1/topics").json()

    lifecycle_type = ragi_api.KnowledgeBodyLifecycleService
    original_list_saved = lifecycle_type.list_saved
    saved_listing_calls = 0

    def count_manifest_listing(service: object) -> tuple[object, ...]:
        nonlocal saved_listing_calls
        saved_listing_calls += 1
        return original_list_saved(service)

    def reject_full_package_scan(_service: object) -> tuple[object, ...]:
        raise AssertionError("topic cards must not rehash every saved file")

    monkeypatch.setattr(lifecycle_type, "list_saved", count_manifest_listing)
    monkeypatch.setattr(
        lifecycle_type,
        "list_complete_saved",
        reject_full_package_scan,
    )
    assert client.get("/api/v1/topics").status_code == 200
    assert saved_listing_calls == 1


def test_empty_app_initializes_current_body_without_legacy_reads(tmp_path: Path) -> None:
    root = tmp_path / "empty-app"
    app = create_app(
        root,
        recycle_bin=FakeRecycleBinAdapter(tmp_path / "trash"),
        run_workers=False,
    )
    client = TestClient(app)
    browser_session = client.get("/api/v1/browser-session")
    client.headers.update(
        {
            "Origin": "http://testserver",
            "X-CSRF-Token": browser_session.json()["csrf_token"],
        }
    )

    before = client.get("/api/v1/knowledge-bodies").json()
    assert before["startup"]["state"] == "empty_uninitialized"
    assert client.get("/api/v1/documents").status_code == 409

    initialized = client.post(
        "/api/v1/knowledge-bodies/initialize",
        json={"command": {"idempotency_key": "initialize-empty"}},
    )

    assert initialized.status_code == 200
    assert initialized.json()["status"] == "completed"
    after = client.get("/api/v1/knowledge-bodies").json()
    assert after["startup"]["state"] == "current"
    assert client.get("/api/v1/documents").status_code == 200


def test_body_switch_keeps_predecessor_session_readable_but_read_only(
    tmp_path: Path,
) -> None:
    client = _client(tmp_path, run_workers=False)
    before = client.get("/api/v1/knowledge-bodies").json()["active_pointer"]
    old_session = client.post("/api/v1/chat/sessions").json()
    assert old_session["active"] is True
    assert old_session["read_only"] is False
    assert old_session["originating_body_id"] == before["body_id"]

    switched = client.post(
        "/api/v1/knowledge-bodies/new",
        json={
            "command": {
                "idempotency_key": "api-new-body-with-session",
                "expected_pointer_digest": before["pointer_digest"],
                "expected_body_id": before["body_id"],
                "expected_working_instance_id": before["working_instance_id"],
                "dirty_decision": "discard_current",
            }
        },
    )
    assert switched.status_code == 200
    assert switched.json()["status"] == "completed"

    historical = client.get(f"/api/v1/chat/sessions/{old_session['session_id']}").json()
    assert historical["active"] is False
    assert historical["read_only"] is True
    assert historical["originating_body_id"] == before["body_id"]
    rejected = client.post(
        f"/api/v1/chat/sessions/{old_session['session_id']}/messages",
        headers={"Idempotency-Key": "historical-session-submit"},
        json={"question": "This must not run in the new body."},
    )
    assert rejected.status_code == 409

    successor = client.post("/api/v1/chat/sessions").json()
    assert successor["active"] is True
    assert successor["read_only"] is False
    assert successor["originating_body_id"] == switched.json()["active_pointer"]["body_id"]


def test_lifecycle_progress_and_cancellation_endpoints_are_csrf_protected(
    tmp_path: Path,
) -> None:
    client = _client(tmp_path, run_workers=False)
    token = "api-cancellation-token"

    forbidden = client.post(
        "/api/v1/knowledge-bodies/cancel",
        json={"cancellation_token": token},
        headers={"Origin": "http://not-testserver"},
    )
    assert forbidden.status_code == 403
    accepted = client.post(
        "/api/v1/knowledge-bodies/cancel",
        json={"cancellation_token": token},
    )
    assert accepted.status_code == 202
    assert accepted.json() == {"status": "cancellation_requested"}
    transactions = client.get("/api/v1/knowledge-bodies/transactions")
    assert transactions.status_code == 200
    assert isinstance(transactions.json(), list)


def test_invalid_pdf_is_rejected_without_a_job(tmp_path: Path) -> None:
    client = _client(tmp_path)

    response = client.post(
        "/api/v1/uploads",
        headers={"Idempotency-Key": "api-upload:bad"},
        files={"file": ("paper.pdf", b"not a PDF", "application/pdf")},
    )

    assert response.status_code == 422
    assert response.json()["code"] == "invalid_pdf_magic"
    assert client.get("/api/v1/jobs").json() == []


def test_job_queue_and_chat_history_endpoints_enforce_response_bounds(
    tmp_path: Path,
) -> None:
    client = _client(tmp_path, with_corpus=True)

    upload = client.post(
        "/api/v1/uploads",
        headers={"Idempotency-Key": "api-upload:bounded"},
        files={"file": ("paper.pdf", b"%PDF-1.4\nfixture\n%%EOF", "application/pdf")},
    )
    assert upload.status_code == 202
    assert len(client.get("/api/v1/jobs?limit=1").json()) == 1
    assert len(client.get("/api/v1/ingestion-queue?limit=1").json()) == 1
    assert client.get("/api/v1/jobs?limit=1001").status_code == 422
    assert client.get("/api/v1/ingestion-queue?limit=1001").status_code == 422

    session = client.post("/api/v1/chat/sessions").json()
    submitted = client.post(
        f"/api/v1/chat/sessions/{session['session_id']}/messages",
        headers={"Idempotency-Key": "api-chat:bounded"},
        json={"question": "What is bounded?"},
    )
    assert submitted.status_code == 202
    assert (
        len(client.get(f"/api/v1/chat/sessions/{session['session_id']}?limit=1").json()["messages"])
        == 1
    )
    assert client.get(f"/api/v1/chat/sessions/{session['session_id']}?limit=501").status_code == 422


def test_chat_session_question_and_terminal_answer_are_recoverable(tmp_path: Path) -> None:
    client = _client(tmp_path, with_corpus=True, run_workers=False)
    session = client.post("/api/v1/chat/sessions").json()

    submitted = client.post(
        f"/api/v1/chat/sessions/{session['session_id']}/messages",
        headers={"Idempotency-Key": "api-chat:one"},
        json={"question": "What is supported?"},
    )

    assert submitted.status_code == 202
    message_id = submitted.json()["message_id"]
    assert submitted.json()["job"]["state"] == "queued"
    client.app.state.runtime.process_one(ragi_api.JobKind.chat)
    message = client.get(f"/api/v1/chat/messages/{message_id}").json()
    assert message["job"]["state"] == "completed"
    progress = client.get(f"/api/v1/jobs/{message['job']['job_id']}/events")
    assert progress.status_code == 200
    assert any(
        item["progress_stage"] == "checking_evidence" and item["progress_status"] == "completed"
        for item in progress.json()["items"]
    )
    assert message["answer_text"] == "The API answer is grounded."
    assert message["citations"][0]["current"] is True
    recovered = client.get(f"/api/v1/chat/sessions/{session['session_id']}").json()
    assert recovered["messages"][0]["message_id"] == message_id

    replay = client.post(
        f"/api/v1/chat/sessions/{session['session_id']}/messages",
        headers={"Idempotency-Key": "api-chat:one"},
        json={"question": "What is supported?"},
    )
    conflict = client.post(
        f"/api/v1/chat/sessions/{session['session_id']}/messages",
        headers={"Idempotency-Key": "api-chat:one"},
        json={"question": "A different question"},
    )
    assert replay.json()["message_id"] == message_id
    assert conflict.status_code == 409
    assert conflict.json()["code"] == "idempotency_conflict"


def test_expand_answer_creates_a_new_linked_run_and_preserves_the_original(
    tmp_path: Path,
) -> None:
    client = _client(
        tmp_path,
        with_corpus=True,
        run_workers=False,
        answer_detail_supported=True,
    )
    session = client.post("/api/v1/chat/sessions").json()
    original = client.post(
        f"/api/v1/chat/sessions/{session['session_id']}/messages",
        headers={"Idempotency-Key": "api-chat:brief"},
        json={"question": "What is supported?", "answer_detail": "standard"},
    ).json()
    client.app.state.runtime.process_one(ragi_api.JobKind.chat)
    original = client.get(f"/api/v1/chat/messages/{original['message_id']}").json()
    client.app.state.runtime.identity = lambda: "expand-token"

    expanded = client.post(
        f"/api/v1/chat/sessions/{session['session_id']}/messages",
        headers={"Idempotency-Key": "api-chat:expand"},
        json={
            "question": original["question"],
            "answer_detail": "expanded",
            "expand_from_message_id": original["message_id"],
        },
    )

    assert expanded.status_code == 202, expanded.text
    assert expanded.json()["message_id"] != original["message_id"]
    assert expanded.json()["expansion_predecessor_message_id"] == original["message_id"]
    assert expanded.json()["expansion_predecessor_request_id"] == original["request_id"]
    assert expanded.json()["expansion_predecessor_answer_digest"].startswith("sha256:")
    assert client.get(f"/api/v1/chat/messages/{original['message_id']}").json() == original


def test_profile_without_answer_detail_support_rejects_expansion_modes(
    tmp_path: Path,
) -> None:
    client = _client(tmp_path, with_corpus=True, run_workers=False)
    session = client.post("/api/v1/chat/sessions").json()

    response = client.post(
        f"/api/v1/chat/sessions/{session['session_id']}/messages",
        headers={"Idempotency-Key": "api-chat:unsupported-detail"},
        json={"question": "What is supported?", "answer_detail": "expanded"},
    )

    assert response.status_code == 422
    assert response.json()["code"] == "answer_detail_not_supported"
    assert response.json()["message"] == (
        "The selected application profile supports Standard answers only."
    )


def test_chat_admission_does_not_execute_the_provider_on_the_request_path(
    tmp_path: Path,
) -> None:
    client = _client(tmp_path, with_corpus=True, run_workers=False)
    session = client.post("/api/v1/chat/sessions").json()
    calls: list[object] = []
    original = client.app.state.runtime.process_one
    services = client.app.state.runtime.services
    original_answer = services.answer_question

    def observed(kind):
        calls.append(kind)
        return original(kind)

    def slow_answer(*args, **kwargs):
        time.sleep(0.5)
        return original_answer(*args, **kwargs)

    client.app.state.runtime.process_one = observed
    services.answer_question = slow_answer
    started = time.perf_counter()
    submitted = client.post(
        f"/api/v1/chat/sessions/{session['session_id']}/messages",
        headers={"Idempotency-Key": "api-chat:admission-only"},
        json={"question": "What was durably admitted?"},
    )
    elapsed = time.perf_counter() - started

    assert submitted.status_code == 202
    assert submitted.json()["job"]["state"] == "queued"
    assert calls == []
    assert elapsed < 0.2


def test_chat_cancel_endpoint_closes_a_queued_question(tmp_path: Path) -> None:
    client = _client(tmp_path, with_corpus=True, run_workers=False)
    session = client.post("/api/v1/chat/sessions").json()
    submitted = client.post(
        f"/api/v1/chat/sessions/{session['session_id']}/messages",
        headers={"Idempotency-Key": "api-chat:cancel"},
        json={"question": "Do not execute this question"},
    ).json()

    response = client.post(f"/api/v1/jobs/{submitted['job']['job_id']}/cancel")

    assert response.status_code == 202
    assert response.json()["state"] == "terminal_failure"
    assert response.json()["error_code"] == "cancelled"
    message = client.get(f"/api/v1/chat/messages/{submitted['message_id']}").json()
    assert message["job"]["error_code"] == "cancelled"


def test_saved_session_list_is_compact_and_reads_no_sources(tmp_path, monkeypatch):
    from tests.unit.test_super_rag_ragi_database import _saved_history_message

    client = _client(tmp_path, run_workers=False)
    runtime = client.app.state.runtime
    with runtime.body_operation():
        for token in ("a", "b"):
            session = runtime.create_session()
            _saved_history_message(runtime.database, token, session=session)
    monkeypatch.setattr(runtime, "present_session", lambda *a: pytest.fail("summary loaded sources"))
    monkeypatch.setattr(runtime.services, "answer_question", lambda *a, **k: pytest.fail("history invoked provider"))
    response = client.get("/api/v1/chat/sessions?limit=1")
    assert response.status_code == 200
    page = response.json()
    assert len(page["items"]) == 1 and page["next_cursor"]
    summary = page["items"][0]
    assert summary["active"] is True and summary["read_only"] is False
    assert "messages" not in summary and "citations" not in summary and "answer_text" not in summary
    assert client.get("/api/v1/chat/sessions?limit=201").status_code == 422
    assert client.get("/api/v1/chat/sessions?cursor=invalid").status_code == 422
    with runtime.body_operation():
        _saved_history_message(runtime.database, "c", session=runtime.create_session())
    changed = client.get("/api/v1/chat/sessions", params={"cursor": page["next_cursor"]})
    assert changed.status_code == 409 and changed.json()["code"] == "session_history_changed"


def test_saved_session_delete_requires_csrf_and_preserves_local_audit(tmp_path):
    from tests.unit.test_super_rag_ragi_database import _saved_history_message

    client = _client(tmp_path, run_workers=False)
    runtime = client.app.state.runtime
    with runtime.body_operation():
        session = runtime.create_session()
        saved = _saved_history_message(runtime.database, "api-delete", session=session)
        retained = _saved_history_message(runtime.database, "api-keep", session=runtime.create_session())
    original = runtime.database.get_message(saved.message_id).model_dump_json()
    target = f"/api/v1/chat/sessions/{session.session_id}"
    assert client.delete(target, headers={"X-CSRF-Token": "invalid"}).status_code == 403
    assert client.get(target).status_code == 200
    assert client.delete(target).status_code == 204
    assert client.delete(target).status_code == 204
    assert client.get(target).status_code == 404
    assert client.get(f"/api/v1/chat/messages/{saved.message_id}").status_code == 404
    assert [row["session_id"] for row in client.get("/api/v1/chat/sessions").json()["items"]] == [retained.session_id]
    assert runtime.database.get_message(saved.message_id).model_dump_json() == original
    assert client.delete("/api/v1/chat/sessions/session:absent").status_code == 404


def test_saved_session_history_marks_previous_working_instance_read_only(tmp_path):
    from tests.unit.test_super_rag_ragi_database import _saved_history_message

    client = _client(tmp_path, run_workers=False)
    runtime = client.app.state.runtime
    with runtime.body_operation():
        session = runtime.create_session()
        _saved_history_message(runtime.database, "old-instance", session=session)
    before = client.get("/api/v1/chat/sessions").json()["items"][0]
    assert before["read_only"] is False
    with runtime.database.connect() as connection:
        row = connection.execute("SELECT record_json FROM operational_body_bindings WHERE record_kind='chat_session' AND record_id=?", (session.session_id,)).fetchone()
        import json
        binding = json.loads(row[0])
        binding["binding"]["working_instance_id"] = new_body_instance_id()
        connection.execute("UPDATE operational_body_bindings SET working_instance_id=?,record_json=? WHERE record_kind='chat_session' AND record_id=?", (binding["binding"]["working_instance_id"], json.dumps(binding), session.session_id))
    after = client.get("/api/v1/chat/sessions").json()["items"][0]
    assert after["read_only"] is True and after["active"] is False
    assert after["originating_body_id"] == before["originating_body_id"]


def test_saved_message_pages_use_one_projection_and_keep_historical_context(tmp_path, monkeypatch):
    from tests.unit.test_super_rag_ragi_database import _saved_history_message

    client = _client(tmp_path, run_workers=False)
    runtime = client.app.state.runtime
    with runtime.body_operation():
        session = runtime.create_session()
        saved = [_saved_history_message(runtime.database, f"paging-{i}", session=session) for i in range(5)]
        other = runtime.create_session()
    original = runtime.database.get_session(session.session_id).model_dump_json()
    monkeypatch.setattr(runtime.services, "answer_question", lambda *a, **k: pytest.fail("paging invoked provider"))
    calls = []
    present = runtime.present_session
    def observed(page):
        calls.append(len(page.messages))
        return present(page)
    monkeypatch.setattr(runtime, "present_session", observed)
    target = f"/api/v1/chat/sessions/{session.session_id}"
    recent = client.get(target, params={"limit": 2})
    assert recent.status_code == 200
    recent = recent.json()
    assert [m["message_id"] for m in recent["messages"]] == [m.message_id for m in saved[-2:]]
    assert recent["earlier_messages_cursor"] and calls == [2]
    middle = client.get(target + "/messages", params={"cursor": recent["earlier_messages_cursor"], "limit": 2}).json()
    assert [m["message_id"] for m in middle["items"]] == [m.message_id for m in saved[1:3]]
    assert middle["next_cursor"] and calls == [2, 2]
    # A previous working instance must remain historical on every older page.
    import json
    with runtime.database.connect() as connection:
        row = connection.execute("SELECT record_json FROM operational_body_bindings WHERE record_kind='chat_session' AND record_id=?", (session.session_id,)).fetchone()
        binding = json.loads(row[0])
        binding["binding"]["working_instance_id"] = new_body_instance_id()
        connection.execute("UPDATE operational_body_bindings SET working_instance_id=?,record_json=? WHERE record_kind='chat_session' AND record_id=?", (binding["binding"]["working_instance_id"], json.dumps(binding), session.session_id))
    oldest = client.get(target + "/messages", params={"cursor": middle["next_cursor"], "limit": 2}).json()
    assert oldest["next_cursor"] is None and calls == [2, 2, 1]
    message = oldest["items"][0]
    assert message["message_id"] == saved[0].message_id
    assert message["active_body_context"] is False
    assert message["originating_working_instance_id"] == binding["binding"]["working_instance_id"]
    assert message["answer_text"] == saved[0].answer_text
    assert message["user_message"] == saved[0].user_message
    assert message["citations"][0]["excerpt"] == saved[0].citations[0].excerpt
    assert runtime.database.get_session(session.session_id).model_dump_json() == original
    for params in ({"cursor": "invalid"}, {"cursor": ""}, {"limit": 501}, {"limit": 0}):
        assert client.get(target + "/messages", params=params).status_code == 422
    assert client.get(f"/api/v1/chat/sessions/{other.session_id}/messages", params={"cursor": recent["earlier_messages_cursor"]}).status_code == 422
    assert client.get(f"/api/v1/chat/sessions/{other.session_id}").json()["earlier_messages_cursor"] is None
    assert client.get(f"/api/v1/chat/sessions/{other.session_id}/messages").json() == {"schema_version": "ragi-api.v1", "items": [], "next_cursor": None}
    assert client.get("/api/v1/chat/sessions/missing/messages").status_code == 404
    assert client.delete(target).status_code == 204
    assert client.get(target + "/messages", params={"cursor": recent["earlier_messages_cursor"]}).status_code == 404
    assert runtime.database.get_session(session.session_id).model_dump_json() == original


def test_unprocessed_document_recovery_is_explicit_and_keeps_unknown_failures(tmp_path):
    from super_rag.ragi.contracts import JobKind, JobRecord, JobState, UploadRecord, UploadState
    client = _client(tmp_path, run_workers=False)
    runtime = client.app.state.runtime
    with runtime.body_operation():
        runtime.database.create_upload(UploadRecord(
            upload_id="upload:recovery-unknown", original_name="unknown.pdf", byte_size=9,
            state=UploadState.admitted, received_at="2026-10-15T12:00:00Z", updated_at="2026-10-15T12:00:00Z",
            admitted_relative_path="inbox/unknown.pdf", raw_digest="sha256:" + "a" * 64,
        ))
        runtime.database.create_job(JobRecord(
            job_id="job:recovery-unknown", kind=JobKind.ingestion, state=JobState.terminal_failure,
            created_at="2026-10-15T12:00:00Z", updated_at="2026-10-15T12:01:00Z", attempt_count=1,
            upload_id="upload:recovery-unknown", error_code="worker_execution_failed",
        ))
    response = client.get("/api/v1/documents/unprocessed")
    assert response.status_code == 200
    page = response.json()
    assert page["total_count"] == 1 and len(page["items"]) == 1
    assert page["items"][0]["upload_id"] == "upload:recovery-unknown"
    assert page["items"][0]["retry_available"] is False
    assert client.post("/api/v1/documents/unprocessed/upload:recovery-unknown/retry", headers={"Idempotency-Key": "recovery:blocked"}).status_code == 409
    assert len(runtime.database.list_uploads()) == 1


def test_document_replacement_from_restored_instance_uses_current_body_and_is_idempotent(tmp_path):
    import json

    from tests.unit.test_super_rag_ragi_uploads import _recovery_fixture
    client = _client(tmp_path, run_workers=False)
    runtime = client.app.state.runtime
    manager = client.app.state.upload_manager
    with runtime.body_operation():
        upload, job, _source = _recovery_fixture(manager, reason="reconstruction_failed:ValueError:PDF reconstruction did not complete: preflight_quarantine (javascript_structural: recorded prohibited marker)", report_only=True)
    original = runtime.database.get_upload(upload.upload_id).model_dump_json()
    with runtime.database.connect() as connection:
        row = connection.execute("SELECT record_json FROM operational_body_bindings WHERE record_kind='upload' AND record_id=?", (upload.upload_id,)).fetchone()
        binding = json.loads(row[0])
        current_instance = binding["binding"]["working_instance_id"]
        binding["binding"]["working_instance_id"] = new_body_instance_id()
        connection.execute("UPDATE operational_body_bindings SET working_instance_id=?,record_json=? WHERE record_kind='upload' AND record_id=?", (binding["binding"]["working_instance_id"], json.dumps(binding), upload.upload_id))
    page = client.get("/api/v1/documents/unprocessed").json()
    assert page["total_count"] == client.get("/api/v1/repository/summary").json()["attention_ingestion_count"] == 1
    assert page["items"][0]["reason_code"] == "recorded_javascript"
    assert page["items"][0]["retry_available"] is False
    manager.identity = lambda: "replacement-api"
    target = f"/api/v1/documents/unprocessed/{upload.upload_id}/replacement"
    payload = {"file": ("replacement.pdf", b"%PDF-1.4 replacement fixture", "application/pdf")}
    assert client.post(target, files=payload, headers={"Idempotency-Key": "replacement:api", "X-CSRF-Token": "bad"}).status_code == 403
    response = client.post(target, files=payload, headers={"Idempotency-Key": "replacement:api"})
    assert response.status_code == 202
    attempt = response.json()
    replay = client.post(target, files=payload, headers={"Idempotency-Key": "replacement:api"})
    assert replay.status_code == 202 and replay.json() == attempt
    changed = {"file": ("replacement.pdf", b"%PDF-1.4 different replacement bytes", "application/pdf")}
    assert client.post(target, files=changed, headers={"Idempotency-Key": "replacement:api"}).status_code == 409
    assert client.post(target.removesuffix("/replacement") + "/retry", headers={"Idempotency-Key": "replacement:api"}).status_code == 409
    assert attempt["upload"]["recovery_action"] == "replacement"
    assert client.post(target, files=payload, headers={"Idempotency-Key": "replacement:double-click"}).status_code == 409
    assert client.get("/api/v1/documents/unprocessed").json()["items"][0]["action_pending"]
    assert runtime.database.get_operational_body_binding("upload", attempt["upload"]["upload_id"]).binding.working_instance_id == current_instance
    assert runtime.database.get_upload(upload.upload_id).model_dump_json() == original
    assert runtime.database.get_job(job.job_id) == job
    # Same filename and retained records in another topic do not authorize recovery.
    with runtime.database.connect() as connection:
        binding["binding"]["body_id"] = new_body_id()
        connection.execute("UPDATE operational_body_bindings SET body_id=?,record_json=? WHERE record_kind='upload' AND record_id=?", (binding["binding"]["body_id"], json.dumps(binding), upload.upload_id))
    assert client.post(target, files=payload, headers={"Idempotency-Key": "replacement:other-topic"}).status_code == 404
    assert client.get("/api/v1/documents/unprocessed").json()["total_count"] == 0


def test_upload_api_freezes_explicit_marker_and_exposes_original_default(tmp_path: Path) -> None:
    client = _client(tmp_path, run_workers=False)
    policy = tmp_path / "policy.json"
    policy.write_text("{}")
    client.app.state.upload_manager.marker_policy = policy
    assert client.get("/api/v1/ingestion-settings").json()["default_extractor"] == "original"
    response = client.post(
        "/api/v1/uploads",
        files={"file": ("selected.pdf", b"%PDF-1.4 fixture", "application/pdf")},
        data={"extractor": "marker"},
        headers={"Idempotency-Key": "selected-marker"},
    )
    assert response.status_code == 202, response.text
    payload = response.json()
    assert payload["upload"]["preparation"]["extractor"] == "marker"
    cancelled = client.post("/api/v1/jobs/" + payload["job"]["job_id"] + "/cancel")
    assert cancelled.status_code == 202 and cancelled.json()["error_code"] == "cancelled"
    invalid = client.post(
        "/api/v1/uploads",
        files={"file": ("wrong.pdf", b"%PDF-1.4 fixture", "application/pdf")},
        data={"extractor": "other"},
        headers={"Idempotency-Key": "invalid-marker"},
    )
    assert invalid.status_code==422


@pytest.mark.parametrize("action", ["retry", "replacement"])
def test_recovery_preserves_marker_policy_even_if_default_or_file_changes(
    tmp_path: Path, action: str
) -> None:
    client = _client(tmp_path, run_workers=False)
    manager = client.app.state.upload_manager
    runtime = client.app.state.runtime
    policy = tmp_path / "policy.json"
    policy.write_text("{}")
    manager.marker_policy = policy
    with runtime.body_operation():
        initial = manager.admit_stream(
            "retry.pdf",
            __import__("io").BytesIO(b"%PDF-1.4 retained fixture"),
            idempotency_key="failed-marker",
            extractor="marker",
        )
        failed = initial.job.model_copy(
            update={
                "state": JobState.terminal_failure,
                "error_code": "reconstruction_environment_unavailable",
            }
        )
        runtime.database.replace_job(
            failed, expected_state=JobState.queued, event_type="terminal_failure"
        )
    manager.default_extractor = "original"
    manager.identity = lambda: "recovery-policy"
    policy.unlink()
    kwargs = (
        {"files": {"file": ("replacement.pdf", b"%PDF-1.4 replacement", "application/pdf")}}
        if action == "replacement"
        else {}
    )
    response = client.post(
        f"/api/v1/documents/unprocessed/{initial.upload.upload_id}/{action}",
        headers={"Idempotency-Key": "recover-marker"},
        **kwargs,
    )
    assert response.status_code == 202, response.text
    assert response.json()["upload"]["preparation"] == initial.upload.preparation.model_dump(
        mode="json"
    )


def test_a_question_needs_a_selected_topic_and_can_use_the_loaded_working_copy(tmp_path):
    client = _client(tmp_path, with_corpus=True, run_workers=False, project_selection_enabled=True)
    runtime = client.app.state.runtime
    pointer = runtime.knowledge_bodies.read_active_pointer()
    assert pointer is not None
    session = client.post("/api/v1/chat/sessions").json()
    endpoint = f"/api/v1/chat/sessions/{session['session_id']}/messages"

    def submit(key, **selection):
        return client.post(
            endpoint, headers={"Idempotency-Key": key},
            json={"question": "What does the test document show?", **selection},
        )

    missing = submit("missing")
    assert missing.status_code == 422
    assert missing.json()["code"] == "topic_selection_required"
    assert submit("empty", project_ids=[]).status_code == 422
    stale = submit("stale", working_topic_id=new_body_id())
    assert stale.status_code == 409
    assert stale.json()["code"] == "active_topic_changed"
    unsaved = submit("unsaved", working_topic_id=pointer.body_id)
    assert unsaved.status_code == 422
    assert unsaved.json()["code"] == "saved_project_version_unavailable"
    assert not runtime.database.list_jobs()

    saved = client.post("/api/v1/knowledge-bodies/save", json={
        "command": {
            "idempotency_key": "save-working-topic",
            "expected_pointer_digest": pointer.pointer_digest,
            "expected_body_id": pointer.body_id,
            "expected_working_instance_id": pointer.working_instance_id,
        },
        "display_name": "The loaded topic",
    })
    assert saved.status_code == 200
    mixed = submit("mixed", working_topic_id=pointer.body_id, project_ids=[pointer.body_id])
    assert mixed.status_code == 422
    assert mixed.json()["code"] == "working_topic_requires_regular_chat"
    working = submit("working", working_topic_id=pointer.body_id)
    assert working.status_code == 202, working.json()
    assert not working.json().get("project_scope")
    assert submit("working", working_topic_id=pointer.body_id).json()["message_id"] == working.json()["message_id"]
    # A pre-upgrade message has no source sidecar. Its original operational
    # binding still controls which legacy working selection can replay it.
    with runtime.database.connect() as connection:
        connection.execute("DELETE FROM chat_source_bindings WHERE message_id=?",
                           (working.json()["message_id"],))
    assert submit("working", working_topic_id=new_body_id()).status_code == 409
    assert submit("working", working_topic_id=pointer.body_id, project_ids=[pointer.body_id]).status_code == 422
    assert submit("working", working_topic_id=pointer.body_id).json()["message_id"] == working.json()["message_id"]


def test_saved_project_scope_is_inherited_changed_and_replayed(tmp_path, monkeypatch):
    from super_rag.ragi.knowledge_body import (
        KnowledgeBodyLineage,
        make_knowledge_body_manifest,
        new_body_version_id,
    )

    client = _client(tmp_path, with_corpus=True, run_workers=False, project_selection_enabled=True)
    runtime = client.app.state.runtime
    monkeypatch.setattr(
        runtime.services, "answer_question",
        lambda *args, **kwargs: pytest.fail("scoped job searched the active project"),
    )
    database = runtime.database
    bodies = runtime.knowledge_bodies
    pointer = bodies.active_pointer_path.read_bytes()
    closure = build_active_body_closure(runtime.store.root)
    snapshot = runtime.store.active_snapshot()
    assert snapshot is not None
    a, b = new_body_id(), new_body_id()

    def save(project, title, time_stamp, parent=None):
        version = new_body_version_id()
        manifest = make_knowledge_body_manifest(
            body_id=project, version_id=version, source_working_instance_id=new_body_instance_id(),
            display_name=title, created_at=time_stamp,
            lineage=KnowledgeBodyLineage(parent_version_id=parent), closure=closure,
            corpus_generation_id=snapshot.generation.generation_id,
            wiki_generation_id=None, question_graph_generation_id=None,
            document_count=len(snapshot.documents),
        )
        database.project_knowledge_body_package(
            package_path=bodies.package_root / project.replace(":", "_") / version.replace(":", "_"),
            manifest=manifest, projected_at=time_stamp,
        )
        return manifest

    a1 = save(a, "Energy", "2026-08-01T12:00:00Z")
    b1 = save(b, "Policy", "2026-08-01T12:00:00Z")
    session = client.post("/api/v1/chat/sessions").json()
    endpoint = f"/api/v1/chat/sessions/{session['session_id']}"
    assert "selected_project_ids" not in session

    def submit(key, **selection):
        return client.post(
            endpoint + "/messages", headers={"Idempotency-Key": key},
            json={"question": f"A fixture question {key}", **selection},
        )

    def admitted(response):
        assert response.status_code == 202, response.json()
        return response.json()

    def versions(message):
        return [(p["project_id"], p["version_id"]) for p in message["project_scope"]["projects"]]

    def close_question():
        finished = runtime.process_one(JobKind.chat)
        assert finished is not None and finished.chat_outcome == TerminalOutcomeKind.insufficient_evidence
        assert all(
            status.outcome.value == "unavailable"
            for status in database.get_message(finished.message_id).project_searches
        )

    first = admitted(submit("first", project_ids=[a, b, a]))
    assert versions(first) == [(a, a1.version_id), (b, b1.version_id)]
    assert first["project_scope"]["projects"][0]["manifest_digest"] == a1.digest
    assert client.get(endpoint).json()["selected_project_ids"] == [a, b]
    assert submit("competing", project_ids=[b]).status_code == 409
    close_question()

    a2 = save(a, "Energy", "2026-08-02T12:00:00Z", parent=a1.version_id)
    assert versions(admitted(submit("first", project_ids=[b, a]))) == versions(first)
    assert submit("first", project_ids=[b]).status_code == 409
    assert submit("bad", project_ids=[new_body_id()]).status_code == 422
    assert submit("empty", project_ids=[]).status_code == 422
    assert client.get(endpoint).json()["selected_project_ids"] == [a, b]

    inherited = admitted(submit("followup"))
    assert versions(inherited) == [(a, a2.version_id), (b, b1.version_id)]
    assert inherited["project_scope"]["explicit_selection"] is False
    close_question()
    narrowed = admitted(submit("narrow", project_ids=[b]))
    assert versions(narrowed) == [(b, b1.version_id)]
    close_question()
    assert versions(admitted(submit("followup"))) == versions(inherited)
    assert versions(admitted(submit("next"))) == versions(narrowed)
    reopened = RagiDatabase(runtime.application_root).get_session(session["session_id"])
    assert reopened.selected_project_ids == (b,)
    persisted = client.get(f"/api/v1/chat/messages/{first['message_id']}").json()
    assert persisted["project_scope"] == first["project_scope"]
    assert bodies.active_pointer_path.read_bytes() == pointer

    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from super_rag.ragi.database import StateConflictError

    def compete(keys, selections):
        session = runtime.create_session()
        ready = Barrier(2)

        def submit_simultaneously(key, ids):
            ready.wait(timeout=10)
            try:
                return runtime.submit_question(
                    session.session_id, "A concurrent fixture question",
                    idempotency_key=key, project_ids=ids, project_selection_enabled=True,
                )
            except StateConflictError:
                return None

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(submit_simultaneously, key, ids)
                       for key, ids in zip(keys, selections, strict=True)]
            results = [task.result(timeout=15) for task in futures]
        persisted_session = database.get_session(session.session_id)
        assert len(persisted_session.messages) == 1
        saved = persisted_session.messages[0]
        assert saved.project_scope is not None
        assert persisted_session.selected_project_ids == tuple(
            project.project_id for project in saved.project_scope.projects
        )
        return results, saved

    replays, saved = compete(("same-key", "same-key"), ((a, b), (b, a)))
    assert replays == [saved, saved]
    contenders, saved = compete(("key-a", "key-b"), ((a,), (b,)))
    assert [candidate for candidate in contenders if candidate is not None] == [saved]


def test_saved_project_scope_is_unavailable_when_disabled(tmp_path):
    client = _client(tmp_path, run_workers=False)
    session = client.post("/api/v1/chat/sessions").json()
    endpoint = f"/api/v1/chat/sessions/{session['session_id']}"
    response = client.post(
        endpoint + "/messages", headers={"Idempotency-Key": "disabled"},
        json={"question": "A fixture question", "project_ids": [new_body_id()]},
    )
    assert response.status_code == 422
    assert response.json()["code"] == "saved_project_questions_unavailable"
    assert client.get(endpoint).json()["messages"] == []
    assert "selected_project_ids" not in client.get(endpoint).json()


def test_prepare_saved_search_builds_only_the_latest_missing_index(tmp_path: Path) -> None:
    from super_rag.ragi.contracts import SavedProjectVersion
    from super_rag.ragi.saved_project_search import _saved_index_path

    client = _client(tmp_path, with_corpus=True, run_workers=False, project_selection_enabled=True)
    runtime = client.app.state.runtime
    bodies = runtime.knowledge_bodies

    def save(key: str, title: str | None) -> SavedProjectVersion:
        pointer = bodies.read_active_pointer()
        assert pointer is not None
        response = client.post("/api/v1/knowledge-bodies/save", json={
            "command": {
                "idempotency_key": key,
                "expected_pointer_digest": pointer.pointer_digest,
                "expected_body_id": pointer.body_id,
                "expected_working_instance_id": pointer.working_instance_id,
            },
            "display_name": title,
        })
        assert response.status_code == 200, response.json()
        version = response.json()["saved_version"]
        return SavedProjectVersion(
            project_id=version["body_id"], title=version["display_name"],
            version_id=version["version_id"], manifest_digest=version["manifest_digest"],
            corpus_generation_id=version["corpus_generation_id"],
        )

    first = save("prepare-search:first", "Saved Agriculture")
    latest = save("prepare-search:latest", None)
    first_index = _saved_index_path(bodies, first, runtime.saved_search_profile)
    latest_index = _saved_index_path(bodies, latest, runtime.saved_search_profile)
    assert (first_index / "manifest.json").is_file()
    assert (latest_index / "manifest.json").is_file()
    assert "saved_search_missing" not in client.get("/api/v1/topics").json()["cards"][0]

    shutil.rmtree(latest_index)
    pointer = bodies.active_pointer_path.read_bytes()
    card = client.get("/api/v1/topics").json()["cards"][0]
    assert card["selected_version_id"] == latest.version_id
    assert card["saved_search_missing"] is True
    path = f"/api/v1/topics/{latest.project_id}"
    stale = client.post(f"{path}/{first.version_id}/prepare-search")
    assert stale.status_code == 409
    assert not latest_index.exists()

    endpoint = f"{path}/{latest.version_id}/prepare-search"
    assert client.post(endpoint).status_code == 204
    assert (latest_index / "manifest.json").is_file()
    assert "saved_search_missing" not in client.get("/api/v1/topics").json()["cards"][0]
    # A missing member inside an existing index directory must also be repairable.
    index_file, = latest_index.glob("*.sqlite3")
    index_file.unlink()
    assert client.get("/api/v1/topics").json()["cards"][0]["saved_search_missing"] is True
    assert client.post(endpoint).status_code == 204
    assert "saved_search_missing" not in client.get("/api/v1/topics").json()["cards"][0]
    assert client.post(endpoint).status_code == 204
    assert bodies.active_pointer_path.read_bytes() == pointer
    assert (first_index / "manifest.json").is_file()


def test_saved_project_search_keeps_scope_and_exact_sources(tmp_path, monkeypatch, capsys):
    import json
    import sqlite3
    from contextlib import ExitStack, contextmanager

    from super_rag.ragi.contracts import ChatProjectScope, SavedProjectVersion
    from super_rag.ragi.knowledge_body import (
        KnowledgeBodyLineage,
        make_knowledge_body_manifest,
        new_body_version_id,
    )
    from super_rag.ragi.saved_project_search import (
        SavedProjectSearch,
        _saved_index_path,
        _SavedProjectFollowUpProposer,
        prepare_saved_project_index,
    )
    from super_rag.retrieval.contracts import CoverageStatus, PlanHop, ReasoningPlan, text_digest
    from super_rag.retrieval.contracts.requirements import (
        AnswerRequirement,
        QuestionRequirementPlan,
        RequirementKind,
    )
    from super_rag.retrieval.sufficiency import (
        AnswerDisposition,
        CoverageReport,
        FollowUpProposal,
        RequirementCoverage,
        RequirementCoverageState,
        requirements_from_plan,
        validate_follow_up,
    )
    from super_rag.runtime.budget import BudgetLedger, RequestBudget
    from super_rag.runtime.executor import (
        CancellationToken,
        DeterministicRequestRunner,
        RunnerRequest,
    )
    from tests.unit import test_super_rag_document_library as fixtures

    client = _client(tmp_path, with_corpus=True, run_workers=False, project_selection_enabled=True)
    runtime = client.app.state.runtime
    def save_active(key, title):
        active = runtime.knowledge_bodies.read_active_pointer()
        assert active is not None
        response = client.post("/api/v1/knowledge-bodies/save", json={
            "command": {
                "idempotency_key": key, "expected_pointer_digest": active.pointer_digest,
                "expected_body_id": active.body_id,
                "expected_working_instance_id": active.working_instance_id,
            },
            "display_name": title,
        })
        assert response.status_code == 200, response.json()
        version = response.json()["saved_version"]
        project = SavedProjectVersion(
            project_id=version["body_id"], title=version["display_name"],
            version_id=version["version_id"], manifest_digest=version["manifest_digest"],
            corpus_generation_id=version["corpus_generation_id"],
        )
        index = _saved_index_path(runtime.knowledge_bodies, project, runtime.saved_search_profile)
        assert (index / "manifest.json").is_file()
        return project, index

    _, first_index = save_active("first-active-save", "Existing working project")
    latest_project, latest_index = save_active("second-active-save", None)
    assert latest_index != first_index
    assert first_index.is_dir() and latest_index.is_dir()
    # The recovery command chooses the latest version even if both indexes are absent.
    shutil.rmtree(first_index)
    shutil.rmtree(latest_index)
    from super_rag.ragi.cli import main

    wrong_root = tmp_path / "wrong-library"
    with pytest.raises(SystemExit, match="No existing RAGI library database"):
        main(["prepare-project-search", "--root", str(wrong_root)])
    assert not wrong_root.exists()
    assert main(["prepare-project-search", "--root", str(runtime.application_root)]) == 0
    assert not first_index.exists()
    assert (latest_index / "manifest.json").is_file()
    assert latest_project.corpus_generation_id is not None
    pointer = runtime.knowledge_bodies.active_pointer_path.read_bytes()
    original_fixture = fixtures.GOLDEN
    fixture_body = json.loads((original_fixture / "document-ir.json").read_bytes())
    marker_fixture = tmp_path / "project-reconstruction"
    marker_fixture.mkdir()
    shutil.copyfile(original_fixture / "reconstruction.json", marker_fixture / "reconstruction.json")
    monkeypatch.setattr(fixtures, "GOLDEN", marker_fixture)
    monkeypatch.setattr(
        runtime.services, "answer_question",
        lambda *args, **kwargs: pytest.fail("the active project was searched"),
    )

    def build_saved_project(name, sources, *, delta=False):
        project = new_body_id()
        body = DocumentLibraryStore(tmp_path / f"{name}-source")
        application = DocumentLibraryApplication(body, reconstructor=_FixtureReconstructor(run_scoped=True))
        application.initialize()
        for tag, claim in sources:
            payload = json.loads(json.dumps(fixture_body))
            for element in payload["elements"]:
                if element["element_type"] == "paragraph":
                    element["text"] = claim
            (marker_fixture / "document-ir.json").write_text(json.dumps(payload))
            source = body.inbox / f"{tag}.pdf"
            source.write_bytes(SOURCE.read_bytes() + f"\n% {tag}\n".encode())
            assert application.process_document(source, run_id=f"inbox:{name}-{tag}").ingested_count == 1
        snapshot = body.active_snapshot()
        assert snapshot is not None
        closure = build_active_body_closure(body.root)

        def publish(parent=None):
            manifest = make_knowledge_body_manifest(
                body_id=project, version_id=new_body_version_id(),
                source_working_instance_id=new_body_instance_id(),
                display_name=name, created_at=f"2026-08-0{2 if parent else 1}T12:00:00Z",
                lineage=KnowledgeBodyLineage(parent_version_id=parent), closure=closure,
                corpus_generation_id=snapshot.generation.generation_id,
                wiki_generation_id=None, question_graph_generation_id=None,
                document_count=len(snapshot.documents),
            )
            package = runtime.knowledge_bodies.publish_package(source_body_root=body.root, manifest=manifest)
            runtime.database.project_knowledge_body_package(
                package_path=package, manifest=manifest, projected_at=manifest.created_at,
            )
            return manifest, package

        base, base_path = publish()
        latest, latest_path = (base, base_path)
        if delta:
            latest, latest_path = publish(base.version_id)
            assert not tuple(p for p in (latest_path / "body").rglob("*") if p.is_file())
        index = prepare_saved_project_index(
            runtime.knowledge_bodies,
            SavedProjectVersion(
                project_id=project, version_id=latest.version_id, manifest_digest=latest.digest,
                title=name, corpus_generation_id=snapshot.generation.generation_id,
            ),
            runtime.saved_search_profile,
        )
        return latest, base_path, latest_path, index, snapshot

    a_source = ("energy", "Heat pumps reduce household emissions when electricity is low carbon.")
    b_source = ("policy", "Heat pumps have lower installation costs when public grants cover upfront payments.")
    c_source = ("unselected", "Heat pumps use the private unselected keyword violet-orchid.")
    a, a_base, a_delta, a_index, a_snapshot = build_saved_project("Energy", (a_source,), delta=True)
    b, b_path, _, b_index, b_snapshot = build_saved_project("Policy", (a_source, b_source))
    c, c_path, _, c_index, _ = build_saved_project("Unselected", (c_source,))
    held_latest_index = tmp_path / "held-latest-index"
    latest_index.rename(held_latest_index)
    shutil.copytree(b_index.parent, latest_index)
    capsys.readouterr()
    assert main(["prepare-project-search", "--root", str(runtime.application_root)]) == 1
    reported = json.loads(capsys.readouterr().out)
    assert set(reported["failed"]) == {latest_project.version_id}
    assert latest_project.version_id not in reported["ready"]
    assert (latest_index / b_index.name).read_bytes() == b_index.read_bytes()
    shutil.rmtree(latest_index)
    held_latest_index.rename(latest_index)
    packages = (a_base, a_delta, b_path, c_path, a_index.parent, b_index.parent, c_index.parent)

    def content_hashes():
        return {(path, file.relative_to(path)): hashlib.sha256(file.read_bytes()).digest()
                for path in packages for file in path.rglob("*") if file.is_file()}

    packages = (*packages, runtime.store.root)
    before = content_hashes()

    opened = []
    open_project = SavedProjectSearch._open

    def observed_open(search, project):
        opened.append(project.project_id)
        assert project.project_id != c.body_id
        return open_project(search, project)

    monkeypatch.setattr(SavedProjectSearch, "_open", observed_open)
    session = client.post("/api/v1/chat/sessions").json()
    endpoint = f"/api/v1/chat/sessions/{session['session_id']}/messages"

    def run_question(key, ids, question="What are the benefits of heat pumps?"):
        submitted = client.post(endpoint, headers={"Idempotency-Key": key},
                                json={"question": question, "project_ids": ids})
        assert submitted.status_code == 202, submitted.json()
        runtime.process_one(JobKind.chat)
        return client.get(f"/api/v1/chat/messages/{submitted.json()['message_id']}").json()

    runtime.database.online_backup(tmp_path / "before-project-questions.sqlite3")
    result = run_question("first", [a.body_id, b.body_id])
    assert result["job"]["chat_outcome"] == "completed", result
    assert opened == [a.body_id, b.body_id]
    assert "violet-orchid" not in result["answer_text"]
    citations = result["citations"]
    assert {item["document_name"] for item in citations} == {"energy.pdf", "policy.pdf"}
    assert {item["saved_project"]["version_id"] for item in citations} == {a.version_id, b.version_id}
    assert len({item["evidence_id"] for item in citations}) == len(citations)
    snapshots = {a.version_id: a_snapshot, b.version_id: b_snapshot}
    for citation in citations:
        snapshot = snapshots[citation["saved_project"]["version_id"]]
        original = next(leaf for leaf in snapshot.leaves if leaf.leaf_id == citation["source_leaf_id"])
        assert citation["document_id"] == original.document_id
        assert citation["content_digest"] == original.content_digest
        assert citation["excerpt"] == original.text[:4000]
        assert citation["page_index"] == original.page_index
        assert citation["current"]
    assert {s["project_id"] for s in result["project_searches"] if s["cited_evidence_count"]} == {
        a.body_id, b.body_id
    }
    narrowed = run_question("narrow", [b.body_id])
    assert all(item["saved_project"]["project_id"] == b.body_id for item in narrowed["citations"])
    assert narrowed["citations"]
    assert opened == [a.body_id, b.body_id, b.body_id]
    reopened = RagiDatabase(runtime.application_root).get_message(result["message_id"])
    assert [citation.model_dump(mode="json") for citation in reopened.citations] == citations
    assert content_hashes() == before
    assert runtime.knowledge_bodies.active_pointer_path.read_bytes() == pointer

    projects = tuple(SavedProjectVersion(
        project_id=manifest.body_id, version_id=manifest.version_id, title=manifest.display_name,
        corpus_generation_id=manifest.corpus_generation_id, manifest_digest=manifest.digest,
    ) for manifest in (a, b))
    question = "What does Policy say about grants for heat pump upfront payments?"
    with ExitStack() as resources:
        search = SavedProjectSearch(
            runtime.knowledge_bodies, ChatProjectScope(projects=projects, explicit_selection=True),
            profile=runtime.saved_search_profile, top_k=1, budget=RequestBudget(max_retrieval_rounds=4),
            cancellation=CancellationToken(), resources=resources,
        )
        first = search.retrieve(question, generation=search.generation)
        assert first.diagnostics["attempted_project_ids"] == [a.body_id, b.body_id]
        assert len(first.source_leaves) == 1 and search.citations[first.source_leaves[0].evidence_id].saved_project == projects[0]
        plan = ReasoningPlan(
            request_id="fixture-refinement", generation=search.generation,
            hops=[PlanHop(hop_id="grant-cost", question=question, search_queries=[question])],
            rationale="Find a source for the grant requirement.", required_answer_shape="A cited finding.",
        )
        requirements = requirements_from_plan(plan)
        coverage = CoverageReport(
            request_id=plan.request_id, generation_id=search.generation.generation_id,
            requirements=(RequirementCoverage(requirement_id=requirements[0].requirement_id,
                                              state=RequirementCoverageState.weak),),
            overall=CoverageStatus.partial,
        )
        proposer = _SavedProjectFollowUpProposer(search)
        proposal = proposer.propose(plan=plan, coverage=coverage, round_number=1)
        assert proposal is not None and proposal.query != question
        assert proposal.requirement_ids == (requirements[0].requirement_id,)
        validate_follow_up(
            proposal=proposal, requirements=requirements, current_round=1, max_rounds=3,
            prior_query_digests=frozenset({text_digest(question.casefold())}),
            authenticated_document_ids=frozenset(source.document_id for source in first.source_leaves),
        )
        corrective = DeterministicRequestRunner._retrieve_one(
            search, RunnerRequest(request_id=plan.request_id, generation=search.generation, user_query=question),
            proposal.query, frozenset(), frozenset(), True,
        )
        assert corrective.diagnostics["attempted_project_ids"] == [b.body_id]
        assert corrective.source_leaves
        assert all(search.citations[leaf.evidence_id].saved_project == projects[1]
                   for leaf in corrective.source_leaves)
        assert not {leaf.evidence_id for leaf in first.source_leaves} & {
            leaf.evidence_id for leaf in corrective.source_leaves
        }
        assert [status.search_count for status in search.statuses(set(), set())] == [1, 2]
        assert proposer.propose(plan=plan, coverage=coverage, round_number=2) is None
        fallback_query = search.prepare_refinement("What has Energy found about heat pumps?")
        assert fallback_query is not None
        fallback = search.retrieve_corrective(fallback_query, generation=search.generation)
        assert fallback.diagnostics["attempted_project_ids"] == [a.body_id, b.body_id]
        assert not fallback.source_leaves
        shared_query = search.prepare_refinement("What do Energy and Policy cover?")
        assert shared_query is not None
        shared = search.retrieve_corrective(shared_query, generation=search.generation)
        assert shared.diagnostics["attempted_project_ids"] == [a.body_id, b.body_id]
        search.finish()

    # One planned follow-up round can fan out into multiple queries. The provider
    # must let the ordinary runner charge the whole wave as a single round.
    budget = RequestBudget(max_retrieval_rounds=2)
    with ExitStack() as resources:
        search = SavedProjectSearch(
            runtime.knowledge_bodies, ChatProjectScope(projects=projects, explicit_selection=True),
            profile=runtime.saved_search_profile, top_k=1, budget=budget,
            cancellation=CancellationToken(), resources=resources,
        )
        records, documents = search.discover_structure(question)
        assert sorted(documents.values()) == ["energy.pdf", "energy.pdf", "policy.pdf"]
        assert all(record.document_id in documents for record in records)
        requirement = AnswerRequirement(
            requirement_id="fixture-requirement", kind=RequirementKind.requested_item,
            query_anchor="grants", requested_value="reduce upfront payments", slot=1,
        )
        search.configure_plan(QuestionRequirementPlan(
            plan_id="fixture-compiled-plan", query_digest=text_digest(question),
            answer_shape="A cited finding.", requirements=[requirement],
            planner_version="fixture", proposal_version="fixture",
        ), lambda _update: None)
        request = RunnerRequest(
            request_id="fixture-wave", generation=search.generation, user_query=question,
            budget=budget,
        )
        search.retrieve(question, generation=search.generation)
        wave, _ = DeterministicRequestRunner(providers=(search,))._retrieve_wave(
            request, BudgetLedger(budget),
            proposals=tuple(
                FollowUpProposal(
                    proposal_id=f"fixture-query:{offset}", query=query, requirement_ids=(requirement.requirement_id,),
                )
                for offset, query in enumerate((
                    "low carbon electricity reduces household emissions",
                    "installation costs public grants heat pumps",
                    "heat pumps reduce direct emissions",
                ))
            ),
        )
        assert len(wave) == 3
        assert [status.search_count for status in search.statuses(set(), set())] == [4, 4]
        search.finish()
    assert content_hashes() == before

    # Pause new scoped work by restarting against the same state, including later answers.
    paused = TestClient(create_app(
        runtime.application_root, run_workers=False, project_selection_enabled=False,
    ))
    browser_session = paused.get("/api/v1/browser-session")
    paused.headers.update({
        "Origin": "http://testserver",
        "X-CSRF-Token": browser_session.json()["csrf_token"],
    })
    paused_topics = paused.get("/api/v1/topics")
    assert paused_topics.status_code == 200
    assert not paused_topics.json().get("project_selection_enabled")
    paused_message = paused.get(f"/api/v1/chat/messages/{result['message_id']}").json()
    assert paused_message["citations"] == citations
    assert paused_message["project_scope"] == result["project_scope"]
    assert paused_message["answer_text"] == result["answer_text"]
    blocked = paused.post(endpoint, headers={"Idempotency-Key": "paused"},
                          json={"question": "What are the benefits of heat pumps?"})
    assert blocked.status_code == 422 and blocked.json()["code"] == "saved_project_questions_unavailable"
    ordinary = paused.post("/api/v1/chat/sessions").json()
    ordinary_question = paused.post(
        f"/api/v1/chat/sessions/{ordinary['session_id']}/messages",
        headers={"Idempotency-Key": "ordinary-while-paused"},
        json={"question": "What is in the active project?"},
    )
    assert ordinary_question.status_code == 202
    assert ordinary_question.json().get("project_scope") is None
    paused.app.state.runtime.cancel_chat_job(ordinary_question.json()["job"]["job_id"])

    extra_projects = [
        build_saved_project(f"Fixture {number}", ((f"heat-{number}", claim),))[0]
        for number, claim in enumerate((
            "Heat pumps can provide both heating and cooling in the same home.",
            "Heat pumps use less delivered energy than resistance heaters.",
            "Heat pumps reduce outdoor pollution where they replace coal boilers.",
            "Heat pumps avoid direct indoor emissions from burning natural gas.",
            "Heat pumps may lower household bills where electricity tariffs are favourable.",
            "Heat pumps supply space heating alongside other low-carbon measures.",
            "Heat pumps can improve thermal comfort in efficiently insulated homes.",
        ), 1)
    ]
    nine_ids = [a.body_id, b.body_id, *(project.body_id for project in extra_projects)]
    opened.clear()
    wide = run_question("nine", nine_ids)
    assert opened == nine_ids
    assert [status["project_id"] for status in wide["project_searches"]] == nine_ids
    assert all(1 <= status["search_count"] <= runtime.saved_search_budget.max_retrieval_rounds
               for status in wide["project_searches"])
    assert wide["job"]["chat_outcome"] == "completed", wide
    assert wide["citations"] and "violet-orchid" not in wide["answer_text"]
    assert {item["saved_project"]["project_id"] for item in wide["citations"]} <= set(nine_ids)
    assert content_hashes() == before

    # Stub only model responses. Keep the real saved-topic search, semantic
    # draft review, canonical evidence admission, API and chat transaction.
    from dataclasses import replace

    from super_rag.ragi.reviewed_claims import saved_citation_digest
    from super_rag.retrieval.semantic_answer_slice import (
        CheckpointRecoveryFailureCategory,
        CheckpointRecoveryStage,
        SemanticAnswerSlice,
        SemanticAnswerSliceEvidence,
    )
    from tests.unit.test_super_rag_semantic_answer_slice import _runtime as stub_semantic_runtime

    reviewed_session = client.post("/api/v1/chat/sessions").json()["session_id"]
    reviewed_endpoint = f"/api/v1/chat/sessions/{reviewed_session}/messages"
    original_session_json = runtime.database.get_session(session["session_id"]).model_dump_json()

    def reviewed_run(runner, request, *, disposition):
        provider, = runner.providers
        first_observation = provider.retrieve(request.user_query, generation=request.generation)
        leaves = {
            provider.citations[leaf.evidence_id].document_name: leaf
            for leaf in first_observation.source_leaves
        }
        energy, policy = (leaves[name] for name in ("energy.pdf", "policy.pdf"))
        sources = tuple(
            SemanticAnswerSliceEvidence(
                evidence_alias=f"E{index}",
                source_text=first_observation.returned_text_by_evidence_id[leaf.evidence_id],
                citation_label=leaf.citation_label,
                source_digest=leaf.content_digest,
            )
            for index, leaf in enumerate((energy, policy), 1)
        )

        claims = [
            dict(claim_alias="C1", text=a_source[1], exact_quote=a_source[1], evidence_aliases=["E1"]),
            dict(claim_alias="C2", text=b_source[1], exact_quote=b_source[1], evidence_aliases=["E2"]),
            dict(claim_alias="C3", text="Both sources discuss heat pumps.", exact_quote="Heat pumps",
                 evidence_aliases=["E1", "E2"]),
            dict(claim_alias="C4", text="The energy source discusses household emissions.",
                 exact_quote=a_source[1], evidence_aliases=["E1"]),
        ]
        for claim in claims:
            claim["requirement_aliases"] = ["R1"]
        rejected = dict(units=[dict(text="Heat pumps eliminate all emissions.",
                                   claim_aliases=["C4"], requirement_aliases=["R1"], unit_kind="direct_answer")])
        final = dict(units=[dict(text=f"{a_source[1]} {b_source[1]} Both sources discuss heat pumps.",
                                claim_aliases=["C1", "C2", "C3"], requirement_aliases=["R1"], unit_kind="direct_answer")])
        rejected_review = dict(
            accepted=False, unsupported_unit_indexes=[0], reasons=["The draft overgeneralizes."],
            unit_reviews=[dict(unit_index=0, decision="unsupported", reasons=["Source C4 is narrower."])],
        )
        accepted_review = dict(
            accepted=True, reasons=["The revised unit is supported."],
            # A positive review after rejection must bind all three claims of the revised unit.
            unit_reviews=[dict(unit_index=0, decision="supported", claim_aliases=["C1", "C2", "C3"],
                               reasons=["Both sources support the revision."])],
        )
        semantic_runtime = stub_semantic_runtime(*(json.dumps(payload) for payload in (
            {"claims": claims}, rejected, rejected_review, final, accepted_review,
            {"action": "accept", "reasons": ["The revised answer addresses the question."]},
        )))
        answer_slice = SemanticAnswerSlice(semantic_runtime)
        semantic_answer = answer_slice.answer(
            request_id=request.request_id, question=request.user_query, evidence=sources,
            maximum_draft_rounds=2,
            answer_disposition=(AnswerDisposition.qualified_answer if disposition == "partial"
                                else AnswerDisposition.answer),
        )
        assert semantic_runtime.completed_call_count == 6
        assert "eliminate all emissions" not in semantic_answer.answer_text
        if disposition == "partial":
            assert answer_slice.last_release_checkpoint is not None
            semantic_answer = answer_slice.partial_from_release_checkpoint(
                answer_slice.last_release_checkpoint,
                processing_note="A later completion step was unavailable.",
                failure_category=CheckpointRecoveryFailureCategory.provider_unavailable,
                failing_stage=CheckpointRecoveryStage.usefulness_review,
            )
        runner.semantic_answer_slice = answer_slice
        runner.follow_up_proposer = None
        outcome = runner.run_preserved_semantic_answer(
            replace(request, minimum_query_term_overlap=0.0, semantic_authoritative=True,
                    allow_qualified_unresolved_answers=True),
            semantic_answer=semantic_answer,
            semantic_evidence_id_by_alias={"E1": energy.evidence_id, "E2": policy.evidence_id},
        )
        expected = "partial_answer" if disposition == "partial" else "completed"
        assert outcome.terminal_outcome.kind.value == expected, outcome.terminal_outcome
        if disposition == "mismatched":
            cite = provider.citations[energy.evidence_id]
            provider.citations[energy.evidence_id] = cite.model_copy(update={"content_digest": "sha256:" + "a" * 64})
        if disposition == "wrong-project":
            cite = provider.citations[energy.evidence_id]
            policy_project = provider.citations[policy.evidence_id].saved_project
            provider.citations[energy.evidence_id] = cite.model_copy(update={"saved_project": policy_project})
        if disposition == "cancelled":
            running = runtime.database.get_job(current_job_id)
            runtime.database.record_cancellation_requested(
                running.job_id, occurred_at=running.updated_at,
            )
        return outcome

    def interrupt_reviewed_commit(message_id):
        connect = runtime.database.connect
        finalize_chat = runtime.database.finalize_chat

        @contextmanager
        def interrupt_commit():
            with connect() as connection:
                yield connection
                assert connection.execute(
                    "SELECT 1 FROM reviewed_answer_claims WHERE message_id=?", (message_id,),
                ).fetchone() is not None
                raise sqlite3.OperationalError("fixture interrupt before terminal commit")

        def interrupt_finalization(*args, **kwargs):
            with monkeypatch.context() as transaction:
                transaction.setattr(runtime.database, "connect", interrupt_commit)
                return finalize_chat(*args, **kwargs)

        with monkeypatch.context() as interruption:
            interruption.setattr(runtime.database, "finalize_chat", interrupt_finalization)
            return runtime.process_one(JobKind.chat)

    reviewed_message_ids = []
    for disposition in ("completed", "partial", "mismatched", "wrong-project", "cancelled", "retry"):
        payload = {"question": "What are the benefits of heat pumps?",
                   "project_ids": [a.body_id, b.body_id]}
        headers = {"Idempotency-Key": f"reviewed-{disposition}"}
        submitted = client.post(reviewed_endpoint, headers=headers, json=payload)
        assert submitted.status_code == 202, submitted.json()
        accepted = submitted.json()
        current_job_id = accepted["job"]["job_id"]
        current_message_id = accepted["message_id"]
        with monkeypatch.context() as fixture:
            fixture.setattr(DeterministicRequestRunner, "run",
                            lambda runner, request, mode=disposition: reviewed_run(runner, request, disposition=mode))
            if disposition == "retry":
                interrupted = interrupt_reviewed_commit(current_message_id)
                assert interrupted.state == JobState.retryable_failure
                assert runtime.database.get_message(current_message_id).answer_text is None
                assert runtime.database.get_reviewed_answer_claims(current_message_id) is None
                assert not runtime.database.has_job_event(current_job_id, "completed")
                assert client.post(f"/api/v1/jobs/{current_job_id}/retry").status_code == 202
            runtime.process_one(JobKind.chat)

        restarted_db = RagiDatabase(runtime.application_root)
        restarted_db.initialize()
        final = restarted_db.get_message(current_message_id)
        record = restarted_db.get_reviewed_answer_claims(current_message_id)
        expected_outcome = {"partial": "partial_answer", "cancelled": "cancelled"}.get(disposition, "completed")
        assert final.job.chat_outcome == expected_outcome, final
        if disposition == "partial":
            assert final.release_checkpoint_digest
            assert final.checkpoint_recovery_decision
            assert final.answer_shortfalls and final.processing_notes
        if disposition in {"mismatched", "wrong-project", "cancelled"}:
            assert record is None
            assert bool(final.answer_text) == (disposition != "cancelled")
            continue

        assert record is not None
        assert final.final_review_action is not None
        assert final.job.attempt_count == (2 if disposition == "retry" else 1)
        reviewed_message_ids.append(current_message_id)
        by_name = {citation.document_name: citation for citation in final.citations}
        energy_id = by_name["energy.pdf"].evidence_id
        policy_id = by_name["policy.pdf"].evidence_id
        assert {claim.claim_alias: claim.evidence_ids for claim in record.claims} == {
            "C1": (energy_id,), "C2": (policy_id,), "C3": (energy_id, policy_id),
        }
        assert record.citation_digests == {
            cite.evidence_id: saved_citation_digest(cite) for cite in final.citations
        }
        assert {cite.saved_project.version_id for cite in final.citations} == {a.version_id, b.version_id}
        for cite in final.citations:
            snapshot = snapshots[cite.saved_project.version_id]
            original = next(leaf for leaf in snapshot.leaves if leaf.leaf_id == cite.source_leaf_id)
            assert (cite.document_id, cite.page_index, cite.content_digest) == (
                original.document_id, original.page_index, original.content_digest,
            )
        replay = client.post(reviewed_endpoint, headers=headers, json=payload).json()
        assert replay["message_id"] == current_message_id and replay["reviewed_claims_available"]
        assert restarted_db.get_reviewed_answer_claims(current_message_id) == record
        assert "reviewed_claims_available" not in final.model_dump(mode="json")

    paged = client.get(reviewed_endpoint, params={"limit": 20}).json()["items"]
    assert {item["message_id"] for item in paged if item.get("reviewed_claims_available")} == set(reviewed_message_ids)
    reviewed_path = f"/api/v1/chat/messages/{reviewed_message_ids[0]}"
    assert client.get(reviewed_path).json()["reviewed_claims_available"]
    assert "reviewed_claims_available" not in paused.get(reviewed_path).json()
    assert "reviewed_claims_available" not in client.get(f"/api/v1/chat/messages/{result['message_id']}").json()
    assert runtime.database.get_reviewed_answer_claims(result["message_id"]) is None
    assert runtime.database.get_session(session["session_id"]).model_dump_json() == original_session_json
    assert content_hashes() == before

    graph_path = "/api/v1/wiki/selected-graph"
    focus_path = "/api/v1/wiki/selected-answers"
    scope_ids = [a.body_id, b.body_id]
    overview = client.get(graph_path, params={"project_ids": scope_ids})
    assert overview.status_code == 200, overview.json()
    overview = overview.json()
    assert [topic["project"]["project_id"] for topic in overview["topics"]] == scope_ids
    assert {topic["wiki_state"] for topic in overview["topics"]} == {"empty"}
    answer_nodes = {
        node["message_id"]: node["node_id"] for node in overview["graph"]["nodes"]
        if node["node_type"] == "answer"
    }
    assert set(answer_nodes) == set(reviewed_message_ids)
    topic_node_ids = {topic["node_id"] for topic in overview["topics"]}
    for answer_node in answer_nodes.values():
        assert {edge["target_id"] for edge in overview["graph"]["edges"]
                if edge["source_id"] == answer_node and edge["edge_type"] == "cites_topic"} == topic_node_ids
    one = client.get(graph_path, params={"project_ids": [a.body_id, c.body_id]}).json()
    assert not any(node["node_type"] == "answer" for node in one["graph"]["nodes"])
    assert client.get(f"{focus_path}/{result['message_id']}").status_code == 404

    # A corrupt stored row must not prevent healthy answers from appearing.
    damaged_id = reviewed_message_ids[-1]
    with restarted_db.connect() as connection:
        row = connection.execute(
            "SELECT record_json FROM chat_messages WHERE message_id=?", (damaged_id,),
        ).fetchone()
        assert row is not None
        connection.execute("UPDATE chat_messages SET record_json='{' WHERE message_id=?", (damaged_id,))
    try:
        unaffected = client.get(graph_path, params={"project_ids": scope_ids})
        assert unaffected.status_code == 200
        assert {n["message_id"] for n in unaffected.json()["graph"]["nodes"] if n["node_type"] == "answer"} == (
            set(reviewed_message_ids) - {damaged_id}
        )
        assert client.get(f"{focus_path}/{damaged_id}").status_code == 404
    finally:
        with restarted_db.connect() as connection:
            connection.execute(
                "UPDATE chat_messages SET record_json=? WHERE message_id=?",
                (row["record_json"], damaged_id),
            )

    reviewed_id = reviewed_message_ids[0]
    detail_response = client.get(f"{focus_path}/{reviewed_id}")
    assert detail_response.status_code == 200, detail_response.json()
    detail = detail_response.json()
    assert [project["version_id"] for project in detail["projects"]] == [a.version_id, b.version_id]
    assert detail["outcome"] == "completed"
    assert client.get(f"{focus_path}/{reviewed_message_ids[1]}").json()["outcome"] == "partial_answer"
    detail_sources = {source["evidence_id"]: source for source in detail["sources"]}
    for source in detail_sources.values():
        assert source["available"]
        snapshot = snapshots[source["project"]["version_id"]]
        original = next(leaf for leaf in snapshot.leaves if leaf.leaf_id == source["source_leaf_id"])
        assert (
            source["document_id"], source["page_index"], source["content_digest"], source["excerpt"],
        ) == (original.document_id, original.page_index, original.content_digest, original.text[:4_000])
    claim_ids = {
        node["claim_alias"]: node["node_id"] for node in detail["graph"]["nodes"]
        if node["node_type"] == "claim"
    }
    for claim in detail["claims"]:
        assert {edge["target_id"] for edge in detail["graph"]["edges"]
                if edge["edge_type"] == "supported_by"
                and edge["source_id"] == claim_ids[claim["claim_alias"]]} == {
            detail_sources[evidence_id]["node_id"] for evidence_id in claim["evidence_ids"]
        }
    assert len(next(claim for claim in detail["claims"] if claim["claim_alias"] == "C3")["evidence_ids"]) == 2
    assert content_hashes() == before
    rollback = TestClient(create_app(
        runtime.application_root, run_workers=False, project_selection_enabled=True,
        rollback_unified_chat=True,
    ))
    browser_session = rollback.get("/api/v1/browser-session")
    rollback.headers.update({"Origin": "http://testserver", "X-CSRF-Token": browser_session.json()["csrf_token"]})
    assert rollback.get("/api/v1/health").json()["chat_execution_rollback"]
    rollback_topics = rollback.get("/api/v1/topics").json()
    assert rollback_topics["selected_wiki_enabled"] and not rollback_topics.get("project_selection_enabled")
    assert rollback.get("/api/v1/wiki/graph").status_code == client.get("/api/v1/wiki/graph").status_code
    assert rollback.get(graph_path, params={"project_ids": scope_ids}).json() == overview
    assert rollback.get(f"{focus_path}/{reviewed_id}").json() == detail
    original_reviewed = rollback.get(f"/api/v1/chat/messages/{reviewed_id}").json()
    assert original_reviewed["reviewed_claims_available"]
    assert original_reviewed["citations"] == client.get(f"/api/v1/chat/messages/{reviewed_id}").json()["citations"]

    legacy_replay = rollback.post(
        reviewed_endpoint, headers={"Idempotency-Key": "reviewed-completed"},
        json={"question": "What are the benefits of heat pumps?", "project_ids": scope_ids},
    )
    assert legacy_replay.status_code == 202 and legacy_replay.json()["message_id"] == reviewed_id
    for saved_scope in ({}, {"project_ids": scope_ids}):
        refused = rollback.post(
            reviewed_endpoint, headers={"Idempotency-Key": "rollback-new-saved"},
            json={"question": "What are the benefits of heat pumps?", **saved_scope},
        )
        assert refused.status_code == 422 and refused.json()["code"] == "saved_project_questions_unavailable"
    regular_session = rollback.post("/api/v1/chat/sessions").json()["session_id"]
    regular_url = f"/api/v1/chat/sessions/{regular_session}/messages"
    denied = rollback.post(
        regular_url, headers={"Idempotency-Key": "rollback-thorough"},
        json={"question": "What does the fixture contain?", "effort": "thorough"},
    )
    assert denied.status_code == 422 and denied.json()["code"] == "thorough_unavailable_during_rollback"
    standard = rollback.post(
        regular_url, headers={"Idempotency-Key": "rollback-standard"},
        json={"question": "What does the fixture contain?"},
    )
    assert standard.status_code == 202 and standard.json().get("project_scope") is None
    new_id = standard.json()["message_id"]
    assert rollback.get(f"/api/v1/chat/messages/{new_id}/execution-policy").json() is None
    rollback.app.state.runtime.cancel_chat_job(standard.json()["job"]["job_id"])
    assert client.get(f"{focus_path}/{reviewed_id}").json() == detail
    assert client.get("/api/v1/topics").json()["project_selection_enabled"]

    # A missing selected index stays visible and never triggers a different project or a rebuild.
    absent_index = a_index
    absent_index.unlink()
    partial = run_question("missing", [a.body_id, b.body_id])
    assert partial["job"]["chat_outcome"] == "partial_answer"
    assert partial["project_searches"][0]["outcome"] == "unavailable"
    assert partial["citations"] and all(c["saved_project"]["project_id"] == b.body_id for c in partial["citations"])
    assert not absent_index.exists()
    # A newer saved version changes the overview but cannot replace a cited version.
    energy_root = tmp_path / "Energy-source"
    successor = make_knowledge_body_manifest(
        body_id=a.body_id, version_id=new_body_version_id(),
        source_working_instance_id=new_body_instance_id(), display_name=a.display_name,
        created_at="2026-08-03T12:00:00Z", lineage=KnowledgeBodyLineage(parent_version_id=a.version_id),
        closure=build_active_body_closure(energy_root), corpus_generation_id=a.corpus_generation_id,
        wiki_generation_id=None, question_graph_generation_id=None, document_count=a.document_count,
    )
    successor_package = runtime.knowledge_bodies.publish_package(source_body_root=energy_root, manifest=successor)
    runtime.database.project_knowledge_body_package(
        package_path=successor_package, manifest=successor, projected_at=successor.created_at,
    )
    newer = client.get(graph_path, params={"project_ids": scope_ids}).json()
    assert newer["topics"][0]["project"]["version_id"] == successor.version_id
    assert client.get(f"{focus_path}/{reviewed_id}").json() == detail

    a_base.rename(tmp_path / "archived-energy-base")
    missing_detail = client.get(f"{focus_path}/{reviewed_id}").json()
    assert missing_detail["claims"] == detail["claims"]
    energy_source = next(source for source in missing_detail["sources"] if source["project"]["project_id"] == a.body_id)
    policy_source = next(source for source in missing_detail["sources"] if source["project"]["project_id"] == b.body_id)
    assert energy_source["project"]["version_id"] == a.version_id
    assert energy_source["available"] is False and energy_source["excerpt"] is None
    assert energy_source["node_id"] == detail_sources[energy_source["evidence_id"]]["node_id"]
    assert policy_source == detail_sources[policy_source["evidence_id"]]
    assert {edge["target_id"] for edge in missing_detail["graph"]["edges"]
            if edge["edge_type"] == "supported_by"} == {policy_source["node_id"]}
    assert client.delete(f"/api/v1/chat/sessions/{reviewed_session}").status_code == 204
    for reviewed_message_id in reviewed_message_ids:
        assert client.get(f"{focus_path}/{reviewed_message_id}").status_code == 404
        with pytest.raises(KeyError):
            restarted_db.get_reviewed_answer_claims(reviewed_message_id)
    deleted = client.get(graph_path, params={"project_ids": scope_ids}).json()
    assert not any(node["node_type"] == "answer" for node in deleted["graph"]["nodes"])
    assert a_delta.is_dir()
    historical = client.get(f"/api/v1/chat/messages/{result['message_id']}").json()["citations"]
    assert all(
        citation["current"] == (citation["saved_project"]["project_id"] == b.body_id)
        for citation in historical
    )
    assert [{k: v for k, v in item.items() if k != "current"} for item in historical] == [
        {k: v for k, v in item.items() if k != "current"} for item in citations
    ]
    assert runtime.knowledge_bodies.active_pointer_path.read_bytes() == pointer


def test_topic_card_recovers_failed_preview_from_saved_wiki(tmp_path, monkeypatch):
    import json

    from super_rag.ragi import wiki_reader
    from super_rag.ragi.knowledge_body import (
        KnowledgeBodyLineage,
        make_knowledge_body_manifest,
        new_body_version_id,
    )
    from super_rag.ragi.topic_library import TopicPreviewState
    from super_rag.ragi.topic_preview import RingSvgGraphPreviewRenderer, TopicPreviewStore
    from super_rag.wiki.admission import WikiAdmissionBundle
    from super_rag.wiki.contracts import WikiAdmissionDecision, wiki_revision_id_for_payload
    from tests.unit.test_super_rag_ragi_wiki_reader import _reader

    fixture, reader = _reader(tmp_path / "wiki-source")
    wiki = reader.store
    predecessor = wiki.load_manifest(wiki.active_generation_id())
    original = wiki.load_revision(next(iter(predecessor.entry_revision_ids.values())))
    long_claim = "A synthetic claim with enough context to exceed the graph label limit. " * 12
    payload = original.model_dump(mode="json", exclude={"revision_id"})
    payload["claim_bindings"][0]["claim_text"] = long_claim
    payload["sealed_audit_relative_path"] = "sealed-audit/question-records/preview-test.json"
    revision = type(original).model_validate({
        **payload, "revision_id": wiki_revision_id_for_payload(payload),
    })
    original_audit = fixture.root / original.sealed_audit_relative_path
    revised_audit = fixture.root / revision.sealed_audit_relative_path
    audit = json.loads(original_audit.read_bytes())
    revised_audit.write_bytes(canonical_json_bytes({**audit, "revision_id": revision.revision_id}))
    build = wiki.build_generation(
        admissions=(WikiAdmissionBundle(
            decision=WikiAdmissionDecision(
                decision_id="decision:topic-preview-long-claim",
                reasons=["synthetic_reviewed_claim"],
                status="accepted",
                originating_request_id=revision.originating_request_id,
                revision_id=revision.revision_id,
                policy_version="test.v1",
                decided_at="2026-11-18T10:00:00Z",
            ),
            revision=revision,
        ),),
        expected_predecessor_generation_id=predecessor.generation_id,
        created_at="2026-11-18T10:00:01Z",
        policy_version="test.v1",
        actor="topic-preview-test",
    )
    wiki.activate(
        build=build,
        expected_predecessor_generation_id=predecessor.generation_id,
        actor="topic-preview-test",
        authority="wiki-publisher",
        activated_at="2026-11-18T10:00:02Z",
    )
    generation = build.manifest
    snapshot = fixture.active_snapshot()
    assert snapshot is not None
    root = tmp_path / "library"
    client = _client(tmp_path, run_workers=False)
    runtime = client.app.state.runtime
    manifest = make_knowledge_body_manifest(
        body_id=new_body_id(), version_id=new_body_version_id(),
        source_working_instance_id=new_body_instance_id(), display_name="Saved agriculture",
        created_at="2026-11-18T10:00:02Z", lineage=KnowledgeBodyLineage(),
        closure=build_active_body_closure(fixture.root),
        corpus_generation_id=snapshot.generation.generation_id,
        wiki_generation_id=generation.generation_id, question_graph_generation_id=None,
        document_count=1, wiki_entry_count=1,
    )
    package = runtime.knowledge_bodies.publish_package(source_body_root=fixture.root, manifest=manifest)
    runtime.database.project_knowledge_body_package(
        package_path=package, manifest=manifest, projected_at=manifest.created_at,
    )
    saved, = client.app.state.knowledge_body_lifecycle.list_saved()
    preview_cache = TopicPreviewStore(runtime.knowledge_bodies.saved_body_root / "presentation/topic-previews")
    preview_cache.write(
        saved, renderer=RingSvgGraphPreviewRenderer(), state=TopicPreviewState.failed,
        reason_code="preview_generation_failed", graph_digest=None, artifact=None,
    )
    assert client.get("/api/v1/topics").json()["cards"][0]["preview"]["state"] == "failed"
    active_pointer = runtime.knowledge_bodies.active_pointer_path.read_bytes()
    relative_generation = wiki._generation_path(generation.generation_id).relative_to(fixture.root)
    saved_graph = package / "body" / relative_generation / "graph.json"
    original_graph = saved_graph.read_bytes()

    # A regression in interactive graph labels must never affect the label-free thumbnail.
    monkeypatch.setattr(wiki_reader, "_graph_node_label", lambda text: text)
    with TestClient(create_app(root, run_workers=False)) as restarted:
        card, = restarted.get("/api/v1/topics").json()["cards"]
        assert card["preview"]["state"] == "ready"
        assert card["selected_version_id"] == saved.version_id
        image = restarted.get(card["preview"]["resource_path"])
        assert image.status_code == 200
        assert image.headers["content-type"] == "image/svg+xml"
        assert image.content.count(b"<circle ") == len(json.loads(original_graph)["nodes"])
        assert b"A synthetic claim" not in image.content

    assert saved_graph.read_bytes() == original_graph
    assert runtime.knowledge_bodies.active_pointer_path.read_bytes() == active_pointer
    assert runtime.database.list_knowledge_body_version_projections()[0].version_id == saved.version_id

    class BrokenRenderer(RingSvgGraphPreviewRenderer):
        renderer_id = "test-broken-preview-renderer.v1"

        def render(self, shape):
            raise RuntimeError("synthetic renderer failure")

    with TestClient(create_app(root, run_workers=False, graph_preview_renderer=BrokenRenderer())) as restarted:
        card, = restarted.get("/api/v1/topics").json()["cards"]
        assert card["preview"]["state"] == "failed"
        assert card["preview"]["reason_code"] == "preview_render_failed"

    # A damaged saved graph must stay unavailable even if a previous SVG exists.
    saved_graph.write_bytes(b"{}")
    preview_cache.write(
        saved, renderer=RingSvgGraphPreviewRenderer(), state=TopicPreviewState.failed,
        reason_code="preview_generation_failed", graph_digest=None, artifact=None,
    )
    with TestClient(create_app(root, run_workers=False)) as restarted:
        card, = restarted.get("/api/v1/topics").json()["cards"]
        assert card["preview"]["state"] == "failed"
        assert card["preview"]["reason_code"] == "preview_saved_graph_unavailable"
        assert card["preview"]["resource_path"] is None


def test_selected_wiki_graph_authenticates_saved_wikis_and_bounds_the_overview(tmp_path, monkeypatch):
    from super_rag.ragi.knowledge_body import (
        KnowledgeBodyLineage,
        make_knowledge_body_manifest,
        new_body_version_id,
    )
    from tests.unit.test_super_rag_ragi_wiki_reader import _reader

    client = _client(tmp_path, run_workers=False, project_selection_enabled=True)
    runtime = client.app.state.runtime
    active = client.get("/api/v1/wiki/graph")
    active_snapshot = active.status_code, active.json()["code"]
    pointer = runtime.knowledge_bodies.active_pointer_path.read_bytes()
    fixture, wiki_reader = _reader(tmp_path / "wiki-source")
    wiki = wiki_reader.store
    generation_id = wiki.active_generation_id()
    snapshot = fixture.active_snapshot()
    assert generation_id is not None and snapshot is not None
    native_graph = wiki_reader.graph()
    closure = build_active_body_closure(fixture.root)

    def publish(title, *, body_id=None, parent=None):
        version = make_knowledge_body_manifest(
            body_id=body_id or new_body_id(), version_id=new_body_version_id(),
            source_working_instance_id=new_body_instance_id(), display_name=title,
            created_at="2026-11-18T12:00:01Z" if parent else "2026-11-18T12:00:00Z",
            lineage=KnowledgeBodyLineage(parent_version_id=parent), closure=closure,
            corpus_generation_id=snapshot.generation.generation_id, wiki_generation_id=generation_id,
            question_graph_generation_id=None, document_count=len(snapshot.documents),
            wiki_entry_count=len(wiki.load_manifest(generation_id).entry_revision_ids),
        )
        package = runtime.knowledge_bodies.publish_package(source_body_root=fixture.root, manifest=version)
        runtime.database.project_knowledge_body_package(
            package_path=package, manifest=version, projected_at=version.created_at,
        )
        return version, package

    first, first_path = publish("First topic")
    selected, delta_path = publish(first.display_name, body_id=first.body_id, parent=first.version_id)
    second, _ = publish("Second topic")
    assert not tuple(p for p in (delta_path / "body").rglob("*") if p.is_file())

    def packaged_hashes():
        return {p: hashlib.sha256(p.read_bytes()).digest()
                for p in runtime.knowledge_bodies.package_root.rglob("*") if p.is_file()}

    before = packaged_hashes()
    graph_path = "/api/v1/wiki/selected-graph"
    pair = [first.body_id, second.body_id]
    overview = client.get(graph_path, params={"project_ids": pair})
    assert overview.status_code == 200, overview.json()
    data = overview.json()
    assert [topic["wiki_state"] for topic in data["topics"]] == ["ready", "ready"]
    assert [topic["project"]["version_id"] for topic in data["topics"]] == [
        selected.version_id, second.version_id,
    ]
    nodes = data["graph"]["nodes"]
    assert len(nodes) == 2 + 2 * len(native_graph.nodes)
    assert len({node["node_id"] for node in nodes}) == len(nodes)
    assert {node["topic_node_id"] for node in nodes if node["node_type"] != "topic"} == {
        topic["node_id"] for topic in data["topics"]
    }
    supported_edges = [edge for edge in data["graph"]["edges"] if edge["edge_type"] == "supported_by"]
    assert supported_edges
    ownership = {node["node_id"]: node["topic_node_id"] for node in nodes}
    assert all(ownership[edge["source_id"]] == ownership[edge["target_id"]] for edge in supported_edges)
    entries = {node["node_id"] for node in nodes if node["node_type"] == "entry"}
    assert all(owner in entries and ownership[owner] == node["topic_node_id"]
               for node in nodes for owner in node.get("entry_ids", ()))
    assert client.get(graph_path, params={"project_ids": pair, "semantic": True}).json() == data
    # Simulate a large selection. Ordinary browsing must give access to every
    # individual node and connection, including those beyond the first page.
    from super_rag.ragi import selected_wiki

    def pages():
        params = {"project_ids": pair}
        loaded = []
        while True:
            page = client.get(graph_path, params=params)
            assert page.status_code == 200, page.text[:180]
            page_data = page.json()
            loaded.append(page_data)
            cursor = page_data.get("next_page")
            if not cursor:
                break
            assert len(loaded) < 100 and page_data["graph"]["truncated"]
            params["after"] = cursor
        return loaded

    with monkeypatch.context() as limits:
        limits.setattr(selected_wiki, "MAX_GRAPH_NODES", 2 + len(native_graph.nodes))
        windows = pages()
        assert len(windows) == 2
        after = windows[0]["next_page"]
        assert client.get(graph_path, params={"project_ids": [first.body_id], "after": after}).status_code == 409
        for wrong in ("invalid", after + "0", after.rsplit(".", 1)[0] + ".1"):
            assert client.get(graph_path, params={"project_ids": pair, "after": wrong}).status_code == 409
        assert client.get(graph_path, params={"project_ids": pair, "after": after, "limit": 6}).status_code == 422
    with monkeypatch.context() as limits:
        limits.setattr(selected_wiki, "MAX_GRAPH_EDGES", 3)
        dense = pages()
        assert len(dense) > 2
    for result in (windows, dense):
        for field, key in [("nodes", "node_id"), ("edges", "edge_id")]:
            assert {item[key] for page in result for item in page["graph"][field]} == {
                item[key] for item in data["graph"][field]
            }
        for page in result:
            ids = {node["node_id"] for node in page["graph"]["nodes"]}
            assert all({edge["source_id"], edge["target_id"]} <= ids for edge in page["graph"]["edges"])
    bounded = client.get(graph_path, params={"project_ids": pair, "limit": 6}).json()
    assert bounded["graph"]["truncated"]
    assert len(bounded["graph"]["nodes"]) == 6
    assert len({node["topic_node_id"] for node in bounded["graph"]["nodes"]
                if node["node_type"] == "entry"}) == 2

    others = [publish(f"Topic {number}")[0].body_id for number in range(3, 10)]
    wide = client.get(graph_path, params={"project_ids": pair + others, "limit": 27}).json()
    assert len(wide["topics"]) == 9
    assert len(wide["graph"]["nodes"]) == 27 and wide["graph"]["truncated"]
    assert len({node["topic_node_id"] for node in wide["graph"]["nodes"] if node["node_type"] == "entry"}) == 9
    assert client.get(graph_path, params={"project_ids": pair, "limit": 1}).status_code == 422
    assert client.get(graph_path, params={"project_ids": ["abc"]}).status_code == 422
    assert client.get(graph_path, params={"project_ids": [new_body_id()]}).status_code == 404
    assert client.get(graph_path, params={"project_ids": [first.body_id] * 101}).status_code == 422
    assert client.get(graph_path).status_code == 422
    # The selection is unchanged, but the next page must belong to the same saved versions.
    publish(second.display_name, body_id=second.body_id, parent=second.version_id)
    changed = client.get(graph_path, params={"project_ids": pair, "after": windows[0]["next_page"]})
    assert changed.status_code == 409 and changed.json()["code"] == "selected_wiki_page_changed"
    after = packaged_hashes()
    assert all(after.get(path) == digest for path, digest in before.items())

    # The first topic inherits the damaged graph file from its parent.
    relative = wiki._generation_path(generation_id).relative_to(fixture.root) / "graph.json"
    corrupt = first_path / "body" / relative
    corrupt.write_bytes(b"{}\n")
    damaged = client.get(graph_path, params={"project_ids": pair}).json()
    assert [topic["wiki_state"] for topic in damaged["topics"]] == ["unavailable", "ready"]
    assert not any(node["topic_node_id"] == damaged["topics"][0]["node_id"]
                   for node in damaged["graph"]["nodes"])
    active = client.get("/api/v1/wiki/graph")
    assert (active.status_code, active.json()["code"]) == active_snapshot
    assert runtime.knowledge_bodies.active_pointer_path.read_bytes() == pointer


@pytest.mark.parametrize("deadline_expired", [True, False])
def test_saved_project_search_distinguishes_timeout_from_cancellation(tmp_path, monkeypatch, deadline_expired):
    from super_rag.ragi import saved_project_search
    from super_rag.ragi.saved_project_search import SavedProjectAnswer
    from super_rag.retrieval.contracts import TerminalOutcome

    client = _client(tmp_path, run_workers=False, project_selection_enabled=True)
    runtime = client.app.state.runtime
    pointer = runtime.knowledge_bodies.read_active_pointer()
    saved = client.post("/api/v1/knowledge-bodies/save", json={
        "command": {
            "idempotency_key": "save-project",
            "expected_pointer_digest": pointer.pointer_digest,
            "expected_body_id": pointer.body_id,
            "expected_working_instance_id": pointer.working_instance_id,
        },
        "display_name": "A fixture project",
    })
    assert saved.status_code == 200, saved.json()

    def stop(*args, request_id, cancellation, **kwargs):
        if deadline_expired:
            cancellation.expire()
        else:
            cancellation.cancel()
        return SavedProjectAnswer(TerminalOutcome(
            request_id=request_id, generation_id="fixture:scope",
            kind="timeout" if deadline_expired else "cancelled",
            status="unavailable" if deadline_expired else "refused",
            user_message="The fixture was stopped.",
        ), (), ())

    monkeypatch.setattr(saved_project_search, "answer_saved_projects", stop)
    session = client.post("/api/v1/chat/sessions").json()
    request = client.post(
        f"/api/v1/chat/sessions/{session['session_id']}/messages",
        headers={"Idempotency-Key": "stop-project"},
        json={"question": "A fixture question", "project_ids": [pointer.body_id]},
    )
    assert request.status_code == 202, request.json()
    runtime.process_one(JobKind.chat)
    final = client.get(f"/api/v1/chat/messages/{request.json()['message_id']}").json()
    assert final["job"]["chat_outcome"] == ("timeout" if deadline_expired else "cancelled")
    assert final["project_scope"] == request.json()["project_scope"]


@pytest.mark.parametrize("candidate", (False, True), ids=("baseline", "single"))
@pytest.mark.parametrize("selected", (False, True), ids=("regular", "saved"))
def test_chat_routes_execute_the_frozen_effort_and_evidence_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, selected: bool, candidate: bool,
) -> None:
    from super_rag.library.provider import LocalLibraryProvider
    from super_rag.ragi.saved_project_search import _ProjectIndex
    from super_rag.runtime.budget import RequestBudget
    from super_rag.runtime.executor import DeterministicRequestRunner
    from super_rag.wiki.routing_contracts import evaluation_lane_profile

    client = _client(tmp_path, with_corpus=True, run_workers=False, project_selection_enabled=True)
    runtime = client.app.state.runtime
    runtime.single_chat_enabled = candidate
    application = DocumentLibraryApplication(
        runtime.store,
        request_budget=RequestBudget(total_ms=1_200_000, synthesis_reserve_ms=600_000),
        now=_Clock(),
    )
    runtime.services = DocumentLibraryServices(application)
    pointer = runtime.knowledge_bodies.read_active_pointer()
    assert pointer is not None
    saved = client.post("/api/v1/knowledge-bodies/save", json={
        "command": {
            "idempotency_key": "save-effort-fixture", "expected_body_id": pointer.body_id,
            "expected_working_instance_id": pointer.working_instance_id, "expected_pointer_digest": pointer.pointer_digest,
        },
        "display_name": "Effort fixture",
    })
    assert saved.status_code == 200, saved.text
    version = saved.json()["saved_version"]
    scope = {"project_ids": [version["body_id"]]} if selected else {"working_topic_id": version["body_id"]}
    profile = evaluation_lane_profile(
        answer_memory_enabled=False, graph_routing_enabled=False, fresh_retrieval_enabled=True,
    )
    disabled = evaluation_lane_profile(
        answer_memory_enabled=False, graph_routing_enabled=False, fresh_retrieval_enabled=False,
    )
    calls = []
    actual_search_depths = []
    real_run = DeterministicRequestRunner.run
    real_regular_search = LocalLibraryProvider.retrieve
    real_saved_search = _ProjectIndex.search

    def regular_search(provider, query, **kwargs):
        actual_search_depths.append(provider.top_k)
        return real_regular_search(provider, query, **kwargs)

    def saved_search(index, query, *, top_k, **kwargs):
        actual_search_depths.append(top_k)
        return real_saved_search(index, query, top_k=top_k, **kwargs)

    monkeypatch.setattr(LocalLibraryProvider, "retrieve", regular_search)
    monkeypatch.setattr(_ProjectIndex, "search", saved_search)

    def observe_runner(runner, request):
        result = real_run(runner, request)
        calls.append((request, result))
        return result

    monkeypatch.setattr(DeterministicRequestRunner, "run", observe_runner)
    results = []
    base = application.request_budget
    for effort, evidence_profile in (("standard", profile), ("thorough", profile), ("thorough", disabled)):
        actual_search_depths.clear()
        session = client.post("/api/v1/chat/sessions").json()
        url = f"/api/v1/chat/sessions/{session['session_id']}/messages"
        payload = {
            "question": "What does the synthetic policy note contain?",
            "effort": effort, "evidence_lane_profile_id": evidence_profile.profile_id, **scope,
        }
        headers = {"Idempotency-Key": "same-effort-question"}
        admitted = client.post(url, json=payload, headers=headers)
        assert admitted.status_code == 202, admitted.text
        message_id = admitted.json()["message_id"]
        bound = client.get(f"/api/v1/chat/messages/{message_id}/execution-policy").json()
        assert bound["requested_effort"] == bound["effective_effort"] == effort
        assert bound["policy_version"] == "ragi-chat-effort.v1"
        assert bound["evidence_lane_profile_id"] == evidence_profile.profile_id
        application.request_budget = RequestBudget(total_ms=60_000, synthesis_reserve_ms=10_000)
        assert client.post(url, json=payload, headers=headers).json()["message_id"] == message_id
        conflicting_effort = "thorough" if effort == "standard" else "standard"
        assert client.post(url, json={**payload, "effort": conflicting_effort}, headers=headers).status_code == 409
        job = runtime.process_one(JobKind.chat)
        assert job is not None and job.state == JobState.completed
        answer = client.get(f"/api/v1/chat/messages/{message_id}").json()
        request, result = calls[-1]
        assert request.budget.model_dump(mode="json") == bound["budget"]
        assert request.budget.total_ms == base.total_ms
        assert request.budget.synthesis_reserve_ms == base.synthesis_reserve_ms
        assert request.configured_settings["chat_execution_policy"] == bound
        application.request_budget = base
        if evidence_profile.fresh_retrieval_enabled:
            assert actual_search_depths
            assert set(actual_search_depths) == {bound["retrieval_depth"]}
            assert answer["answer_text"] and answer["citations"]
            presentation = answer["answer_presentation"]
            assert presentation is not None and presentation["units"] and presentation["references"]
            assert {item for unit in presentation["units"] for item in unit["evidence_ids"]} == {
                citation["evidence_id"] for citation in answer["citations"]
            }
            version_ids = {item.get("saved_project_version_id") for item in presentation["references"]}
            assert version_ids == ({version["version_id"]} if selected or candidate else {None})
            assert client.get(f"/api/v1/chat/sessions/{session['session_id']}").json()["messages"][-1][
                "answer_presentation"
            ] == presentation
            assert result.verified_claim_graph is not None and result.final_answer_artifacts is not None
            assert result.final_answer_artifacts.audit.passed
            assert all((citation.get("saved_project") or {}).get("version_id") == version["version_id"]
                       for citation in answer["citations"]) if selected or candidate else all(
                citation.get("saved_project") is None for citation in answer["citations"]
            )
        else:
            assert not actual_search_depths
            assert not answer["answer_text"] and not answer["citations"]
            assert answer["job"]["chat_outcome"] == "no_evidence_lane_enabled"
        results.append((bound, request))
    assert [bound["retrieval_depth"] for bound, _ in results] == [15, 19, 19]
    assert [request.budget.max_retrieval_rounds for _, request in results] == [3, 4, 4]


@pytest.mark.parametrize("interruption", ("publication", "cancelled", "provider"))
def test_selected_thorough_chat_recovers_checked_publication_on_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interruption: str,
) -> None:
    from types import SimpleNamespace

    from super_rag.ragi.reconcile import RagiReconciler
    from super_rag.retrieval.contracts import canonical_digest
    from super_rag.semantic.durability import DurableQuestionExecutionState

    client = _client(tmp_path, with_corpus=True, run_workers=False, project_selection_enabled=True)
    runtime = client.app.state.runtime
    pointer = runtime.knowledge_bodies.read_active_pointer()
    assert pointer is not None
    saved = client.post("/api/v1/knowledge-bodies/save", json={
        "command": {
            "idempotency_key": "save-recovery-fixture", "expected_body_id": pointer.body_id,
            "expected_working_instance_id": pointer.working_instance_id, "expected_pointer_digest": pointer.pointer_digest,
        },
        "display_name": "Recovery fixture",
    }).json()["saved_version"]
    digest = canonical_digest({"fixture": "durable saved chat"})
    identity = SimpleNamespace(
        application_profile_id="fixture:app", application_profile_digest=digest,
        semantic_profile_id="fixture:semantic", semantic_profile_digest=digest, disclosure_authority_digest=digest,
    )
    monkeypatch.setattr(runtime.services, "durable_semantic_identity", lambda: identity, raising=False)
    session_id = client.post("/api/v1/chat/sessions").json()["session_id"]
    admitted = client.post(
        f"/api/v1/chat/sessions/{session_id}/messages", headers={"Idempotency-Key": "recover-thorough"},
        json={"question": "What does the synthetic policy note contain?", "effort": "thorough",
              "project_ids": [saved["body_id"]]},
    )
    assert admitted.status_code == 202, admitted.text
    job_id = admitted.json()["job"]["job_id"]
    msg_id = admitted.json()["message_id"]

    if interruption == "provider":
        from super_rag.ragi.durable_semantic import DurableExternalExecutionIndeterminateError
        from super_rag.ragi.saved_project_search import answer_saved_projects
        from super_rag.semantic.contracts import SemanticTaskKind
        from super_rag.semantic.runtime import SemanticInvocation
        from tests.unit.test_super_rag_invocation_ledger import _binding, _DurableProvider

        provider = _DurableProvider(fail_after_dispatch=True)

        def indeterminate_run(*args, **kwargs):
            attempt_runner = kwargs["durable_attempt_runner"]
            invocation = SemanticInvocation(
                request_id=kwargs["request_id"], task_id="answer-draft:fixture", task_kind=SemanticTaskKind.answer_draft,
                prompt="Review the isolated fixture.",
            )
            with pytest.raises(DurableExternalExecutionIndeterminateError):
                attempt_runner.invoke(
                    invocation=invocation, binding=_binding(), prompt=invocation.prompt,
                    output_schema={"type": "object"}, provider_retry_ordinal=1, provider=provider,
                )
            # The executor can translate a provider exception into a terminal
            # result. A ledger with uncertain dispatch must still win.
            return answer_saved_projects(*args, **kwargs)

        monkeypatch.setattr("super_rag.ragi.saved_project_search.answer_saved_projects", indeterminate_run)
        processed = runtime.process_one(JobKind.chat)
        assert processed is not None
        assert processed.error_code == "external_execution_indeterminate"
        assert processed.state == JobState.terminal_failure
        assert not runtime.database.get_message(msg_id).citations
        assert not runtime.database.get_message(msg_id).answer_text
        assert client.post(f"/api/v1/jobs/{job_id}/retry").status_code == 409
        assert provider.dispatch_count == 1
        return

    class WorkerExited(BaseException):
        pass

    with monkeypatch.context() as interruption:
        def stop_before_commit(*_args, **_kwargs):
            raise WorkerExited

        interruption.setattr(runtime.database, "finalize_chat", stop_before_commit)
        with pytest.raises(WorkerExited):
            runtime.process_one(JobKind.chat)
    assert runtime.database.get_job(job_id).state == JobState.running
    assert runtime.database.get_message(msg_id).answer_text is None
    execution = runtime.invocation_ledger.question_execution_for_job(job_id)
    assert execution is not None and execution.state == DurableQuestionExecutionState.publishing
    assert execution.corpus_generation_id.startswith("project-scope:")
    assert execution.prepublication_artifact is not None
    if interruption == "cancelled":
        runtime.database.record_cancellation_requested(job_id, occurred_at=execution.updated_at)

    def unexpected_generation(*_args, **_kwargs):
        raise AssertionError("resume dispatched a second answer")

    monkeypatch.setattr("super_rag.ragi.saved_project_search.answer_saved_projects", unexpected_generation)
    reconciler = RagiReconciler(
        runtime.application_root, runtime.database, client.app.state.upload_manager,
        now=runtime.now(), runtime=runtime,
    )
    reconciler.run()
    reconciler.run()
    final = runtime.database.get_message(msg_id)
    assert final.job.state == JobState.completed
    assert final.job.attempt_count == 1
    if interruption == "cancelled":
        assert final.job.chat_outcome == TerminalOutcomeKind.cancelled
        assert final.answer_text is None and not final.citations
        execution = runtime.invocation_ledger.question_execution_for_job(job_id)
        assert execution is not None and execution.state == DurableQuestionExecutionState.terminal_failure
        assert execution.prepublication_artifact is None
        return
    assert final.answer_text and final.citations
    assert all(citation.saved_project.version_id == saved["version_id"] for citation in final.citations)
    assert [event.event_type for event in runtime.database.events_for_job(job_id)].count("repaired_from_receipt") == 1
    assert runtime.invocation_ledger.question_execution_for_job(job_id).state == DurableQuestionExecutionState.completed


@pytest.mark.parametrize("stop", [False, True])
def test_interactive_chat_waits_for_current_grant_or_stop(tmp_path, monkeypatch, stop):
    from concurrent.futures import ThreadPoolExecutor

    client = _client(tmp_path, with_corpus=True, run_workers=False)
    runtime = client.app.state.runtime
    original_answer = runtime.services.answer_question
    grants = []

    def answer(*args, cancellation, **kwargs):
        grants.append(cancellation.time_extension.wait(5))
        return original_answer(*args, cancellation=cancellation, **kwargs)

    monkeypatch.setattr(runtime.services, "answer_question", answer)
    session = client.post("/api/v1/chat/sessions").json()
    message = client.post(f"/api/v1/chat/sessions/{session['session_id']}/messages",
        headers={"Idempotency-Key": "extension"}, json={
            "question": "How does the fixture work?", "interactive_time_budget": True,
        }).json()
    url = f"/api/v1/jobs/{message['job']['job_id']}"
    message_url = f"/api/v1/chat/messages/{message['message_id']}"
    with ThreadPoolExecutor(max_workers=1) as worker:
        future = worker.submit(runtime.process_one, JobKind.chat)
        try:
            deadline = time.monotonic() + 5
            while not (pending := client.get(message_url).json().get("time_extension")):
                assert not future.done() and time.monotonic() < deadline
                time.sleep(0.01)
            grant = {"request_id": pending["request_id"], "minutes": 7}
            assert client.post(url + "/extend-time", json={**grant, "minutes": 0}).status_code == 422
            assert client.post(url + "/extend-time", json={**grant, "request_id": "0"*32}).status_code == 409
            assert client.get(message_url).json()["time_extension"] == pending
            if stop:
                assert client.post(url + "/cancel").status_code == 202
            else:
                assert client.post(url + "/extend-time", json=grant).json() == {"added_minutes": 7}
            future.result(timeout=5)
            assert client.post(url + "/extend-time", json=grant).status_code == 409
        finally:
            if not future.done():
                client.post(url + "/cancel")
    result = client.get(message_url).json()
    assert not result.get("time_extension")
    assert result["job"]["chat_outcome"] == ("cancelled" if stop else "completed")
    assert grants == [0 if stop else 420]
    events = client.get(url + "/events").json()["items"]
    assert [event["progress_status"] for event in events
            if event.get("progress_stage") == "waiting_for_time_extension"] == [
                "started", "cancelled" if stop else "completed",
            ]
