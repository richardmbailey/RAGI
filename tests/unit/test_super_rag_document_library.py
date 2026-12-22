"""Document inbox, durable filestore, corpus, and question-session tests."""

from __future__ import annotations

import json
import shutil
import threading
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from super_rag.corpus.canonical import HashDomain, hash_content
from super_rag.ingestion.contracts import (
    DocumentIR,
    DocumentReconstructionRecord,
    ElementType,
)
from super_rag.ingestion.isolation import ReconstructionEnvironmentUnavailableError
from super_rag.ingestion.progress import DocumentPreparationUpdate
from super_rag.ingestion.projection import project_document_ir
from super_rag.ingestion.serialization import (
    RECONSTRUCTION_JSON_VERSION,
    reconstruction_json_bytes,
)
from super_rag.library import store as library_store
from super_rag.library import workflow as library_workflow
from super_rag.library.contracts import (
    CorpusSnapshot,
    IngestStatus,
    QuestionPerformanceObservation,
    QuestionPlan,
    QuestionRunReport,
    QuestionSessionSpec,
    QuestionSpec,
    StoredDocument,
)
from super_rag.library.provider import (
    RAGI_DECOMPOSED_TABLE_ROUTING_PROFILE,
    RAGI_HYBRID_QWEN3_4B_CAPTION_DISCOVERY_PILOT_PROFILE,
    RAGI_HYBRID_QWEN3_4B_CLEAN_RERANKER_PILOT_DEPTH32_PROFILE,
    RAGI_PARAGRAPH_CHILD_PARENT_PROFILE,
    RAGI_PARAGRAPH_REQUIREMENT_WAVE_PROFILE,
    LocalLibraryIndexCache,
    LocalLibraryProvider,
)
from super_rag.library.services import DocumentLibraryServices
from super_rag.library.store import DocumentLibraryStore
from super_rag.library.table_routing import TableRoutingDerivation
from super_rag.library.workflow import DocumentLibraryApplication, ReconstructedDocument
from super_rag.ragi import knowledge_body as knowledge_body_module
from super_rag.ragi.knowledge_body import (
    KnowledgeBodyExclusionReason,
    KnowledgeBodyFileRole,
    KnowledgeBodyStore,
    build_active_body_closure,
    build_incremental_document_append_closure,
    make_active_pointer,
    new_body_id,
    new_body_instance_id,
)
from super_rag.retrieval.admission import (
    DocumentLineageBasis,
    SourceAuthority,
    SourceAuthorityBasis,
    TemporalMetadataBasis,
)
from super_rag.retrieval.answer_detail import AnswerDetailPreference
from super_rag.retrieval.answer_pipeline import ReaderVariant
from super_rag.retrieval.contracts import (
    CitationDecision,
    RelationSupport,
    RequirementKind,
    RequirementOrigin,
    canonical_digest,
    canonical_json_bytes,
    text_digest,
)
from super_rag.retrieval.evidence_recovery import (
    EvidenceRecoverySelection,
    QueryDecompositionProposal,
    RetrievalProfileKind,
    candidate_pool_digest,
    compile_query_decomposition,
)
from super_rag.retrieval.file_backed_representations import (
    FileBackedRepresentationCatalogue,
)
from super_rag.retrieval.internal_reference_contracts import ReferenceRecoveryDiagnostic
from super_rag.retrieval.query_planning import (
    QueryClassification,
    QueryEffortClass,
    QueryPlanningProposal,
    QueryRequirementMetadataProposal,
    QueryScopeStatus,
    QueryTaskType,
    ValidatedQuestionRequirementPlanner,
    compile_query_planning_proposal,
)
from super_rag.retrieval.requirement_planning import (
    ClaimAllocationProposal,
    RequirementProposalItem,
    SemanticRequirementProposal,
    SourceSpanProposal,
    build_requirement_grounding,
    compile_requirement_plan,
)
from super_rag.retrieval.semantic_capabilities import QuestionPlanContractError
from super_rag.runtime.executor import CancellationToken, DeterministicRequestRunner
from super_rag.runtime.integrated_profile import (
    PRODUCTION_INTEGRATED_PROFILE,
    QUERY_PLANNED_WALKING_SKELETON_PROFILE,
)
from super_rag.runtime.progress import (
    QuestionProgressStage,
    QuestionProgressStatus,
    QuestionProgressUpdate,
)
from super_rag.semantic.contracts import (
    ModelExecutionIdentity,
    SemanticLocality,
    SemanticProviderKind,
)
from super_rag.semantic.durability import ApplicationEffectKind
from super_rag.semantic.profiles import (
    semantic_pipeline_profile_by_id,
    semantic_task_registrations,
)
from super_rag.semantic.providers import SemanticProviderUnavailableError
from super_rag.semantic.runtime import (
    SemanticDisclosureAuthority,
    SemanticInvalidOutputError,
    SemanticRuntime,
)
from super_rag.semantic.testing import StubSemanticProvider
from super_rag.wiki.admission import WikiAdmissionBundle
from super_rag.wiki.contracts import (
    WikiAdmissionDecision,
    WikiAdmissionStatus,
    wiki_revision_id_for_payload,
)
from super_rag.wiki.routing_contracts import QUERY_PLANNED_EVIDENCE_LANES
from super_rag.wiki.routing_store import QuestionGraphStore
from super_rag.wiki.store import WikiStore
from tests.unit.test_super_rag_referenced_figure_shortlist import (
    QUESTION as FIGURE_QUESTION,
)
from tests.unit.test_super_rag_referenced_figure_shortlist import _plan as _figure_plan

FIXTURES = Path("tests/fixtures/document_reconstruction/v1")
SOURCE = FIXTURES / "sources" / "born-digital-simple.pdf"
GOLDEN = FIXTURES / "golden" / "born-digital-simple"


class _Clock:
    def __init__(self) -> None:
        self.value = datetime(2026, 7, 28, 10, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        current = self.value
        self.value += timedelta(seconds=1)
        return current


def test_worker_failure_detail_preserves_the_bounded_diagnostic() -> None:
    outcome = SimpleNamespace(
        result=SimpleNamespace(
            reason_codes=["WorkerExecutionError"],
            status=SimpleNamespace(value="failed"),
            diagnostic_messages=["approved tool pdftoppm exited with status 1"],
        ),
        artifact_payloads={},
    )

    assert library_workflow._worker_failure_detail(outcome) == (
        "WorkerExecutionError: approved tool pdftoppm exited with status 1"
    )


class _RecordingPublicationRunner:
    def __init__(self) -> None:
        self.effects: list[ApplicationEffectKind] = []
        self.receipts: list[str] = []

    def apply(
        self,
        *,
        effect_kind,
        effect_ordinal,
        payload,
        payload_schema_id,
        prerequisite_effect_digests=(),
        critical=True,
        apply_effect,
        reconcile_effect,
    ) -> str:
        del (
            effect_ordinal,
            payload,
            payload_schema_id,
            prerequisite_effect_digests,
            critical,
            reconcile_effect,
        )
        receipt = apply_effect()
        self.effects.append(effect_kind)
        self.receipts.append(receipt)
        return receipt

    def stable_timestamp(self) -> str:
        return "2026-07-28T10:30:00Z"

    def prepared_payload(self, *, effect_kind, effect_ordinal):
        del effect_kind, effect_ordinal
        return None

    def applied_receipt_digests(self) -> tuple[str, ...]:
        return tuple(self.receipts)


class _FixtureReconstructor:
    def __init__(self, *, fail: bool = False, run_scoped: bool = False) -> None:
        self.calls = 0
        self.fail = fail
        self.run_scoped = run_scoped

    def reconstruct(
        self,
        source: Path,
        *,
        run_id: str,
        document_id: str,
        document_version: str,
    ) -> ReconstructedDocument:
        self.calls += 1
        if self.fail:
            raise RuntimeError("deliberate fixture reconstruction failure")
        original = DocumentIR.model_validate_json((GOLDEN / "document-ir.json").read_bytes())
        raw_identity = hash_content(
            source.read_bytes(),
            domain=HashDomain.raw_bytes,
            canonicalization_version="raw-bytes.v1",
        )
        document_ir = DocumentIR.model_validate(
            {
                **original.model_dump(mode="json"),
                "document_id": document_id,
                "document_version": document_version,
                "raw_file_hash": raw_identity.model_dump(mode="json"),
                "elements": [
                    {
                        **element.model_dump(mode="json"),
                        "document_id": document_id,
                        "document_version": document_version,
                    }
                    for element in original.elements
                ],
            }
        )
        projection = project_document_ir(document_ir)
        original_reconstruction = DocumentReconstructionRecord.model_validate_json(
            (GOLDEN / "reconstruction.json").read_bytes()
        )
        document_ir_payload = reconstruction_json_bytes(document_ir)
        projection_payload = reconstruction_json_bytes(projection.record)
        reconstruction = original_reconstruction.model_copy(
            update={
                "reconstruction_id": (
                    f"reconstruction:{run_id}"
                    if self.run_scoped
                    else original_reconstruction.reconstruction_id
                ),
                "document_id": document_id,
                "document_version": document_version,
                "raw_file_hash": document_ir.raw_file_hash,
                "document_ir_hash": hash_content(
                    document_ir_payload,
                    domain=HashDomain.canonical_json,
                    canonicalization_version=RECONSTRUCTION_JSON_VERSION,
                ),
                "projection_hashes": [
                    hash_content(
                        projection_payload,
                        domain=HashDomain.canonical_json,
                        canonicalization_version=RECONSTRUCTION_JSON_VERSION,
                    ),
                    projection.record.markdown_hash,
                ],
            }
        )
        return ReconstructedDocument(
            document_ir=document_ir,
            projection=projection.record,
            reconstruction=reconstruction,
            artifact_payloads={
                "document-ir": document_ir_payload,
                "projection": projection_payload,
                "markdown": projection.markdown.encode("utf-8"),
                "reconstruction": reconstruction_json_bytes(reconstruction),
            },
        )


class _TamperedArtifactReconstructor(_FixtureReconstructor):
    def reconstruct(
        self,
        source: Path,
        *,
        run_id: str,
        document_id: str,
        document_version: str,
    ) -> ReconstructedDocument:
        reconstructed = super().reconstruct(
            source,
            run_id=run_id,
            document_id=document_id,
            document_version=document_version,
        )
        return ReconstructedDocument(
            document_ir=reconstructed.document_ir,
            projection=reconstructed.projection,
            reconstruction=reconstructed.reconstruction,
            artifact_payloads={
                **reconstructed.artifact_payloads,
                "document-ir": b'{"tampered":true}\n',
            },
        )


def _application(tmp_path: Path, reconstructor: _FixtureReconstructor):
    store = DocumentLibraryStore(tmp_path / "library")
    app = DocumentLibraryApplication(store, reconstructor=reconstructor, now=_Clock())
    app.initialize()
    return store, app


@pytest.mark.parametrize("outcome", ["timeout", "unrepresented_list", "disabled", "hard_failure", "cancelled"])
def test_marker_original_fallback_requires_eligible_failure_and_pins_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str,
) -> None:
    from super_rag.ingestion.isolation import ReconstructionWorkerCancelledError
    from super_rag.ingestion.marker_native import MarkerUnrepresentedListError
    from super_rag.ingestion.marker_reconstructor import LocalOcrMarkerReconstructor
    from super_rag.ingestion.marker_runtime import MarkerConversionTimeoutError, MarkerRuntimeError
    from super_rag.ingestion.preparation import PDF_ORIGINAL_FALLBACK_ARTIFACT, bind_pdf_preparation
    from super_rag.library.workflow import ContainedPdfReconstructor

    fixture = _FixtureReconstructor()
    store, app = _application(tmp_path, fixture)
    source = store.inbox / SOURCE.name
    shutil.copyfile(SOURCE, source)
    policy = tmp_path / "marker-policy.json"
    policy.write_text("{}")
    cancelled = False

    def marker_failure(*args, **kwargs):
        nonlocal cancelled
        if outcome == "hard_failure":
            raise MarkerRuntimeError("output quota exceeded")
        if outcome == "unrepresented_list":
            raise MarkerUnrepresentedListError("unrepresented structure", page_index=0)
        cancelled = outcome == "cancelled"
        raise MarkerConversionTimeoutError("Marker conversion timed out")

    def original_fallback(_reconstructor, path, **kwargs):
        return fixture.reconstruct(path, **kwargs)

    monkeypatch.setattr(LocalOcrMarkerReconstructor, "reconstruct", marker_failure)
    monkeypatch.setattr(ContainedPdfReconstructor, "reconstruct", original_fallback)
    preparation = bind_pdf_preparation(
        "marker", marker_policy=policy, marker_original_fallback=outcome != "disabled",
    )
    if outcome == "cancelled":
        with pytest.raises(ReconstructionWorkerCancelledError):
            app.process_document(source, preparation=preparation, cancel_requested=lambda: cancelled)
        assert store.active_snapshot() is None and fixture.calls == 0
        return
    report = app.process_document(source, preparation=preparation)
    if outcome in {"disabled", "hard_failure"}:
        assert report.quarantined_count == 1
        assert store.active_snapshot() is None and fixture.calls == 0
        return
    assert report.ingested_count == 1 and fixture.calls == 1
    snapshot = store.active_snapshot()
    assert snapshot is not None and snapshot.leaves
    document, = snapshot.documents
    reader = DocumentLibraryStore(store.root)
    receipt = reader.pdf_original_fallback(document)
    assert receipt is not None
    assert receipt.raw_digest == document.raw_digest
    assert receipt.coverage_status.value == "complete"
    assert receipt.permits_complete_document_scope is (outcome == "timeout")
    assert receipt.unresolved_page_indexes == (() if outcome == "timeout" else (0,))
    path = store.root / document.artifact_directory / f"{PDF_ORIGINAL_FALLBACK_ARTIFACT}.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="pinned digest"):
        reader.pdf_original_fallback(document)
    path.unlink()
    with pytest.raises(ValueError, match="missing Original fallback receipt"):
        reader.pdf_original_fallback(document)


def test_question_trace_writes_live_stage_files_and_keeps_answer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    trace_root = tmp_path / "answer-traces"
    app.qa_trace_root = trace_root
    shutil.copyfile(SOURCE, store.inbox / "trace-source.pdf")
    app.process_inbox(run_id="inbox:trace-source")
    original_execute = app._execute_question

    def inspect_live_start(*args: object, **kwargs: object):
        folders = tuple(trace_root.iterdir())
        assert len(folders) == 1
        assert "What is the synthetic source entry?" in (
            folders[0] / "1_original_question.txt"
        ).read_text(encoding="utf-8")
        assert not (folders[0] / "17_final_answer.txt").exists()
        return original_execute(*args, **kwargs)

    monkeypatch.setattr(app, "_execute_question", inspect_live_start)
    report = app.run_question(
        QuestionSpec(
            question_id="question:trace-live",
            question="What is the synthetic source entry?",
            wiki_title="Trace question",
        ),
        session_id="session:trace-live",
        run_id="questions:trace-live",
    )
    result = report.sessions[0].questions[0]
    folder = next(trace_root.iterdir())
    assert result.answer_text in (folder / "17_final_answer.txt").read_text(
        encoding="utf-8"
    )
    assert "Provider" in (folder / "5_retrieval_queries.txt").read_text(
        encoding="utf-8"
    )
    assert "returned evidence" in (folder / "6_returned_chunks.txt").read_text(
        encoding="utf-8"
    )
    assert "No separate final-answer model request" in (
        folder / "16_final_request.txt"
    ).read_text(encoding="utf-8")
    assert "NOT REACHED OR CONDITIONAL" in (
        folder / "19_referenced_figure_shortlist.txt"
    ).read_text(encoding="utf-8")
    assert "NOT REACHED OR CONDITIONAL" in (
        folder / "20_referenced_figure_dispatch.txt"
    ).read_text(encoding="utf-8")
    assert "NOT REACHED OR CONDITIONAL" in (
        folder / "21_rejected_model_outputs.txt"
    ).read_text(encoding="utf-8")
    assert len(tuple(folder.glob("*.txt"))) == 21


@pytest.mark.parametrize(
    ("profile_id", "expected_stages"),
    [(None, 21), ("ragi-codex-semantic-pipeline.v62", 21)]
    + [(f"ragi-codex-semantic-pipeline.v{version}", 20) for version in range(81, 88)],
)
def test_question_trace_preserves_partial_files_after_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    profile_id: str | None,
    expected_stages: int,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    trace_root = tmp_path / "answer-traces"
    app.qa_trace_root = trace_root
    shutil.copyfile(SOURCE, store.inbox / "trace-source.pdf")
    app.process_inbox(run_id="inbox:trace-failure")
    if profile_id is not None:
        app.semantic_pipeline_profile = semantic_pipeline_profile_by_id(profile_id)

    def fail_after_start(*args: object, **kwargs: object):
        del args, kwargs
        raise RuntimeError("simulated trace workflow failure")

    monkeypatch.setattr(app, "_execute_question", fail_after_start)
    with pytest.raises(RuntimeError, match="simulated trace workflow failure"):
        app.run_question(
            QuestionSpec(
                question_id="question:trace-failure",
                question="What is the synthetic source entry?",
                wiki_title="Trace failure",
            ),
            session_id="session:trace-failure",
            run_id="questions:trace-failure",
        )
    folder = next(trace_root.iterdir())
    assert "What is the synthetic source entry?" in (
        folder / "1_original_question.txt"
    ).read_text(encoding="utf-8")
    assert "Terminal status: failed" in (
        folder / "18_execution_log.txt"
    ).read_text(encoding="utf-8")
    assert len(tuple(folder.iterdir())) == expected_stages
    assert (folder / "20_referenced_figure_dispatch.txt").is_file()
    assert (folder / "21_rejected_model_outputs.txt").exists() == (expected_stages == 21)


def test_question_trace_marks_returned_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    app.qa_trace_root = tmp_path / "answer-traces"
    shutil.copyfile(SOURCE, store.inbox / "trace-source.pdf")
    app.process_inbox(run_id="inbox:trace-cancel")
    original_execute = app._execute_question

    def return_cancelled(*args: object, **kwargs: object):
        result = original_execute(*args, **kwargs)
        return result.model_copy(update={"terminal_outcome": "cancelled"})

    monkeypatch.setattr(app, "_execute_question", return_cancelled)
    app.run_question(
        QuestionSpec(
            question_id="question:trace-cancel",
            question="What is the synthetic source entry?",
            wiki_title="Trace cancellation",
        ),
        session_id="session:trace-cancel",
        run_id="questions:trace-cancel",
    )

    folder = next(app.qa_trace_root.iterdir())
    assert "Terminal status: cancelled" in (
        folder / "18_execution_log.txt"
    ).read_text(encoding="utf-8")


class _PrefixDecomposedPlanner:
    def plan(self, *, query, candidates, source_text_by_candidate_id):
        del candidates, source_text_by_candidate_id
        return compile_query_decomposition(
            query=query,
            proposal=QueryDecompositionProposal(
                query_digest=text_digest(query),
                requirement_ids=("answer",),
                proposer_version="workflow-prefix-planner.v1",
            ),
        )

    def select_with_query_plan(
        self,
        *,
        query,
        query_plan,
        candidates,
        source_text_by_candidate_id,
        final_evidence_depth,
        protected_lexical_count,
    ):
        del query, query_plan, source_text_by_candidate_id
        selected = tuple(item.candidate_id for item in candidates[:final_evidence_depth])
        return EvidenceRecoverySelection(
            selection_id="evidence-recovery:workflow-prefix",
            profile=RetrievalProfileKind.decomposed_joint_evidence,
            candidate_pool_digest=candidate_pool_digest(candidates),
            final_candidate_ids=selected,
            protected_candidate_ids=selected[:protected_lexical_count],
            selected_set_ids=(),
            covered_requirement_ids=(),
            unresolved_requirement_ids=("answer",),
            final_evidence_depth=final_evidence_depth,
        )

    def select(self, **_kwargs):
        raise AssertionError("decomposed workflow must retain its query plan")


class _CountingRequirementGrounder:
    def __init__(self) -> None:
        self.call_count = 0

    def ground(self, *, user_query, graph, evidence, control):
        control.raise_if_stopped()
        self.call_count += 1
        supporting = next(item for item in evidence if "Synthetic source entry" in item.source_text)
        proposal = SemanticRequirementProposal(
            query_digest=text_digest(user_query),
            answer_shape="one source-bound sentence",
            requirements=(
                RequirementProposalItem(
                    kind=RequirementKind.requested_item,
                    query_anchor="synthetic source entry",
                    requested_value="the synthetic source entry",
                    slot=1,
                    citation_decision=CitationDecision.required,
                ),
            ),
            proposer_version="workflow-requirement-grounder.v1",
        )
        plan = compile_requirement_plan(query=user_query, proposal=proposal)
        requirement_ids = tuple(item.requirement_id for item in plan.requirements)
        span_proposal = SourceSpanProposal(
            evidence_id=supporting.source_leaf.evidence_id,
            start_character=0,
            end_character=len(supporting.source_text),
            exact_quote=supporting.source_text,
            requirement_ids=requirement_ids,
            relation_support=RelationSupport.supports,
        )
        spans_only = build_requirement_grounding(
            plan=plan,
            evidence=evidence,
            graph=graph,
            span_proposals=(span_proposal,),
            claim_allocations=(),
        )
        supporting_claim = next(
            claim
            for claim in graph.claims
            if supporting.source_leaf.evidence_id in claim.source_evidence_ids
        )
        return build_requirement_grounding(
            plan=plan,
            evidence=evidence,
            graph=graph,
            span_proposals=(span_proposal,),
            claim_allocations=(
                ClaimAllocationProposal(
                    claim_id=supporting_claim.claim_id,
                    requirement_ids=requirement_ids,
                    span_ids=(spans_only.spans[0].span_id,),
                ),
            ),
        )

    def ground_with_plan(
        self,
        *,
        user_query,
        requirement_plan,
        graph,
        evidence,
        control,
    ):
        control.raise_if_stopped()
        self.call_count += 1
        assert requirement_plan.query_digest == text_digest(user_query)
        supporting = next(item for item in evidence if "Synthetic source entry" in item.source_text)
        requirement_ids = tuple(item.requirement_id for item in requirement_plan.requirements)
        span_proposal = SourceSpanProposal(
            evidence_id=supporting.source_leaf.evidence_id,
            start_character=0,
            end_character=len(supporting.source_text),
            exact_quote=supporting.source_text,
            requirement_ids=requirement_ids,
            relation_support=RelationSupport.supports,
        )
        spans_only = build_requirement_grounding(
            plan=requirement_plan,
            evidence=evidence,
            graph=graph,
            span_proposals=(span_proposal,),
            claim_allocations=(),
        )
        supporting_claim = next(
            claim
            for claim in graph.claims
            if supporting.source_leaf.evidence_id in claim.source_evidence_ids
        )
        return build_requirement_grounding(
            plan=requirement_plan,
            evidence=evidence,
            graph=graph,
            span_proposals=(span_proposal,),
            claim_allocations=(
                ClaimAllocationProposal(
                    claim_id=supporting_claim.claim_id,
                    requirement_ids=requirement_ids,
                    span_ids=(spans_only.spans[0].span_id,),
                ),
            ),
        )


class _SingleRequirementPlanner:
    def __init__(self) -> None:
        self.call_count = 0

    def plan(self, *, user_query, structure_records=()):
        assert structure_records == ()
        self.call_count += 1
        query_digest = text_digest(user_query)
        answer_shape = "one source-bound sentence"
        return compile_query_planning_proposal(
            user_query=user_query,
            proposal=QueryPlanningProposal(
                classification=QueryClassification(
                    query_digest=query_digest,
                    task_type=QueryTaskType.fact,
                    scope_status=QueryScopeStatus.clear,
                    expected_answer_shape=answer_shape,
                    effort_class=QueryEffortClass.simple,
                    max_requirements=1,
                    classifier_version="workflow-query-classifier.v1",
                ),
                requirement_proposal=SemanticRequirementProposal(
                    query_digest=query_digest,
                    answer_shape=answer_shape,
                    requirements=(
                        RequirementProposalItem(
                            kind=RequirementKind.requested_item,
                            query_anchor="synthetic source entry",
                            requested_value="the synthetic source entry",
                            slot=1,
                            citation_decision=CitationDecision.required,
                        ),
                    ),
                    proposer_version="workflow-query-planner.v1",
                ),
                proposer_version="workflow-query-planner.v1",
            ),
        )


def test_inbox_archives_original_publishes_corpus_and_skips_duplicate(
    tmp_path: Path,
) -> None:
    reconstructor = _FixtureReconstructor()
    store, app = _application(tmp_path, reconstructor)
    shutil.copyfile(SOURCE, store.inbox / "policy-note.pdf")
    (store.inbox / "second-policy-note.pdf").write_bytes(
        SOURCE.read_bytes() + b"\n% second harmless fixture revision\n"
    )

    first = app.process_inbox(run_id="inbox:first")

    assert first.ingested_count == 2
    assert reconstructor.calls == 2
    assert not tuple(store.inbox.iterdir())
    assert Path(store.root / first.receipts[0].archived_relative_path).is_file()
    snapshot = store.active_snapshot()
    assert snapshot is not None
    assert len(snapshot.documents) == 2
    assert len(snapshot.leaves) == 10
    assert (store.root / snapshot.documents[0].artifact_directory / "document.md").is_file()
    assert all(
        document.source_authority == SourceAuthority.secondary
        and document.authority_basis == SourceAuthorityBasis.local_unassessed
        for document in snapshot.documents
    )

    observation = LocalLibraryProvider(snapshot).retrieve(
        "synthetic source entry",
        generation=snapshot.generation,
    )
    assert observation.source_policy_records
    assert all(
        policy.source_authority == SourceAuthority.secondary
        and policy.authority_basis == SourceAuthorityBasis.local_unassessed
        for policy in observation.source_policy_records
    )

    shutil.copyfile(SOURCE, store.inbox / "same-content-again.pdf")
    second = app.process_inbox(run_id="inbox:second")

    assert second.duplicate_count == 1
    assert second.receipts[0].status == IngestStatus.duplicate
    assert reconstructor.calls == 2
    assert store.active_snapshot() == snapshot
    assert not tuple(store.inbox.iterdir())


@pytest.mark.parametrize("duplicate", [False, True])
def test_original_archive_fits_long_admitted_pdf_names(tmp_path: Path, duplicate: bool) -> None:
    store = DocumentLibraryStore(tmp_path)
    store.initialize()
    # An upload adds an identity to the filename before the archive directory
    # adds the receipt identity. The source component itself is still valid.
    receipt_id = "ingest-receipt:" + "a" * 40
    long_stem = "b" * 32 + "--" + "p" * 152
    filenames = [f"{long_stem}-{ending}.PDF" for ending in ("source-version-a", "source-version-b")]
    archived = []
    for filename in filenames:
        source = store.inbox / filename
        shutil.copyfile(SOURCE, source)
        relative = store.archive_original(
            source, receipt_id=receipt_id, raw_digest="sha256:" + "c" * 64, duplicate=duplicate,
        )
        target = store.root / relative
        assert len(target.name.encode()) <= 255
        assert target.suffix == ".PDF"
        assert target.read_bytes() == SOURCE.read_bytes()
        assert not source.exists()
        archived.append(target)
    assert archived[0] != archived[1]


def test_active_snapshot_reuses_an_authenticated_snapshot_until_pointer_changes(
    tmp_path: Path,
    monkeypatch,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    shutil.copyfile(SOURCE, store.inbox / "policy-note.pdf")
    app.process_inbox(run_id="inbox:cache")
    fresh_store = DocumentLibraryStore(store.root)
    original_load_snapshot = fresh_store.load_snapshot
    calls = 0

    def counted_load_snapshot(generation_id: str):
        nonlocal calls
        calls += 1
        return original_load_snapshot(generation_id)

    monkeypatch.setattr(fresh_store, "load_snapshot", counted_load_snapshot)

    first = fresh_store.active_snapshot()
    second = fresh_store.active_snapshot()

    assert first is second
    assert calls == 1


def test_active_pointer_publication_primes_the_authenticated_snapshot_cache(
    tmp_path: Path,
    monkeypatch,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    shutil.copyfile(SOURCE, store.inbox / "policy-note.pdf")
    app.process_inbox(run_id="inbox:published-cache")
    snapshot = store.active_snapshot()
    assert snapshot is not None
    citation_manifest = store.ensure_citation_projection(snapshot)

    store._write_active_pointer(snapshot, citation_manifest=citation_manifest)

    def reject_reload(_generation_id: str):
        raise AssertionError("the just-published authenticated snapshot was loaded again")

    monkeypatch.setattr(store, "load_snapshot", reject_reload)
    assert store.active_snapshot() is snapshot


def test_document_append_reuses_unchanged_paragraph_artifacts(
    tmp_path: Path,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    shutil.copyfile(SOURCE, store.inbox / "first.pdf")
    app.process_inbox(run_id="inbox:incremental-first")
    predecessor = store.active_snapshot()
    assert predecessor is not None
    retained_reference = predecessor.paragraph_artifacts[0]
    persistent_root = store.root / "indexes" / "paragraph-bm25-test"
    first_retrieval = LocalLibraryProvider(
        predecessor,
        top_k=4,
        profile=RAGI_PARAGRAPH_REQUIREMENT_WAVE_PROFILE,
        paragraph_bundles=store.load_paragraph_bundles(predecessor),
        index_cache=LocalLibraryIndexCache(persistent_root=persistent_root),
    ).retrieve("policy reconstruction", generation=predecessor.generation)

    (store.inbox / "second.pdf").write_bytes(
        SOURCE.read_bytes() + b"\n% distinct incremental document\n"
    )
    app.process_inbox(run_id="inbox:incremental-second")
    successor = store.active_snapshot()
    assert successor is not None
    successor_reference = next(
        item
        for item in successor.paragraph_artifacts
        if item.document_id == retained_reference.document_id
    )

    assert successor_reference == retained_reference
    assert successor_reference.bundle_digest == retained_reference.bundle_digest
    assert successor_reference.bundle_relative_path == retained_reference.bundle_relative_path
    assert successor_reference.source_generation_id == predecessor.generation.generation_id
    assert DocumentLibraryStore(store.root).active_snapshot() == successor

    bundles = store.load_paragraph_bundles(successor)
    reopened_retrieval = LocalLibraryProvider(
        successor,
        top_k=4,
        profile=RAGI_PARAGRAPH_REQUIREMENT_WAVE_PROFILE,
        paragraph_bundles=bundles,
        index_cache=LocalLibraryIndexCache(persistent_root=persistent_root),
    ).retrieve("policy reconstruction", generation=successor.generation)

    assert first_retrieval.source_leaves
    assert {leaf.document_id for leaf in first_retrieval.source_leaves} <= {
        leaf.document_id for leaf in reopened_retrieval.source_leaves
    }
    assert len(tuple(persistent_root.glob("paragraph-bm25-v2-*.sqlite3"))) == 1
    in_memory_retrieval = LocalLibraryProvider(
        successor,
        top_k=4,
        profile=RAGI_PARAGRAPH_REQUIREMENT_WAVE_PROFILE,
        paragraph_bundles=bundles,
        index_cache=LocalLibraryIndexCache(),
    ).retrieve("policy reconstruction", generation=successor.generation)
    assert in_memory_retrieval.source_leaves == reopened_retrieval.source_leaves
    assert in_memory_retrieval.returned_text_by_evidence_id == (
        reopened_retrieval.returned_text_by_evidence_id
    )


def test_corrective_retrieval_can_exclude_already_admitted_documents(
    tmp_path: Path,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    shutil.copyfile(SOURCE, store.inbox / "first.pdf")
    app.process_inbox(run_id="inbox:corrective-exclusion-first")
    (store.inbox / "second.pdf").write_bytes(
        SOURCE.read_bytes() + b"\n% distinct corrective source\n"
    )
    app.process_inbox(run_id="inbox:corrective-exclusion-second")
    snapshot = store.active_snapshot()
    assert snapshot is not None
    provider = LocalLibraryProvider(
        snapshot,
        top_k=4,
        profile=RAGI_PARAGRAPH_REQUIREMENT_WAVE_PROFILE,
        paragraph_bundles=store.load_paragraph_bundles(snapshot),
        index_cache=LocalLibraryIndexCache(
            persistent_root=store.root / "indexes" / "corrective-exclusion"
        ),
        question_requirement_plan=_SingleRequirementPlanner().plan(
            user_query="What is the synthetic source entry?"
        ),
    )
    excluded_document_id = snapshot.documents[0].document_id

    observation = provider.retrieve_excluding(
        "policy reconstruction",
        generation=snapshot.generation,
        excluded_document_ids=frozenset({excluded_document_id}),
    )

    assert observation.source_leaves
    assert {source.document_id for source in observation.source_leaves} == {
        snapshot.documents[1].document_id
    }
    assert observation.diagnostics["paragraph_query_lanes"] == ["policy reconstruction"]


def test_document_append_does_not_reopen_authenticated_paragraph_artifacts(
    tmp_path: Path,
    monkeypatch,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    shutil.copyfile(SOURCE, store.inbox / "first.pdf")
    app.process_inbox(run_id="inbox:incremental-authenticated-first")
    predecessor = store.active_snapshot()
    assert predecessor is not None
    retained_paths = {
        (store.root / relative).resolve()
        for reference in predecessor.paragraph_artifacts
        for relative in (
            reference.structure_relative_path,
            reference.bundle_relative_path,
        )
    }
    second_payload = SOURCE.read_bytes() + b"\n% another incremental document\n"
    original_read_bytes = Path.read_bytes

    def reject_retained_paragraph_read(path: Path) -> bytes:
        if path.resolve() in retained_paths:
            raise AssertionError("an authenticated retained paragraph artifact was reopened")
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", reject_retained_paragraph_read)
    (store.inbox / "second.pdf").write_bytes(second_payload)

    report = app.process_inbox(run_id="inbox:incremental-authenticated-second")

    assert report.ingested_count == 1
    successor = store.active_snapshot()
    assert successor is not None
    assert len(successor.documents) == 2


def test_restarted_store_rejects_a_tampered_retained_paragraph_bundle(
    tmp_path: Path,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    shutil.copyfile(SOURCE, store.inbox / "first.pdf")
    app.process_inbox(run_id="inbox:incremental-tamper-first")
    predecessor = store.active_snapshot()
    assert predecessor is not None
    retained_document_id = predecessor.documents[0].document_id
    (store.inbox / "second.pdf").write_bytes(
        SOURCE.read_bytes() + b"\n% incremental tamper successor\n"
    )
    app.process_inbox(run_id="inbox:incremental-tamper-second")
    successor = store.active_snapshot()
    assert successor is not None
    retained_reference = next(
        item for item in successor.paragraph_artifacts if item.document_id == retained_document_id
    )
    (store.root / retained_reference.bundle_relative_path).write_bytes(b'{"tampered":true}\n')

    restarted = DocumentLibraryStore(store.root)
    with pytest.raises(ValueError, match="bundle artifact digest is invalid"):
        restarted.active_snapshot()


def test_authenticated_active_snapshot_reuses_parsed_paragraph_bundles(
    tmp_path: Path,
    monkeypatch,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    shutil.copyfile(SOURCE, store.inbox / "paragraph-cache.pdf")
    app.process_inbox(run_id="inbox:paragraph-cache")
    fresh_store = DocumentLibraryStore(store.root)
    snapshot = fresh_store.active_snapshot()
    assert snapshot is not None

    def reject_reparse(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("authenticated paragraph bundles were parsed again")

    monkeypatch.setattr(fresh_store, "_verify_paragraph_artifacts", reject_reparse)
    first = fresh_store.load_paragraph_bundles(snapshot)
    second = fresh_store.load_paragraph_bundles(snapshot)

    assert first
    assert first is second


def test_scoped_paragraph_bundle_load_verifies_only_requested_documents(tmp_path: Path) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    shutil.copyfile(SOURCE, store.inbox / "sluice-record.pdf")
    app.process_inbox(run_id="inbox:sluice-record")
    (store.inbox / "parking-record.pdf").write_bytes(SOURCE.read_bytes() + b"\n% second document\n")
    app.process_inbox(run_id="inbox:parking-record")
    snapshot = store.active_snapshot()
    assert snapshot is not None
    chosen, omitted = snapshot.paragraph_artifacts
    expected, _ = store.load_paragraph_bundles(snapshot)
    store.release_paragraph_bundle_cache(snapshot)
    (store.root / omitted.bundle_relative_path).write_bytes(b'{"tampered":true}\n')

    assert store.load_paragraph_bundles(
        snapshot, document_ids=frozenset({chosen.document_id}),
    ) == (expected,)
    with pytest.raises(ValueError, match="bundle artifact digest is invalid"):
        store.load_paragraph_bundles(snapshot)
    with pytest.raises(ValueError, match="bundle artifact digest is invalid"):
        store.load_paragraph_bundles(snapshot, document_ids=frozenset({omitted.document_id}))


def test_file_backed_representation_catalogue_hydrates_only_selected_artifacts(
    tmp_path: Path,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    shutil.copyfile(SOURCE, store.inbox / "bounded-representations.pdf")
    app.process_inbox(run_id="inbox:bounded-representations")
    snapshot = store.active_snapshot()
    assert snapshot is not None
    bundles = store.load_paragraph_bundles(snapshot)
    expected = {
        artifact.reference.representation_id: artifact
        for bundle in bundles
        for artifact in (*bundle.children, *bundle.parents)
    }

    catalogue = FileBackedRepresentationCatalogue(
        root=store.root,
        references=snapshot.paragraph_artifacts,
        bundles=bundles,
        source_order_by_leaf_id={leaf.leaf_id: leaf.source_order for leaf in snapshot.leaves},
        document_id_by_leaf_id={leaf.leaf_id: leaf.document_id for leaf in snapshot.leaves},
        maximum_cached_artifacts=2,
    )

    assert len(catalogue) == len(expected)
    assert catalogue.cached_artifact_count == 0
    selected_ids = tuple(expected)[:3]
    assert tuple(catalogue[item] for item in selected_ids) == tuple(
        expected[item] for item in selected_ids
    )
    assert catalogue.cached_artifact_count == 2
    assert selected_ids[0] in tuple(
        catalogue.representation_ids_for_document(snapshot.documents[0].document_id)
    )
    assert catalogue.cached_artifact_count == 2
    assert set(catalogue.parents) == {
        parent.reference.representation_id for bundle in bundles for parent in bundle.parents
    }


def test_file_backed_paragraph_retrieval_matches_in_memory_retrieval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    shutil.copyfile(SOURCE, store.inbox / "retrieval-equivalence.pdf")
    app.process_inbox(run_id="inbox:retrieval-equivalence")
    snapshot = store.active_snapshot()
    assert snapshot is not None
    bundles = store.load_paragraph_bundles(snapshot)
    catalogue = FileBackedRepresentationCatalogue(
        root=store.root,
        references=snapshot.paragraph_artifacts,
        bundles=bundles,
        source_order_by_leaf_id={leaf.leaf_id: leaf.source_order for leaf in snapshot.leaves},
        document_id_by_leaf_id={leaf.leaf_id: leaf.document_id for leaf in snapshot.leaves},
        maximum_cached_artifacts=8,
    )
    expected_provider = LocalLibraryProvider(
        snapshot,
        top_k=5,
        profile=RAGI_PARAGRAPH_CHILD_PARENT_PROFILE,
        paragraph_bundles=bundles,
    )
    expected = expected_provider.retrieve(
        "What evidence is described?", generation=snapshot.generation
    )
    from super_rag.library import provider as provider_module

    def reject_full_reconstruction(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("file-backed paragraph retrieval reconstructed every source leaf")

    monkeypatch.setattr(
        provider_module,
        "reconstruct_retrieval_evidence",
        reject_full_reconstruction,
    )
    actual_provider = LocalLibraryProvider(
        snapshot,
        top_k=5,
        profile=RAGI_PARAGRAPH_CHILD_PARENT_PROFILE,
        representation_catalogue=catalogue,
    )

    actual = actual_provider.retrieve("What evidence is described?", generation=snapshot.generation)

    assert actual.source_leaves == expected.source_leaves
    assert actual.answer_text == expected.answer_text
    assert actual.returned_text_by_evidence_id == expected.returned_text_by_evidence_id
    assert actual.retrieval_context == expected.retrieval_context
    assert actual.candidate_source_leaf_ids == expected.candidate_source_leaf_ids
    assert actual.candidate_representation_id_by_source_leaf_id == (
        expected.candidate_representation_id_by_source_leaf_id
    )
    assert catalogue.cached_artifact_count <= 8


def test_paragraph_authentication_uses_raw_digest_and_retains_validated_lineage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    shutil.copyfile(SOURCE, store.inbox / "paragraph-runtime.pdf")
    app.process_inbox(run_id="inbox:paragraph-runtime")
    snapshot = store.active_snapshot()
    assert snapshot is not None
    restarted = DocumentLibraryStore(store.root)

    def reject_duplicate_json_decode(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("paragraph digest validation decoded the complete JSON value")

    monkeypatch.setattr(library_store.json, "loads", reject_duplicate_json_decode)
    bundles = restarted._verify_paragraph_artifacts(snapshot)

    artifact = bundles[0].children[0]
    assert artifact.mapping_digest is not None
    assert artifact.source_element_ids
    assert artifact.page_indexes
    assert artifact.text_mappings
    assert artifact.source_element_lengths
    assert artifact.upstream_artifact_digests


def test_active_body_closure_captures_complete_corpus_without_executable_reports(
    tmp_path: Path,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    shutil.copyfile(SOURCE, store.inbox / "policy-note.pdf")
    app.process_inbox(run_id="inbox:closure")

    closure = build_active_body_closure(store.root)

    roles = [item.role for item in closure.files]
    assert roles.count(KnowledgeBodyFileRole.corpus_pointer) == 1
    assert roles.count(KnowledgeBodyFileRole.corpus_generation) == 1
    assert roles.count(KnowledgeBodyFileRole.source_original) == 1
    assert roles.count(KnowledgeBodyFileRole.ingestion_receipt) == 1
    assert KnowledgeBodyFileRole.document_artifact in roles
    assert KnowledgeBodyFileRole.paragraph_artifact in roles
    assert KnowledgeBodyFileRole.citation_projection in roles
    assert all(not item.relative_path.startswith("runs/") for item in closure.files)
    assert next(store.inbox_runs.glob("*.json")).is_file()
    assert KnowledgeBodyExclusionReason.executable_report in {
        item.reason for item in closure.intentional_exclusions
    }


def test_active_generation_metadata_streams_v5_without_loading_snapshot(
    tmp_path: Path,
    monkeypatch,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor(run_scoped=True))
    shutil.copyfile(SOURCE, store.inbox / "metadata.pdf")
    app.process_inbox(run_id="inbox:metadata")
    expected = store.active_snapshot()
    assert expected is not None

    def reject_snapshot_load(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("generation metadata loaded the complete snapshot")

    monkeypatch.setattr(store, "load_snapshot", reject_snapshot_load)
    metadata = store.active_generation_metadata()

    assert metadata is not None
    assert metadata.generation == expected.generation
    assert metadata.documents == expected.documents
    assert metadata.paragraph_artifacts == expected.paragraph_artifacts
    assert metadata.source_leaf_count == len(expected.leaves)

    reopened = DocumentLibraryStore(store.root)

    def reject_corpus_reopen(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("runtime metadata reopened the complete corpus")

    monkeypatch.setattr(reopened, "load_snapshot", reject_corpus_reopen)
    monkeypatch.setattr(reopened, "_read_legacy_active_metadata", reject_corpus_reopen)
    cached = reopened.active_generation_metadata()

    assert cached == metadata


def test_declared_regional_languages_reopen_for_first_and_appended_documents(
    tmp_path: Path,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor(run_scoped=True))
    first = store.inbox / "first.pdf"
    shutil.copyfile(SOURCE, first)
    report = app.process_document(first, run_id="inbox:spanish", declared_language=" ES-CO ")
    assert report.ingested_count == 1
    assert report.receipts[0].declared_language == " ES-CO "
    predecessor = DocumentLibraryStore(store.root).active_snapshot()
    assert predecessor is not None
    first_reference, = predecessor.paragraph_artifacts
    assert first_reference.declared_language == "es"

    second = store.inbox / "second.pdf"
    second.write_bytes(SOURCE.read_bytes() + b"\n% distinct document\n")
    report = app.process_document(second, run_id="inbox:portuguese", declared_language="pt-BR")
    assert report.ingested_count == 1
    reopened = DocumentLibraryStore(store.root)
    successor = reopened.active_snapshot()
    assert successor is not None
    assert first_reference in successor.paragraph_artifacts
    assert {item.declared_language for item in successor.paragraph_artifacts} == {"es", "pt"}
    assert {item.declared_language for item in reopened.load_paragraph_bundles(successor)} == {"es", "pt"}


def test_second_document_publishes_bounded_corpus_and_citation_appends(
    tmp_path: Path,
    monkeypatch,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor(run_scoped=True))
    shutil.copyfile(SOURCE, store.inbox / "first.pdf")
    app.process_inbox(run_id="inbox:bounded-first")
    predecessor = store.active_generation_metadata()
    assert predecessor is not None

    def reject_full_snapshot(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("document append loaded a complete corpus snapshot")

    monkeypatch.setattr(store, "load_snapshot", reject_full_snapshot)
    (store.inbox / "second.pdf").write_bytes(SOURCE.read_bytes() + b"\n% second\n")
    report = app.process_inbox(run_id="inbox:bounded-second")
    successor = store.active_generation_metadata()

    assert report.ingested_count == 1
    assert successor is not None
    successor_path = store._snapshot_path(successor.generation.generation_id)
    successor_payload = json.loads(successor_path.read_bytes())
    assert successor_path.stat().st_size < 100_000
    assert len(successor_payload["added_leaves"]) < len(successor_payload["documents"]) * 100
    assert successor_payload["schema_version"] == "super-rag-library-corpus-append.v1"
    citation_manifest = json.loads(
        store.citation_projection_manifest_path(successor.generation.generation_id).read_bytes()
    )
    assert citation_manifest["schema_version"] == "super-rag-citation-projection-manifest.v2"
    assert citation_manifest["predecessor_generation_id"] == (predecessor.generation.generation_id)
    assert successor.source_leaf_count == (
        predecessor.source_leaf_count + len(successor_payload["added_leaves"])
    )


def test_incremental_document_appends_reuse_previously_authenticated_files(
    tmp_path: Path,
    monkeypatch,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor(run_scoped=True))
    shutil.copyfile(SOURCE, store.inbox / "first.pdf")
    app.process_inbox(run_id="inbox:first")
    base = build_active_body_closure(store.root)
    base_snapshot = store.active_snapshot()
    assert base_snapshot is not None

    (store.inbox / "second.pdf").write_bytes(SOURCE.read_bytes() + b"\n")
    app.process_inbox(run_id="inbox:second")
    (store.inbox / "third.pdf").write_bytes(SOURCE.read_bytes() + b"\n\n")
    app.process_inbox(run_id="inbox:third")

    original_inventory = knowledge_body_module._inventory_file
    original_safe_read = knowledge_body_module._safe_read_bytes
    original_safe_relative = knowledge_body_module._safe_regular_relative
    base_paths = {item.relative_path for item in base.files}
    reusable_base_paths = {
        item.relative_path
        for item in base.files
        if item.role
        in {
            KnowledgeBodyFileRole.document_artifact,
            KnowledgeBodyFileRole.source_original,
            KnowledgeBodyFileRole.hierarchical_document,
        }
    }
    prior_snapshot_path = store._snapshot_path(base_snapshot.generation.generation_id).resolve()

    def reject_reauthentication(root, relative, role):  # type: ignore[no-untyped-def]
        if relative in base_paths and relative != "corpus/ACTIVE.json":
            raise AssertionError(f"old authenticated file was reopened: {relative}")
        return original_inventory(root, relative, role)

    def reject_prior_snapshot_read(path, *, maximum):  # type: ignore[no-untyped-def]
        if path.resolve() == prior_snapshot_path:
            raise AssertionError("prior corpus snapshot was reopened")
        return original_safe_read(path, maximum=maximum)

    def reject_old_file_metadata(root, path):  # type: ignore[no-untyped-def]
        relative = path.absolute().relative_to(root.absolute()).as_posix()
        if relative in reusable_base_paths:
            raise AssertionError(f"old authenticated file was restated: {relative}")
        return original_safe_relative(root, path)

    monkeypatch.setattr(knowledge_body_module, "_inventory_file", reject_reauthentication)
    monkeypatch.setattr(knowledge_body_module, "_safe_read_bytes", reject_prior_snapshot_read)
    monkeypatch.setattr(
        knowledge_body_module,
        "_safe_regular_relative",
        reject_old_file_metadata,
    )
    incremental = build_incremental_document_append_closure(
        store.root,
        base_closure=base,
        document_store=store,
        base_generation_id=base_snapshot.generation.generation_id,
        base_documents=base_snapshot.documents,
    )
    monkeypatch.setattr(knowledge_body_module, "_inventory_file", original_inventory)
    monkeypatch.setattr(knowledge_body_module, "_safe_read_bytes", original_safe_read)
    monkeypatch.setattr(
        knowledge_body_module,
        "_safe_regular_relative",
        original_safe_relative,
    )

    assert incremental == build_active_body_closure(store.root)


def test_live_document_append_advances_pointer_without_full_body_scan(
    tmp_path: Path,
    monkeypatch,
) -> None:
    bodies = KnowledgeBodyStore(tmp_path / "application")
    bodies.active_body_root.mkdir(parents=True)
    empty = build_active_body_closure(bodies.active_body_root)
    pointer = make_active_pointer(
        body_id=new_body_id(),
        working_instance_id=new_body_instance_id(),
        active_epoch=1,
        mutation_sequence=0,
        component_roots=empty.component_roots,
        body_root_digest=empty.root_digest,
        activated_at="2026-08-30T08:00:00Z",
    )
    bodies.bootstrap_active_pointer(pointer)
    store = DocumentLibraryStore(bodies.active_body_root)
    app = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(run_scoped=True),
        now=_Clock(),
    )
    app.initialize()
    source = store.inbox / "first.pdf"
    shutil.copyfile(SOURCE, source)

    def reject_full_scan(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("append-only publication performed a full body scan")

    monkeypatch.setattr(
        knowledge_body_module,
        "build_active_body_closure",
        reject_full_scan,
    )
    report = app.process_document(source, run_id="inbox:incremental")
    second = store.inbox / "second.pdf"
    second.write_bytes(SOURCE.read_bytes() + b"\n% second append\n")
    second_report = app.process_document(second, run_id="inbox:incremental-second")

    assert report.ingested_count == 1
    assert second_report.ingested_count == 1
    successor = bodies.read_active_pointer()
    assert successor is not None
    assert successor.mutation_sequence == 2
    assert successor.root_scheme.value == "ragi-merkle-treap-closure.v2"
    cached = bodies.read_active_merkle_cache(successor)
    assert cached is not None
    assert cached.body_root_digest == successor.body_root_digest
    audited = build_active_body_closure(
        bodies.active_body_root,
        root_scheme=successor.root_scheme,
    )
    assert audited.component_roots == successor.component_roots
    assert audited.root_digest == successor.body_root_digest


def test_document_append_fails_closed_without_incremental_inventory(
    tmp_path: Path,
    monkeypatch,
) -> None:
    bodies = KnowledgeBodyStore(tmp_path / "application")
    bodies.active_body_root.mkdir(parents=True)
    empty = build_active_body_closure(bodies.active_body_root)
    pointer = make_active_pointer(
        body_id=new_body_id(),
        working_instance_id=new_body_instance_id(),
        active_epoch=1,
        mutation_sequence=0,
        component_roots=empty.component_roots,
        body_root_digest=empty.root_digest,
        activated_at="2026-08-30T08:00:00Z",
    )
    bodies.bootstrap_active_pointer(pointer)
    bodies.active_closure_cache_path.unlink()
    store = DocumentLibraryStore(bodies.active_body_root)
    app = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(run_scoped=True),
        now=_Clock(),
    )
    app.initialize()
    source = store.inbox / "first.pdf"
    shutil.copyfile(SOURCE, source)
    original_build = knowledge_body_module.build_active_body_closure
    full_scans = 0

    def count_full_scan(*args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal full_scans
        full_scans += 1
        return original_build(*args, **kwargs)

    monkeypatch.setattr(
        knowledge_body_module,
        "build_active_body_closure",
        count_full_scan,
    )
    with pytest.raises(ValueError, match="trusted legacy closure cache is unavailable"):
        app.process_document(source, run_id="inbox:missing-incremental-inventory")

    assert full_scans == 0
    assert bodies.read_active_pointer() == pointer


def test_document_append_success_does_not_depend_on_closure_cache_write(
    tmp_path: Path,
    monkeypatch,
) -> None:
    bodies = KnowledgeBodyStore(tmp_path / "application")
    bodies.active_body_root.mkdir(parents=True)
    empty = build_active_body_closure(bodies.active_body_root)
    pointer = make_active_pointer(
        body_id=new_body_id(),
        working_instance_id=new_body_instance_id(),
        active_epoch=1,
        mutation_sequence=0,
        component_roots=empty.component_roots,
        body_root_digest=empty.root_digest,
        activated_at="2026-08-30T08:00:00Z",
    )
    bodies.bootstrap_active_pointer(pointer)
    store = DocumentLibraryStore(bodies.active_body_root)
    app = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(run_scoped=True),
        now=_Clock(),
    )
    app.initialize()
    source = store.inbox / "first.pdf"
    shutil.copyfile(SOURCE, source)

    def reject_cache_write(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise OSError("simulated cache write failure")

    monkeypatch.setattr(
        KnowledgeBodyStore,
        "_write_active_merkle_cache",
        reject_cache_write,
    )
    report = app.process_document(source, run_id="inbox:cache-write-failure")

    assert report.ingested_count == 1
    successor = bodies.read_active_pointer()
    assert successor is not None
    assert successor.mutation_sequence == 1
    assert bodies.read_active_closure_cache(successor) is None


@pytest.mark.parametrize("earlier_layout", [True, False])
def test_reimport_preserves_the_original_observation_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, earlier_layout: bool,
) -> None:
    from dataclasses import replace

    from super_rag.ingestion.observation_files import GROUP, read_group
    from super_rag.library import store as storage

    originals = {p.name: p.read_bytes() for p in GOLDEN.glob("observation-*.json")}

    class Recorded(_FixtureReconstructor):
        def reconstruct(self, *args, **kwargs):
            doc = super().reconstruct(*args, **kwargs)
            return replace(doc, artifact_payloads={
                **doc.artifact_payloads, **{Path(k).stem: v for k, v in originals.items()},
            })

    store, app = _application(tmp_path, Recorded())
    with monkeypatch.context() as m:
        if earlier_layout:
            m.setattr(storage, "group_observations", lambda values: values)
        shutil.copyfile(SOURCE, store.inbox / "paper.pdf")
        assert app.process_inbox(run_id="inbox:initial").ingested_count == 1
    first = store.active_snapshot()
    assert first
    directory = store.root / first.documents[0].artifact_directory
    if earlier_layout:
        assert not (directory / GROUP).exists()
        assert {p.name: p.read_bytes() for p in directory.glob("observation-*.json")} == originals
    else:
        assert read_group(directory) == originals
        assert not list(directory.glob("observation-*.json"))
    before = {p.name: (p.stat().st_ino, p.read_bytes()) for p in directory.iterdir()}
    store.deactivate_snapshot(expected_active_generation_id=first.generation.generation_id)
    shutil.copyfile(SOURCE, store.inbox / "paper.pdf")
    assert app.process_inbox(run_id="inbox:again").ingested_count == 1
    after = store.active_snapshot()
    assert after and after.documents[0].artifact_directory == first.documents[0].artifact_directory
    assert before == {p.name: (p.stat().st_ino, p.read_bytes()) for p in directory.iterdir()}
    assert [line.text for line in after.leaves] == [line.text for line in first.leaves]


def test_reset_corpus_can_reingest_the_same_pdf_with_new_run_artifacts(
    tmp_path: Path,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor(run_scoped=True))
    shutil.copyfile(SOURCE, store.inbox / "first-run.pdf")
    first = app.process_inbox(run_id="inbox:first-run")
    first_snapshot = store.active_snapshot()
    assert first_snapshot is not None
    first_artifact_directory = first_snapshot.documents[0].artifact_directory

    store.deactivate_snapshot(expected_active_generation_id=first_snapshot.generation.generation_id)
    shutil.copyfile(SOURCE, store.inbox / "second-run.pdf")
    second = app.process_inbox(run_id="inbox:second-run")
    second_snapshot = store.active_snapshot()

    assert first.ingested_count == 1
    assert second.ingested_count == 1
    assert second_snapshot is not None
    assert second_snapshot.documents[0].artifact_directory != first_artifact_directory
    assert (store.root / first_artifact_directory / "document-ir.json").is_file()
    assert (
        store.root / second_snapshot.documents[0].artifact_directory / "document-ir.json"
    ).is_file()


def test_document_withdrawal_publishes_a_verified_successor_and_retains_history(
    tmp_path: Path,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    shutil.copyfile(SOURCE, store.inbox / "first.pdf")
    (store.inbox / "second.pdf").write_bytes(
        SOURCE.read_bytes() + b"\n% distinct document for withdrawal\n"
    )
    app.process_inbox(run_id="inbox:withdrawal-fixture")
    predecessor = store.active_snapshot()
    assert predecessor is not None and len(predecessor.documents) == 2
    removed = predecessor.documents[0]
    retained = predecessor.documents[1]

    with store.mutation_lock(actor="test-document-withdrawal"):
        successor = store.remove_document(
            removed.document_id,
            updated_at="2026-07-28T13:00:00Z",
        )

    assert successor is not None
    assert successor.generation.activation_sequence == (
        predecessor.generation.activation_sequence + 1
    )
    assert tuple(item.document_id for item in successor.documents) == (retained.document_id,)
    assert {leaf.document_id for leaf in successor.leaves} == {retained.document_id}
    assert {leaf.generation_id for leaf in successor.leaves} == {successor.generation.generation_id}
    assert {item.document_id for item in successor.paragraph_artifacts} == {retained.document_id}
    assert store.active_snapshot() == successor
    assert store.load_snapshot(predecessor.generation.generation_id) == predecessor
    assert not store.contains_raw_digest(removed.raw_digest)


def test_withdrawing_final_document_deactivates_corpus_without_deleting_history(
    tmp_path: Path,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    shutil.copyfile(SOURCE, store.inbox / "only.pdf")
    app.process_inbox(run_id="inbox:single-withdrawal-fixture")
    predecessor = store.active_snapshot()
    assert predecessor is not None

    with store.mutation_lock(actor="test-final-document-withdrawal"):
        successor = store.remove_document(
            predecessor.documents[0].document_id,
            updated_at="2026-07-28T13:00:00Z",
        )

    assert successor is None
    assert store.active_snapshot() is None
    assert store.load_snapshot(predecessor.generation.generation_id) == predecessor


def test_document_withdrawal_rejects_an_unknown_document_without_changing_active_corpus(
    tmp_path: Path,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    shutil.copyfile(SOURCE, store.inbox / "only.pdf")
    app.process_inbox(run_id="inbox:unknown-withdrawal-fixture")
    predecessor = store.active_snapshot()
    assert predecessor is not None

    with store.mutation_lock(actor="test-unknown-document-withdrawal"):
        with pytest.raises(KeyError, match="document:not-present"):
            store.remove_document(
                "document:not-present",
                updated_at="2026-07-28T13:00:00Z",
            )

    assert store.active_snapshot() == predecessor


def test_document_withdrawal_reactivates_an_identical_prior_generation(
    tmp_path: Path,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    shutil.copyfile(SOURCE, store.inbox / "first.pdf")
    app.process_inbox(run_id="inbox:prior-generation")
    first_generation = store.active_snapshot()
    assert first_generation is not None
    (store.inbox / "second.pdf").write_bytes(
        SOURCE.read_bytes() + b"\n% later document to withdraw\n"
    )
    app.process_inbox(run_id="inbox:successor-generation")
    two_document_generation = store.active_snapshot()
    assert two_document_generation is not None
    added_document = next(
        document
        for document in two_document_generation.documents
        if document.document_id not in {item.document_id for item in first_generation.documents}
    )

    with store.mutation_lock(actor="test-prior-generation-reactivation"):
        restored = store.remove_document(
            added_document.document_id,
            updated_at="2026-07-28T13:00:00Z",
        )

    assert restored == first_generation
    assert store.active_snapshot() == first_generation
    assert store.load_snapshot(two_document_generation.generation.generation_id) == (
        two_document_generation
    )


def test_table_routed_paragraph_keeps_its_exact_paragraph_source_binding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = DocumentIR.model_validate_json((GOLDEN / "document-ir.json").read_bytes())
    routed = next(
        element for element in original.elements if element.element_type == ElementType.paragraph
    )
    monkeypatch.setattr(
        "super_rag.library.store.derive_table_routing",
        lambda _document_ir: TableRoutingDerivation(
            element_contexts={routed.element_id: ("Table 12.1", "row label", "column label")},
            composite_cells=(),
        ),
    )
    store, app = _application(tmp_path, _FixtureReconstructor())
    source = store.inbox / "table-routed-paragraph.pdf"
    shutil.copyfile(SOURCE, source)

    report = app.process_document(source, run_id="inbox:table-routed-paragraph")

    assert report.ingested_count == 1
    snapshot = store.active_snapshot()
    assert snapshot is not None
    routed_leaf = next(leaf for leaf in snapshot.leaves if leaf.element_ids == (routed.element_id,))
    assert routed_leaf.modality == "table_cell"
    assert routed_leaf.routing_context == ("Table 12.1", "row label", "column label")
    bundle = store.load_paragraph_bundles(snapshot)[0]
    assert any(routed_leaf.leaf_id in child.reference.source_leaf_ids for child in bundle.children)


def test_progress_callback_failure_does_not_change_successful_document_admission(
    tmp_path: Path,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    source = store.inbox / "progress-failure.pdf"
    shutil.copyfile(SOURCE, source)

    def fail_progress(_update: object) -> None:
        raise OSError("progress sink unavailable")

    report = app.process_document(
        source,
        run_id="inbox:progress-failure",
        progress=fail_progress,
    )

    assert report.ingested_count == 1
    assert store.active_snapshot() is not None


def test_successful_document_report_reuses_published_generation_without_reauthentication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    source = store.inbox / "single-authentication.pdf"
    shutil.copyfile(SOURCE, source)
    active_snapshot = store.active_snapshot
    reads = 0

    def counted_active_snapshot():
        nonlocal reads
        reads += 1
        return active_snapshot()

    monkeypatch.setattr(store, "active_snapshot", counted_active_snapshot)

    report = app.process_document(source, run_id="inbox:single-authentication")

    assert report.ingested_count == 1
    assert report.active_generation_id == report.receipts[0].corpus_generation_id
    assert reads == 0


def test_document_progress_reports_durable_finalization_boundaries(tmp_path: Path) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    source = store.inbox / "progress-stages.pdf"
    shutil.copyfile(SOURCE, source)
    updates: list[DocumentPreparationUpdate] = []

    report = app.process_document(
        source,
        run_id="inbox:progress-stages",
        progress=updates.append,
    )

    assert report.ingested_count == 1
    assert [update.stage.value for update in updates[-7:]] == [
        "publishing_corpus",
        "publishing_corpus",
        "saving_original",
        "saving_original",
        "recording_ingestion",
        "recording_ingestion",
        "finalizing_ingestion",
    ]
    assert [(update.completed_units, update.total_units) for update in updates[-7:]] == [
        (0, 1),
        (1, 1),
        (0, 1),
        (1, 1),
        (0, 1),
        (1, 1),
        (0, 1),
    ]


def test_authoritative_dated_filename_cannot_raise_authority_or_supply_time(
    tmp_path: Path,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    source = store.inbox / "OFFICIAL-POLICY-PUBLISHED-2026-07-30.pdf"
    shutil.copyfile(SOURCE, source)

    app.process_document(source, run_id="inbox:misleading-name")

    snapshot = store.active_snapshot()
    assert snapshot is not None
    assert snapshot.documents[0].source_authority == SourceAuthority.secondary
    assert snapshot.documents[0].authority_basis == SourceAuthorityBasis.local_unassessed
    assert snapshot.documents[0].published_at is None
    assert snapshot.documents[0].effective_from is None
    assert snapshot.documents[0].effective_until is None
    assert snapshot.documents[0].source_series_id is None
    assert snapshot.documents[0].replaces_document_id is None
    assert snapshot.documents[0].lineage_basis is None


def test_registered_replacement_lineage_survives_publication_and_rehydration(
    tmp_path: Path,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    root_source = store.inbox / "policy-v1.pdf"
    successor_source = store.inbox / "policy-v2.pdf"
    shutil.copyfile(SOURCE, root_source)

    app.process_document(
        root_source,
        run_id="inbox:lineage-root",
        source_series_id="series:retention-policy",
        lineage_basis=DocumentLineageBasis.operator_registered,
    )
    root_snapshot = store.active_snapshot()
    assert root_snapshot is not None
    root_id = root_snapshot.documents[0].document_id
    successor_source.write_bytes(SOURCE.read_bytes() + b"\n% successor fixture\n")
    app.process_document(
        successor_source,
        run_id="inbox:lineage-successor",
        source_series_id="series:retention-policy",
        replaces_document_id=root_id,
        lineage_basis=DocumentLineageBasis.verified_registry,
    )

    snapshot = store.active_snapshot()
    assert snapshot is not None
    successor = next(document for document in snapshot.documents if document.document_id != root_id)
    assert successor.source_series_id == "series:retention-policy"
    assert successor.replaces_document_id == root_id
    policies = LocalLibraryProvider(snapshot).current_source_states(
        tenant_scope="public",
        access_scope=("public",),
    )
    successor_policies = [
        state.source_policy
        for state in policies.values()
        if state.source_leaf.document_id == successor.document_id
    ]
    assert successor_policies
    assert all(
        policy.source_series_id == "series:retention-policy"
        and policy.replaces_document_id == root_id
        and policy.lineage_basis == DocumentLineageBasis.verified_registry
        for policy in successor_policies
    )

    cyclic = snapshot.model_dump(mode="json")
    root_payload = next(
        document for document in cyclic["documents"] if document["document_id"] == root_id
    )
    root_payload["replaces_document_id"] = successor.document_id
    with pytest.raises(ValueError, match="replacement graph contains a cycle"):
        CorpusSnapshot.model_validate(cyclic)


def test_invalid_replacement_targets_fail_before_artifact_publication(
    tmp_path: Path,
) -> None:
    unknown_store, unknown_app = _application(tmp_path / "unknown", _FixtureReconstructor())
    unknown_source = unknown_store.inbox / "unknown-target.pdf"
    shutil.copyfile(SOURCE, unknown_source)
    unknown_report = unknown_app.process_document(
        unknown_source,
        run_id="inbox:unknown-target",
        source_series_id="series:policy",
        replaces_document_id="document:not-in-corpus",
        lineage_basis=DocumentLineageBasis.operator_registered,
    )
    assert unknown_report.quarantined_count == 1
    assert unknown_report.receipts[0].reason is not None
    assert "outside the authenticated corpus" in unknown_report.receipts[0].reason
    assert not tuple(unknown_store.documents.iterdir())

    self_store, self_app = _application(tmp_path / "self", _FixtureReconstructor())
    self_source = self_store.inbox / "self-replacement.pdf"
    shutil.copyfile(SOURCE, self_source)
    raw_identity = hash_content(
        self_source.read_bytes(),
        domain=HashDomain.raw_bytes,
        canonicalization_version="raw-bytes.v1",
    )
    self_id = "document:library:" + raw_identity.digest.removeprefix("sha256:")[:40]
    self_report = self_app.process_document(
        self_source,
        run_id="inbox:self-target",
        source_series_id="series:policy",
        replaces_document_id=self_id,
        lineage_basis=DocumentLineageBasis.operator_registered,
    )
    assert self_report.quarantined_count == 1
    assert self_report.receipts[0].reason is not None
    assert "cannot replace itself" in self_report.receipts[0].reason
    assert not tuple(self_store.documents.iterdir())


def test_cross_series_multiple_root_and_forked_replacements_fail_closed(
    tmp_path: Path,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    root_source = store.inbox / "root.pdf"
    shutil.copyfile(SOURCE, root_source)
    app.process_document(
        root_source,
        run_id="inbox:root",
        source_series_id="series:a",
        lineage_basis=DocumentLineageBasis.operator_registered,
    )
    root_snapshot = store.active_snapshot()
    assert root_snapshot is not None
    root_id = root_snapshot.documents[0].document_id

    cross_source = store.inbox / "cross.pdf"
    cross_source.write_bytes(SOURCE.read_bytes() + b"\n% cross series\n")
    cross_report = app.process_document(
        cross_source,
        run_id="inbox:cross",
        source_series_id="series:b",
        replaces_document_id=root_id,
        lineage_basis=DocumentLineageBasis.operator_registered,
    )
    assert cross_report.quarantined_count == 1
    assert cross_report.receipts[0].reason is not None
    assert "another source series" in cross_report.receipts[0].reason

    second_root = store.inbox / "second-root.pdf"
    second_root.write_bytes(SOURCE.read_bytes() + b"\n% second root\n")
    root_report = app.process_document(
        second_root,
        run_id="inbox:second-root",
        source_series_id="series:a",
        lineage_basis=DocumentLineageBasis.operator_registered,
    )
    assert root_report.quarantined_count == 1
    assert root_report.receipts[0].reason is not None
    assert "exactly one root" in root_report.receipts[0].reason

    successor_source = store.inbox / "successor.pdf"
    successor_source.write_bytes(SOURCE.read_bytes() + b"\n% successor\n")
    successor_report = app.process_document(
        successor_source,
        run_id="inbox:successor",
        source_series_id="series:a",
        replaces_document_id=root_id,
        lineage_basis=DocumentLineageBasis.operator_registered,
    )
    assert successor_report.ingested_count == 1

    fork_source = store.inbox / "fork.pdf"
    fork_source.write_bytes(SOURCE.read_bytes() + b"\n% fork\n")
    fork_report = app.process_document(
        fork_source,
        run_id="inbox:fork",
        source_series_id="series:a",
        replaces_document_id=root_id,
        lineage_basis=DocumentLineageBasis.operator_registered,
    )
    assert fork_report.quarantined_count == 1
    assert fork_report.receipts[0].reason is not None
    assert "multiple replacements" in fork_report.receipts[0].reason
    assert len(tuple(store.documents.iterdir())) == 2


def test_explicit_registered_authority_survives_publication_and_rehydration(
    tmp_path: Path,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    source = store.inbox / "registered-primary.pdf"
    shutil.copyfile(SOURCE, source)

    app.process_document(
        source,
        run_id="inbox:registered-primary",
        source_authority=SourceAuthority.primary,
        authority_basis=SourceAuthorityBasis.operator_registered,
    )

    snapshot = store.active_snapshot()
    assert snapshot is not None
    document = snapshot.documents[0]
    assert document.source_authority == SourceAuthority.primary
    assert document.authority_basis == SourceAuthorityBasis.operator_registered
    observation = LocalLibraryProvider(snapshot).retrieve(
        "synthetic source entry",
        generation=snapshot.generation,
    )
    assert {policy.source_authority for policy in observation.source_policy_records} == {
        SourceAuthority.primary
    }
    assert {policy.authority_basis for policy in observation.source_policy_records} == {
        SourceAuthorityBasis.operator_registered
    }


def test_explicit_temporal_metadata_survives_publication_and_rehydration(
    tmp_path: Path,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    source = store.inbox / "registered-times.pdf"
    shutil.copyfile(SOURCE, source)

    app.process_document(
        source,
        run_id="inbox:registered-times",
        published_at=datetime.fromisoformat("2025-01-01T05:30:00+05:30"),
        publication_time_basis=TemporalMetadataBasis.verified_registry,
        effective_from=datetime.fromisoformat("2025-02-01T01:00:00+01:00"),
        effective_until=datetime.fromisoformat("2026-02-01T01:00:00+01:00"),
        effective_time_basis=TemporalMetadataBasis.operator_registered,
    )

    snapshot = store.active_snapshot()
    assert snapshot is not None
    document = snapshot.documents[0]
    assert document.published_at == datetime(2025, 1, 1, tzinfo=UTC)
    assert document.effective_from == datetime(2025, 2, 1, tzinfo=UTC)
    assert document.effective_until == datetime(2026, 2, 1, tzinfo=UTC)
    assert document.ingested_at == "2026-07-28T10:00:01Z"
    assert document.model_dump(mode="json")["published_at"] == "2025-01-01T00:00:00Z"
    observation = LocalLibraryProvider(snapshot).retrieve(
        "synthetic source entry",
        generation=snapshot.generation,
    )
    assert observation.source_policy_records
    policy = observation.source_policy_records[0]
    assert policy.published_at == document.published_at
    assert policy.publication_time_basis == TemporalMetadataBasis.verified_registry
    assert policy.effective_from == document.effective_from
    assert policy.effective_until == document.effective_until
    assert policy.effective_time_basis == TemporalMetadataBasis.operator_registered


def test_contradictory_publication_registration_fails_before_publication(tmp_path: Path) -> None:
    from super_rag.library.publication import SourcePublication

    store, app = _application(tmp_path, _FixtureReconstructor())
    source = store.inbox / "registered.pdf"
    shutil.copyfile(SOURCE, source)
    report = app.process_document(
        source, published_at=datetime(2025, 1, 1, tzinfo=UTC),
        publication_time_basis=TemporalMetadataBasis.operator_registered,
        publication=SourcePublication.from_fields(published_at="2025-01-09T09:00Z"),
    )
    assert report.quarantined_count == 1
    assert "conflicts" in report.receipts[0].reason
    assert store.active_snapshot() is None


def test_invalid_temporal_metadata_fails_before_artifact_publication(
    tmp_path: Path,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    source = store.inbox / "missing-time-basis.pdf"
    shutil.copyfile(SOURCE, source)

    report = app.process_document(
        source,
        run_id="inbox:missing-time-basis",
        published_at=datetime(2025, 1, 1, tzinfo=UTC),
    )

    assert report.quarantined_count == 1
    assert report.receipts[0].reason is not None
    assert "publication time requires a provenance basis" in report.receipts[0].reason
    assert store.active_snapshot() is None
    assert not tuple(store.documents.iterdir())


def test_legacy_stored_document_loads_with_conservative_authority() -> None:
    document = StoredDocument.model_validate(
        {
            "raw_digest": "sha256:" + "a" * 64,
            "document_id": "document:legacy",
            "document_version": "v1",
            "original_name": "legacy.pdf",
            "artifact_directory": "filestore/documents/legacy",
            "reconstruction_id": "reconstruction:legacy",
            "ingested_at": "2026-01-01T00:00:00Z",
        }
    )

    assert document.source_authority == SourceAuthority.secondary
    assert document.authority_basis == SourceAuthorityBasis.local_unassessed


@pytest.mark.parametrize(
    ("schema_version", "tamper_fields", "message"),
    [
        (
            "super-rag-library-corpus.v1",
            {
                "source_authority": 2,
                "authority_basis": "operator_registered",
            },
            "v1 corpus snapshot cannot assign",
        ),
        (
            "super-rag-library-corpus.v2",
            {
                "published_at": "2025-01-01T00:00:00Z",
                "publication_time_basis": "operator_registered",
            },
            "v1 or v2 corpus snapshot cannot assign temporal metadata",
        ),
        (
            "super-rag-library-corpus.v3",
            {
                "source_series_id": "series:legacy-tamper",
                "lineage_basis": "operator_registered",
            },
            "v1, v2, or v3 corpus snapshot cannot assign document lineage",
        ),
    ],
)
def test_legacy_snapshot_keeps_its_original_digest_and_rejects_unhashed_governance(
    tmp_path: Path,
    schema_version: str,
    tamper_fields: dict[str, object],
    message: str,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    source = store.inbox / "legacy.pdf"
    shutil.copyfile(SOURCE, source)
    app.process_document(source, run_id="inbox:legacy-source")
    current = store.active_snapshot()
    assert current is not None

    legacy_documents = []
    for document in current.documents:
        payload = document.model_dump(mode="json")
        if schema_version == "super-rag-library-corpus.v1":
            payload.pop("source_authority")
            payload.pop("authority_basis")
        if schema_version in {
            "super-rag-library-corpus.v1",
            "super-rag-library-corpus.v2",
        }:
            payload.pop("published_at")
            payload.pop("publication_time_basis")
            payload.pop("effective_from")
            payload.pop("effective_until")
            payload.pop("effective_time_basis")
        payload.pop("source_series_id")
        payload.pop("replaces_document_id")
        payload.pop("lineage_basis")
        legacy_documents.append(payload)
    leaf_seeds = [
        leaf.model_dump(mode="json", exclude={"generation_id"}) for leaf in current.leaves
    ]
    root_digest = canonical_digest({"documents": legacy_documents, "leaves": leaf_seeds})
    generation_id = f"corpus-generation:{root_digest.removeprefix('sha256:')[:48]}"
    generation = {
        "schema_version": "super-rag.v1",
        "generation_id": generation_id,
        "manifest_digest": canonical_digest(
            {
                "generation_id": generation_id,
                "corpus_root_digest": root_digest,
                "activation_sequence": current.generation.activation_sequence,
                "document_digests": [item["raw_digest"] for item in legacy_documents],
            }
        ),
        "corpus_root_digest": root_digest,
        "activation_sequence": current.generation.activation_sequence,
    }
    legacy_payload = {
        "schema_version": schema_version,
        "generation": generation,
        "created_at": current.created_at,
        "documents": legacy_documents,
        "leaves": [{**seed, "generation_id": generation_id} for seed in leaf_seeds],
    }
    snapshot_path = store.corpus_generations / f"{generation_id.replace(':', '-')}.json"
    snapshot_path.write_bytes(canonical_json_bytes(legacy_payload))
    store.active_corpus_path.write_bytes(
        canonical_json_bytes(
            {
                "generation_id": generation_id,
                "snapshot_digest": canonical_digest(legacy_payload),
            }
        )
    )

    loaded = store.active_snapshot()

    assert loaded is not None
    assert loaded.schema_version == schema_version
    assert loaded.documents[0].source_authority == SourceAuthority.secondary
    assert loaded.documents[0].authority_basis == SourceAuthorityBasis.local_unassessed
    assert loaded.documents[0].published_at is None
    assert loaded.documents[0].effective_from is None
    assert loaded.documents[0].effective_until is None

    legacy_payload["documents"][0].update(tamper_fields)
    snapshot_path.write_bytes(canonical_json_bytes(legacy_payload))
    with pytest.raises(ValueError, match=message):
        store.active_snapshot()


def test_authority_governance_changes_the_corpus_identity(tmp_path: Path) -> None:
    default_store, default_app = _application(tmp_path / "default", _FixtureReconstructor())
    primary_store, primary_app = _application(tmp_path / "primary", _FixtureReconstructor())
    default_source = default_store.inbox / "same.pdf"
    primary_source = primary_store.inbox / "same.pdf"
    shutil.copyfile(SOURCE, default_source)
    shutil.copyfile(SOURCE, primary_source)

    default_app.process_document(default_source, run_id="inbox:default")
    primary_app.process_document(
        primary_source,
        run_id="inbox:primary",
        source_authority=SourceAuthority.primary,
        authority_basis=SourceAuthorityBasis.operator_registered,
    )
    default_snapshot = default_store.active_snapshot()
    primary_snapshot = primary_store.active_snapshot()

    assert default_snapshot is not None
    assert primary_snapshot is not None
    assert default_snapshot.generation.corpus_root_digest != (
        primary_snapshot.generation.corpus_root_digest
    )
    assert default_snapshot.generation.generation_id != (primary_snapshot.generation.generation_id)


def test_temporal_governance_changes_the_corpus_identity(tmp_path: Path) -> None:
    default_store, default_app = _application(tmp_path / "default-time", _FixtureReconstructor())
    dated_store, dated_app = _application(tmp_path / "dated", _FixtureReconstructor())
    shifted_store, shifted_app = _application(tmp_path / "shifted", _FixtureReconstructor())
    default_source = default_store.inbox / "same.pdf"
    dated_source = dated_store.inbox / "same.pdf"
    shifted_source = shifted_store.inbox / "same.pdf"
    shutil.copyfile(SOURCE, default_source)
    shutil.copyfile(SOURCE, dated_source)
    shutil.copyfile(SOURCE, shifted_source)

    default_app.process_document(default_source, run_id="inbox:undated")
    dated_app.process_document(
        dated_source,
        run_id="inbox:dated",
        published_at=datetime(2025, 1, 1, tzinfo=UTC),
        publication_time_basis=TemporalMetadataBasis.operator_registered,
    )
    shifted_app.process_document(
        shifted_source,
        run_id="inbox:shifted",
        published_at=datetime.fromisoformat("2025-01-01T05:30:00+05:30"),
        publication_time_basis=TemporalMetadataBasis.operator_registered,
    )
    default_snapshot = default_store.active_snapshot()
    dated_snapshot = dated_store.active_snapshot()
    shifted_snapshot = shifted_store.active_snapshot()

    assert default_snapshot is not None
    assert dated_snapshot is not None
    assert shifted_snapshot is not None
    assert default_snapshot.generation.corpus_root_digest != (
        dated_snapshot.generation.corpus_root_digest
    )
    assert default_snapshot.generation.generation_id != (dated_snapshot.generation.generation_id)
    assert dated_snapshot.generation.corpus_root_digest == (
        shifted_snapshot.generation.corpus_root_digest
    )
    assert dated_snapshot.generation.generation_id == (shifted_snapshot.generation.generation_id)


def test_lineage_governance_changes_the_corpus_identity(tmp_path: Path) -> None:
    default_store, default_app = _application(tmp_path / "default-lineage", _FixtureReconstructor())
    series_store, series_app = _application(tmp_path / "series", _FixtureReconstructor())
    default_source = default_store.inbox / "same.pdf"
    series_source = series_store.inbox / "same.pdf"
    shutil.copyfile(SOURCE, default_source)
    shutil.copyfile(SOURCE, series_source)

    default_app.process_document(default_source, run_id="inbox:no-lineage")
    series_app.process_document(
        series_source,
        run_id="inbox:series-root",
        source_series_id="series:policy",
        lineage_basis=DocumentLineageBasis.operator_registered,
    )
    default_snapshot = default_store.active_snapshot()
    series_snapshot = series_store.active_snapshot()

    assert default_snapshot is not None
    assert series_snapshot is not None
    assert default_snapshot.generation.corpus_root_digest != (
        series_snapshot.generation.corpus_root_digest
    )
    assert default_snapshot.generation.generation_id != (series_snapshot.generation.generation_id)


def test_failed_reconstruction_is_quarantined_without_corpus_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor(fail=True))
    shutil.copyfile(SOURCE, store.inbox / "bad.pdf")

    excluded_only_marks: list[bool] = []
    real_mutation_lock = store.mutation_lock

    @contextmanager
    def observed_mutation_lock(*, actor: str):
        with real_mutation_lock(actor=actor) as mutation:

            class ObservedMutation:
                def mark_excluded_only(self) -> None:
                    excluded_only_marks.append(True)
                    mutation.mark_excluded_only()

            yield ObservedMutation()

    monkeypatch.setattr(store, "mutation_lock", observed_mutation_lock)

    report = app.process_document(store.inbox / "bad.pdf", run_id="inbox:failure")

    assert report.quarantined_count == 1
    assert excluded_only_marks == [True]
    assert report.receipts[0].reason is not None
    assert "deliberate fixture reconstruction failure" in report.receipts[0].reason
    assert store.active_snapshot() is None
    assert not tuple(store.inbox.iterdir())
    assert Path(store.root / report.receipts[0].archived_relative_path).is_file()


def test_named_body_quarantine_path_is_relative_to_the_application_root(
    tmp_path: Path,
) -> None:
    application_root = tmp_path / "application"
    store = DocumentLibraryStore(application_root / "bodies" / "active")
    store.initialize()
    source = store.inbox / "bad.pdf"
    source.write_bytes(b"%PDF-invalid")

    relative = store.quarantine_input(source, receipt_id="receipt:failed")

    assert relative == Path("quarantine/receipt-failed/bad.pdf")
    assert (application_root / relative).is_file()


def test_long_reconstruction_failure_still_writes_a_bounded_quarantine_receipt(
    tmp_path: Path,
) -> None:
    class LongFailureReconstructor:
        def reconstruct(self, source, *, run_id, document_id, document_version):
            del source, run_id, document_id, document_version
            raise ValueError("diagnostic-" + "x" * 5_000)

    store, app = _application(tmp_path, LongFailureReconstructor())
    shutil.copyfile(SOURCE, store.inbox / "long-failure.pdf")

    report = app.process_inbox(run_id="inbox:long-failure")

    receipt = report.receipts[0]
    assert receipt.status == IngestStatus.quarantined
    assert receipt.reason is not None
    assert receipt.reason.startswith("reconstruction_failed:ValueError:diagnostic-")
    assert len(receipt.reason) <= 4_000
    assert store.read_receipt(receipt.receipt_id) == receipt
    assert receipt.archived_relative_path is not None
    assert Path(store.root / receipt.archived_relative_path).is_file()


def test_unavailable_containment_keeps_document_in_inbox_for_retry(tmp_path: Path) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    source = store.inbox / "retry-on-capable-host.pdf"
    shutil.copyfile(SOURCE, source)

    def unavailable(*args: object, **kwargs: object) -> ReconstructedDocument:
        del args, kwargs
        raise ReconstructionEnvironmentUnavailableError("sandbox capability unavailable")

    assert app.reconstructor is not None
    app.reconstructor.reconstruct = unavailable  # type: ignore[method-assign]

    with pytest.raises(
        ReconstructionEnvironmentUnavailableError,
        match="sandbox capability unavailable",
    ):
        app.process_inbox(run_id="inbox:environment-unavailable")

    assert source.is_file()
    assert not tuple(store.quarantine.rglob("*.pdf"))
    assert not tuple(store.receipts.glob("*.json"))
    assert store.active_snapshot() is None


def test_mismatched_reconstruction_artifact_is_quarantined(tmp_path: Path) -> None:
    store, app = _application(tmp_path, _TamperedArtifactReconstructor())
    shutil.copyfile(SOURCE, store.inbox / "tampered.pdf")

    report = app.process_inbox(run_id="inbox:tampered")

    assert report.quarantined_count == 1
    assert report.receipts[0].reason is not None
    assert "artifact bytes differ" in report.receipts[0].reason
    assert store.active_snapshot() is None


def test_symlink_is_quarantined_without_reading_its_target(tmp_path: Path) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    outside = tmp_path / "outside.pdf"
    outside.write_bytes(b"private target")
    link = store.inbox / "link.pdf"
    link.symlink_to(outside)

    report = app.process_inbox(run_id="inbox:symlink")

    assert report.quarantined_count == 1
    assert outside.read_bytes() == b"private target"
    quarantined = store.root / report.receipts[0].archived_relative_path
    assert quarantined.is_symlink()


def test_question_sessions_build_wiki_then_exact_repeat_uses_memory(
    tmp_path: Path,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    shutil.copyfile(SOURCE, store.inbox / "policy-note.pdf")
    app.process_inbox(run_id="inbox:questions")
    plan = QuestionPlan(
        plan_id="plan:fixture-multi-session",
        sessions=(
            QuestionSessionSpec(
                session_id="session:one",
                questions=(
                    QuestionSpec(
                        question_id="question:source:first",
                        question="What is the synthetic source entry?",
                        wiki_title="Synthetic source entry",
                        expected_answer_terms=("Synthetic source entry",),
                    ),
                ),
            ),
            QuestionSessionSpec(
                session_id="session:two",
                questions=(
                    QuestionSpec(
                        question_id="question:domain",
                        question="What does this page contain for reconstruction testing?",
                        wiki_title="Reconstruction test content",
                        expected_answer_terms=("invented words",),
                    ),
                ),
            ),
            QuestionSessionSpec(
                session_id="session:three",
                questions=(
                    QuestionSpec(
                        question_id="question:source:repeat",
                        question="What is the synthetic source entry?",
                        wiki_title="Synthetic source entry",
                        expected_answer_terms=("Synthetic source entry",),
                    ),
                ),
            ),
        ),
    )

    report = app.run_questions(plan, run_id="questions:multi-session")

    first, second, repeated = (
        report.sessions[0].questions[0],
        report.sessions[1].questions[0],
        report.sessions[2].questions[0],
    )
    assert first.terminal_outcome == "completed"
    assert first.diagnostic_cause == "answer_disclosure_approved"
    assert first.sufficiency_status == "sufficient"
    assert first.answer_disposition == "answer"
    assert first.answerability_issue == "none"
    assert first.expected_terms_passed is True
    assert first.wiki_admission_status == "accepted"
    assert second.wiki_admission_status == "accepted"
    assert first.performance is not None
    assert second.performance is not None
    assert first.performance.integrated_profile_id == ("ragi-performance-first-integrated.v1")
    assert first.performance.integrated_profile_digest == (
        PRODUCTION_INTEGRATED_PROFILE.profile_digest
    )
    assert first.performance.component_profile_ids["retrieval"] == ("ragi-bm25-table-routing.v1")
    assert first.performance.component_profile_ids["memory"] == (first.evidence_lane_profile_id)
    assert first.performance.reader_variant == "legacy"
    assert first.performance.index_cache_hit is False
    assert second.performance.index_cache_hit is True
    assert first.performance.dense_index_built is False
    assert first.performance.retrieval_calls == 1
    assert first.citation_bindings
    assert any(passage is not None for passage in first.citation_passages.values())
    assert first.performance.time_to_first_evidence_ms is not None
    # The intervening admitted question changes another part of the graph. The
    # exact question's authenticated outgoing route closure is unchanged, so the
    # source-revalidated answer remains safe to reuse.
    assert repeated.full_corpus_search_avoided is True
    assert repeated.wiki_lane_used is True
    assert repeated.exact_memory_shortcut_used is True
    assert repeated.wiki_admission_status == "already_in_wiki"
    assert not repeated.citation_passages
    wiki = WikiStore(store.wiki_root)
    manifest = wiki.load_manifest(wiki.active_generation_id() or "")
    assert len(manifest.entry_revision_ids) == 2
    assert (store.question_runs / "questions-multi-session.json").is_file()


def test_overlapping_stage_measurements_do_not_claim_disjoint_timing() -> None:
    stage_latency_ms = {
        "exact_candidate_lookup": 2.0,
        "exact_source_audit": 80.0,
        "local_index_build": 80.0,
        "fresh_retrieval": 5.0,
        "routing_verification_and_publication": 0.0,
    }

    semantics = library_workflow._stage_latency_semantics(
        total_latency_ms=100.0,
        stage_latency_ms=stage_latency_ms,
    )
    observation = QuestionPerformanceObservation(
        efficiency_profile_id="synthetic-overlap.v1",
        total_latency_ms=100.0,
        stage_latency_semantics=semantics,
        stage_latency_ms=stage_latency_ms,
        retrieval_calls=1,
        context_chars=0,
        index_build_ms=80.0,
    )

    assert semantics is None
    assert observation.stage_latency_ms == stage_latency_ms


def test_single_question_routes_publications_through_durable_effect_owner(
    tmp_path: Path,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    shutil.copyfile(SOURCE, store.inbox / "durable-publication.pdf")
    app.process_inbox(run_id="inbox:durable-publication")
    runner = _RecordingPublicationRunner()

    report = app.run_question(
        QuestionSpec(
            question_id="question:durable-publication",
            question="What is the synthetic source entry?",
            wiki_title="Synthetic source entry",
            expected_answer_terms=("Synthetic source entry",),
        ),
        session_id="session:durable-publication",
        run_id="questions:durable-publication",
        durable_publication_runner=runner,
    )

    result = report.sessions[0].questions[0]
    assert result.wiki_admission_status == "accepted"
    assert runner.effects[0] == ApplicationEffectKind.wiki_publication
    assert runner.effects[-1] == ApplicationEffectKind.question_report
    assert store.question_report_path(report.run_id).read_bytes() == canonical_json_bytes(report)


def test_verified_memory_projection_failure_does_not_erase_the_answer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    shutil.copyfile(SOURCE, store.inbox / "memory-projection-failure.pdf")
    app.process_inbox(run_id="inbox:memory-projection-failure")

    def fail_memory_projection(**_kwargs: object) -> object:
        raise ValueError("synthetic memory projection failure")

    monkeypatch.setattr(
        "super_rag.library.workflow.admit_verified_answer",
        fail_memory_projection,
    )
    report = app.run_question(
        QuestionSpec(
            question_id="question:memory-projection-failure",
            question="What is the synthetic source entry?",
            wiki_title="Synthetic source entry",
        ),
        session_id="session:memory-projection-failure",
        run_id="questions:memory-projection-failure",
    )

    result = report.sessions[0].questions[0]
    assert result.terminal_outcome == "completed"
    assert result.answer_text
    assert result.wiki_admission_status == "rejected"
    assert WikiStore(store.wiki_root).active_generation_id() is None


def test_durable_publication_rejects_inline_admission_observer(tmp_path: Path) -> None:
    store = DocumentLibraryStore(tmp_path / "observer")
    app = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(),
        now=_Clock(),
        verified_admission_observer=lambda _bundle: None,
    )
    app.initialize()
    shutil.copyfile(SOURCE, store.inbox / "observer.pdf")
    app.process_inbox(run_id="inbox:observer")

    with pytest.raises(ValueError, match="not durable publication effects"):
        app.run_question(
            QuestionSpec(
                question_id="question:observer",
                question="What is the synthetic source entry?",
                wiki_title="Synthetic source entry",
            ),
            session_id="session:observer",
            durable_publication_runner=_RecordingPublicationRunner(),
        )


def test_paragraph_retrieval_answer_publishes_its_used_representation_to_graph(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observations = []
    original_retrieve = LocalLibraryProvider.retrieve

    def capture_retrieval(self, query, *, generation):
        observation = original_retrieve(self, query, generation=generation)
        observations.append(observation)
        return observation

    monkeypatch.setattr(LocalLibraryProvider, "retrieve", capture_retrieval)
    store = DocumentLibraryStore(tmp_path / "paragraph-graph")
    query_planner = _SingleRequirementPlanner()
    app = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(),
        now=_Clock(),
        retrieval_profile=RAGI_PARAGRAPH_CHILD_PARENT_PROFILE,
        evidence_lane_profile=QUERY_PLANNED_EVIDENCE_LANES,
        integrated_profile=QUERY_PLANNED_WALKING_SKELETON_PROFILE,
        reader_variant=ReaderVariant.claim_plan,
        semantic_requirement_grounder=_CountingRequirementGrounder(),
        question_requirement_planner=query_planner,
    )
    app.initialize()
    shutil.copyfile(SOURCE, store.inbox / "paragraph-source.pdf")
    app.process_inbox(run_id="inbox:paragraph-graph")
    plan = QuestionPlan(
        plan_id="plan:paragraph-graph",
        sessions=(
            QuestionSessionSpec(
                session_id="session:paragraph-graph",
                questions=(
                    QuestionSpec(
                        question_id="question:paragraph-graph",
                        question="What is the synthetic source entry?",
                        wiki_title="Synthetic source entry",
                        expected_answer_terms=("Synthetic source entry",),
                    ),
                ),
            ),
        ),
    )

    progress: list[QuestionProgressUpdate] = []
    result = (
        app.run_questions(
            plan,
            run_id="questions:paragraph-graph",
            progress=progress.append,
        )
        .sessions[0]
        .questions[0]
    )

    assert result.terminal_outcome == "completed"
    assert query_planner.call_count == 1
    assert result.question_requirement_plan_id is not None
    assert len(result.requirement_ids) == 1
    working_context = next(
        update.working_context
        for update in progress
        if update.stage == QuestionProgressStage.planning_requirements
        and update.working_context is not None
    )
    assert working_context.answer_shape == "one source-bound sentence"
    assert [item.label for item in working_context.research_components] == [
        "the synthetic source entry"
    ]
    assert result.pinned_scope_digest is not None
    assert result.evidence_lane_profile_id == QUERY_PLANNED_EVIDENCE_LANES.profile_id
    assert result.exact_memory_shortcut_used is False
    assert result.performance is not None
    assert result.performance.integrated_profile_id == (
        QUERY_PLANNED_WALKING_SKELETON_PROFILE.profile_id
    )
    assert result.graph_publication_status == "published"
    assert result.graph_successor_generation_id is not None
    assert len(observations) == 1
    diagnostics = observations[0].diagnostics
    query_plan = diagnostics["retrieval_query_plan"]
    assert query_plan is not None
    assert query_plan["lanes"][0]["original_query"] is True
    assert len(query_plan["lanes"]) == 2
    assert diagnostics["retrieval_scheduling_capability"]["selected_mode"] == "batch"
    assert len(diagnostics["retrieval_task_observations"]) == 2
    assert set(diagnostics["requirement_evidence_pools"]) == set(result.requirement_ids)
    assert diagnostics["blocked_requirement_ids"] == []


@pytest.mark.parametrize("navigation_target_mode", ["none", "current", "unknown"])
def test_broad_question_discovers_authenticated_structure_before_retrieval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    navigation_target_mode: str,
) -> None:
    class _BroadProposer:
        call_count = 0

        def propose(self, *, user_query, structure_records, proposal_round):
            self.call_count += 1
            query_digest = text_digest(user_query)
            if proposal_round == 1:
                requested_value = "synthetic source entry"
                record_ids = ()
                metadata = ()
            else:
                record = structure_records[0]
                requested_value = record.label
                record_ids = tuple(item.record_id for item in structure_records)
                metadata = (
                    QueryRequirementMetadataProposal(
                        slot=1,
                        origin=RequirementOrigin.structure_discovered,
                        expected_contribution="Explain the discovered corpus category.",
                        discovery_record_ids=(record.record_id,),
                        allowed_document_ids=(record.document_id,),
                        completion_criterion="Evidence explains the discovered category.",
                    ),
                )
            return QueryPlanningProposal(
                classification=QueryClassification(
                    query_digest=query_digest,
                    task_type=QueryTaskType.broad_overview,
                    scope_status=QueryScopeStatus.broad_but_answerable,
                    expected_answer_shape="a categorized source-grounded overview",
                    structure_discovery_permitted=True,
                    effort_class=QueryEffortClass.complex,
                    max_requirements=1,
                    classifier_version="broad-application-fixture.v1",
                ),
                requirement_proposal=SemanticRequirementProposal(
                    query_digest=query_digest,
                    answer_shape="a categorized source-grounded overview",
                    requirements=(
                        RequirementProposalItem(
                            kind=RequirementKind.requested_item,
                            query_anchor=user_query,
                            requested_value=requested_value,
                            slot=1,
                        ),
                    ),
                    proposer_version="broad-application-fixture.v1",
                ),
                proposal_round=proposal_round,
                structure_record_ids=record_ids,
                requirement_metadata=metadata,
                proposer_version="broad-application-fixture.v1",
            )

    store = DocumentLibraryStore(tmp_path / "broad-planning")
    planner = ValidatedQuestionRequirementPlanner(_BroadProposer())
    app = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(),
        now=_Clock(),
        retrieval_profile=RAGI_PARAGRAPH_CHILD_PARENT_PROFILE,
        evidence_lane_profile=QUERY_PLANNED_EVIDENCE_LANES,
        integrated_profile=QUERY_PLANNED_WALKING_SKELETON_PROFILE,
        reader_variant=ReaderVariant.claim_plan,
        semantic_requirement_grounder=_CountingRequirementGrounder(),
        question_requirement_planner=planner,
    )
    app.initialize()
    shutil.copyfile(SOURCE, store.inbox / "broad-source.pdf")
    app.process_inbox(run_id="inbox:broad-planning")

    snapshot = store.active_snapshot()
    document_id = snapshot.documents[0].document_id
    original_plan = planner.plan
    original_request = library_workflow.RunnerRequest
    requests = []

    def capture_plan(**kwargs):
        plan = original_plan(**kwargs)
        return plan.model_copy(update={
            "adaptive_context_document_ids": (
                (document_id, "document:unknown")
                if navigation_target_mode == "unknown" else (document_id,)
            ),
        }) if navigation_target_mode != "none" else plan

    def capture_request(**kwargs):
        request = original_request(**kwargs)
        requests.append(request)
        return request

    monkeypatch.setattr(planner, "plan", capture_plan)
    monkeypatch.setattr(library_workflow, "RunnerRequest", capture_request)

    def execute_question():
        return (
            app.run_question(
                QuestionSpec(
                    question_id="question:broad-planning",
                    question="How can the synthetic source entry be understood?",
                    wiki_title="Broad planning",
                ),
                session_id="session:broad-planning",
                run_id="questions:broad-planning",
            )
            .sessions[0]
            .questions[0]
        )

    if navigation_target_mode == "unknown":
        rejected = execute_question()
        assert rejected.terminal_outcome == "provider_unavailable"
        assert requests[0].authenticated_navigation_document_ids == frozenset({document_id})
        assert requests[0].navigation_generation_id == snapshot.generation.generation_id
        return
    result = execute_question()

    assert result.terminal_outcome == "completed"
    assert planner.call_count == 2
    assert len(result.requirement_ids) == 1

    assert requests[0].authenticated_navigation_document_ids == (
        frozenset({document_id}) if navigation_target_mode == "current" else frozenset()
    )
    assert requests[0].navigation_generation_id == (
        snapshot.generation.generation_id if navigation_target_mode == "current" else None
    )


def test_materially_ambiguous_planning_stops_before_source_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    query = "Tell me about it"

    class _AmbiguousProposer:
        call_count = 0

        def propose(self, **_kwargs):
            self.call_count += 1
            return QueryPlanningProposal(
                classification=QueryClassification(
                    query_digest=text_digest(query),
                    task_type=QueryTaskType.broad_overview,
                    scope_status=QueryScopeStatus.materially_ambiguous,
                    expected_answer_shape="clarification",
                    clarification_recommended=True,
                    effort_class=QueryEffortClass.complex,
                    max_requirements=1,
                    classifier_version="ambiguous-application-fixture.v1",
                ),
                requirement_proposal=SemanticRequirementProposal(
                    query_digest=text_digest(query),
                    answer_shape="clarification",
                    requirements=(
                        RequirementProposalItem(
                            kind=RequirementKind.requested_item,
                            query_anchor=query,
                            requested_value=query,
                            slot=1,
                        ),
                    ),
                    proposer_version="ambiguous-application-fixture.v1",
                ),
                proposer_version="ambiguous-application-fixture.v1",
            )

    store = DocumentLibraryStore(tmp_path / "ambiguous-planning")
    app = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(),
        now=_Clock(),
        retrieval_profile=RAGI_PARAGRAPH_CHILD_PARENT_PROFILE,
        evidence_lane_profile=QUERY_PLANNED_EVIDENCE_LANES,
        integrated_profile=QUERY_PLANNED_WALKING_SKELETON_PROFILE,
        reader_variant=ReaderVariant.claim_plan,
        semantic_requirement_grounder=_CountingRequirementGrounder(),
        question_requirement_planner=ValidatedQuestionRequirementPlanner(_AmbiguousProposer()),
    )
    app.initialize()
    shutil.copyfile(SOURCE, store.inbox / "ambiguous-source.pdf")
    app.process_inbox(run_id="inbox:ambiguous-planning")

    def unexpected_source_read(*_args, **_kwargs):
        raise AssertionError("planning terminal must precede source reads")

    monkeypatch.setattr(LocalLibraryProvider, "current_source_states", unexpected_source_read)
    result = (
        app.run_question(
            QuestionSpec(
                question_id="question:ambiguous-planning",
                question=query,
                wiki_title="Ambiguous planning",
            ),
            session_id="session:ambiguous-planning",
            run_id="questions:ambiguous-planning",
        )
        .sessions[0]
        .questions[0]
    )

    assert result.terminal_outcome == "clarification_required"
    assert "narrow its scope" in result.user_message


def test_pre_retrieval_provider_failure_is_exposed_as_a_processing_note(
    tmp_path: Path,
) -> None:
    class _UnavailablePlanner:
        def plan(self, **_kwargs):
            raise RuntimeError("synthetic provider interruption")

    store = DocumentLibraryStore(tmp_path / "unavailable-planning")
    app = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(),
        now=_Clock(),
        retrieval_profile=RAGI_PARAGRAPH_CHILD_PARENT_PROFILE,
        evidence_lane_profile=QUERY_PLANNED_EVIDENCE_LANES,
        integrated_profile=QUERY_PLANNED_WALKING_SKELETON_PROFILE,
        reader_variant=ReaderVariant.claim_plan,
        semantic_requirement_grounder=_CountingRequirementGrounder(),
        question_requirement_planner=_UnavailablePlanner(),  # type: ignore[arg-type]
    )
    app.initialize()
    shutil.copyfile(SOURCE, store.inbox / "unavailable-source.pdf")
    app.process_inbox(run_id="inbox:unavailable-planning")

    result = (
        app.run_question(
            QuestionSpec(
                question_id="question:unavailable-planning",
                question="What is the source about?",
                wiki_title="Unavailable planning",
            ),
            session_id="session:unavailable-planning",
            run_id="questions:unavailable-planning",
        )
        .sessions[0]
        .questions[0]
    )

    assert result.terminal_outcome == "provider_unavailable"
    assert result.answer_text == ""
    assert result.processing_notes == (
        "Question planning was unavailable before source retrieval.",
    )


@pytest.mark.parametrize(
    ("failure", "terminal_outcome", "message"),
    (
        (
            QuestionPlanContractError(),
            "internal_error",
            "Question planning could not produce a valid query-bound plan after "
            "one bounded repair. No sources were retrieved.",
        ),
        (
            SemanticInvalidOutputError("schema-invalid synthetic output"),
            "provider_unavailable",
            "Question planning returned invalid structured output after one bounded repair. "
            "No sources were retrieved.",
        ),
        (
            TimeoutError("synthetic planning timeout"),
            "timeout",
            "Question planning timed out before source retrieval.",
        ),
        (
            SemanticProviderUnavailableError("synthetic provider unavailable"),
            "provider_unavailable",
            "The question-planning provider was unavailable before source retrieval.",
        ),
    ),
)
def test_pre_retrieval_planning_failures_have_distinct_terminal_messages(
    tmp_path: Path,
    failure: Exception,
    terminal_outcome: str,
    message: str,
) -> None:
    class _FailingPlanner:
        def plan(self, **_kwargs):
            raise failure

    store = DocumentLibraryStore(tmp_path / terminal_outcome / type(failure).__name__)
    app = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(),
        now=_Clock(),
        retrieval_profile=RAGI_PARAGRAPH_CHILD_PARENT_PROFILE,
        evidence_lane_profile=QUERY_PLANNED_EVIDENCE_LANES,
        integrated_profile=QUERY_PLANNED_WALKING_SKELETON_PROFILE,
        reader_variant=ReaderVariant.claim_plan,
        semantic_requirement_grounder=_CountingRequirementGrounder(),
        question_requirement_planner=_FailingPlanner(),  # type: ignore[arg-type]
    )
    app.initialize()
    shutil.copyfile(SOURCE, store.inbox / "source.pdf")
    app.process_inbox(run_id=f"inbox:{type(failure).__name__}")

    result = (
        app.run_question(
            QuestionSpec(
                question_id=f"question:{type(failure).__name__}",
                question="How should the synthetic system be maintained?",
                wiki_title="Planning failure classification",
            ),
            session_id=f"session:{type(failure).__name__}",
            run_id=f"questions:{type(failure).__name__}",
        )
        .sessions[0]
        .questions[0]
    )

    assert result.terminal_outcome == terminal_outcome
    assert result.answer_text == ""
    assert result.processing_notes == (message,)
    assert result.performance.retrieval_calls == 0
    if isinstance(failure, QuestionPlanContractError):
        assert result.diagnostic_cause == (
            "pre_retrieval_planning_terminal: planning_contract_repair_exhausted: "
            "explicit_question_anchor_not_exact_substring"
        )


def test_graph_publication_prefers_final_derived_evidence_over_base_source_states() -> None:
    derived_leaf = SimpleNamespace(evidence_id="source-leaf:retrieval-unit:parent")
    base_leaf = SimpleNamespace(evidence_id="source-leaf:atomic")
    run = SimpleNamespace(
        canonical_run=SimpleNamespace(evidence=SimpleNamespace(source_leaves=(derived_leaf,)))
    )
    states = {"source-leaf:atomic": SimpleNamespace(source_leaf=base_leaf)}

    selected = library_workflow._graph_publication_source_leaves(run, states)

    assert selected == (derived_leaf,)


def test_failed_semantic_assessment_retains_the_last_coverage_count() -> None:
    assert (
        library_workflow._covered_requirement_count(
            {
                "semantic_sufficiency_error": "TimeoutError",
                "coverage_at_failure": {
                    "overall": "complete",
                    "requirements": [
                        {"requirement_id": "requirement:1", "state": "covered"},
                        {"requirement_id": "requirement:2", "state": "covered"},
                        {"requirement_id": "requirement:3", "state": "missing"},
                    ],
                },
            }
        )
        == 2
    )



@pytest.mark.parametrize("fallback", [True, False])
def test_requirement_counts_use_only_the_reviewed_material_ids(fallback: bool) -> None:
    plan = SimpleNamespace(requirements=(
        SimpleNamespace(requirement_id="requirement:one", material=True),
        SimpleNamespace(requirement_id="requirement:two", material=True),
        SimpleNamespace(requirement_id="requirement:optional", material=False),
    ))
    findings = [
        {"requirement_id": "requirement:one", "state": "covered"},
        {"requirement_id": "requirement:two", "state": "missing"},
        {"requirement_id": "requirement:optional", "state": "covered"},
        {"requirement_id": "requirement:unknown", "state": "covered"},
        {"requirement_id": "requirement:one", "state": "covered"},
    ]
    diagnostics = ({"coverage_at_failure": {"requirements": findings}} if fallback else
                   {"sufficiency_decision": {"requirement_findings": findings}})
    assert library_workflow._requirement_coverage_counts(diagnostics, plan) == (2, 1)
    # With both genuinely required items covered, optional absence does not lower completion.
    findings[1]["state"] = "covered"
    findings[2]["state"] = "missing"
    assert library_workflow._requirement_coverage_counts(diagnostics, plan) == (2, 2)


def test_insufficient_evidence_falls_back_to_model_planned_requirement_limitations() -> None:
    plan = SimpleNamespace(
        requirements=(
            SimpleNamespace(
                material=True,
                requested_value="whether the source reaches a conclusion about quantum computing",
            ),
            SimpleNamespace(
                material=False,
                requested_value="an optional example",
            ),
            SimpleNamespace(
                material=True,
                requested_value="whether any supporting evidence is reported.",
            ),
        )
    )

    assert library_workflow._planned_requirement_limitations(plan) == (
        "The admitted sources did not establish this part of the question: whether the "
        "source reaches a conclusion about quantum computing.",
        "The admitted sources did not establish this part of the question: whether any "
        "supporting evidence is reported.",
    )


def test_decomposed_claim_plan_records_actual_profiles_and_model_call_breakdown(
    tmp_path: Path,
) -> None:
    store = DocumentLibraryStore(tmp_path / "decomposed-claim-plan")
    planner = _PrefixDecomposedPlanner()
    grounder = _CountingRequirementGrounder()
    app = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(),
        now=_Clock(),
        retrieval_profile=RAGI_DECOMPOSED_TABLE_ROUTING_PROFILE.model_copy(
            update={"protected_lexical_count": 1}
        ),
        joint_evidence_planner=planner,
        retrieval_query_planner=planner,
        reader_variant=ReaderVariant.claim_plan,
        semantic_requirement_grounder=grounder,
    )
    app.initialize()
    source = store.inbox / "claim-plan-source.pdf"
    shutil.copyfile(SOURCE, source)
    app.process_document(source, run_id="inbox:decomposed-claim-plan")

    result = (
        app.run_question(
            QuestionSpec(
                question_id="question:decomposed-claim-plan",
                question="What is the synthetic source entry?",
                wiki_title="Decomposed claim-plan entry",
                top_k=3,
            ),
            session_id="session:decomposed-claim-plan",
            run_id="questions:decomposed-claim-plan",
        )
        .sessions[0]
        .questions[0]
    )

    assert result.terminal_outcome == "completed"
    assert result.performance is not None
    performance = result.performance
    assert performance.integrated_profile_id is None
    assert performance.integrated_profile_digest is None
    assert performance.component_profile_ids == {
        "retrieval": "ragi-bm25-decomposed-table-routing.v1",
        "memory": "ragi-evidence-lanes-production.v1",
        "efficiency": "ragi-library-efficiency-production.v1",
    }
    assert performance.reader_variant == "claim-plan"
    assert performance.retrieval_planner_calls == 2
    assert performance.model_call_breakdown == {
        "retrieval_query_planner": 1,
        "retrieval_evidence_planner": 1,
        "follow_up_proposer": 0,
        "sufficiency_assessor": 0,
        "answer_reviewer": 0,
        "answer_repairer": 0,
        "requirement_grounder": 1,
    }
    assert performance.model_calls == 3
    assert sum(performance.stage_latency_ms.values()) <= performance.total_latency_ms
    assert grounder.call_count == 1


def test_question_plan_expected_terms_prevent_bad_answer_from_entering_wiki(
    tmp_path: Path,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    shutil.copyfile(SOURCE, store.inbox / "policy-note.pdf")
    app.process_inbox(run_id="inbox:evaluation-failure")
    plan = QuestionPlan(
        plan_id="plan:expected-failure",
        sessions=(
            QuestionSessionSpec(
                session_id="session:one",
                questions=(
                    QuestionSpec(
                        question_id="question:wrong-expectation",
                        question="What is the synthetic source entry?",
                        wiki_title="Must not publish",
                        expected_answer_terms=("term that cannot occur",),
                    ),
                ),
            ),
        ),
    )

    report = app.run_questions(plan, run_id="questions:expected-failure")

    result = report.sessions[0].questions[0]
    assert result.expected_terms_passed is False
    assert result.wiki_admission_status == "evaluation_failed"
    assert WikiStore(store.wiki_root).active_generation_id() is None


def test_application_lock_refuses_concurrent_mutation(tmp_path: Path) -> None:
    store = DocumentLibraryStore(tmp_path / "library")
    with store.mutation_lock(actor="first"):
        with pytest.raises(RuntimeError, match="holds the lock"):
            with store.mutation_lock(actor="second"):
                pass


def test_application_lock_ignores_residue_from_a_dead_owner(tmp_path: Path) -> None:
    store = DocumentLibraryStore(tmp_path / "library")
    store.initialize()
    store.lock_path.write_text('{"actor":"dead","pid":999999}\n', encoding="utf-8")

    with store.mutation_lock(actor="recovered"):
        assert b'"actor":"recovered"' in store.lock_path.read_bytes()


def test_single_document_service_processes_only_selected_inbox_file(tmp_path: Path) -> None:
    reconstructor = _FixtureReconstructor()
    store, app = _application(tmp_path, reconstructor)
    selected = store.inbox / "selected.pdf"
    waiting = store.inbox / "waiting.pdf"
    shutil.copyfile(SOURCE, selected)
    shutil.copyfile(SOURCE, waiting)

    report = DocumentLibraryServices(app).ingest_document(
        selected,
        run_id="service:one-document",
    )

    assert report.ingested_count == 1
    assert not selected.exists()
    assert waiting.exists()
    assert reconstructor.calls == 1


def test_single_question_service_writes_one_grounded_session(tmp_path: Path) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    source = store.inbox / "source.pdf"
    shutil.copyfile(SOURCE, source)
    services = DocumentLibraryServices(app)
    services.ingest_document(source, run_id="service:source")

    report = services.answer_question(
        QuestionSpec(
            question_id="question:service",
            question="What is the synthetic source entry?",
            wiki_title="Born digital fixture",
            top_k=3,
        ),
        session_id="session:service",
        run_id="service:question",
    )

    assert report.sessions[0].session_id == "session:service"
    assert report.sessions[0].questions[0].answer_text
    assert report.sessions[0].questions[0].evidence_ids
    assert (store.question_runs / "service-question.json").is_file()


def test_exact_memory_shortcut_does_not_build_or_search_a_local_index(tmp_path: Path) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    source = store.inbox / "source.pdf"
    shutil.copyfile(SOURCE, source)
    app.process_document(source, run_id="service:source-for-index-shortcut")
    question = QuestionSpec(
        question_id="question:index-shortcut:first",
        question="What is the synthetic source entry?",
        wiki_title="Exact index shortcut",
    )
    first = (
        app.run_question(
            question,
            session_id="session:index-shortcut:first",
            run_id="service:index-shortcut:first",
        )
        .sessions[0]
        .questions[0]
    )
    assert first.performance is not None
    assert first.performance.retrieval_calls == 1
    stats_after_first = app.retrieval_index_cache.stats()

    repeat_progress: list[QuestionProgressUpdate] = []
    repeated = (
        app.run_question(
            question.model_copy(update={"question_id": "question:index-shortcut:repeat"}),
            session_id="session:index-shortcut:repeat",
            run_id="service:index-shortcut:repeat",
            progress=repeat_progress.append,
        )
        .sessions[0]
        .questions[0]
    )

    assert repeated.exact_memory_shortcut_used is True
    assert repeated.exact_answer_candidate_decision is not None
    assert repeated.exact_answer_candidate_decision.reason_code == "candidate_found"
    assert repeated.answer_semantics_compatibility is not None
    assert repeated.exact_memory_audit is not None
    assert repeated.exact_memory_audit.passed is True
    assert repeated.exact_memory_audit.auditor_version == "wiki-exact-memory-audit.v2"
    assert (
        repeated.exact_memory_audit.current_answer_semantics_digest
        == repeated.answer_semantics_compatibility.identity_digest
    )
    assert repeated.answer_text == first.answer_text
    assert repeated.citation_bindings == first.citation_bindings
    assert repeated.performance is not None
    assert repeated.performance.retrieval_calls == 0
    assert repeated.citation_bindings
    assert repeated.performance.index_build_ms == 0
    assert repeated.performance.stage_latency_ms["exact_candidate_lookup"] >= 0
    assert repeated.performance.stage_latency_ms["exact_source_audit"] >= 0
    assert repeated.performance.index_cache_hit is None
    assert app.retrieval_index_cache.stats() == stats_after_first
    completed_stages = [
        update.stage
        for update in repeat_progress
        if update.status
        in {
            QuestionProgressStatus.completed,
            QuestionProgressStatus.skipped,
        }
    ]
    assert (
        completed_stages.index(QuestionProgressStage.understanding_question)
        < (completed_stages.index(QuestionProgressStage.checking_exact_answer))
        < completed_stages.index(QuestionProgressStage.planning_requirements)
    )


def test_exact_candidate_loads_reviewed_contract_before_a_fail_on_call_planner(
    tmp_path: Path,
) -> None:
    store = DocumentLibraryStore(tmp_path / "preplan-exact")
    first_planner = _SingleRequirementPlanner()
    first_app = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(),
        now=_Clock(),
        question_requirement_planner=first_planner,
    )
    first_app.initialize()
    shutil.copyfile(SOURCE, store.inbox / "source.pdf")
    first_app.process_inbox(run_id="inbox:preplan-exact")
    question = QuestionSpec(
        question_id="question:preplan-exact:first",
        question="What is the synthetic source entry?",
        wiki_title="Pre-planning exact answer",
    )
    first = (
        first_app.run_question(
            question,
            session_id="session:preplan-exact:first",
            run_id="question:preplan-exact:first",
        )
        .sessions[0]
        .questions[0]
    )
    assert first.question_requirement_plan is not None
    assert first_planner.call_count == 1
    wiki = WikiStore(store.wiki_root)
    assert first.wiki_revision_id is not None
    predecessor = wiki.load_revision(first.wiki_revision_id)
    revision_payload = predecessor.model_dump(mode="json", exclude={"revision_id"})
    revision_payload["question_requirement_plan"] = first.question_requirement_plan.model_dump(
        mode="json"
    )
    revision_id = wiki_revision_id_for_payload(revision_payload)
    upgraded = predecessor.model_validate({"revision_id": revision_id, **revision_payload})
    build = wiki.build_generation(
        admissions=(
            WikiAdmissionBundle(
                decision=WikiAdmissionDecision(
                    decision_id="decision:preplan-exact-contract",
                    status=WikiAdmissionStatus.accepted,
                    originating_request_id=predecessor.originating_request_id,
                    revision_id=revision_id,
                    reasons=["synthetic_reviewed_contract"],
                    policy_version="test.v1",
                    decided_at="2026-07-28T10:01:00Z",
                ),
                revision=upgraded,
            ),
        ),
        expected_predecessor_generation_id=wiki.active_generation_id(),
        created_at="2026-07-28T10:01:01Z",
        policy_version="wiki-generation.v2",
        actor="test",
    )
    wiki.activate(
        build=build,
        expected_predecessor_generation_id=build.manifest.predecessor_generation_id,
        actor="test",
        authority="wiki-publisher",
        activated_at="2026-07-28T10:01:02Z",
    )
    graph = QuestionGraphStore(store.question_graph_root)
    graph_snapshot = graph.active_snapshot()
    assert graph_snapshot is not None
    predecessor_node = next(
        item for item in graph_snapshot.nodes if item.active_revision_id == predecessor.revision_id
    )
    corpus_snapshot = store.active_snapshot()
    assert corpus_snapshot is not None
    source_states = LocalLibraryProvider(corpus_snapshot).current_source_states(
        tenant_scope=predecessor_node.routing_safety_scope.tenant_scope,
        access_scope=predecessor_node.routing_safety_scope.allowed_access_scope,
    )
    graph.publish_answer(
        revision=upgraded,
        source_leaves=tuple(item.source_leaf for item in source_states.values()),
        profile=first_app.evidence_lane_profile,
        library_namespace=first_app.library_namespace,
        request_constraints_digest=predecessor_node.request_constraints_digest,
        routing_safety_scope=predecessor_node.routing_safety_scope,
        pinned_graph_generation_id=graph_snapshot.generation_id,
        contributing_seed_ids_by_leaf={},
        created_at="2026-07-28T10:01:03Z",
        actor="test",
    )

    class _FailOnCallSemanticStage:
        def __init__(self) -> None:
            self.call_count = 0

        def _fail(self, **_kwargs):
            self.call_count += 1
            raise AssertionError("exact repeat must not call a model-backed stage")

        plan = _fail
        propose = _fail
        assess = _fail
        review = _fail
        repair = _fail
        ground = _fail
        ground_with_plan = _fail

    fail_stage = _FailOnCallSemanticStage()
    first_app.question_requirement_planner = fail_stage  # type: ignore[assignment]
    first_app.follow_up_proposer = fail_stage  # type: ignore[assignment]
    first_app.semantic_sufficiency_assessor = fail_stage  # type: ignore[assignment]
    first_app.semantic_answer_reviewer = fail_stage  # type: ignore[assignment]
    first_app.answer_repairer = fail_stage  # type: ignore[assignment]
    first_app.semantic_requirement_grounder = fail_stage  # type: ignore[assignment]
    repeated = (
        first_app.run_question(
            question.model_copy(update={"question_id": "question:preplan-exact:repeat"}),
            session_id="session:preplan-exact:repeat",
            run_id="question:preplan-exact:repeat",
        )
        .sessions[0]
        .questions[0]
    )

    assert fail_stage.call_count == 0
    assert repeated.exact_answer_candidate_decision is not None
    assert repeated.exact_answer_candidate_decision.reason_code == "candidate_found"
    assert repeated.exact_memory_shortcut_used is True
    assert repeated.answer_text == first.answer_text
    assert repeated.performance is not None
    assert repeated.performance.retrieval_calls == 0


def test_changed_detail_records_early_mismatch_and_reuses_only_source_evidence(
    tmp_path: Path,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    shutil.copyfile(SOURCE, store.inbox / "source.pdf")
    app.process_inbox(run_id="inbox:changed-detail")
    standard = QuestionSpec(
        question_id="question:changed-detail:standard",
        question="What is the synthetic source entry?",
        wiki_title="Changed-detail source reuse",
    )
    app.run_question(
        standard,
        session_id="session:changed-detail:standard",
        run_id="question:changed-detail:standard",
    )
    progress: list[QuestionProgressUpdate] = []
    expanded = (
        app.run_question(
            standard.model_copy(
                update={
                    "question_id": "question:changed-detail:expanded",
                    "answer_detail_preference": AnswerDetailPreference.expanded,
                }
            ),
            session_id="session:changed-detail:expanded",
            run_id="question:changed-detail:expanded",
            progress=progress.append,
        )
        .sessions[0]
        .questions[0]
    )

    assert expanded.exact_answer_candidate_decision is not None
    assert expanded.exact_answer_candidate_decision.reason_code == "answer_detail_changed"
    assert expanded.exact_memory_shortcut_used is False
    assert expanded.wiki_contribution is not None
    assert expanded.wiki_contribution.previous_answer_prose_used_as_new_evidence is False
    mismatch = next(
        update
        for update in progress
        if update.stage == QuestionProgressStage.checking_exact_answer
        and update.status == QuestionProgressStatus.completed
    )
    assert "requested detail changed" in mismatch.safe_message


def test_question_retrieval_does_not_hold_or_require_the_corpus_mutation_lock(
    tmp_path: Path,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    source = store.inbox / "source.pdf"
    shutil.copyfile(SOURCE, source)
    app.process_document(source, run_id="service:source-for-concurrency")

    with store.mutation_lock(actor="simulated-concurrent-publication"):
        report = app.run_question(
            QuestionSpec(
                question_id="question:without-corpus-lock",
                question="What is the synthetic source entry?",
                wiki_title="Lock-free pinned retrieval",
            ),
            session_id="session:without-corpus-lock",
            run_id="service:question-without-corpus-lock",
        )

    assert report.sessions[0].questions[0].terminal_outcome == "completed"


def test_question_session_inherits_the_application_disclosure_authority(
    tmp_path: Path,
    monkeypatch,
) -> None:
    profile = semantic_pipeline_profile_by_id("ragi-codex-semantic-pipeline.v43")
    authority = SemanticDisclosureAuthority(
        authority_id="disclosure-authority:question-test",
        authority_digest="sha256:" + "a" * 64,
        session_nonce_digest="sha256:" + "b" * 64,
    )
    application = DocumentLibraryApplication(
        DocumentLibraryStore(tmp_path / "authority-propagation"),
        reader_variant=ReaderVariant.claim_plan,
        semantic_pipeline_profile=profile,
        semantic_disclosure_authority=authority,
    )
    observed: dict[str, object] = {}

    def capture_session(selected_profile, **kwargs):
        observed["profile"] = selected_profile
        observed["authority"] = kwargs.get("disclosure_authority")
        raise RuntimeError("captured question-session construction")

    monkeypatch.setattr(
        library_workflow,
        "build_semantic_pipeline_session",
        capture_session,
    )

    with pytest.raises(RuntimeError, match="captured question-session construction"):
        application._execute_question(
            None,  # type: ignore[arg-type]
            None,  # type: ignore[arg-type]
            None,  # type: ignore[arg-type]
            selected_run_id="run:authority-propagation",
            session_id="session:authority-propagation",
            question=QuestionSpec(
                question_id="question:authority-propagation",
                question="What does the source say?",
                wiki_title="Authority propagation",
            ),
            cancellation=CancellationToken(),
        )

    assert observed == {"profile": profile, "authority": authority}


@pytest.mark.parametrize(
    ("question_permission", "expected_permission"),
    [(None, 3), (0, 0), (2, 2)],
)
def test_question_session_passes_explicit_figure_image_permission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    question_permission: int | None,
    expected_permission: int,
) -> None:
    profile = semantic_pipeline_profile_by_id("ragi-codex-semantic-pipeline.v81")
    application = DocumentLibraryApplication(
        DocumentLibraryStore(tmp_path / "figure-permission-propagation"),
        reader_variant=ReaderVariant.claim_plan,
        semantic_pipeline_profile=profile,
    )
    observed: list[int] = []

    def capture_session(_selected_profile, **kwargs):
        observed.append(kwargs["maximum_figure_images_per_request"])
        raise RuntimeError("captured figure permission")

    monkeypatch.setattr(
        library_workflow,
        "build_semantic_pipeline_session",
        capture_session,
    )

    question = QuestionSpec(
        question_id="question:figure-permission-propagation",
        question="What does the source say?",
        wiki_title="Figure permission propagation",
        maximum_figure_images_per_request=question_permission,
    )
    with pytest.raises(RuntimeError, match="captured figure permission"):
        application._execute_question(
            None,  # type: ignore[arg-type]
            None,  # type: ignore[arg-type]
            None,  # type: ignore[arg-type]
            selected_run_id="run:figure-permission-propagation",
            session_id="session:figure-permission-propagation",
            question=question,
            cancellation=CancellationToken(),
        )

    assert observed == [expected_permission]
    assert library_workflow._question_figure_image_contract(question) == (
        expected_permission,
        "v2" if question_permission is not None else "v1",
    )


@pytest.mark.parametrize(
    ("semantic_profile_id", "retrieval_profile", "expected_dispatcher", "image_budget"),
    (
        (
            "ragi-codex-semantic-pipeline.v81",
            RAGI_HYBRID_QWEN3_4B_CLEAN_RERANKER_PILOT_DEPTH32_PROFILE,
            "v1",
            3,
        ),
        (
            "ragi-codex-semantic-pipeline.v82",
            RAGI_HYBRID_QWEN3_4B_CAPTION_DISCOVERY_PILOT_PROFILE,
            "v2",
            3,
        ),
        (
            "ragi-codex-semantic-pipeline.v82",
            RAGI_HYBRID_QWEN3_4B_CAPTION_DISCOVERY_PILOT_PROFILE,
            "v2",
            0,
        ),
    ),
)
def test_question_workflow_routes_exact_profile_to_figure_dispatcher(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    semantic_profile_id: str,
    retrieval_profile,
    expected_dispatcher: str,
    image_budget: int,
) -> None:
    store, ingester = _application(tmp_path, _FixtureReconstructor())
    shutil.copyfile(SOURCE, store.inbox / "figure-route.pdf")
    ingester.process_inbox(run_id="inbox:figure-route")
    snapshot = store.active_snapshot()
    assert snapshot is not None
    authorized = frozenset({snapshot.documents[0].raw_digest})
    profile = semantic_pipeline_profile_by_id(semantic_profile_id)

    def provider_factory(**_kwargs):  # type: ignore[no-untyped-def]
        provider = object.__new__(LocalLibraryProvider)
        provider.snapshot = snapshot
        provider.caption_discovery_enabled = expected_dispatcher == "v2"
        provider.learned_dense_runtime = None
        return provider

    application = DocumentLibraryApplication(
        store,
        reader_variant=ReaderVariant.claim_plan,
        semantic_pipeline_profile=profile,
        retrieval_profile=retrieval_profile,
        retrieval_provider_factory=provider_factory,
        authorized_figure_document_raw_digests=authorized,
    )
    captured: dict[str, object] = {}

    def capture_coordinator(**kwargs):  # type: ignore[no-untyped-def]
        captured["dispatcher"] = kwargs["referenced_figure_dispatcher"]
        raise RuntimeError("captured workflow figure dispatcher")

    monkeypatch.setattr(library_workflow, "WikiMemoryCoordinator", capture_coordinator)
    calls: list[tuple[str, dict[str, object]]] = []

    def spy_v1(**kwargs):  # type: ignore[no-untyped-def]
        calls.append(("v1", kwargs))
        return object()

    def spy_v2(**kwargs):  # type: ignore[no-untyped-def]
        calls.append(("v2", kwargs))
        return object()

    monkeypatch.setattr(library_workflow, "run_referenced_figure_dispatch", spy_v1)
    monkeypatch.setattr(library_workflow, "run_referenced_figure_dispatch_v2", spy_v2)
    with pytest.raises(RuntimeError, match="captured workflow figure dispatcher"):
        application.run_question(
            QuestionSpec(
                question_id="question:figure-route",
                question=FIGURE_QUESTION,
                wiki_title="Figure route",
                maximum_figure_images_per_request=image_budget,
                precomputed_question_requirement_plan=_figure_plan(),
            ),
            session_id="session:figure-route",
            run_id="run:figure-route",
        )
    dispatcher = captured["dispatcher"]
    assert callable(dispatcher)
    dispatcher(
        request_id="request:figure-route",
        question=FIGURE_QUESTION,
        requirement_plan=_figure_plan(),
        active_generation_id=snapshot.generation.generation_id,
        cancellation=threading.Event(),
    )
    assert len(calls) == 1
    route, kwargs = calls[0]
    assert route == expected_dispatcher
    assert kwargs["image_budget"] == image_budget
    assert kwargs["authorized_document_raw_digests"] == authorized
    if expected_dispatcher == "v2":
        assert callable(kwargs["caption_discovery_resolver"])
        assert callable(kwargs["zero_image_budget_trace"])
        assert "selection_contract_version" not in kwargs
    else:
        assert kwargs["selection_contract_version"] == "v2"
        assert "caption_discovery_resolver" not in kwargs


@pytest.mark.parametrize("writer_policy", [None, "approved-claims.v1", "approved-claims.v2", "approved-claims.v3"])
def test_v76_workflow_passes_pair_review_flag_to_answer_slice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    writer_policy: str | None,
) -> None:
    current_writer = writer_policy is not None
    profile = semantic_pipeline_profile_by_id(
        "ragi-codex-semantic-pipeline.v62" if current_writer else "ragi-codex-semantic-pipeline.v76"
    )
    provider = StubSemanticProvider(
        identity=ModelExecutionIdentity(
            provider=SemanticProviderKind.test_stub,
            requested_model_id="stub",
            locality=SemanticLocality.in_process_test,
            client_name="stub",
            client_revision="1",
            client_digest="sha256:" + "6" * 64,
        ),
        responses=(),
    )
    runtime = SemanticRuntime(
        semantic_profile_id=profile.profile_id,
        provider=provider,
        registrations=semantic_task_registrations(profile, writer_input_policy=writer_policy),
        budget=profile.budget,
    )
    session = SimpleNamespace(runtime=runtime, profile=profile, writer_input_policy=writer_policy)
    application = DocumentLibraryApplication(
        DocumentLibraryStore(tmp_path / "v76-pair-review"),
        reader_variant=ReaderVariant.claim_plan,
        semantic_pipeline_profile=profile,
        writer_input_policy=writer_policy,
    )
    captured: dict[str, object] = {}

    def capture_session(_profile, **kwargs):  # type: ignore[no-untyped-def]
        captured["session_policy"] = kwargs["writer_input_policy"]
        return session

    monkeypatch.setattr(library_workflow, "build_semantic_pipeline_session", capture_session)

    def capture_answer_slice(_runtime, **kwargs):  # type: ignore[no-untyped-def]
        captured.update(kwargs)
        raise RuntimeError("captured answer-slice construction")

    monkeypatch.setattr(library_workflow, "SemanticAnswerSlice", capture_answer_slice)

    with pytest.raises(RuntimeError, match="captured answer-slice construction"):
        application._execute_question(
            None,  # type: ignore[arg-type]
            None,  # type: ignore[arg-type]
            None,  # type: ignore[arg-type]
            selected_run_id="run:v76-pair-review",
            session_id="session:v76-pair-review",
            question=QuestionSpec(
                question_id="question:v76-pair-review",
                question="For each subject, give both requested measures.",
                wiki_title="Paired subject measures",
            ),
            cancellation=CancellationToken(),
        )

    assert captured["paired_subject_measure_review"] is (not current_writer)
    assert captured["session_policy"] == writer_policy
    assert captured["claim_bound_draft_evidence"] is current_writer
    assert captured["distributed_narrow_synthesis"] is (writer_policy in {"approved-claims.v2", "approved-claims.v3"})
    assert captured["bounded_material_handoffs"] is (writer_policy == "approved-claims.v3")


def test_question_session_applies_the_benchmark_codex_item_allowlist(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from super_rag.semantic.codex_cli import CodexCliSemanticProvider

    profile = semantic_pipeline_profile_by_id("ragi-codex-semantic-pipeline.v43")
    provider = CodexCliSemanticProvider(
        profile.execution_identity, client_admission_policy="compatible-revision"
    )
    runtime = SimpleNamespace(provider=provider, registrations={})
    application = DocumentLibraryApplication(
        DocumentLibraryStore(tmp_path / "item-allowlist"),
        reader_variant=ReaderVariant.claim_plan,
        semantic_pipeline_profile=profile,
        codex_client_admission_policy="compatible-revision",
        codex_item_type_allowlist=frozenset({"reasoning", "agent_message", "error"}),
    )
    monkeypatch.setattr(
        library_workflow,
        "build_semantic_pipeline_session",
        lambda *_args, **_kwargs: SimpleNamespace(runtime=runtime, profile=profile, writer_input_policy=None),
    )

    with pytest.raises(KeyError):
        application._execute_question(
            None,  # type: ignore[arg-type]
            None,  # type: ignore[arg-type]
            None,  # type: ignore[arg-type]
            selected_run_id="run:item-allowlist",
            session_id="session:item-allowlist",
            question=QuestionSpec(
                question_id="question:item-allowlist",
                question="What does the source say?",
                wiki_title="Item allowlist",
            ),
            cancellation=CancellationToken(),
        )

    assert provider.item_type_allowlist == frozenset({"reasoning", "agent_message", "error"})


def test_reference_recovery_diagnostic_survives_question_result_and_report_round_trip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, app = _application(tmp_path, _FixtureReconstructor())
    shutil.copyfile(SOURCE, store.inbox / "reference-diagnostic.pdf")
    app.process_inbox(run_id="inbox:reference-diagnostic")

    expected = ReferenceRecoveryDiagnostic(
        status="failed",
        stage="provider_selection",
        reason_code="provider_unavailable",
        exception_type="ProviderExecutionError",
        request_count=1,
        provider_selected=False,
        prepared_count=0,
        processed_request_count=0,
        observed_target_count=0,
        observed_context_characters=0,
    )
    original_run = DeterministicRequestRunner.run
    instrumented_calls = 0

    def run_with_reference_diagnostic(self, request):
        nonlocal instrumented_calls
        result = original_run(self, request)
        instrumented_calls += 1
        # Preserve the real run and add only the typed optional diagnostic.  In
        # particular, do not manufacture structural_recovery data.
        result.provider_diagnostics["reference_recovery_diagnostic"] = expected.model_dump(
            mode="json"
        )
        return result

    monkeypatch.setattr(DeterministicRequestRunner, "run", run_with_reference_diagnostic)

    report = app.run_question(
        QuestionSpec(
            question_id="question:reference-diagnostic",
            question="What is the synthetic source entry?",
            wiki_title="Reference diagnostic",
            expected_answer_terms=("Synthetic source entry",),
        ),
        session_id="session:reference-diagnostic",
        run_id="questions:reference-diagnostic",
    )

    assert instrumented_calls >= 1
    result = report.sessions[0].questions[0]
    assert result.structural_recovery is None
    assert result.reference_recovery_diagnostic == expected

    report_path = store.question_report_path("questions:reference-diagnostic")
    assert report_path.is_file()
    persisted = QuestionRunReport.model_validate_json(report_path.read_bytes())
    persisted_result = persisted.sessions[0].questions[0]
    assert persisted_result.structural_recovery is None
    assert persisted_result.reference_recovery_diagnostic == expected
    assert persisted_result.reference_recovery_diagnostic is not None
    assert persisted_result.reference_recovery_diagnostic.model_dump(mode="json") == (
        expected.model_dump(mode="json")
    )

    # A report produced before the optional field existed must remain readable.
    legacy_payload = report.model_dump(mode="json")
    legacy_payload["sessions"][0]["questions"][0].pop("reference_recovery_diagnostic")
    legacy_path = tmp_path / "legacy-question-report.json"
    legacy_path.write_bytes(canonical_json_bytes(legacy_payload))
    legacy = QuestionRunReport.model_validate_json(legacy_path.read_bytes())
    legacy_result = legacy.sessions[0].questions[0]
    assert legacy_result.reference_recovery_diagnostic is None
    assert legacy_result.structural_recovery is None


@pytest.mark.parametrize("text", [
    "Braces {inside} and brackets [inside] are source prose.",
    'A quoted "phrase" and a backslash \\ remain inside the string.',
    "\\" * 5 + '"' + "\\" * 6,
    "\n\tUnicode: café, 中文, 🐙.",
    "A long source passage. " * 5_000,
    "",
], ids=["braces", "quotes", "backslash-parity", "unicode", "long-text", "empty"])
def test_file_backed_array_ranges_preserve_escaped_source_text(text: str) -> None:
    from super_rag.retrieval.file_backed_representations import (
        _canonical_array_object_ranges,
    )

    objects = [
        {"text": text, "nested": {"values": [1, {"quoted": text}, None]}},
        {"text": "Next independently selected artifact."},
    ]
    payload = canonical_json_bytes({"children": objects, "parents": []})
    ranges = _canonical_array_object_ranges(payload, field=b"children")
    assert [payload[start:start + length] for start, length in ranges] == [
        canonical_json_bytes(item).removesuffix(b"\n") for item in objects
    ]
    assert _canonical_array_object_ranges(payload, field=b"parents") == ()


@pytest.mark.parametrize("payload", [
    b'{}',
    b'{"children":[1]}',
    b'{"children":[{',
    b'{"children":[{"text":"unterminated}',
    b'{"children":[{"text":"escaped\\\"}',
    b'{"children":[{};{}]}',
    b'{"children":[{}',
])
def test_file_backed_array_ranges_reject_malformed_boundaries(payload: bytes) -> None:
    from super_rag.retrieval.file_backed_representations import (
        _canonical_array_object_ranges,
    )

    with pytest.raises(ValueError):
        _canonical_array_object_ranges(payload, field=b"children")
