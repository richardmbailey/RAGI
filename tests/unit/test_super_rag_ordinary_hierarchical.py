from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from super_rag.library.application_profiles import (
    hierarchical_document_candidate_application_profile,
)
from super_rag.library.citation_projection import (
    CitationProjection,
    CitationProjectionDocument,
    CitationProjectionEntry,
)
from super_rag.library.contracts import QuestionSpec
from super_rag.library.ordinary_hierarchical import (
    OrdinaryHierarchicalQuestionExecutor,
    _citation_evidence_by_source_leaf_id,
    _citation_label_by_source_leaf_id,
    _resolve_citation_evidence_ids,
    ordinary_inventory_access_digest,
)
from super_rag.library.provider import (
    LocalLibraryProvider,
    reconstruct_retrieval_evidence,
)
from super_rag.library.store import DocumentLibraryStore
from super_rag.library.workflow import (
    DocumentLibraryApplication,
    OrdinaryHierarchicalAnswerBridge,
    OrdinaryHierarchicalQuestionContext,
)
from super_rag.retrieval.adaptive_reading_strategy import OrdinaryHybridRouteAdmission
from super_rag.retrieval.answer_detail import AdaptiveContextMode
from super_rag.retrieval.answer_pipeline import ReaderVariant
from super_rag.retrieval.context_inventory import (
    CODEX_LUNA_BYTE_BOUND_CONTEXT_INVENTORY_PROFILE_V2,
    ContextInventoryArtifactStore,
    build_context_inventory,
)
from super_rag.retrieval.contracts import (
    AnswerRequirement,
    CitationDecision,
    QuestionRequirementPlan,
    RequirementKind,
    text_digest,
)
from super_rag.retrieval.hierarchical_document_runtime import (
    HierarchicalDocumentExecution,
    HierarchicalDocumentExecutionDisposition,
)
from super_rag.retrieval.local_index import IndexedLeaf
from super_rag.retrieval.semantic_answer_slice import SemanticAnswerSlice
from super_rag.retrieval.source_scope_dossiers import (
    PersistentSourceScopeCheckpointStore,
    SourceScopeReaderProposal,
)
from super_rag.retrieval.sufficiency import AnswerDisposition
from super_rag.runtime.executor import CancellationToken
from super_rag.semantic.contracts import SemanticDisclosureClass
from super_rag.semantic.profiles import semantic_pipeline_profile_by_id
from super_rag.semantic.runtime import SemanticRuntime, SemanticRuntimeBudget
from super_rag.semantic.testing import StubSemanticProvider
from super_rag.wiki.routing_contracts import (
    PRODUCTION_EVIDENCE_LANES,
    QUERY_PLANNED_EVIDENCE_LANES,
)
from tests.unit.test_super_rag_context_inventory import _snapshot_and_bundle
from tests.unit.test_super_rag_document_library import (
    SOURCE,
    _Clock,
    _FixtureReconstructor,
    _SingleRequirementPlanner,
)
from tests.unit.test_super_rag_preserved_semantic_answer import (
    _answer as _preserved_answer,
)
from tests.unit.test_super_rag_preserved_semantic_answer import (
    _request as _preserved_request,
)


def _document_plan(question: str, *, document_id: str | None = None) -> QuestionRequirementPlan:
    return QuestionRequirementPlan(
        plan_id="plan:ordinary-hierarchical",
        query_digest=text_digest(question),
        answer_shape="Explain the source-grounded result.",
        requirements=[
            AnswerRequirement(
                requirement_id="requirement:result",
                kind=RequirementKind.requested_item,
                query_anchor="reported result",
                requested_value="the reported result",
                slot=1,
                citation_decision=CitationDecision.required,
            )
        ],
        planner_version="ordinary-hierarchical-test.v1",
        proposal_version="ordinary-hierarchical-test.v1",
        adaptive_context_modes=(AdaptiveContextMode.document_complete,),
        adaptive_context_document_ids=(document_id,) if document_id else (),
    )


def test_ordinary_question_path_invokes_hierarchical_executor_and_returns_its_answer(
    tmp_path: Path,
) -> None:
    store = DocumentLibraryStore(tmp_path / "library")
    calls: list[OrdinaryHierarchicalQuestionContext] = []

    def execute(
        context: OrdinaryHierarchicalQuestionContext,
    ) -> OrdinaryHierarchicalAnswerBridge:
        calls.append(context)
        answer = _preserved_answer(_preserved_request())
        evidence_id = context.baseline_observation.source_leaves[0].evidence_id
        reviewed_text = context.baseline_observation.returned_text_by_evidence_id[evidence_id]
        claim = answer.claims.claims[0].model_copy(update={"exact_quote": reviewed_text})
        answer = answer.model_copy(
            update={
                "claims": answer.claims.model_copy(update={"claims": (claim,)}),
                "evidence_pack": answer.evidence_pack.model_copy(
                    update={
                        "question_digest": text_digest(context.question.question),
                        "answer_contract_digest": (context.question_plan.answer_contract_digest),
                        "answer_contract_review_digest": (
                            context.question_plan.answer_contract_review_digest
                        ),
                        "answer_disposition": AnswerDisposition.qualified_answer,
                    }
                ),
                "evidence_limitations": (
                    "One internal source reference could not be followed safely.",
                ),
            }
        )
        return OrdinaryHierarchicalAnswerBridge(
            semantic_answer=answer,
            execution=cast(HierarchicalDocumentExecution, object()),
            semantic_evidence_id_by_alias={"E1": evidence_id, "E2": evidence_id},
            technical_details={"route": "ordinary-test"},
        )

    app = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(),
        now=_Clock(),
        semantic_pipeline_profile=semantic_pipeline_profile_by_id(
            "ragi-codex-semantic-pipeline.v46"
        ),
        reader_variant=ReaderVariant.claim_plan,
        evidence_lane_profile=QUERY_PLANNED_EVIDENCE_LANES,
        ordinary_hierarchical_executor=execute,
    )
    app.initialize()
    source = store.inbox / "source.pdf"
    shutil.copyfile(SOURCE, source)
    app.process_document(source, run_id="service:ordinary-hierarchical-source")
    question = "What is the synthetic source entry?"
    plan = _document_plan(question)

    report = app.run_question(
        QuestionSpec(
            question_id="question:ordinary-hierarchical",
            question=question,
            wiki_title="Ordinary hierarchical path",
            precomputed_question_requirement_plan=plan,
        ),
        session_id="session:ordinary-hierarchical",
        run_id="service:ordinary-hierarchical-question",
    )

    result = report.sessions[0].questions[0]
    assert result.answer_text == _preserved_answer(_preserved_request()).answer_text, (
        result.terminal_outcome,
        result.diagnostic_cause,
        result.processing_notes,
        result.evidence_limitations,
    )
    assert result.candidate_lanes_ran == (
        "fresh_retrieval",
        "hierarchical_document_reading",
    )
    assert len(calls) == 1
    assert calls[0].question_plan == plan
    assert calls[0].baseline_observation.source_leaves
    (evidence_id,) = result.evidence_ids
    reviewed_text = calls[0].baseline_observation.returned_text_by_evidence_id[evidence_id]
    passage = result.citation_passages[evidence_id]
    assert passage is not None
    assert passage.content_digest == text_digest(reviewed_text)
    assert passage.ranges == ((0, len(reviewed_text)),)
    assert result.hierarchical_document_reading == {"route": "ordinary-test"}
    assert result.evidence_limitations == (
        "One internal source reference could not be followed safely.",
    )
    assert result.performance is not None
    assert result.wiki_admission_status == "accepted"
    assert result.graph_publication_status == "published"


def test_exact_reviewed_contract_skips_fresh_hierarchical_reading(tmp_path: Path) -> None:
    store = DocumentLibraryStore(tmp_path / "library")
    calls: list[OrdinaryHierarchicalQuestionContext] = []

    def execute(
        context: OrdinaryHierarchicalQuestionContext,
    ) -> OrdinaryHierarchicalAnswerBridge:
        calls.append(context)
        answer = _preserved_answer(_preserved_request())
        evidence_id = context.baseline_observation.source_leaves[0].evidence_id
        return OrdinaryHierarchicalAnswerBridge(
            semantic_answer=answer.model_copy(
                update={
                    "evidence_pack": answer.evidence_pack.model_copy(
                        update={
                            "question_digest": text_digest(context.question.question),
                            "answer_contract_digest": context.question_plan.answer_contract_digest,
                            "answer_contract_review_digest": (
                                context.question_plan.answer_contract_review_digest
                            ),
                        }
                    )
                }
            ),
            execution=cast(HierarchicalDocumentExecution, object()),
            semantic_evidence_id_by_alias={"E1": evidence_id, "E2": evidence_id},
            technical_details={"route": "ordinary-exact-reuse-test"},
        )

    app = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(),
        now=_Clock(),
        semantic_pipeline_profile=semantic_pipeline_profile_by_id(
            "ragi-codex-semantic-pipeline.v46"
        ),
        reader_variant=ReaderVariant.claim_plan,
        evidence_lane_profile=PRODUCTION_EVIDENCE_LANES,
        question_requirement_planner=_SingleRequirementPlanner(),
        ordinary_hierarchical_executor=execute,
    )
    app.initialize()
    shutil.copyfile(SOURCE, store.inbox / "source.pdf")
    app.process_document(source=store.inbox / "source.pdf", run_id="source:exact-repeat")
    question = "What is the synthetic source entry?"
    spec = QuestionSpec(
        question_id="question:ordinary-exact:first",
        question=question,
        wiki_title="Ordinary hierarchical exact repeat",
        precomputed_question_requirement_plan=_document_plan(question),
    )

    first = app.run_question(
        spec,
        session_id="session:ordinary-exact:first",
        run_id="run:ordinary-exact:first",
    ).sessions[0].questions[0]
    assert first.wiki_admission_status == "accepted", (
        first.wiki_admission_status,
        first.terminal_outcome,
        first.diagnostic_cause,
    )
    repeated = app.run_question(
        spec.model_copy(update={"question_id": "question:ordinary-exact:repeat"}),
        session_id="session:ordinary-exact:repeat",
        run_id="run:ordinary-exact:repeat",
    ).sessions[0].questions[0]

    assert repeated.exact_answer_candidate_decision is not None
    assert repeated.exact_answer_candidate_decision.reason_code == "candidate_found"
    assert repeated.exact_memory_shortcut_used is True
    assert len(calls) == 1
    assert repeated.performance is not None
    assert repeated.performance.retrieval_calls == 0
    assert repeated.answer_text == first.answer_text


def test_raw_pdf_leaves_resolve_to_their_authenticated_merged_citation() -> None:
    first = IndexedLeaf(
        leaf_id="leaf:raw:1",
        generation_id="generation:raw-citation",
        document_id="document:raw-citation",
        text="The first visual line continues",
        content_digest=text_digest("The first visual line continues"),
        page_index=0,
        element_ids=("element:raw:1",),
        source_order=1,
        modality="paragraph",
    )
    second = IndexedLeaf(
        leaf_id="leaf:raw:2",
        generation_id="generation:raw-citation",
        document_id="document:raw-citation",
        text="onto the second line.",
        content_digest=text_digest("onto the second line."),
        page_index=0,
        element_ids=("element:raw:2",),
        source_order=2,
        modality="paragraph",
    )
    reconstructed = reconstruct_retrieval_evidence((first, second))
    assert len(reconstructed) == 1
    merged = reconstructed[0]
    evidence_id = "source-leaf:" + merged.leaf_id.removeprefix("leaf:")
    projection = CitationProjection(
        generation_id="generation:raw-citation",
        corpus_root_digest="sha256:" + "1" * 64,
        corpus_manifest_digest="sha256:" + "2" * 64,
        snapshot_digest="sha256:" + "3" * 64,
        documents=(
            CitationProjectionDocument(
                document_id="document:raw-citation",
                document_name="raw-citation.pdf",
            ),
        ),
        entries=(
            CitationProjectionEntry(
                evidence_id=evidence_id,
                document_index=0,
                page_index=0,
                source_leaf_id=merged.leaf_id,
                content_digest=merged.content_digest,
                excerpt=merged.text,
            ),
        ),
    )

    resolved = _citation_evidence_by_source_leaf_id(
        source_leaves=(first, second),
        citation_projection=projection,
    )
    labels = _citation_label_by_source_leaf_id(
        source_leaves=(first, second),
        document_name_by_id={"document:raw-citation": "raw-citation.pdf"},
    )

    assert resolved == {
        first.leaf_id: evidence_id,
        second.leaf_id: evidence_id,
        merged.leaf_id: evidence_id,
    }
    assert labels == {
        first.leaf_id: "[raw-citation.pdf, page 1, paragraph]",
        second.leaf_id: "[raw-citation.pdf, page 1, paragraph]",
    }


def test_hierarchical_citation_projection_rejects_any_unresolved_review_alias() -> None:
    with pytest.raises(ValueError, match="unresolved citation aliases"):
        _resolve_citation_evidence_ids(
            {"E1": "source-leaf:one"},
            ("E1", "E2"),
        )


def _production_context(tmp_path: Path):
    snapshot, structure, bundle = _snapshot_and_bundle(include_exclusion=False)
    access_scope = frozenset({"public"})
    access_digest = ordinary_inventory_access_digest(access_scope)
    inventory = build_context_inventory(
        snapshot=snapshot,
        paragraph_structures=(structure,),
        paragraph_bundles=(bundle,),
        access_partition_digest=access_digest,
        profile=CODEX_LUNA_BYTE_BOUND_CONTEXT_INVENTORY_PROFILE_V2,
    )
    inventory_store = ContextInventoryArtifactStore(tmp_path / "inventory")
    inventory_store.publish(inventory)
    baseline = LocalLibraryProvider(
        snapshot,
        paragraph_bundles=(bundle,),
    ).retrieve("What are the results?", generation=snapshot.generation)
    candidate = hierarchical_document_candidate_application_profile()
    semantic_runtime = SemanticRuntime(
        semantic_profile_id="ordinary-base-runtime.v1",
        provider=StubSemanticProvider(
            identity=candidate.scope_semantic_provider_identity,
            responses=(),
        ),
        registrations=(
            SourceScopeReaderProposal.registration(SemanticDisclosureClass.service_source_text),
        ),
        budget=SemanticRuntimeBudget(
            maximum_attempts=2,
            maximum_completed_calls=1,
            maximum_failed_attempts=1,
            maximum_wall_seconds=30,
            maximum_input_tokens=1_000,
            maximum_output_tokens=1_000,
        ),
    )
    context = OrdinaryHierarchicalQuestionContext(
        snapshot=snapshot,
        question=QuestionSpec(
            question_id="question:production-bridge",
            question="What are the results?",
            wiki_title="Production bridge",
        ),
        question_plan=_document_plan("What are the results?", document_id="document:inventory"),
        request_id="request:production-bridge",
        allowed_access_scope=access_scope,
        pinned_scope_digest=text_digest("production-bridge-scope"),
        baseline_observation=baseline,
        semantic_runtime=semantic_runtime,
        answer_slice=cast(SemanticAnswerSlice, object()),
        cancellation=CancellationToken(),
        progress=None,
    )
    library_store = DocumentLibraryStore(tmp_path / "library")
    library_store.initialize()
    executor = OrdinaryHierarchicalQuestionExecutor(
        store=library_store,
        inventory_store=inventory_store,
        checkpoint_store=PersistentSourceScopeCheckpointStore(tmp_path / "checkpoints"),
        retrieval_profile_id=candidate.base_retrieval_profile_id,
        retrieval_profile_digest=candidate.base_retrieval_profile_digest,
    )
    return context, executor


def test_production_bridge_calls_real_coordinator_boundary_with_ordinary_route(
    tmp_path: Path,
    monkeypatch,
) -> None:
    context, executor = _production_context(tmp_path)
    observed: dict[str, object] = {}

    def capture(**kwargs):
        observed.update(kwargs)
        return SimpleNamespace(
            trace=SimpleNamespace(
                disposition=HierarchicalDocumentExecutionDisposition.focused_fallback
            )
        )

    monkeypatch.setattr(
        "super_rag.library.ordinary_hierarchical.execute_hierarchical_document_candidate",
        capture,
    )

    assert executor(context) is None
    assert isinstance(observed["route_allowlist"], OrdinaryHybridRouteAdmission)
    assert observed["baseline_observation"] is context.baseline_observation
    assert observed["execution_mode"] == "authorized_service"
    assert observed["routing_readiness"] is None
    answer_contract = observed["answer_contract"]
    assert answer_contract.answer_contract_digest == context.question_plan.answer_contract_digest
    assert answer_contract.answer_contract_review_digest == (
        context.question_plan.answer_contract_review_digest
    )
    assert answer_contract.answer_brief.startswith(context.question_plan.answer_shape)
    assert answer_contract.maximum_output_characters == (
        context.question_plan.max_output_characters
    )


def test_production_bridge_accepts_the_preflight_admitted_newer_codex_client(
    tmp_path: Path,
    monkeypatch,
) -> None:
    context, executor = _production_context(tmp_path)
    runtime = context.semantic_runtime
    assert isinstance(runtime, SemanticRuntime)
    provider = runtime.provider
    assert isinstance(provider, StubSemanticProvider)
    provider._identity = provider.identity.model_copy(
        update={
            "client_revision": "0.150.0-alpha.8",
            "client_digest": "sha256:" + "f" * 64,
        }
    )
    observed: dict[str, object] = {}

    def capture(**kwargs):
        observed.update(kwargs)
        return SimpleNamespace(
            trace=SimpleNamespace(
                disposition=HierarchicalDocumentExecutionDisposition.focused_fallback
            )
        )

    monkeypatch.setattr(
        "super_rag.library.ordinary_hierarchical.execute_hierarchical_document_candidate",
        capture,
    )

    assert executor(context) is None
    assert observed["execution_mode"] == "authorized_service"


def test_production_bridge_falls_back_before_coordinator_when_inventory_is_missing(
    tmp_path: Path,
    monkeypatch,
) -> None:
    context, executor = _production_context(tmp_path)
    executor = OrdinaryHierarchicalQuestionExecutor(
        store=executor.store,
        inventory_store=ContextInventoryArtifactStore(tmp_path / "missing-inventory"),
        checkpoint_store=executor.checkpoint_store,
        retrieval_profile_id=executor.retrieval_profile_id,
        retrieval_profile_digest=executor.retrieval_profile_digest,
    )

    def unexpected(**_kwargs):
        raise AssertionError("coordinator must not run without prepared inventory")

    monkeypatch.setattr(
        "super_rag.library.ordinary_hierarchical.execute_hierarchical_document_candidate",
        unexpected,
    )

    assert executor(context) is None
