"""Authenticated paragraph-generation migration and activation tests."""

from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import pytest

from super_rag.corpus.canonical import HashDomain, hash_content
from super_rag.ingestion.contracts import DocumentIR, DocumentReconstructionRecord
from super_rag.ingestion.projection import project_document_ir
from super_rag.ingestion.serialization import (
    RECONSTRUCTION_JSON_VERSION,
    reconstruction_json_bytes,
)
from super_rag.library.contracts import CorpusSnapshot, QuestionSpec
from super_rag.library.migration import (
    ParagraphMigrationFailureStage,
    activate_paragraph_generation,
    paragraph_generation_needs_rebuild,
    prepare_paragraph_migration,
    rollback_paragraph_generation,
)
from super_rag.library.provider import (
    RAGI_ADAPTIVE_CONTEXT_PROFILE,
    RAGI_DOCUMENT_ROUTING_PHASE1_PROFILE,
    RAGI_PARAGRAPH_CHILD_PARENT_PROFILE,
    RAGI_PARAGRAPH_CHILD_PROFILE,
    RAGI_PARAGRAPH_PARENT_PROFILE,
    LocalLibraryIndexCache,
    LocalLibraryProvider,
    _bounded_child_parent_routes,
    _direct_answer_query_terms,
    _has_direct_answer_opening,
    _index_cache_key,
    _is_direct_structured_evidence_leaf,
    _is_substantive_paragraph_retrieval_text,
    _order_fused_paragraph_hits,
    _paragraph_query_lanes,
    _paragraph_query_wave,
    _prioritize_substantive_paragraph_lane_hits,
    _trim_leading_page_number,
)
from super_rag.library.store import DocumentLibraryStore
from super_rag.library.workflow import DocumentLibraryApplication, ReconstructedDocument
from super_rag.retrieval.answer_detail import (
    ADAPTIVE_ANSWER_DETAIL_POLICY_V1,
    AdaptiveContextMode,
    AnswerDetailPreference,
)
from super_rag.retrieval.claim_verification import ClaimEvidence
from super_rag.retrieval.contracts import (
    ContextItemRole,
    DocumentRetrievalScope,
    RequirementTaskRole,
    TerminalOutcomeKind,
    canonical_digest,
    canonical_json_bytes,
    text_digest,
)
from super_rag.retrieval.local_index import (
    IndexedLeaf,
    LocalIndexDocument,
    LocalIndexDocumentSearchHit,
    LocalIndexKind,
    LocalSearchHit,
    representation_index_document,
)
from super_rag.retrieval.paragraph_chunking import (
    ParagraphChunkingProfile,
    ParagraphRepresentationBundle,
)
from super_rag.retrieval.query_planning import (
    SEMANTIC_QUESTION_PLANNING_COMPILER_V4_VERSION,
)
from super_rag.retrieval.representations import RepresentationArtifact
from super_rag.retrieval.semantic_capabilities import (
    AdaptiveSemanticObligationQuestionPlanProposal,
    ConciseSemanticQuestionRequirementProposal,
    ConciseSemanticRetrievalObligationProposal,
    SemanticQuestionPlanProposal,
    SemanticQuestionRequirementProposal,
    _compile_question_plan,
)
from super_rag.runtime.executor import (
    DeterministicRequestRunner,
    RunnerRequest,
    RuntimeRetrievalProvider,
    _prefer_coherent_paragraph_evidence,
)

FIXTURES = Path("tests/fixtures/document_reconstruction/v1")
SOURCE = FIXTURES / "sources" / "born-digital-simple.pdf"
GOLDEN = FIXTURES / "golden" / "born-digital-simple"


class _FixtureReconstructor:
    def reconstruct(
        self,
        source: Path,
        *,
        run_id: str,
        document_id: str,
        document_version: str,
    ) -> ReconstructedDocument:
        del run_id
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
                "markdown": projection.markdown.encode(),
                "reconstruction": reconstruction_json_bytes(reconstruction),
            },
        )


def _v4_library(tmp_path: Path) -> tuple[DocumentLibraryStore, str]:
    store = DocumentLibraryStore(tmp_path / "library")
    app = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(),
        now=lambda: datetime(2026, 8, 4, 10, 0, tzinfo=UTC),
    )
    app.initialize()
    source = store.inbox / "fixture.pdf"
    shutil.copyfile(SOURCE, source)
    app.process_document(source, run_id="inbox:paragraph-migration")
    active = store.active_snapshot()
    assert active is not None
    initial_v5_path = store.corpus_generations / (
        active.generation.generation_id.replace(":", "-") + ".json"
    )
    leaf_seeds = [
        leaf.model_dump(mode="json", exclude={"generation_id"}) for leaf in active.leaves
    ]
    root_digest = canonical_digest(
        {
            "documents": [item.model_dump(mode="json") for item in active.documents],
            "leaves": leaf_seeds,
        }
    )
    generation_id = f"corpus-generation:{root_digest.removeprefix('sha256:')[:48]}"
    generation = {
        "schema_version": "super-rag.v1",
        "generation_id": generation_id,
        "manifest_digest": canonical_digest(
            {
                "generation_id": generation_id,
                "corpus_root_digest": root_digest,
                "activation_sequence": active.generation.activation_sequence,
                "document_digests": [item.raw_digest for item in active.documents],
            }
        ),
        "corpus_root_digest": root_digest,
        "activation_sequence": active.generation.activation_sequence,
    }
    payload = {
        "schema_version": "super-rag-library-corpus.v4",
        "generation": generation,
        "created_at": active.created_at,
        "documents": [item.model_dump(mode="json") for item in active.documents],
        "leaves": [{**seed, "generation_id": generation_id} for seed in leaf_seeds],
    }
    snapshot_path = store.corpus_generations / f"{generation_id.replace(':', '-')}.json"
    snapshot_path.write_bytes(canonical_json_bytes(payload))
    store.active_corpus_path.write_bytes(
        canonical_json_bytes(
            {"generation_id": generation_id, "snapshot_digest": canonical_digest(payload)}
        )
    )
    initial_v5_path.unlink()
    initial_v5_manifest = store.citation_projection_manifest_path(
        active.generation.generation_id
    )
    if initial_v5_manifest.exists():
        initial_v5_manifest.unlink()
    store.clear_citation_projection_cache()
    assert store.active_snapshot() is not None
    return store, generation_id


def _fresh_v5_library(tmp_path: Path) -> tuple[DocumentLibraryStore, CorpusSnapshot]:
    store = DocumentLibraryStore(tmp_path / "library")
    app = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(),
        now=lambda: datetime(2026, 8, 4, 10, 0, tzinfo=UTC),
    )
    app.initialize()
    source = store.inbox / "fixture.pdf"
    shutil.copyfile(SOURCE, source)
    app.process_document(source, run_id="inbox:fresh-v5")
    snapshot = store.active_snapshot()
    assert snapshot is not None
    return store, snapshot


def test_fresh_and_migrated_paragraph_bundles_are_byte_identical(tmp_path: Path) -> None:
    fresh_store, fresh = _fresh_v5_library(tmp_path / "fresh")
    migrated_store, _ = _v4_library(tmp_path / "migrated")
    result = prepare_paragraph_migration(migrated_store, declared_languages={})
    migrated = migrated_store.load_snapshot(result.successor_generation_id)

    assert fresh.schema_version == migrated.schema_version == "super-rag-library-corpus.v5"
    assert fresh.generation.generation_id == migrated.generation.generation_id
    assert fresh.paragraph_artifacts == migrated.paragraph_artifacts
    fresh_reference = fresh.paragraph_artifacts[0]
    migrated_reference = migrated.paragraph_artifacts[0]
    assert (fresh_store.root / fresh_reference.structure_relative_path).read_bytes() == (
        migrated_store.root / migrated_reference.structure_relative_path
    ).read_bytes()
    assert (fresh_store.root / fresh_reference.bundle_relative_path).read_bytes() == (
        migrated_store.root / migrated_reference.bundle_relative_path
    ).read_bytes()
    fresh_indexes = sorted(
        path.read_bytes() for path in (fresh_store.paragraph_artifacts / "indexes").glob("*.json")
    )
    migrated_indexes = sorted(
        path.read_bytes()
        for path in (migrated_store.paragraph_artifacts / "indexes").glob("*.json")
    )
    assert fresh_indexes == []
    assert len(migrated_indexes) == 2


def test_migrated_corpus_reopens_with_a_normalized_regional_language(tmp_path: Path) -> None:
    store, predecessor_id = _v4_library(tmp_path)
    document, = store.load_snapshot(predecessor_id).documents
    result = prepare_paragraph_migration(store, declared_languages={document.document_id: "FR-CA"})
    snapshot = store.load_snapshot(result.successor_generation_id)
    reference, = snapshot.paragraph_artifacts
    assert reference.declared_language == "fr"


def test_fresh_publication_does_not_write_unreferenced_paragraph_indexes(
    tmp_path: Path,
) -> None:
    store, snapshot = _fresh_v5_library(tmp_path)

    assert snapshot.paragraph_artifacts
    assert not list((store.paragraph_artifacts / "indexes").glob("*.json"))


def test_paragraph_child_search_expands_parent_and_returns_coherent_mapped_evidence(
    tmp_path: Path,
) -> None:
    store, snapshot = _fresh_v5_library(tmp_path)
    provider = LocalLibraryProvider(
        snapshot,
        top_k=2,
        profile=RAGI_PARAGRAPH_CHILD_PARENT_PROFILE,
        paragraph_bundles=store.load_paragraph_bundles(snapshot),
    )

    observation = provider.retrieve(
        "invented words reconstruction",
        generation=snapshot.generation,
    )

    assert observation.source_leaves
    assert observation.answer_text
    assert len(observation.answer_text) <= (
        RAGI_PARAGRAPH_CHILD_PARENT_PROFILE.parent_context_budget_characters
    )
    assert observation.diagnostics["paragraph_mode"] == "child_parent"
    assert any(
        item["parent_representation_id"] is not None
        for item in observation.diagnostics["selected_routes"]
    )
    assert len(observation.diagnostics["selected_routes"]) <= provider.top_k
    assert all(
        not leaf_id.startswith("leaf:retrieval-unit:")
        for leaf_id in observation.candidate_source_leaf_ids
    )
    evidence_sources = [
        source
        for source in observation.source_leaves
        if source.leaf_id in observation.candidate_source_leaf_ids
        and source.leaf_id.startswith("leaf:paragraph-evidence:")
    ]
    assert evidence_sources
    parent_texts = {
        parent.retrieval_text
        for bundle in store.load_paragraph_bundles(snapshot)
        for parent in bundle.parents
    }
    atomic_element_ids = {
        element_id for leaf in snapshot.leaves for element_id in leaf.element_ids
    }
    for source in evidence_sources:
        returned_text = observation.returned_text_by_evidence_id[source.evidence_id]
        assert returned_text in parent_texts
        assert set(source.element_ids).issubset(atomic_element_ids)


def test_parent_context_exposes_coherent_sibling_paragraphs_not_raw_visual_lines(
    tmp_path: Path,
) -> None:
    store, snapshot = _fresh_v5_library(tmp_path)
    bundles = store.load_paragraph_bundles(snapshot)
    provider = LocalLibraryProvider(
        snapshot,
        top_k=1,
        profile=RAGI_PARAGRAPH_CHILD_PARENT_PROFILE,
        paragraph_bundles=bundles,
    )

    observation = provider.retrieve(
        "invented words reconstruction",
        generation=snapshot.generation,
    )

    route = observation.diagnostics["selected_routes"][0]
    parent_id = route["parent_representation_id"]
    parent = next(
        parent
        for bundle in bundles
        for parent in bundle.parents
        if parent.reference.representation_id == parent_id
    )
    children = {
        child.reference.representation_id: child
        for bundle in bundles
        for child in bundle.children
    }
    expected_texts = {
        children[child_id].retrieval_text for child_id in parent.child_representation_ids
    }
    returned_texts = set(observation.returned_text_by_evidence_id.values())

    assert expected_texts <= returned_texts
    assert any(
        source.leaf_id.startswith("leaf:paragraph-evidence:")
        for source in observation.source_leaves
    )
    assert all(
        source.leaf_id.startswith("leaf:paragraph-evidence:")
        or source.citation_label.rstrip().endswith("heading]")
        for source in observation.source_leaves
    )


def test_paragraph_quality_classification_demotes_structural_and_fragmentary_text() -> None:
    assert not _is_substantive_paragraph_retrieval_text(
        "Systems and Models",
        section_path=("4. Systems and Models",),
    )
    assert not _is_substantive_paragraph_retrieval_text(
        "What Are Dynamical Systems?",
        section_path=("3.1. WHAT ARE DYNAMICAL SYSTEMS?",),
    )
    assert not _is_substantive_paragraph_retrieval_text(
        "4.2 Systems and Models . . . . . . . . 37",
        section_path=("Contents",),
    )
    assert not _is_substantive_paragraph_retrieval_text(
        "What Are Dynamical Systems?",
        section_path=(),
    )
    assert not _is_substantive_paragraph_retrieval_text(
        "simulation method, 105, 117",
        section_path=("Index",),
    )
    assert not _is_substantive_paragraph_retrieval_text(
        "The update proceeds from the current state and",
        section_path=("Simulation",),
    )
    assert not _is_substantive_paragraph_retrieval_text(
        "and try to compare the alternatives.",
        section_path=("Simulation",),
    )
    assert _is_substantive_paragraph_retrieval_text(
        "The update proceeds from the current state.",
        section_path=("Simulation",),
    )


def test_paragraph_quality_ordering_precedes_per_lane_lexical_protection(
    tmp_path: Path,
) -> None:
    store, snapshot = _fresh_v5_library(tmp_path)
    bundle = store.load_paragraph_bundles(snapshot)[0]
    substantive = next(
        item
        for item in bundle.children
        if _is_substantive_paragraph_retrieval_text(
            item.retrieval_text or "",
            section_path=item.section_path,
        )
    )
    structural = substantive.model_copy(
        update={
            "reference": substantive.reference.model_copy(
                update={
                    "representation_id": "representation:paragraph_child:structural",
                    "content_digest": text_digest("Systems and Models"),
                }
            ),
            "retrieval_text": "Systems and Models",
            "section_path": ("Systems and Models",),
        }
    )
    artifacts = {
        item.reference.representation_id: item
        for item in (structural, substantive)
    }
    source_leaves = {leaf.leaf_id: leaf for leaf in snapshot.leaves}
    documents = {
        f"index-document:{item.reference.representation_id}": (
            representation_index_document(item, source_leaves=source_leaves)
        )
        for item in (structural, substantive)
    }
    structural_id = f"index-document:{structural.reference.representation_id}"
    substantive_id = f"index-document:{substantive.reference.representation_id}"
    hits = {
        "retrieval-lane:original": (
            LocalIndexDocumentSearchHit(
                index_document_id=structural_id,
                score=2.0,
                rank=1,
                index_kind=LocalIndexKind.lexical_bm25,
            ),
            LocalIndexDocumentSearchHit(
                index_document_id=substantive_id,
                score=1.0,
                rank=2,
                index_kind=LocalIndexKind.lexical_bm25,
            ),
        )
    }

    ordered = _prioritize_substantive_paragraph_lane_hits(
        hits,
        documents=documents,
        representations=artifacts,
    )

    assert tuple(
        item.index_document_id for item in ordered["retrieval-lane:original"]
    ) == (substantive_id, structural_id)


def test_reranker_order_survives_substantive_priority_and_child_parent_cap(
    tmp_path: Path,
) -> None:
    store, snapshot = _fresh_v5_library(tmp_path)
    bundle = store.load_paragraph_bundles(snapshot)[0]
    template = next(
        item
        for item in bundle.children
        if _is_substantive_paragraph_retrieval_text(
            item.retrieval_text or "",
            section_path=item.section_path,
        )
    )
    target_text = (
        "it has achieved its long-term net zero target with residual emissions "
        "neutralised by permanent greenhouse gas removals, according to reports "
        "verified by an independent third party."
    )
    prose_texts = tuple(
        f"A coherent explanatory paragraph {rank} describes evidence and reporting."
        for rank in range(1, 7)
    )
    texts = (target_text, *prose_texts)
    artifacts: dict[str, RepresentationArtifact] = {}
    documents: dict[str, LocalIndexDocument] = {}
    hits: list[LocalIndexDocumentSearchHit] = []
    source_leaves = {leaf.leaf_id: leaf for leaf in snapshot.leaves}

    for rank, text in enumerate(texts, start=1):
        representation_id = f"representation:reranked:{rank}"
        artifact = template.model_copy(
            update={
                "reference": template.reference.model_copy(
                    update={
                        "representation_id": representation_id,
                        "content_digest": text_digest(text),
                    }
                ),
                "retrieval_text": text,
                "section_path": (),
            }
        )
        artifacts[representation_id] = artifact
        document = representation_index_document(
            artifact,
            source_leaves=source_leaves,
        )
        documents[document.index_document_id] = document
        hits.append(
            LocalIndexDocumentSearchHit(
                index_document_id=document.index_document_id,
                score=1.0 / rank,
                rank=rank,
                index_kind=LocalIndexKind.dense_semantic,
            )
        )

    assert not _is_substantive_paragraph_retrieval_text(target_text)
    reranked = _order_fused_paragraph_hits(
        tuple(hits),
        reranked=True,
        documents=documents,
        representations=artifacts,
    )
    structured = tuple(
        LocalSearchHit(
            leaf_id=f"leaf:table-cell:{rank}",
            score=1.0 / rank,
            rank=rank,
            index_kind=LocalIndexKind.lexical_bm25,
        )
        for rank in range(1, 3)
    )
    routes = _bounded_child_parent_routes(reranked, structured, top_k=8)

    assert routes[0][1] == hits[0].index_document_id
    assert sum(route[0] == "paragraph_child" for route in routes) == 6
    assert sum(route[0] == "source_leaf" for route in routes) == 2

    unreranked = _order_fused_paragraph_hits(
        tuple(hits),
        reranked=False,
        documents=documents,
        representations=artifacts,
    )
    assert unreranked[0].index_document_id == hits[1].index_document_id


def test_child_parent_routes_reserve_most_slots_for_coherent_paragraphs() -> None:
    paragraphs = tuple(
        LocalIndexDocumentSearchHit(
            index_document_id=f"index-document:paragraph:{rank}",
            score=1.0 / rank,
            rank=rank,
            index_kind=LocalIndexKind.lexical_bm25,
        )
        for rank in range(1, 9)
    )
    structured = tuple(
        LocalSearchHit(
            leaf_id=f"leaf:table-cell:{rank}",
            score=1.0 / rank,
            rank=rank,
            index_kind=LocalIndexKind.lexical_bm25,
        )
        for rank in range(1, 9)
    )

    routes = _bounded_child_parent_routes(paragraphs, structured, top_k=8)

    assert [route[0] for route in routes] == [
        "paragraph_child",
        "paragraph_child",
        "paragraph_child",
        "paragraph_child",
        "paragraph_child",
        "paragraph_child",
        "source_leaf",
        "source_leaf",
    ]
    assert _bounded_child_parent_routes(paragraphs, structured, top_k=1)[0][0] == (
        "paragraph_child"
    )
    assert _bounded_child_parent_routes((), structured, top_k=1)[0][0] == "source_leaf"


def test_direct_answer_ranking_promotes_definition_openings_without_topic_rules() -> None:
    query_terms = {"state", "space"}

    assert _has_direct_answer_opening(
        "A state space is a set in which every possible state has a unique location.",
        query_terms=query_terms,
    )
    assert _has_direct_answer_opening(
        "This section introduces a useful framework. "
        "A state space is a set in which every possible state has a unique location.",
        query_terms=query_terms,
    )
    assert not _has_direct_answer_opening(
        "This section discusses trajectories and other related ideas.",
        query_terms=query_terms,
    )
    assert not _has_direct_answer_opening(
        "This is background about state-space trajectories.",
        query_terms=query_terms,
    )
    assert _direct_answer_query_terms(
        "What is homophily, and how can it shape a network?"
    ) == {"homophily"}


def test_paragraph_query_lanes_split_only_explicit_follow_on_questions() -> None:
    assert _paragraph_query_lanes(
        "What is the method, and what does its diagram show?"
    ) == (
        "What is the method, and what does its diagram show?",
        "What is the method",
        "what does its diagram show?",
    )
    assert _paragraph_query_lanes(
        "How do synchronous and asynchronous updates differ?"
    ) == ("How do synchronous and asynchronous updates differ?",)
    assert _paragraph_query_lanes(
        "How does the degree distribution of one network differ from that of another?"
    ) == (
        "How does the degree distribution of one network differ from that of another?",
        "the degree distribution of one network",
        "the degree distribution of another",
    )


def test_paragraph_evidence_trims_only_an_isolated_leading_page_number() -> None:
    assert _trim_leading_page_number("201\n\nseveral mechanisms are possible.") == (
        "several mechanisms are possible."
    )
    assert _trim_leading_page_number("201 mechanisms are possible.") == (
        "201 mechanisms are possible."
    )


def test_direct_formula_quality_rejects_prose_fragments_but_keeps_equations() -> None:
    fragment = IndexedLeaf(
        leaf_id="leaf:formula:fragment",
        generation_id="generation:profiles",
        document_id="document:a",
        text="a phase space of the system, for example, when r = 5 in the",
        content_digest=text_digest(
            "a phase space of the system, for example, when r = 5 in the"
        ),
        page_index=0,
        element_ids=("element:formula:fragment",),
        source_order=1,
        modality="formula",
    )
    equation_text = "x(t + delta) = x(t) + G(x(t)) delta"
    equation = fragment.model_copy(
        update={
            "leaf_id": "leaf:formula:equation",
            "text": equation_text,
            "content_digest": text_digest(equation_text),
            "element_ids": ("element:formula:equation",),
        }
    )

    assert not _is_direct_structured_evidence_leaf(fragment)
    assert _is_direct_structured_evidence_leaf(equation)


def test_child_parent_profile_retains_direct_list_items_and_table_cells(
    tmp_path: Path,
) -> None:
    store, snapshot = _fresh_v5_library(tmp_path)
    bundles = store.load_paragraph_bundles(snapshot)
    list_result = LocalLibraryProvider(
        snapshot,
        top_k=2,
        profile=RAGI_PARAGRAPH_CHILD_PARENT_PROFILE,
        paragraph_bundles=bundles,
    ).retrieve("Synthetic list item", generation=snapshot.generation)

    assert any(
        source.citation_label.rstrip().endswith("list item]")
        for source in list_result.source_leaves
    )

    table_text = "Unique structured value 73"
    table_leaf = IndexedLeaf(
        leaf_id="leaf:table-cell:unique-structured-value",
        generation_id=snapshot.generation.generation_id,
        document_id=snapshot.documents[0].document_id,
        text=table_text,
        content_digest=text_digest(table_text),
        page_index=0,
        element_ids=("element:table-cell:unique-structured-value",),
        source_order=max(leaf.source_order for leaf in snapshot.leaves) + 1,
        modality="table_cell",
    )
    table_snapshot = snapshot.model_copy(
        update={"leaves": (*snapshot.leaves, table_leaf)}
    )
    table_result = LocalLibraryProvider(
        table_snapshot,
        top_k=1,
        profile=RAGI_PARAGRAPH_CHILD_PARENT_PROFILE,
        paragraph_bundles=bundles,
    ).retrieve(table_text, generation=table_snapshot.generation)

    assert table_result.candidate_source_leaf_ids == (table_leaf.leaf_id,)
    assert table_text in table_result.returned_text_by_evidence_id.values()


def test_phase1_scoped_structured_route_ranks_inside_allowed_document(
    tmp_path: Path,
) -> None:
    store, snapshot = _fresh_v5_library(tmp_path)
    allowed_document = snapshot.documents[0]
    decoy_document = allowed_document.model_copy(
        update={
            "document_id": "document:structured-decoy",
            "document_version": "document-version:structured-decoy",
            "original_name": "structured-decoy.pdf",
            "reconstruction_id": "reconstruction:structured-decoy",
        }
    )
    query = "decisive structured metric"
    allowed_text = "decisive structured metric value seventy three"
    allowed_leaf = IndexedLeaf(
        leaf_id="leaf:table-cell:allowed-structured-value",
        generation_id=snapshot.generation.generation_id,
        document_id=allowed_document.document_id,
        text=allowed_text,
        content_digest=text_digest(allowed_text),
        page_index=0,
        element_ids=("element:table-cell:allowed-structured-value",),
        source_order=max(leaf.source_order for leaf in snapshot.leaves) + 1,
        modality="table_cell",
    )
    decoys = tuple(
        IndexedLeaf(
            leaf_id=f"leaf:table-cell:structured-decoy:{index}",
            generation_id=snapshot.generation.generation_id,
            document_id=decoy_document.document_id,
            text=f"decisive structured metric decoy {index}",
            content_digest=text_digest(f"decisive structured metric decoy {index}"),
            page_index=0,
            element_ids=(f"element:table-cell:structured-decoy:{index}",),
            source_order=allowed_leaf.source_order + index + 1,
            modality="table_cell",
        )
        for index in range(51)
    )
    scoped_snapshot = snapshot.model_copy(
        update={
            "documents": (*snapshot.documents, decoy_document),
            "leaves": (*snapshot.leaves, allowed_leaf, *decoys),
        }
    )
    legacy_provider = LocalLibraryProvider(
        scoped_snapshot,
        top_k=1,
        profile=RAGI_PARAGRAPH_CHILD_PARENT_PROFILE,
        paragraph_bundles=store.load_paragraph_bundles(snapshot),
    )
    legacy_global_top_fifty = legacy_provider._ensure_index_bundle().lexical.search(
        query,
        top_k=50,
    )
    assert tuple(
        hit
        for hit in legacy_global_top_fifty
        if legacy_provider._leaves[hit.leaf_id].document_id
        == allowed_document.document_id
    ) == ()
    provider = LocalLibraryProvider(
        scoped_snapshot,
        top_k=1,
        profile=RAGI_DOCUMENT_ROUTING_PHASE1_PROFILE,
        paragraph_bundles=store.load_paragraph_bundles(snapshot),
    )

    result = provider.retrieve_scoped(
        query,
        generation=scoped_snapshot.generation,
        allowed_document_ids=frozenset({allowed_document.document_id}),
    )

    assert result.candidate_source_leaf_ids == (allowed_leaf.leaf_id,)
    assert result.returned_text_by_evidence_id == {
        result.source_leaves[0].evidence_id: allowed_text
    }
    structured_route = next(
        route
        for route in result.diagnostics["selected_routes"]
        if route["route"] == "source_leaf"
    )
    assert structured_route["index_document_id"] == allowed_leaf.leaf_id
    assert structured_route["rank"] == 1


def test_child_parent_profile_can_retrieve_a_heading_behind_prose_hits(
    tmp_path: Path,
) -> None:
    store, snapshot = _fresh_v5_library(tmp_path)
    heading = next(leaf for leaf in snapshot.leaves if leaf.modality == "heading")

    result = LocalLibraryProvider(
        snapshot,
        top_k=2,
        profile=RAGI_PARAGRAPH_CHILD_PARENT_PROFILE,
        paragraph_bundles=store.load_paragraph_bundles(snapshot),
    ).retrieve(heading.text, generation=snapshot.generation)

    assert any(
        source.citation_label.rstrip().endswith("heading]")
        for source in result.source_leaves
    )
    assert heading.text in result.returned_text_by_evidence_id.values()


def test_child_parent_profile_keeps_the_scoping_heading_with_paragraph_evidence(
    tmp_path: Path,
) -> None:
    store, snapshot = _fresh_v5_library(tmp_path)
    heading = next(leaf for leaf in snapshot.leaves if leaf.modality == "heading")

    result = LocalLibraryProvider(
        snapshot,
        top_k=1,
        profile=RAGI_PARAGRAPH_CHILD_PARENT_PROFILE,
        paragraph_bundles=store.load_paragraph_bundles(snapshot),
    ).retrieve("invented words reconstruction", generation=snapshot.generation)

    returned_ids = {source.leaf_id for source in result.source_leaves}
    assert heading.leaf_id in returned_ids
    assert any(
        leaf_id.startswith("leaf:paragraph-evidence:")
        for leaf_id in result.candidate_source_leaf_ids
    )


def test_document_complete_scope_admits_every_coherent_leaf_when_safely_bounded(
    tmp_path: Path,
) -> None:
    store, snapshot = _fresh_v5_library(tmp_path)
    question = "Summarise the complete document."
    requirement_plan = _compile_question_plan(
        user_query=question,
        proposal=SemanticQuestionPlanProposal(
            question_digest=text_digest(question),
            answer_shape="A complete short-document summary.",
            retrieval_scope=DocumentRetrievalScope.document_complete,
            clarification_required=False,
            requirements=(
                SemanticQuestionRequirementProposal(
                    alias="R1",
                    requested_value="Every material statement in the document",
                    expected_contribution="Provide a complete summary.",
                    completion_criterion="Every material statement is represented.",
                    task_role=RequirementTaskRole.direct,
                    query_expansions=("complete document contents",),
                ),
            ),
        ),
    )

    result = LocalLibraryProvider(
        snapshot,
        top_k=1,
        profile=RAGI_PARAGRAPH_CHILD_PARENT_PROFILE,
        paragraph_bundles=store.load_paragraph_bundles(snapshot),
        question_requirement_plan=requirement_plan,
    ).retrieve(question, generation=snapshot.generation)

    returned_text = set(result.returned_text_by_evidence_id.values())
    assert "SYNTHETIC POLICY NOTE" in returned_text
    assert "- Synthetic list item" in returned_text
    assert "Reference: Synthetic source entry" in returned_text
    assert result.diagnostics["complete_document_scope_requested"] is True
    assert result.diagnostics["complete_document_scope_leaf_ids"]


def test_oversized_complete_document_scope_keeps_focused_ranked_evidence(
    tmp_path: Path,
) -> None:
    store, snapshot = _fresh_v5_library(tmp_path)
    question = "What does the synthetic policy note say?"
    requirement_plan = _compile_question_plan(
        user_query=question,
        proposal=SemanticQuestionPlanProposal(
            question_digest=text_digest(question),
            answer_shape="A source-grounded account of the relevant passage.",
            retrieval_scope=DocumentRetrievalScope.document_complete,
            clarification_required=False,
            requirements=(
                SemanticQuestionRequirementProposal(
                    alias="R1",
                    requested_value="The synthetic policy note",
                    expected_contribution="Explain the relevant content.",
                    completion_criterion="Relevant evidence is available.",
                    task_role=RequirementTaskRole.direct,
                    query_expansions=("synthetic policy note",),
                ),
            ),
        ),
    )
    deliberately_small_complete_scope = RAGI_ADAPTIVE_CONTEXT_PROFILE.model_copy(
        update={"maximum_complete_scope_evidence_items": 1}
    )

    result = LocalLibraryProvider(
        snapshot,
        top_k=2,
        profile=deliberately_small_complete_scope,
        paragraph_bundles=store.load_paragraph_bundles(snapshot),
        question_requirement_plan=requirement_plan,
    ).retrieve(question, generation=snapshot.generation)

    assert result.candidate_source_leaf_ids
    assert result.diagnostics["complete_document_scope_requested"] is True
    assert result.diagnostics["complete_document_scope_leaf_ids"] == []
    assert result.diagnostics["complete_document_scope_fallback"] == (
        "focused_ranked_evidence"
    )
    assert any(
        "SYNTHETIC POLICY NOTE" in text
        for text in result.returned_text_by_evidence_id.values()
    )


def test_oversized_complete_document_fallback_keeps_search_within_target_document() -> None:
    question = "What does the selected report say about the available measures?"
    target_document_id = "document:selected-report"
    requirement_plan = _compile_question_plan(
        user_query=question,
        proposal=AdaptiveSemanticObligationQuestionPlanProposal(
            question_digest=text_digest(question),
            answer_shape="A source-grounded account of the selected report.",
            retrieval_scope=DocumentRetrievalScope.document_complete,
            clarification_required=False,
            requirements=(
                ConciseSemanticQuestionRequirementProposal(
                    alias="R1",
                    requested_value="The measures described by the selected report",
                    expected_contribution="Explain the available measures.",
                    completion_criterion="The report's relevant evidence is available.",
                    task_role=RequirementTaskRole.direct,
                    query_expansions=("available measures",),
                ),
            ),
            retrieval_obligations=(
                ConciseSemanticRetrievalObligationProposal(
                    alias="O1",
                    parent_requirement_aliases=("R1",),
                    evidence_need="Relevant passages from the selected report.",
                    completion_criterion="The target report's evidence is available.",
                    query_expansions=("available measures",),
                    materiality="material",
                    explicit_question_subject=True,
                    question_anchor="selected report",
                ),
            ),
            effective_answer_detail=AnswerDetailPreference.standard,
            adaptive_context_modes=(AdaptiveContextMode.document_complete,),
            adaptive_context_document_ids=(target_document_id,),
        ),
        compiler_version=SEMANTIC_QUESTION_PLANNING_COMPILER_V4_VERSION,
        requested_answer_detail=AnswerDetailPreference.standard,
        answer_detail_policy_bundle=ADAPTIVE_ANSWER_DETAIL_POLICY_V1,
    )

    _, lanes = _paragraph_query_wave(
        query=question,
        requirement_plan=requirement_plan,
    )

    assert lanes
    assert {lane.allowed_document_ids for lane in lanes} == {
        frozenset({target_document_id})
    }
    local_document_id = "document:local-saved-edition"
    for mapping, expected in (
        ({target_document_id: local_document_id}, frozenset({local_document_id})),
        ({"document:other-topic": "document:other-edition"}, frozenset()),
    ):
        _, scoped_lanes = _paragraph_query_wave(
            query=question,
            requirement_plan=requirement_plan,
            plan_document_ids=mapping,
        )
        assert {lane.allowed_document_ids for lane in scoped_lanes} == {expected}


def test_adaptive_complete_section_resolves_exact_authenticated_structure(
    tmp_path: Path,
) -> None:
    store, snapshot = _fresh_v5_library(tmp_path)
    question = "What does the synthetic policy note say?"
    document_id = snapshot.documents[0].document_id
    requirement_plan = _compile_question_plan(
        user_query=question,
        proposal=AdaptiveSemanticObligationQuestionPlanProposal(
            question_digest=text_digest(question),
            answer_shape="A proportionate complete account of the named section.",
            retrieval_scope=DocumentRetrievalScope.focused,
            clarification_required=False,
            requirements=(
                ConciseSemanticQuestionRequirementProposal(
                    alias="R1",
                    requested_value="The contents of the synthetic policy note",
                    expected_contribution="Explain the complete named section.",
                    completion_criterion="Every relevant statement in the section is available.",
                    task_role=RequirementTaskRole.direct,
                    query_expansions=("synthetic policy note",),
                ),
            ),
            retrieval_obligations=(
                ConciseSemanticRetrievalObligationProposal(
                    alias="O1",
                    parent_requirement_aliases=("R1",),
                    evidence_need="The complete authenticated named section.",
                    completion_criterion="The section is available in source order.",
                    query_expansions=("synthetic policy note",),
                    materiality="material",
                    explicit_question_subject=True,
                    question_anchor="synthetic policy note",
                ),
            ),
            effective_answer_detail=AnswerDetailPreference.standard,
            adaptive_context_modes=(AdaptiveContextMode.section_complete,),
            adaptive_context_document_ids=(document_id,),
            adaptive_context_section_labels=("SYNTHETIC POLICY NOTE",),
        ),
        compiler_version=SEMANTIC_QUESTION_PLANNING_COMPILER_V4_VERSION,
        requested_answer_detail=AnswerDetailPreference.standard,
        answer_detail_policy_bundle=ADAPTIVE_ANSWER_DETAIL_POLICY_V1,
    )

    result = LocalLibraryProvider(
        snapshot,
        top_k=1,
        profile=RAGI_ADAPTIVE_CONTEXT_PROFILE,
        paragraph_bundles=store.load_paragraph_bundles(snapshot),
        question_requirement_plan=requirement_plan,
    ).retrieve(question, generation=snapshot.generation)

    returned_text = set(result.returned_text_by_evidence_id.values())
    assert "This page contains invented words for reconstruction testing." in returned_text
    assert "No domain claim is represented by this fixture." in returned_text
    assert result.diagnostics["complete_section_scope_requested"] is True
    assert result.diagnostics["adaptive_context_modes"] == ["section_complete"]


def test_scoped_corrective_retrieval_does_not_repeat_initial_adaptive_context(
    tmp_path: Path,
) -> None:
    store, snapshot = _fresh_v5_library(tmp_path)
    scoped_document_id = snapshot.documents[0].document_id
    planned_document_id = scoped_document_id
    question = "Compare the complete synthetic notes."
    requirement_plan = _compile_question_plan(
        user_query=question,
        proposal=AdaptiveSemanticObligationQuestionPlanProposal(
            question_digest=text_digest(question),
            answer_shape="A comparison grounded in the authorised source scope.",
            retrieval_scope=DocumentRetrievalScope.document_complete,
            clarification_required=False,
            requirements=(
                ConciseSemanticQuestionRequirementProposal(
                    alias="R1",
                    requested_value="The complete synthetic notes",
                    expected_contribution="Compare the available source content.",
                    completion_criterion="The authorised evidence is available.",
                    task_role=RequirementTaskRole.direct,
                    query_expansions=("synthetic policy note",),
                ),
            ),
            retrieval_obligations=(
                ConciseSemanticRetrievalObligationProposal(
                    alias="O1",
                    parent_requirement_aliases=("R1",),
                    evidence_need="Complete authorised source context.",
                    completion_criterion="The source is available in order.",
                    query_expansions=("synthetic policy note",),
                    materiality="material",
                    explicit_question_subject=True,
                    question_anchor="synthetic notes",
                ),
            ),
            effective_answer_detail=AnswerDetailPreference.standard,
            adaptive_context_modes=(
                AdaptiveContextMode.document_complete,
                AdaptiveContextMode.multi_scope,
            ),
            adaptive_context_document_ids=(planned_document_id,),
        ),
        compiler_version=SEMANTIC_QUESTION_PLANNING_COMPILER_V4_VERSION,
        requested_answer_detail=AnswerDetailPreference.standard,
        answer_detail_policy_bundle=ADAPTIVE_ANSWER_DETAIL_POLICY_V1,
    )
    provider = LocalLibraryProvider(
        snapshot,
        top_k=2,
        profile=RAGI_ADAPTIVE_CONTEXT_PROFILE,
        paragraph_bundles=store.load_paragraph_bundles(snapshot),
        question_requirement_plan=requirement_plan,
    )
    planned_result = provider.retrieve_scoped(
        question,
        generation=snapshot.generation,
        allowed_document_ids=frozenset({scoped_document_id}),
    )
    corrective_query = "invented words reconstruction"
    result = provider.retrieve_corrective_scoped(
        corrective_query,
        generation=snapshot.generation,
        allowed_document_ids=frozenset({scoped_document_id}),
    )

    assert result.source_leaves
    assert {leaf.document_id for leaf in result.source_leaves} == {scoped_document_id}
    assert planned_result.diagnostics["retrieval_query_plan"] is not None
    assert planned_result.diagnostics["complete_document_scope_requested"] is True
    assert planned_result.diagnostics["adaptive_context_modes"] == [
        "document_complete",
        "multi_scope",
    ]
    assert result.diagnostics["paragraph_query_lanes"] == [corrective_query]
    assert result.diagnostics["retrieval_query_plan"] is None
    assert result.diagnostics["complete_document_scope_requested"] is False
    assert result.diagnostics["complete_section_scope_requested"] is False
    assert result.diagnostics["adaptive_context_modes"] == []
    assert result.diagnostics["adaptive_context_document_ids"] == []
    assert result.diagnostics["adaptive_context_document_ids_dropped_by_request_scope"] == []


def test_scoped_retrieval_rejects_an_empty_document_boundary(tmp_path: Path) -> None:
    store, snapshot = _fresh_v5_library(tmp_path)
    provider = LocalLibraryProvider(
        snapshot,
        top_k=1,
        profile=RAGI_ADAPTIVE_CONTEXT_PROFILE,
        paragraph_bundles=store.load_paragraph_bundles(snapshot),
    )

    with pytest.raises(ValueError, match="scoped retrieval requires allowed documents"):
        provider.retrieve_scoped(
            "invented words reconstruction",
            generation=snapshot.generation,
            allowed_document_ids=frozenset(),
        )


def test_adaptive_context_still_rejects_a_document_outside_the_pinned_corpus(
    tmp_path: Path,
) -> None:
    store, snapshot = _fresh_v5_library(tmp_path)
    question = "What does the synthetic policy note say?"
    requirement_plan = _compile_question_plan(
        user_query=question,
        proposal=AdaptiveSemanticObligationQuestionPlanProposal(
            question_digest=text_digest(question),
            answer_shape="A source-grounded account.",
            retrieval_scope=DocumentRetrievalScope.focused,
            clarification_required=False,
            requirements=(
                ConciseSemanticQuestionRequirementProposal(
                    alias="R1",
                    requested_value="The synthetic policy note",
                    expected_contribution="Explain the source.",
                    completion_criterion="The source is available.",
                    task_role=RequirementTaskRole.direct,
                    query_expansions=("synthetic policy note",),
                ),
            ),
            retrieval_obligations=(
                ConciseSemanticRetrievalObligationProposal(
                    alias="O1",
                    parent_requirement_aliases=("R1",),
                    evidence_need="Authenticated source context.",
                    completion_criterion="The source is available.",
                    query_expansions=("synthetic policy note",),
                    materiality="material",
                    explicit_question_subject=True,
                    question_anchor="synthetic policy note",
                ),
            ),
            effective_answer_detail=AnswerDetailPreference.standard,
            adaptive_context_modes=(AdaptiveContextMode.multi_scope,),
            adaptive_context_document_ids=("document:not-in-corpus",),
        ),
        compiler_version=SEMANTIC_QUESTION_PLANNING_COMPILER_V4_VERSION,
        requested_answer_detail=AnswerDetailPreference.standard,
        answer_detail_policy_bundle=ADAPTIVE_ANSWER_DETAIL_POLICY_V1,
    )
    provider = LocalLibraryProvider(
        snapshot,
        top_k=1,
        profile=RAGI_ADAPTIVE_CONTEXT_PROFILE,
        paragraph_bundles=store.load_paragraph_bundles(snapshot),
        question_requirement_plan=requirement_plan,
    )

    with pytest.raises(
        ValueError,
        match="adaptive context named a document outside the pinned corpus",
    ):
        provider.retrieve(question, generation=snapshot.generation)


def test_paragraph_evidence_is_available_to_current_source_revalidation(
    tmp_path: Path,
) -> None:
    store, snapshot = _fresh_v5_library(tmp_path)
    provider = LocalLibraryProvider(
        snapshot,
        top_k=1,
        profile=RAGI_PARAGRAPH_CHILD_PROFILE,
        paragraph_bundles=store.load_paragraph_bundles(snapshot),
    )
    observation = provider.retrieve(
        "invented words reconstruction",
        generation=snapshot.generation,
    )

    states = provider.current_source_states(
        tenant_scope="public",
        access_scope=("public",),
    )

    candidate_id = next(
        leaf_id
        for leaf_id in observation.candidate_source_leaf_ids
        if leaf_id.startswith("leaf:paragraph-evidence:")
    )
    source = next(
        item for item in observation.source_leaves if item.leaf_id == candidate_id
    )
    state = states[source.evidence_id]
    assert candidate_id.startswith("leaf:paragraph-evidence:")
    assert state.source_leaf == source
    assert state.source_text == observation.returned_text_by_evidence_id[source.evidence_id]


def test_paragraph_provider_materializes_only_evidence_selected_by_retrieval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, snapshot = _fresh_v5_library(tmp_path)
    bundles = store.load_paragraph_bundles(snapshot)
    representation_count = sum(
        len(bundle.children) + len(bundle.parents) for bundle in bundles
    )
    from super_rag.library import provider as provider_module

    original = provider_module._representation_evidence_leaf
    materialized: list[str] = []

    def record_materialization(artifact, *, atomic_leaves):
        materialized.append(artifact.reference.representation_id)
        return original(artifact, atomic_leaves=atomic_leaves)

    monkeypatch.setattr(
        provider_module,
        "_representation_evidence_leaf",
        record_materialization,
    )
    provider = LocalLibraryProvider(
        snapshot,
        top_k=1,
        profile=RAGI_PARAGRAPH_CHILD_PROFILE,
        paragraph_bundles=bundles,
    )
    initialization_count = len(materialized)

    states = provider.current_source_states(
        tenant_scope="public",
        access_scope=("public",),
    )
    assert len(materialized) == initialization_count
    assert initialization_count < representation_count

    observation = provider.retrieve(
        "invented words reconstruction",
        generation=snapshot.generation,
    )
    selected = next(
        source
        for source in observation.source_leaves
        if source.leaf_id.startswith("leaf:paragraph-evidence:")
    )
    assert states[selected.evidence_id].source_leaf == selected
    materialized_before_identity_lookup = len(materialized)
    identity_matches = states.find_by_source_identity(  # type: ignore[attr-defined]
        document_id=selected.document_id,
        content_digest=selected.content_digest,
        citation_label=selected.citation_label,
    )
    assert selected in tuple(item.source_leaf for item in identity_matches)
    assert len(materialized) <= materialized_before_identity_lookup + 1
    assert len(materialized) < representation_count


def test_claim_scope_prefers_mapped_paragraph_over_covered_line_representation(
    tmp_path: Path,
) -> None:
    store, snapshot = _fresh_v5_library(tmp_path)
    provider = LocalLibraryProvider(
        snapshot,
        top_k=2,
        profile=RAGI_PARAGRAPH_CHILD_PARENT_PROFILE,
        paragraph_bundles=store.load_paragraph_bundles(snapshot),
    )
    observation = provider.retrieve(
        "invented words reconstruction",
        generation=snapshot.generation,
    )
    candidate_ids = set(observation.candidate_source_leaf_ids)
    policies = {item.evidence_id: item for item in observation.source_policy_records}
    evidence = tuple(
        ClaimEvidence(
            source_leaf=source,
            source_text=observation.returned_text_by_evidence_id[source.evidence_id],
            source_policy=policies[source.evidence_id],
        )
        for source in observation.source_leaves
        if source.leaf_id in candidate_ids
    )

    paragraph = next(
        item
        for item in evidence
        if item.source_leaf.leaf_id.startswith("leaf:paragraph-evidence:")
    )
    covered_evidence_id = "source-leaf:retrieval-unit:covered-fixture"
    covered_line_representation = ClaimEvidence(
        source_leaf=paragraph.source_leaf.model_copy(
            update={
                "evidence_id": covered_evidence_id,
                "leaf_id": "leaf:retrieval-unit:covered-fixture",
                "element_ids": paragraph.source_leaf.element_ids[:1],
            }
        ),
        source_text=paragraph.source_text,
        source_policy=paragraph.source_policy.model_copy(
            update={"evidence_id": covered_evidence_id}
        ),
    )

    preferred = _prefer_coherent_paragraph_evidence(
        (*evidence, covered_line_representation)
    )

    paragraph_items = [
        item
        for item in preferred
        if item.source_leaf.leaf_id.startswith("leaf:paragraph-evidence:")
    ]
    assert paragraph_items
    assert covered_line_representation not in preferred
    assert not any(
        item.source_leaf.document_id == paragraph.source_leaf.document_id
        and set(item.source_leaf.element_ids).issubset(
            set(paragraph.source_leaf.element_ids)
        )
        for item in preferred
        if not item.source_leaf.leaf_id.startswith("leaf:paragraph-evidence:")
        for paragraph in paragraph_items
    )


def test_parent_passage_enters_compiled_context_as_non_evidential(tmp_path: Path) -> None:
    store, snapshot = _fresh_v5_library(tmp_path)
    provider = LocalLibraryProvider(
        snapshot,
        top_k=2,
        profile=RAGI_PARAGRAPH_CHILD_PARENT_PROFILE,
        paragraph_bundles=store.load_paragraph_bundles(snapshot),
    )

    result = DeterministicRequestRunner(
        providers=(cast(RuntimeRetrievalProvider, provider),)
    ).run(
        RunnerRequest(
            request_id="request:paragraph-context",
            user_query="What invented words are used for reconstruction testing?",
            generation=snapshot.generation,
        )
    )

    assert result.terminal_outcome.kind == TerminalOutcomeKind.completed
    assert result.final_answer_artifacts is not None
    context = result.final_answer_artifacts.context
    assert any(item.role == ContextItemRole.retrieval_context for item in context.bundle.items)
    retrieval_operations = [
        item for item in context.operations if item.retrieval_context_ids
    ]
    assert retrieval_operations
    assert all(not item.evidence_ids and not item.claim_ids for item in retrieval_operations)


def test_paragraph_indexes_share_a_profile_and_artifact_bound_cache(tmp_path: Path) -> None:
    store, snapshot = _fresh_v5_library(tmp_path)
    bundles = store.load_paragraph_bundles(snapshot)
    cache = LocalLibraryIndexCache(max_entries=4)

    first = LocalLibraryProvider(
        snapshot,
        top_k=2,
        profile=RAGI_PARAGRAPH_CHILD_PROFILE,
        paragraph_bundles=bundles,
        index_cache=cache,
    ).retrieve("invented words", generation=snapshot.generation)
    second = LocalLibraryProvider(
        snapshot,
        top_k=2,
        profile=RAGI_PARAGRAPH_CHILD_PROFILE,
        paragraph_bundles=bundles,
        index_cache=cache,
    ).retrieve("reconstruction testing", generation=snapshot.generation)

    assert first.diagnostics["index_cache_hit"] is False
    assert second.diagnostics["index_cache_hit"] is True
    assert first.diagnostics["index_cache_key"] == second.diagnostics["index_cache_key"]
    assert first.diagnostics["paragraph_index_digest"] == (
        second.diagnostics["paragraph_index_digest"]
    )
    assert cache.stats().lexical_builds == 1

    parent = LocalLibraryProvider(
        snapshot,
        top_k=2,
        profile=RAGI_PARAGRAPH_PARENT_PROFILE,
        paragraph_bundles=bundles,
        index_cache=cache,
    ).retrieve("invented words", generation=snapshot.generation)
    assert parent.diagnostics["index_cache_key"] != first.diagnostics["index_cache_key"]
    assert cache.stats().lexical_builds == 2


def test_paragraph_provider_catalogue_and_source_states_are_built_once_per_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, snapshot = _fresh_v5_library(tmp_path)
    bundles = store.load_paragraph_bundles(snapshot)
    cache = LocalLibraryIndexCache(max_entries=4)
    from super_rag.library import provider as provider_module

    original = provider_module._build_provider_catalogue
    catalogue_builds = 0

    def _record_catalogue_build(*args, **kwargs):
        nonlocal catalogue_builds
        catalogue_builds += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(provider_module, "_build_provider_catalogue", _record_catalogue_build)
    first = LocalLibraryProvider(
        snapshot,
        top_k=2,
        profile=RAGI_PARAGRAPH_CHILD_PROFILE,
        paragraph_bundles=bundles,
        index_cache=cache,
    )
    second = LocalLibraryProvider(
        snapshot,
        top_k=2,
        profile=RAGI_PARAGRAPH_CHILD_PROFILE,
        paragraph_bundles=bundles,
        index_cache=cache,
    )

    first_states = first.current_source_states(
        tenant_scope="public",
        access_scope=("public",),
    )
    second_states = second.current_source_states(
        tenant_scope="public",
        access_scope=("public",),
    )

    assert catalogue_builds == 1
    assert first_states is second_states


def test_cached_paragraph_provider_validates_closure_once_without_reserializing_bundles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, snapshot = _fresh_v5_library(tmp_path)
    bundles = store.load_paragraph_bundles(snapshot)
    cache = LocalLibraryIndexCache(max_entries=4)
    from super_rag.library import provider as provider_module

    original_validation = provider_module._validate_paragraph_bundle_closure
    validation_calls = 0

    def _record_validation(*args, **kwargs) -> None:
        nonlocal validation_calls
        validation_calls += 1
        original_validation(*args, **kwargs)

    def _reject_reserialization(self, *args, **kwargs):
        raise AssertionError("authenticated paragraph bundles must not be reserialized")

    monkeypatch.setattr(
        provider_module,
        "_validate_paragraph_bundle_closure",
        _record_validation,
    )
    monkeypatch.setattr(
        ParagraphRepresentationBundle,
        "model_dump",
        _reject_reserialization,
    )

    LocalLibraryProvider(
        snapshot,
        profile=RAGI_PARAGRAPH_CHILD_PROFILE,
        paragraph_bundles=bundles,
        index_cache=cache,
    )
    LocalLibraryProvider(
        snapshot,
        profile=RAGI_PARAGRAPH_CHILD_PROFILE,
        paragraph_bundles=bundles,
        index_cache=cache,
    )

    assert validation_calls == 1


def test_paragraph_retrieval_builds_source_leaf_lexical_index_only_for_structured_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, snapshot = _fresh_v5_library(tmp_path)
    bundles = store.load_paragraph_bundles(snapshot)
    from super_rag.library import provider as provider_module

    actual_index = provider_module.LocalLexicalIndex
    indexed_leaves: list[tuple[IndexedLeaf, ...]] = []

    def _record_source_leaf_index(
        leaves: tuple[IndexedLeaf, ...] | list[IndexedLeaf],
        **kwargs: object,
    ):
        indexed_leaves.append(tuple(leaves))
        return actual_index(leaves, **kwargs)

    monkeypatch.setattr(
        "super_rag.library.provider.LocalLexicalIndex",
        _record_source_leaf_index,
    )

    observation = LocalLibraryProvider(
        snapshot,
        top_k=2,
        profile=RAGI_PARAGRAPH_CHILD_PARENT_PROFILE,
        paragraph_bundles=bundles,
    ).retrieve("invented words", generation=snapshot.generation)

    assert observation.source_leaves
    assert len(indexed_leaves) == 1
    assert indexed_leaves[0]
    assert len(indexed_leaves[0]) < len(snapshot.leaves)
    assert all(_is_direct_structured_evidence_leaf(leaf) for leaf in indexed_leaves[0])


def test_index_cache_key_uses_authenticated_generation_without_rehashing_corpus(
    tmp_path: Path,
) -> None:
    _, snapshot = _fresh_v5_library(tmp_path)

    class _DoNotIterate:
        def __iter__(self):
            raise AssertionError("cache-key lookup walked authenticated corpus records")

    authenticated_identity_only = snapshot.model_copy(
        update={
            "leaves": _DoNotIterate(),
            "paragraph_artifacts": _DoNotIterate(),
        }
    )

    assert _index_cache_key(
        authenticated_identity_only,
        RAGI_PARAGRAPH_CHILD_PROFILE,
    ).startswith("sha256:")


def test_representation_adapter_checks_only_its_source_closure(tmp_path: Path) -> None:
    store, snapshot = _fresh_v5_library(tmp_path)
    artifact = store.load_paragraph_bundles(snapshot)[0].children[0]

    class _NoCorpusIteration(dict[str, IndexedLeaf]):
        def __iter__(self):
            raise AssertionError("paragraph adaptation iterated the complete source corpus")

    source_leaves = _NoCorpusIteration(
        {leaf.leaf_id: leaf for leaf in snapshot.leaves}
    )

    document = representation_index_document(artifact, source_leaves=source_leaves)

    assert document.representation_id == artifact.reference.representation_id


def test_paragraph_provider_reuses_bound_bundles_and_rejects_unbound_or_non_public(
    tmp_path: Path,
) -> None:
    store, snapshot = _fresh_v5_library(tmp_path)
    bundles = store.load_paragraph_bundles(snapshot)
    successor_id = snapshot.generation.generation_id + ":successor"
    successor_snapshot = snapshot.model_copy(
        update={
            "generation": snapshot.generation.model_copy(
                update={"generation_id": successor_id, "activation_sequence": 2}
            ),
            "leaves": tuple(
                leaf.model_copy(update={"generation_id": successor_id})
                for leaf in snapshot.leaves
            ),
        }
    )
    LocalLibraryProvider(
        successor_snapshot,
        profile=RAGI_PARAGRAPH_CHILD_PROFILE,
        paragraph_bundles=bundles,
    )
    stale_snapshot = successor_snapshot.model_copy(
        update={
            "paragraph_artifacts": tuple(
                reference.model_copy(update={"source_generation_id": successor_id})
                for reference in successor_snapshot.paragraph_artifacts
            )
        }
    )
    with pytest.raises(ValueError, match="authenticated by the snapshot"):
        LocalLibraryProvider(
            stale_snapshot,
            profile=RAGI_PARAGRAPH_CHILD_PROFILE,
            paragraph_bundles=bundles,
        )

    bundle = bundles[0]
    child = bundle.children[0]
    private_child = child.model_copy(
        update={
            "reference": child.reference.model_copy(
                update={"taint_access_scope": ["private"]}
            )
        }
    )
    private_bundle = bundle.model_copy(
        update={"children": (private_child, *bundle.children[1:])}
    )
    with pytest.raises(ValueError, match="non-public representation"):
        LocalLibraryProvider(
            snapshot,
            profile=RAGI_PARAGRAPH_CHILD_PROFILE,
            paragraph_bundles=(private_bundle,),
        )


def test_combined_profile_preserves_structured_leaf_routing_and_exact_text(
    tmp_path: Path,
) -> None:
    store, snapshot = _fresh_v5_library(tmp_path)
    table_text = "Accuracy 16 percent"
    table_leaf = IndexedLeaf(
        leaf_id="leaf:table-cell:fixture-table-value",
        generation_id=snapshot.generation.generation_id,
        document_id=snapshot.documents[0].document_id,
        text=table_text,
        content_digest=text_digest(table_text),
        routing_context=("Table 7 Evaluation results", "CRAG", "Codex cold headline"),
        page_index=0,
        element_ids=("element:fixture:table-value",),
        source_order=max(leaf.source_order for leaf in snapshot.leaves) + 1,
        modality="table_cell",
    )
    routed_snapshot = snapshot.model_copy(
        update={"leaves": (*snapshot.leaves, table_leaf)}
    )
    provider = LocalLibraryProvider(
        routed_snapshot,
        top_k=2,
        profile=RAGI_PARAGRAPH_CHILD_PARENT_PROFILE,
        paragraph_bundles=store.load_paragraph_bundles(snapshot),
    )

    result = provider.retrieve(
        "CRAG Codex cold headline",
        generation=routed_snapshot.generation,
    )

    assert any(
        route["route"] == "source_leaf"
        and route["index_document_id"] == table_leaf.leaf_id
        for route in result.diagnostics["selected_routes"]
    )
    table_source = next(
        source for source in result.source_leaves if source.leaf_id == table_leaf.leaf_id
    )
    assert result.returned_text_by_evidence_id[table_source.evidence_id] == table_text


def test_paragraph_profile_runs_through_wiki_and_current_source_safety(tmp_path: Path) -> None:
    store, snapshot = _fresh_v5_library(tmp_path)
    app = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(),
        now=lambda: datetime(2026, 8, 4, 11, 0, tzinfo=UTC),
        retrieval_profile=RAGI_PARAGRAPH_CHILD_PARENT_PROFILE,
    )
    question = QuestionSpec(
        question_id="question:paragraph-wiki",
        question="What invented words are used for reconstruction testing?",
        wiki_title="Paragraph retrieval fixture",
        expected_answer_terms=("invented words",),
        top_k=2,
    )

    first_report = app.run_question(
        question,
        session_id="session:paragraph-wiki:first",
        run_id="questions:paragraph-wiki:first",
    )
    repeated_report = app.run_question(
        question.model_copy(update={"question_id": "question:paragraph-wiki:repeat"}),
        session_id="session:paragraph-wiki:repeat",
        run_id="questions:paragraph-wiki:repeat",
    )
    first = first_report.sessions[0].questions[0]
    repeated = repeated_report.sessions[0].questions[0]

    assert first_report.corpus_generation_id == snapshot.generation.generation_id
    assert repeated_report.corpus_generation_id == snapshot.generation.generation_id
    assert first.performance is not None
    assert first.performance.component_profile_ids["retrieval"] == (
        RAGI_PARAGRAPH_CHILD_PARENT_PROFILE.profile_id
    )
    assert first.wiki_admission_status == "accepted"
    assert repeated.wiki_lane_used is True
    assert repeated.wiki_admission_status in {"accepted", "already_in_wiki"}


def test_prepare_is_inactive_deterministic_and_idempotent(tmp_path: Path) -> None:
    store, predecessor_id = _v4_library(tmp_path)
    pointer_before = store.active_corpus_path.read_bytes()

    first = prepare_paragraph_migration(store, declared_languages={})
    second = prepare_paragraph_migration(store, declared_languages={})

    assert first == second
    assert first.predecessor_generation_id == predecessor_id
    assert first.successor_generation_id != predecessor_id
    assert store.active_corpus_path.read_bytes() == pointer_before
    successor = store.load_snapshot(first.successor_generation_id)
    assert successor.schema_version == "super-rag-library-corpus.v5"
    assert len(successor.paragraph_artifacts) == len(successor.documents) == 1
    reference = successor.paragraph_artifacts[0]
    assert (store.root / reference.structure_relative_path).is_file()
    assert (store.root / reference.bundle_relative_path).is_file()
    assert {item.lane for item in first.index_artifacts} == {"child", "parent"}
    assert all((store.root / item.relative_path).is_file() for item in first.index_artifacts)
    assert canonical_digest(first.model_dump(mode="json")) == first.receipt_digest


def test_current_v5_is_rejected_but_obsolete_v5_can_build_a_successor(
    tmp_path: Path,
) -> None:
    store, snapshot = _fresh_v5_library(tmp_path)

    assert paragraph_generation_needs_rebuild(store, snapshot) is False
    with pytest.raises(ValueError, match="already uses current paragraph artifacts"):
        prepare_paragraph_migration(store, declared_languages={})

    successor_profile = ParagraphChunkingProfile(target_characters=900)
    assert paragraph_generation_needs_rebuild(
        store,
        snapshot,
        profile=successor_profile,
    ) is True
    result = prepare_paragraph_migration(
        store,
        declared_languages={},
        profile=successor_profile,
    )

    assert result.predecessor_generation_id == snapshot.generation.generation_id
    assert result.successor_generation_id != result.predecessor_generation_id
    assert store.active_snapshot() == snapshot


@pytest.mark.parametrize("stage", tuple(ParagraphMigrationFailureStage))
def test_failure_injection_never_changes_active_pointer(
    tmp_path: Path,
    stage: ParagraphMigrationFailureStage,
) -> None:
    store, _ = _v4_library(tmp_path)
    pointer_before = store.active_corpus_path.read_bytes()

    with pytest.raises(RuntimeError, match="injected paragraph migration failure"):
        prepare_paragraph_migration(store, declared_languages={}, failure_stage=stage)

    assert store.active_corpus_path.read_bytes() == pointer_before
    assert store.active_snapshot() is not None


def test_activation_and_rollback_are_compare_and_swap_operations(tmp_path: Path) -> None:
    store, predecessor_id = _v4_library(tmp_path)
    result = prepare_paragraph_migration(store, declared_languages={})

    activated = activate_paragraph_generation(store, result)
    assert activated.generation.generation_id == result.successor_generation_id
    assert store.active_snapshot() == activated
    with pytest.raises(ValueError, match="expected active generation"):
        activate_paragraph_generation(store, result)

    restored = rollback_paragraph_generation(store, result)
    assert restored.generation.generation_id == predecessor_id
    assert store.load_snapshot(result.successor_generation_id) == activated


def test_migration_rejects_tampered_retained_document_ir(tmp_path: Path) -> None:
    store, _ = _v4_library(tmp_path)
    active = store.active_snapshot()
    assert active is not None
    artifact = store.root / active.documents[0].artifact_directory / "document-ir.json"
    artifact.write_bytes(b'{"tampered":true}\n')
    pointer_before = store.active_corpus_path.read_bytes()

    with pytest.raises(ValueError, match="DocumentIR"):
        prepare_paragraph_migration(store, declared_languages={})

    assert store.active_corpus_path.read_bytes() == pointer_before


def test_v5_snapshot_rejects_missing_paragraph_reference(tmp_path: Path) -> None:
    store, _ = _v4_library(tmp_path)
    result = prepare_paragraph_migration(store, declared_languages={})
    successor_path = store.corpus_generations / (
        result.successor_generation_id.replace(":", "-") + ".json"
    )
    payload = successor_path.read_text()
    successor_path.write_text(payload.replace('"paragraph_artifacts":[{', '"paragraph_artifacts":[],'))

    with pytest.raises((ValueError, OSError)):
        store.load_snapshot(result.successor_generation_id)


@pytest.mark.parametrize("kind", ["table", "paragraph", "unknown"])
def test_migration_source_bindings_distinguish_prose_and_formatted_tables(kind: str) -> None:
    from super_rag.ingestion.contracts import ElementType
    from super_rag.library.migration import _source_leaf_bindings

    document = DocumentIR.model_validate_json((GOLDEN / "document-ir.json").read_bytes())
    original = document.elements[0]
    element = original.model_copy(update={
        "element_type": ElementType.table if kind == "table" else ElementType.paragraph,
        "text": " | retained source | ",
    })
    document = document.model_copy(update={"elements": [element]})
    leaf = IndexedLeaf(
        leaf_id="leaf:migration-source", generation_id="generation:source",
        document_id=document.document_id, text="| retained source |",
        content_digest=text_digest("| retained source |"), page_index=element.page_index,
        element_ids=("element:unknown" if kind == "unknown" else element.element_id,),
        source_order=0, modality="table" if kind == "table" else "paragraph",
    )
    if kind == "table":
        assert _source_leaf_bindings(document, (leaf,)) == {}
    else:
        with pytest.raises(ValueError, match=r"outside retained|differs from retained"):
            _source_leaf_bindings(document, (leaf,))


@pytest.mark.parametrize("append", [False, True])
def test_nfd_publication_reopens_paragraphs_without_warm_cache(
    tmp_path: Path, append: bool
) -> None:
    from super_rag.corpus.canonical import projection_text_bytes
    from super_rag.ingestion.contracts import ElementType
    from super_rag.ingestion.paragraphs import validate_logical_paragraph_structure
    from super_rag.library.migration import _source_leaf_bindings

    result = _FixtureReconstructor().reconstruct(
        SOURCE, run_id="nfd", document_id="document:nfd", document_version="raw:nfd"
    )
    raw_identity = hash_content(b"distinct-nfd-source", domain=HashDomain.raw_bytes,
                                canonicalization_version="raw-bytes.v1")
    ir = result.document_ir.model_copy(update={"raw_file_hash": raw_identity, "elements": [
        element.model_copy(update={"text": "Cafe\u0301 source text."})
        if element.element_type in {ElementType.paragraph, ElementType.list_item}
        else element
        for element in result.document_ir.elements
    ]})
    projection = project_document_ir(ir)
    ir_payload = reconstruction_json_bytes(ir)
    projection_payload = reconstruction_json_bytes(projection.record)
    record = result.reconstruction.model_copy(update={
        "raw_file_hash": raw_identity,
        "document_ir_hash": hash_content(ir_payload, domain=HashDomain.canonical_json,
                                          canonicalization_version=RECONSTRUCTION_JSON_VERSION),
        "projection_hashes": [hash_content(projection_payload, domain=HashDomain.canonical_json,
                                            canonicalization_version=RECONSTRUCTION_JSON_VERSION),
                              projection.record.markdown_hash],
    })
    payloads = {"document-ir": ir_payload, "projection": projection_payload,
                "markdown": projection_text_bytes(projection.markdown),
                "reconstruction": reconstruction_json_bytes(record)}
    if append:
        store, _ = _fresh_v5_library(tmp_path / "cold-nfd")
    else:
        store = DocumentLibraryStore(tmp_path / "cold-nfd")
        store.initialize()
    store.publish_document(document_ir=ir, projection=projection.record,
                           reconstruction=record, artifact_payloads=payloads,
                           original_name="fixture.pdf", ingested_at="2026-08-04T10:00:00Z")
    cold = DocumentLibraryStore(store.root)
    snapshot = cold.active_snapshot()
    assert snapshot is not None
    assert cold.load_paragraph_bundles(snapshot)
    structures = cold.load_paragraph_structures(snapshot)
    canonical_ir = DocumentIR.model_validate_json(ir_payload)
    bindings = _source_leaf_bindings(canonical_ir, tuple(
        leaf for leaf in snapshot.leaves if leaf.document_id == ir.document_id))
    validate_logical_paragraph_structure(canonical_ir, next(
        structure for structure in structures if structure.document_id == ir.document_id),
                                         source_leaf_id_by_element_id=bindings)
    assert any("Cafe\u0301" in (element.text or "") for element in ir.elements)
    artifact_directory = cold.root / next(
        document.artifact_directory for document in snapshot.documents
        if document.document_id == ir.document_id)
    assert (artifact_directory / "document-ir.json").read_bytes() == ir_payload


@pytest.mark.parametrize("route", ["ordinary", "structural", "reference", "adaptive", "adaptive_bound"])
@pytest.mark.parametrize("cross_page_child", [False, True])
def test_new_retrieval_cites_existing_page_local_evidence(
    tmp_path: Path, route: str, cross_page_child: bool,
) -> None:
    from super_rag.library.provider import paragraph_evidence_leaves

    store, snapshot = _fresh_v5_library(tmp_path)
    bundle = store.load_paragraph_bundles(snapshot)[0]
    parent = bundle.parents[0]
    child = bundle.children[-1]
    later_ids = set(child.reference.source_leaf_ids)
    if cross_page_child:
        first = bundle.children[0]
        child = child.model_copy(update={
            "reference": child.reference.model_copy(update={
                "source_leaf_ids": (*first.reference.source_leaf_ids, *child.reference.source_leaf_ids),
                "content_digest": text_digest(f"{first.retrieval_text} {child.retrieval_text}"),
            }),
            "source_element_ids": (*first.source_element_ids, *child.source_element_ids),
            "retrieval_text": f"{first.retrieval_text} {child.retrieval_text}",
        })
        bundle = bundle.model_copy(update={"children": (*bundle.children[:-1], child)})
    leaves = tuple(leaf.model_copy(update={"page_index": 1})
                   if leaf.leaf_id in later_ids else leaf for leaf in snapshot.leaves)
    by_id = {leaf.leaf_id: leaf for leaf in leaves}
    def pages(artifact: RepresentationArtifact) -> RepresentationArtifact:
        return artifact.model_copy(update={"page_indexes": tuple(sorted({
            by_id[key].page_index for key in artifact.reference.source_leaf_ids
        }))})
    bundle = bundle.model_copy(update={
        "parents": tuple(pages(item) for item in bundle.parents),
        "children": tuple(pages(item) for item in bundle.children),
    })
    snapshot = snapshot.model_copy(update={"leaves": leaves})
    legacy = paragraph_evidence_leaves(leaves, (bundle,))
    provider = LocalLibraryProvider(snapshot, top_k=1,
        profile=RAGI_PARAGRAPH_CHILD_PARENT_PROFILE, paragraph_bundles=(bundle,))
    if route.startswith("adaptive"):
        query = child.retrieval_text or ""
        provider.question_requirement_plan = _compile_question_plan(
            user_query=query, proposal=SemanticQuestionPlanProposal(
                question_digest=text_digest(query), answer_shape="A complete account.",
                retrieval_scope=DocumentRetrievalScope.document_complete,
                clarification_required=False,
                requirements=(SemanticQuestionRequirementProposal(
                    alias="R1", requested_value="All statements", expected_contribution="Complete account",
                    completion_criterion="All statements available", task_role=RequirementTaskRole.direct,
                    query_expansions=(query,),
                ),),
            ),
        )
        if route == "adaptive_bound":
            # The old parent plus structured items fits; expanded children do not.
            provider.profile = provider.profile.model_copy(update={"maximum_complete_scope_evidence_items": 4})
    if route == "reference":
        from types import SimpleNamespace
        provider.internal_reference_runtime = SimpleNamespace(
            policy=SimpleNamespace(maximum_scoped_target_hits=4, maximum_context_characters=10000))
    observation = (provider._retrieve_reference_representations(
        (parent.reference.representation_id,)) if route == "reference" else
        provider.retrieve_structural_context(
        (parent.reference.representation_id,), generation=snapshot.generation)
        if route == "structural" else provider.retrieve(
            child.retrieval_text or "", generation=snapshot.generation))
    assert parent.retrieval_text in observation.answer_text
    assert parent.reference.representation_id in {
        item.reference.representation_id for item in observation.retrieval_context}
    projected = {leaf.leaf_id: leaf for leaf in (*leaves, *legacy)}
    assert observation.candidate_source_leaf_ids
    assert any(projected[source.leaf_id].page_index == 1 for source in observation.source_leaves
               if source.leaf_id in observation.candidate_source_leaf_ids)
    for source in observation.source_leaves:
        text = observation.returned_text_by_evidence_id[source.evidence_id]
        assert text == projected[source.leaf_id].text
        source_pages = {leaf.page_index for leaf in leaves
                        if set(leaf.element_ids) & set(source.element_ids)}
        assert source_pages == {projected[source.leaf_id].page_index}
    states = provider.current_source_states(tenant_scope="public", access_scope=("public",))
    for source in observation.source_leaves:
        assert states[source.evidence_id].source_leaf == source
        assert states[source.evidence_id].source_text == observation.returned_text_by_evidence_id[source.evidence_id]
    if route == "ordinary" and not cross_page_child:
        selected = observation.diagnostics["selected_routes"][0]
        assert selected["representation_id"] == child.reference.representation_id
        first_candidate = projected[selected["source_leaf_ids"][0]]
        assert first_candidate.text == child.retrieval_text
        assert first_candidate.page_index == 1
        assert observation.candidate_source_leaf_ids[0] == first_candidate.leaf_id
    if route in {"ordinary", "adaptive", "adaptive_bound"}:
        for selected in observation.diagnostics["selected_routes"]:
            assert set(selected["source_leaf_ids"]) <= set(observation.candidate_source_leaf_ids)
    else:
        assert set(observation.candidate_representation_id_by_source_leaf_id) == set(observation.candidate_source_leaf_ids)
    if route.startswith("adaptive"):
        assert observation.diagnostics["complete_document_scope_requested"] is True
        complete_ids = observation.diagnostics["complete_document_scope_leaf_ids"]
        if route == "adaptive_bound":
            assert complete_ids == []
            assert observation.diagnostics["complete_document_scope_fallback"] == "focused_ranked_evidence"
        else:
            assert complete_ids
            assert set(complete_ids) <= set(observation.candidate_source_leaf_ids)
    assert paragraph_evidence_leaves(leaves, (bundle,)) == legacy


def test_cross_page_continuation_keeps_joined_text_only_as_context(tmp_path: Path) -> None:
    from super_rag.library.provider import paragraph_evidence_leaves

    store, snapshot = _fresh_v5_library(tmp_path)
    bundle = store.load_paragraph_bundles(snapshot)[0]
    original_parent = bundle.parents[0]
    first, _, last = bundle.children
    first_text = (first.retrieval_text or "").removesuffix(".")
    last_text = "continued on the following page."
    def rewritten(artifact, text, source_ids, element_ids, **updates):
        return artifact.model_copy(update={
            "reference": artifact.reference.model_copy(update={
                "content_digest": text_digest(text), "source_leaf_ids": source_ids,
            }), "retrieval_text": text, "source_element_ids": element_ids, **updates,
        })
    following_id = "representation:paragraph_parent:following-page-fixture"
    first = rewritten(first, first_text, first.reference.source_leaf_ids, first.source_element_ids)
    last = rewritten(last, last_text, last.reference.source_leaf_ids, last.source_element_ids,
                     page_indexes=(1,), parent_representation_id=following_id)
    first_parent = rewritten(original_parent, first_text, first.reference.source_leaf_ids,
                             first.source_element_ids,
                             child_representation_ids=(first.reference.representation_id,),
                             next_representation_id=following_id)
    following = rewritten(original_parent, last_text, last.reference.source_leaf_ids,
                          last.source_element_ids, page_indexes=(1,),
                          child_representation_ids=(last.reference.representation_id,))
    following = following.model_copy(update={"reference": following.reference.model_copy(
        update={"representation_id": following_id})})
    leaves = tuple(leaf.model_copy(update={"page_index": 1, "text": last_text,
                        "content_digest": text_digest(last_text)})
                   if leaf.leaf_id in last.reference.source_leaf_ids else
                   leaf.model_copy(update={"text": first_text, "content_digest": text_digest(first_text)})
                   if leaf.leaf_id in first.reference.source_leaf_ids else leaf
                   for leaf in snapshot.leaves)
    bundle = bundle.model_copy(update={"parents": (first_parent, following), "children": (first, last)})
    snapshot = snapshot.model_copy(update={"leaves": leaves})
    legacy = paragraph_evidence_leaves(leaves, (bundle,))
    joined = next(leaf for leaf in legacy if first_text in leaf.text and last_text in leaf.text)
    assert joined.page_index == 0
    provider = LocalLibraryProvider(snapshot, top_k=1,
        profile=RAGI_PARAGRAPH_CHILD_PARENT_PROFILE, paragraph_bundles=(bundle,))
    result = provider.retrieve("invented words reconstruction", generation=snapshot.generation)
    assert joined.text in result.answer_text
    assert joined.leaf_id not in {leaf.leaf_id for leaf in result.source_leaves}
    assert last_text in result.returned_text_by_evidence_id.values()
    assert first_text in result.returned_text_by_evidence_id.values()
    assert paragraph_evidence_leaves(leaves, (bundle,)) == legacy


@pytest.mark.parametrize("parent_first", [False, True])
def test_reference_follow_deduplicates_page_evidence_from_child_and_parent(
    tmp_path: Path, parent_first: bool,
) -> None:
    from types import SimpleNamespace

    from super_rag.library.provider import (
        RAGI_INTERNAL_REFERENCE_TRAVERSAL_POLICY,
        InternalReferenceRuntime,
        paragraph_evidence_leaves,
    )
    from super_rag.retrieval.internal_reference_contracts import (
        ReferenceMentionSpan,
        ReferenceTargetAnchor,
        ReferenceTargetKind,
        SemanticReferenceProposal,
    )

    store, snapshot = _fresh_v5_library(tmp_path)
    bundle = store.load_paragraph_bundles(snapshot)[0]
    parent, child = bundle.parents[0], bundle.children[-1]
    later_ids = set(child.reference.source_leaf_ids)
    leaves = tuple(leaf.model_copy(update={"page_index": 1})
                   if leaf.leaf_id in later_ids else leaf for leaf in snapshot.leaves)
    by_id = {leaf.leaf_id: leaf for leaf in leaves}
    def pages(artifact):
        return artifact.model_copy(update={"page_indexes": tuple(sorted({
            by_id[key].page_index for key in artifact.reference.source_leaf_ids
        }))})
    bundle = bundle.model_copy(update={"parents": tuple(map(pages, bundle.parents)),
                                       "children": tuple(map(pages, bundle.children))})
    snapshot = snapshot.model_copy(update={"leaves": leaves})
    source = by_id[bundle.children[0].reference.source_leaf_ids[0]]
    quoted = "reconstruction"
    mention = ReferenceMentionSpan(
        mention_id="mention:page-follow", generation_id=source.generation_id,
        document_id=source.document_id, source_element_id=source.element_ids[0],
        source_representation_id=bundle.children[0].reference.representation_id,
        source_leaf_ids=(source.leaf_id,), mention_text=quoted,
        mention_text_digest=text_digest(quoted), start_char=source.text.index(quoted),
        end_char=source.text.index(quoted) + len(quoted),
        source_text_digest=source.content_digest, source_order=source.source_order,
    )
    representation_ids = (child.reference.representation_id, parent.reference.representation_id)
    if parent_first:
        representation_ids = tuple(reversed(representation_ids))
    anchor = ReferenceTargetAnchor(
        anchor_id="anchor:page-follow", generation_id=source.generation_id,
        document_id=source.document_id, target_kind=ReferenceTargetKind.parser_target,
        canonical_label=quoted, exact_aliases=(quoted,), target_element_ids=child.source_element_ids,
        target_representation_ids=representation_ids, source_leaf_ids=child.reference.source_leaf_ids,
        source_order_start=0, source_order_end=max(leaf.source_order for leaf in leaves),
    )
    policy = RAGI_INTERNAL_REFERENCE_TRAVERSAL_POLICY.model_copy(
        update={"maximum_scoped_target_hits": 1})
    provider = LocalLibraryProvider(snapshot, top_k=1,
        profile=RAGI_PARAGRAPH_CHILD_PARENT_PROFILE.model_copy(
            update={"reference_traversal_policy": policy}), paragraph_bundles=(bundle,),
        internal_reference_runtime=InternalReferenceRuntime(
            artifact=SimpleNamespace(anchors=(anchor,), native_observations=(),
                manifest=SimpleNamespace(generation_id=snapshot.generation.generation_id)), policy=policy))
    proposal = SemanticReferenceProposal(
        proposal_id="proposal:page-follow", requirement_id="requirement:page-follow",
        evidence_id="evidence:origin", mention_id=mention.mention_id,
        quoted_mention=quoted, quoted_mention_digest=text_digest(quoted),
        target_description=quoted, expected_target_kind=ReferenceTargetKind.parser_target,
        material=True, reason="Follow the exact authenticated alias.",
    )
    observation, followed = provider.recover_reference_context(
        request_id="request:page-follow", query=child.retrieval_text or "",
        proposal=proposal, mention=mention, allowed_access_scope=frozenset({"public"}),
    )
    assert len(followed.selected_passages) == 1
    passage = followed.selected_passages[0]
    assert passage.text == child.retrieval_text
    assert passage.representation_id == representation_ids[0]
    assert observation.candidate_source_leaf_ids == (passage.evidence_id,)
    assert tuple(source.leaf_id for source in observation.source_leaves) == (passage.evidence_id,)
    assert tuple(observation.returned_text_by_evidence_id.values()) == (passage.text,)
    legacy = {leaf.leaf_id: leaf for leaf in paragraph_evidence_leaves(leaves, (bundle,))}
    assert legacy[passage.evidence_id].page_index == 1
    assert legacy[passage.evidence_id].text == passage.text
    assert sum(len(item.text) for item in followed.selected_passages) <= policy.maximum_context_characters
