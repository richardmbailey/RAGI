"""Incremental corpus snapshots remain usable by the authenticated dense index."""

from __future__ import annotations

import shutil
import threading
from pathlib import Path

import pytest

from super_rag.library.store import DocumentLibraryStore
from super_rag.retrieval.learned_dense import DenseQueryLane, RecordedEmbeddingProvider
from super_rag.retrieval.learned_index_store import (
    PersistentLearnedDenseIndexStore,
    compile_embedding_projection_inputs,
)
from super_rag.retrieval.learned_retrieval_contracts import (
    EmbeddingRepresentationKind,
    project_embedding_passage,
    project_embedding_query,
)
from tests.unit.test_super_rag_document_library import (
    _application,
    _FixtureReconstructor,
)
from tests.unit.test_super_rag_learned_index_store import _profiles

FIXTURES = Path("tests/fixtures/document_reconstruction/v1/sources")


def test_incremental_v6_snapshot_builds_reopens_and_retrieves_both_documents(
    tmp_path: Path,
) -> None:
    store, application = _application(tmp_path, _FixtureReconstructor())

    shutil.copyfile(FIXTURES / "born-digital-simple.pdf", store.inbox / "first.pdf")
    application.process_inbox(run_id="inbox:dense-first")
    first_snapshot = store.active_snapshot()
    assert first_snapshot is not None
    assert first_snapshot.schema_version == "super-rag-library-corpus.v5"
    first_bundles = store.load_paragraph_bundles(first_snapshot)
    first_inputs = compile_embedding_projection_inputs(
        snapshot=first_snapshot,
        paragraph_bundles=first_bundles,
        representation_kinds=(EmbeddingRepresentationKind.paragraph_child,),
    )
    assert first_inputs

    shutil.copyfile(FIXTURES / "active-content.pdf", store.inbox / "second.pdf")
    application.process_inbox(run_id="inbox:dense-second")
    successor = store.active_snapshot()
    assert successor is not None
    assert successor.schema_version == "super-rag-library-corpus.v6"
    assert len(successor.documents) == 2

    reloaded_store = DocumentLibraryStore(store.root)
    reloaded = reloaded_store.active_snapshot()
    assert reloaded is not None
    assert reloaded == successor
    bundles = reloaded_store.load_paragraph_bundles(reloaded)
    inputs = compile_embedding_projection_inputs(
        snapshot=reloaded,
        paragraph_bundles=bundles,
        representation_kinds=(EmbeddingRepresentationKind.paragraph_child,),
    )
    document_ids = {document.document_id for document in reloaded.documents}
    assert {item.document_id for item in inputs} == document_ids
    leaf_document_ids = {leaf.leaf_id: leaf.document_id for leaf in reloaded.leaves}
    assert all(
        {leaf_document_ids[leaf_id] for leaf_id in item.source_leaf_ids} == {item.document_id}
        for item in inputs
    )

    model, projection, matrix, index_profile = _profiles()
    vectors = {}
    document_vectors = {
        reloaded.documents[0].document_id: (1.0, 0.0, 0.0),
        reloaded.documents[1].document_id: (0.0, 1.0, 0.0),
    }
    for item in inputs:
        vectors[
            project_embedding_passage(
                source=item,
                projection_profile=projection,
                model_profile=model,
            ).text_digest
        ] = document_vectors[item.document_id]
    queries = tuple(
        DenseQueryLane(lane_id=f"lane:{document.document_id}", query=document.original_name)
        for document in reloaded.documents
    )
    for query, document in zip(queries, reloaded.documents, strict=True):
        vectors[
            project_embedding_query(
                query=query.query,
                lane_id=query.lane_id,
                model_profile=model,
            ).text_digest
        ] = document_vectors[document.document_id]
    provider = RecordedEmbeddingProvider(model, vectors_by_text_digest=vectors)

    index_store = PersistentLearnedDenseIndexStore(reloaded_store.root)
    receipt = index_store.build(
        inputs=inputs,
        model_profile=model,
        projection_profile=projection,
        matrix_profile=matrix,
        index_profile=index_profile,
        corpus_manifest_digest=reloaded.generation.manifest_digest,
        access_domain_digest="sha256:" + "a" * 64,
        embedding_input_records_digest="sha256:" + "b" * 64,
        embedding_specification_record_digest="sha256:" + "c" * 64,
        provider=provider,
        cancellation=threading.Event(),
    )
    assert receipt.state == "published"
    index_store.close()

    reopened_store = PersistentLearnedDenseIndexStore(reloaded_store.root)
    reopened = reopened_store.open(
        generation_id=reloaded.generation.generation_id,
        index_profile=index_profile,
        model_profile=model,
        projection_profile=projection,
        matrix_profile=matrix,
        corpus_manifest_digest=reloaded.generation.manifest_digest,
        access_domain_digest="sha256:" + "a" * 64,
    )
    try:
        observations = reopened.search_many(
            queries=queries,
            allowed_document_ids=frozenset(document_vectors),
            required_access_scope=frozenset({"public"}),
            top_k=1,
            provider=provider,
            cancellation=threading.Event(),
        )
        assert {observation.hits[0].document_id for observation in observations} == set(
            document_vectors
        )
        assert all(
            {leaf_document_ids[leaf_id] for leaf_id in hit.source_leaf_ids} == {hit.document_id}
            for observation in observations
            for hit in observation.hits
        )
    finally:
        reopened_store.close()

    with pytest.raises(ValueError, match="do not close"):
        compile_embedding_projection_inputs(
            snapshot=reloaded,
            paragraph_bundles=bundles[:-1],
            representation_kinds=(EmbeddingRepresentationKind.paragraph_child,),
        )

    foreign_leaves = tuple(
        leaf.model_copy(update={"leaf_id": f"leaf:foreign:{index}"})
        for index, leaf in enumerate(reloaded.leaves)
    )
    source_mismatch = reloaded.model_copy(update={"leaves": foreign_leaves})
    with pytest.raises(ValueError, match="unknown source leaf"):
        compile_embedding_projection_inputs(
            snapshot=source_mismatch,
            paragraph_bundles=bundles,
            representation_kinds=(EmbeddingRepresentationKind.paragraph_child,),
        )


def test_dense_projection_rejects_legacy_no_paragraph_snapshot(tmp_path: Path) -> None:
    store, application = _application(tmp_path, _FixtureReconstructor())
    shutil.copyfile(FIXTURES / "born-digital-simple.pdf", store.inbox / "legacy.pdf")
    application.process_inbox(run_id="inbox:dense-legacy")
    snapshot = store.active_snapshot()
    assert snapshot is not None
    legacy = snapshot.model_copy(
        update={"schema_version": "super-rag-library-corpus.v4", "paragraph_artifacts": ()}
    )

    with pytest.raises(ValueError, match=r"requires a v5(?: or v6)? paragraph snapshot"):
        compile_embedding_projection_inputs(
            snapshot=legacy,
            paragraph_bundles=(),
            representation_kinds=(EmbeddingRepresentationKind.paragraph_child,),
        )
