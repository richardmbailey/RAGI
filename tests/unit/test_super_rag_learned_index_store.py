from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest

from super_rag.retrieval.contracts import canonical_digest, text_digest
from super_rag.retrieval.learned_dense import RecordedEmbeddingProvider
from super_rag.retrieval.learned_index_store import (
    PersistentLearnedDenseIndexStore,
    compile_embedding_projection_inputs,
)
from super_rag.retrieval.learned_retrieval_contracts import (
    DenseIndexMatrixProfile,
    DenseIndexProfile,
    EmbeddingBatchRequest,
    EmbeddingBatchResult,
    EmbeddingMatrixDType,
    EmbeddingModelProfile,
    EmbeddingNormalization,
    EmbeddingProjectionInput,
    EmbeddingProjectionProfile,
    EmbeddingProviderKind,
    EmbeddingRepresentationKind,
    project_embedding_passage,
)
from tests.unit.test_super_rag_ragi_runtime import _runtime


def _digest(label: str) -> str:
    return canonical_digest({"label": label})


def _profiles() -> tuple[
    EmbeddingModelProfile, EmbeddingProjectionProfile, DenseIndexMatrixProfile, DenseIndexProfile
]:
    model = EmbeddingModelProfile(
        profile_id="persist-model.v1",
        provider=EmbeddingProviderKind.ollama,
        endpoint="http://127.0.0.1:11434",
        endpoint_policy="plain_http_loopback_no_proxy_no_redirect",
        admitted_provider_runtime_version="fixture",
        install_name="fixture:latest",
        model_manifest_digest="sha256:" + "a" * 64,
        quantization="F16",
        licence_id="Apache-2.0",
        trained_dimensions=3,
        output_dimensions=3,
        maximum_context_tokens=1024,
        normalization=EmbeddingNormalization.l2,
        query_instruction="Represent:",
        passage_instruction="",
        batch_size=2,
        maximum_input_characters=10_000,
        maximum_input_tokens=2_000,
        timeout_seconds=5,
        maximum_provider_concurrency=1,
        model_residency_policy="bounded_keep_alive",
        keep_alive_seconds=5,
        truncate=False,
    )
    projection = EmbeddingProjectionProfile(
        profile_id="persist-projection.v1",
        representation_kinds=(EmbeddingRepresentationKind.paragraph_child,),
        include_document_title=True,
        include_heading_path=True,
        include_routing_context=False,
        table_format="markdown_with_caption_and_footnotes",
        field_separator="\n\n",
        maximum_projected_characters=10_000,
    )
    matrix = DenseIndexMatrixProfile(
        profile_id="persist-matrix.v1",
        dtype=EmbeddingMatrixDType.float32_le,
        dimensions=3,
        normalization=EmbeddingNormalization.l2,
        norm_tolerance=1e-4,
        near_tie_tolerance=1e-7,
        maximum_rows=20,
        maximum_matrix_bytes=240,
        private_file_mode=0o600,
        maximum_cache_generations=2,
    )
    index = DenseIndexProfile(
        profile_id="persist-index.v1",
        model_profile_digest=model.digest,
        projection_profile_digest=projection.digest,
        matrix_profile_digest=matrix.digest,
        build_batch_size=2,
        maximum_build_seconds=10,
    )
    return model, projection, matrix, index


def _input(identity: str, generation: str = "corpus-generation:one") -> EmbeddingProjectionInput:
    text = f"Source-safe passage {identity}."
    return EmbeddingProjectionInput(
        input_id=f"index:{identity}",
        generation_id=generation,
        document_id="document:one",
        representation_id=f"representation:{identity}",
        representation_kind=EmbeddingRepresentationKind.paragraph_child,
        document_title="Fixture",
        heading_path=("Methods",),
        routing_context=(),
        content=text,
        content_digest=text_digest(text),
        source_leaf_ids=(f"leaf:{identity}",),
        access_scope=("tenant:one", "library:one"),
        source_order=int(identity),
    )


class _BarrierEmbeddingProvider:
    def __init__(
        self,
        delegate: RecordedEmbeddingProvider,
        barrier: threading.Barrier,
    ) -> None:
        self.delegate = delegate
        self.barrier = barrier

    def embed(
        self,
        request: EmbeddingBatchRequest,
        *,
        profile: EmbeddingModelProfile,
        cancellation: threading.Event,
    ) -> EmbeddingBatchResult:
        self.barrier.wait(timeout=5)
        return self.delegate.embed(request, profile=profile, cancellation=cancellation)


class _CancellingEmbeddingProvider:
    def __init__(self, delegate: RecordedEmbeddingProvider) -> None:
        self.delegate = delegate

    def embed(
        self,
        request: EmbeddingBatchRequest,
        *,
        profile: EmbeddingModelProfile,
        cancellation: threading.Event,
    ) -> EmbeddingBatchResult:
        result = self.delegate.embed(request, profile=profile, cancellation=cancellation)
        cancellation.set()
        return result


def test_authenticated_snapshot_compiler_preserves_paragraph_source_closure(
    tmp_path: Path,
) -> None:
    runtime, _manager, _services = _runtime(tmp_path)
    snapshot = runtime.store.active_snapshot()
    assert snapshot is not None
    bundles = runtime.store.load_paragraph_bundles(snapshot)

    children = compile_embedding_projection_inputs(
        snapshot=snapshot,
        paragraph_bundles=bundles,
        representation_kinds=(EmbeddingRepresentationKind.paragraph_child,),
    )
    parents = compile_embedding_projection_inputs(
        snapshot=snapshot,
        paragraph_bundles=bundles,
        representation_kinds=(EmbeddingRepresentationKind.paragraph_parent,),
    )
    multi_resolution = compile_embedding_projection_inputs(
        snapshot=snapshot,
        paragraph_bundles=bundles,
        representation_kinds=(EmbeddingRepresentationKind.child_and_parent,),
    )

    assert len(children) == sum(len(bundle.children) for bundle in bundles)
    assert len(parents) == sum(len(bundle.parents) for bundle in bundles)
    assert len(multi_resolution) == len(children) + len(parents)
    assert all(item.generation_id == snapshot.generation.generation_id for item in children)
    assert all(item.source_leaf_ids for item in children + parents + multi_resolution)
    assert {item.representation_kind for item in multi_resolution} == {
        EmbeddingRepresentationKind.child_and_parent
    }


def test_dense_store_publishes_manifest_last_restarts_and_reuses_vectors(tmp_path: Path) -> None:
    model, projection, matrix, index = _profiles()
    inputs = (_input("1"), _input("2"))
    vectors = {
        project_embedding_passage(
            source=item, projection_profile=projection, model_profile=model
        ).text_digest: value
        for item, value in zip(inputs, ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), strict=True)
    }
    provider = RecordedEmbeddingProvider(model, vectors_by_text_digest=vectors)
    store = PersistentLearnedDenseIndexStore(tmp_path / "library", maximum_open_indexes=1)
    receipt = store.build(
        inputs=inputs,
        model_profile=model,
        projection_profile=projection,
        matrix_profile=matrix,
        index_profile=index,
        corpus_manifest_digest=_digest("corpus-one"),
        access_domain_digest=_digest("access"),
        embedding_input_records_digest=_digest("inputs"),
        embedding_specification_record_digest=_digest("spec"),
        provider=provider,
        cancellation=threading.Event(),
    )
    assert receipt.state == "published"
    assert receipt.computed_vector_count == 2
    opened = store.open(
        generation_id=inputs[0].generation_id,
        index_profile=index,
        model_profile=model,
        projection_profile=projection,
        matrix_profile=matrix,
        corpus_manifest_digest=_digest("corpus-one"),
        access_domain_digest=_digest("access"),
    )
    assert isinstance(opened.matrix, np.memmap)
    assert opened.matrix.shape == (2, 3)
    store.close()

    restarted = PersistentLearnedDenseIndexStore(tmp_path / "library")
    assert restarted.status(inputs[0].generation_id, index.digest).state.value == "ready"
    reopened = restarted.open(
        generation_id=inputs[0].generation_id,
        index_profile=index,
        model_profile=model,
        projection_profile=projection,
        matrix_profile=matrix,
        corpus_manifest_digest=_digest("corpus-one"),
        access_domain_digest=_digest("access"),
    )
    assert reopened.row_map.rows[1].source_leaf_ids == ("leaf:2",)

    successor = tuple(_input(str(number), "corpus-generation:two") for number in (1, 2))
    reused = restarted.build(
        inputs=successor,
        model_profile=model,
        projection_profile=projection,
        matrix_profile=matrix,
        index_profile=index,
        corpus_manifest_digest=_digest("corpus-two"),
        access_domain_digest=_digest("access"),
        embedding_input_records_digest=_digest("inputs-two"),
        embedding_specification_record_digest=_digest("spec"),
        provider=provider,
        cancellation=threading.Event(),
    )
    assert reused.reused_vector_count == 2
    assert len(provider.call_receipts) == 1
    restarted.deactivate(successor[0].generation_id, index.digest)
    assert restarted.status(successor[0].generation_id, index.digest).state.value == "deactivated"
    with pytest.raises(ValueError, match="deactivated"):
        restarted.open(
            generation_id=successor[0].generation_id, index_profile=index,
            model_profile=model, projection_profile=projection, matrix_profile=matrix,
            corpus_manifest_digest=_digest("corpus-two"), access_domain_digest=_digest("access"),
        )
    restarted.activate(
        generation_id=successor[0].generation_id, index_profile=index,
        model_profile=model, projection_profile=projection, matrix_profile=matrix,
        corpus_manifest_digest=_digest("corpus-two"), access_domain_digest=_digest("access"),
    )
    assert restarted.status(successor[0].generation_id, index.digest).state.value == "ready"
    restarted.deactivate(inputs[0].generation_id, index.digest)
    assert (
        restarted.garbage_collect(
            retained_manifest_digests=frozenset({reused.manifest_digest})
        )
        == 1
    )
    assert not restarted.manifest_path(inputs[0].generation_id, index.digest).exists()
    assert restarted.garbage_collect_vector_cache(retained_cache_keys=frozenset()) == 2
    assert restarted.open(
        generation_id=successor[0].generation_id,
        index_profile=index,
        model_profile=model,
        projection_profile=projection,
        matrix_profile=matrix,
        corpus_manifest_digest=_digest("corpus-two"),
        access_domain_digest=_digest("access"),
    ).matrix.shape == (2, 3)


def test_dense_store_embeds_identical_projected_text_once_with_complete_lineage(
    tmp_path: Path,
) -> None:
    model, projection, matrix, index = _profiles()
    first = _input("1")
    second = _input("2").model_copy(
        update={
            "content": first.content,
            "content_digest": first.content_digest,
        }
    )
    projected = project_embedding_passage(
        source=first,
        projection_profile=projection,
        model_profile=model,
    )
    provider = RecordedEmbeddingProvider(
        model,
        vectors_by_text_digest={projected.text_digest: (1.0, 0.0, 0.0)},
    )
    store = PersistentLearnedDenseIndexStore(tmp_path / "library")

    receipt = store.build(
        inputs=(first, second),
        model_profile=model,
        projection_profile=projection,
        matrix_profile=matrix,
        index_profile=index,
        corpus_manifest_digest=_digest("duplicate-corpus"),
        access_domain_digest=_digest("access"),
        embedding_input_records_digest=_digest("duplicate-inputs"),
        embedding_specification_record_digest=_digest("spec"),
        provider=provider,
        cancellation=threading.Event(),
    )

    assert receipt.computed_vector_count == 2
    assert receipt.batch_count == 1
    assert len(provider.call_receipts) == 1
    call = provider.call_receipts[0]
    assert len(call.input_ids) == 1
    assert call.disclosures[0].source_artifact_ids == ("leaf:1", "leaf:2")
    opened = store.open(
        generation_id=first.generation_id,
        index_profile=index,
        model_profile=model,
        projection_profile=projection,
        matrix_profile=matrix,
        corpus_manifest_digest=_digest("duplicate-corpus"),
        access_domain_digest=_digest("access"),
    )
    assert np.array_equal(opened.matrix[0], opened.matrix[1])


def test_concurrent_dense_builders_adopt_one_complete_winner(tmp_path: Path) -> None:
    model, projection, matrix, index = _profiles()
    inputs = (_input("1"), _input("2"))
    vectors = {
        project_embedding_passage(
            source=item, projection_profile=projection, model_profile=model
        ).text_digest: value
        for item, value in zip(inputs, ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), strict=True)
    }
    barrier = threading.Barrier(2)
    providers = tuple(
        _BarrierEmbeddingProvider(
            RecordedEmbeddingProvider(model, vectors_by_text_digest=vectors), barrier
        )
        for _ in range(2)
    )
    stores = tuple(PersistentLearnedDenseIndexStore(tmp_path / "library") for _ in range(2))
    receipts: list[object] = []
    failures: list[BaseException] = []

    def build(position: int) -> None:
        try:
            receipts.append(
                stores[position].build(
                    inputs=inputs,
                    model_profile=model,
                    projection_profile=projection,
                    matrix_profile=matrix,
                    index_profile=index,
                    corpus_manifest_digest=_digest("corpus-one"),
                    access_domain_digest=_digest("access"),
                    embedding_input_records_digest=_digest("inputs"),
                    embedding_specification_record_digest=_digest("spec"),
                    provider=providers[position],
                    cancellation=threading.Event(),
                )
            )
        except BaseException as exc:  # pragma: no cover - assertion reports exact failure
            failures.append(exc)

    threads = tuple(threading.Thread(target=build, args=(position,)) for position in range(2))
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert not failures
    assert len(receipts) == 2
    assert stores[0].validate_stored_files(inputs[0].generation_id, index.digest).row_count == 2


def test_cancellation_after_embedding_prevents_dense_index_publication(
    tmp_path: Path,
) -> None:
    model, projection, matrix, index = _profiles()
    item = _input("1", "corpus-generation:cancel-during-build")
    projected = project_embedding_passage(
        source=item,
        projection_profile=projection,
        model_profile=model,
    )
    cancellation = threading.Event()
    provider = _CancellingEmbeddingProvider(
        RecordedEmbeddingProvider(
            model,
            vectors_by_text_digest={projected.text_digest: (1.0, 0.0, 0.0)},
        )
    )
    store = PersistentLearnedDenseIndexStore(tmp_path / "library")

    with pytest.raises(RuntimeError, match="cancelled"):
        store.build(
            inputs=(item,),
            model_profile=model,
            projection_profile=projection,
            matrix_profile=matrix,
            index_profile=index,
            corpus_manifest_digest=_digest("cancel-during-build"),
            access_domain_digest=_digest("access"),
            embedding_input_records_digest=_digest("cancel-during-inputs"),
            embedding_specification_record_digest=_digest("spec"),
            provider=provider,
            cancellation=cancellation,
        )

    assert cancellation.is_set()
    assert not store.manifest_path(item.generation_id, index.digest).exists()


def test_dense_store_fails_closed_on_matrix_corruption_stale_identity_and_interruption(
    tmp_path: Path,
) -> None:
    model, projection, matrix, index = _profiles()
    item = _input("1")
    projected = project_embedding_passage(
        source=item, projection_profile=projection, model_profile=model
    )
    provider = RecordedEmbeddingProvider(
        model, vectors_by_text_digest={projected.text_digest: (1.0, 0.0, 0.0)}
    )
    store = PersistentLearnedDenseIndexStore(tmp_path / "library")
    store.build(
        inputs=(item,),
        model_profile=model,
        projection_profile=projection,
        matrix_profile=matrix,
        index_profile=index,
        corpus_manifest_digest=_digest("corpus"),
        access_domain_digest=_digest("access"),
        embedding_input_records_digest=_digest("inputs"),
        embedding_specification_record_digest=_digest("spec"),
        provider=provider,
        cancellation=threading.Event(),
    )
    manifest = store.load_manifest(item.generation_id, index.digest)
    matrix_path = store.root / store.index_relative_path(manifest) / "vectors.f32"
    matrix_path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="matrix"):
        store.open(
            generation_id=item.generation_id,
            index_profile=index,
            model_profile=model,
            projection_profile=projection,
            matrix_profile=matrix,
            corpus_manifest_digest=_digest("corpus"),
            access_domain_digest=_digest("access"),
        )
    with pytest.raises(ValueError, match="corpus"):
        store.validate_manifest(
            manifest,
            index_profile=index,
            model_profile=model,
            projection_profile=projection,
            matrix_profile=matrix,
            corpus_manifest_digest=_digest("other"),
            access_domain_digest=_digest("access"),
        )

    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(RuntimeError, match="cancel"):
        store.build(
            inputs=(_input("3", "corpus-generation:cancel"),),
            model_profile=model,
            projection_profile=projection,
            matrix_profile=matrix,
            index_profile=index,
            corpus_manifest_digest=_digest("cancel"),
            access_domain_digest=_digest("access"),
            embedding_input_records_digest=_digest("inputs-cancel"),
            embedding_specification_record_digest=_digest("spec"),
            provider=provider,
            cancellation=cancelled,
        )
    assert not store.manifest_path("corpus-generation:cancel", index.digest).exists()


def test_external_passage_cache_reuses_only_approved_inputs(tmp_path: Path) -> None:
    model, projection, matrix, index = _profiles()
    original = (_input("1"), _input("2"))
    allowed = (_input("1", generation="corpus-generation:beta"),)
    vectors = {
        project_embedding_passage(source=item, projection_profile=projection, model_profile=model).text_digest:
        (1.0, 0.0, 0.0) for item in original
    }
    settings = dict(model_profile=model, projection_profile=projection, matrix_profile=matrix,
                    index_profile=index, access_domain_digest=_digest("access"),
                    embedding_specification_record_digest=_digest("spec"), cancellation=threading.Event())
    source = PersistentLearnedDenseIndexStore(tmp_path / "source")
    source.build(inputs=original, corpus_manifest_digest=_digest("original"),
                 embedding_input_records_digest=_digest("original-inputs"),
                 provider=RecordedEmbeddingProvider(model, vectors_by_text_digest=vectors), **settings)
    files_before = {p: p.stat().st_mtime_ns for p in source.vector_cache.rglob("*") if p.is_file()}
    target = PersistentLearnedDenseIndexStore(tmp_path / "beta", read_only_passage_cache=source.vector_cache)
    receipt = target.build(inputs=allowed, corpus_manifest_digest=_digest("beta"),
                           embedding_input_records_digest=_digest("beta-inputs"),
                           provider=RecordedEmbeddingProvider(model, vectors_by_text_digest={}), **settings)
    assert receipt.reused_vector_count == 1 and receipt.computed_vector_count == 0
    assert not list(target.vector_cache.iterdir())
    assert files_before == {p: p.stat().st_mtime_ns for p in source.vector_cache.rglob("*") if p.is_file()}
    manifest = target.load_manifest(allowed[0].generation_id, index.digest)
    rows = (target.root / target.index_relative_path(manifest) / "rows.json").read_text()
    assert 'index:1' in rows and 'index:2' not in rows
