from __future__ import annotations

import threading
from pathlib import Path

from super_rag.library.learned_runtime import (
    INTERNAL_REFERENCE_PROFILE_DIGEST,
    build_dense_index_for_active_snapshot,
    build_internal_reference_base_for_active_snapshot,
)
from super_rag.ragi.contracts import PreparationProgressStage
from super_rag.retrieval.learned_dense import RecordedEmbeddingProvider
from super_rag.retrieval.learned_index_store import (
    DenseIndexBuildStage,
    compile_embedding_projection_inputs,
)
from super_rag.retrieval.learned_profiles import QWEN3_8B_Q8_CHILD_BUNDLE
from super_rag.retrieval.learned_retrieval_contracts import project_embedding_passage
from tests.unit.test_super_rag_ragi_runtime import _runtime


def test_active_snapshot_build_factories_publish_source_closed_artifacts(tmp_path: Path) -> None:
    runtime, _manager, _services = _runtime(tmp_path)
    snapshot = runtime.store.active_snapshot()
    assert snapshot is not None
    profiles = QWEN3_8B_Q8_CHILD_BUNDLE
    inputs = compile_embedding_projection_inputs(
        snapshot=snapshot,
        paragraph_bundles=runtime.store.load_paragraph_bundles(snapshot),
        representation_kinds=profiles.projection.representation_kinds,
    )
    unit = (1.0, *(0.0 for _ in range(profiles.model.output_dimensions - 1)))
    provider = RecordedEmbeddingProvider(
        profiles.model,
        vectors_by_text_digest={
            project_embedding_passage(
                source=item,
                projection_profile=profiles.projection,
                model_profile=profiles.model,
            ).text_digest: unit
            for item in inputs
        },
    )

    progress = []
    dense = build_dense_index_for_active_snapshot(
        runtime.store,
        profiles=profiles,
        provider=provider,
        cancellation=threading.Event(),
        progress=progress.append,
    )
    dense_without_progress = build_dense_index_for_active_snapshot(
        runtime.store,
        profiles=profiles,
        provider=provider,
        cancellation=threading.Event(),
    )
    reference_progress = []
    references = build_internal_reference_base_for_active_snapshot(
        runtime.store,
        progress=reference_progress.append,
    )
    references_without_progress = build_internal_reference_base_for_active_snapshot(
        runtime.store
    )

    assert dense.generation_id == snapshot.generation.generation_id
    assert dense.row_count == len(inputs)
    assert dense.computed_vector_count == len(inputs)
    assert progress[0].stage == DenseIndexBuildStage.inventorying
    assert progress[-1].stage == DenseIndexBuildStage.finalizing
    assert progress[-1].completed_units == progress[-1].total_units == 1
    assert all("progress" not in item for item in dense.model_dump())
    assert dense_without_progress.index_id == dense.index_id
    assert dense_without_progress.manifest_digest == dense.manifest_digest
    assert dense_without_progress.row_count == dense.row_count
    assert references.generation_id == snapshot.generation.generation_id
    assert references.profile_digest == INTERNAL_REFERENCE_PROFILE_DIGEST
    assert references.corpus_manifest_digest == snapshot.generation.manifest_digest
    assert reference_progress[0].stage == PreparationProgressStage.mapping_references
    assert reference_progress[0].completed_units == 0
    assert reference_progress[0].total_units == len(snapshot.documents)
    assert reference_progress[-1].stage == PreparationProgressStage.finalizing_reference_map
    assert reference_progress[-1].completed_units == 1
    assert reference_progress[-1].total_units == 1
    assert references_without_progress.manifest_digest == references.manifest_digest


def test_internal_reference_progress_failure_does_not_change_artifact(tmp_path: Path) -> None:
    runtime, _manager, _services = _runtime(tmp_path)

    def broken_progress(_update: object) -> None:
        raise RuntimeError("telemetry unavailable")

    instrumented = build_internal_reference_base_for_active_snapshot(
        runtime.store,
        progress=broken_progress,
    )
    uninstrumented = build_internal_reference_base_for_active_snapshot(runtime.store)

    assert instrumented.manifest_digest == uninstrumented.manifest_digest
