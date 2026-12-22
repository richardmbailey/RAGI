from __future__ import annotations

import threading
from dataclasses import replace
from pathlib import Path

import pytest

from super_rag.library.learned_runtime import build_dense_index_for_active_snapshot
from super_rag.library.provider import RAGI_HYBRID_PROTECTED_RRF_PROFILE
from super_rag.ragi.contracts import SavedProjectVersion
from super_rag.ragi.knowledge_body import (
    KnowledgeBodyLineage,
    KnowledgeBodyStore,
    build_active_body_closure,
    make_knowledge_body_manifest,
    new_body_id,
    new_body_instance_id,
    new_body_version_id,
)
from super_rag.ragi.saved_project_search import (
    prepare_saved_project_index,
    saved_project_index_missing,
)
from super_rag.retrieval.learned_dense import RecordedEmbeddingProvider
from super_rag.retrieval.learned_index_store import compile_embedding_projection_inputs
from super_rag.retrieval.learned_profiles import learned_index_profile_bundle_by_id
from super_rag.retrieval.learned_retrieval_contracts import project_embedding_passage
from tests.unit.test_super_rag_ragi_runtime import _runtime


@pytest.mark.parametrize("source_index", ["complete", "absent", "different_profile", "corrupt"])
def test_saved_search_reuses_only_authenticated_matching_dense_index(
    tmp_path: Path, source_index: str,
) -> None:
    runtime, _manager, _services = _runtime(tmp_path / "source")
    source = runtime.store
    snapshot = source.active_snapshot()
    assert snapshot is not None
    profile = RAGI_HYBRID_PROTECTED_RRF_PROFILE
    assert profile.learned_index_profile_id is not None
    profiles = learned_index_profile_bundle_by_id(profile.learned_index_profile_id)
    inputs = compile_embedding_projection_inputs(
        snapshot=snapshot, paragraph_bundles=source.load_paragraph_bundles(snapshot),
        representation_kinds=profiles.projection.representation_kinds,
    )
    vector = (1.0,) + (0.0,) * (profiles.model.output_dimensions - 1)
    provider = RecordedEmbeddingProvider(profiles.model, vectors_by_text_digest={
        project_embedding_passage(
            source=item, projection_profile=profiles.projection, model_profile=profiles.model,
        ).text_digest: vector for item in inputs
    })
    if source_index != "absent":
        saved_profiles = profiles
        if source_index == "different_profile":
            saved_profiles = replace(profiles, index=profiles.index.model_copy(
                update={"profile_id": "independent-previous-index-profile.v1"},
            ))
        build_dense_index_for_active_snapshot(
            source, profiles=saved_profiles, provider=provider, cancellation=threading.Event(),
        )
    store = KnowledgeBodyStore(tmp_path / "saved-library")
    store.initialize_operational()
    manifest = make_knowledge_body_manifest(
        body_id=new_body_id(), version_id=new_body_version_id(),
        source_working_instance_id=new_body_instance_id(), display_name="Independent archive",
        created_at="2026-12-03T12:00:00Z", lineage=KnowledgeBodyLineage(),
        closure=build_active_body_closure(source.root),
        corpus_generation_id=snapshot.generation.generation_id,
        wiki_generation_id=None, question_graph_generation_id=None,
        document_count=len(snapshot.documents),
    )
    package = store.publish_package(source_body_root=source.root, manifest=manifest)
    project = SavedProjectVersion(
        project_id=manifest.body_id, version_id=manifest.version_id,
        title=manifest.display_name, manifest_digest=manifest.digest,
        corpus_generation_id=manifest.corpus_generation_id,
    )
    calls = len(provider.call_receipts)
    if source_index == "corrupt":
        dense = next(f for f in manifest.files if f.role.value == "learned_dense")
        path = package / "body" / dense.relative_path
        payload = path.read_bytes()
        path.write_bytes(bytes([payload[0] ^ 1]) + payload[1:])
        with pytest.raises(ValueError, match=r"manifest|differs"):
            prepare_saved_project_index(store, project, profile, embedding_provider=provider)
        assert len(provider.call_receipts) == calls
        assert saved_project_index_missing(store, project, profile)
        return
    prepare_saved_project_index(store, project, profile, embedding_provider=provider)
    assert not saved_project_index_missing(store, project, profile)
    if source_index == "complete":
        assert len(provider.call_receipts) == calls
    else:
        assert len(provider.call_receipts) > calls
