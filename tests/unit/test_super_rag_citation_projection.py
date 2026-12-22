"""Persisted, generation-bound citation projection tests."""

from __future__ import annotations

import json
import os
import stat
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from super_rag.library.citation_projection import (
    CITATION_PROJECTION_SCHEMA_VERSION,
    CitationProjection,
)
from super_rag.library.migration import (
    activate_paragraph_generation,
    prepare_paragraph_migration,
    rollback_paragraph_generation,
)
from super_rag.library.provider import (
    paragraph_evidence_leaves,
    reconstruct_retrieval_evidence,
)
from super_rag.library.store import DocumentLibraryStore, _safe_file_payload_and_signature
from super_rag.library.workflow import DocumentLibraryApplication
from super_rag.retrieval.contracts import canonical_digest, canonical_json_bytes
from tests.fixtures.projection import (
    _copy_active_generation,
    _source_inventory,
)
from tests.unit.test_super_rag_document_library import SOURCE, _Clock, _FixtureReconstructor
from tests.unit.test_super_rag_paragraph_migration import _v4_library
from tests.unit.test_super_rag_ragi_runtime import _runtime


def _legacy_rows(store: DocumentLibraryStore, generation_id: str) -> list[dict[str, object]]:
    snapshot = store.load_snapshot(generation_id)
    names = {item.document_id: item.original_name for item in snapshot.documents}
    leaves = (
        *reconstruct_retrieval_evidence(snapshot.leaves),
        *paragraph_evidence_leaves(
            snapshot.leaves,
            store.load_paragraph_bundles(snapshot),
        ),
    )
    return [
        {
            "evidence_id": f"source-leaf:{leaf.leaf_id.removeprefix('leaf:')}",
            "document_id": leaf.document_id,
            "document_name": names[leaf.document_id],
            "page_index": leaf.page_index,
            "source_leaf_id": leaf.leaf_id,
            "content_digest": leaf.content_digest,
            "excerpt": leaf.text[:4_000],
        }
        for leaf in leaves
    ]


def test_projection_is_exactly_equivalent_and_preserves_requested_order_and_duplicates(
    tmp_path: Path,
) -> None:
    runtime, _manager, _services = _runtime(tmp_path)
    snapshot = runtime.store.active_snapshot()
    assert snapshot is not None
    expected = _legacy_rows(runtime.store, snapshot.generation.generation_id)
    projection = runtime.store.load_citation_projection(snapshot.generation.generation_id)

    assert [item.model_dump(mode="json") for item in projection.expanded_entries()] == expected
    requested = (
        expected[-1]["evidence_id"],
        expected[0]["evidence_id"],
        expected[-1]["evidence_id"],
    )
    assert [item.evidence_id for item in projection.resolve(requested)] == [
        requested[0],
        requested[1],
    ]


def test_valid_projection_hit_avoids_snapshot_paragraph_and_reconstruction_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime, _manager, services = _runtime(tmp_path)
    snapshot = runtime.store.active_snapshot()
    assert snapshot is not None
    runtime.store.load_citation_projection(snapshot.generation.generation_id)

    monkeypatch.setattr(
        runtime.store,
        "load_snapshot",
        lambda *_args, **_kwargs: pytest.fail("valid hit loaded the corpus snapshot"),
    )
    monkeypatch.setattr(
        runtime.store,
        "load_paragraph_bundles",
        lambda *_args, **_kwargs: pytest.fail("valid hit loaded paragraph bundles"),
    )
    monkeypatch.setattr(
        "super_rag.library.citation_projection.reconstruct_retrieval_evidence",
        lambda *_args, **_kwargs: pytest.fail("valid hit reconstructed evidence"),
    )

    citations = runtime._citations(
        (services.evidence_id,),
        snapshot.generation.generation_id,
    )
    assert [item.evidence_id for item in citations] == [services.evidence_id]


def test_projection_rejects_unresolved_and_duplicate_entry_ids(tmp_path: Path) -> None:
    runtime, _manager, _services = _runtime(tmp_path)
    snapshot = runtime.store.active_snapshot()
    assert snapshot is not None
    projection = runtime.store.load_citation_projection(snapshot.generation.generation_id)

    with pytest.raises(ValueError, match="unresolved citation evidence IDs"):
        projection.resolve(("source-leaf:missing",))
    payload = projection.model_dump(mode="json")
    payload["entries"].append(payload["entries"][0])
    with pytest.raises(ValueError, match="duplicate evidence IDs"):
        CitationProjection.model_validate(payload)


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (lambda value: value.update(schema_version="wrong.v1"), "schema_version"),
        (lambda value: value.update(generation_id="corpus-generation:foreign"), "generation"),
        (lambda value: value.update(snapshot_digest=f"sha256:{'0' * 64}"), "snapshot"),
    ],
)
def test_projection_manifest_rejects_wrong_version_generation_and_snapshot_identity(
    tmp_path: Path,
    mutation,
    match: str,
) -> None:
    runtime, _manager, _services = _runtime(tmp_path)
    snapshot = runtime.store.active_snapshot()
    assert snapshot is not None
    generation_id = snapshot.generation.generation_id
    runtime.store.load_citation_projection(generation_id)
    manifest_path = runtime.store.citation_projection_manifest_path(generation_id)
    manifest = json.loads(manifest_path.read_bytes())
    mutation(manifest)
    manifest_path.write_bytes(canonical_json_bytes(manifest))
    runtime.store.clear_citation_projection_cache()

    with pytest.raises((ValueError, RuntimeError), match=match):
        runtime.store.load_citation_projection(generation_id)


def test_projection_rejects_corrupt_or_digest_changed_index(tmp_path: Path) -> None:
    runtime, _manager, _services = _runtime(tmp_path)
    snapshot = runtime.store.active_snapshot()
    assert snapshot is not None
    generation_id = snapshot.generation.generation_id
    runtime.store.load_citation_projection(generation_id)
    manifest = json.loads(
        runtime.store.citation_projection_manifest_path(generation_id).read_bytes()
    )
    index_path = runtime.store.root / manifest["projection_relative_path"]
    index_payload = json.loads(index_path.read_bytes())
    excerpt = index_payload["entries"][0]["excerpt"]
    index_payload["entries"][0]["excerpt"] = (
        ("X" if excerpt[:1] != "X" else "Y") + excerpt[1:]
    )
    index_path.write_bytes(canonical_json_bytes(index_payload))
    runtime.store.clear_citation_projection_cache()

    with pytest.raises(ValueError, match="digest"):
        runtime.store.load_citation_projection(generation_id)


def _replace_projection_and_manifest_with_coordinated_excerpt_tamper(
    store: DocumentLibraryStore,
    generation_id: str,
) -> None:
    manifest_path = store.citation_projection_manifest_path(generation_id)
    manifest = json.loads(manifest_path.read_bytes())
    projection_path = store.root / manifest["projection_relative_path"]
    projection = json.loads(projection_path.read_bytes())
    projection["entries"][0]["excerpt"] += " attacker-controlled text"
    projection_payload = canonical_json_bytes(projection)
    projection_digest = canonical_digest(projection)
    replacement_path = store.citation_projection_indexes / (
        f"{projection_digest.removeprefix('sha256:')}.json"
    )
    replacement_path.write_bytes(projection_payload)
    manifest["projection_digest"] = projection_digest
    manifest["projection_size_bytes"] = len(projection_payload)
    manifest["projection_relative_path"] = replacement_path.relative_to(store.root).as_posix()
    manifest_path.write_bytes(canonical_json_bytes(manifest))
    store.clear_citation_projection_cache()


def test_deactivated_projection_rejects_coordinated_manifest_and_excerpt_tamper(
    tmp_path: Path,
) -> None:
    runtime, _manager, _services = _runtime(tmp_path)
    snapshot = runtime.store.active_snapshot()
    assert snapshot is not None
    generation_id = snapshot.generation.generation_id
    runtime.store.deactivate_snapshot(expected_active_generation_id=generation_id)
    _replace_projection_and_manifest_with_coordinated_excerpt_tamper(
        runtime.store,
        generation_id,
    )

    with pytest.raises(ValueError, match="semantically exact"):
        runtime.store.load_citation_projection(generation_id)


def test_reactivation_rejects_coordinated_manifest_and_excerpt_tamper(
    tmp_path: Path,
) -> None:
    runtime, _manager, _services = _runtime(tmp_path)
    snapshot = runtime.store.active_snapshot()
    assert snapshot is not None
    generation_id = snapshot.generation.generation_id
    runtime.store.deactivate_snapshot(expected_active_generation_id=generation_id)
    _replace_projection_and_manifest_with_coordinated_excerpt_tamper(
        runtime.store,
        generation_id,
    )

    with pytest.raises(ValueError, match="semantically exact"):
        runtime.store.activate_snapshot(
            generation_id,
            expected_active_generation_id=None,
        )

    assert runtime.store.active_snapshot() is None


def test_projection_builds_private_lookup_once_per_loaded_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime, _manager, _services = _runtime(tmp_path)
    snapshot = runtime.store.active_snapshot()
    assert snapshot is not None
    projection = runtime.store.load_citation_projection(snapshot.generation.generation_id)
    payload = projection.model_dump(mode="json")
    original = CitationProjection._build_entry_lookup
    calls = 0

    def counted(self: CitationProjection):
        nonlocal calls
        calls += 1
        return original(self)

    monkeypatch.setattr(CitationProjection, "_build_entry_lookup", counted)
    loaded = CitationProjection.model_validate(payload)
    evidence_ids = tuple(item.evidence_id for item in loaded.entries[:2])

    loaded.resolve(evidence_ids)
    loaded.resolve(tuple(reversed(evidence_ids)))

    assert calls == 1


def test_safe_read_uses_open_descriptor_when_path_is_swapped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "projection.json"
    original_payload = b"a" * 200_000
    replacement_payload = b"b" * 200_000
    path.write_bytes(original_payload)
    original_read = os.read
    swapped = False

    def swapping_read(file_descriptor: int, size: int) -> bytes:
        nonlocal swapped
        chunk = original_read(file_descriptor, min(size, 65_536))
        if not swapped:
            swapped = True
            replacement = tmp_path / "replacement.json"
            replacement.write_bytes(replacement_payload)
            os.replace(replacement, path)
        return chunk

    monkeypatch.setattr(os, "read", swapping_read)

    with pytest.raises(ValueError, match="changed while being read"):
        _safe_file_payload_and_signature(
            path,
            description="test projection",
            maximum_bytes=300_000,
        )

    assert path.read_bytes() == replacement_payload


def test_safe_read_rejects_same_inode_mutation_and_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "projection.json"
    path.write_bytes(b"a" * 200_000)
    original_read = os.read
    target = path.stat()
    mutated = False

    def mutating_read(file_descriptor: int, size: int) -> bytes:
        nonlocal mutated
        chunk = original_read(file_descriptor, min(size, 65_536))
        if not mutated and os.path.samestat(os.fstat(file_descriptor), target):
            mutated = True
            path.write_bytes(b"changed")
        return chunk

    monkeypatch.setattr(os, "read", mutating_read)
    with pytest.raises(ValueError, match="changed while being read"):
        _safe_file_payload_and_signature(
            path,
            description="test projection",
            maximum_bytes=300_000,
        )

    symlink = tmp_path / "projection-link.json"
    symlink.symlink_to(path)
    with pytest.raises(ValueError, match="unsafe"):
        _safe_file_payload_and_signature(
            symlink,
            description="test projection",
            maximum_bytes=300_000,
        )


def test_profiler_copy_is_private_and_source_inventory_remains_unchanged(
    tmp_path: Path,
) -> None:
    runtime, _manager, _services = _runtime(tmp_path / "source")
    source_root = runtime.store.root
    before = _source_inventory(source_root)
    scratch_root = tmp_path / "scratch"

    identity = _copy_active_generation(source_root, scratch_root)

    assert identity["generation_id"]
    assert _source_inventory(source_root) == before
    for path in (scratch_root, *scratch_root.rglob("*")):
        mode = stat.S_IMODE(path.lstat().st_mode)
        if path.is_dir():
            assert mode == 0o700
        else:
            assert mode == 0o600


def test_truncated_manifest_fails_closed_instead_of_rebuilding(tmp_path: Path) -> None:
    runtime, _manager, _services = _runtime(tmp_path)
    snapshot = runtime.store.active_snapshot()
    assert snapshot is not None
    generation_id = snapshot.generation.generation_id
    manifest_path = runtime.store.citation_projection_manifest_path(generation_id)
    manifest_path.write_bytes(b'{"truncated":')
    runtime.store.clear_citation_projection_cache()

    with pytest.raises(ValueError):
        runtime.store.load_citation_projection(generation_id)


def test_missing_projection_is_rebuilt_for_authenticated_generation(tmp_path: Path) -> None:
    runtime, _manager, _services = _runtime(tmp_path)
    snapshot = runtime.store.active_snapshot()
    assert snapshot is not None
    generation_id = snapshot.generation.generation_id
    projection = runtime.store.load_citation_projection(generation_id)
    manifest_path = runtime.store.citation_projection_manifest_path(generation_id)
    manifest_path.unlink()
    runtime.store.clear_citation_projection_cache()

    rebuilt = runtime.store.load_citation_projection(generation_id)
    assert rebuilt == projection
    assert manifest_path.is_file()
    assert rebuilt.schema_version == CITATION_PROJECTION_SCHEMA_VERSION


def test_missing_manifest_does_not_repair_a_conflicting_active_pointer(
    tmp_path: Path,
) -> None:
    runtime, _manager, _services = _runtime(tmp_path)
    snapshot = runtime.store.active_snapshot()
    assert snapshot is not None
    generation_id = snapshot.generation.generation_id
    manifest_path = runtime.store.citation_projection_manifest_path(generation_id)
    manifest_path.unlink()
    pointer = json.loads(runtime.store.active_corpus_path.read_bytes())
    pointer["citation_projection_manifest_digest"] = f"sha256:{'0' * 64}"
    runtime.store.active_corpus_path.write_bytes(canonical_json_bytes(pointer))
    runtime.store.clear_citation_projection_cache()

    with pytest.raises(ValueError, match="manifest digest"):
        runtime.store.load_citation_projection(generation_id)


def test_legacy_active_pointer_authenticates_once_then_enables_restart_fast_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime, _manager, _services = _runtime(tmp_path)
    snapshot = runtime.store.active_snapshot()
    assert snapshot is not None
    generation_id = snapshot.generation.generation_id
    pointer = json.loads(runtime.store.active_corpus_path.read_bytes())
    pointer.pop("citation_projection_manifest_digest")
    runtime.store.active_corpus_path.write_bytes(canonical_json_bytes(pointer))
    legacy_store = DocumentLibraryStore(runtime.store.root)
    legacy_store.initialize()

    assert legacy_store.load_citation_projection(generation_id).entries
    upgraded = json.loads(legacy_store.active_corpus_path.read_bytes())
    assert upgraded["citation_projection_manifest_digest"].startswith("sha256:")

    restarted = DocumentLibraryStore(runtime.store.root)
    restarted.initialize()
    monkeypatch.setattr(
        restarted,
        "load_snapshot",
        lambda _generation_id: pytest.fail("upgraded restart loaded the corpus snapshot"),
    )
    assert restarted.load_citation_projection(generation_id).entries


def test_legacy_active_pointer_with_missing_projection_rebuilds_and_upgrades_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime, _manager, _services = _runtime(tmp_path)
    snapshot = runtime.store.active_snapshot()
    assert snapshot is not None
    generation_id = snapshot.generation.generation_id
    manifest_path = runtime.store.citation_projection_manifest_path(generation_id)
    manifest_path.unlink()
    pointer = json.loads(runtime.store.active_corpus_path.read_bytes())
    pointer.pop("citation_projection_manifest_digest")
    runtime.store.active_corpus_path.write_bytes(canonical_json_bytes(pointer))

    legacy_store = DocumentLibraryStore(runtime.store.root)
    assert legacy_store.load_citation_projection(generation_id).entries
    upgraded = json.loads(legacy_store.active_corpus_path.read_bytes())
    assert upgraded["citation_projection_manifest_digest"].startswith("sha256:")

    restarted = DocumentLibraryStore(runtime.store.root)
    monkeypatch.setattr(
        restarted,
        "load_snapshot",
        lambda _generation_id: pytest.fail("upgraded restart loaded the corpus snapshot"),
    )
    assert restarted.load_citation_projection(generation_id).entries


def test_projection_manifest_cannot_escape_or_follow_a_symlink(tmp_path: Path) -> None:
    runtime, _manager, _services = _runtime(tmp_path)
    snapshot = runtime.store.active_snapshot()
    assert snapshot is not None
    generation_id = snapshot.generation.generation_id
    runtime.store.load_citation_projection(generation_id)
    manifest_path = runtime.store.citation_projection_manifest_path(generation_id)
    manifest = json.loads(manifest_path.read_bytes())
    manifest["projection_relative_path"] = "../outside.json"
    manifest_path.write_bytes(canonical_json_bytes(manifest))
    runtime.store.clear_citation_projection_cache()
    with pytest.raises(ValueError, match="contained"):
        runtime.store.load_citation_projection(generation_id)

    manifest_path.unlink()
    manifest_path.symlink_to(tmp_path / "outside.json")
    with pytest.raises(ValueError, match="unsafe"):
        runtime.store.load_citation_projection(generation_id)


def test_projection_digest_is_content_addressed(tmp_path: Path) -> None:
    runtime, _manager, _services = _runtime(tmp_path)
    snapshot = runtime.store.active_snapshot()
    assert snapshot is not None
    generation_id = snapshot.generation.generation_id
    runtime.store.load_citation_projection(generation_id)
    manifest = json.loads(
        runtime.store.citation_projection_manifest_path(generation_id).read_bytes()
    )
    payload = json.loads((runtime.store.root / manifest["projection_relative_path"]).read_bytes())
    assert canonical_digest(payload) == manifest["projection_digest"]


def test_projection_manifest_authenticates_its_exact_file_size(tmp_path: Path) -> None:
    runtime, _manager, _services = _runtime(tmp_path)
    snapshot = runtime.store.active_snapshot()
    assert snapshot is not None
    generation_id = snapshot.generation.generation_id
    runtime.store.load_citation_projection(generation_id)
    manifest_path = runtime.store.citation_projection_manifest_path(generation_id)
    manifest = json.loads(manifest_path.read_bytes())
    projection_path = runtime.store.root / manifest["projection_relative_path"]

    assert manifest["projection_size_bytes"] == projection_path.stat().st_size

    runtime.store.deactivate_snapshot(expected_active_generation_id=generation_id)
    manifest["projection_size_bytes"] -= 1
    manifest_path.write_bytes(canonical_json_bytes(manifest))
    runtime.store.clear_citation_projection_cache()
    with pytest.raises(ValueError, match="bounded size"):
        runtime.store.load_citation_projection(generation_id)


def test_projection_build_authenticates_paragraph_artifacts_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime, _manager, _services = _runtime(tmp_path)
    snapshot = runtime.store.active_snapshot()
    assert snapshot is not None
    generation_id = snapshot.generation.generation_id
    runtime.store.citation_projection_manifest_path(generation_id).unlink()
    runtime.store.clear_citation_projection_cache()
    original = runtime.store._verify_paragraph_artifacts
    calls = 0

    def counted(snapshot_to_verify):  # type: ignore[no-untyped-def]
        nonlocal calls
        calls += 1
        return original(snapshot_to_verify)

    monkeypatch.setattr(runtime.store, "_verify_paragraph_artifacts", counted)

    runtime.store.ensure_citation_projection(snapshot)

    assert calls == 1


def test_identical_concurrent_builders_adopt_one_immutable_projection(
    tmp_path: Path,
) -> None:
    runtime, _manager, _services = _runtime(tmp_path)
    snapshot = runtime.store.active_snapshot()
    assert snapshot is not None
    generation_id = snapshot.generation.generation_id
    manifest_path = runtime.store.citation_projection_manifest_path(generation_id)
    manifest_path.unlink()
    stores = (DocumentLibraryStore(runtime.store.root), DocumentLibraryStore(runtime.store.root))
    for store in stores:
        store.initialize()
    barrier = Barrier(2)

    def build(store: DocumentLibraryStore) -> str:
        authenticated = store.load_snapshot(generation_id)
        barrier.wait()
        return store.ensure_citation_projection(authenticated).digest

    with ThreadPoolExecutor(max_workers=2) as pool:
        digests = tuple(pool.map(build, stores))

    assert digests[0] == digests[1]
    assert manifest_path.is_file() and not manifest_path.is_symlink()
    assert stores[0].load_citation_projection(generation_id) == stores[1].load_citation_projection(
        generation_id
    )


def test_interrupted_publication_with_index_but_no_manifest_recovers_without_replacing_index(
    tmp_path: Path,
) -> None:
    runtime, _manager, _services = _runtime(tmp_path)
    snapshot = runtime.store.active_snapshot()
    assert snapshot is not None
    generation_id = snapshot.generation.generation_id
    runtime.store.load_citation_projection(generation_id)
    manifest_path = runtime.store.citation_projection_manifest_path(generation_id)
    manifest = json.loads(manifest_path.read_bytes())
    index_path = runtime.store.root / manifest["projection_relative_path"]
    index_before = index_path.read_bytes()
    inode_before = index_path.stat().st_ino
    manifest_path.unlink()
    runtime.store.clear_citation_projection_cache()

    rebuilt = runtime.store.load_citation_projection(generation_id)

    assert rebuilt.entries
    assert index_path.read_bytes() == index_before
    assert index_path.stat().st_ino == inode_before


def test_deactivation_retains_immutable_projection_for_historical_replay(tmp_path: Path) -> None:
    runtime, _manager, services = _runtime(tmp_path)
    snapshot = runtime.store.active_snapshot()
    assert snapshot is not None
    generation_id = snapshot.generation.generation_id
    before = runtime.store.load_citation_projection(generation_id)

    runtime.store.deactivate_snapshot(expected_active_generation_id=generation_id)

    assert runtime.store.active_citation_projection() is None
    after = runtime.store.load_citation_projection(generation_id)
    assert after == before
    assert after.resolve((services.evidence_id,))[0].evidence_id == services.evidence_id


def test_document_removal_builds_successor_and_retains_predecessor_projection(
    tmp_path: Path,
) -> None:
    runtime, _manager, _services = _runtime(tmp_path)
    first = runtime.store.active_snapshot()
    assert first is not None
    first_projection = runtime.store.load_citation_projection(first.generation.generation_id)
    application = DocumentLibraryApplication(
        runtime.store,
        reconstructor=_FixtureReconstructor(),
        now=_Clock(),
    )
    second_source = runtime.store.inbox / "second.pdf"
    second_source.write_bytes(SOURCE.read_bytes() + b"\n% distinct second fixture\n")
    application.process_document(second_source, run_id="citation-projection:second")
    combined = runtime.store.active_snapshot()
    assert combined is not None and len(combined.documents) == 2

    successor = runtime.store.remove_document(
        first.documents[0].document_id,
        updated_at="2026-08-14T12:00:00Z",
    )

    assert successor is not None and len(successor.documents) == 1
    successor_projection = runtime.store.load_citation_projection(
        successor.generation.generation_id
    )
    assert {item.document_id for item in successor_projection.documents} == {
        successor.documents[0].document_id
    }
    assert runtime.store.load_citation_projection(first.generation.generation_id) == (
        first_projection
    )


def test_paragraph_migration_activation_and_rollback_adopt_generation_projections(
    tmp_path: Path,
) -> None:
    store, predecessor_id = _v4_library(tmp_path)
    result = prepare_paragraph_migration(store, declared_languages={})

    successor = activate_paragraph_generation(store, result)
    successor_projection = store.load_citation_projection(
        successor.generation.generation_id
    )
    assert successor_projection.paragraph_bundle_digests

    predecessor = rollback_paragraph_generation(store, result)
    predecessor_projection = store.load_citation_projection(predecessor_id)
    assert predecessor.generation.generation_id == predecessor_id
    assert predecessor_projection.generation_id == predecessor_id
    assert not predecessor_projection.paragraph_bundle_digests


def test_new_file_backed_retrieval_preserves_cached_projection_bytes(tmp_path: Path) -> None:
    from super_rag.library.provider import RAGI_PARAGRAPH_CHILD_PARENT_PROFILE, LocalLibraryProvider
    from super_rag.retrieval.file_backed_representations import FileBackedRepresentationCatalogue
    from tests.unit.test_super_rag_paragraph_migration import _fresh_v5_library

    store, snapshot = _fresh_v5_library(tmp_path)
    generation_id = snapshot.generation.generation_id
    projection = store.load_citation_projection(generation_id)
    manifest_path = store.citation_projection_manifest_path(generation_id)
    manifest_bytes = manifest_path.read_bytes()
    projection_path = store.root / json.loads(manifest_bytes)["projection_relative_path"]
    projection_bytes = projection_path.read_bytes()
    catalogue = FileBackedRepresentationCatalogue(
        root=store.root, references=snapshot.paragraph_artifacts,
        bundles=store.load_paragraph_bundles(snapshot),
        source_order_by_leaf_id={leaf.leaf_id: leaf.source_order for leaf in snapshot.leaves},
        document_id_by_leaf_id={leaf.leaf_id: leaf.document_id for leaf in snapshot.leaves},
    )
    provider = LocalLibraryProvider(snapshot, top_k=1,
        profile=RAGI_PARAGRAPH_CHILD_PARENT_PROFILE, representation_catalogue=catalogue)
    observation = provider.retrieve("invented words reconstruction", generation=snapshot.generation)
    rows = {row.evidence_id: row for row in projection.resolve(
        tuple(source.evidence_id for source in observation.source_leaves))}
    for source in observation.source_leaves:
        assert rows[source.evidence_id].excerpt == observation.returned_text_by_evidence_id[source.evidence_id]
    assert manifest_path.read_bytes() == manifest_bytes
    assert projection_path.read_bytes() == projection_bytes
