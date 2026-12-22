from __future__ import annotations

import json
import shutil
import time
import tracemalloc
from pathlib import Path
from threading import Event

import pytest

from super_rag.contracts import GenerationRef
from super_rag.ingestion.paragraphs import (
    PARAGRAPH_RECONSTRUCTION_VERSION,
    LogicalParagraph,
    LogicalParagraphSourceBinding,
    LogicalParagraphStructure,
    ParagraphBoundaryAssurance,
    ParagraphExclusionDecision,
    ParagraphExclusionReason,
)
from super_rag.library.contracts import CorpusSnapshot, ParagraphArtifactRef, StoredDocument
from super_rag.ragi.contracts import IndexingOutcome, JobKind, JobState
from super_rag.ragi.database import RagiDatabase
from super_rag.ragi.knowledge_body import (
    KnowledgeBodyFileRole,
    KnowledgeBodyStore,
    build_active_body_closure,
    make_active_pointer,
    new_body_id,
    new_body_instance_id,
)
from super_rag.ragi.runtime import RagiRuntime
from super_rag.retrieval.context_inventory import (
    CODEPOINT_CONTEXT_INVENTORY_PROFILE_V1,
    CODEPOINT_CONTEXT_INVENTORY_PROFILE_V2,
    CODEX_LUNA_BYTE_BOUND_CONTEXT_INVENTORY_PROFILE_V2,
    ContextInventoryArtifactStore,
    ContextInventoryJobQueue,
    ContextInventoryManifest,
    ContextInventoryProfile,
    ContextInventoryState,
    InventoryAccountingDisposition,
    build_context_inventory,
    build_context_inventory_for_library,
    context_inventory_job_handler,
)
from super_rag.retrieval.contracts import canonical_digest, text_digest
from super_rag.retrieval.local_index import IndexedLeaf
from super_rag.retrieval.paragraph_chunking import (
    ParagraphChunkingProfile,
    build_paragraph_representations,
)
from super_rag.text_mapping import SourceTextRange, TextMappingOperation, TextMappingSegment
from tests.unit.test_super_rag_paragraph_migration import _fresh_v5_library

ACCESS = "sha256:" + "a" * 64


def _leaf(order: int, text: str, modality: str, heading: tuple[str, ...]) -> IndexedLeaf:
    return IndexedLeaf(
        leaf_id=f"leaf:{order}",
        generation_id="generation:inventory",
        document_id="document:inventory",
        text=text,
        content_digest=text_digest(text),
        heading_path=heading,
        page_index=0,
        element_ids=(f"element:{order}",),
        region_ids=(f"region:{order}",),
        source_order=order,
        modality=modality,
    )


def _paragraph(order: int, text: str, heading: tuple[str, ...]) -> LogicalParagraph:
    return LogicalParagraph(
        paragraph_id=f"paragraph:{order}",
        document_id="document:inventory",
        text=text,
        content_digest=text_digest(text),
        element_ids=(f"element:{order}",),
        source_leaf_ids=(f"leaf:{order}",),
        source_bindings=(
            LogicalParagraphSourceBinding(
                element_id=f"element:{order}",
                source_leaf_id=f"leaf:{order}",
                page_index=0,
                region_ids=(f"region:{order}",),
                text_length=len(text),
            ),
        ),
        page_indexes=(0,),
        source_region_ids=(f"region:{order}",),
        section_path=heading,
        languages=("en",),
        text_mappings=(
            TextMappingSegment(
                output_start=0,
                output_end=len(text),
                operation=TextMappingOperation.exact_copy,
                source_ranges=(
                    SourceTextRange(
                        source_leaf_id=f"leaf:{order}",
                        source_element_id=f"element:{order}",
                        start_char=0,
                        end_char=len(text),
                    ),
                ),
            ),
        ),
    )


def _snapshot_and_bundle(*, include_exclusion: bool = True):
    leaves = (
        _leaf(0, "Results", "heading", ("Results",)),
        _leaf(1, "First result with café and Δ.", "paragraph", ("Results",)),
        _leaf(2, "Details", "heading", ("Results", "Details")),
        _leaf(3, "Second result.", "paragraph", ("Results", "Details")),
        _leaf(4, "Results", "heading", ("Results",)),
        _leaf(5, "x = y + 1", "formula", ("Results",)),
    )
    structure = LogicalParagraphStructure(
        structure_id="structure:inventory",
        document_id="document:inventory",
        document_version="v1",
        document_ir_digest="sha256:" + "b" * 64,
        algorithm_version=PARAGRAPH_RECONSTRUCTION_VERSION,
        paragraphs=(
            _paragraph(1, leaves[1].text, ("Results",)),
            _paragraph(3, leaves[3].text, ("Results", "Details")),
        ),
        excluded_element_ids=(("element:excluded",) if include_exclusion else ()),
        exclusion_decisions=(
            (
                ParagraphExclusionDecision(
                    element_id="element:excluded",
                    reason=ParagraphExclusionReason.review_required,
                    assurance=ParagraphBoundaryAssurance.conservative,
                ),
            )
            if include_exclusion
            else ()
        ),
    )
    paragraph_profile = ParagraphChunkingProfile()
    bundle = build_paragraph_representations(
        structure,
        generation_id="generation:inventory",
        access_scope_by_leaf_id={"leaf:1": ("local",), "leaf:3": ("local",)},
        profile=paragraph_profile,
    )
    reference = ParagraphArtifactRef(
        document_id="document:inventory",
        source_generation_id="generation:inventory",
        document_ir_digest=structure.document_ir_digest,
        structure_id=structure.structure_id,
        structure_digest=canonical_digest(structure.model_dump(mode="json")),
        structure_relative_path="derived/structure.json",
        bundle_id=bundle.bundle_id,
        bundle_digest=canonical_digest(bundle.model_dump(mode="json")),
        bundle_relative_path="derived/bundle.json",
        profile_id=paragraph_profile.profile_id,
        profile_digest=paragraph_profile.digest,
        declared_language=None,
    )
    snapshot = CorpusSnapshot(
        schema_version="super-rag-library-corpus.v5",
        generation=GenerationRef(
            generation_id="generation:inventory",
            manifest_digest="sha256:" + "c" * 64,
            corpus_root_digest="sha256:" + "d" * 64,
            activation_sequence=1,
        ),
        created_at="2026-08-27T00:00:00Z",
        documents=(
            StoredDocument(
                raw_digest="sha256:" + "e" * 64,
                document_id="document:inventory",
                document_version="v1",
                original_name="inventory.pdf",
                artifact_directory="artifacts/document-inventory",
                reconstruction_id="reconstruction:inventory",
                ingested_at="2026-08-27T00:00:00Z",
            ),
        ),
        leaves=leaves,
        paragraph_artifacts=(reference,),
    )
    return snapshot, structure, bundle


def _large_snapshot_and_bundle(paragraph_count: int = 250):
    leaves = tuple(
        _leaf(
            order,
            f"Paragraph {order}: " + "evidence Δ café " * 12,
            "paragraph",
            (f"Section {order // 25}",),
        )
        for order in range(paragraph_count)
    )
    paragraphs = tuple(
        _paragraph(order, leaf.text, leaf.heading_path) for order, leaf in enumerate(leaves)
    )
    structure = LogicalParagraphStructure(
        structure_id="structure:large-inventory",
        document_id="document:inventory",
        document_version="v1",
        document_ir_digest="sha256:" + "1" * 64,
        algorithm_version=PARAGRAPH_RECONSTRUCTION_VERSION,
        paragraphs=paragraphs,
    )
    paragraph_profile = ParagraphChunkingProfile()
    bundle = build_paragraph_representations(
        structure,
        generation_id="generation:inventory",
        access_scope_by_leaf_id={leaf.leaf_id: ("local",) for leaf in leaves},
        profile=paragraph_profile,
    )
    reference = ParagraphArtifactRef(
        document_id="document:inventory",
        source_generation_id="generation:inventory",
        document_ir_digest=structure.document_ir_digest,
        structure_id=structure.structure_id,
        structure_digest=canonical_digest(structure.model_dump(mode="json")),
        structure_relative_path="derived/large-structure.json",
        bundle_id=bundle.bundle_id,
        bundle_digest=canonical_digest(bundle.model_dump(mode="json")),
        bundle_relative_path="derived/large-bundle.json",
        profile_id=paragraph_profile.profile_id,
        profile_digest=paragraph_profile.digest,
    )
    snapshot = CorpusSnapshot(
        schema_version="super-rag-library-corpus.v5",
        generation=GenerationRef(
            generation_id="generation:inventory",
            manifest_digest="sha256:" + "2" * 64,
            corpus_root_digest="sha256:" + "3" * 64,
            activation_sequence=1,
        ),
        created_at="2026-08-27T00:00:00Z",
        documents=(
            StoredDocument(
                raw_digest="sha256:" + "4" * 64,
                document_id="document:inventory",
                document_version="v1",
                original_name="large.pdf",
                artifact_directory="artifacts/large",
                reconstruction_id="reconstruction:large",
                ingested_at="2026-08-27T00:00:00Z",
            ),
        ),
        leaves=leaves,
        paragraph_artifacts=(reference,),
    )
    return snapshot, structure, bundle


def _inventory():
    snapshot, structure, bundle = _snapshot_and_bundle()
    return build_context_inventory(
        snapshot=snapshot,
        paragraph_structures=(structure,),
        paragraph_bundles=(bundle,),
        access_partition_digest=ACCESS,
    )


def _inventory_for_generation(generation_id: str) -> ContextInventoryManifest:
    original = _inventory()
    identity_seed = original.model_dump(
        mode="json", exclude={"inventory_id", "manifest_digest"}
    ) | {
        "generation_id": generation_id,
        "corpus_manifest_digest": canonical_digest({"manifest_generation": generation_id}),
        "corpus_root_digest": canonical_digest({"root_generation": generation_id}),
    }
    inventory_id = (
        "context-inventory:" + canonical_digest(identity_seed).removeprefix("sha256:")[:48]
    )
    manifest_seed = identity_seed | {"inventory_id": inventory_id}
    return ContextInventoryManifest.model_validate(
        manifest_seed | {"manifest_digest": canonical_digest(manifest_seed)}
    )


def test_inventory_has_distinct_repeated_heading_nodes_and_exact_closure() -> None:
    inventory = _inventory()
    document = inventory.documents[0]

    assert len(document.section_nodes) == 3
    assert document.section_nodes[0].display_heading_path == ("Results",)
    assert document.section_nodes[1].display_heading_path == ("Results", "Details")
    assert document.section_nodes[2].display_heading_path == ("Results",)
    assert document.section_nodes[0].section_node_id != document.section_nodes[2].section_node_id
    assert document.section_nodes[0].ordered_source_leaf_ids == (
        "leaf:0",
        "leaf:1",
        "leaf:2",
        "leaf:3",
    )
    assert document.section_nodes[1].ordered_source_leaf_ids == ("leaf:2", "leaf:3")
    assert document.section_nodes[1].parent_section_node_id == (
        document.section_nodes[0].section_node_id
    )
    assert document.section_nodes[0].child_section_node_ids == (
        document.section_nodes[1].section_node_id,
    )
    assert document.section_nodes[2].parent_section_node_id is None
    assert document.section_nodes[2].ordered_source_leaf_ids == (
        "leaf:4",
        "leaf:5",
    )
    assert {item.source_leaf_id for item in document.atomic_records} == {
        "leaf:0",
        "leaf:2",
        "leaf:4",
        "leaf:5",
    }
    covered = {
        leaf_id
        for paragraph in document.paragraphs
        for leaf_id in paragraph.ordered_source_leaf_ids
    } | {item.source_leaf_id for item in document.atomic_records}
    assert covered == {f"leaf:{index}" for index in range(6)}
    assert tuple((item.element_id, item.reason) for item in document.excluded_records) == (
        ("element:excluded", "review_required"),
    )
    assert document.token_count is not None
    assert document.utf8_byte_count > document.character_count


def test_inventory_persists_profile_bound_measurements_below_document_level() -> None:
    inventory = _inventory()
    document = inventory.documents[0]
    source_by_id = {record.source_leaf_id: record for record in document.ordered_source_records}

    assert inventory.schema_version == "ragi-context-inventory.v2"
    assert document.schema_version == "ragi-context-inventory-document.v3"
    for section in document.section_nodes:
        records = tuple(source_by_id[item] for item in section.ordered_source_leaf_ids)
        assert section.schema_version == "ragi-context-inventory-section-node.v2"
        assert section.character_count == sum(item.character_count for item in records)
        assert section.utf8_byte_count == sum(item.utf8_byte_count for item in records)
        assert section.token_count is not None
        assert section.rendered_source_scope_digest.startswith("sha256:")
    for paragraph in document.paragraphs:
        records = tuple(source_by_id[item] for item in paragraph.ordered_source_leaf_ids)
        assert paragraph.schema_version == "ragi-context-inventory-paragraph.v2"
        assert paragraph.character_count == sum(item.character_count for item in records)
        assert paragraph.utf8_byte_count == sum(item.utf8_byte_count for item in records)
        assert paragraph.token_count is not None
        assert paragraph.rendered_source_scope_digest.startswith("sha256:")
    for atomic in document.atomic_records:
        source = source_by_id[atomic.source_leaf_id]
        assert atomic.schema_version == "ragi-context-inventory-atomic.v2"
        assert atomic.character_count == source.character_count
        assert atomic.utf8_byte_count == source.utf8_byte_count
        assert atomic.token_count is not None
        assert atomic.rendered_source_scope_digest.startswith("sha256:")


def test_subdocument_measurements_follow_conservative_and_unavailable_profiles() -> None:
    snapshot, structure, bundle = _snapshot_and_bundle(include_exclusion=False)
    conservative = build_context_inventory(
        snapshot=snapshot,
        paragraph_structures=(structure,),
        paragraph_bundles=(bundle,),
        access_partition_digest=ACCESS,
        profile=CODEX_LUNA_BYTE_BOUND_CONTEXT_INVENTORY_PROFILE_V2,
    )
    unavailable_profile = ContextInventoryProfile(
        profile_id="provider-accounting-unavailable.v1",
        source_renderer_id="renderer.v1",
        accounting_profile_id="accounting.v1",
        accounting_disposition=InventoryAccountingDisposition.unavailable,
    )
    unavailable = build_context_inventory(
        snapshot=snapshot,
        paragraph_structures=(structure,),
        paragraph_bundles=(bundle,),
        access_partition_digest=ACCESS,
        profile=unavailable_profile,
    )

    for record in (
        *conservative.documents[0].section_nodes,
        *conservative.documents[0].paragraphs,
        *conservative.documents[0].atomic_records,
    ):
        assert record.token_count is not None
        assert record.token_count >= record.utf8_byte_count
    for record in (
        *unavailable.documents[0].section_nodes,
        *unavailable.documents[0].paragraphs,
        *unavailable.documents[0].atomic_records,
    ):
        assert record.token_count is None


def test_nested_measurement_tampering_breaks_document_closure() -> None:
    document = _inventory().documents[0]
    payload = document.model_dump(mode="json")
    payload["section_nodes"][0]["character_count"] += 1

    with pytest.raises(ValueError, match="section character count"):
        type(document).model_validate(payload)


def test_historical_inventory_payload_remains_readable_without_invented_counts() -> None:
    payload = _inventory().model_dump(mode="json")
    payload["schema_version"] = "ragi-context-inventory.v1"
    for document in payload["documents"]:
        document["schema_version"] = "ragi-context-inventory-document.v2"
        for section in document["section_nodes"]:
            section["schema_version"] = "ragi-context-inventory-section-node.v1"
            for field in (
                "rendered_source_scope_digest",
                "character_count",
                "utf8_byte_count",
                "token_count",
            ):
                section.pop(field)
        for paragraph in document["paragraphs"]:
            paragraph["schema_version"] = "ragi-context-inventory-paragraph.v1"
            for field in (
                "rendered_source_scope_digest",
                "utf8_byte_count",
                "token_count",
            ):
                paragraph.pop(field)
        for atomic in document["atomic_records"]:
            atomic["schema_version"] = "ragi-context-inventory-atomic.v1"
            for field in (
                "rendered_source_scope_digest",
                "utf8_byte_count",
                "token_count",
            ):
                atomic.pop(field)
        document["record_digest"] = canonical_digest(
            {key: value for key, value in document.items() if key != "record_digest"}
        )
    identity_seed = {
        key: value
        for key, value in payload.items()
        if key not in {"inventory_id", "manifest_digest"}
    }
    payload["inventory_id"] = (
        "context-inventory:" + canonical_digest(identity_seed).removeprefix("sha256:")[:48]
    )
    payload["manifest_digest"] = canonical_digest(
        {key: value for key, value in payload.items() if key != "manifest_digest"}
    )

    historical = ContextInventoryManifest.model_validate(payload)

    assert historical.schema_version == "ragi-context-inventory.v1"
    assert historical.documents[0].section_nodes[0].token_count is None
    assert historical.documents[0].paragraphs[0].utf8_byte_count is None
    assert historical.documents[0].atomic_records[0].rendered_source_scope_digest is None


def test_unavailable_accounting_cannot_claim_token_counts() -> None:
    snapshot, structure, bundle = _snapshot_and_bundle()
    profile = ContextInventoryProfile(
        profile_id="provider-accounting-unavailable.v1",
        source_renderer_id="renderer.v1",
        accounting_profile_id="accounting.v1",
        accounting_disposition=InventoryAccountingDisposition.unavailable,
    )

    inventory = build_context_inventory(
        snapshot=snapshot,
        paragraph_structures=(structure,),
        paragraph_bundles=(bundle,),
        access_partition_digest=ACCESS,
        profile=profile,
    )

    assert inventory.documents[0].token_count is None
    conservative_profile = ContextInventoryProfile(
        profile_id="synthetic-byte-bound.v1",
        source_renderer_id="renderer.v1",
        accounting_profile_id="accounting-byte-bound.v1",
        estimator_profile_id="two-tokens-per-utf8-byte.v1",
        maximum_tokens_per_utf8_byte=2,
        accounting_disposition=InventoryAccountingDisposition.conservative_upper_bound,
    )
    conservative = build_context_inventory(
        snapshot=snapshot,
        paragraph_structures=(structure,),
        paragraph_bundles=(bundle,),
        access_partition_digest=ACCESS,
        profile=conservative_profile,
    )
    exact = _inventory()
    assert conservative.documents[0].token_count is not None
    assert exact.documents[0].token_count is not None
    assert conservative.documents[0].token_count > exact.documents[0].token_count

    codex_conservative = build_context_inventory(
        snapshot=snapshot,
        paragraph_structures=(structure,),
        paragraph_bundles=(bundle,),
        access_partition_digest=ACCESS,
        profile=CODEX_LUNA_BYTE_BOUND_CONTEXT_INVENTORY_PROFILE_V2,
    )
    assert codex_conservative.accounting_disposition == (
        InventoryAccountingDisposition.conservative_upper_bound
    )
    assert codex_conservative.maximum_tokens_per_utf8_byte == 1
    assert codex_conservative.documents[0].token_count is not None
    assert codex_conservative.documents[0].token_count >= (
        codex_conservative.documents[0].utf8_byte_count
    )
    with pytest.raises(ValueError, match="exact inventory accounting"):
        ContextInventoryProfile(
            profile_id="invalid",
            source_renderer_id="renderer.v1",
            accounting_profile_id="accounting.v1",
            accounting_disposition=InventoryAccountingDisposition.exact_tokenizer,
        )
    with pytest.raises(ValueError, match="documented byte bound"):
        ContextInventoryProfile(
            profile_id="invalid-conservative",
            source_renderer_id="renderer.v1",
            accounting_profile_id="accounting.v1",
            accounting_disposition=InventoryAccountingDisposition.conservative_upper_bound,
        )


def test_store_reuses_unchanged_inventory_and_fails_closed_on_identity_and_state(
    tmp_path: Path,
) -> None:
    inventory = _inventory()
    store = ContextInventoryArtifactStore(tmp_path)
    store.publish(inventory)
    kwargs = {
        "generation_id": inventory.generation_id,
        "corpus_manifest_digest": inventory.corpus_manifest_digest,
        "corpus_root_digest": inventory.corpus_root_digest,
        "paragraph_artifacts_digest": inventory.paragraph_artifacts_digest,
        "profile_digest": inventory.profile_digest,
        "access_partition_digest": inventory.access_partition_digest,
    }

    assert store.open(**kwargs).reused_cached_value is False
    assert store.open(**kwargs).reused_cached_value is True
    store.publish(inventory)
    with pytest.raises(ValueError, match="corpus root identity"):
        store.open(**(kwargs | {"corpus_root_digest": "sha256:" + "9" * 64}))
    foreign_access = "sha256:" + "f" * 64
    foreign_path = store.manifest_path(
        inventory.generation_id, inventory.profile_digest, foreign_access
    )
    foreign_path.parent.mkdir(parents=True)
    shutil.copyfile(
        store.manifest_path(
            inventory.generation_id,
            inventory.profile_digest,
            inventory.access_partition_digest,
        ),
        foreign_path,
    )
    with pytest.raises(ValueError, match="access identity"):
        store.open(**(kwargs | {"access_partition_digest": foreign_access}))

    store.deactivate(
        inventory.generation_id, inventory.profile_digest, inventory.access_partition_digest
    )
    readiness = store.readiness(**kwargs, job_id="job:inventory")
    assert readiness.state == ContextInventoryState.deactivated
    assert readiness.manifest_digest is None
    with pytest.raises(ValueError, match="deactivated"):
        store.open(**kwargs)
    store.activate(**kwargs)
    assert store.readiness(**kwargs).state == ContextInventoryState.ready
    snapshot, _, _ = _snapshot_and_bundle()
    assert (
        store.open_for_snapshot(
            snapshot=snapshot,
            profile=CODEPOINT_CONTEXT_INVENTORY_PROFILE_V2,
            access_partition_digest=ACCESS,
        ).manifest
        == inventory
    )
    with pytest.raises(ValueError, match="deactivated before"):
        store.remove(
            inventory.generation_id,
            inventory.profile_digest,
            inventory.access_partition_digest,
        )


def test_store_rejects_tampering_and_requires_deactivation_before_removal(
    tmp_path: Path,
) -> None:
    inventory = _inventory()
    store = ContextInventoryArtifactStore(tmp_path)
    store.publish(inventory)
    path = store.manifest_path(
        inventory.generation_id, inventory.profile_digest, inventory.access_partition_digest
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["documents"][0]["character_count"] += 1
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        store.open(
            generation_id=inventory.generation_id,
            corpus_manifest_digest=inventory.corpus_manifest_digest,
            corpus_root_digest=inventory.corpus_root_digest,
            paragraph_artifacts_digest=inventory.paragraph_artifacts_digest,
            profile_digest=inventory.profile_digest,
            access_partition_digest=inventory.access_partition_digest,
        )

    clean = ContextInventoryArtifactStore(tmp_path / "clean")
    clean.publish(inventory)
    clean.deactivate(
        inventory.generation_id, inventory.profile_digest, inventory.access_partition_digest
    )
    clean.remove(
        inventory.generation_id, inventory.profile_digest, inventory.access_partition_digest
    )
    assert not clean.manifest_path(
        inventory.generation_id, inventory.profile_digest, inventory.access_partition_digest
    ).exists()


def test_generation_switch_reset_and_bounded_removal_retain_recovery_material(
    tmp_path: Path,
) -> None:
    predecessor = _inventory_for_generation("generation:predecessor")
    active = _inventory_for_generation("generation:active")
    store = ContextInventoryArtifactStore(tmp_path)
    store.publish(predecessor)
    store.publish(active)

    assert store.deactivate_other_generations(active.generation_id) == 1
    assert (
        store.readiness(
            generation_id=predecessor.generation_id,
            corpus_manifest_digest=predecessor.corpus_manifest_digest,
            corpus_root_digest=predecessor.corpus_root_digest,
            paragraph_artifacts_digest=predecessor.paragraph_artifacts_digest,
            profile_digest=predecessor.profile_digest,
            access_partition_digest=predecessor.access_partition_digest,
        ).state
        == ContextInventoryState.deactivated
    )
    assert (
        store.readiness(
            generation_id=active.generation_id,
            corpus_manifest_digest=active.corpus_manifest_digest,
            corpus_root_digest=active.corpus_root_digest,
            paragraph_artifacts_digest=active.paragraph_artifacts_digest,
            profile_digest=active.profile_digest,
            access_partition_digest=active.access_partition_digest,
        ).state
        == ContextInventoryState.ready
    )
    assert len(store.stored_manifests()) == 2

    assert store.deactivate_all() == 2
    assert store.remove_generation(predecessor.generation_id) == 1
    assert store.stored_manifests(generation_id=predecessor.generation_id) == ()
    assert store.stored_manifests(generation_id=active.generation_id) == (active,)


def test_store_rejects_a_symlinked_artifact_directory(tmp_path: Path) -> None:
    inventory = _inventory()
    store = ContextInventoryArtifactStore(tmp_path / "store")
    path = store.manifest_path(
        inventory.generation_id, inventory.profile_digest, inventory.access_partition_digest
    )
    escaped = tmp_path / "escaped"
    escaped.mkdir()
    path.parents[2].symlink_to(escaped, target_is_directory=True)

    with pytest.raises(ValueError, match=r"symbolic link|escapes"):
        store.publish(inventory)
    assert not tuple(escaped.rglob("manifest.json"))


def test_foreign_or_incomplete_paragraph_artifacts_are_rejected() -> None:
    snapshot, structure, bundle = _snapshot_and_bundle()
    with pytest.raises(ValueError, match="one paragraph structure and bundle"):
        build_context_inventory(
            snapshot=snapshot,
            paragraph_structures=(structure,),
            paragraph_bundles=(),
            access_partition_digest=ACCESS,
        )
    foreign = bundle.model_copy(update={"generation_id": "generation:foreign"})
    with pytest.raises(ValueError, match=r"mixes generations|paragraph bundle identity"):
        build_context_inventory(
            snapshot=snapshot,
            paragraph_structures=(structure,),
            paragraph_bundles=(foreign,),
            access_partition_digest=ACCESS,
        )


def test_profile_identity_is_digest_bound() -> None:
    assert CODEPOINT_CONTEXT_INVENTORY_PROFILE_V1.digest.startswith("sha256:")
    assert CODEPOINT_CONTEXT_INVENTORY_PROFILE_V2.digest.startswith("sha256:")
    assert (
        CODEPOINT_CONTEXT_INVENTORY_PROFILE_V1.digest
        != CODEPOINT_CONTEXT_INVENTORY_PROFILE_V2.digest
    )
    snapshot, structure, bundle = _snapshot_and_bundle()
    with pytest.raises(ValueError, match="historical read-only"):
        build_context_inventory(
            snapshot=snapshot,
            paragraph_structures=(structure,),
            paragraph_bundles=(bundle,),
            access_partition_digest=ACCESS,
            profile=CODEPOINT_CONTEXT_INVENTORY_PROFILE_V1,
        )


class _InventoryLibrary:
    def __init__(self, snapshot: CorpusSnapshot, structure: object, bundle: object) -> None:
        self.snapshot = snapshot
        self.structure = structure
        self.bundle = bundle

    def load_snapshot(self, generation_id: str) -> CorpusSnapshot:
        assert generation_id == self.snapshot.generation.generation_id
        return self.snapshot

    def load_paragraph_bundles(self, snapshot: CorpusSnapshot) -> tuple[object, ...]:
        assert snapshot == self.snapshot
        return (self.bundle,)

    def load_paragraph_structures(self, snapshot: CorpusSnapshot) -> tuple[object, ...]:
        assert snapshot == self.snapshot
        return (self.structure,)


class _UnusedServices:
    def ingest_document(self, *args: object, **kwargs: object) -> object:
        raise AssertionError("ingestion must not run")

    def answer_question(self, *args: object, **kwargs: object) -> object:
        raise AssertionError("chat must not run")


def test_durable_job_is_idempotent_and_builds_from_existing_v5_artifacts(
    tmp_path: Path,
) -> None:
    snapshot, structure, bundle = _snapshot_and_bundle()
    database = RagiDatabase(tmp_path / "application")
    database.initialize()
    queue = ContextInventoryJobQueue(database)
    created = "2026-08-27T00:00:00Z"
    first = queue.submit(
        generation_id=snapshot.generation.generation_id,
        profile_digest=CODEPOINT_CONTEXT_INVENTORY_PROFILE_V2.digest,
        idempotency_key="inventory:generation:inventory:v1",
        created_at=created,
        identity="one",
    )
    replay = queue.submit(
        generation_id=snapshot.generation.generation_id,
        profile_digest=CODEPOINT_CONTEXT_INVENTORY_PROFILE_V2.digest,
        idempotency_key="inventory:generation:inventory:v1",
        created_at=created,
        identity="unused",
    )
    assert replay == first

    artifact_store = ContextInventoryArtifactStore(tmp_path / "inventory-store")
    handler = context_inventory_job_handler(
        library_store=_InventoryLibrary(snapshot, structure, bundle),
        artifact_store=artifact_store,
        access_partition_digest=ACCESS,
    )
    runtime = RagiRuntime(
        tmp_path / "application",
        database,
        _UnusedServices(),  # type: ignore[arg-type]
        index_job_handlers={JobKind.context_inventory: handler},
    )

    completed = runtime.process_one(JobKind.context_inventory)

    assert completed is not None
    assert completed.state == JobState.completed
    assert completed.indexing_outcome == IndexingOutcome.published
    assert completed.result_id is not None
    assert (
        artifact_store.readiness(
            generation_id=snapshot.generation.generation_id,
            corpus_manifest_digest=snapshot.generation.manifest_digest,
            corpus_root_digest=snapshot.generation.corpus_root_digest,
            paragraph_artifacts_digest=canonical_digest(
                [item.model_dump(mode="json") for item in snapshot.paragraph_artifacts]
            ),
            profile_digest=CODEPOINT_CONTEXT_INVENTORY_PROFILE_V2.digest,
            access_partition_digest=ACCESS,
            job_id=completed.job_id,
        ).state
        == ContextInventoryState.ready
    )


def test_cancelled_handler_does_not_publish(tmp_path: Path) -> None:
    snapshot, structure, bundle = _snapshot_and_bundle()
    artifact_store = ContextInventoryArtifactStore(tmp_path)
    handler = context_inventory_job_handler(
        library_store=_InventoryLibrary(snapshot, structure, bundle),
        artifact_store=artifact_store,
        access_partition_digest=ACCESS,
    )
    database = RagiDatabase(tmp_path / "db")
    database.initialize()
    job = ContextInventoryJobQueue(database).submit(
        generation_id=snapshot.generation.generation_id,
        profile_digest=CODEPOINT_CONTEXT_INVENTORY_PROFILE_V2.digest,
        idempotency_key="cancelled",
        created_at="2026-08-27T00:00:00Z",
        identity="cancelled",
    )
    cancellation = Event()
    cancellation.set()

    with pytest.raises(RuntimeError, match="cancelled"):
        handler(job, cancellation)
    assert not artifact_store.manifest_path(
        snapshot.generation.generation_id,
        CODEPOINT_CONTEXT_INVENTORY_PROFILE_V2.digest,
        ACCESS,
    ).exists()


def test_existing_v5_library_build_does_not_need_raw_pdf(tmp_path: Path) -> None:
    library, snapshot = _fresh_v5_library(tmp_path / "library-fixture")
    for raw_path in tuple(library.originals.rglob("*")):
        if raw_path.is_file():
            raw_path.unlink()
    artifact_store = ContextInventoryArtifactStore(tmp_path / "inventory-store")

    inventory = build_context_inventory_for_library(
        library_store=library,
        snapshot=snapshot,
        artifact_store=artifact_store,
        access_partition_digest=ACCESS,
    )

    assert inventory.generation_id == snapshot.generation.generation_id
    assert tuple(item.document_id for item in inventory.documents) == tuple(
        sorted(item.document_id for item in snapshot.documents)
    )
    assert not tuple(path for path in library.originals.rglob("*") if path.is_file())


def test_published_inventory_advances_the_active_body_retrieval_closure(
    tmp_path: Path,
) -> None:
    bodies = KnowledgeBodyStore(tmp_path / "application")
    fixture_library, _ = _fresh_v5_library(tmp_path / "library-fixture")
    shutil.copytree(fixture_library.root, bodies.active_body_root)
    library = type(fixture_library)(bodies.active_body_root)
    snapshot = library.active_snapshot()
    assert snapshot is not None
    initial = build_active_body_closure(bodies.active_body_root)
    pointer = make_active_pointer(
        body_id=new_body_id(),
        working_instance_id=new_body_instance_id(),
        active_epoch=1,
        mutation_sequence=0,
        component_roots=initial.component_roots,
        body_root_digest=initial.root_digest,
        activated_at="2026-08-27T00:00:00Z",
    )
    bodies.bootstrap_active_pointer(pointer)
    artifact_store = ContextInventoryArtifactStore(
        library.root / "derived" / "hierarchical-document-reading"
    )
    inventory = build_context_inventory_for_library(
        library_store=library,
        snapshot=snapshot,
        artifact_store=artifact_store,
        access_partition_digest=ACCESS,
    )

    updated = bodies.read_active_pointer()
    assert updated is not None
    assert updated.mutation_sequence == 1
    closure = build_active_body_closure(bodies.active_body_root)
    assert closure.root_digest == updated.body_root_digest
    assert closure.component_roots.retrieval_artifacts != (
        initial.component_roots.retrieval_artifacts
    )
    inventory_path = artifact_store.manifest_path(
        inventory.generation_id,
        inventory.profile_digest,
        inventory.access_partition_digest,
    )
    roles = {item.relative_path: item.role for item in closure.files}
    assert roles[inventory_path.relative_to(bodies.active_body_root).as_posix()] == (
        KnowledgeBodyFileRole.hierarchical_document
    )


def test_generated_large_inventory_is_linear_bounded_and_reusable(tmp_path: Path) -> None:
    snapshot, structure, bundle = _large_snapshot_and_bundle()
    store = ContextInventoryArtifactStore(tmp_path)
    tracemalloc.start()
    started = time.perf_counter()
    inventory = build_context_inventory(
        snapshot=snapshot,
        paragraph_structures=(structure,),
        paragraph_bundles=(bundle,),
        access_partition_digest=ACCESS,
    )
    build_seconds = time.perf_counter() - started
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    store.publish(inventory)
    path = store.manifest_path(
        inventory.generation_id, inventory.profile_digest, inventory.access_partition_digest
    )
    before_open_mtime = path.stat().st_mtime_ns
    started = time.perf_counter()
    opened = store.open(
        generation_id=inventory.generation_id,
        corpus_manifest_digest=inventory.corpus_manifest_digest,
        corpus_root_digest=inventory.corpus_root_digest,
        paragraph_artifacts_digest=inventory.paragraph_artifacts_digest,
        profile_digest=inventory.profile_digest,
        access_partition_digest=inventory.access_partition_digest,
    )
    open_seconds = time.perf_counter() - started

    document = inventory.documents[0]
    assert len(document.ordered_source_records) == 250
    assert len(document.paragraphs) <= 250
    assert not document.atomic_records
    assert (
        build_context_inventory(
            snapshot=snapshot,
            paragraph_structures=(structure,),
            paragraph_bundles=(bundle,),
            access_partition_digest=ACCESS,
        )
        == inventory
    )
    assert opened.manifest == inventory
    assert path.stat().st_mtime_ns == before_open_mtime
    assert path.stat().st_size < 20 * 1024 * 1024
    assert peak_bytes < 256 * 1024 * 1024
    assert build_seconds < 10
    assert open_seconds < 2
