"""Fail-closed migration to authenticated paragraph representation generations."""

from __future__ import annotations

import json
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.corpus.canonical import HashDomain, hash_content, verify_content
from super_rag.ingestion.contracts import (
    DocumentIR,
    DocumentReconstructionRecord,
    ElementType,
    MarkdownProjectionRecord,
)
from super_rag.ingestion.observation_files import read_group
from super_rag.ingestion.paragraphs import (
    PARAGRAPH_RECONSTRUCTION_VERSION,
    LogicalParagraphStructure,
    reconstruct_logical_paragraphs,
)
from super_rag.ingestion.serialization import (
    RECONSTRUCTION_JSON_VERSION,
    reconstruction_json_bytes,
)
from super_rag.library.contracts import CorpusSnapshot, ParagraphArtifactRef
from super_rag.library.store import (
    DocumentLibraryStore,
    _corpus_root_digest,
    _placeholder_paragraph_references,
)
from super_rag.retrieval.contracts import GenerationRef, canonical_digest, canonical_json_bytes
from super_rag.retrieval.local_index import (
    RAGI_TABLE_ROUTING_CONFIGURATION,
    IndexedLeaf,
    LocalIndexDocumentLexicalIndex,
    LocalIndexDocumentReceipt,
    representation_index_document,
)
from super_rag.retrieval.paragraph_chunking import (
    ParagraphChunkingProfile,
    build_paragraph_representations,
)


class ParagraphMigrationFailureStage(StrEnum):
    before_artifact_publication = "before_artifact_publication"
    after_artifact_writes = "after_artifact_writes"
    during_index_build = "during_index_build"
    after_successor_write = "after_successor_write"
    before_pointer_swap = "before_pointer_swap"


class ParagraphMigrationResult(BaseModel):
    """Immutable receipt for a prepared, inactive paragraph generation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "super-rag-paragraph-migration-receipt.v1"
    receipt_id: str = Field(min_length=1, max_length=300)
    predecessor_generation_id: str = Field(min_length=1, max_length=200)
    successor_generation_id: str = Field(min_length=1, max_length=200)
    created_at: str = Field(min_length=1, max_length=100)
    profile_id: str = Field(min_length=1, max_length=200)
    profile_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    declared_languages: tuple[tuple[str, str], ...] = ()
    paragraph_artifacts: tuple[ParagraphArtifactRef, ...] = Field(min_length=1)
    index_artifacts: tuple[ParagraphIndexArtifactRef, ...] = Field(min_length=2)

    @model_validator(mode="after")
    def _receipt_is_closed(self) -> ParagraphMigrationResult:
        if {item.lane for item in self.index_artifacts} != {"child", "parent"} or len(
            self.index_artifacts
        ) != 2:
            raise ValueError("paragraph migration requires one child and one parent index")
        expected = (
            "paragraph-migration:"
            + canonical_digest(
                {
                    "predecessor_generation_id": self.predecessor_generation_id,
                    "successor_generation_id": self.successor_generation_id,
                    "profile_digest": self.profile_digest,
                    "declared_languages": self.declared_languages,
                    "paragraph_artifacts": [
                        item.model_dump(mode="json") for item in self.paragraph_artifacts
                    ],
                    "index_artifacts": [
                        item.model_dump(mode="json") for item in self.index_artifacts
                    ],
                }
            ).removeprefix("sha256:")[:48]
        )
        if self.receipt_id != expected:
            raise ValueError("paragraph migration receipt identity is not canonical")
        return self

    @property
    def receipt_digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


class ParagraphIndexArtifactRef(BaseModel):
    """Authenticated receipt file for one prepared paragraph index lane."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    lane: Literal["child", "parent"]
    relative_path: str = Field(min_length=1, max_length=1_000)
    artifact_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    index_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    configuration_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    receipt_id: str = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def _path_is_contained(self) -> ParagraphIndexArtifactRef:
        path = Path(self.relative_path)
        if path.is_absolute() or ".." in path.parts or path.suffix != ".json":
            raise ValueError("paragraph index artifact must use a contained JSON path")
        return self


def prepare_paragraph_migration(
    store: DocumentLibraryStore,
    *,
    declared_languages: Mapping[str, str],
    profile: ParagraphChunkingProfile | None = None,
    failure_stage: ParagraphMigrationFailureStage | None = None,
) -> ParagraphMigrationResult:
    """Prepare and verify a v5 successor without changing the active pointer."""

    profile = profile or ParagraphChunkingProfile()
    with store.mutation_lock(actor="paragraph-migration-prepare"):
        predecessor = store.active_snapshot()
        if predecessor is None:
            raise ValueError("paragraph migration requires an active corpus")
        if (
            predecessor.schema_version == "super-rag-library-corpus.v5"
            and not paragraph_generation_needs_rebuild(
                store,
                predecessor,
                profile=profile,
            )
        ):
            raise ValueError("active corpus already uses current paragraph artifacts")
        unknown_declarations = sorted(
            set(declared_languages) - {item.document_id for item in predecessor.documents}
        )
        if unknown_declarations:
            raise ValueError(
                f"language declarations name unknown documents: {unknown_declarations}"
            )

        structures = []
        for document in predecessor.documents:
            document_ir = _load_retained_document_ir(store, document)
            leaves = tuple(
                leaf for leaf in predecessor.leaves if leaf.document_id == document.document_id
            )
            source_leaf_id_by_element_id = _source_leaf_bindings(document_ir, leaves)
            structures.append(
                reconstruct_logical_paragraphs(
                    document_ir,
                    source_leaf_id_by_element_id=source_leaf_id_by_element_id,
                )
            )

        placeholder_refs = _placeholder_paragraph_references(
            [(structure, declared_languages.get(structure.document_id)) for structure in structures],
            profile=profile,
        )
        leaf_seeds = [
            leaf.model_dump(mode="json", exclude={"generation_id"}) for leaf in predecessor.leaves
        ]
        corpus_root_digest = _corpus_root_digest(
            predecessor.documents,
            leaf_seeds,
            schema_version="super-rag-library-corpus.v5",
            paragraph_artifacts=placeholder_refs,
        )
        successor_id = f"corpus-generation:{corpus_root_digest.removeprefix('sha256:')[:48]}"
        leaves = tuple(
            IndexedLeaf.model_validate({**seed, "generation_id": successor_id})
            for seed in leaf_seeds
        )
        _inject(failure_stage, ParagraphMigrationFailureStage.before_artifact_publication)

        references: list[ParagraphArtifactRef] = []
        built_bundles = []
        for structure in structures:
            document_leaves = tuple(
                leaf for leaf in predecessor.leaves if leaf.document_id == structure.document_id
            )
            bundle = build_paragraph_representations(
                structure,
                generation_id=successor_id,
                access_scope_by_leaf_id={leaf.leaf_id: ("public",) for leaf in document_leaves},
                profile=profile,
                declared_language=declared_languages.get(structure.document_id),
            )
            built_bundles.append(bundle)
            structure_payload = canonical_json_bytes(structure)
            bundle_payload = canonical_json_bytes(bundle)
            structure_digest = canonical_digest(json.loads(structure_payload))
            bundle_digest = canonical_digest(json.loads(bundle_payload))
            structure_path = store.write_content_addressed_paragraph_artifact(
                kind="structures",
                digest=structure_digest,
                payload=structure_payload,
            )
            bundle_path = store.write_content_addressed_paragraph_artifact(
                kind="bundles",
                digest=bundle_digest,
                payload=bundle_payload,
            )
            references.append(
                ParagraphArtifactRef(
                    document_id=structure.document_id,
                    source_generation_id=successor_id,
                    document_ir_digest=structure.document_ir_digest,
                    structure_id=structure.structure_id,
                    structure_digest=structure_digest,
                    structure_relative_path=structure_path,
                    bundle_id=bundle.bundle_id,
                    bundle_digest=bundle_digest,
                    bundle_relative_path=bundle_path,
                    profile_id=profile.profile_id,
                    profile_digest=profile.digest,
                    declared_language=bundle.declared_language,
                )
            )
        references.sort(key=lambda item: item.document_id)
        _inject(failure_stage, ParagraphMigrationFailureStage.after_artifact_writes)

        _inject(failure_stage, ParagraphMigrationFailureStage.during_index_build)
        source_leaves = {leaf.leaf_id: leaf for leaf in leaves}
        configuration_digest = canonical_digest(
            RAGI_TABLE_ROUTING_CONFIGURATION.model_dump(mode="json")
        )
        index_artifacts: list[ParagraphIndexArtifactRef] = []
        for lane, artifacts in (
            ("child", tuple(item for bundle in built_bundles for item in bundle.children)),
            ("parent", tuple(item for bundle in built_bundles for item in bundle.parents)),
        ):
            index = LocalIndexDocumentLexicalIndex(
                [
                    representation_index_document(
                        artifact,
                        source_leaves=source_leaves,
                    )
                    for artifact in artifacts
                ],
                configuration=RAGI_TABLE_ROUTING_CONFIGURATION,
            )
            index_payload = canonical_json_bytes(index.receipt)
            index_artifact_digest = canonical_digest(json.loads(index_payload))
            index_path = store.write_content_addressed_paragraph_artifact(
                kind="indexes",
                digest=index_artifact_digest,
                payload=index_payload,
            )
            index_artifacts.append(
                ParagraphIndexArtifactRef(
                    lane=cast(Literal["child", "parent"], lane),
                    relative_path=index_path,
                    artifact_digest=index_artifact_digest,
                    index_digest=index.receipt.index_digest,
                    configuration_digest=configuration_digest,
                    receipt_id=index.receipt.receipt_id,
                )
            )

        generation_seed: dict[str, object] = {
            "generation_id": successor_id,
            "corpus_root_digest": corpus_root_digest,
            "activation_sequence": predecessor.generation.activation_sequence + 1,
            "document_digests": [item.raw_digest for item in predecessor.documents],
            "paragraph_artifacts": [item.model_dump(mode="json") for item in references],
        }
        generation = GenerationRef(
            generation_id=successor_id,
            manifest_digest=canonical_digest(generation_seed),
            corpus_root_digest=corpus_root_digest,
            activation_sequence=predecessor.generation.activation_sequence + 1,
        )
        successor = CorpusSnapshot(
            schema_version="super-rag-library-corpus.v5",
            generation=generation,
            created_at=predecessor.created_at,
            documents=predecessor.documents,
            leaves=leaves,
            paragraph_artifacts=tuple(references),
        )
        store.write_snapshot_if_absent(successor)
        store.load_snapshot(successor_id)
        _inject(failure_stage, ParagraphMigrationFailureStage.after_successor_write)

        language_items = tuple(sorted(declared_languages.items()))
        receipt_id = (
            "paragraph-migration:"
            + canonical_digest(
                {
                    "predecessor_generation_id": predecessor.generation.generation_id,
                    "successor_generation_id": successor_id,
                    "profile_digest": profile.digest,
                    "declared_languages": language_items,
                    "paragraph_artifacts": [item.model_dump(mode="json") for item in references],
                    "index_artifacts": [item.model_dump(mode="json") for item in index_artifacts],
                }
            ).removeprefix("sha256:")[:48]
        )
        result = ParagraphMigrationResult(
            receipt_id=receipt_id,
            predecessor_generation_id=predecessor.generation.generation_id,
            successor_generation_id=successor_id,
            created_at=predecessor.created_at,
            profile_id=profile.profile_id,
            profile_digest=profile.digest,
            declared_languages=language_items,
            paragraph_artifacts=tuple(references),
            index_artifacts=tuple(index_artifacts),
        )
        store.write_paragraph_migration_receipt(
            receipt_id,
            canonical_json_bytes(result),
        )
        _inject(failure_stage, ParagraphMigrationFailureStage.before_pointer_swap)
        return result


def paragraph_generation_needs_rebuild(
    store: DocumentLibraryStore,
    snapshot: CorpusSnapshot,
    *,
    profile: ParagraphChunkingProfile | None = None,
) -> bool:
    """Report whether authenticated paragraph artifacts use obsolete policies."""

    profile = profile or ParagraphChunkingProfile()
    if snapshot.schema_version != "super-rag-library-corpus.v5":
        return True
    if len(snapshot.paragraph_artifacts) != len(snapshot.documents):
        return True
    for reference in snapshot.paragraph_artifacts:
        if reference.profile_digest != profile.digest:
            return True
        path = store.root / reference.structure_relative_path
        if path.is_symlink() or not path.is_file():
            raise ValueError("paragraph structure artifact is missing or unsafe")
        payload = path.read_bytes()
        if canonical_digest(json.loads(payload)) != reference.structure_digest:
            raise ValueError("paragraph structure artifact digest is invalid")
        structure = LogicalParagraphStructure.model_validate_json(payload)
        if structure.algorithm_version != PARAGRAPH_RECONSTRUCTION_VERSION:
            return True
    return False


def activate_paragraph_generation(
    store: DocumentLibraryStore,
    result: ParagraphMigrationResult,
) -> CorpusSnapshot:
    """Activate only the exact verified successor named by a migration receipt."""

    with store.mutation_lock(actor="paragraph-migration-activate"):
        stored = store.read_paragraph_migration_receipt(result.receipt_id)
        if stored != result:
            raise ValueError("paragraph migration receipt differs from durable evidence")
        _validate_index_artifacts(store, result)
        return store.activate_snapshot(
            result.successor_generation_id,
            expected_active_generation_id=result.predecessor_generation_id,
        )


def rollback_paragraph_generation(
    store: DocumentLibraryStore,
    result: ParagraphMigrationResult,
) -> CorpusSnapshot:
    """Restore the authenticated predecessor without deleting the successor."""

    with store.mutation_lock(actor="paragraph-migration-rollback"):
        stored = store.read_paragraph_migration_receipt(result.receipt_id)
        if stored != result:
            raise ValueError("paragraph migration receipt differs from durable evidence")
        return store.activate_snapshot(
            result.predecessor_generation_id,
            expected_active_generation_id=result.successor_generation_id,
        )


def _load_retained_document_ir(store: DocumentLibraryStore, document) -> DocumentIR:
    artifact_directory = store.retained_source_directory(document.artifact_directory)
    document_ir_path = artifact_directory / "document-ir.json"
    reconstruction_path = artifact_directory / "reconstruction.json"
    projection_path = artifact_directory / "projection.json"
    markdown_path = artifact_directory / "document.md"
    if not document_ir_path.is_file() or document_ir_path.is_symlink():
        raise ValueError("retained DocumentIR artifact is missing or unsafe")
    if not reconstruction_path.is_file() or reconstruction_path.is_symlink():
        raise ValueError("retained reconstruction artifact is missing or unsafe")
    if (
        not projection_path.is_file()
        or projection_path.is_symlink()
        or not markdown_path.is_file()
        or markdown_path.is_symlink()
    ):
        raise ValueError("retained projection artifact is missing or unsafe")
    try:
        document_ir = DocumentIR.model_validate_json(document_ir_path.read_bytes())
        reconstruction = DocumentReconstructionRecord.model_validate_json(
            reconstruction_path.read_bytes()
        )
        projection = MarkdownProjectionRecord.model_validate_json(projection_path.read_bytes())
    except Exception as exc:
        raise ValueError("retained DocumentIR or reconstruction artifact is invalid") from exc
    document_ir_payload = reconstruction_json_bytes(document_ir)
    if reconstruction.document_ir_hash is None:
        raise ValueError("retained reconstruction does not bind its DocumentIR")
    verify_content(document_ir_payload, reconstruction.document_ir_hash)
    projection_payload = reconstruction_json_bytes(projection)
    projection_hash = hash_content(
        projection_payload,
        domain=HashDomain.canonical_json,
        canonicalization_version=RECONSTRUCTION_JSON_VERSION,
    )
    verify_content(markdown_path.read_bytes(), projection.markdown_hash)
    if (
        projection.document_ir_hash != reconstruction.document_ir_hash
        or projection_hash not in reconstruction.projection_hashes
        or projection.markdown_hash not in reconstruction.projection_hashes
    ):
        raise ValueError("retained projection identity differs from reconstruction evidence")
    if (
        document_ir.document_id != document.document_id
        or document_ir.document_version != document.document_version
        or document_ir.raw_file_hash.digest != document.raw_digest
        or reconstruction.document_id != document.document_id
        or reconstruction.reconstruction_id != document.reconstruction_id
    ):
        raise ValueError("retained DocumentIR identity differs from the corpus document")
    from super_rag.ingestion.marker_artifacts import (
        MAX_MARKER_NATIVE_JSON_BYTES,
        marker_native_artifact_signal,
        marker_unlocated_provider_signal,
        marker_visual_page_signal,
        validate_marker_native_artifact,
    )
    from super_rag.retrieval.artifact_io import _safe_read

    def optional_signal_payload(name: str) -> bytes | None:
        # Classification is not authentication. Preserve legacy missing/unrelated
        # artifacts; any positive signal enters the existing fail-closed reader.
        path = artifact_directory / name
        if path.exists() or path.is_symlink():
            try:
                return _safe_read(path, MAX_MARKER_NATIVE_JSON_BYTES)
            except (OSError, ValueError):
                return None
        return None

    registry_signal_payload = optional_signal_payload("component-registry.json")
    metadata_signal_payload = optional_signal_payload("marker-meta-json.json")
    native_path = artifact_directory / "marker-native-json.json"
    native_signal = (
        marker_native_artifact_signal(registry_signal_payload)
        or native_path.exists()
        or native_path.is_symlink()
    )
    proof_path = artifact_directory / "marker-unlocated-provider-text.json"
    unlocated_signal = marker_unlocated_provider_signal(
        document_ir,
        reconstruction,
        registry_payload=registry_signal_payload,
        metadata_payload=metadata_signal_payload,
        proof_present=proof_path.exists() or proof_path.is_symlink(),
    )
    visual_proof_path = artifact_directory / "marker-visual-page-reviews.json"
    visual_signal = marker_visual_page_signal(
        reconstruction,
        registry_payload=registry_signal_payload,
        metadata_payload=metadata_signal_payload,
        proof_present=visual_proof_path.exists() or visual_proof_path.is_symlink(),
    )
    from super_rag.ingestion.marker_provider_payload import provider_descriptor_signal
    provider_path = artifact_directory / "marker-provider-records.json"
    provider_signal = (provider_path.exists() or provider_path.is_symlink()
                       or reconstruction.marker_provider_records_hash is not None
                       or provider_descriptor_signal(metadata_signal_payload))
    if (
        provider_signal
        or reconstruction.marker_native_artifact_hash is not None
        or reconstruction.marker_visual_page_reviews_hash is not None
        or unlocated_signal
        or visual_signal
        or native_signal
    ):
        # Explicit visual-only coverage must remain authenticated when indexes
        # reopen retained source evidence, as well as at initial publication.
        registry_payload = _safe_read(
            artifact_directory / "component-registry.json", MAX_MARKER_NATIVE_JSON_BYTES
        )
        verify_content(registry_payload, reconstruction.component_registry_hash)
        if (
            reconstruction.marker_visual_page_reviews_hash is not None
            or unlocated_signal
            or visual_signal
            or native_signal
            or provider_signal
            or json.loads(registry_payload).get("schema_version")
            in {
                "super-rag-marker-component-registry.v5",
                "super-rag-marker-component-registry.v6",
                "super-rag-marker-component-registry.v7",
            }
        ):
            retained_payloads = {"component-registry": registry_payload}
            grouped = read_group(artifact_directory)
            if grouped:
                retained_payloads.update({Path(k).stem: raw for k, raw in grouped.items()})
            for path in artifact_directory.iterdir():
                if path.stem in {
                    "marker-native-json",
                    "marker-meta-json",
                    "marker-provider-records",
                    "marker-runtime-provenance",
                    "marker-local-ocr-policy",
                    "marker-visual-page-reviews",
                    "marker-unlocated-provider-text",
                    "marker-source-map",
                    "preflight",
                } or path.stem.startswith(
                    ("marker-figure-", "marker-unlocated-figure-", "observation-")
                ):
                    retained_payloads[path.stem] = _safe_read(path, MAX_MARKER_NATIVE_JSON_BYTES)
            validate_marker_native_artifact(document_ir, reconstruction, retained_payloads)
    originals = store.retained_source_directory(
        (store.originals / "accepted" / document.raw_digest.removeprefix("sha256:")).relative_to(store.root).as_posix()
    )
    candidates = tuple(path for path in originals.iterdir()) if originals.is_dir() else ()
    if not candidates or not any(
        path.is_file()
        and not path.is_symlink()
        and hash_content(
            path.read_bytes(),
            domain=HashDomain.raw_bytes,
            canonicalization_version="raw-bytes.v1",
        ).digest
        == document.raw_digest
        for path in candidates
    ):
        raise ValueError("retained raw document does not verify against the corpus identity")
    return document_ir


def _source_leaf_bindings(
    document_ir: DocumentIR,
    leaves: tuple[IndexedLeaf, ...],
) -> dict[str, str]:
    by_element: dict[str, IndexedLeaf] = {}
    for leaf in leaves:
        if len(leaf.element_ids) != 1:
            continue
        element_id = leaf.element_ids[0]
        existing = by_element.get(element_id)
        if existing is None or leaf.modality == "paragraph":
            by_element[element_id] = leaf
    elements = {element.element_id: element for element in document_ir.elements}
    bindings: dict[str, str] = {}
    for element_id, leaf in by_element.items():
        element = elements.get(element_id)
        if element is None:
            raise ValueError("source leaf references an element outside retained DocumentIR")
        if element.element_type not in {
            ElementType.paragraph, ElementType.recommendation, ElementType.list_item
        }:
            continue
        if element.text is not None and leaf.text != element.text:
            raise ValueError("source leaf text differs from retained DocumentIR text")
        bindings[element_id] = leaf.leaf_id
    return bindings


def _inject(
    selected: ParagraphMigrationFailureStage | None,
    current: ParagraphMigrationFailureStage,
) -> None:
    if selected == current:
        raise RuntimeError(f"injected paragraph migration failure at {current.value}")


def _validate_index_artifacts(
    store: DocumentLibraryStore,
    result: ParagraphMigrationResult,
) -> None:
    expected_configuration = canonical_digest(
        RAGI_TABLE_ROUTING_CONFIGURATION.model_dump(mode="json")
    )
    if {item.lane for item in result.index_artifacts} != {"child", "parent"}:
        raise ValueError("paragraph migration receipt lacks one child and one parent index")
    for reference in result.index_artifacts:
        path = store.root / reference.relative_path
        if path.is_symlink() or not path.is_file():
            raise ValueError("prepared paragraph index receipt is missing or unsafe")
        payload = path.read_bytes()
        if canonical_digest(json.loads(payload)) != reference.artifact_digest:
            raise ValueError("prepared paragraph index receipt digest is invalid")
        receipt = LocalIndexDocumentReceipt.model_validate_json(payload)
        if (
            receipt.generation_id != result.successor_generation_id
            or receipt.receipt_id != reference.receipt_id
            or receipt.index_digest != reference.index_digest
            or reference.configuration_digest != expected_configuration
        ):
            raise ValueError("prepared paragraph index receipt identity is not closed")


__all__ = [
    "ParagraphIndexArtifactRef",
    "ParagraphMigrationFailureStage",
    "ParagraphMigrationResult",
    "activate_paragraph_generation",
    "paragraph_generation_needs_rebuild",
    "prepare_paragraph_migration",
    "rollback_paragraph_generation",
]
