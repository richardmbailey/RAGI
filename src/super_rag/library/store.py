"""Crash-conscious local storage for inbox, originals, corpus, and run evidence."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
from collections import Counter, OrderedDict
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from itertools import chain
from pathlib import Path, PurePosixPath
from threading import Lock, get_ident
from typing import TYPE_CHECKING, Literal, TypedDict, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    from super_rag.retrieval.paragraph_chunking import ParagraphRepresentationBundle

from super_rag.corpus.canonical import verify_content
from super_rag.ingestion.contracts import (
    DocumentElement,
    DocumentIR,
    DocumentReconstructionRecord,
    ElementType,
    MarkdownProjectionRecord,
    ProjectionSpanKind,
)
from super_rag.ingestion.marker_artifacts import validate_marker_native_artifact
from super_rag.ingestion.observation_files import group_observations
from super_rag.ingestion.paragraphs import (
    LogicalParagraphStructure,
    reconstruct_logical_paragraphs,
)
from super_rag.ingestion.preparation import (
    PDF_ORIGINAL_FALLBACK_ARTIFACT,
    PdfOriginalFallbackReceipt,
)
from super_rag.ingestion.serialization import reconstruction_json_bytes
from super_rag.json_stream import CanonicalJsonStream
from super_rag.library.citation_projection import (
    CitationProjection,
    CitationProjectionAppend,
    CitationProjectionDocument,
    CitationProjectionEntry,
    CitationProjectionManifest,
    ResolvedCitationEntry,
    build_citation_projection,
    build_citation_projection_append,
    resolve_citation_projection_stream,
)
from super_rag.library.contracts import (
    CorpusAppendSnapshot,
    CorpusSnapshot,
    IngestReceipt,
    ParagraphArtifactRef,
    StoredDocument,
    validate_document_lineage,
)
from super_rag.library.figure_assets import (
    MarkerFigureManifest,
    ResolvedFigureAsset,
    marker_image_extension,
    validate_marker_figure_payloads,
)
from super_rag.library.publication import SourcePublication
from super_rag.library.table_routing import TableCompositeCell, derive_table_routing
from super_rag.locking import (
    BodyComponentMutation,
    body_application_root,
    body_component_mutation_lock,
)
from super_rag.retrieval.admission import (
    DocumentLineageBasis,
    SourceAuthority,
    SourceAuthorityBasis,
    TemporalMetadataBasis,
)
from super_rag.retrieval.contracts import (
    GenerationRef,
    canonical_digest,
    canonical_json_bytes,
    text_digest,
)
from super_rag.retrieval.local_index import IndexedLeaf
from super_rag.retrieval.paragraph_chunking import (
    ParagraphChunkingProfile,
    build_paragraph_representations,
    normalize_paragraph_language,
)

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


class _MarkerFigureAssetBinding(TypedDict):
    document_raw_digest: str
    figure_element_id: str
    caption_element_id: str | None
    image_sha256: str
    asset_id: str
    image_path: Path
    caption_text: str | None
    content_type: Literal["image/jpeg", "image/png"]


def _canonical_payload_digest(payload: bytes) -> str:
    """Authenticate repository-written canonical JSON without decoding it twice."""

    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


@dataclass(frozen=True, slots=True)
class ActiveCorpusMetadata:
    schema_version: str
    generation: GenerationRef
    snapshot_digest: str
    created_at: str
    documents: tuple[StoredDocument, ...]
    paragraph_artifacts: tuple[ParagraphArtifactRef, ...]
    source_leaf_counts: tuple[tuple[str, int], ...]

    @property
    def source_leaf_count(self) -> int:
        return sum(count for _, count in self.source_leaf_counts)

    def source_leaf_count_for(self, document_id: str) -> int:
        return dict(self.source_leaf_counts).get(document_id, 0)


class _RuntimeCorpusCatalogue(BaseModel):
    """Small rebuildable view bound to one authenticated active pointer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["super-rag-runtime-corpus-catalogue.v1"] = (
        "super-rag-runtime-corpus-catalogue.v1"
    )
    active_pointer_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    corpus_schema_version: str = Field(min_length=1, max_length=100)
    generation: GenerationRef
    snapshot_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    snapshot_file_signature: tuple[int, int, int, int, int]
    created_at: str = Field(min_length=1, max_length=100)
    documents: tuple[StoredDocument, ...]
    paragraph_artifacts: tuple[ParagraphArtifactRef, ...]
    source_leaf_counts: dict[str, int]
    catalogue_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _catalogue_is_closed(self) -> _RuntimeCorpusCatalogue:
        document_ids = [item.document_id for item in self.documents]
        if document_ids != sorted(document_ids) or len(document_ids) != len(set(document_ids)):
            raise ValueError("runtime corpus documents must be unique and sorted")
        paragraph_ids = sorted(item.document_id for item in self.paragraph_artifacts)
        if self.corpus_schema_version in {
            "super-rag-library-corpus.v5",
            "super-rag-library-corpus.v6",
        }:
            if paragraph_ids != document_ids:
                raise ValueError("runtime paragraph artifacts do not close over documents")
        elif paragraph_ids:
            raise ValueError("legacy runtime corpus cannot name paragraph artifacts")
        if sorted(self.source_leaf_counts) != document_ids or any(
            count < 1 for count in self.source_leaf_counts.values()
        ):
            raise ValueError("runtime source-leaf counts do not close over documents")
        expected = canonical_digest(self.model_dump(mode="json", exclude={"catalogue_digest"}))
        if self.catalogue_digest != expected:
            raise ValueError("runtime corpus catalogue digest is invalid")
        return self


class DocumentLibraryStore:
    """Own the durable filesystem boundary for a local Super-RAG library."""

    def __init__(self, root: Path) -> None:
        original = root.expanduser().absolute()
        if original == Path(original.anchor):
            raise ValueError("document-library root cannot be a filesystem root")
        if original.exists() and original.is_symlink():
            raise ValueError("document-library root cannot be a symbolic link")
        self.root = original.resolve()
        self.application_root = body_application_root(self.root) or self.root
        self.inbox = self.application_root / "inbox"
        self.filestore = self.root / "filestore"
        self.originals = self.filestore / "originals"
        self.documents = self.filestore / "documents"
        self.paragraph_artifacts = self.filestore / "derived" / "paragraphs"
        self.citation_projection_root = self.filestore / "derived" / "citations"
        self.citation_projection_indexes = self.citation_projection_root / "indexes"
        self.citation_projection_manifests = self.citation_projection_root / "generations"
        self.quarantine = self.application_root / "quarantine"
        self.corpus_generations = self.root / "corpus" / "generations"
        self.active_corpus_path = self.root / "corpus" / "ACTIVE.json"
        self.runtime_corpus_catalogues = (
            self.application_root / "cache" / "runtime-corpus-catalogues"
        )
        self.receipts = self.root / "receipts" / "ingestion"
        self.paragraph_migration_receipts = self.root / "receipts" / "paragraph-migrations"
        self.inbox_runs = self.application_root / "runs" / "inbox"
        self.question_runs = self.application_root / "runs" / "questions"
        self.wiki_state_root = self.root / "wiki-state"
        self.wiki_root = self.wiki_state_root / "wiki"
        self.question_graph_root = self.wiki_state_root / "question-routing"
        self.sealed_wiki_audit_root = self.root / "sealed-audit" / "question-records"
        self.scratch = self.application_root / ".scratch"
        self.lock_path = (
            self.application_root
            / "state"
            / "knowledge-bodies"
            / "component-locks"
            / "document-library.lock"
            if self.application_root != self.root
            else self.root / ".application.lock"
        )
        self.wiki_publication_lock_path = (
            self.application_root
            / "state"
            / "knowledge-bodies"
            / "component-locks"
            / "wiki-publication.lock"
            if self.application_root != self.root
            else self.root / ".wiki-publication.lock"
        )
        self._active_snapshot_cache_lock = Lock()
        self._active_snapshot_cache_pointer: bytes | None = None
        self._active_snapshot_cache_signature: tuple[int, int] | None = None
        self._active_snapshot_cache: CorpusSnapshot | None = None
        self._paragraph_bundle_cache_lock = Lock()
        self._paragraph_bundle_cache_generation_id: str | None = None
        self._paragraph_bundle_cache_references: tuple[ParagraphArtifactRef, ...] = ()
        self._paragraph_bundle_cache: tuple[ParagraphRepresentationBundle, ...] = ()
        self._citation_projection_lock = Lock()
        self._citation_projection_cache: OrderedDict[
            str, tuple[bytes, tuple[int, int, int, int, int], CitationProjection]
        ] = OrderedDict()
        self._citation_projection_cache_limit = 4
        self._bound_append: tuple[CitationProjection, CitationProjection] | None = None

    def initialize(self) -> None:
        for directory in (
            self.inbox,
            self.originals,
            self.documents,
            self.paragraph_artifacts,
            self.citation_projection_indexes,
            self.citation_projection_manifests,
            self.quarantine,
            self.corpus_generations,
            self.runtime_corpus_catalogues,
            self.receipts,
            self.paragraph_migration_receipts,
            self.inbox_runs,
            self.question_runs,
            self.wiki_root,
            self.question_graph_root,
            self.sealed_wiki_audit_root,
            self.scratch,
        ):
            directory.mkdir(parents=True, exist_ok=True)
            if directory.is_symlink():
                raise ValueError(f"library directory cannot be a symbolic link: {directory}")

    @contextmanager
    def mutation_lock(self, *, actor: str) -> Iterator[BodyComponentMutation]:
        self.initialize()
        with body_component_mutation_lock(
            self.root,
            self.lock_path,
            actor=actor,
            local_busy_message="another document-library operation holds the lock",
            document_store=self,
        ) as mutation:
            yield mutation

    @contextmanager
    def wiki_publication_lock(self, *, actor: str) -> Iterator[None]:
        """Serialize sealed provenance and Wiki activation without taking the corpus lock."""

        self.initialize()
        with body_component_mutation_lock(
            self.root,
            self.wiki_publication_lock_path,
            actor=actor,
            local_busy_message="another Wiki publication holds the lock",
        ) as mutation:
            yield
            mutation.mark_incremental_components("sealed_provenance")

    def write_sealed_wiki_audit(self, relative_path: str, payload: bytes) -> Path:
        """Publish one immutable content-safe Wiki provenance record inside the body."""

        relative = Path(relative_path)
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or relative.parent.as_posix() != "sealed-audit/question-records"
            or relative.suffix != ".json"
        ):
            raise ValueError("sealed Wiki audit path is outside its body-owned directory")
        target = self.root / relative
        _atomic_write_new_or_verify_identity(
            target,
            payload,
            description="sealed Wiki audit",
        )
        return target

    def inbox_pdfs(self) -> tuple[Path, ...]:
        self.initialize()
        return tuple(
            path
            for path in sorted(self.inbox.iterdir(), key=lambda item: item.name.casefold())
            if path.suffix.casefold() == ".pdf"
        )

    def active_snapshot(self) -> CorpusSnapshot | None:
        with self._active_snapshot_cache_lock:
            if not self.active_corpus_path.exists():
                self._active_snapshot_cache_pointer = None
                self._active_snapshot_cache_signature = None
                self._active_snapshot_cache = None
                return None
            pointer_bytes = self.active_corpus_path.read_bytes()
            pointer = json.loads(pointer_bytes)
            if not isinstance(pointer, dict):
                raise ValueError("active corpus pointer is malformed")
            generation_id = pointer.get("generation_id")
            snapshot_digest = pointer.get("snapshot_digest")
            if not isinstance(generation_id, str) or not isinstance(snapshot_digest, str):
                raise ValueError("active corpus pointer is malformed")
            snapshot_stat = self._snapshot_path(generation_id).stat()
            snapshot_signature = (snapshot_stat.st_mtime_ns, snapshot_stat.st_size)
            if (
                self._active_snapshot_cache is not None
                and self._active_snapshot_cache_pointer == pointer_bytes
                and self._active_snapshot_cache_signature == snapshot_signature
            ):
                return self._active_snapshot_cache
            snapshot = self.load_snapshot(generation_id)
            if _snapshot_digest(snapshot) != snapshot_digest:
                raise ValueError("active corpus pointer does not authenticate its snapshot")
            self._write_runtime_corpus_catalogue(
                self._metadata_from_snapshot(snapshot),
                active_pointer_digest=canonical_digest(pointer),
            )
            self._active_snapshot_cache_pointer = pointer_bytes
            self._active_snapshot_cache_signature = snapshot_signature
            self._active_snapshot_cache = snapshot
            return snapshot

    def clear_retrieval_caches(self) -> None:
        """Drop cached corpus and citation data without moving the working body."""
        with self._active_snapshot_cache_lock:
            self._active_snapshot_cache_pointer = None
            self._active_snapshot_cache_signature = None
            self._active_snapshot_cache = None
        with self._paragraph_bundle_cache_lock:
            self._paragraph_bundle_cache_generation_id = None
            self._paragraph_bundle_cache_references = ()
            self._paragraph_bundle_cache = ()
        self.clear_citation_projection_cache()

    def active_generation_metadata(self) -> ActiveCorpusMetadata | None:
        """Authenticate active generation metadata without materialising all leaves."""

        if not self.active_corpus_path.exists():
            return None
        pointer = _read_json(self.active_corpus_path)
        active_pointer_digest = canonical_digest(pointer)
        generation_id = pointer.get("generation_id")
        snapshot_digest = pointer.get("snapshot_digest")
        if not isinstance(generation_id, str) or not isinstance(snapshot_digest, str):
            raise ValueError("active corpus pointer is malformed")
        cached = self._read_runtime_corpus_catalogue(active_pointer_digest)
        if cached is not None:
            if (
                cached.generation.generation_id != generation_id
                or cached.snapshot_digest != snapshot_digest
            ):
                raise ValueError("runtime corpus catalogue differs from its active pointer")
            return self._metadata_from_runtime_catalogue(cached)
        path = self._snapshot_path(generation_id)
        if path.is_symlink() or not path.is_file():
            raise ValueError("active corpus generation is unsafe")
        with path.open("rb") as source:
            source.seek(max(0, path.stat().st_size - 2_048))
            suffix = source.read()
        if b'"schema_version":"super-rag-library-corpus-append.v1"' in suffix:
            append = CorpusAppendSnapshot.model_validate_json(
                _safe_file_payload_and_signature(
                    path,
                    description="corpus append generation",
                    maximum_bytes=64 * 1_024 * 1_024,
                )[0]
            )
            if append.generation.generation_id != generation_id:
                raise ValueError("corpus append names another generation")
            if append.storage_digest != snapshot_digest:
                raise ValueError("active corpus pointer does not authenticate its append")
            predecessor = self._generation_metadata(
                append.predecessor_generation_id,
                append.predecessor_snapshot_digest,
            )
            counts = dict(predecessor.source_leaf_counts)
            counts[append.added_document.document_id] = len(append.added_leaves)
            metadata = ActiveCorpusMetadata(
                schema_version="super-rag-library-corpus.v6",
                generation=append.generation,
                snapshot_digest=append.storage_digest,
                created_at=append.created_at,
                documents=append.documents,
                paragraph_artifacts=append.paragraph_artifacts,
                source_leaf_counts=tuple(sorted(counts.items())),
            )
        else:
            metadata = self._read_legacy_active_metadata(
                path,
                generation_id=generation_id,
                expected_snapshot_digest=snapshot_digest,
            )
        self._write_runtime_corpus_catalogue(
            metadata,
            active_pointer_digest=active_pointer_digest,
        )
        return metadata

    def retained_source_directory(self, relative_path: str) -> Path:
        relative = PurePosixPath(relative_path)
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise ValueError("retained source directory must be confined to the store")
        directory = self.root
        for name in relative.parts:
            directory = directory / name
            if directory.is_symlink():
                raise ValueError("retained source directory resolves through a symbolic link")
        return directory

    def pdf_original_fallback(self, document: StoredDocument) -> PdfOriginalFallbackReceipt | None:
        if pdf_original_fallback_digest(document) is None:
            return None
        directory = self.retained_source_directory(document.artifact_directory)
        path = directory / f"{PDF_ORIGINAL_FALLBACK_ARTIFACT}.json"
        payload, _ = _safe_file_payload_and_signature(
            path, description="Original fallback receipt", maximum_bytes=1_000_000,
        )
        return read_bound_pdf_original_fallback(payload, document)

    def resolve_marker_figure_asset(
        self,
        *,
        generation_id: str,
        document_id: str,
        figure_element_id: str,
        authorized_document_raw_digests: frozenset[str] | None = None,
    ) -> ResolvedFigureAsset | None:
        """Resolve an active Marker target and verify its image bytes and digest."""

        binding = self._resolve_marker_figure_binding(
            generation_id=generation_id,
            document_id=document_id,
            figure_element_id=figure_element_id,
            authorized_document_raw_digests=authorized_document_raw_digests,
        )
        if binding is None:
            return None
        image_payload = _safe_file_payload_and_signature(
            binding["image_path"],
            description="Marker figure image",
            maximum_bytes=20 * 1024 * 1024,
        )[0]
        extension = "jpg" if binding["content_type"] == "image/jpeg" else "png"
        if (
            "sha256:" + hashlib.sha256(image_payload).hexdigest()
            != binding["image_sha256"]
            or marker_image_extension(binding["asset_id"], image_payload) != extension
        ):
            raise ValueError("Marker figure image differs from its source binding")
        active_after_read = self.active_generation_metadata()
        if (
            active_after_read is None
            or active_after_read.generation.generation_id != generation_id
            or not any(
                item.document_id == document_id
                and item.raw_digest == binding["document_raw_digest"]
                for item in active_after_read.documents
            )
        ):
            raise ValueError("active figure corpus changed during image resolution")
        return ResolvedFigureAsset(
            generation_id=generation_id,
            document_id=document_id,
            document_raw_digest=binding["document_raw_digest"],
            figure_element_id=binding["figure_element_id"],
            caption_element_id=binding["caption_element_id"],
            image_sha256=binding["image_sha256"],
            asset_id=binding["asset_id"],
            image_path=binding["image_path"],
            caption_text=binding["caption_text"],
        )

    def resolve_marker_figure_target(
        self,
        *,
        generation_id: str,
        document_id: str,
        caption_element_id: str,
        authorized_document_raw_digests: frozenset[str],
    ) -> str | None:
        """Resolve a caption to its active Marker figure without opening image bytes."""

        binding = self._resolve_marker_figure_binding(
            generation_id=generation_id,
            document_id=document_id,
            figure_element_id=caption_element_id,
            authorized_document_raw_digests=authorized_document_raw_digests,
        )
        return binding["figure_element_id"] if binding is not None else None

    def _resolve_marker_figure_binding(
        self,
        *,
        generation_id: str,
        document_id: str,
        figure_element_id: str,
        authorized_document_raw_digests: frozenset[str] | None,
    ) -> _MarkerFigureAssetBinding | None:
        """Validate document, caption, figure, and manifest links without opening an image."""

        metadata = self.active_generation_metadata()
        if metadata is None or metadata.generation.generation_id != generation_id:
            raise ValueError("figure request names an inactive corpus generation")
        stored = next(
            (item for item in metadata.documents if item.document_id == document_id),
            None,
        )
        if stored is None:
            raise ValueError("figure request names a document outside the active corpus")
        if (
            authorized_document_raw_digests is not None
            and stored.raw_digest not in authorized_document_raw_digests
        ):
            raise ValueError("figure document raw digest is outside the authorized roster")
        relative = PurePosixPath(stored.artifact_directory)
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or relative.parts[:2] != ("filestore", "documents")
        ):
            raise ValueError("stored document artifact directory is unsafe")
        artifact_dir = self.retained_source_directory(relative.as_posix())
        if not artifact_dir.is_dir():
            raise ValueError("stored document artifact directory is unavailable")
        reconstruction_payload = _safe_file_payload_and_signature(
            artifact_dir / "reconstruction.json",
            description="Marker reconstruction",
            maximum_bytes=4 * 1024 * 1024,
        )[0]
        reconstruction = DocumentReconstructionRecord.model_validate_json(
            reconstruction_payload
        )
        ir_payload = _safe_file_payload_and_signature(
            artifact_dir / "document-ir.json",
            description="Marker DocumentIR",
            maximum_bytes=128 * 1024 * 1024,
        )[0]
        document_ir = DocumentIR.model_validate_json(ir_payload)
        if (
            reconstruction.reconstruction_id != stored.reconstruction_id
            or reconstruction.raw_file_hash.digest != stored.raw_digest
            or document_ir.raw_file_hash.digest != stored.raw_digest
            or document_ir.document_id != document_id
            or reconstruction.document_id != document_id
            or not reconstruction.publication_eligible
            or reconstruction.document_ir_hash is None
        ):
            raise ValueError("Marker reconstruction differs from its active document")
        verify_content(ir_payload, reconstruction.document_ir_hash)
        requested_element = next(
            (item for item in document_ir.elements if item.element_id == figure_element_id),
            None,
        )
        if requested_element is None or requested_element.element_type not in {
            ElementType.figure,
            ElementType.caption,
        }:
            return None
        manifest_path = artifact_dir / "marker-figure-manifest.json"
        if not manifest_path.exists() and not manifest_path.is_symlink():
            if (
                requested_element.element_type == ElementType.figure
                and requested_element.text is not None
                and "Source image: sha256:" in requested_element.text
            ):
                raise ValueError("Marker figure manifest is missing")
            return None
        manifest_payload = _safe_file_payload_and_signature(
            manifest_path,
            description="Marker figure manifest",
            maximum_bytes=10 * 1024 * 1024,
        )[0]
        manifest = MarkerFigureManifest.model_validate_json(manifest_payload)
        if requested_element.element_type == ElementType.caption:
            matching_figure_ids = [
                candidate_id
                for candidate_id, candidate in manifest.figures.items()
                if candidate.caption_element_id == requested_element.element_id
            ]
            if len(matching_figure_ids) > 1:
                raise ValueError("Marker caption refers to multiple figures")
            if not matching_figure_ids:
                return None
            figure_element_id = matching_figure_ids[0]
        entry = manifest.figures.get(figure_element_id)
        figure = next(
            (item for item in document_ir.elements if item.element_id == figure_element_id),
            None,
        )
        if entry is None:
            if (
                figure is not None
                and figure.text is not None
                and "Source image: sha256:" in figure.text
            ):
                raise ValueError("Marker figure is absent from its manifest")
            return None
        if (
            figure is None
            or figure.element_type != ElementType.figure
            or figure.page_index != entry.page_index
            or figure.bounding_box != entry.bbox
            or figure.text is None
            or f"Source image: {entry.image_sha256}" not in figure.text
        ):
            raise ValueError("Marker figure differs from its authenticated DocumentIR")
        snapshot = self.active_snapshot()
        if snapshot is None or snapshot.generation.generation_id != generation_id:
            raise ValueError("active figure corpus changed during resolution")
        matching_leaves = [
            leaf
            for leaf in snapshot.leaves
            if leaf.document_id == document_id
            and figure_element_id in leaf.element_ids
            and leaf.modality == ElementType.figure.value
        ]
        if len(matching_leaves) != 1 or matching_leaves[0].text != figure.text:
            raise ValueError("Marker figure text is not bound to an active source leaf")
        caption_text: str | None = None
        if entry.caption_element_id is not None:
            caption = next(
                (
                    item
                    for item in document_ir.elements
                    if item.element_id == entry.caption_element_id
                ),
                None,
            )
            if (
                caption is None
                or caption.element_type != ElementType.caption
                or caption.page_index != figure.page_index
                or not any(
                    edge.from_element_id == caption.element_id
                    and edge.to_element_id == figure.element_id
                    and edge.relation == "caption_of"
                    for edge in document_ir.reading_order
                )
            ):
                raise ValueError("Marker caption is not bound to the requested figure")
            caption_text = caption.text
        extension = "jpg" if entry.content_type == "image/jpeg" else "png"
        return {
            "document_raw_digest": stored.raw_digest,
            "figure_element_id": figure_element_id,
            "caption_element_id": entry.caption_element_id,
            "image_sha256": entry.image_sha256,
            "asset_id": entry.artifact_name,
            "image_path": artifact_dir / f"{entry.artifact_name}.{extension}",
            "caption_text": caption_text,
            "content_type": entry.content_type,
        }

    def _generation_metadata(
        self,
        generation_id: str,
        snapshot_digest: str,
    ) -> ActiveCorpusMetadata:
        path = self._snapshot_path(generation_id)
        if path.is_symlink() or not path.is_file():
            raise ValueError("corpus generation is unsafe")
        with path.open("rb") as source:
            source.seek(max(0, path.stat().st_size - 2_048))
            suffix = source.read()
        if b'"schema_version":"super-rag-library-corpus-append.v1"' not in suffix:
            return self._read_legacy_active_metadata(
                path,
                generation_id=generation_id,
                expected_snapshot_digest=snapshot_digest,
            )
        append = CorpusAppendSnapshot.model_validate_json(
            _safe_file_payload_and_signature(
                path,
                description="corpus append generation",
                maximum_bytes=64 * 1_024 * 1_024,
            )[0]
        )
        if append.generation.generation_id != generation_id:
            raise ValueError("corpus append names another generation")
        if append.storage_digest != snapshot_digest:
            raise ValueError("corpus append digest differs from its predecessor binding")
        predecessor = self._generation_metadata(
            append.predecessor_generation_id,
            append.predecessor_snapshot_digest,
        )
        counts = dict(predecessor.source_leaf_counts)
        counts[append.added_document.document_id] = len(append.added_leaves)
        return ActiveCorpusMetadata(
            schema_version="super-rag-library-corpus.v6",
            generation=append.generation,
            snapshot_digest=append.storage_digest,
            created_at=append.created_at,
            documents=append.documents,
            paragraph_artifacts=append.paragraph_artifacts,
            source_leaf_counts=tuple(sorted(counts.items())),
        )

    def _read_legacy_active_metadata(
        self,
        path: Path,
        *,
        generation_id: str,
        expected_snapshot_digest: str,
    ) -> ActiveCorpusMetadata:
        snapshot_hash = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1_024 * 1_024), b""):
                snapshot_hash.update(chunk)
        if f"sha256:{snapshot_hash.hexdigest()}" != expected_snapshot_digest:
            raise ValueError("active corpus pointer does not authenticate its snapshot")

        with path.open("rb") as source:
            stream = CanonicalJsonStream(source)
            stream.expect(b'{"created_at":')
            created_at = self._canonical_stream_value(stream, maximum=1_000)
            if not isinstance(created_at, str):
                raise ValueError("legacy corpus creation time is malformed")
            stream.expect(b',"documents":')
            documents_raw = stream.value(maximum=10_000_000)
            documents_value = json.loads(documents_raw)
            if not isinstance(documents_value, list):
                raise ValueError("legacy corpus documents are malformed")
            documents = tuple(StoredDocument.model_validate(item) for item in documents_value)
            if documents_raw != canonical_json_bytes(
                [item.model_dump(mode="json") for item in documents]
            ).rstrip(b"\n"):
                raise ValueError("legacy corpus documents are not canonical")
            validate_document_lineage(documents)
            stream.expect(b',"generation":')
            generation_raw = stream.value(maximum=10_000)
            generation = GenerationRef.model_validate_json(generation_raw)
            if generation_raw != canonical_json_bytes(generation).rstrip(b"\n"):
                raise ValueError("legacy corpus generation is not canonical")
            if generation.generation_id != generation_id:
                raise ValueError("legacy corpus snapshot names another generation")
            stream.expect(b',"leaves":[')

            root_hash = hashlib.sha256()
            root_hash.update(b'{"documents":')
            root_hash.update(
                canonical_json_bytes(
                    [
                        _document_digest_payload(
                            document,
                            schema_version="super-rag-library-corpus.v5",
                        )
                        for document in documents
                    ]
                ).rstrip(b"\n")
            )
            root_hash.update(b',"leaves":[')
            first_leaf = True
            leaf_count = 0
            source_leaf_counts: Counter[str] = Counter()
            while stream.peek() != b"]":
                if not first_leaf:
                    stream.expect(b",")
                    root_hash.update(b",")
                raw = stream.value(maximum=8_000_000)
                leaf = IndexedLeaf.model_validate_json(raw)
                if raw != canonical_json_bytes(leaf).rstrip(b"\n"):
                    raise ValueError("legacy corpus leaf is not canonical")
                if leaf.generation_id != generation_id:
                    raise ValueError("legacy corpus leaf belongs to another generation")
                root_hash.update(
                    canonical_json_bytes(
                        leaf.model_dump(mode="json", exclude={"generation_id"})
                    ).rstrip(b"\n")
                )
                first_leaf = False
                leaf_count += 1
                source_leaf_counts[leaf.document_id] += 1
            stream.expect(b"]")
            if leaf_count == 0:
                raise ValueError("legacy corpus has no leaves")
            stream.expect(b',"paragraph_artifacts":')
            references_raw = stream.value(maximum=10_000_000)
            references_value = json.loads(references_raw)
            if not isinstance(references_value, list):
                raise ValueError("legacy corpus paragraph artifacts are malformed")
            references = tuple(
                ParagraphArtifactRef.model_validate(item) for item in references_value
            )
            if references_raw != canonical_json_bytes(
                [item.model_dump(mode="json") for item in references]
            ).rstrip(b"\n"):
                raise ValueError("legacy corpus paragraph artifacts are not canonical")
            if sorted(item.document_id for item in references) != sorted(
                item.document_id for item in documents
            ):
                raise ValueError("legacy corpus paragraph artifacts do not close over documents")
            stream.expect(b',"schema_version":')
            schema_version = self._canonical_stream_value(stream, maximum=1_000)
            if schema_version != "super-rag-library-corpus.v5":
                raise ValueError("incremental append requires a v5 or v6 active corpus")
            stream.expect(b"}\n")
            if stream.peek():
                raise ValueError("legacy corpus snapshot has trailing data")

        root_hash.update(b'],"paragraph_artifacts":')
        root_hash.update(
            canonical_json_bytes(
                [
                    {
                        "document_id": item.document_id,
                        "document_ir_digest": item.document_ir_digest,
                        "structure_id": item.structure_id,
                        "structure_digest": item.structure_digest,
                        "profile_id": item.profile_id,
                        "profile_digest": item.profile_digest,
                        "declared_language": item.declared_language,
                    }
                    for item in references
                ]
            ).rstrip(b"\n")
        )
        root_hash.update(b"}\n")
        corpus_root_digest = f"sha256:{root_hash.hexdigest()}"
        if generation.corpus_root_digest != corpus_root_digest:
            raise ValueError("legacy corpus snapshot root digest is invalid")
        if generation_id != (
            f"corpus-generation:{corpus_root_digest.removeprefix('sha256:')[:48]}"
        ):
            raise ValueError("legacy corpus generation identity is invalid")
        manifest_payload = {
            "generation_id": generation_id,
            "corpus_root_digest": corpus_root_digest,
            "activation_sequence": generation.activation_sequence,
            "document_digests": [document.raw_digest for document in documents],
            "paragraph_artifacts": [item.model_dump(mode="json") for item in references],
        }
        if generation.manifest_digest != canonical_digest(manifest_payload):
            raise ValueError("legacy corpus generation manifest digest is invalid")
        if sorted(source_leaf_counts) != sorted(item.document_id for item in documents):
            raise ValueError("legacy corpus leaves do not close over documents")
        return ActiveCorpusMetadata(
            schema_version=schema_version,
            generation=generation,
            snapshot_digest=expected_snapshot_digest,
            created_at=created_at,
            documents=documents,
            paragraph_artifacts=references,
            source_leaf_counts=tuple(sorted(source_leaf_counts.items())),
        )

    def _metadata_from_snapshot(self, snapshot: CorpusSnapshot) -> ActiveCorpusMetadata:
        counts = Counter(leaf.document_id for leaf in snapshot.leaves)
        return ActiveCorpusMetadata(
            schema_version=snapshot.schema_version,
            generation=snapshot.generation,
            snapshot_digest=_snapshot_digest(snapshot),
            created_at=snapshot.created_at,
            documents=snapshot.documents,
            paragraph_artifacts=snapshot.paragraph_artifacts,
            source_leaf_counts=tuple(sorted(counts.items())),
        )

    def _runtime_corpus_catalogue_path(self, active_pointer_digest: str) -> Path:
        return self.runtime_corpus_catalogues / (
            active_pointer_digest.removeprefix("sha256:") + ".json"
        )

    def _read_runtime_corpus_catalogue(
        self,
        active_pointer_digest: str,
    ) -> _RuntimeCorpusCatalogue | None:
        path = self._runtime_corpus_catalogue_path(active_pointer_digest)
        if not path.exists():
            return None
        try:
            payload, _signature = _safe_file_payload_and_signature(
                path,
                description="runtime corpus catalogue",
                maximum_bytes=32 * 1_024 * 1_024,
            )
            catalogue = _RuntimeCorpusCatalogue.model_validate_json(payload)
        except (OSError, ValueError):
            return None
        if catalogue.active_pointer_digest != active_pointer_digest:
            return None
        snapshot_path = self._snapshot_path(catalogue.generation.generation_id)
        if snapshot_path.is_symlink() or not snapshot_path.is_file():
            return None
        if _file_identity_signature(snapshot_path.stat(follow_symlinks=False)) != (
            catalogue.snapshot_file_signature
        ):
            return None
        return catalogue

    @staticmethod
    def _metadata_from_runtime_catalogue(
        catalogue: _RuntimeCorpusCatalogue,
    ) -> ActiveCorpusMetadata:
        return ActiveCorpusMetadata(
            schema_version=catalogue.corpus_schema_version,
            generation=catalogue.generation,
            snapshot_digest=catalogue.snapshot_digest,
            created_at=catalogue.created_at,
            documents=catalogue.documents,
            paragraph_artifacts=catalogue.paragraph_artifacts,
            source_leaf_counts=tuple(sorted(catalogue.source_leaf_counts.items())),
        )

    def _write_runtime_corpus_catalogue(
        self,
        metadata: ActiveCorpusMetadata,
        *,
        active_pointer_digest: str,
    ) -> None:
        payload = {
            "schema_version": "super-rag-runtime-corpus-catalogue.v1",
            "active_pointer_digest": active_pointer_digest,
            "corpus_schema_version": metadata.schema_version,
            "generation": metadata.generation.model_dump(mode="json"),
            "snapshot_digest": metadata.snapshot_digest,
            "snapshot_file_signature": _file_identity_signature(
                self._snapshot_path(metadata.generation.generation_id).stat(follow_symlinks=False)
            ),
            "created_at": metadata.created_at,
            "documents": [item.model_dump(mode="json") for item in metadata.documents],
            "paragraph_artifacts": [
                item.model_dump(mode="json") for item in metadata.paragraph_artifacts
            ],
            "source_leaf_counts": dict(metadata.source_leaf_counts),
        }
        catalogue = _RuntimeCorpusCatalogue.model_validate(
            {**payload, "catalogue_digest": canonical_digest(payload)}
        )
        _atomic_write(
            self._runtime_corpus_catalogue_path(active_pointer_digest),
            canonical_json_bytes(catalogue),
        )

    @staticmethod
    def _canonical_stream_value(stream: CanonicalJsonStream, *, maximum: int) -> object:
        raw = stream.value(maximum=maximum)
        value = json.loads(raw)
        if raw != canonical_json_bytes(value).rstrip(b"\n"):
            raise ValueError("legacy corpus value is not canonical")
        return value

    def load_snapshot(self, generation_id: str) -> CorpusSnapshot:
        """Load an immutable corpus generation and verify its embedded identities."""

        path = self._snapshot_path(generation_id)
        if path.is_symlink() or not path.is_file():
            raise ValueError("corpus generation is unsafe")
        with path.open("rb") as source:
            source.seek(max(0, path.stat().st_size - 2_048))
            suffix = source.read()
        if b'"schema_version":"super-rag-library-corpus-append.v1"' in suffix:
            return self._load_append_snapshot(generation_id)
        snapshot = CorpusSnapshot.model_validate_json(path.read_bytes())
        generation = snapshot.generation
        if generation.generation_id != generation_id:
            raise ValueError("corpus snapshot names another generation")
        leaf_seeds = (
            leaf.model_dump(mode="json", exclude={"generation_id"})
            for leaf in snapshot.leaves
        )
        corpus_root_digest = _corpus_root_digest(
            snapshot.documents,
            leaf_seeds,
            schema_version=snapshot.schema_version,
            paragraph_artifacts=snapshot.paragraph_artifacts,
        )
        if generation.corpus_root_digest != corpus_root_digest:
            raise ValueError("corpus snapshot root digest is invalid")
        expected_generation_id = (
            f"corpus-generation:{corpus_root_digest.removeprefix('sha256:')[:48]}"
        )
        if generation_id != expected_generation_id:
            raise ValueError("corpus generation identity is invalid")
        manifest_payload: dict[str, object] = {
            "generation_id": generation_id,
            "corpus_root_digest": corpus_root_digest,
            "activation_sequence": generation.activation_sequence,
            "document_digests": [document.raw_digest for document in snapshot.documents],
        }
        if snapshot.schema_version == "super-rag-library-corpus.v5":
            manifest_payload["paragraph_artifacts"] = [
                item.model_dump(mode="json") for item in snapshot.paragraph_artifacts
            ]
        expected_manifest_digest = canonical_digest(manifest_payload)
        if generation.manifest_digest != expected_manifest_digest:
            raise ValueError("corpus generation manifest digest is invalid")
        if snapshot.schema_version == "super-rag-library-corpus.v5":
            self._cache_paragraph_bundles(
                snapshot,
                self._verify_paragraph_artifacts(snapshot),
            )
        return snapshot

    def _load_append_snapshot(self, generation_id: str) -> CorpusSnapshot:
        chain_records: list[CorpusAppendSnapshot] = []
        cursor = generation_id
        while True:
            path = self._snapshot_path(cursor)
            if path.is_symlink() or not path.is_file():
                raise ValueError("corpus append predecessor is unsafe")
            with path.open("rb") as source:
                source.seek(max(0, path.stat().st_size - 2_048))
                suffix = source.read()
            if b'"schema_version":"super-rag-library-corpus-append.v1"' not in suffix:
                break
            payload, _signature = _safe_file_payload_and_signature(
                path,
                description="corpus append generation",
                maximum_bytes=64 * 1_024 * 1_024,
            )
            append = CorpusAppendSnapshot.model_validate_json(payload)
            if append.generation.generation_id != cursor:
                raise ValueError("corpus append names another generation")
            chain_records.append(append)
            cursor = append.predecessor_generation_id
        if not chain_records:
            raise ValueError("corpus append chain is empty")
        base = self.load_snapshot(cursor)
        current_generation = base.generation
        current_digest = _snapshot_digest(base)
        current_documents = base.documents
        current_references = base.paragraph_artifacts
        added_leaf_groups: list[tuple[IndexedLeaf, ...]] = []
        created_at = base.created_at
        for append in reversed(chain_records):
            if (
                append.predecessor_generation_id != current_generation.generation_id
                or append.predecessor_snapshot_digest != current_digest
                or append.predecessor_corpus_root_digest != current_generation.corpus_root_digest
            ):
                raise ValueError("corpus append predecessor binding is invalid")
            expected_documents = tuple(
                sorted(
                    (*current_documents, append.added_document), key=lambda item: item.document_id
                )
            )
            if append.documents != expected_documents:
                raise ValueError("corpus append documents differ from its predecessor")
            expected_references = tuple(
                sorted(
                    (*current_references, append.added_paragraph_artifact),
                    key=lambda item: item.document_id,
                )
            )
            if append.paragraph_artifacts != expected_references:
                raise ValueError("corpus append paragraph artifacts differ from its predecessor")
            leaf_seeds = [
                item.model_dump(mode="json", exclude={"generation_id"})
                for item in append.added_leaves
            ]
            root_digest = _corpus_append_root_digest(
                predecessor_corpus_root_digest=current_generation.corpus_root_digest,
                added_document=append.added_document,
                added_leaf_seeds=leaf_seeds,
                added_paragraph_artifact=append.added_paragraph_artifact,
            )
            if append.generation.corpus_root_digest != root_digest:
                raise ValueError("corpus append root digest is invalid")
            expected_generation_id = f"corpus-generation:{root_digest.removeprefix('sha256:')[:48]}"
            if append.generation.generation_id != expected_generation_id:
                raise ValueError("corpus append generation identity is invalid")
            if append.generation.manifest_digest != _corpus_append_manifest_digest(
                generation_id=expected_generation_id,
                corpus_root_digest=root_digest,
                activation_sequence=append.generation.activation_sequence,
                predecessor_generation_id=append.predecessor_generation_id,
                predecessor_snapshot_digest=append.predecessor_snapshot_digest,
                documents=append.documents,
                paragraph_artifacts=append.paragraph_artifacts,
                added_document=append.added_document,
                added_leaf_seeds=leaf_seeds,
            ):
                raise ValueError("corpus append manifest digest is invalid")
            if append.generation.activation_sequence != current_generation.activation_sequence + 1:
                raise ValueError("corpus append activation sequence is invalid")
            current_generation = append.generation
            current_digest = append.storage_digest
            current_documents = append.documents
            current_references = append.paragraph_artifacts
            added_leaf_groups.append(append.added_leaves)
            created_at = append.created_at

        leaves = tuple(
            leaf.model_copy(update={"generation_id": current_generation.generation_id})
            for leaf in chain(base.leaves, *added_leaf_groups)
        )
        return CorpusSnapshot(
            schema_version="super-rag-library-corpus.v6",
            generation=current_generation,
            created_at=created_at,
            documents=current_documents,
            leaves=leaves,
            paragraph_artifacts=current_references,
            storage_digest=current_digest,
        )

    def activate_snapshot(
        self,
        generation_id: str,
        *,
        expected_active_generation_id: str | None,
    ) -> CorpusSnapshot:
        """Atomically activate a fully verified immutable generation."""

        current = self.active_snapshot()
        current_id = current.generation.generation_id if current else None
        if current_id != expected_active_generation_id:
            raise ValueError(
                "expected active generation "
                f"{expected_active_generation_id!r}, found {current_id!r}"
            )
        target = self.load_snapshot(generation_id)
        citation_manifest = self.ensure_citation_projection(target)
        self._write_active_pointer(target, citation_manifest=citation_manifest)
        return target

    def write_snapshot_if_absent(self, snapshot: CorpusSnapshot) -> Path:
        """Write an immutable snapshot, accepting an identical prior write."""

        path = self._snapshot_path(snapshot.generation.generation_id)
        payload = canonical_json_bytes(snapshot)
        if path.exists():
            if path.is_symlink() or path.read_bytes() != payload:
                raise RuntimeError("corpus generation identity already has different bytes")
            return path
        _write_new(path, payload)
        return path

    def write_append_if_absent(self, append: CorpusAppendSnapshot) -> Path:
        """Write one immutable, bounded append record without a logical snapshot dump."""

        path = self._snapshot_path(append.generation.generation_id)
        payload = canonical_json_bytes(append)
        if path.exists():
            if path.is_symlink() or path.read_bytes() != payload:
                raise RuntimeError("corpus generation identity already has different bytes")
            return path
        _write_new(path, payload)
        return path

    def citation_projection_manifest_path(self, generation_id: str) -> Path:
        """Return the confined immutable citation manifest path for one generation."""

        return self.citation_projection_manifests / f"{_safe_name(generation_id)}.json"

    def corpus_generation_chain(self, generation_id: str) -> tuple[Path, ...]:
        """Return the active append chain through its immutable base generation."""

        paths: list[Path] = []
        cursor = generation_id
        seen: set[str] = set()
        while cursor not in seen:
            seen.add(cursor)
            path = self._snapshot_path(cursor)
            paths.append(path)
            if path.is_symlink() or not path.is_file():
                raise ValueError("corpus generation chain is unsafe")
            with path.open("rb") as source:
                source.seek(max(0, path.stat().st_size - 2_048))
                suffix = source.read()
            if b'"schema_version":"super-rag-library-corpus-append.v1"' not in suffix:
                return tuple(paths)
            append = CorpusAppendSnapshot.model_validate_json(
                _safe_file_payload_and_signature(
                    path,
                    description="corpus append generation",
                    maximum_bytes=64 * 1_024 * 1_024,
                )[0]
            )
            cursor = append.predecessor_generation_id
        raise ValueError("corpus generation chain contains a cycle")

    def citation_projection_chain(
        self,
        generation_id: str,
    ) -> tuple[tuple[Path, CitationProjectionManifest], ...]:
        """Return every immutable citation dependency for an active append chain."""

        records: list[tuple[Path, CitationProjectionManifest]] = []
        cursor = generation_id
        seen: set[str] = set()
        while cursor not in seen:
            seen.add(cursor)
            path = self.citation_projection_manifest_path(cursor)
            manifest = CitationProjectionManifest.model_validate_json(
                _safe_file_payload_and_signature(
                    path,
                    description="citation projection manifest",
                    maximum_bytes=64 * 1_024,
                )[0]
            )
            records.append((path, manifest))
            if manifest.predecessor_generation_id is None:
                return tuple(records)
            cursor = manifest.predecessor_generation_id
        raise ValueError("citation projection chain contains a cycle")

    def clear_citation_projection_cache(self) -> None:
        """Clear only the bounded in-process citation projection cache."""

        with self._citation_projection_lock:
            self._citation_projection_cache.clear()
            self._bound_append = None

    def ensure_citation_projection(
        self,
        snapshot: CorpusSnapshot,
    ) -> CitationProjectionManifest:
        """Build or adopt the immutable projection for an authenticated snapshot."""

        generation_id = snapshot.generation.generation_id
        authenticated = self.load_snapshot(generation_id)
        if authenticated != snapshot:
            raise ValueError("citation projection snapshot differs from stored generation")
        with self._citation_projection_lock:
            manifest_path = self.citation_projection_manifest_path(generation_id)
            if manifest_path.is_symlink():
                raise ValueError("unsafe citation projection manifest")
            if manifest_path.exists():
                manifest, _projection = self._load_citation_projection_locked(
                    generation_id,
                    expected_snapshot=authenticated,
                    expected_manifest_digest=None,
                    require_semantic_exactness=True,
                )
                return manifest
            projection = build_citation_projection(
                authenticated,
                self._load_paragraph_bundles_from_verified_snapshot(authenticated),
                snapshot_digest=_snapshot_digest(authenticated),
            )
            projection_payload = canonical_json_bytes(projection)
            projection_digest = canonical_digest(json.loads(projection_payload))
            projection_relative_path = (
                Path("filestore")
                / "derived"
                / "citations"
                / "indexes"
                / f"{projection_digest.removeprefix('sha256:')}.json"
            )
            projection_path = self.root / projection_relative_path
            projection_signature = _atomic_write_new_or_verify_identity(
                projection_path,
                projection_payload,
                description="citation projection",
            )
            manifest = CitationProjectionManifest(
                generation_id=generation_id,
                corpus_root_digest=authenticated.generation.corpus_root_digest,
                corpus_manifest_digest=authenticated.generation.manifest_digest,
                snapshot_digest=_snapshot_digest(authenticated),
                projection_digest=projection_digest,
                projection_size_bytes=len(projection_payload),
                projection_relative_path=projection_relative_path.as_posix(),
            )
            manifest_payload = canonical_json_bytes(manifest)
            _atomic_write_new_or_verify_identity(
                manifest_path,
                manifest_payload,
                description="citation projection manifest",
            )
            self._cache_citation_projection(
                generation_id,
                manifest_payload,
                projection_signature,
                projection,
            )
            return manifest

    def ensure_citation_projection_append(
        self,
        append: CorpusAppendSnapshot,
        *,
        added_bundle: ParagraphRepresentationBundle,
    ) -> CitationProjectionManifest:
        """Publish only citation entries introduced by one corpus append."""

        predecessor_path = self.citation_projection_manifest_path(append.predecessor_generation_id)
        predecessor_payload, _signature = _safe_file_payload_and_signature(
            predecessor_path,
            description="predecessor citation projection manifest",
            maximum_bytes=64 * 1_024,
        )
        predecessor = CitationProjectionManifest.model_validate_json(predecessor_payload)
        active_pointer = self._active_pointer_for_projection()
        if (
            active_pointer is None
            or active_pointer.get("generation_id") != append.predecessor_generation_id
            or active_pointer.get("snapshot_digest") != append.predecessor_snapshot_digest
            or active_pointer.get("citation_projection_manifest_digest") != predecessor.digest
        ):
            raise ValueError("citation append predecessor is not the active projection")
        documents = tuple(
            sorted(
                (
                    CitationProjectionDocument(
                        document_id=item.document_id,
                        document_name=item.original_name,
                    )
                    for item in append.documents
                ),
                key=lambda item: item.document_id,
            )
        )
        added_document = next(
            item for item in documents if item.document_id == append.added_document.document_id
        )
        projection_append = build_citation_projection_append(
            generation_id=append.generation.generation_id,
            corpus_root_digest=append.generation.corpus_root_digest,
            corpus_manifest_digest=append.generation.manifest_digest,
            snapshot_digest=append.storage_digest,
            predecessor_generation_id=append.predecessor_generation_id,
            predecessor_manifest_digest=predecessor.digest,
            documents=documents,
            paragraph_structure_digests=tuple(
                sorted(item.structure_digest for item in append.paragraph_artifacts)
            ),
            paragraph_bundle_digests=tuple(
                sorted(item.bundle_digest for item in append.paragraph_artifacts)
            ),
            paragraph_profile_digests=tuple(
                sorted({item.profile_digest for item in append.paragraph_artifacts})
            ),
            added_document=added_document,
            added_leaves=append.added_leaves,
            added_bundle=added_bundle,
        )
        projection_payload = canonical_json_bytes(projection_append)
        projection_digest = canonical_digest(json.loads(projection_payload))
        projection_relative_path = (
            Path("filestore")
            / "derived"
            / "citations"
            / "indexes"
            / f"{projection_digest.removeprefix('sha256:')}.json"
        )
        projection_path = self.root / projection_relative_path
        _atomic_write_new_or_verify_identity(
            projection_path,
            projection_payload,
            description="citation projection append",
        )
        manifest = CitationProjectionManifest(
            schema_version="super-rag-citation-projection-manifest.v2",
            generation_id=append.generation.generation_id,
            corpus_root_digest=append.generation.corpus_root_digest,
            corpus_manifest_digest=append.generation.manifest_digest,
            snapshot_digest=append.storage_digest,
            projection_digest=projection_digest,
            projection_size_bytes=len(projection_payload),
            projection_relative_path=projection_relative_path.as_posix(),
            predecessor_generation_id=append.predecessor_generation_id,
            predecessor_manifest_digest=predecessor.digest,
        )
        _atomic_write_new_or_verify_identity(
            self.citation_projection_manifest_path(append.generation.generation_id),
            canonical_json_bytes(manifest),
            description="citation projection append manifest",
        )
        return manifest

    def load_citation_projection(self, generation_id: str) -> CitationProjection:
        """Load a directly addressable authenticated projection, rebuilding only if absent."""

        self.initialize()
        manifest_path = self.citation_projection_manifest_path(generation_id)
        if manifest_path.is_symlink():
            raise ValueError("unsafe citation projection manifest")
        active_pointer = self._active_pointer_for_projection()
        active = active_pointer is not None and active_pointer.get("generation_id") == generation_id
        expected_manifest_digest = None
        if active:
            assert active_pointer is not None
            expected_manifest_digest = active_pointer.get("citation_projection_manifest_digest")
        if expected_manifest_digest is not None and not isinstance(expected_manifest_digest, str):
            raise ValueError("active corpus pointer has an invalid citation projection identity")

        if not manifest_path.exists():
            snapshot = self.load_snapshot(generation_id)
            manifest = self.ensure_citation_projection(snapshot)
            if expected_manifest_digest is not None and expected_manifest_digest != manifest.digest:
                raise ValueError("citation projection manifest digest is invalid")
            if active:
                self._write_active_pointer(snapshot, citation_manifest=manifest)
                assert active_pointer is not None
                active_pointer = {
                    **active_pointer,
                    "citation_projection_manifest_digest": manifest.digest,
                }
            expected_manifest_digest = manifest.digest
            # The projection was just constructed from this authenticated snapshot.
            # Rebuilding the same O(N) value again would not add an independent trust
            # check; the newly anchored manifest digest authenticates the read below.
            expected_snapshot: CorpusSnapshot | None = None
        else:
            expected_snapshot = None
        if expected_manifest_digest is None:
            expected_snapshot = self.load_snapshot(generation_id)
        with self._citation_projection_lock:
            manifest, projection = self._load_citation_projection_locked(
                generation_id,
                expected_snapshot=expected_snapshot,
                expected_manifest_digest=expected_manifest_digest,
                expected_active_snapshot_digest=(
                    str(active_pointer["snapshot_digest"]) if active_pointer and active else None
                ),
                require_semantic_exactness=expected_snapshot is not None,
            )
        if (
            active
            and active_pointer is not None
            and (active_pointer.get("citation_projection_manifest_digest") is None)
        ):
            assert expected_snapshot is not None
            self._write_active_pointer(expected_snapshot, citation_manifest=manifest)
        return projection

    def active_citation_projection(self) -> tuple[str, CitationProjection] | None:
        """Load the active generation's citation projection without corpus reconstruction."""

        pointer = self._active_pointer_for_projection()
        if pointer is None:
            return None
        generation_id = pointer.get("generation_id")
        if not isinstance(generation_id, str):
            raise ValueError("active corpus pointer is malformed")
        return generation_id, self.load_citation_projection(generation_id)

    def resolve_citation_entries(
        self,
        generation_id: str,
        evidence_ids: tuple[str, ...],
    ) -> tuple[ResolvedCitationEntry, ...]:
        """Resolve active v1 citations without materialising the corpus-wide projection."""

        requested = tuple(dict.fromkeys(evidence_ids))
        if not requested:
            return ()
        pointer = self._active_pointer_for_projection()
        if pointer is None or pointer.get("generation_id") != generation_id:
            return self.load_citation_projection(generation_id).resolve(requested)
        expected_manifest_digest = pointer.get("citation_projection_manifest_digest")
        if not isinstance(expected_manifest_digest, str):
            return self.load_citation_projection(generation_id).resolve(requested)
        manifest_payload, _manifest_signature = _safe_file_payload_and_signature(
            self.citation_projection_manifest_path(generation_id),
            description="citation projection manifest",
            maximum_bytes=64 * 1_024,
        )
        manifest = CitationProjectionManifest.model_validate_json(manifest_payload)
        if (
            manifest.schema_version != "super-rag-citation-projection-manifest.v1"
            or manifest.generation_id != generation_id
            or manifest.digest != expected_manifest_digest
            or manifest.snapshot_digest != pointer.get("snapshot_digest")
        ):
            return self.load_citation_projection(generation_id).resolve(requested)
        projection_path = self.root / manifest.projection_relative_path
        if (
            projection_path.resolve(strict=False).parent
            != self.citation_projection_indexes.resolve()
        ):
            raise ValueError("citation projection path escaped its contained directory")
        expected_size = manifest.projection_size_bytes
        if expected_size is None:
            return self.load_citation_projection(generation_id).resolve(requested)
        file_descriptor = _open_regular_file(
            projection_path,
            description="citation projection index",
        )
        try:
            before = os.fstat(file_descriptor)
            if before.st_size != expected_size:
                raise ValueError("citation projection index size differs from its manifest")
            with os.fdopen(file_descriptor, "rb", closefd=False) as source:
                resolved = resolve_citation_projection_stream(
                    source,
                    requested,
                    expected_digest=manifest.projection_digest,
                    expected_size=expected_size,
                )
            after = os.fstat(file_descriptor)
            if _file_identity_signature(before) != _file_identity_signature(after):
                raise ValueError("citation projection index changed while being read")
            return resolved
        finally:
            os.close(file_descriptor)

    def _load_citation_projection_locked(
        self,
        generation_id: str,
        *,
        expected_snapshot: CorpusSnapshot | None,
        expected_manifest_digest: str | None,
        expected_active_snapshot_digest: str | None = None,
        require_semantic_exactness: bool = False,
        as_predecessor: bool = False,
    ) -> tuple[CitationProjectionManifest, CitationProjection]:
        manifest_path = self.citation_projection_manifest_path(generation_id)
        manifest_payload, _manifest_signature = _safe_file_payload_and_signature(
            manifest_path,
            description="citation projection manifest",
            maximum_bytes=64 * 1_024,
        )
        manifest = CitationProjectionManifest.model_validate_json(manifest_payload)
        if manifest.generation_id != generation_id:
            raise ValueError("citation projection manifest names another generation")
        if (
            expected_active_snapshot_digest is not None
            and manifest.snapshot_digest != expected_active_snapshot_digest
        ):
            raise ValueError("citation projection snapshot identity differs from active corpus")
        if expected_manifest_digest is not None and manifest.digest != expected_manifest_digest:
            raise ValueError("citation projection manifest digest is invalid")
        if expected_snapshot is not None:
            if manifest.corpus_root_digest != expected_snapshot.generation.corpus_root_digest:
                raise ValueError("citation projection corpus root identity is invalid")
            if manifest.corpus_manifest_digest != expected_snapshot.generation.manifest_digest:
                raise ValueError("citation projection corpus manifest identity is invalid")
            if manifest.snapshot_digest != _snapshot_digest(expected_snapshot):
                raise ValueError("citation projection snapshot identity is invalid")
        projection_path = self.root / manifest.projection_relative_path
        projection_path_resolved = projection_path.resolve(strict=False)
        if projection_path_resolved.parent != self.citation_projection_indexes.resolve():
            raise ValueError("citation projection path escaped its contained directory")
        maximum_projection_bytes = manifest.projection_size_bytes or 256 * 1_024 * 1_024
        projection_signature = _safe_file_signature(
            projection_path,
            description="citation projection index",
            maximum_bytes=maximum_projection_bytes,
        )
        if (
            manifest.projection_size_bytes is not None
            and projection_signature[2] != manifest.projection_size_bytes
        ):
            raise ValueError("citation projection index size differs from its manifest")
        cached = self._citation_projection_cache.get(generation_id)
        if (
            cached is not None
            and cached[0] == manifest_payload
            and cached[1] == projection_signature
        ):
            self._citation_projection_cache.move_to_end(generation_id)
            projection = cached[2]
        else:
            projection_payload, projection_signature = _safe_file_payload_and_signature(
                projection_path,
                description="citation projection index",
                maximum_bytes=maximum_projection_bytes,
            )
            if canonical_digest(json.loads(projection_payload)) != manifest.projection_digest:
                raise ValueError("citation projection index digest is invalid")
            if manifest.schema_version == "super-rag-citation-projection-manifest.v2":
                projection_append = CitationProjectionAppend.model_validate_json(projection_payload)
                projection = self._materialize_citation_projection_append(
                    projection_append,
                    manifest=manifest,
                )
            else:
                projection = CitationProjection.model_validate_json(projection_payload)
                if projection.generation_id != generation_id:
                    raise ValueError("citation projection index names another generation")
                if (
                    projection.corpus_root_digest != manifest.corpus_root_digest
                    or projection.corpus_manifest_digest != manifest.corpus_manifest_digest
                    or projection.snapshot_digest != manifest.snapshot_digest
                ):
                    raise ValueError("citation projection index identity differs from its manifest")
            self._cache_citation_projection(
                generation_id,
                manifest_payload,
                projection_signature,
                projection,
            )
        if not as_predecessor and manifest.predecessor_generation_id is not None:
            # Parent records keep their original identities. Bind the combined
            # index once at the requested generation, never once per ancestor.
            if (not require_semantic_exactness and self._bound_append is not None
                    and self._bound_append[0] is projection):
                return manifest, self._bound_append[1]
            snapshot = expected_snapshot or self.load_snapshot(generation_id)
            current = build_citation_projection(
                snapshot,
                self._load_paragraph_bundles_from_verified_snapshot(snapshot),
                snapshot_digest=_snapshot_digest(snapshot),
            )
            projection.verify_append(snapshot, current)
            self._bound_append = (projection, current)
            return manifest, current
        if require_semantic_exactness:
            if expected_snapshot is None:
                raise ValueError("semantic projection validation requires a snapshot")
            expected_projection = build_citation_projection(
                expected_snapshot,
                self.load_paragraph_bundles(expected_snapshot),
                snapshot_digest=_snapshot_digest(expected_snapshot),
            )
            if projection != expected_projection:
                raise ValueError(
                    "citation projection is not semantically exact for its authenticated snapshot"
                )
        return manifest, projection

    def _materialize_citation_projection_append(
        self,
        append: CitationProjectionAppend,
        *,
        manifest: CitationProjectionManifest,
    ) -> CitationProjection:
        if (
            manifest.predecessor_generation_id is None
            or manifest.predecessor_manifest_digest is None
            or append.predecessor_generation_id != manifest.predecessor_generation_id
            or append.predecessor_manifest_digest != manifest.predecessor_manifest_digest
        ):
            raise ValueError("citation append predecessor binding is invalid")
        if (
            append.generation_id != manifest.generation_id
            or append.corpus_root_digest != manifest.corpus_root_digest
            or append.corpus_manifest_digest != manifest.corpus_manifest_digest
            or append.snapshot_digest != manifest.snapshot_digest
        ):
            raise ValueError("citation append identity differs from its manifest")
        _predecessor_manifest, predecessor = self._load_citation_projection_locked(
            append.predecessor_generation_id,
            expected_snapshot=None,
            expected_manifest_digest=append.predecessor_manifest_digest,
            as_predecessor=True,
        )
        document_by_id = {item.document_id: item for item in append.documents}
        if set(document_by_id) != {
            *(item.document_id for item in predecessor.documents),
            append.added_document.document_id,
        }:
            raise ValueError("citation append documents differ from its predecessor")
        document_indexes = {item.document_id: index for index, item in enumerate(append.documents)}
        entries: list[CitationProjectionEntry] = []
        for item in predecessor.expanded_entries():
            document = document_by_id.get(item.document_id)
            if document is None or document.document_name != item.document_name:
                raise ValueError("citation append changed a predecessor document")
            entries.append(
                CitationProjectionEntry(
                    evidence_id=item.evidence_id,
                    document_index=document_indexes[item.document_id],
                    page_index=item.page_index,
                    source_leaf_id=item.source_leaf_id,
                    content_digest=item.content_digest,
                    excerpt=item.excerpt,
                )
            )
        entries.extend(append.added_entries)
        combined = CitationProjection(
            generation_id=append.generation_id,
            corpus_root_digest=append.corpus_root_digest,
            corpus_manifest_digest=append.corpus_manifest_digest,
            snapshot_digest=append.snapshot_digest,
            paragraph_structure_digests=append.paragraph_structure_digests,
            paragraph_bundle_digests=append.paragraph_bundle_digests,
            paragraph_profile_digests=append.paragraph_profile_digests,
            documents=append.documents,
            entries=tuple(entries),
        )
        combined.record_append_origins(predecessor, append.added_document.document_id)
        return combined

    def _cache_citation_projection(
        self,
        generation_id: str,
        manifest_payload: bytes,
        projection_signature: tuple[int, int, int, int, int],
        projection: CitationProjection,
    ) -> None:
        self._citation_projection_cache[generation_id] = (
            manifest_payload,
            projection_signature,
            projection,
        )
        self._citation_projection_cache.move_to_end(generation_id)
        while len(self._citation_projection_cache) > self._citation_projection_cache_limit:
            self._citation_projection_cache.popitem(last=False)

    def _active_pointer_for_projection(self) -> dict[str, object] | None:
        if not self.active_corpus_path.exists():
            return None
        return _read_json(self.active_corpus_path)

    def _write_active_pointer(
        self,
        snapshot: CorpusSnapshot,
        *,
        citation_manifest: CitationProjectionManifest,
    ) -> None:
        if citation_manifest.generation_id != snapshot.generation.generation_id:
            raise ValueError("active citation projection belongs to another generation")
        if citation_manifest.snapshot_digest != _snapshot_digest(snapshot):
            raise ValueError("active citation projection names another snapshot")
        self._write_active_generation_pointer(
            generation=snapshot.generation,
            snapshot_digest=_snapshot_digest(snapshot),
            citation_manifest=citation_manifest,
            cached_snapshot=snapshot,
            runtime_metadata=self._metadata_from_snapshot(snapshot),
        )

    def _write_active_generation_pointer(
        self,
        *,
        generation: GenerationRef,
        snapshot_digest: str,
        citation_manifest: CitationProjectionManifest,
        cached_snapshot: CorpusSnapshot | None = None,
        runtime_metadata: ActiveCorpusMetadata | None = None,
    ) -> None:
        if citation_manifest.generation_id != generation.generation_id:
            raise ValueError("active citation projection belongs to another generation")
        if citation_manifest.snapshot_digest != snapshot_digest:
            raise ValueError("active citation projection names another snapshot")
        pointer_bytes = canonical_json_bytes(
            {
                "generation_id": generation.generation_id,
                "snapshot_digest": snapshot_digest,
                "citation_projection_manifest_digest": citation_manifest.digest,
            }
        )
        _atomic_write(
            self.active_corpus_path,
            pointer_bytes,
        )
        if runtime_metadata is not None:
            self._write_runtime_corpus_catalogue(
                runtime_metadata,
                active_pointer_digest=canonical_digest(json.loads(pointer_bytes)),
            )
        snapshot_stat = self._snapshot_path(generation.generation_id).stat()
        with self._active_snapshot_cache_lock:
            self._active_snapshot_cache_pointer = pointer_bytes
            self._active_snapshot_cache_signature = (
                snapshot_stat.st_mtime_ns,
                snapshot_stat.st_size,
            )
            self._active_snapshot_cache = cached_snapshot

    def deactivate_snapshot(
        self,
        *,
        expected_active_generation_id: str | None,
    ) -> None:
        """Remove only the active pointer while retaining every immutable generation."""

        current = self.active_snapshot()
        current_id = current.generation.generation_id if current else None
        if current_id != expected_active_generation_id:
            raise ValueError(
                "expected active generation "
                f"{expected_active_generation_id!r}, found {current_id!r}"
            )
        if current is None:
            return
        _atomic_remove(self.active_corpus_path)

    def remove_document(
        self,
        document_id: str,
        *,
        updated_at: str,
    ) -> CorpusSnapshot | None:
        """Withdraw one document by activating a filtered immutable successor."""

        prior = self.active_snapshot()
        if prior is None:
            raise KeyError(document_id)
        if prior.schema_version not in {
            "super-rag-library-corpus.v5",
            "super-rag-library-corpus.v6",
        }:
            raise ValueError("active corpus must be migrated before document removal")
        if document_id not in {document.document_id for document in prior.documents}:
            raise KeyError(document_id)

        documents = tuple(
            document for document in prior.documents if document.document_id != document_id
        )
        if not documents:
            self.deactivate_snapshot(
                expected_active_generation_id=prior.generation.generation_id,
            )
            return None

        retained_document_ids = {document.document_id for document in documents}
        leaf_seeds = [
            leaf.model_dump(mode="json", exclude={"generation_id"})
            for leaf in prior.leaves
            if leaf.document_id in retained_document_ids
        ]
        profile = ParagraphChunkingProfile()
        structures: list[tuple[LogicalParagraphStructure, str | None]] = []
        for reference in prior.paragraph_artifacts:
            if reference.document_id not in retained_document_ids:
                continue
            if reference.profile_digest != profile.digest:
                raise ValueError("active paragraph profile cannot be used for document removal")
            structures.append(
                (
                    LogicalParagraphStructure.model_validate_json(
                        (self.root / reference.structure_relative_path).read_bytes()
                    ),
                    reference.declared_language,
                )
            )
        structures.sort(key=lambda item: item[0].document_id)
        placeholder_refs = _placeholder_paragraph_references(structures, profile=profile)
        corpus_root_digest = _corpus_root_digest(
            documents,
            leaf_seeds,
            schema_version="super-rag-library-corpus.v5",
            paragraph_artifacts=placeholder_refs,
        )
        generation_id = f"corpus-generation:{corpus_root_digest.removeprefix('sha256:')[:48]}"
        if self._snapshot_path(generation_id).exists():
            existing = self.load_snapshot(generation_id)
            if existing.documents != documents:
                raise RuntimeError(
                    "existing corpus generation does not match the filtered document set"
                )
            return self.activate_snapshot(
                generation_id,
                expected_active_generation_id=prior.generation.generation_id,
            )
        leaves = tuple(
            IndexedLeaf.model_validate({**seed, "generation_id": generation_id})
            for seed in leaf_seeds
        )
        paragraph_references = self._write_paragraph_generation_artifacts(
            structures=structures,
            leaves=leaves,
            generation_id=generation_id,
            profile=profile,
        )
        sequence = prior.generation.activation_sequence + 1
        generation_seed: dict[str, object] = {
            "generation_id": generation_id,
            "corpus_root_digest": corpus_root_digest,
            "activation_sequence": sequence,
            "document_digests": [item.raw_digest for item in documents],
            "paragraph_artifacts": [item.model_dump(mode="json") for item in paragraph_references],
        }
        snapshot = CorpusSnapshot(
            schema_version="super-rag-library-corpus.v5",
            generation=GenerationRef(
                generation_id=generation_id,
                manifest_digest=canonical_digest(generation_seed),
                corpus_root_digest=corpus_root_digest,
                activation_sequence=sequence,
            ),
            created_at=updated_at,
            documents=documents,
            leaves=leaves,
            paragraph_artifacts=paragraph_references,
        )
        self.write_snapshot_if_absent(snapshot)
        return self.activate_snapshot(
            generation_id,
            expected_active_generation_id=prior.generation.generation_id,
        )

    def write_content_addressed_paragraph_artifact(
        self,
        *,
        kind: str,
        digest: str,
        payload: bytes,
    ) -> str:
        """Persist immutable paragraph bytes under their authenticated digest."""

        if kind not in {"structures", "bundles", "indexes"}:
            raise ValueError("unknown paragraph artifact kind")
        expected = canonical_digest(json.loads(payload))
        if expected != digest:
            raise ValueError("paragraph artifact digest differs from its bytes")
        relative = (
            Path("filestore")
            / "derived"
            / "paragraphs"
            / kind
            / f"{digest.removeprefix('sha256:')}.json"
        )
        path = self.root / relative
        if path.exists():
            if path.is_symlink() or path.read_bytes() != payload:
                raise RuntimeError("paragraph artifact identity already has different bytes")
        else:
            _write_new(path, payload)
        return relative.as_posix()

    def _paragraph_artifact_path(self, relative_path: str) -> Path:
        return self.root / relative_path

    def _verify_paragraph_artifacts(
        self,
        snapshot: CorpusSnapshot,
        *,
        document_ids: frozenset[str] | None = None,
    ) -> tuple[ParagraphRepresentationBundle, ...]:
        from super_rag.ingestion.paragraphs import LogicalParagraphStructure
        from super_rag.retrieval.paragraph_chunking import ParagraphRepresentationBundle

        with self._paragraph_bundle_cache_lock:
            authenticated = {
                reference.bundle_id: (reference, bundle)
                for reference, bundle in zip(
                    self._paragraph_bundle_cache_references,
                    self._paragraph_bundle_cache,
                    strict=True,
                )
            }
        bundles: list[ParagraphRepresentationBundle] = []
        for reference in snapshot.paragraph_artifacts:
            if document_ids is not None and reference.document_id not in document_ids:
                continue
            cached = authenticated.get(reference.bundle_id)
            if cached is not None and cached[0] == reference:
                bundles.append(cached[1])
                continue
            structure_path = self._paragraph_artifact_path(reference.structure_relative_path)
            bundle_path = self._paragraph_artifact_path(reference.bundle_relative_path)
            structure_payload = structure_path.read_bytes()
            bundle_payload = bundle_path.read_bytes()
            if _canonical_payload_digest(structure_payload) != reference.structure_digest:
                raise ValueError("logical paragraph structure artifact digest is invalid")
            if _canonical_payload_digest(bundle_payload) != reference.bundle_digest:
                raise ValueError("paragraph representation bundle artifact digest is invalid")
            structure = LogicalParagraphStructure.model_validate_json(structure_payload)
            bundle = ParagraphRepresentationBundle.model_validate_json(bundle_payload)
            if (
                structure.structure_id != reference.structure_id
                or structure.document_id != reference.document_id
                or structure.document_ir_digest != reference.document_ir_digest
            ):
                raise ValueError("logical paragraph structure reference is not closed")
            if (
                bundle.bundle_id != reference.bundle_id
                or bundle.generation_id != reference.source_generation_id
                or bundle.paragraph_structure_id != structure.structure_id
                or bundle.profile_id != reference.profile_id
                or bundle.profile_digest != reference.profile_digest
                or bundle.declared_language != reference.declared_language
            ):
                raise ValueError("paragraph representation bundle reference is not closed")
            bundles.append(bundle)
        return tuple(bundles)

    def load_paragraph_bundles(
        self,
        snapshot: CorpusSnapshot,
        *,
        document_ids: frozenset[str] | None = None,
    ) -> tuple[ParagraphRepresentationBundle, ...]:
        """Load verified bundles from an authenticated snapshot, optionally by document."""

        if snapshot.schema_version not in {
            "super-rag-library-corpus.v5",
            "super-rag-library-corpus.v6",
        }:
            return ()
        if document_ids is not None:
            return self._verify_paragraph_artifacts(snapshot, document_ids=document_ids)
        cached = self._cached_paragraph_bundles(snapshot)
        if cached is not None:
            return cached
        bundles = self._verify_paragraph_artifacts(snapshot)
        self._cache_paragraph_bundles(snapshot, bundles)
        return bundles

    def load_paragraph_structures(
        self,
        snapshot: CorpusSnapshot,
    ) -> tuple[LogicalParagraphStructure, ...]:
        """Load verified logical paragraph structures for one paragraph-aware snapshot."""

        if snapshot.schema_version not in {
            "super-rag-library-corpus.v5",
            "super-rag-library-corpus.v6",
        }:
            return ()
        self._verify_paragraph_artifacts(snapshot)
        return tuple(
            LogicalParagraphStructure.model_validate_json(
                (self.root / reference.structure_relative_path).read_bytes()
            )
            for reference in snapshot.paragraph_artifacts
        )

    def _load_paragraph_bundles_from_verified_snapshot(
        self,
        snapshot: CorpusSnapshot,
    ) -> tuple[ParagraphRepresentationBundle, ...]:
        """Load bundles after the caller has authenticated every paragraph artifact."""

        from super_rag.retrieval.paragraph_chunking import ParagraphRepresentationBundle

        cached = self._cached_paragraph_bundles(snapshot)
        if cached is not None:
            return cached
        bundles = tuple(
            ParagraphRepresentationBundle.model_validate_json(
                (self.root / reference.bundle_relative_path).read_bytes()
            )
            for reference in snapshot.paragraph_artifacts
        )
        self._cache_paragraph_bundles(snapshot, bundles)
        return bundles

    def _cached_paragraph_bundles(
        self,
        snapshot: CorpusSnapshot,
    ) -> tuple[ParagraphRepresentationBundle, ...] | None:
        with self._paragraph_bundle_cache_lock:
            if (
                self._paragraph_bundle_cache_generation_id != snapshot.generation.generation_id
                or self._paragraph_bundle_cache_references != snapshot.paragraph_artifacts
            ):
                return None
            return self._paragraph_bundle_cache

    def _cache_paragraph_bundles(
        self,
        snapshot: CorpusSnapshot,
        bundles: tuple[ParagraphRepresentationBundle, ...],
    ) -> None:
        if len(bundles) != len(snapshot.paragraph_artifacts):
            raise ValueError("paragraph bundle cache differs from the authenticated snapshot")
        with self._paragraph_bundle_cache_lock:
            self._paragraph_bundle_cache_generation_id = snapshot.generation.generation_id
            self._paragraph_bundle_cache_references = snapshot.paragraph_artifacts
            self._paragraph_bundle_cache = bundles

    def release_paragraph_bundle_cache(self, snapshot: CorpusSnapshot) -> None:
        """Release parsed bundles after a bounded authenticated runtime view is ready."""

        with self._paragraph_bundle_cache_lock:
            if (
                self._paragraph_bundle_cache_generation_id
                != snapshot.generation.generation_id
                or self._paragraph_bundle_cache_references != snapshot.paragraph_artifacts
            ):
                return
            self._paragraph_bundle_cache_generation_id = None
            self._paragraph_bundle_cache_references = ()
            self._paragraph_bundle_cache = ()

    def _write_paragraph_generation_artifacts(
        self,
        *,
        structures: list[tuple[LogicalParagraphStructure, str | None]],
        leaves: tuple[IndexedLeaf, ...],
        generation_id: str,
        profile: ParagraphChunkingProfile,
    ) -> tuple[ParagraphArtifactRef, ...]:
        paragraph_references: list[ParagraphArtifactRef] = []
        for structure, language in structures:
            document_leaves = tuple(
                leaf for leaf in leaves if leaf.document_id == structure.document_id
            )
            bundle = build_paragraph_representations(
                structure,
                generation_id=generation_id,
                access_scope_by_leaf_id={leaf.leaf_id: ("public",) for leaf in document_leaves},
                profile=profile,
                declared_language=language,
            )
            structure_payload = canonical_json_bytes(structure)
            bundle_payload = canonical_json_bytes(bundle)
            structure_digest = canonical_digest(json.loads(structure_payload))
            bundle_digest = canonical_digest(json.loads(bundle_payload))
            paragraph_references.append(
                ParagraphArtifactRef(
                    document_id=structure.document_id,
                    source_generation_id=generation_id,
                    document_ir_digest=structure.document_ir_digest,
                    structure_id=structure.structure_id,
                    structure_digest=structure_digest,
                    structure_relative_path=self.write_content_addressed_paragraph_artifact(
                        kind="structures",
                        digest=structure_digest,
                        payload=structure_payload,
                    ),
                    bundle_id=bundle.bundle_id,
                    bundle_digest=bundle_digest,
                    bundle_relative_path=self.write_content_addressed_paragraph_artifact(
                        kind="bundles",
                        digest=bundle_digest,
                        payload=bundle_payload,
                    ),
                    profile_id=profile.profile_id,
                    profile_digest=profile.digest,
                    declared_language=bundle.declared_language,
                )
            )
        return tuple(paragraph_references)

    def contains_raw_digest(self, raw_digest: str) -> bool:
        snapshot = self.active_generation_metadata()
        return bool(
            snapshot and any(document.raw_digest == raw_digest for document in snapshot.documents)
        )

    def publish_projected_generation(
        self,
        *,
        documents: tuple[StoredDocument, ...],
        leaf_seeds: tuple[dict[str, object], ...],
        paragraph_structures: tuple[tuple[LogicalParagraphStructure, str | None], ...],
        created_at: str,
    ) -> CorpusSnapshot:
        """Publish one already authenticated, isolated corpus projection efficiently."""

        self.initialize()
        if self.active_snapshot() is not None:
            raise ValueError("projected corpus publication requires an empty library")
        validate_document_lineage(documents)
        if {item.document_id for item in documents} != {
            item[0].document_id for item in paragraph_structures
        }:
            raise ValueError("projected paragraph structures do not close over documents")
        for seed in leaf_seeds:
            if not isinstance(seed.get("source_order"), int):
                raise ValueError("projected leaves require integer source order")
        ordered_seeds = tuple(
            sorted(
                leaf_seeds,
                key=lambda item: (
                    str(item["document_id"]),
                    item["source_order"],
                    str(item["leaf_id"]),
                ),
            )
        )
        if {str(item["document_id"]) for item in ordered_seeds} != {
            item.document_id for item in documents
        }:
            raise ValueError("projected leaves do not close over documents")
        profile = ParagraphChunkingProfile()
        structures = sorted(paragraph_structures, key=lambda item: item[0].document_id)
        placeholder_refs = _placeholder_paragraph_references(structures, profile=profile)
        corpus_root_digest = _corpus_root_digest(
            documents,
            list(ordered_seeds),
            schema_version="super-rag-library-corpus.v5",
            paragraph_artifacts=placeholder_refs,
        )
        generation_id = f"corpus-generation:{corpus_root_digest.removeprefix('sha256:')[:48]}"
        leaves = tuple(
            IndexedLeaf.model_validate({**seed, "generation_id": generation_id})
            for seed in ordered_seeds
        )
        paragraph_references = self._write_paragraph_generation_artifacts(
            structures=structures,
            leaves=leaves,
            generation_id=generation_id,
            profile=profile,
        )
        generation = GenerationRef(
            generation_id=generation_id,
            manifest_digest=canonical_digest(
                {
                    "generation_id": generation_id,
                    "corpus_root_digest": corpus_root_digest,
                    "activation_sequence": 1,
                    "document_digests": [item.raw_digest for item in documents],
                    "paragraph_artifacts": [
                        item.model_dump(mode="json") for item in paragraph_references
                    ],
                }
            ),
            corpus_root_digest=corpus_root_digest,
            activation_sequence=1,
        )
        snapshot = CorpusSnapshot(
            schema_version="super-rag-library-corpus.v5",
            generation=generation,
            created_at=created_at,
            documents=documents,
            leaves=leaves,
            paragraph_artifacts=paragraph_references,
        )
        self.write_snapshot_if_absent(snapshot)
        citation_manifest = self.ensure_citation_projection(snapshot)
        self._write_active_pointer(snapshot, citation_manifest=citation_manifest)
        return self.load_snapshot(generation_id)

    def publish_document(
        self,
        *,
        document_ir: DocumentIR,
        projection: MarkdownProjectionRecord,
        reconstruction: DocumentReconstructionRecord,
        artifact_payloads: Mapping[str, bytes],
        original_name: str,
        ingested_at: str,
        source_authority: SourceAuthority = SourceAuthority.secondary,
        authority_basis: SourceAuthorityBasis = SourceAuthorityBasis.local_unassessed,
        publication: SourcePublication | None = None,
        published_at: datetime | None = None,
        publication_time_basis: TemporalMetadataBasis | None = None,
        effective_from: datetime | None = None,
        effective_until: datetime | None = None,
        effective_time_basis: TemporalMetadataBasis | None = None,
        source_series_id: str | None = None,
        replaces_document_id: str | None = None,
        lineage_basis: DocumentLineageBasis | None = None,
        declared_language: str | None = None,
    ) -> CorpusSnapshot | CorpusAppendSnapshot:
        if not reconstruction.publication_eligible:
            raise ValueError("only publication-eligible reconstructions may enter the corpus")
        if reconstruction.document_id != document_ir.document_id:
            raise ValueError("reconstruction and DocumentIR identities differ")
        if reconstruction.raw_file_hash != document_ir.raw_file_hash:
            raise ValueError("reconstruction and DocumentIR raw identities differ")
        fallback = _validate_reconstruction_artifacts(
            document_ir=document_ir,
            projection=projection,
            reconstruction=reconstruction,
            artifact_payloads=artifact_payloads,
        )
        prior = self.active_generation_metadata()
        if prior is not None and any(
            item.raw_digest == document_ir.raw_file_hash.digest for item in prior.documents
        ):
            raise ValueError("raw document is already present in the active corpus")
        structure_review_pages = set(fallback.unresolved_page_indexes) if fallback is not None else set()
        if (fallback is not None and fallback.reason == "marker_unrepresented_list_structure"
                and fallback.marker_unrepresented_page_index is None):
            structure_review_pages.update(page.page_index for page in document_ir.pages)
        structured_elements = {ElementType.table, ElementType.table_cell, ElementType.figure, ElementType.formula}
        table_routing = derive_table_routing(document_ir)
        leaf_seeds = [
            _leaf_seed(
                document_ir,
                projection,
                element=element,
                order=order,
                routing_context=table_routing.element_contexts.get(element.element_id, ()),
            )
            for order, element in enumerate(document_ir.elements)
            if element.text and element.text.strip() and not element.requires_review
            and not (element.page_index in structure_review_pages and element.element_type in structured_elements)
        ]
        leaf_seeds.extend(
            _table_composite_leaf_seed(
                document_ir,
                projection,
                cell=cell,
                order=len(document_ir.elements) + index,
            )
            for index, cell in enumerate(table_routing.composite_cells)
            if cell.page_index not in structure_review_pages
        )
        if not leaf_seeds:
            raise ValueError("a reconstructed document needs at least one non-empty source leaf")
        raw_digest_component = document_ir.raw_file_hash.digest.removeprefix("sha256:")
        reconstruction_component = canonical_digest(
            {
                "raw_digest": document_ir.raw_file_hash.digest,
                "reconstruction_id": reconstruction.reconstruction_id,
            }
        ).removeprefix("sha256:")
        fallback_payload = artifact_payloads.get(PDF_ORIGINAL_FALLBACK_ARTIFACT)
        if fallback_payload is not None:
            # The generation already authenticates this path. Bind the receipt
            # here so that older corpus manifests need no new document field.
            reconstruction_component += f".{PDF_ORIGINAL_FALLBACK_ARTIFACT}-{hashlib.sha256(fallback_payload).hexdigest()}"
        artifact_relative = (
            Path("filestore") / "documents" / raw_digest_component / reconstruction_component
        )
        stored = StoredDocument(
            raw_digest=document_ir.raw_file_hash.digest,
            document_id=document_ir.document_id,
            document_version=document_ir.document_version,
            original_name=original_name,
            artifact_directory=artifact_relative.as_posix(),
            reconstruction_id=reconstruction.reconstruction_id,
            ingested_at=ingested_at,
            source_authority=source_authority,
            authority_basis=authority_basis,
            publication=publication,
            published_at=published_at,
            publication_time_basis=publication_time_basis,
            effective_from=effective_from,
            effective_until=effective_until,
            effective_time_basis=effective_time_basis,
            source_series_id=source_series_id,
            replaces_document_id=replaces_document_id,
            lineage_basis=lineage_basis,
        )
        documents = tuple(
            sorted(
                (*(prior.documents if prior else ()), stored),
                key=lambda item: item.document_id,
            )
        )
        validate_document_lineage(documents)
        artifact_final = self.root / artifact_relative
        artifact_parent = artifact_final.parent
        if artifact_parent.exists():
            if artifact_parent.is_symlink() or not artifact_parent.is_dir():
                raise RuntimeError("a document artifact parent path is unsafe")
        else:
            artifact_parent.mkdir(mode=0o700)
        staging = (
            self.scratch
            / f"artifacts-{document_ir.raw_file_hash.digest.removeprefix('sha256:')[:24]}"
        )
        if staging.exists():
            if staging.is_symlink():
                raise ValueError("artifact staging directory cannot be a symbolic link")
            shutil.rmtree(staging)
        staging.mkdir(mode=0o700)
        originals = {
            _artifact_filename(name, payload): payload
            for name, payload in artifact_payloads.items()
        }
        if len(originals) != len(artifact_payloads):
            raise ValueError("more than one document artifact has the same filename")
        stored_files = group_observations(originals)
        for filename, payload in sorted(stored_files.items()):
            _write_new(staging / filename, payload)
        profile = ParagraphChunkingProfile()
        current_element_bindings: dict[str, str] = {}
        for seed in leaf_seeds:
            element_ids = tuple(str(item) for item in cast(tuple[object, ...], seed["element_ids"]))
            if len(element_ids) == 1:
                element_id = element_ids[0]
                element = next(
                    item for item in document_ir.elements if item.element_id == element_id
                )
                if element.element_type not in {
                    ElementType.paragraph,
                    ElementType.recommendation,
                    ElementType.list_item,
                }:
                    continue
                if seed["text"] != element.text:
                    raise ValueError(
                        "logical paragraph source leaf text differs from its DocumentIR element"
                    )
                current_element_bindings[element_id] = str(seed["leaf_id"])
        current_structure = reconstruct_logical_paragraphs(
            document_ir,
            source_leaf_id_by_element_id=current_element_bindings,
        )
        retained_references: list[ParagraphArtifactRef] = []
        if prior is not None:
            for reference in prior.paragraph_artifacts:
                if reference.profile_digest != profile.digest:
                    raise ValueError(
                        "active paragraph profile cannot be extended by this publisher"
                    )
                retained_references.append(reference)
        current_placeholder, = _placeholder_paragraph_references(
            [(current_structure, declared_language)], profile=profile,
        )
        placeholder_refs = tuple(
            sorted(
                (*retained_references, current_placeholder),
                key=lambda item: item.document_id,
            )
        )
        if prior is None:
            corpus_root_digest = _corpus_root_digest(
                documents,
                leaf_seeds,
                schema_version="super-rag-library-corpus.v5",
                paragraph_artifacts=placeholder_refs,
            )
        else:
            corpus_root_digest = _corpus_append_root_digest(
                predecessor_corpus_root_digest=prior.generation.corpus_root_digest,
                added_document=stored,
                added_leaf_seeds=leaf_seeds,
                added_paragraph_artifact=current_placeholder,
            )
        sequence = prior.generation.activation_sequence + 1 if prior else 1
        generation_id = f"corpus-generation:{corpus_root_digest.removeprefix('sha256:')[:48]}"
        leaves = tuple(
            IndexedLeaf.model_validate({**seed, "generation_id": generation_id})
            for seed in leaf_seeds
        )
        current_leaves = tuple(
            leaf for leaf in leaves if leaf.document_id == current_structure.document_id
        )
        current_bundle = build_paragraph_representations(
            current_structure,
            generation_id=generation_id,
            access_scope_by_leaf_id={leaf.leaf_id: ("public",) for leaf in current_leaves},
            profile=profile,
            declared_language=current_placeholder.declared_language,
        )
        structure_payload = canonical_json_bytes(current_structure)
        bundle_payload = canonical_json_bytes(current_bundle)
        structure_digest = canonical_digest(json.loads(structure_payload))
        bundle_digest = canonical_digest(json.loads(bundle_payload))
        current_reference = ParagraphArtifactRef(
            document_id=current_structure.document_id,
            source_generation_id=generation_id,
            document_ir_digest=current_structure.document_ir_digest,
            structure_id=current_structure.structure_id,
            structure_digest=structure_digest,
            structure_relative_path=self.write_content_addressed_paragraph_artifact(
                kind="structures",
                digest=structure_digest,
                payload=structure_payload,
            ),
            bundle_id=current_bundle.bundle_id,
            bundle_digest=bundle_digest,
            bundle_relative_path=self.write_content_addressed_paragraph_artifact(
                kind="bundles",
                digest=bundle_digest,
                payload=bundle_payload,
            ),
            profile_id=profile.profile_id,
            profile_digest=profile.digest,
            declared_language=current_bundle.declared_language,
        )
        paragraph_references = tuple(
            sorted(
                (*retained_references, current_reference),
                key=lambda item: item.document_id,
            )
        )
        if prior is None:
            manifest_digest = canonical_digest(
                {
                    "generation_id": generation_id,
                    "corpus_root_digest": corpus_root_digest,
                    "activation_sequence": sequence,
                    "document_digests": [item.raw_digest for item in documents],
                    "paragraph_artifacts": [
                        item.model_dump(mode="json") for item in paragraph_references
                    ],
                }
            )
        else:
            manifest_digest = _corpus_append_manifest_digest(
                generation_id=generation_id,
                corpus_root_digest=corpus_root_digest,
                activation_sequence=sequence,
                predecessor_generation_id=prior.generation.generation_id,
                predecessor_snapshot_digest=prior.snapshot_digest,
                documents=documents,
                paragraph_artifacts=paragraph_references,
                added_document=stored,
                added_leaf_seeds=leaf_seeds,
            )
        generation = GenerationRef(
            generation_id=generation_id,
            manifest_digest=manifest_digest,
            corpus_root_digest=corpus_root_digest,
            activation_sequence=sequence,
        )
        snapshot: CorpusSnapshot | None = None
        append_payload: dict[str, object] | None = None
        if prior is None:
            snapshot = CorpusSnapshot(
                schema_version="super-rag-library-corpus.v5",
                generation=generation,
                created_at=ingested_at,
                documents=documents,
                leaves=leaves,
                paragraph_artifacts=paragraph_references,
            )
        else:
            append_payload = {
                "schema_version": "super-rag-library-corpus-append.v1",
                "generation": generation.model_dump(mode="json"),
                "created_at": ingested_at,
                "predecessor_generation_id": prior.generation.generation_id,
                "predecessor_snapshot_digest": prior.snapshot_digest,
                "predecessor_corpus_root_digest": prior.generation.corpus_root_digest,
                "documents": [item.model_dump(mode="json") for item in documents],
                "added_document": stored.model_dump(mode="json"),
                "added_leaves": [item.model_dump(mode="json") for item in leaves],
                "paragraph_artifacts": [
                    item.model_dump(mode="json") for item in paragraph_references
                ],
                "added_paragraph_artifact": current_reference.model_dump(mode="json"),
            }
        if artifact_final.exists():
            if artifact_final.is_symlink() or not artifact_final.is_dir():
                raise RuntimeError("a document artifact path is unsafe")
            existing_files = {
                path.name: path.read_bytes()
                for path in artifact_final.iterdir()
                if path.is_file() and not path.is_symlink()
            }
            # An earlier import can retain the individual files. Never rewrite it.
            if existing_files != stored_files and existing_files != originals:
                raise RuntimeError("document artifact identity already has different bytes")
            shutil.rmtree(staging)
        else:
            os.replace(staging, artifact_final)
        if snapshot is not None:
            # Use the persisted canonical representation for subsequent identity checks.
            snapshot = CorpusSnapshot.model_validate_json(canonical_json_bytes(snapshot))
            self.write_snapshot_if_absent(snapshot)
            citation_manifest = self.ensure_citation_projection(snapshot)
            self._write_active_pointer(snapshot, citation_manifest=citation_manifest)
            return snapshot
        assert append_payload is not None
        assert prior is not None
        append = CorpusAppendSnapshot.model_validate(
            {**append_payload, "append_digest": canonical_digest(append_payload)}
        )
        self.write_append_if_absent(append)
        citation_manifest = self.ensure_citation_projection_append(
            append,
            added_bundle=current_bundle,
        )
        self._write_active_generation_pointer(
            generation=append.generation,
            snapshot_digest=append.storage_digest,
            citation_manifest=citation_manifest,
            runtime_metadata=ActiveCorpusMetadata(
                schema_version="super-rag-library-corpus.v6",
                generation=append.generation,
                snapshot_digest=append.storage_digest,
                created_at=append.created_at,
                documents=append.documents,
                paragraph_artifacts=append.paragraph_artifacts,
                source_leaf_counts=tuple(
                    sorted(
                        {
                            **dict(prior.source_leaf_counts),
                            append.added_document.document_id: len(append.added_leaves),
                        }.items()
                    )
                ),
            ),
        )
        return append

    def archive_original(
        self,
        source: Path,
        *,
        raw_digest: str,
        receipt_id: str,
        duplicate: bool,
    ) -> Path:
        category = "duplicates" if duplicate else "accepted"
        directory = self.originals / category / raw_digest.removeprefix("sha256:")
        directory.mkdir(parents=True, exist_ok=True)
        name = f"{_safe_name(receipt_id)}--{_safe_name(source.name)}"
        if len(name) > 255:
            # Both parts are ASCII. Fit the complete filename in the portable
            # component limit while retaining a suffix and the source identity.
            identity = hashlib.sha256(source.name.encode()).hexdigest()[:16]
            suffix = source.suffix if source.suffix.lower() == ".pdf" else ""
            tail = f"--{identity}{suffix}"
            name = name[: 255 - len(tail)] + tail
        target = directory / name
        if target.exists():
            raise RuntimeError("original archive target already exists")
        os.replace(source, target)
        _sync_directory(directory)
        return target.relative_to(self.root)

    def quarantine_input(self, source: Path, *, receipt_id: str) -> Path:
        directory = self.quarantine / _safe_name(receipt_id)
        directory.mkdir(parents=True, exist_ok=False)
        target = directory / _safe_name(source.name)
        os.replace(source, target)
        _sync_directory(directory)
        return target.relative_to(self.application_root)

    def write_receipt(self, receipt_id: str, payload: bytes) -> Path:
        path = self.receipts / f"{_safe_name(receipt_id)}.json"
        _write_new(path, payload)
        return path

    def read_receipt(self, receipt_id: str) -> IngestReceipt:
        path = self.receipts / f"{_safe_name(receipt_id)}.json"
        return IngestReceipt.model_validate(_read_json(path))

    def write_paragraph_migration_receipt(self, receipt_id: str, payload: bytes) -> Path:
        path = self.paragraph_migration_receipts / f"{_safe_name(receipt_id)}.json"
        if path.exists():
            if path.is_symlink() or path.read_bytes() != payload:
                raise RuntimeError("paragraph migration receipt identity has different bytes")
            return path
        _write_new(path, payload)
        return path

    def read_paragraph_migration_receipt(self, receipt_id: str):
        from super_rag.library.migration import ParagraphMigrationResult

        path = self.paragraph_migration_receipts / f"{_safe_name(receipt_id)}.json"
        return ParagraphMigrationResult.model_validate_json(path.read_bytes())

    def write_inbox_report(self, run_id: str, payload: bytes) -> Path:
        path = self.inbox_runs / f"{_safe_name(run_id)}.json"
        _write_new(path, payload)
        return path

    def write_question_report(self, run_id: str, payload: bytes) -> Path:
        path = self.question_report_path(run_id)
        _write_new(path, payload)
        return path

    def question_report_path(self, run_id: str) -> Path:
        return self.question_runs / f"{_safe_name(run_id)}.json"

    def _snapshot_path(self, generation_id: str) -> Path:
        return self.corpus_generations / f"{_safe_name(generation_id)}.json"


def _leaf_seed(
    document_ir: DocumentIR,
    projection: MarkdownProjectionRecord,
    *,
    element: DocumentElement,
    order: int,
    routing_context: tuple[str, ...] = (),
) -> dict[str, object]:
    assert element.text is not None
    raw_key = document_ir.raw_file_hash.digest.removeprefix("sha256:")
    leaf_key = canonical_digest(
        {"raw_digest": document_ir.raw_file_hash.digest, "element_id": element.element_id}
    ).removeprefix("sha256:")[:32]
    region_ids = sorted(
        {
            region_id
            for mapping in projection.mappings
            if mapping.kind == ProjectionSpanKind.content
            and element.element_id in mapping.element_ids
            for region_id in mapping.source_region_ids
        }
    )
    return {
        "leaf_id": f"leaf:{leaf_key}",
        "document_id": document_ir.document_id,
        "text": element.text.strip(),
        "content_digest": text_digest(element.text.strip()),
        "heading_path": tuple(element.section_path),
        "routing_context": routing_context,
        "page_index": element.page_index,
        "element_ids": (element.element_id,),
        "region_ids": tuple(region_ids),
        "previous_leaf_id": None,
        "next_leaf_id": None,
        "source_order": int(raw_key[:8], 16) * 10_000_000 + order,
        "modality": "table_cell" if routing_context else element.element_type.value,
    }


def _table_composite_leaf_seed(
    document_ir: DocumentIR,
    projection: MarkdownProjectionRecord,
    *,
    cell: TableCompositeCell,
    order: int,
) -> dict[str, object]:
    raw_key = document_ir.raw_file_hash.digest.removeprefix("sha256:")
    leaf_key = canonical_digest(
        {
            "raw_digest": document_ir.raw_file_hash.digest,
            "table_cell_element_ids": cell.element_ids,
        }
    ).removeprefix("sha256:")[:32]
    region_ids = sorted(
        {
            region_id
            for mapping in projection.mappings
            if mapping.kind == ProjectionSpanKind.content
            and set(mapping.element_ids) & set(cell.element_ids)
            for region_id in mapping.source_region_ids
        }
    )
    return {
        "leaf_id": f"leaf:table-cell:{leaf_key}",
        "document_id": document_ir.document_id,
        "text": cell.text,
        "content_digest": text_digest(cell.text),
        "heading_path": (),
        "routing_context": cell.routing_context,
        "page_index": cell.page_index,
        "element_ids": cell.element_ids,
        "region_ids": tuple(region_ids),
        "previous_leaf_id": None,
        "next_leaf_id": None,
        "source_order": int(raw_key[:8], 16) * 10_000_000 + order,
        "modality": "table_cell",
    }


def _document_digest_payload(
    document: StoredDocument,
    *,
    schema_version: str,
) -> dict[str, object]:
    payload = document.model_dump(mode="json")
    if schema_version == "super-rag-library-corpus.v1":
        payload.pop("source_authority", None)
        payload.pop("authority_basis", None)
    if schema_version in {
        "super-rag-library-corpus.v1",
        "super-rag-library-corpus.v2",
    }:
        payload.pop("published_at", None)
        payload.pop("publication_time_basis", None)
        payload.pop("effective_from", None)
        payload.pop("effective_until", None)
        payload.pop("effective_time_basis", None)
    if schema_version in {
        "super-rag-library-corpus.v1",
        "super-rag-library-corpus.v2",
        "super-rag-library-corpus.v3",
    }:
        payload.pop("source_series_id", None)
        payload.pop("replaces_document_id", None)
        payload.pop("lineage_basis", None)
    return payload


def _corpus_root_digest(
    documents: tuple[StoredDocument, ...] | list[StoredDocument],
    leaf_seeds: Iterable[Mapping[str, object]],
    *,
    schema_version: str,
    paragraph_artifacts: tuple[ParagraphArtifactRef, ...] | list[ParagraphArtifactRef] = (),
) -> str:
    root_hash = hashlib.sha256()
    root_hash.update(b'{"documents":')
    root_hash.update(
        canonical_json_bytes(
            [
                _document_digest_payload(document, schema_version=schema_version)
                for document in documents
            ]
        ).rstrip(b"\n")
    )
    root_hash.update(b',"leaves":[')
    first_leaf = True
    for seed in leaf_seeds:
        if not first_leaf:
            root_hash.update(b",")
        root_hash.update(canonical_json_bytes(seed).rstrip(b"\n"))
        first_leaf = False
    root_hash.update(b"]")
    if schema_version == "super-rag-library-corpus.v5":
        root_hash.update(b',"paragraph_artifacts":')
        root_hash.update(
            canonical_json_bytes(
                [
                    {
                        "document_id": item.document_id,
                        "document_ir_digest": item.document_ir_digest,
                        "structure_id": item.structure_id,
                        "structure_digest": item.structure_digest,
                        "profile_id": item.profile_id,
                        "profile_digest": item.profile_digest,
                        "declared_language": item.declared_language,
                    }
                    for item in paragraph_artifacts
                ]
            ).rstrip(b"\n")
        )
    root_hash.update(b"}\n")
    return f"sha256:{root_hash.hexdigest()}"


def _paragraph_semantic_identity(item: ParagraphArtifactRef) -> dict[str, object]:
    return {
        "document_id": item.document_id,
        "document_ir_digest": item.document_ir_digest,
        "structure_id": item.structure_id,
        "structure_digest": item.structure_digest,
        "profile_id": item.profile_id,
        "profile_digest": item.profile_digest,
        "declared_language": item.declared_language,
    }


def _corpus_append_root_digest(
    *,
    predecessor_corpus_root_digest: str,
    added_document: StoredDocument,
    added_leaf_seeds: list[dict[str, object]],
    added_paragraph_artifact: ParagraphArtifactRef,
) -> str:
    return canonical_digest(
        {
            "schema_version": "super-rag-library-corpus-append-root.v1",
            "predecessor_corpus_root_digest": predecessor_corpus_root_digest,
            "added_document": _document_digest_payload(
                added_document,
                schema_version="super-rag-library-corpus.v5",
            ),
            "added_leaves": added_leaf_seeds,
            "added_paragraph_artifact": _paragraph_semantic_identity(added_paragraph_artifact),
        }
    )


def _corpus_append_manifest_digest(
    *,
    generation_id: str,
    corpus_root_digest: str,
    activation_sequence: int,
    predecessor_generation_id: str,
    predecessor_snapshot_digest: str,
    documents: tuple[StoredDocument, ...],
    paragraph_artifacts: tuple[ParagraphArtifactRef, ...],
    added_document: StoredDocument,
    added_leaf_seeds: list[dict[str, object]],
) -> str:
    return canonical_digest(
        {
            "schema_version": "super-rag-library-corpus-append-manifest.v1",
            "generation_id": generation_id,
            "corpus_root_digest": corpus_root_digest,
            "activation_sequence": activation_sequence,
            "predecessor_generation_id": predecessor_generation_id,
            "predecessor_snapshot_digest": predecessor_snapshot_digest,
            "document_digests": [item.raw_digest for item in documents],
            "paragraph_artifacts": [item.model_dump(mode="json") for item in paragraph_artifacts],
            "added_document_digest": added_document.raw_digest,
            "added_leaf_seed_digest": canonical_digest(added_leaf_seeds),
        }
    )


def _placeholder_paragraph_references(
    structures: list[tuple[LogicalParagraphStructure, str | None]],
    *,
    profile: ParagraphChunkingProfile,
) -> tuple[ParagraphArtifactRef, ...]:
    return tuple(
        ParagraphArtifactRef(
            document_id=structure.document_id,
            source_generation_id="pending-generation",
            document_ir_digest=structure.document_ir_digest,
            structure_id=structure.structure_id,
            structure_digest=canonical_digest(structure.model_dump(mode="json")),
            structure_relative_path="pending/structure.json",
            bundle_id="pending-bundle",
            bundle_digest="sha256:" + "0" * 64,
            bundle_relative_path="pending/bundle.json",
            profile_id=profile.profile_id,
            profile_digest=profile.digest,
            declared_language=normalize_paragraph_language(language, profile=profile),
        )
        for structure, language in structures
    )


def _snapshot_digest(snapshot: CorpusSnapshot) -> str:
    if snapshot.schema_version == "super-rag-library-corpus.v6":
        assert snapshot.storage_digest is not None
        return snapshot.storage_digest
    payload = snapshot.model_dump(mode="json")
    if snapshot.schema_version != "super-rag-library-corpus.v5":
        payload.pop("paragraph_artifacts", None)
    if snapshot.schema_version not in {
        "super-rag-library-corpus.v4",
        "super-rag-library-corpus.v5",
    }:
        payload["documents"] = [
            _document_digest_payload(
                document,
                schema_version=snapshot.schema_version,
            )
            for document in snapshot.documents
        ]
    return canonical_digest(payload)


def _artifact_filename(name: str, payload: bytes | None = None) -> str:
    safe = _safe_name(name)
    if (
        name.startswith("marker-figure-") and name != "marker-figure-manifest"
    ) or name.startswith("marker-unlocated-figure-"):
        if payload is None:
            raise ValueError("Marker image filename requires its bytes")
        return f"{safe}.{marker_image_extension(name, payload)}"
    if name == "markdown":
        return "document.md"
    if name.endswith("render"):
        return f"{safe}.png"
    return f"{safe}.json"


def pdf_original_fallback_digest(document: StoredDocument) -> str | None:
    _, marker, digest = PurePosixPath(document.artifact_directory).name.partition(f".{PDF_ORIGINAL_FALLBACK_ARTIFACT}-")
    return digest if marker else None


def read_bound_pdf_original_fallback(payload: bytes, document: StoredDocument) -> PdfOriginalFallbackReceipt:
    if hashlib.sha256(payload).hexdigest() != pdf_original_fallback_digest(document):
        raise ValueError("Original fallback receipt differs from the pinned digest")
    receipt = PdfOriginalFallbackReceipt.model_validate_json(payload)
    if (
        receipt.raw_digest != document.raw_digest
        or receipt.document_id != document.document_id
        or receipt.document_version != document.document_version
        or receipt.reconstruction_id != document.reconstruction_id
    ):
        raise ValueError("Original fallback receipt belongs to another document")
    return receipt


def _validate_reconstruction_artifacts(
    *,
    document_ir: DocumentIR,
    projection: MarkdownProjectionRecord,
    reconstruction: DocumentReconstructionRecord,
    artifact_payloads: Mapping[str, bytes],
) -> PdfOriginalFallbackReceipt | None:
    validate_marker_figure_payloads(document_ir, artifact_payloads)
    validate_marker_native_artifact(document_ir, reconstruction, artifact_payloads)
    fallback_payload = artifact_payloads.get(PDF_ORIGINAL_FALLBACK_ARTIFACT)
    fallback = None
    if fallback_payload is not None:
        fallback = PdfOriginalFallbackReceipt.model_validate_json(fallback_payload)
        fallback.verify_reconstruction(document_ir, reconstruction)
    required = {
        "document-ir": reconstruction_json_bytes(document_ir),
        "projection": reconstruction_json_bytes(projection),
        "reconstruction": reconstruction_json_bytes(reconstruction),
    }
    missing = sorted(set((*required, "markdown")) - set(artifact_payloads))
    if missing:
        raise ValueError(f"reconstruction omitted required artifacts: {missing}")
    changed = sorted(
        name for name, expected in required.items() if artifact_payloads[name] != expected
    )
    if changed:
        raise ValueError(f"reconstruction artifact bytes differ from their models: {changed}")
    if reconstruction.document_ir_hash is None:
        raise ValueError("publication-eligible reconstruction omitted its DocumentIR hash")
    verify_content(artifact_payloads["document-ir"], reconstruction.document_ir_hash)
    if projection.document_ir_hash != reconstruction.document_ir_hash:
        raise ValueError("projection and reconstruction bind different DocumentIR artifacts")
    unresolved_elements = sum(element.requires_review for element in document_ir.elements)
    unresolved_metric = (
        reconstruction.quality_metrics.unresolved_disagreement_count
        if reconstruction.quality_metrics is not None
        else 0
    )
    if unresolved_elements != unresolved_metric:
        raise ValueError("reconstruction unresolved count differs from its DocumentIR")
    if (
        reconstruction.quality_status.value == "passed"
        and unresolved_elements
        and reconstruction.coverage_status.value != "approved_partial"
    ):
        raise ValueError("quality-passed unresolved elements require approved partial coverage")
    verify_content(artifact_payloads["markdown"], projection.markdown_hash)
    if projection.markdown_hash not in reconstruction.projection_hashes:
        raise ValueError("reconstruction does not bind the supplied Markdown artifact")
    projection_identities = [
        identity
        for identity in reconstruction.projection_hashes
        if identity != projection.markdown_hash
    ]
    if len(projection_identities) != 1:
        raise ValueError("reconstruction must bind one projection record and one Markdown file")
    verify_content(artifact_payloads["projection"], projection_identities[0])
    return fallback


def _safe_name(value: str) -> str:
    safe = _SAFE.sub("-", value).strip(".-")
    if not safe or safe in {".", ".."}:
        raise ValueError("unsafe or empty filesystem name")
    return safe[:240]


def _read_json(path: Path) -> dict[str, object]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"unsafe or missing JSON file: {path}")
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def _safe_file_signature(
    path: Path,
    *,
    description: str,
    maximum_bytes: int,
) -> tuple[int, int, int, int, int]:
    """Identify a regular file through one no-follow descriptor.

    A cached projection is trusted only while the path opens to the same inode and
    immutable-file signature that supplied the authenticated cached bytes. The local
    filesystem owner remains inside the existing corpus-store trust boundary.
    """

    file_descriptor = _open_regular_file(path, description=description)
    try:
        file_stat = os.fstat(file_descriptor)
        if file_stat.st_size > maximum_bytes:
            raise ValueError(f"{description} exceeds its bounded size")
        return _file_identity_signature(file_stat)
    finally:
        os.close(file_descriptor)


def _safe_file_payload_and_signature(
    path: Path,
    *,
    description: str,
    maximum_bytes: int,
) -> tuple[bytes, tuple[int, int, int, int, int]]:
    """Read bounded bytes and their identity from one no-follow descriptor."""

    file_descriptor = _open_regular_file(path, description=description)
    try:
        before = os.fstat(file_descriptor)
        if before.st_size > maximum_bytes:
            raise ValueError(f"{description} exceeds its bounded size")
        remaining = before.st_size
        chunks: list[bytes] = []
        while remaining:
            chunk = os.read(file_descriptor, min(remaining, 64 * 1_024))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        after = os.fstat(file_descriptor)
        if _file_identity_signature(before) != _file_identity_signature(after):
            raise ValueError(f"{description} changed while being read")
        payload = b"".join(chunks)
        if len(payload) != before.st_size:
            raise ValueError(f"{description} changed while being read")
        return payload, _file_identity_signature(after)
    finally:
        os.close(file_descriptor)


def _open_regular_file(path: Path, *, description: str) -> int:
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        file_descriptor = os.open(path, flags)
    except (FileNotFoundError, OSError) as error:
        raise ValueError(f"unsafe or missing {description}: {path}") from error
    file_stat = os.fstat(file_descriptor)
    if not stat.S_ISREG(file_stat.st_mode):
        os.close(file_descriptor)
        raise ValueError(f"unsafe or missing {description}: {path}")
    return file_descriptor


def _file_identity_signature(stat: os.stat_result) -> tuple[int, int, int, int, int]:
    return (stat.st_mode, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _write_new(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    _sync_directory(path.parent)


def _atomic_write_new_or_verify_identity(
    path: Path,
    payload: bytes,
    *,
    description: str,
) -> tuple[int, int, int, int, int]:
    """Atomically publish immutable bytes, accepting an identical concurrent winner."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{get_ident()}.tmp")
    if temporary.exists():
        raise RuntimeError(f"{description} temporary path already exists")
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path, follow_symlinks=False)
        except FileExistsError:
            pass
        _sync_directory(path.parent)
    finally:
        if temporary.exists():
            temporary.unlink()
    stored_payload, signature = _safe_file_payload_and_signature(
        path,
        description=description,
        maximum_bytes=len(payload),
    )
    if stored_payload != payload:
        raise RuntimeError(f"{description} identity already has different bytes")
    return signature


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # A cold browser can request Topics and Summary on two threads. Both
    # may independently rebuild the same immutable generation's catalogue.
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{get_ident()}.tmp")
    if temporary.exists():
        raise RuntimeError("atomic-write temporary path already exists")
    with temporary.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    _sync_directory(path.parent)


def _atomic_remove(path: Path) -> None:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"unsafe or missing active pointer: {path}")
    path.unlink()
    _sync_directory(path.parent)


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


__all__ = ["ActiveCorpusMetadata", "DocumentLibraryStore"]
