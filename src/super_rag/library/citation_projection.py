"""Authenticated, generation-bound citation materialisation projections."""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Sequence
from pathlib import PurePosixPath
from typing import BinaryIO, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from super_rag.library.contracts import CorpusSnapshot
from super_rag.library.provider import (
    paragraph_evidence_leaves,
    reconstruct_retrieval_evidence,
)
from super_rag.retrieval.contracts import canonical_digest
from super_rag.retrieval.paragraph_chunking import ParagraphRepresentationBundle

CITATION_PROJECTION_SCHEMA_VERSION: Literal["super-rag-citation-projection.v1"] = (
    "super-rag-citation-projection.v1"
)
CITATION_PROJECTION_BUILDER_VERSION: Literal[
    "super-rag-citation-projection-builder.v1"
] = "super-rag-citation-projection-builder.v1"
CITATION_PROJECTION_MANIFEST_SCHEMA_VERSION: Literal[
    "super-rag-citation-projection-manifest.v1"
] = (
    "super-rag-citation-projection-manifest.v1"
)


class _FrozenRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CitationProjectionDocument(_FrozenRecord):
    document_id: str = Field(min_length=1, max_length=300)
    document_name: str = Field(min_length=1, max_length=500)


class CitationProjectionEntry(_FrozenRecord):
    evidence_id: str = Field(min_length=1, max_length=600)
    document_index: int = Field(ge=0)
    page_index: int | None = Field(default=None, ge=0)
    source_leaf_id: str = Field(min_length=1, max_length=600)
    content_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    excerpt: str = Field(max_length=4_000)


class ResolvedCitationEntry(_FrozenRecord):
    evidence_id: str = Field(min_length=1, max_length=600)
    document_id: str = Field(min_length=1, max_length=300)
    document_name: str = Field(min_length=1, max_length=500)
    page_index: int | None = Field(default=None, ge=0)
    source_leaf_id: str = Field(min_length=1, max_length=600)
    content_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    excerpt: str = Field(max_length=4_000)


class CitationProjection(_FrozenRecord):
    _entry_lookup: dict[str, CitationProjectionEntry] = PrivateAttr()
    # Only used while combining authenticated, on-disk append records.
    _document_generations: dict[str, str] = PrivateAttr(default_factory=dict)
    schema_version: Literal["super-rag-citation-projection.v1"] = (
        CITATION_PROJECTION_SCHEMA_VERSION
    )
    builder_version: Literal["super-rag-citation-projection-builder.v1"] = (
        CITATION_PROJECTION_BUILDER_VERSION
    )
    generation_id: str = Field(min_length=1, max_length=200)
    corpus_root_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    corpus_manifest_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    snapshot_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    paragraph_structure_digests: tuple[str, ...] = ()
    paragraph_bundle_digests: tuple[str, ...] = ()
    paragraph_profile_digests: tuple[str, ...] = ()
    documents: tuple[CitationProjectionDocument, ...]
    entries: tuple[CitationProjectionEntry, ...]

    @model_validator(mode="after")
    def _identity_and_entries_are_closed(self) -> CitationProjection:
        entry_lookup = self._build_entry_lookup()
        if len(entry_lookup) != len(self.entries):
            raise ValueError("citation projection contains duplicate evidence IDs")
        object.__setattr__(self, "_entry_lookup", entry_lookup)
        document_ids = [item.document_id for item in self.documents]
        if len(document_ids) != len(set(document_ids)):
            raise ValueError("citation projection contains duplicate document IDs")
        if any(item.document_index >= len(self.documents) for item in self.entries):
            raise ValueError("citation projection entry names an unknown document")
        if len(self.paragraph_structure_digests) != len(
            set(self.paragraph_structure_digests)
        ):
            raise ValueError("citation projection repeats a paragraph structure digest")
        if len(self.paragraph_bundle_digests) != len(set(self.paragraph_bundle_digests)):
            raise ValueError("citation projection repeats a paragraph bundle digest")
        return self

    def _build_entry_lookup(self) -> dict[str, CitationProjectionEntry]:
        """Build the private direct lookup once as part of model authentication."""

        return {item.evidence_id: item for item in self.entries}

    def expanded_entries(self) -> tuple[ResolvedCitationEntry, ...]:
        return tuple(self._expand(item) for item in self.entries)

    def resolve(self, evidence_ids: Sequence[str]) -> tuple[ResolvedCitationEntry, ...]:
        """Resolve requested IDs in first-occurrence order and fail on an unknown ID."""

        resolved: list[ResolvedCitationEntry] = []
        seen: set[str] = set()
        unresolved: list[str] = []
        for evidence_id in evidence_ids:
            if evidence_id in seen:
                continue
            seen.add(evidence_id)
            entry = self._entry_lookup.get(evidence_id)
            if entry is None:
                unresolved.append(evidence_id)
            else:
                resolved.append(self._expand(entry))
        if unresolved:
            raise ValueError(f"unresolved citation evidence IDs: {unresolved}")
        return tuple(resolved)

    def source_digest_by_leaf_id(self) -> dict[str, str]:
        """Return the source freshness identity carried by every citable entry."""

        digests: dict[str, str] = {}
        for entry in self.entries:
            prior = digests.setdefault(entry.source_leaf_id, entry.content_digest)
            if prior != entry.content_digest:
                raise ValueError("one source leaf has conflicting citation content digests")
        return digests

    def record_append_origins(self, predecessor: CitationProjection, added_id: str) -> None:
        """Remember which generation assigned each document's stored citation IDs."""
        self._document_generations = {
            document.document_id: predecessor._document_generations.get(
                document.document_id, predecessor.generation_id
            )
            for document in predecessor.documents
        }
        self._document_generations[added_id] = self.generation_id

    def verify_append(self, snapshot: CorpusSnapshot, current: CitationProjection) -> None:
        """Check every stored entry before returning the current generation's IDs.

        Merged-line identifiers include the generation. Reproduce their original
        identifiers from the authenticated source leaves. Document, page, text,
        content digest and all other evidence IDs must still match exactly.
        """
        if self.model_dump(exclude={"entries"}) != current.model_dump(exclude={"entries"}):
            raise ValueError("citation append metadata differs from the authenticated snapshot")
        if len(self.entries) != len(current.entries):
            raise ValueError("citation append entry count differs from the authenticated snapshot")
        original = reconstruct_retrieval_evidence(tuple(
            leaf.model_copy(update={"generation_id": self._document_generations[leaf.document_id]})
            for leaf in snapshot.leaves
        ))
        # Full reconstruction emits visual text units first and paragraph entries
        # second. The append chain instead groups entries by insertion order.
        for index, entry in enumerate(current.entries):
            if index < len(original):
                source_id = original[index].leaf_id
                if source_id != entry.source_leaf_id:
                    if not (source_id.startswith("leaf:retrieval-unit:")
                            and entry.source_leaf_id.startswith("leaf:retrieval-unit:")):
                        raise ValueError("citation append changed a stable source identity")
                    entry = entry.model_copy(update={
                        "source_leaf_id": source_id,
                        "evidence_id": f"source-leaf:{source_id.removeprefix('leaf:')}",
                    })
            if self._entry_lookup.get(entry.evidence_id) != entry:
                raise ValueError("citation append entry differs from the authenticated snapshot")

    def _expand(self, entry: CitationProjectionEntry) -> ResolvedCitationEntry:
        document = self.documents[entry.document_index]
        return ResolvedCitationEntry(
            evidence_id=entry.evidence_id,
            document_id=document.document_id,
            document_name=document.document_name,
            page_index=entry.page_index,
            source_leaf_id=entry.source_leaf_id,
            content_digest=entry.content_digest,
            excerpt=entry.excerpt,
        )


def resolve_citation_projection_stream(
    source: BinaryIO,
    evidence_ids: Sequence[str],
    *,
    expected_digest: str,
    expected_size: int,
) -> tuple[ResolvedCitationEntry, ...]:
    """Authenticate a canonical projection while retaining only requested entries."""

    requested = tuple(dict.fromkeys(evidence_ids))
    if not requested:
        return ()
    if len(requested) > 1_000:
        raise ValueError("citation projection request is too large")
    digest = hashlib.sha256()
    observed_size = 0
    source.seek(0)
    for chunk in iter(lambda: source.read(1024 * 1024), b""):
        digest.update(chunk)
        observed_size += len(chunk)
        if observed_size > expected_size:
            raise ValueError("citation projection size differs from its manifest")
    if observed_size != expected_size:
        raise ValueError("citation projection size differs from its manifest")
    if f"sha256:{digest.hexdigest()}" != expected_digest:
        raise ValueError("citation projection index digest is invalid")

    source.seek(0)
    text = io.TextIOWrapper(source, encoding="utf-8", newline="")
    try:
        scanner = _CanonicalProjectionScanner(text)
        documents_raw = scanner.value_after('"documents":', maximum=10_000_000)
        if not isinstance(documents_raw, list):
            raise ValueError("citation projection documents are malformed")
        documents = tuple(
            CitationProjectionDocument.model_validate(item) for item in documents_raw
        )
        wanted = set(requested)
        selected: dict[str, CitationProjectionEntry] = {}
        for raw_entry in scanner.object_array_after('"entries":['):
            evidence_id = raw_entry.get("evidence_id")
            if evidence_id not in wanted:
                continue
            entry = CitationProjectionEntry.model_validate(raw_entry)
            if entry.document_index >= len(documents):
                raise ValueError("citation projection entry names an unknown document")
            selected[entry.evidence_id] = entry
            if len(selected) == len(wanted):
                break
        unresolved = [evidence_id for evidence_id in requested if evidence_id not in selected]
        if unresolved:
            raise ValueError(f"unresolved citation evidence IDs: {unresolved}")
        return tuple(
            ResolvedCitationEntry(
                evidence_id=selected[evidence_id].evidence_id,
                document_id=documents[selected[evidence_id].document_index].document_id,
                document_name=documents[selected[evidence_id].document_index].document_name,
                page_index=selected[evidence_id].page_index,
                source_leaf_id=selected[evidence_id].source_leaf_id,
                content_digest=selected[evidence_id].content_digest,
                excerpt=selected[evidence_id].excerpt,
            )
            for evidence_id in requested
        )
    finally:
        text.detach()


class _CanonicalProjectionScanner:
    """Incrementally decode selected top-level values from canonical projection JSON."""

    _CHUNK_SIZE = 1024 * 1024

    def __init__(self, source: io.TextIOWrapper) -> None:
        self.source = source
        self.buffer = ""
        self.position = 0
        self.eof = False
        self.decoder = json.JSONDecoder()

    def _fill(self) -> None:
        if self.position:
            self.buffer = self.buffer[self.position :]
            self.position = 0
        chunk = self.source.read(self._CHUNK_SIZE)
        if not chunk:
            self.eof = True
        self.buffer += chunk

    def _find(self, marker: str) -> None:
        while True:
            index = self.buffer.find(marker, self.position)
            if index >= 0:
                self.position = index + len(marker)
                return
            if self.eof:
                raise ValueError("citation projection is malformed")
            self._fill()

    def _decode(self, *, maximum: int) -> object:
        while True:
            try:
                value, end = self.decoder.raw_decode(self.buffer, self.position)
            except json.JSONDecodeError as exc:
                if self.eof:
                    raise ValueError("citation projection is malformed") from exc
                if len(self.buffer) - self.position > maximum:
                    raise ValueError("citation projection value is too large") from exc
                self._fill()
                continue
            if end - self.position > maximum:
                raise ValueError("citation projection value is too large")
            self.position = end
            return value

    def value_after(self, marker: str, *, maximum: int) -> object:
        self._find(marker)
        return self._decode(maximum=maximum)

    def object_array_after(self, marker: str):
        self._find(marker)
        while True:
            if self.position >= len(self.buffer):
                self._fill()
            if self.position >= len(self.buffer):
                raise ValueError("citation projection entry array is incomplete")
            if self.buffer[self.position] == "]":
                return
            value = self._decode(maximum=32_000)
            if not isinstance(value, dict):
                raise ValueError("citation projection entry is malformed")
            yield value
            if self.position >= len(self.buffer):
                self._fill()
            if self.position < len(self.buffer) and self.buffer[self.position] == ",":
                self.position += 1


class CitationProjectionAppend(_FrozenRecord):
    """Small immutable citation successor for one appended document."""

    schema_version: Literal["super-rag-citation-projection-append.v1"] = (
        "super-rag-citation-projection-append.v1"
    )
    builder_version: Literal["super-rag-citation-projection-builder.v1"] = (
        CITATION_PROJECTION_BUILDER_VERSION
    )
    generation_id: str = Field(min_length=1, max_length=200)
    corpus_root_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    corpus_manifest_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    snapshot_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    predecessor_generation_id: str = Field(min_length=1, max_length=200)
    predecessor_manifest_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    paragraph_structure_digests: tuple[str, ...] = ()
    paragraph_bundle_digests: tuple[str, ...] = ()
    paragraph_profile_digests: tuple[str, ...] = ()
    documents: tuple[CitationProjectionDocument, ...]
    added_document: CitationProjectionDocument
    added_entries: tuple[CitationProjectionEntry, ...]
    append_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _append_is_closed(self) -> CitationProjectionAppend:
        document_ids = [item.document_id for item in self.documents]
        if document_ids != sorted(document_ids) or len(document_ids) != len(set(document_ids)):
            raise ValueError("citation append documents must be unique and sorted")
        if self.added_document not in self.documents:
            raise ValueError("citation append document is absent from its documents")
        added_index = self.documents.index(self.added_document)
        if not self.added_entries or any(
            item.document_index != added_index for item in self.added_entries
        ):
            raise ValueError("citation append entries must belong to its added document")
        if len({item.evidence_id for item in self.added_entries}) != len(
            self.added_entries
        ):
            raise ValueError("citation append contains duplicate evidence IDs")
        expected = canonical_digest(
            self.model_dump(mode="json", exclude={"append_digest"})
        )
        if self.append_digest != expected:
            raise ValueError("citation append digest is invalid")
        return self


class CitationProjectionManifest(_FrozenRecord):
    schema_version: Literal[
        "super-rag-citation-projection-manifest.v1",
        "super-rag-citation-projection-manifest.v2",
    ] = (
        CITATION_PROJECTION_MANIFEST_SCHEMA_VERSION
    )
    builder_version: Literal["super-rag-citation-projection-builder.v1"] = (
        CITATION_PROJECTION_BUILDER_VERSION
    )
    generation_id: str = Field(min_length=1, max_length=200)
    corpus_root_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    corpus_manifest_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    snapshot_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    projection_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    projection_size_bytes: int | None = Field(
        default=None,
        ge=1,
        le=4 * 1_024 * 1_024 * 1_024,
        exclude_if=lambda value: value is None,
    )
    projection_relative_path: str = Field(min_length=1, max_length=1_000)
    predecessor_generation_id: str | None = Field(
        default=None,
        max_length=200,
        exclude_if=lambda value: value is None,
    )
    predecessor_manifest_digest: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
        exclude_if=lambda value: value is None,
    )

    @model_validator(mode="after")
    def _projection_path_is_content_addressed_and_contained(
        self,
    ) -> CitationProjectionManifest:
        path = PurePosixPath(self.projection_relative_path)
        expected = PurePosixPath(
            "filestore",
            "derived",
            "citations",
            "indexes",
            f"{self.projection_digest.removeprefix('sha256:')}.json",
        )
        if path.is_absolute() or ".." in path.parts or path != expected:
            raise ValueError("citation projection path must be contained and content addressed")
        has_predecessor = self.predecessor_generation_id is not None
        if has_predecessor != (self.predecessor_manifest_digest is not None):
            raise ValueError("citation projection predecessor binding is incomplete")
        if (self.schema_version == "super-rag-citation-projection-manifest.v2") != (
            has_predecessor
        ):
            raise ValueError("only a v2 citation manifest carries a predecessor")
        return self

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


def build_citation_projection(
    snapshot: CorpusSnapshot,
    paragraph_bundles: Sequence[ParagraphRepresentationBundle],
    *,
    snapshot_digest: str,
) -> CitationProjection:
    """Build an exact projection from one already authenticated corpus generation."""

    documents = tuple(
        CitationProjectionDocument(
            document_id=item.document_id,
            document_name=item.original_name,
        )
        for item in snapshot.documents
    )
    document_indexes = {item.document_id: index for index, item in enumerate(documents)}
    citable_leaves = (
        *reconstruct_retrieval_evidence(snapshot.leaves),
        *paragraph_evidence_leaves(snapshot.leaves, tuple(paragraph_bundles)),
    )
    entries = tuple(
        CitationProjectionEntry(
            evidence_id=f"source-leaf:{leaf.leaf_id.removeprefix('leaf:')}",
            document_index=document_indexes[leaf.document_id],
            page_index=leaf.page_index,
            source_leaf_id=leaf.leaf_id,
            content_digest=leaf.content_digest,
            excerpt=leaf.text[:4_000],
        )
        for leaf in citable_leaves
    )
    return CitationProjection(
        generation_id=snapshot.generation.generation_id,
        corpus_root_digest=snapshot.generation.corpus_root_digest,
        corpus_manifest_digest=snapshot.generation.manifest_digest,
        snapshot_digest=snapshot_digest,
        paragraph_structure_digests=tuple(
            sorted(item.structure_digest for item in snapshot.paragraph_artifacts)
        ),
        paragraph_bundle_digests=tuple(
            sorted(item.bundle_digest for item in snapshot.paragraph_artifacts)
        ),
        paragraph_profile_digests=tuple(
            sorted({item.profile_digest for item in snapshot.paragraph_artifacts})
        ),
        documents=documents,
        entries=entries,
    )


def build_citation_projection_append(
    *,
    generation_id: str,
    corpus_root_digest: str,
    corpus_manifest_digest: str,
    snapshot_digest: str,
    predecessor_generation_id: str,
    predecessor_manifest_digest: str,
    documents: tuple[CitationProjectionDocument, ...],
    paragraph_structure_digests: tuple[str, ...],
    paragraph_bundle_digests: tuple[str, ...],
    paragraph_profile_digests: tuple[str, ...],
    added_document: CitationProjectionDocument,
    added_leaves: tuple[object, ...],
    added_bundle: ParagraphRepresentationBundle,
) -> CitationProjectionAppend:
    """Build only the citation material introduced by one document append."""

    from super_rag.retrieval.local_index import IndexedLeaf

    typed_leaves = tuple(
        item if isinstance(item, IndexedLeaf) else IndexedLeaf.model_validate(item)
        for item in added_leaves
    )
    citable_leaves = (
        *reconstruct_retrieval_evidence(typed_leaves),
        *paragraph_evidence_leaves(typed_leaves, (added_bundle,)),
    )
    document_index = documents.index(added_document)
    entries = tuple(
        CitationProjectionEntry(
            evidence_id=f"source-leaf:{leaf.leaf_id.removeprefix('leaf:')}",
            document_index=document_index,
            page_index=leaf.page_index,
            source_leaf_id=leaf.leaf_id,
            content_digest=leaf.content_digest,
            excerpt=leaf.text[:4_000],
        )
        for leaf in citable_leaves
    )
    payload = {
        "schema_version": "super-rag-citation-projection-append.v1",
        "builder_version": CITATION_PROJECTION_BUILDER_VERSION,
        "generation_id": generation_id,
        "corpus_root_digest": corpus_root_digest,
        "corpus_manifest_digest": corpus_manifest_digest,
        "snapshot_digest": snapshot_digest,
        "predecessor_generation_id": predecessor_generation_id,
        "predecessor_manifest_digest": predecessor_manifest_digest,
        "paragraph_structure_digests": list(paragraph_structure_digests),
        "paragraph_bundle_digests": list(paragraph_bundle_digests),
        "paragraph_profile_digests": list(paragraph_profile_digests),
        "documents": [item.model_dump(mode="json") for item in documents],
        "added_document": added_document.model_dump(mode="json"),
        "added_entries": [item.model_dump(mode="json") for item in entries],
    }
    return CitationProjectionAppend.model_validate(
        {**payload, "append_digest": canonical_digest(payload)}
    )


__all__ = [
    "CITATION_PROJECTION_BUILDER_VERSION",
    "CITATION_PROJECTION_MANIFEST_SCHEMA_VERSION",
    "CITATION_PROJECTION_SCHEMA_VERSION",
    "CitationProjection",
    "CitationProjectionAppend",
    "CitationProjectionEntry",
    "CitationProjectionManifest",
    "ResolvedCitationEntry",
    "build_citation_projection",
    "build_citation_projection_append",
    "resolve_citation_projection_stream",
]
