"""Bounded lazy access to already-authenticated paragraph representations."""

from __future__ import annotations

import re
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Set
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from threading import Lock

from super_rag.library.contracts import ParagraphArtifactRef
from super_rag.retrieval.contracts import canonical_digest, text_digest
from super_rag.retrieval.paragraph_chunking import ParagraphRepresentationBundle
from super_rag.retrieval.representations import RepresentationArtifact


@dataclass(frozen=True, slots=True)
class _ArtifactLocation:
    bundle_index: int
    start: int
    length: int
    is_parent: bool


class _RepresentationLane(Mapping[str, RepresentationArtifact]):
    def __init__(
        self,
        catalogue: FileBackedRepresentationCatalogue,
        *,
        parents: bool,
    ) -> None:
        self._catalogue = catalogue
        self._parents = parents

    def __getitem__(self, representation_id: str) -> RepresentationArtifact:
        location = self._catalogue._locations[representation_id]
        if location.is_parent != self._parents:
            raise KeyError(representation_id)
        return self._catalogue[representation_id]

    def __iter__(self) -> Iterator[str]:
        return (
            representation_id
            for representation_id, location in self._catalogue._locations.items()
            if location.is_parent == self._parents
        )

    def __len__(self) -> int:
        return self._catalogue.parent_count if self._parents else self._catalogue.child_count


class _ParentRepresentationIds(Set[str]):
    def __init__(self, catalogue: FileBackedRepresentationCatalogue) -> None:
        self._catalogue = catalogue

    def __contains__(self, representation_id: object) -> bool:
        if not isinstance(representation_id, str):
            return False
        location = self._catalogue._locations.get(representation_id)
        return location is not None and location.is_parent

    def __iter__(self) -> Iterator[str]:
        return iter(self._catalogue.parents)

    def __len__(self) -> int:
        return self._catalogue.parent_count


class FileBackedRepresentationCatalogue(Mapping[str, RepresentationArtifact]):
    """Index immutable bundle byte ranges and hydrate only selected artifacts.

    The caller must supply bundles that were authenticated from the same immutable
    files. The byte-range index is checked against their validated representation
    ordering before those large model graphs can be released.
    """

    def __init__(
        self,
        *,
        root: Path,
        references: tuple[ParagraphArtifactRef, ...],
        bundles: tuple[ParagraphRepresentationBundle, ...],
        source_order_by_leaf_id: Mapping[str, int],
        document_id_by_leaf_id: Mapping[str, str],
        maximum_cached_artifacts: int = 128,
    ) -> None:
        if maximum_cached_artifacts < 1 or maximum_cached_artifacts > 4_096:
            raise ValueError("file-backed representation cache size is invalid")
        references_by_bundle = {item.bundle_id: item for item in references}
        if len(references_by_bundle) != len(references):
            raise ValueError("paragraph references repeat a bundle identity")
        bundles_by_id = {item.bundle_id: item for item in bundles}
        if len(bundles_by_id) != len(bundles) or set(bundles_by_id) != set(
            references_by_bundle
        ):
            raise ValueError("authenticated bundles do not close over paragraph references")

        self.root = root.resolve()
        self.references = references
        self.maximum_cached_artifacts = maximum_cached_artifacts
        self._paths: tuple[Path, ...] = tuple(
            self._contained_bundle_path(reference) for reference in references
        )
        self._locations: dict[str, _ArtifactLocation] = {}
        self._representation_id_by_evidence_leaf_id: dict[str, str] = {}
        representation_ids_by_document_id: dict[str, list[str]] = {}
        validated_parents: list[RepresentationArtifact] = []
        parent_count = 0
        child_count = 0
        for bundle_index, reference in enumerate(references):
            bundle = bundles_by_id[reference.bundle_id]
            if (
                bundle.generation_id != reference.source_generation_id
                or bundle.paragraph_structure_id != reference.structure_id
                or bundle.paragraph_structure_digest != reference.structure_digest
                or bundle.document_ir_digest != reference.document_ir_digest
                or bundle.profile_id != reference.profile_id
                or bundle.profile_digest != reference.profile_digest
                or bundle.declared_language != reference.declared_language
            ):
                raise ValueError("paragraph bundle is not authenticated by its reference")
            payload = self._paths[bundle_index].read_bytes()
            child_ranges = _canonical_array_object_ranges(payload, field=b"children")
            parent_ranges = _canonical_array_object_ranges(payload, field=b"parents")
            if len(child_ranges) != len(bundle.children) or len(parent_ranges) != len(
                bundle.parents
            ):
                raise ValueError("paragraph bundle byte ranges differ from validated artifacts")
            for is_parent, artifacts, ranges in (
                (False, bundle.children, child_ranges),
                (True, bundle.parents, parent_ranges),
            ):
                for artifact, (start, length) in zip(artifacts, ranges, strict=True):
                    if tuple(artifact.reference.taint_access_scope) != ("public",):
                        raise ValueError(
                            "local paragraph retrieval cannot expose a non-public representation"
                        )
                    if any(
                        document_id_by_leaf_id.get(leaf_id) != reference.document_id
                        for leaf_id in artifact.reference.source_leaf_ids
                    ):
                        raise ValueError("paragraph representation source closure is stale")
                    representation_id = artifact.reference.representation_id
                    if representation_id in self._locations:
                        raise ValueError("paragraph catalogue repeats a representation identity")
                    self._locations[representation_id] = _ArtifactLocation(
                        bundle_index=bundle_index,
                        start=start,
                        length=length,
                        is_parent=is_parent,
                    )
                    evidence_content_digest = _paragraph_evidence_content_digest(
                        artifact
                    )
                    evidence_leaf_id = _paragraph_evidence_leaf_id(
                        artifact,
                        content_digest=evidence_content_digest,
                    )
                    if evidence_leaf_id in self._representation_id_by_evidence_leaf_id:
                        raise ValueError("paragraph catalogue repeats an evidence identity")
                    self._representation_id_by_evidence_leaf_id[evidence_leaf_id] = (
                        representation_id
                    )
                    representation_ids_by_document_id.setdefault(
                        reference.document_id, []
                    ).append(representation_id)
            child_count += len(bundle.children)
            parent_count += len(bundle.parents)
            validated_parents.extend(bundle.parents)
        self.child_count = child_count
        self.parent_count = parent_count
        self._representation_ids_by_document_id = {
            document_id: tuple(representation_ids)
            for document_id, representation_ids in representation_ids_by_document_id.items()
        }
        self.children: Mapping[str, RepresentationArtifact] = _RepresentationLane(
            self, parents=False
        )
        self.parents: Mapping[str, RepresentationArtifact] = _RepresentationLane(
            self, parents=True
        )
        self.parent_representation_ids: Set[str] = _ParentRepresentationIds(self)
        self.profile_ids = frozenset(item.profile_id for item in references)
        self.profile_digests = frozenset(item.profile_digest for item in references)
        self.declared_languages = frozenset(
            (item.declared_language or "").casefold() for item in references
        )
        ordered_parents = sorted(
            validated_parents,
            key=lambda artifact: (
                min(
                    source_order_by_leaf_id[leaf_id]
                    for leaf_id in artifact.reference.source_leaf_ids
                ),
                artifact.reference.representation_id,
            ),
        )
        self._fallback_following_parent_id = {
            parent.reference.representation_id: following.reference.representation_id
            for parent, following in pairwise(ordered_parents)
            if parent.reference.taint_access_scope == following.reference.taint_access_scope
            and parent.page_indexes
            and following.page_indexes
            and following.page_indexes[0] <= parent.page_indexes[-1] + 1
        }
        self._cache: OrderedDict[str, RepresentationArtifact] = OrderedDict()
        self._cache_lock = Lock()

    def _contained_bundle_path(self, reference: ParagraphArtifactRef) -> Path:
        path = self.root / reference.bundle_relative_path
        if path.is_symlink() or not path.is_file():
            raise ValueError("paragraph representation bundle is unsafe")
        resolved = path.resolve(strict=True)
        if resolved.parent != self.root and self.root not in resolved.parents:
            raise ValueError("paragraph representation bundle escapes the library root")
        return resolved

    def representation_ids_for_document(self, document_id: str) -> Iterator[str]:
        """Yield representation identities without hydrating other documents."""

        return iter(self._representation_ids_by_document_id.get(document_id, ()))

    def __getitem__(self, representation_id: str) -> RepresentationArtifact:
        with self._cache_lock:
            cached = self._cache.get(representation_id)
            if cached is not None:
                self._cache.move_to_end(representation_id)
                return cached
        location = self._locations[representation_id]
        path = self._paths[location.bundle_index]
        if path.is_symlink() or not path.is_file():
            raise ValueError("paragraph representation bundle is no longer safe")
        with path.open("rb") as stream:
            stream.seek(location.start)
            payload = stream.read(location.length)
        artifact = RepresentationArtifact.model_validate_json(payload)
        if artifact.reference.representation_id != representation_id:
            raise ValueError("paragraph representation byte range changed identity")
        with self._cache_lock:
            existing = self._cache.get(representation_id)
            if existing is not None:
                self._cache.move_to_end(representation_id)
                return existing
            self._cache[representation_id] = artifact
            while len(self._cache) > self.maximum_cached_artifacts:
                self._cache.popitem(last=False)
        return artifact

    def __iter__(self) -> Iterator[str]:
        return iter(self._locations)

    def __len__(self) -> int:
        return len(self._locations)

    @property
    def cached_artifact_count(self) -> int:
        with self._cache_lock:
            return len(self._cache)

    def parent_ids_for_documents(self, document_ids: frozenset[str]) -> tuple[str, ...]:
        bundle_indexes = {
            index
            for index, reference in enumerate(self.references)
            if not document_ids or reference.document_id in document_ids
        }
        return tuple(
            representation_id
            for representation_id, location in self._locations.items()
            if location.is_parent and location.bundle_index in bundle_indexes
        )

    def representation_id_for_evidence_leaf_id(self, leaf_id: str) -> str | None:
        return self._representation_id_by_evidence_leaf_id.get(leaf_id)

    @property
    def representation_id_by_evidence_leaf_id(self) -> Mapping[str, str]:
        return self._representation_id_by_evidence_leaf_id

    def fallback_following_parent_id(self, parent_id: str) -> str | None:
        return self._fallback_following_parent_id.get(parent_id)

    @property
    def evidence_leaf_ids(self) -> Iterator[str]:
        return iter(self._representation_id_by_evidence_leaf_id)


def _paragraph_evidence_leaf_id(
    artifact: RepresentationArtifact,
    *,
    content_digest: str | None = None,
) -> str:
    if artifact.retrieval_text is None:
        raise ValueError("paragraph evidence requires mapped retrieval text")
    evidence_content_digest = content_digest or _paragraph_evidence_content_digest(
        artifact
    )
    identity = canonical_digest(
        {
            "version": "mapped-paragraph-evidence.v2",
            "representation_id": artifact.reference.representation_id,
            "content_digest": evidence_content_digest,
            "mapping_digest": artifact.mapping_digest,
        }
    ).removeprefix("sha256:")[:32]
    return f"leaf:paragraph-evidence:{identity}"


def _paragraph_evidence_content_digest(artifact: RepresentationArtifact) -> str:
    if artifact.retrieval_text is None:
        raise ValueError("paragraph evidence requires mapped retrieval text")
    match = re.match(r"^\s*\d{1,4}\s*(?:\r?\n){1,3}(?=\S)", artifact.retrieval_text)
    if match is None:
        return artifact.reference.content_digest
    evidence_text = (
        artifact.retrieval_text[match.end() :]
    )
    return text_digest(evidence_text)


def _canonical_array_object_ranges(
    payload: bytes,
    *,
    field: bytes,
) -> tuple[tuple[int, int], ...]:
    """Locate object values in one canonical JSON array without decoding them."""

    marker = b'"' + field + b'":['
    marker_start = payload.find(marker)
    if marker_start < 0:
        raise ValueError(f"paragraph bundle does not contain {field.decode()} array")
    payload_length = len(payload)
    quote_byte, backslash_byte = ord('"'), ord("\\")
    object_open, array_open = ord("{"), ord("[")
    object_close, array_close, comma_byte = ord("}"), ord("]"), ord(",")
    cursor = marker_start + len(marker)
    ranges: list[tuple[int, int]] = []
    while cursor < payload_length:
        token = payload[cursor]
        if token == array_close:
            return tuple(ranges)
        if token != object_open:
            raise ValueError("paragraph bundle array is not canonical")
        start = cursor
        depth = 0
        in_string = False
        while cursor < payload_length:
            token = payload[cursor]
            if in_string:
                # Source prose dominates bundle size. Search in native code rather
                # than visiting every UTF-8 byte; an odd backslash run escapes a
                # quote, while an even run leaves it as the string terminator.
                quote = payload.find(b'"', cursor)
                if quote < 0:
                    raise ValueError("paragraph bundle array contains an unterminated object")
                before_quote = quote - 1
                while before_quote >= cursor and payload[before_quote] == backslash_byte:
                    before_quote -= 1
                in_string = (quote - before_quote - 1) % 2 == 1
                cursor = quote + 1
                continue
            elif token == quote_byte:
                in_string = True
            elif token in (object_open, array_open):
                depth += 1
            elif token in (object_close, array_close):
                depth -= 1
                if depth == 0:
                    cursor += 1
                    ranges.append((start, cursor - start))
                    break
            cursor += 1
        else:
            raise ValueError("paragraph bundle array contains an unterminated object")
        if cursor >= payload_length:
            raise ValueError("paragraph bundle array is unterminated")
        separator = payload[cursor]
        if separator == comma_byte:
            cursor += 1
            continue
        if separator == array_close:
            return tuple(ranges)
        raise ValueError("paragraph bundle array has a non-canonical separator")
    raise ValueError("paragraph bundle array is unterminated")


__all__ = ["FileBackedRepresentationCatalogue"]
