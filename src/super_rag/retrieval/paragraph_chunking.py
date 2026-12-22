"""Deterministic paragraph-child and parent representations with exact lineage."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.ingestion.paragraphs import (
    LogicalParagraph,
    LogicalParagraphSourceBinding,
    LogicalParagraphStructure,
)
from super_rag.retrieval.contracts import (
    DerivedRepresentationRef,
    RepresentationGranularity,
    RepresentationKind,
    RepresentationModality,
    RepresentationUse,
    canonical_digest,
    text_digest,
)
from super_rag.retrieval.representations import RepresentationArtifact
from super_rag.retrieval.source_bound_spans import segment_exact_sentence_offsets
from super_rag.text_mapping import (
    SourceTextRange,
    TextMappingOperation,
    TextMappingSegment,
)

PARAGRAPH_REPRESENTATION_VERSION = "super-rag-paragraph-representations.v2"

# These declarations use exact range splits and retain their source language.
_LANGUAGE_NEUTRAL_DECLARATIONS = frozenset({"da", "de", "es", "fr", "pt", "zh"})


class UnsupportedParagraphLanguageError(ValueError):
    """An explicit document language has no registered sentence profile."""


class ParagraphChunkingProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["super-rag-paragraph-chunking-profile.v1"] = (
        "super-rag-paragraph-chunking-profile.v1"
    )
    profile_id: str = "paragraph-parent-1000.v1"
    target_characters: int = Field(default=1_000, ge=1)
    preferred_min_characters: int = Field(default=700, ge=1)
    preferred_max_characters: int = Field(default=1_300, ge=1)
    hard_max_characters: int = Field(default=2_000, ge=1)
    forced_overlap_sentences: Literal[0, 1] = 1
    sentence_segmenter_id: Literal["pysbd"] = "pysbd"
    sentence_segmenter_version: Literal["0.3.4"] = "0.3.4"
    registered_languages: tuple[Literal["en"], ...] = ("en",)

    @model_validator(mode="after")
    def _bounds_are_coherent(self) -> ParagraphChunkingProfile:
        if not (
            self.preferred_min_characters
            <= self.target_characters
            <= self.preferred_max_characters
            <= self.hard_max_characters
        ):
            raise ValueError("paragraph chunking character bounds are inconsistent")
        if len(self.registered_languages) != len(set(self.registered_languages)):
            raise ValueError("registered paragraph languages must be unique")
        return self

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


class ParagraphRepresentationStatistics(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    paragraph_count: int = Field(ge=1)
    child_count: int = Field(ge=1)
    parent_count: int = Field(ge=1)
    forced_split_count: int = Field(ge=0)
    overlap_count: int = Field(ge=0)
    hard_fallback_count: int = Field(ge=0)


class ParagraphRepresentationBundle(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["super-rag-paragraph-representation-bundle.v1"] = (
        "super-rag-paragraph-representation-bundle.v1"
    )
    bundle_id: str = Field(min_length=1, max_length=300)
    generation_id: str = Field(min_length=1, max_length=200)
    paragraph_structure_id: str = Field(min_length=1, max_length=500)
    paragraph_structure_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    document_ir_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    profile_id: str = Field(min_length=1, max_length=200)
    profile_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    declared_language: str | None = Field(default=None, max_length=100)
    children: tuple[RepresentationArtifact, ...] = Field(min_length=1, max_length=1_000_000)
    parents: tuple[RepresentationArtifact, ...] = Field(min_length=1, max_length=1_000_000)
    statistics: ParagraphRepresentationStatistics

    @model_validator(mode="after")
    def _relationships_and_limits_are_closed(self) -> ParagraphRepresentationBundle:
        artifacts = (*self.children, *self.parents)
        ids = [artifact.reference.representation_id for artifact in artifacts]
        if len(ids) != len(set(ids)):
            raise ValueError("paragraph representation IDs must be unique")
        if any(
            artifact.reference.generation_id != self.generation_id for artifact in artifacts
        ):
            raise ValueError("paragraph representation bundle mixes generations")
        if any(
            artifact.reference.specification_digest != self.profile_digest
            for artifact in artifacts
        ):
            raise ValueError("paragraph representation differs from the bundle profile")
        parent_by_id = {
            parent.reference.representation_id: parent for parent in self.parents
        }
        child_by_id = {
            child.reference.representation_id: child for child in self.children
        }
        for child in self.children:
            parent = parent_by_id.get(child.parent_representation_id or "")
            if parent is None or child.reference.representation_id not in (
                parent.child_representation_ids
            ):
                raise ValueError("paragraph child does not resolve to exactly one parent")
        for parent in self.parents:
            if not parent.child_representation_ids:
                raise ValueError("paragraph parent requires ordered children")
            if any(child_id not in child_by_id for child_id in parent.child_representation_ids):
                raise ValueError("paragraph parent references an unknown child")
            expected_leaves = tuple(
                dict.fromkeys(
                    leaf_id
                    for child_id in parent.child_representation_ids
                    for leaf_id in child_by_id[child_id].reference.source_leaf_ids
                )
            )
            if tuple(parent.reference.source_leaf_ids) != expected_leaves:
                raise ValueError("paragraph parent source closure differs from its children")
            expected_text = "\n\n".join(
                child_by_id[child_id].retrieval_text or ""
                for child_id in parent.child_representation_ids
            )
            if parent.retrieval_text != expected_text:
                raise ValueError("paragraph parent text differs from its ordered children")
        for collection in (self.children, self.parents):
            by_id = {
                artifact.reference.representation_id: artifact for artifact in collection
            }
            for artifact in collection:
                if artifact.previous_representation_id is not None:
                    previous = by_id.get(artifact.previous_representation_id)
                    if (
                        previous is None
                        or previous.next_representation_id
                        != artifact.reference.representation_id
                    ):
                        raise ValueError("paragraph representation previous adjacency is not reciprocal")
                if artifact.next_representation_id is not None:
                    following = by_id.get(artifact.next_representation_id)
                    if (
                        following is None
                        or following.previous_representation_id
                        != artifact.reference.representation_id
                    ):
                        raise ValueError("paragraph representation next adjacency is not reciprocal")
        if self.statistics != ParagraphRepresentationStatistics(
            paragraph_count=self.statistics.paragraph_count,
            child_count=len(self.children),
            parent_count=len(self.parents),
            forced_split_count=self.statistics.forced_split_count,
            overlap_count=self.statistics.overlap_count,
            hard_fallback_count=self.statistics.hard_fallback_count,
        ):
            raise ValueError("paragraph representation statistics differ from artifacts")
        expected_bundle_id = "paragraph-representation-bundle:" + _bundle_identity(
            generation_id=self.generation_id,
            paragraph_structure_id=self.paragraph_structure_id,
            paragraph_structure_digest=self.paragraph_structure_digest,
            document_ir_digest=self.document_ir_digest,
            profile_id=self.profile_id,
            profile_digest=self.profile_digest,
            declared_language=self.declared_language,
            children=self.children,
            parents=self.parents,
            statistics=self.statistics,
        )
        if self.bundle_id != expected_bundle_id:
            raise ValueError("paragraph representation bundle identity is not canonical")
        return self


@dataclass(frozen=True)
class _Piece:
    paragraph: LogicalParagraph
    text: str
    text_mappings: tuple[TextMappingSegment, ...]
    source_bindings: tuple[LogicalParagraphSourceBinding, ...]
    access_scope: tuple[str, ...]
    forced_split: bool
    overlap: bool
    hard_fallback: bool
    ordinal: int


@dataclass(frozen=True)
class _ChildBuild:
    piece: _Piece
    artifact: RepresentationArtifact


@dataclass(frozen=True)
class _SentenceGroup:
    primary_start: int
    end: int
    overlap_start: int | None = None
    hard_fallback: bool = False


def build_paragraph_representations(
    structure: LogicalParagraphStructure,
    *,
    generation_id: str,
    access_scope_by_leaf_id: Mapping[str, tuple[str, ...]],
    profile: ParagraphChunkingProfile,
    declared_language: str | None = None,
) -> ParagraphRepresentationBundle:
    """Build inactive canonical child/parent representations from logical paragraphs."""

    if not generation_id.strip():
        raise ValueError("paragraph representations require a generation identity")
    normalized_language = normalize_paragraph_language(declared_language, profile=profile)
    unknown_scopes = sorted(
        {
            leaf_id
            for paragraph in structure.paragraphs
            for leaf_id in paragraph.source_leaf_ids
            if leaf_id not in access_scope_by_leaf_id
        }
    )
    if unknown_scopes:
        raise ValueError(f"paragraph source leaves lack access scope: {unknown_scopes}")
    structure_digest = canonical_digest(structure.model_dump(mode="json"))
    pieces: list[_Piece] = []
    forced_split_count = 0
    hard_fallback_count = 0
    for paragraph in structure.paragraphs:
        paragraph_pieces = _paragraph_pieces(
            paragraph,
            access_scope_by_leaf_id=access_scope_by_leaf_id,
            profile=profile,
            declared_language=normalized_language,
        )
        pieces.extend(paragraph_pieces)
        if len(paragraph_pieces) > 1:
            forced_split_count += 1
        if any(piece.hard_fallback for piece in paragraph_pieces):
            hard_fallback_count += 1

    child_builds = tuple(
        _ChildBuild(
            piece=piece,
            artifact=_build_mapped_artifact(
                text=piece.text,
                mappings=piece.text_mappings,
                source_bindings=piece.source_bindings,
                generation_id=generation_id,
                access_scope=piece.access_scope,
                generator_type="paragraph_child",
                profile=profile,
                structure=structure,
                structure_digest=structure_digest,
                identity_inputs={
                    "paragraph_id": piece.paragraph.paragraph_id,
                    "piece_ordinal": piece.ordinal,
                    "forced_split": piece.forced_split,
                    "overlap": piece.overlap,
                },
                section_path=piece.paragraph.section_path,
            ),
        )
        for piece in pieces
    )
    starts = frozenset(structure.prose_run_starts)
    boundaries = {
        index for index, child in enumerate(child_builds)
        if child.piece.ordinal == 0 and child.piece.paragraph.element_ids[0] in starts
    }
    parent_groups = _parent_groups(child_builds, profile=profile, boundaries=boundaries)
    parent_artifacts = tuple(
        _build_parent_artifact(
            group,
            generation_id=generation_id,
            profile=profile,
            structure=structure,
            structure_digest=structure_digest,
        )
        for group in parent_groups
    )
    parent_id_by_child = {
        child_id: parent.reference.representation_id
        for parent in parent_artifacts
        for child_id in parent.child_representation_ids
    }
    child_artifacts = tuple(
        _with_relationships(
            child.artifact,
            parent_representation_id=parent_id_by_child[
                child.artifact.reference.representation_id
            ],
            previous_representation_id=_adjacent_child_id(child_builds, index, -1, boundaries),
            next_representation_id=_adjacent_child_id(child_builds, index, 1, boundaries),
        )
        for index, child in enumerate(child_builds)
    )
    first_child_ids = {child_builds[index].artifact.reference.representation_id for index in boundaries}
    parent_boundaries = {index for index, parent in enumerate(parent_artifacts)
                         if parent.child_representation_ids[0] in first_child_ids}
    parent_artifacts = tuple(
        _with_relationships(
            parent,
            previous_representation_id=_adjacent_parent_id(parent_artifacts, index, -1, parent_boundaries),
            next_representation_id=_adjacent_parent_id(parent_artifacts, index, 1, parent_boundaries),
        )
        for index, parent in enumerate(parent_artifacts)
    )
    statistics = ParagraphRepresentationStatistics(
        paragraph_count=len(structure.paragraphs),
        child_count=len(child_artifacts),
        parent_count=len(parent_artifacts),
        forced_split_count=forced_split_count,
        overlap_count=sum(piece.overlap for piece in pieces),
        hard_fallback_count=hard_fallback_count,
    )
    bundle_identity = _bundle_identity(
        generation_id=generation_id,
        paragraph_structure_id=structure.structure_id,
        paragraph_structure_digest=structure_digest,
        document_ir_digest=structure.document_ir_digest,
        profile_id=profile.profile_id,
        profile_digest=profile.digest,
        declared_language=normalized_language,
        children=child_artifacts,
        parents=parent_artifacts,
        statistics=statistics,
    )
    return ParagraphRepresentationBundle(
        bundle_id=f"paragraph-representation-bundle:{bundle_identity}",
        generation_id=generation_id,
        paragraph_structure_id=structure.structure_id,
        paragraph_structure_digest=structure_digest,
        document_ir_digest=structure.document_ir_digest,
        profile_id=profile.profile_id,
        profile_digest=profile.digest,
        declared_language=normalized_language,
        children=child_artifacts,
        parents=parent_artifacts,
        statistics=statistics,
    )


def resolve_representation_range(
    artifact: RepresentationArtifact,
    *,
    start_char: int,
    end_char: int,
) -> tuple[SourceTextRange, ...]:
    """Resolve an exact representation range or reject any derived material it touches."""

    if artifact.retrieval_text is None or not artifact.text_mappings:
        raise ValueError("representation has no exact text mapping")
    if start_char < 0 or end_char <= start_char or end_char > len(artifact.retrieval_text):
        raise ValueError("representation range is outside the mapped text")
    resolved: list[SourceTextRange] = []
    covered = 0
    for mapping in artifact.text_mappings:
        if (
            mapping.operation == TextMappingOperation.removed_line_break_hyphen
            and start_char < mapping.output_start < end_char
        ):
            raise ValueError("representation range touches derived material")
        if mapping.output_end <= start_char or mapping.output_start >= end_char:
            continue
        if mapping.output_start == mapping.output_end:
            continue
        overlap_start = max(start_char, mapping.output_start)
        overlap_end = min(end_char, mapping.output_end)
        if mapping.operation not in {
            TextMappingOperation.exact_copy,
            TextMappingOperation.forced_overlap,
        }:
            raise ValueError("representation range touches derived material")
        resolved.extend(
            _slice_source_ranges(
                mapping.source_ranges,
                start_offset=overlap_start - mapping.output_start,
                end_offset=overlap_end - mapping.output_start,
            )
        )
        covered += overlap_end - overlap_start
    if covered != end_char - start_char or not resolved:
        raise ValueError("representation range touches derived material")
    return _merge_source_ranges(resolved)


def _paragraph_pieces(
    paragraph: LogicalParagraph,
    *,
    access_scope_by_leaf_id: Mapping[str, tuple[str, ...]],
    profile: ParagraphChunkingProfile,
    declared_language: str | None,
) -> tuple[_Piece, ...]:
    access_scopes = {
        tuple(access_scope_by_leaf_id[leaf_id]) for leaf_id in paragraph.source_leaf_ids
    }
    if len(access_scopes) != 1 or not next(iter(access_scopes)):
        raise ValueError("one paragraph must have one non-empty source access scope")
    access_scope = next(iter(access_scopes))
    if len(paragraph.text) <= profile.hard_max_characters:
        return (
            _piece_from_range(
                paragraph,
                start=0,
                end=len(paragraph.text),
                access_scope=access_scope,
                forced_split=False,
                overlap_start=None,
                hard_fallback=False,
                ordinal=0,
            ),
        )
    groups = (
        _split_oversized_paragraph(paragraph, profile=profile)
        if _has_registered_sentence_language(
            paragraph,
            declared_language=declared_language,
            profile=profile,
        )
        else _split_oversized_paragraph_language_neutral(paragraph, profile=profile)
    )
    return tuple(
        _piece_from_range(
            paragraph,
            start=(group.overlap_start if group.overlap_start is not None else group.primary_start),
            end=group.end,
            access_scope=access_scope,
            forced_split=True,
            overlap_start=group.primary_start if group.overlap_start is not None else None,
            hard_fallback=group.hard_fallback,
            ordinal=index,
        )
        for index, group in enumerate(groups)
    )


def _split_oversized_paragraph(
    paragraph: LogicalParagraph,
    *,
    profile: ParagraphChunkingProfile,
) -> tuple[_SentenceGroup, ...]:
    try:
        spans = segment_exact_sentence_offsets(paragraph.text, language="en")
    except ValueError:
        # Preserve every source character when sentence offsets cannot be authenticated.
        return _split_oversized_paragraph_language_neutral(paragraph, profile=profile)
    intervals = tuple(
        (
            0 if index == 0 else span.start_char,
            spans[index + 1].start_char if index + 1 < len(spans) else len(paragraph.text),
        )
        for index, span in enumerate(spans)
    )
    primary: list[tuple[int, int, tuple[int, ...], bool]] = []
    current_indexes: list[int] = []
    current_start = 0
    for index, (start, end) in enumerate(intervals):
        if end - start > profile.hard_max_characters:
            if current_indexes:
                primary.append((current_start, intervals[current_indexes[-1]][1], tuple(current_indexes), False))
                current_indexes = []
            for fallback_start, fallback_end in _bounded_fallback_ranges(
                paragraph.text,
                start=start,
                end=end,
                maximum=profile.hard_max_characters,
            ):
                primary.append((fallback_start, fallback_end, (), True))
            continue
        if not current_indexes:
            current_start = start
            current_indexes = [index]
            continue
        if end - current_start <= profile.hard_max_characters:
            current_indexes.append(index)
            continue
        primary.append((current_start, intervals[current_indexes[-1]][1], tuple(current_indexes), False))
        current_start = start
        current_indexes = [index]
    if current_indexes:
        primary.append((current_start, intervals[current_indexes[-1]][1], tuple(current_indexes), False))

    groups: list[_SentenceGroup] = []
    for index, (start, end, sentence_indexes, hard_fallback) in enumerate(primary):
        overlap_start: int | None = None
        if index and profile.forced_overlap_sentences and sentence_indexes:
            previous_sentence_indexes = primary[index - 1][2]
            if previous_sentence_indexes:
                candidate_start = intervals[previous_sentence_indexes[-1]][0]
                if end - candidate_start <= profile.hard_max_characters:
                    overlap_start = candidate_start
        groups.append(
            _SentenceGroup(
                primary_start=start,
                end=end,
                overlap_start=overlap_start,
                hard_fallback=hard_fallback,
            )
        )
    if any(
        group.end
        - (
            group.overlap_start
            if group.overlap_start is not None
            else group.primary_start
        )
        > profile.hard_max_characters
        for group in groups
    ):
        raise ValueError("oversized paragraph split exceeded the hard character limit")
    return tuple(groups)


def _split_oversized_paragraph_language_neutral(
    paragraph: LogicalParagraph,
    *,
    profile: ParagraphChunkingProfile,
) -> tuple[_SentenceGroup, ...]:
    """Split exactly without pretending to know sentence boundaries.

    This fallback is intentionally structural. It preserves every source character,
    prefers a nearby whitespace boundary, adds no overlap, and makes no language or
    semantic claim about the resulting pieces.
    """

    return tuple(
        _SentenceGroup(
            primary_start=start,
            end=end,
            hard_fallback=True,
        )
        for start, end in _bounded_fallback_ranges(
            paragraph.text,
            start=0,
            end=len(paragraph.text),
            maximum=profile.hard_max_characters,
        )
    )


def _bounded_fallback_ranges(
    text: str,
    *,
    start: int,
    end: int,
    maximum: int,
) -> tuple[tuple[int, int], ...]:
    ranges: list[tuple[int, int]] = []
    cursor = start
    while cursor < end:
        limit = min(cursor + maximum, end)
        cut = limit
        if limit < end:
            whitespace = max(
                (text.rfind(character, cursor + 1, limit) for character in (" ", "\n", "\t")),
                default=-1,
            )
            if whitespace > cursor:
                cut = whitespace + 1
        if cut <= cursor:
            cut = limit
        ranges.append((cursor, cut))
        cursor = cut
    return tuple(ranges)


def _piece_from_range(
    paragraph: LogicalParagraph,
    *,
    start: int,
    end: int,
    access_scope: tuple[str, ...],
    forced_split: bool,
    overlap_start: int | None,
    hard_fallback: bool,
    ordinal: int,
) -> _Piece:
    if overlap_start is None:
        mappings = _slice_text_mappings(
            paragraph.text_mappings,
            start=start,
            end=end,
        )
    else:
        overlap_length = overlap_start - start
        mappings = (
            *_slice_text_mappings(
                paragraph.text_mappings,
                start=start,
                end=overlap_start,
                forced_overlap=True,
            ),
            *_slice_text_mappings(
                paragraph.text_mappings,
                start=overlap_start,
                end=end,
                output_offset=overlap_length,
            ),
        )
    element_ids = tuple(
        dict.fromkeys(
            source.source_element_id
            for mapping in mappings
            for source in mapping.source_ranges
        )
    )
    binding_by_element = {
        binding.element_id: binding for binding in paragraph.source_bindings
    }
    return _Piece(
        paragraph=paragraph,
        text=paragraph.text[start:end],
        text_mappings=mappings,
        source_bindings=tuple(binding_by_element[element_id] for element_id in element_ids),
        access_scope=access_scope,
        forced_split=forced_split,
        overlap=overlap_start is not None,
        hard_fallback=hard_fallback,
        ordinal=ordinal,
    )


def _slice_text_mappings(
    mappings: Sequence[TextMappingSegment],
    *,
    start: int,
    end: int,
    output_offset: int = 0,
    forced_overlap: bool = False,
) -> tuple[TextMappingSegment, ...]:
    sliced: list[TextMappingSegment] = []
    for mapping in mappings:
        if mapping.output_start == mapping.output_end:
            if start <= mapping.output_start < end:
                sliced.append(
                    mapping.model_copy(
                        update={
                            "output_start": output_offset + mapping.output_start - start,
                            "output_end": output_offset + mapping.output_end - start,
                        }
                    )
                )
            continue
        overlap_start = max(start, mapping.output_start)
        overlap_end = min(end, mapping.output_end)
        if overlap_start >= overlap_end:
            continue
        source_ranges = mapping.source_ranges
        if source_ranges:
            source_ranges = _slice_source_ranges(
                source_ranges,
                start_offset=overlap_start - mapping.output_start,
                end_offset=overlap_end - mapping.output_start,
            )
        operation = mapping.operation
        if forced_overlap and operation in {
            TextMappingOperation.exact_copy,
            TextMappingOperation.forced_overlap,
        }:
            operation = TextMappingOperation.forced_overlap
        sliced.append(
            TextMappingSegment(
                output_start=output_offset + overlap_start - start,
                output_end=output_offset + overlap_end - start,
                operation=operation,
                source_ranges=source_ranges,
            )
        )
    return tuple(sliced)


def _slice_source_ranges(
    source_ranges: Sequence[SourceTextRange],
    *,
    start_offset: int,
    end_offset: int,
) -> tuple[SourceTextRange, ...]:
    result: list[SourceTextRange] = []
    cursor = 0
    for source in source_ranges:
        length = source.end_char - source.start_char
        local_start = max(start_offset, cursor)
        local_end = min(end_offset, cursor + length)
        if local_start < local_end:
            result.append(
                source.model_copy(
                    update={
                        "start_char": source.start_char + local_start - cursor,
                        "end_char": source.start_char + local_end - cursor,
                    }
                )
            )
        cursor += length
    if sum(item.end_char - item.start_char for item in result) != end_offset - start_offset:
        raise ValueError("mapping slice does not resolve to complete source ranges")
    return tuple(result)


def _merge_source_ranges(ranges: Sequence[SourceTextRange]) -> tuple[SourceTextRange, ...]:
    merged: list[SourceTextRange] = []
    for source in ranges:
        if (
            merged
            and merged[-1].source_leaf_id == source.source_leaf_id
            and merged[-1].source_element_id == source.source_element_id
            and merged[-1].end_char == source.start_char
        ):
            merged[-1] = merged[-1].model_copy(update={"end_char": source.end_char})
        else:
            merged.append(source)
    return tuple(merged)


def _build_mapped_artifact(
    *,
    text: str,
    mappings: tuple[TextMappingSegment, ...],
    source_bindings: tuple[LogicalParagraphSourceBinding, ...],
    generation_id: str,
    access_scope: tuple[str, ...],
    generator_type: str,
    profile: ParagraphChunkingProfile,
    structure: LogicalParagraphStructure,
    structure_digest: str,
    identity_inputs: Mapping[str, object],
    section_path: tuple[str, ...],
    child_representation_ids: tuple[str, ...] = (),
) -> RepresentationArtifact:
    mapping_digest = canonical_digest(
        [mapping.model_dump(mode="json") for mapping in mappings]
    )
    leaf_ids = tuple(
        dict.fromkeys(
            source.source_leaf_id for mapping in mappings for source in mapping.source_ranges
        )
    )
    element_ids = tuple(binding.element_id for binding in source_bindings)
    representation_identity = canonical_digest(
        {
            "generation_id": generation_id,
            "generator_type": generator_type,
            "content_digest": text_digest(text),
            "mapping_digest": mapping_digest,
            "profile_digest": profile.digest,
            "structure_digest": structure_digest,
            "source_leaf_ids": list(leaf_ids),
            "taint_access_scope": list(access_scope),
            "identity_inputs": dict(identity_inputs),
        }
    ).removeprefix("sha256:")[:48]
    reference = DerivedRepresentationRef(
        representation_id=f"representation:{generator_type}:{representation_identity}",
        generation_id=generation_id,
        kind=RepresentationKind.embedding_input,
        source_leaf_ids=list(leaf_ids),
        content_digest=text_digest(text),
        input_digest=canonical_digest(
            {
                "mapping_digest": mapping_digest,
                "source_leaf_ids": list(leaf_ids),
                "taint_access_scope": list(access_scope),
                "source_element_lengths": [
                    (binding.element_id, binding.text_length)
                    for binding in source_bindings
                ],
                "source_region_ids": list(
                    dict.fromkeys(
                        region_id
                        for binding in source_bindings
                        for region_id in binding.region_ids
                    )
                ),
                "page_indexes": sorted(
                    {binding.page_index for binding in source_bindings}
                ),
                "upstream_artifact_digests": list(
                    dict.fromkeys((structure.document_ir_digest, structure_digest))
                ),
            }
        ),
        generator_type=generator_type,
        generator_version=(PARAGRAPH_REPRESENTATION_VERSION if structure.prose_run_starts
                           else "super-rag-paragraph-representations.v1"),
        permitted_use=RepresentationUse.retrieval_only,
        modality=RepresentationModality.text,
        granularity=RepresentationGranularity.passage,
        taint_access_scope=list(access_scope),
        specification_digest=profile.digest,
    )
    return RepresentationArtifact(
        reference=reference,
        retrieval_text=text,
        text_mappings=mappings,
        mapping_digest=mapping_digest,
        source_element_ids=element_ids,
        source_element_lengths=tuple(
            (binding.element_id, binding.text_length) for binding in source_bindings
        ),
        source_region_ids=tuple(
            dict.fromkeys(
                region_id for binding in source_bindings for region_id in binding.region_ids
            )
        ),
        page_indexes=tuple(sorted({binding.page_index for binding in source_bindings})),
        section_path=section_path,
        upstream_artifact_digests=tuple(
            dict.fromkeys((structure.document_ir_digest, structure_digest))
        ),
        child_representation_ids=child_representation_ids,
    )


def _parent_groups(
    children: tuple[_ChildBuild, ...],
    *,
    profile: ParagraphChunkingProfile,
    boundaries: set[int],
) -> tuple[tuple[_ChildBuild, ...], ...]:
    groups: list[tuple[_ChildBuild, ...]] = []
    run: list[_ChildBuild] = []
    for index, child in enumerate(children):
        if child.piece.forced_split:
            if run:
                groups.extend(_partition_run(tuple(run), profile=profile))
                run = []
            groups.append((child,))
            continue
        if run and (
            index in boundaries or
            child.artifact.section_path != run[-1].artifact.section_path
            or child.piece.access_scope != run[-1].piece.access_scope
        ):
            groups.extend(_partition_run(tuple(run), profile=profile))
            run = []
        run.append(child)
    if run:
        groups.extend(_partition_run(tuple(run), profile=profile))
    return tuple(groups)


def _partition_run(
    children: tuple[_ChildBuild, ...],
    *,
    profile: ParagraphChunkingProfile,
) -> tuple[tuple[_ChildBuild, ...], ...]:
    count = len(children)
    best: list[tuple[float, int, tuple[int, ...]] | None] = [None] * (count + 1)
    best[count] = (0.0, 0, ())
    for start in range(count - 1, -1, -1):
        length = 0
        candidates: list[tuple[float, int, tuple[int, ...]]] = []
        for end in range(start, count):
            text = children[end].artifact.retrieval_text or ""
            length += len(text) + (2 if end > start else 0)
            if length > profile.hard_max_characters:
                break
            suffix = best[end + 1]
            if suffix is None:
                continue
            deviation = ((length - profile.target_characters) / profile.target_characters) ** 2
            candidates.append(
                (
                    deviation + suffix[0],
                    1 + suffix[1],
                    (end + 1, *suffix[2]),
                )
            )
        if not candidates:
            raise ValueError("paragraph child exceeds the parent hard character limit")
        best[start] = min(candidates, key=lambda item: (round(item[0], 12), item[1], item[2]))
    boundaries = best[0]
    if boundaries is None:
        raise ValueError("paragraph parent partition has no valid solution")
    result: list[tuple[_ChildBuild, ...]] = []
    start = 0
    for end in boundaries[2]:
        result.append(children[start:end])
        start = end
    return tuple(result)


def _build_parent_artifact(
    group: tuple[_ChildBuild, ...],
    *,
    generation_id: str,
    profile: ParagraphChunkingProfile,
    structure: LogicalParagraphStructure,
    structure_digest: str,
) -> RepresentationArtifact:
    text_parts: list[str] = []
    mappings: list[TextMappingSegment] = []
    cursor = 0
    bindings: list[LogicalParagraphSourceBinding] = []
    for index, child in enumerate(group):
        child_text = child.artifact.retrieval_text or ""
        if index:
            text_parts.append("\n\n")
            mappings.append(
                TextMappingSegment(
                    output_start=cursor,
                    output_end=cursor + 2,
                    operation=TextMappingOperation.inserted_separator,
                )
            )
            cursor += 2
        text_parts.append(child_text)
        mappings.extend(
            mapping.model_copy(
                update={
                    "output_start": mapping.output_start + cursor,
                    "output_end": mapping.output_end + cursor,
                }
            )
            for mapping in child.artifact.text_mappings
        )
        cursor += len(child_text)
        bindings.extend(child.piece.source_bindings)
    unique_bindings = tuple(
        {binding.element_id: binding for binding in bindings}.values()
    )
    return _build_mapped_artifact(
        text="".join(text_parts),
        mappings=tuple(mappings),
        source_bindings=unique_bindings,
        generation_id=generation_id,
        access_scope=group[0].piece.access_scope,
        generator_type="paragraph_parent",
        profile=profile,
        structure=structure,
        structure_digest=structure_digest,
        identity_inputs={
            "child_representation_ids": [
                child.artifact.reference.representation_id for child in group
            ]
        },
        section_path=group[0].artifact.section_path,
        child_representation_ids=tuple(
            child.artifact.reference.representation_id for child in group
        ),
    )


def _with_relationships(
    artifact: RepresentationArtifact,
    *,
    parent_representation_id: str | None = None,
    previous_representation_id: str | None = None,
    next_representation_id: str | None = None,
) -> RepresentationArtifact:
    return RepresentationArtifact.model_validate(
        artifact.model_dump(mode="json")
        | {
            "parent_representation_id": parent_representation_id,
            "previous_representation_id": previous_representation_id,
            "next_representation_id": next_representation_id,
        }
    )


def _adjacent_child_id(
    children: tuple[_ChildBuild, ...],
    index: int,
    direction: Literal[-1, 1],
    boundaries: set[int],
) -> str | None:
    other_index = index + direction
    if max(other_index, index) in boundaries or other_index < 0 or other_index >= len(children):
        return None
    current = children[index]
    other = children[other_index]
    if (
        current.artifact.section_path != other.artifact.section_path
        or current.piece.access_scope != other.piece.access_scope
    ):
        return None
    return other.artifact.reference.representation_id


def _adjacent_parent_id(
    parents: tuple[RepresentationArtifact, ...],
    index: int,
    direction: Literal[-1, 1],
    boundaries: set[int],
) -> str | None:
    other_index = index + direction
    if max(other_index, index) in boundaries or other_index < 0 or other_index >= len(parents):
        return None
    current = parents[index]
    other = parents[other_index]
    if (
        current.section_path != other.section_path
        or current.reference.taint_access_scope != other.reference.taint_access_scope
    ):
        return None
    return other.reference.representation_id


def normalize_paragraph_language(
    language: str | None,
    *,
    profile: ParagraphChunkingProfile,
) -> str | None:
    """Return the declared base language used in paragraph identities."""
    if language is None:
        return None
    normalized = language.strip().casefold().split("-", 1)[0]
    if (
        normalized not in profile.registered_languages
        and normalized not in _LANGUAGE_NEUTRAL_DECLARATIONS
    ):
        raise UnsupportedParagraphLanguageError(
            f"declared language {language!r} has no registered language profile"
        )
    return normalized


def _has_registered_sentence_language(
    paragraph: LogicalParagraph,
    *,
    declared_language: str | None,
    profile: ParagraphChunkingProfile,
) -> bool:
    if declared_language is not None:
        return declared_language in profile.registered_languages
    normalized_languages = {
        language.casefold().split("-", 1)[0] for language in paragraph.languages
    }
    return (
        not paragraph.has_unknown_language
        and len(normalized_languages) == 1
        and normalized_languages.issubset(profile.registered_languages)
    )


def _bundle_identity(
    *,
    generation_id: str,
    paragraph_structure_id: str,
    paragraph_structure_digest: str,
    document_ir_digest: str,
    profile_id: str,
    profile_digest: str,
    declared_language: str | None,
    children: Sequence[RepresentationArtifact],
    parents: Sequence[RepresentationArtifact],
    statistics: ParagraphRepresentationStatistics,
) -> str:
    payload = {
        "generation_id": generation_id,
        "paragraph_structure_id": paragraph_structure_id,
        "paragraph_structure_digest": paragraph_structure_digest,
        "document_ir_digest": document_ir_digest,
        "profile_id": profile_id,
        "profile_digest": profile_digest,
        "declared_language": declared_language,
        "children": [child.model_dump(mode="json") for child in children],
        "parents": [parent.model_dump(mode="json") for parent in parents],
        "statistics": statistics.model_dump(mode="json"),
    }
    if any(artifact.reference.decoding_settings for artifact in (*children, *parents)):
        # Free-form keys require normalization before sorting and collision checks.
        return canonical_digest(payload).removeprefix("sha256:")[:48]
    # All remaining object keys are fixed ASCII model fields. Already-normalized
    # JSON needs no recursive normalization. Do not normalize encoded JSON:
    # combining marks can otherwise compose with letters in control escapes.
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ) + "\n"
    if not unicodedata.is_normalized("NFC", encoded):
        return canonical_digest(payload).removeprefix("sha256:")[:48]
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:48]


__all__ = [
    "PARAGRAPH_REPRESENTATION_VERSION",
    "ParagraphChunkingProfile",
    "ParagraphRepresentationBundle",
    "ParagraphRepresentationStatistics",
    "UnsupportedParagraphLanguageError",
    "build_paragraph_representations",
    "resolve_representation_range",
]
