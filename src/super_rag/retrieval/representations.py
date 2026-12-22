"""Reversible derived representations, normalized retrieval lanes, and fusion."""

from __future__ import annotations

import hashlib
import math
from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.contracts import (
    DerivedRepresentationRef,
    RepresentationGranularity,
    RepresentationKind,
    RepresentationModality,
    RepresentationUse,
    RetrievalLane,
    canonical_digest,
    text_digest,
)
from super_rag.text_mapping import TextMappingSegment, validate_text_mapping


class ComponentAdmission(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    component_id: str = Field(min_length=1, max_length=300)
    version: str = Field(min_length=1, max_length=200)
    licence: str = Field(min_length=1, max_length=200)
    no_fee: bool
    approved_source_classes: frozenset[str]
    approved: bool
    review_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


class RepresentationSource(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    generation_id: str = Field(min_length=1, max_length=200)
    source_leaf_id: str = Field(min_length=1, max_length=300)
    document_title: str = Field(min_length=1, max_length=2_000)
    heading_path: tuple[str, ...] = ()
    source_text: str = Field(min_length=1, max_length=1_000_000)
    access_scope: tuple[str, ...] = Field(min_length=1, max_length=100)


class RepresentationArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    reference: DerivedRepresentationRef
    retrieval_text: str | None = Field(default=None, max_length=1_100_000)
    vector: tuple[float, ...] = Field(default_factory=tuple, max_length=16_384)
    text_mappings: tuple[TextMappingSegment, ...] = Field(
        default_factory=tuple, max_length=1_000_000
    )
    mapping_digest: str | None = Field(
        default=None, pattern=r"^sha256:[0-9a-f]{64}$"
    )
    source_element_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=100_000)
    source_element_lengths: tuple[tuple[str, int], ...] = Field(
        default_factory=tuple, max_length=100_000
    )
    source_region_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=100_000)
    page_indexes: tuple[int, ...] = Field(default_factory=tuple, max_length=100_000)
    section_path: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    upstream_artifact_digests: tuple[str, ...] = Field(
        default_factory=tuple, max_length=100
    )
    parent_representation_id: str | None = Field(default=None, max_length=300)
    child_representation_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=10_000)
    previous_representation_id: str | None = Field(default=None, max_length=300)
    next_representation_id: str | None = Field(default=None, max_length=300)

    @model_validator(mode="after")
    def _content_matches_reference(self) -> RepresentationArtifact:
        if self.retrieval_text is None and not self.vector:
            raise ValueError("a representation artifact requires text or a vector")
        material: object
        if self.retrieval_text is not None:
            material = self.retrieval_text
            digest = text_digest(self.retrieval_text)
        else:
            material = list(self.vector)
            digest = canonical_digest(material)
        if digest != self.reference.content_digest:
            raise ValueError("representation content digest does not match its material")
        if self.text_mappings:
            if self.retrieval_text is None:
                raise ValueError("mapped representations require retrieval text")
            validate_text_mapping(self.retrieval_text, self.text_mappings)
            mapping_digest = canonical_digest(
                [mapping.model_dump(mode="json") for mapping in self.text_mappings]
            )
            if self.mapping_digest != mapping_digest:
                raise ValueError("representation mapping digest does not match its mappings")
            mapped_leaf_ids = tuple(
                dict.fromkeys(
                    source.source_leaf_id
                    for mapping in self.text_mappings
                    for source in mapping.source_ranges
                )
            )
            if mapped_leaf_ids != tuple(self.reference.source_leaf_ids):
                raise ValueError("representation mappings do not close over source leaves")
            mapped_element_ids = tuple(
                dict.fromkeys(
                    source.source_element_id
                    for mapping in self.text_mappings
                    for source in mapping.source_ranges
                )
            )
            if mapped_element_ids != self.source_element_ids:
                raise ValueError("representation mappings do not close over source elements")
            if tuple(element_id for element_id, _ in self.source_element_lengths) != (
                self.source_element_ids
            ):
                raise ValueError("representation source lengths do not close over elements")
            length_by_element = dict(self.source_element_lengths)
            if any(length <= 0 for length in length_by_element.values()) or any(
                source.end_char > length_by_element[source.source_element_id]
                for mapping in self.text_mappings
                for source in mapping.source_ranges
            ):
                raise ValueError("representation mapping exceeds its source element")
            if not self.upstream_artifact_digests:
                raise ValueError("mapped representations require upstream artifact digests")
            expected_input_digest = canonical_digest(
                {
                    "mapping_digest": mapping_digest,
                    "source_leaf_ids": self.reference.source_leaf_ids,
                    "taint_access_scope": self.reference.taint_access_scope,
                    "source_element_lengths": self.source_element_lengths,
                    "source_region_ids": self.source_region_ids,
                    "page_indexes": self.page_indexes,
                    "upstream_artifact_digests": self.upstream_artifact_digests,
                }
            )
            if self.reference.input_digest != expected_input_digest:
                raise ValueError("representation input digest does not bind its mapped lineage")
        elif self.mapping_digest is not None:
            raise ValueError("a representation mapping digest requires mappings")
        if list(self.page_indexes) != sorted(set(self.page_indexes)):
            raise ValueError("representation page indexes must be ordered and unique")
        for digest_value in self.upstream_artifact_digests:
            if len(digest_value) != 71 or not digest_value.startswith("sha256:"):
                raise ValueError("representation upstream artifact digest is malformed")
            try:
                int(digest_value.removeprefix("sha256:"), 16)
            except ValueError as exc:
                raise ValueError("representation upstream artifact digest is malformed") from exc
        relationship_ids = (
            *((self.parent_representation_id,) if self.parent_representation_id else ()),
            *self.child_representation_ids,
            *((self.previous_representation_id,) if self.previous_representation_id else ()),
            *((self.next_representation_id,) if self.next_representation_id else ()),
        )
        if self.reference.representation_id in relationship_ids:
            raise ValueError("a representation cannot relate to itself")
        if len(self.child_representation_ids) != len(set(self.child_representation_ids)):
            raise ValueError("child representation IDs must be unique")
        return self


class VisualRenderingSpecification(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_page_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    crop_box: tuple[float, float, float, float]
    media_box: tuple[float, float, float, float]
    dpi: int = Field(ge=36, le=1_200)
    colour_space: str = Field(min_length=1, max_length=100)
    rotation_degrees: int = Field(ge=0, le=359)
    renderer: str = Field(min_length=1, max_length=200)
    renderer_version: str = Field(min_length=1, max_length=200)
    pixel_width: int = Field(ge=1, le=100_000)
    pixel_height: int = Field(ge=1, le=100_000)

    @model_validator(mode="after")
    def _crop_is_valid(self) -> VisualRenderingSpecification:
        x0, y0, x1, y1 = self.crop_box
        mx0, my0, mx1, my1 = self.media_box
        if not (x0 < x1 and y0 < y1 and mx0 < mx1 and my0 < my1):
            raise ValueError("render boxes must have positive area")
        if not (mx0 <= x0 < x1 <= mx1 and my0 <= y0 < y1 <= my1):
            raise ValueError("the visual crop must lie within the media box")
        return self


class StructuredTableUnit(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    table_id: str = Field(min_length=1, max_length=300)
    source_leaf_id: str = Field(min_length=1, max_length=300)
    cell_id: str = Field(min_length=1, max_length=300)
    value: str = Field(min_length=1, max_length=50_000)
    row_headers: tuple[str, ...] = Field(min_length=1, max_length=100)
    column_headers: tuple[str, ...] = Field(min_length=1, max_length=100)
    spanning_cell_ids: tuple[str, ...] = ()
    footnotes: tuple[str, ...] = ()
    caption: str | None = Field(default=None, max_length=20_000)

    @property
    def retrieval_text(self) -> str:
        parts = [
            f"Table: {self.table_id}",
            f"Row: {' | '.join(self.row_headers)}",
            f"Column: {' | '.join(self.column_headers)}",
            f"Value: {self.value}",
        ]
        if self.caption:
            parts.append(f"Caption: {self.caption}")
        if self.footnotes:
            parts.append(f"Footnotes: {' | '.join(self.footnotes)}")
        return "\n".join(parts)


class LaneHit(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    hit_id: str = Field(min_length=1, max_length=300)
    generation_id: str = Field(min_length=1, max_length=200)
    lane: RetrievalLane
    representation_id: str = Field(min_length=1, max_length=300)
    source_leaf_ids: tuple[str, ...] = Field(min_length=1, max_length=500)
    rank: int = Field(ge=1)
    raw_score: float | None = Field(default=None, allow_inf_nan=False)
    source_access_scope: tuple[str, ...] = Field(min_length=1, max_length=100)


class RetrievalLaneProvider(Protocol):
    lane: RetrievalLane

    def retrieve(self, query: str, *, generation_id: str, depth: int) -> tuple[LaneHit, ...]: ...


class FusedSourceCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_leaf_id: str = Field(min_length=1, max_length=300)
    generation_id: str = Field(min_length=1, max_length=200)
    fused_score: float = Field(gt=0, allow_inf_nan=False)
    lane_attribution: tuple[RetrievalLane, ...]
    representation_ids: tuple[str, ...]
    contributing_hit_ids: tuple[str, ...]
    source_access_scope: tuple[str, ...]


class CandidateSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    candidate_pool_depth: int = Field(ge=1)
    final_evidence_depth: int = Field(ge=1)
    candidate_pool: tuple[FusedSourceCandidate, ...]
    final_evidence_candidates: tuple[FusedSourceCandidate, ...]

    @model_validator(mode="after")
    def _selection_is_bounded(self) -> CandidateSelection:
        if self.final_evidence_depth > self.candidate_pool_depth:
            raise ValueError("final evidence depth cannot exceed candidate-pool depth")
        if len(self.candidate_pool) > self.candidate_pool_depth:
            raise ValueError("candidate pool exceeds its declared depth")
        if len(self.final_evidence_candidates) > self.final_evidence_depth:
            raise ValueError("final evidence candidates exceed their declared depth")
        pool_ids = {item.source_leaf_id for item in self.candidate_pool}
        if not all(item.source_leaf_id in pool_ids for item in self.final_evidence_candidates):
            raise ValueError("final evidence candidates must come from the candidate pool")
        return self


class QuestionClass(StrEnum):
    direct = "direct"
    relational = "relational"
    numeric = "numeric"
    visual = "visual"
    tabular = "tabular"


class RepresentationPromotionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    record_id: str = Field(min_length=1, max_length=300)
    representation_kind: RepresentationKind
    modality: RepresentationModality
    source_class: str = Field(min_length=1, max_length=200)
    question_class: QuestionClass
    baseline_recall: float = Field(ge=0, le=1)
    candidate_recall: float = Field(ge=0, le=1)
    baseline_hard_failures: int = Field(ge=0)
    candidate_hard_failures: int = Field(ge=0)
    minimum_improvement: float = Field(default=0.0, ge=0, le=1)
    promoted: bool
    reasons: tuple[str, ...]

    @model_validator(mode="after")
    def _decision_matches_metrics(self) -> RepresentationPromotionRecord:
        eligible = (
            self.candidate_recall - self.baseline_recall >= self.minimum_improvement
            and self.candidate_hard_failures <= self.baseline_hard_failures
        )
        if self.promoted != eligible:
            raise ValueError("representation promotion contradicts its frozen metrics")
        if not self.reasons:
            raise ValueError("a representation promotion record requires reasons")
        return self


def build_text_representations(
    source: RepresentationSource,
    *,
    include_contextual_prefix: bool = True,
    include_late_chunk: bool = True,
    vector_dimensions: int = 128,
) -> tuple[RepresentationArtifact, ...]:
    artifacts = [
        _text_artifact(
            source,
            kind=RepresentationKind.embedding_input,
            generator_type="source_leaf_text",
            content=source.source_text,
            use=RepresentationUse.retrieval_only,
            granularity=RepresentationGranularity.passage,
        )
    ]
    if include_contextual_prefix:
        prefix = " > ".join((source.document_title, *source.heading_path))
        content = f"{prefix}\n\n{source.source_text}" if prefix else source.source_text
        artifacts.append(
            _text_artifact(
                source,
                kind=RepresentationKind.contextual_text,
                generator_type="deterministic_heading_prefix",
                content=content,
                use=RepresentationUse.routing_only,
                granularity=RepresentationGranularity.passage,
            )
        )
    if include_late_chunk:
        vector = _feature_hash_vector(
            f"{source.document_title}\n{' > '.join(source.heading_path)}\n{source.source_text}",
            dimensions=vector_dimensions,
        )
        artifacts.append(
            _vector_artifact(
                source,
                kind=RepresentationKind.late_chunk,
                generator_type="deterministic_document_context_feature_hash",
                vector=vector,
                modality=RepresentationModality.text,
                granularity=RepresentationGranularity.passage,
                specification={"dimensions": vector_dimensions, "normalization": "l2"},
            )
        )
    return tuple(artifacts)


def build_visual_representation(
    *,
    generation_id: str,
    source_leaf_id: str,
    source_class: str,
    access_scope: tuple[str, ...],
    rendered_pixels: bytes,
    rendering: VisualRenderingSpecification,
    component: ComponentAdmission,
    dimensions: int = 128,
) -> RepresentationArtifact:
    if not component.approved or not component.no_fee:
        raise ValueError("visual embedding component is not approved for no-fee use")
    if source_class not in component.approved_source_classes:
        raise ValueError("visual embedding component is not approved for this source class")
    if not rendered_pixels:
        raise ValueError("visual representation requires rendered pixel bytes")
    input_digest = f"sha256:{hashlib.sha256(rendered_pixels).hexdigest()}"
    vector = _byte_feature_vector(rendered_pixels, dimensions=dimensions)
    specification = {
        "rendering": rendering.model_dump(mode="json"),
        "component_id": component.component_id,
        "component_version": component.version,
        "dimensions": dimensions,
    }
    return _standalone_vector_artifact(
        generation_id=generation_id,
        source_leaf_id=source_leaf_id,
        access_scope=access_scope,
        input_digest=input_digest,
        kind=RepresentationKind.visual,
        generator_type=component.component_id,
        generator_version=component.version,
        vector=vector,
        modality=RepresentationModality.visual_region,
        granularity=RepresentationGranularity.region,
        specification=specification,
    )


def fuse_reciprocal_rank(
    lane_hits: tuple[LaneHit, ...] | list[LaneHit],
    *,
    rank_constant: int = 60,
) -> tuple[FusedSourceCandidate, ...]:
    if rank_constant < 1:
        raise ValueError("reciprocal-rank constant must be positive")
    hits = tuple(lane_hits)
    if not hits:
        return ()
    generation_ids = {hit.generation_id for hit in hits}
    if len(generation_ids) != 1:
        raise ValueError("lane fusion cannot mix corpus generations")
    lane_ranks: dict[RetrievalLane, list[int]] = {}
    for hit in hits:
        lane_ranks.setdefault(hit.lane, []).append(hit.rank)
    for lane, ranks in lane_ranks.items():
        if len(ranks) != len(set(ranks)):
            raise ValueError(f"lane {lane.value} contains duplicate ranks")
    by_leaf: dict[str, list[LaneHit]] = {}
    for hit in hits:
        for leaf_id in hit.source_leaf_ids:
            by_leaf.setdefault(leaf_id, []).append(hit)
    fused: list[FusedSourceCandidate] = []
    for leaf_id, contributions in by_leaf.items():
        scopes = {tuple(hit.source_access_scope) for hit in contributions}
        if len(scopes) != 1:
            raise ValueError("derived hits disagree on source access scope")
        score = sum(1.0 / (rank_constant + hit.rank) for hit in contributions)
        fused.append(
            FusedSourceCandidate(
                source_leaf_id=leaf_id,
                generation_id=contributions[0].generation_id,
                fused_score=score,
                lane_attribution=tuple(sorted({hit.lane for hit in contributions}, key=str)),
                representation_ids=tuple(sorted({hit.representation_id for hit in contributions})),
                contributing_hit_ids=tuple(sorted(hit.hit_id for hit in contributions)),
                source_access_scope=next(iter(scopes)),
            )
        )
    return tuple(sorted(fused, key=lambda item: (-item.fused_score, item.source_leaf_id)))


def resolve_and_select_candidates(
    *,
    lane_hits: tuple[LaneHit, ...] | list[LaneHit],
    representations: tuple[DerivedRepresentationRef, ...] | list[DerivedRepresentationRef],
    candidate_pool_depth: int,
    final_evidence_depth: int,
    rank_constant: int = 60,
) -> CandidateSelection:
    if candidate_pool_depth < 1 or final_evidence_depth < 1:
        raise ValueError("candidate and evidence depths must be positive")
    references = {item.representation_id: item for item in representations}
    if len(references) != len(representations):
        raise ValueError("representation registry contains duplicate IDs")
    for hit in lane_hits:
        reference = references.get(hit.representation_id)
        if reference is None:
            raise ValueError(f"lane hit has no registered representation: {hit.hit_id}")
        if hit.generation_id != reference.generation_id:
            raise ValueError("lane hit and representation belong to different generations")
        if set(hit.source_leaf_ids) != set(reference.source_leaf_ids):
            raise ValueError("lane hit does not resolve to the representation source leaves")
        if tuple(reference.taint_access_scope) != hit.source_access_scope:
            raise ValueError("lane hit changed the representation access scope")
    fused = fuse_reciprocal_rank(lane_hits, rank_constant=rank_constant)
    pool = fused[:candidate_pool_depth]
    final = pool[:final_evidence_depth]
    return CandidateSelection(
        candidate_pool_depth=candidate_pool_depth,
        final_evidence_depth=final_evidence_depth,
        candidate_pool=pool,
        final_evidence_candidates=final,
    )


def validate_routing_lanes(lanes: frozenset[RetrievalLane]) -> None:
    if RetrievalLane.lexical not in lanes:
        raise ValueError("every routing policy must retain lexical retrieval")


def decide_representation_promotion(
    *,
    record_id: str,
    representation_kind: RepresentationKind,
    modality: RepresentationModality,
    source_class: str,
    question_class: QuestionClass,
    baseline_recall: float,
    candidate_recall: float,
    baseline_hard_failures: int,
    candidate_hard_failures: int,
    minimum_improvement: float,
) -> RepresentationPromotionRecord:
    improved = candidate_recall - baseline_recall >= minimum_improvement
    safe = candidate_hard_failures <= baseline_hard_failures
    reasons = (
        f"recall_delta={candidate_recall - baseline_recall:.6f}",
        f"hard_failure_delta={candidate_hard_failures - baseline_hard_failures}",
    )
    return RepresentationPromotionRecord(
        record_id=record_id,
        representation_kind=representation_kind,
        modality=modality,
        source_class=source_class,
        question_class=question_class,
        baseline_recall=baseline_recall,
        candidate_recall=candidate_recall,
        baseline_hard_failures=baseline_hard_failures,
        candidate_hard_failures=candidate_hard_failures,
        minimum_improvement=minimum_improvement,
        promoted=improved and safe,
        reasons=reasons,
    )


def _text_artifact(
    source: RepresentationSource,
    *,
    kind: RepresentationKind,
    generator_type: str,
    content: str,
    use: RepresentationUse,
    granularity: RepresentationGranularity,
) -> RepresentationArtifact:
    specification = {
        "generator_type": generator_type,
        "generator_version": "v1",
        "normalization": "NFC",
    }
    identity = canonical_digest(
        {
            "generation_id": source.generation_id,
            "source_leaf_id": source.source_leaf_id,
            "kind": kind.value,
            "specification": specification,
        }
    ).removeprefix("sha256:")[:32]
    reference = DerivedRepresentationRef(
        representation_id=f"representation:{identity}",
        generation_id=source.generation_id,
        kind=kind,
        source_leaf_ids=[source.source_leaf_id],
        content_digest=text_digest(content),
        input_digest=text_digest(source.source_text),
        generator_type=generator_type,
        generator_version="v1",
        permitted_use=use,
        modality=RepresentationModality.text,
        granularity=granularity,
        taint_access_scope=list(source.access_scope),
        specification_digest=canonical_digest(specification),
    )
    return RepresentationArtifact(reference=reference, retrieval_text=content)


def _vector_artifact(
    source: RepresentationSource,
    *,
    kind: RepresentationKind,
    generator_type: str,
    vector: tuple[float, ...],
    modality: RepresentationModality,
    granularity: RepresentationGranularity,
    specification: dict[str, object],
) -> RepresentationArtifact:
    return _standalone_vector_artifact(
        generation_id=source.generation_id,
        source_leaf_id=source.source_leaf_id,
        access_scope=source.access_scope,
        input_digest=text_digest(source.source_text),
        kind=kind,
        generator_type=generator_type,
        generator_version="v1",
        vector=vector,
        modality=modality,
        granularity=granularity,
        specification=specification,
    )


def _standalone_vector_artifact(
    *,
    generation_id: str,
    source_leaf_id: str,
    access_scope: tuple[str, ...],
    input_digest: str,
    kind: RepresentationKind,
    generator_type: str,
    generator_version: str,
    vector: tuple[float, ...],
    modality: RepresentationModality,
    granularity: RepresentationGranularity,
    specification: dict[str, object],
) -> RepresentationArtifact:
    specification_digest = canonical_digest(specification)
    identity = canonical_digest(
        {
            "generation_id": generation_id,
            "source_leaf_id": source_leaf_id,
            "kind": kind.value,
            "input_digest": input_digest,
            "specification_digest": specification_digest,
        }
    ).removeprefix("sha256:")[:32]
    reference = DerivedRepresentationRef(
        representation_id=f"representation:{identity}",
        generation_id=generation_id,
        kind=kind,
        source_leaf_ids=[source_leaf_id],
        content_digest=canonical_digest(list(vector)),
        input_digest=input_digest,
        generator_type=generator_type,
        generator_version=generator_version,
        permitted_use=RepresentationUse.retrieval_only,
        modality=modality,
        granularity=granularity,
        taint_access_scope=list(access_scope),
        specification_digest=specification_digest,
    )
    return RepresentationArtifact(reference=reference, vector=vector)


def _feature_hash_vector(text: str, *, dimensions: int) -> tuple[float, ...]:
    if dimensions < 8 or dimensions > 16_384:
        raise ValueError("feature-hash vector dimensions must be between 8 and 16384")
    values = [0.0] * dimensions
    tokens = text.casefold().split()
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dimensions
        sign = 1.0 if digest[4] & 1 else -1.0
        values[index] += sign
    norm = math.sqrt(sum(value * value for value in values))
    if norm:
        values = [value / norm for value in values]
    return tuple(values)


def _byte_feature_vector(data: bytes, *, dimensions: int) -> tuple[float, ...]:
    if dimensions < 8 or dimensions > 16_384:
        raise ValueError("visual vector dimensions must be between 8 and 16384")
    values = [0.0] * dimensions
    for index, value in enumerate(data):
        bucket = (index * 257 + value) % dimensions
        values[bucket] += (value - 127.5) / 127.5
    norm = math.sqrt(sum(value * value for value in values))
    if norm:
        values = [value / norm for value in values]
    return tuple(values)


__all__ = [
    "CandidateSelection",
    "ComponentAdmission",
    "FusedSourceCandidate",
    "LaneHit",
    "QuestionClass",
    "RepresentationArtifact",
    "RepresentationPromotionRecord",
    "RepresentationSource",
    "RetrievalLaneProvider",
    "StructuredTableUnit",
    "VisualRenderingSpecification",
    "build_text_representations",
    "build_visual_representation",
    "decide_representation_promotion",
    "fuse_reciprocal_rank",
    "resolve_and_select_candidates",
    "validate_routing_lanes",
]
