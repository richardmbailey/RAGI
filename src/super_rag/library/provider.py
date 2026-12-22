"""Retrieval and source rehydration over an active local library snapshot."""

from __future__ import annotations

import json
import re
from collections import OrderedDict
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from enum import StrEnum
from functools import partial
from math import isfinite
from pathlib import Path
from threading import Event, Lock
from time import perf_counter_ns
from typing import Literal, Protocol, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.ingestion.paragraphs import (
    PARAGRAPH_RECONSTRUCTION_V3_VERSION,
    PARAGRAPH_RECONSTRUCTION_V4_VERSION,
)
from super_rag.ingestion.preparation import PdfOriginalFallbackReceipt
from super_rag.ingestion.reading_order import continues_unfinished_text
from super_rag.library.contracts import CorpusSnapshot, ParagraphArtifactRef, StoredDocument
from super_rag.library.figure_assets import ResolvedFigureAsset
from super_rag.library.figure_captions import (
    CaptionMatch,
    FigureCaption,
    match_captions,
    numbered_targets,
    requests_figure,
)
from super_rag.library.marker_references import (
    MARKER_TABLE_REFERENCE_GENERATOR,
    marker_table_reference_representations,
)
from super_rag.library.table_routing import RetainedTableCompositeGuard
from super_rag.retrieval.admission import AccessClass, SourcePolicyRecord
from super_rag.retrieval.answer_detail import AdaptiveContextMode
from super_rag.retrieval.claim_verification import ClaimEvidence
from super_rag.retrieval.contracts import (
    DocumentRetrievalScope,
    ExtractionAssurance,
    GenerationRef,
    QuestionRequirementPlan,
    SourceLeafRef,
    canonical_digest,
    text_digest,
)
from super_rag.retrieval.evidence_recovery import (
    EvidenceRecoverySelection,
    RetrievalPoolCandidate,
    RetrievalProfileKind,
    RetrievalQueryLane,
    RetrievalQueryPlan,
    candidate_pool_digest,
    canonical_candidate_pool,
    fuse_retrieval_query_lanes,
)
from super_rag.retrieval.file_backed_representations import (
    FileBackedRepresentationCatalogue,
)
from super_rag.retrieval.internal_reference_contracts import (
    DocumentInternalReferenceObservation,
    ReferenceCandidateMethod,
    ReferenceDirection,
    ReferenceLimitation,
    ReferenceMentionSpan,
    ReferenceResolutionDecision,
    ReferenceResolutionRequest,
    ReferenceTargetAnchor,
    ReferenceTargetCandidate,
    ReferenceTargetKind,
    ReferenceTraversalMode,
    ReferenceTraversalPolicy,
    ReferenceTraversalRecord,
    ReferenceUnresolvedReason,
    SemanticReferenceProposal,
)
from super_rag.retrieval.internal_reference_store import (
    InternalReferenceArtifactStore,
    OpenInternalReferenceArtifact,
)
from super_rag.retrieval.learned_dense import DenseQueryLane, InMemoryLearnedDenseIndex
from super_rag.retrieval.learned_fusion import FusedRetrievalWave, fuse_learned_retrieval_wave
from super_rag.retrieval.learned_fusion_diagnostics import (
    RetrievalFusionDiagnosticCollector,
    RetrievalFusionWaveDiagnostic,
    RetrievalLaneQueryDigest,
)
from super_rag.retrieval.learned_profiles import QWEN3_RERANKER_4B_CLEAN_MODEL
from super_rag.retrieval.learned_retrieval_contracts import (
    DenseLaneObservation,
    DenseQueryVectorBatch,
    DenseQueryVectorScope,
    DenseQueryVectorUseObservation,
    EmbeddingProvider,
    FusedRetrievalHit,
    FusionKind,
    FusionMethodWeight,
    FusionProfile,
    LearnedRetrievalFailureCode,
    RerankerKind,
    RerankerObservation,
    RerankerProfile,
    RetrievalMethod,
)
from super_rag.retrieval.local_index import (
    RAGI_BM25_CONFIGURATION,
    RAGI_PARAGRAPH_BM25_CONFIGURATION,
    RAGI_PARAGRAPH_ENGLISH_MORPHOLOGY_CONFIGURATION,
    RAGI_TABLE_ROUTING_CONFIGURATION,
    REFERENCE_BM25_CONFIGURATION,
    IndexDocumentKind,
    IndexedLeaf,
    LexicalIndexConfiguration,
    LexicalTokenization,
    LocalDenseIndex,
    LocalIndexDocument,
    LocalIndexDocumentLexicalIndex,
    LocalIndexDocumentReceipt,
    LocalIndexDocumentSearchHit,
    LocalIndexKind,
    LocalLexicalIndex,
    LocalSearchHit,
    representation_index_document,
)
from super_rag.retrieval.local_reranker import (
    LocalRerankerModelProfile,
    LocalRerankerProvider,
    rerank_fused_pool,
)
from super_rag.retrieval.ollama_embedding import EmbeddingProviderError
from super_rag.retrieval.paragraph_chunking import (
    PARAGRAPH_REPRESENTATION_VERSION,
    ParagraphRepresentationBundle,
)
from super_rag.retrieval.persistent_lexical import (
    PERSISTENT_PARAGRAPH_BM25_IMPLEMENTATION_ID,
    PersistentLexicalStatus,
    PersistentLocalIndexDocumentLexicalIndex,
)
from super_rag.retrieval.query_planning import (
    blocked_retrieval_requirement_ids,
    retrieval_query_plan_from_requirements,
)
from super_rag.retrieval.reference_following import (
    InMemoryReferenceFollower,
    RecordedReferenceSemanticProvider,
    RecordedTargetPassageSelector,
    ReferenceFollowResult,
    ReferenceTargetPassage,
)
from super_rag.retrieval.representations import RepresentationArtifact
from super_rag.retrieval.source_quota import select_conservative_named_source_quotas
from super_rag.retrieval.structural_context import (
    StructuralContextRecoveryPolicy,
    StructuralContextRecoveryRecord,
    StructuralContextRecoveryRequest,
    build_structural_context_envelopes,
    resolve_structural_neighbours,
)
from super_rag.retrieval.table_identifiers import (
    is_table_title,
    leading_table_label,
    table_reference_ids,
)
from super_rag.runner import RetrievalObservation
from super_rag.runtime.progress import (
    QuestionProgressCallback,
    QuestionProgressStage,
    QuestionProgressStatus,
    report_question_progress,
)
from super_rag.text_mapping import should_remove_visual_line_hyphen
from super_rag.wiki.retrieval import CurrentSourceState

RETRIEVAL_EVIDENCE_RECONSTRUCTION_VERSION = "visual-line-evidence.v1"
_RECONSTRUCTABLE_TEXT_MODALITIES = frozenset({"paragraph", "text"})
_RAW_FIGURE_ORIGIN_MODALITIES = _RECONSTRUCTABLE_TEXT_MODALITIES | {"list_item"}
_DIRECT_STRUCTURED_EVIDENCE_MODALITIES = frozenset(
    {"formula", "heading", "list_item", "reference", "table_cell"}
)
_STRUCTURAL_SECTION_NAMES = frozenset(
    {"bibliography", "contents", "index", "references", "table of contents"}
)
_MAX_RECONSTRUCTED_EVIDENCE_CHARS = 8_000
_MAX_RECONSTRUCTED_LINE_COUNT = 24
_MAX_EXPLICIT_TABLE_COMPOSITE_LEAVES = 24
_MAX_RAW_FIGURE_CITING_EXCERPT_CHARS = 800
_MAX_RAW_FIGURE_ORIGINS_PER_IDENTITY = 256
_MAX_RAW_FIGURE_TRACE_IDENTITIES = 128
_MAX_RAW_FIGURE_TRACE_ORIGINS_PER_IDENTITY = 4
_MAX_RAW_FIGURE_TRACE_SOURCE_LEAF_IDS = 8
_MAX_CAPTION_DISCOVERY_IDENTITIES_PER_WAVE = 32
_MAX_CAPTION_DISCOVERY_IDENTITIES_PER_QUESTION = 128
_MAX_CAPTION_DISCOVERY_ORIGINS_PER_IDENTITY = 8
_MAX_CAPTION_DISCOVERY_QUERY_LANES_PER_WAVE = 32
_MAX_CAPTION_DISCOVERY_DOCUMENTS_PER_WAVE = 128
_MAX_CAPTION_DISCOVERY_CAPTIONS_PER_WAVE = 512
_EXPLICIT_FIGURE_REFERENCE = re.compile(
    r"\bfig(?:ure)?s?\.?\s+(\d+(?:\.\d+)*(?:[a-z])?)\b",
    flags=re.IGNORECASE,
)
_FIGURE_CAPTION_LABEL = re.compile(
    r"^\s*fig(?:ure)?\.?\s+(\d+(?:\.\d+)*(?:[a-z])?)\b",
    flags=re.IGNORECASE,
)
_SHA256_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
_FIGURE_LIST_CONTINUATION = re.compile(
    r"\s*(?:,\s*(?:(?:and|or)\s+)?|\b(?:and|or)\s+|&\s*)"
    r"(\d+(?:\.\d+)*(?:[a-z])?)\b",
    flags=re.IGNORECASE,
)


def _explicit_figure_reference_occurrences(text: str) -> tuple[tuple[str, int, int], ...]:
    """Return each explicit label and its source span, including list continuations."""
    occurrences: list[tuple[str, int, int]] = []
    for match in _EXPLICIT_FIGURE_REFERENCE.finditer(text):
        start, end = match.span(1)
        occurrences.append((match.group(1), start, end))
        position = match.end()
        while continuation := _FIGURE_LIST_CONTINUATION.match(text, position):
            start, end = continuation.span(1)
            occurrences.append((continuation.group(1), start, end))
            position = continuation.end()
    return tuple(occurrences)


def _explicit_figure_reference_labels(text: str) -> tuple[str, ...]:
    """Return distinct printed figure labels named explicitly in text."""
    labels = [label for label, _start, _end in _explicit_figure_reference_occurrences(text)]
    return tuple(dict.fromkeys(labels))


@dataclass(frozen=True)
class RawFigureReferenceOrigin:
    """One raw hit's provenance and bounded prose context for a figure citation."""

    retrieval_wave: int
    lane_id: str
    method: RetrievalMethod
    native_rank: int
    native_score: float
    index_document_id: str
    representation_id: str
    parent_representation_id: str
    source_leaf_ids: tuple[str, ...]
    citing_excerpt: str
    source_leaves: tuple[SourceLeafRef, ...] = field(default=(), compare=False, repr=False)


@dataclass(frozen=True)
class RawFigureReferenceMention:
    """A document-local figure label with all of its raw retrieval origins."""

    generation_id: str
    document_id: str
    printed_label: str
    normalized_label: str
    origins: tuple[RawFigureReferenceOrigin, ...]
    omitted_origin_count: int = 0


@dataclass(frozen=True)
class CaptionDiscoveryOrigin:
    """One planned-query hit on an authenticated caption, not a parent citation."""

    retrieval_wave: int
    lane_id: str
    method: RetrievalMethod
    native_rank: int
    native_score: float
    query_digest: str
    generation_id: str
    document_id: str
    document_raw_digest: str
    printed_label: str
    normalized_label: str
    caption_leaf_id: str
    caption_content_digest: str
    caption_element_id: str

    def __post_init__(self) -> None:
        """Require bounded query provenance and authenticated source digests."""
        if (
            self.retrieval_wave < 1
            or not self.lane_id
            or len(self.lane_id) > 300
            or self.native_rank < 1
            or not isfinite(self.native_score)
            or _SHA256_DIGEST.fullmatch(self.query_digest) is None
            or _SHA256_DIGEST.fullmatch(self.document_raw_digest) is None
            or _SHA256_DIGEST.fullmatch(self.caption_content_digest) is None
            or not self.generation_id
            or not self.document_id
            or not self.printed_label
            or self.normalized_label != _normalized_figure_label(self.printed_label)
            or not self.caption_leaf_id
            or not self.caption_element_id
        ):
            raise ValueError("caption discovery origin has invalid source provenance")


@dataclass(frozen=True)
class CaptionDiscoveryMention:
    """A bounded caption candidate with document and caption-leaf provenance."""

    generation_id: str
    document_id: str
    document_raw_digest: str
    printed_label: str
    normalized_label: str
    caption_leaf_id: str
    caption_content_digest: str
    caption_element_id: str
    origins: tuple[CaptionDiscoveryOrigin, ...]
    omitted_origin_count: int = 0

    def __post_init__(self) -> None:
        """Prevent discovery origins from being mixed across caption identities."""
        if not 1 <= len(self.origins) <= _MAX_CAPTION_DISCOVERY_ORIGINS_PER_IDENTITY:
            raise ValueError("caption discovery mentions require a planned-query origin")
        if (
            self.omitted_origin_count < 0
            or not self.generation_id
            or not self.document_id
            or _SHA256_DIGEST.fullmatch(self.document_raw_digest) is None
            or not self.printed_label
            or self.normalized_label != _normalized_figure_label(self.printed_label)
            or _SHA256_DIGEST.fullmatch(self.caption_content_digest) is None
            or not self.caption_leaf_id
            or not self.caption_element_id
        ):
            raise ValueError("caption discovery mention has invalid source identity")
        if any(
            origin.generation_id != self.generation_id
            or origin.document_id != self.document_id
            or origin.document_raw_digest != self.document_raw_digest
            or origin.printed_label != self.printed_label
            or origin.normalized_label != self.normalized_label
            or origin.caption_leaf_id != self.caption_leaf_id
            or origin.caption_content_digest != self.caption_content_digest
            or origin.caption_element_id != self.caption_element_id
            for origin in self.origins
        ):
            raise ValueError("caption discovery origin differs from its caption identity")


class CaptionDiscoveryTraceOrigin(BaseModel):
    """Small provenance record for a caption-discovery trace."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    retrieval_wave: int = Field(ge=1)
    lane_id: str = Field(min_length=1, max_length=300)
    method: RetrievalMethod
    native_rank: int = Field(ge=1)
    native_score: float = Field(allow_inf_nan=False)
    query_digest: str = Field(min_length=1, max_length=200)


class CaptionDiscoveryTraceIdentity(BaseModel):
    """Bounded source identity for a discovered caption, without its caption text."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    generation_id: str = Field(min_length=1, max_length=500)
    document_id: str = Field(min_length=1, max_length=500)
    document_raw_digest: str = Field(min_length=1, max_length=200)
    printed_label: str = Field(min_length=1, max_length=100)
    normalized_label: str = Field(min_length=1, max_length=100)
    caption_leaf_id: str = Field(min_length=1, max_length=500)
    caption_content_digest: str = Field(min_length=1, max_length=200)
    caption_element_id: str = Field(min_length=1, max_length=500)
    origins: tuple[CaptionDiscoveryTraceOrigin, ...] = Field(max_length=4)
    omitted_origin_count: int = Field(ge=0)


class CaptionDiscoveryTraceEvent(BaseModel):
    """Versioned, bounded trace for a pre-fusion caption-discovery wave."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["ragi.caption-discovery-roster.v1"] = (
        "ragi.caption-discovery-roster.v1"
    )
    event_type: Literal["caption_discovery_roster"] = "caption_discovery_roster"
    retrieval_wave: int = Field(ge=1)
    planned_query_lane_count: int = Field(ge=0)
    omitted_planned_query_lane_count: int = Field(ge=0)
    selected_public_document_count: int = Field(ge=0)
    omitted_selected_document_count: int = Field(ge=0)
    indexed_caption_leaf_count: int = Field(ge=0)
    omitted_caption_leaf_count: int = Field(ge=0)
    caption_hit_count: int = Field(ge=0)
    caption_lane_depth_limit_reached: bool
    unique_identity_count_in_wave: int = Field(ge=0)
    omitted_identity_count_at_wave_cap: int = Field(ge=0)
    unique_identity_count_after_merge: int = Field(ge=0)
    roster_identity_bound: int = Field(ge=1)
    omitted_identity_occurrence_count_after_roster_cap: int = Field(ge=0)
    trace_identity_count: int = Field(ge=0)
    omitted_trace_identity_count: int = Field(ge=0)
    identities: tuple[CaptionDiscoveryTraceIdentity, ...] = Field(max_length=128)


class CaptionDiscoveryRejectionReason(StrEnum):
    """Why a discovered caption was not authorized as an image candidate."""

    inactive_generation = "inactive_generation"
    document_not_active = "document_not_active"
    document_digest_not_authorized = "document_digest_not_authorized"
    request_scope_not_public = "request_scope_not_public"
    stale_caption = "stale_caption"
    caption_label_mismatch = "caption_label_mismatch"
    missing_caption = "missing_caption"
    ambiguous_caption = "ambiguous_caption"
    caption_policy_not_public = "caption_policy_not_public"
    figure_policy_not_public = "figure_policy_not_public"
    missing_marker_asset = "missing_marker_asset"
    marker_asset_rejected = "marker_asset_rejected"
    marker_asset_binding_mismatch = "marker_asset_binding_mismatch"


class CaptionDiscoveryResolutionTraceEvent(BaseModel):
    """Bounded completion record for caption-discovery asset authentication."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["ragi.caption-discovery-roster.v1"] = (
        "ragi.caption-discovery-roster.v1"
    )
    event_type: Literal["caption_discovery_asset_resolution"] = (
        "caption_discovery_asset_resolution"
    )
    status: Literal["completed", "incomplete"]
    candidate_identity_count: int = Field(ge=0)
    attempted_identity_count: int | None = Field(default=None, ge=0)
    resolved_count: int | None = Field(default=None, ge=0)
    rejected_count: int | None = Field(default=None, ge=0)


@dataclass(frozen=True)
class CaptionDiscoveryResolution:
    """A discovered caption authenticated through one unique active Marker asset."""

    mention: CaptionDiscoveryMention
    authenticated_origin: CaptionDiscoveryOrigin | None = None
    caption: ClaimEvidence | None = None
    asset: ResolvedFigureAsset | None = None
    rejection_reason: CaptionDiscoveryRejectionReason | None = None

    def __post_init__(self) -> None:
        """Keep success and refusal result shapes unambiguous."""
        if self.resolved and (
            self.authenticated_origin is None or self.caption is None or self.asset is None
        ):
            raise ValueError("resolved caption discovery requires authenticated provenance")
        if not self.resolved and self.rejection_reason is None:
            raise ValueError("rejected caption discovery requires a rejection reason")

    @property
    def resolved(self) -> bool:
        return self.caption is not None and self.asset is not None


class RawFigureReferenceTraceOrigin(BaseModel):
    """Compact source identity for one origin in a raw-figure trace event."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    retrieval_wave: int = Field(ge=1)
    lane_id: str = Field(min_length=1, max_length=300)
    method: RetrievalMethod
    native_rank: int = Field(ge=1)
    native_score: float = Field(allow_inf_nan=False)
    index_document_id: str = Field(min_length=1, max_length=500)
    representation_id: str = Field(min_length=1, max_length=500)
    parent_representation_id: str = Field(min_length=1, max_length=500)
    source_leaf_ids: tuple[str, ...] = Field(max_length=8)
    omitted_source_leaf_count: int = Field(ge=0)


class RawFigureReferenceTraceIdentity(BaseModel):
    """Bounded identity and origin summary written to the live answer trace."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    generation_id: str = Field(min_length=1, max_length=500)
    document_id: str = Field(min_length=1, max_length=500)
    printed_label: str = Field(min_length=1, max_length=100)
    normalized_label: str = Field(min_length=1, max_length=100)
    retained_origin_count: int = Field(ge=0)
    origins: tuple[RawFigureReferenceTraceOrigin, ...] = Field(max_length=4)
    omitted_origins_after_roster_cap: int = Field(ge=0)
    untraced_origin_count: int = Field(ge=0)


class RawFigureReferenceTraceEvent(BaseModel):
    """Versioned, bounded trace contract for one pre-fusion retrieval wave."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["ragi.raw-figure-roster.v1"] = "ragi.raw-figure-roster.v1"
    event_type: Literal["raw_figure_roster"] = "raw_figure_roster"
    retrieval_wave: int = Field(ge=1)
    lexical_candidate_hit_count: int = Field(ge=0)
    dense_candidate_hit_count: int = Field(ge=0)
    total_candidate_hit_count: int = Field(ge=0)
    lexical_requested_depth: int = Field(ge=0)
    dense_requested_depth: int = Field(ge=0)
    lexical_depth_limit_reached: bool
    dense_depth_limit_reached: bool
    reference_sighting_count_in_wave: int = Field(ge=0)
    unique_identity_count_in_wave: int = Field(ge=0)
    duplicate_sighting_count_in_wave: int = Field(ge=0)
    previously_seen_identity_count_in_wave: int = Field(ge=0)
    unique_identity_count_after_merge: int = Field(ge=0)
    trace_identity_bound: int = Field(ge=1)
    trace_identity_count: int = Field(ge=0)
    omitted_trace_identity_count: int = Field(ge=0)
    origin_bound_per_identity: int = Field(ge=1)
    traced_origin_bound_per_identity: int = Field(ge=1)
    omitted_origins_after_roster_cap: int = Field(ge=0)
    untraced_origin_count: int = Field(ge=0)
    asset_resolution_status: Literal["not_started"] = "not_started"
    asset_resolution_attempted_identity_count: int = Field(ge=0)
    asset_resolved_count: int = Field(ge=0)
    asset_rejected_count: int = Field(ge=0)
    asset_pending_identity_count: int = Field(ge=0)
    identities: tuple[RawFigureReferenceTraceIdentity, ...] = Field(max_length=128)


class RawFigureResolutionTraceEvent(BaseModel):
    """Outcome counts from the later source-bound caption and asset resolver."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["ragi.raw-figure-roster.v1"] = "ragi.raw-figure-roster.v1"
    event_type: Literal["raw_figure_asset_resolution"] = "raw_figure_asset_resolution"
    status: Literal["completed", "incomplete"]
    candidate_identity_count: int = Field(ge=0)
    attempted_identity_count: int | None = Field(default=None, ge=0)
    resolved_count: int | None = Field(default=None, ge=0)
    rejected_count: int | None = Field(default=None, ge=0)


class RawFigureReferenceRejectionReason(StrEnum):
    """Why one raw figure mention could not be resolved to an authorized image."""

    inactive_generation = "inactive_generation"
    document_not_active = "document_not_active"
    document_digest_not_authorized = "document_digest_not_authorized"
    request_scope_not_public = "request_scope_not_public"
    stale_origin = "stale_origin"
    origin_policy_not_public = "origin_policy_not_public"
    missing_caption = "missing_caption"
    ambiguous_caption = "ambiguous_caption"
    caption_policy_not_public = "caption_policy_not_public"
    figure_policy_not_public = "figure_policy_not_public"
    missing_marker_asset = "missing_marker_asset"
    marker_asset_rejected = "marker_asset_rejected"
    marker_asset_binding_mismatch = "marker_asset_binding_mismatch"


@dataclass(frozen=True)
class RawFigureReferenceResolution:
    """A source-bound caption and image, or an explicit rejection for one mention."""

    mention: RawFigureReferenceMention
    authenticated_origins: tuple[RawFigureReferenceOrigin, ...] = ()
    caption: ClaimEvidence | None = None
    asset: ResolvedFigureAsset | None = None
    rejection_reason: RawFigureReferenceRejectionReason | None = None

    def __post_init__(self) -> None:
        """Require successful resolutions to retain their authenticated origins."""
        if self.caption is not None and self.asset is not None and not self.authenticated_origins:
            raise ValueError(
                "resolved raw figure references require authenticated public origins"
            )

    @property
    def resolved(self) -> bool:
        return self.caption is not None and self.asset is not None


def _normalized_figure_label(label: str) -> str:
    """Normalize the case-insensitive alphabetic suffix in a printed figure label."""
    return label.strip().casefold()


def _bounded_citing_excerpt(text: str, start: int, end: int) -> str:
    """Keep a bounded window around the cited label, even in long parent text."""
    maximum = _MAX_RAW_FIGURE_CITING_EXCERPT_CHARS
    if len(text) <= maximum:
        return text
    window_size = maximum - 2
    reference_length = end - start
    if reference_length > window_size:
        window_start = start
    else:
        window_start = max(
            0,
            min(start - (window_size - reference_length) // 2, len(text) - window_size),
        )
    window_end = min(len(text), window_start + window_size)
    window_start = max(0, window_end - window_size)
    return (
        ("…" if window_start > 0 else "")
        + text[window_start:window_end]
        + ("…" if window_end < len(text) else "")
    )


def _merge_raw_figure_reference_mentions(
    existing: tuple[RawFigureReferenceMention, ...],
    incoming: tuple[RawFigureReferenceMention, ...],
) -> tuple[RawFigureReferenceMention, ...]:
    """Merge by generation, document, and case-normalized printed label."""
    merged = list(existing)
    positions = {
        (item.generation_id, item.document_id, item.normalized_label): index
        for index, item in enumerate(merged)
    }
    for candidate in incoming:
        key = (candidate.generation_id, candidate.document_id, candidate.normalized_label)
        position = positions.get(key)
        if position is None:
            positions[key] = len(merged)
            kept = candidate.origins[:_MAX_RAW_FIGURE_ORIGINS_PER_IDENTITY]
            merged.append(
                replace(
                    candidate,
                    origins=kept,
                    omitted_origin_count=(
                        candidate.omitted_origin_count + len(candidate.origins) - len(kept)
                    ),
                )
            )
            continue
        first = merged[position]
        available = max(0, _MAX_RAW_FIGURE_ORIGINS_PER_IDENTITY - len(first.origins))
        kept = candidate.origins[:available]
        merged[position] = replace(
            first,
            origins=(*first.origins, *kept),
            omitted_origin_count=(
                first.omitted_origin_count
                + candidate.omitted_origin_count
                + len(candidate.origins)
                - len(kept)
            ),
        )
    return tuple(merged)


def _merge_caption_discovery_mentions(
    existing: tuple[CaptionDiscoveryMention, ...],
    incoming: tuple[CaptionDiscoveryMention, ...],
    *,
    existing_omitted_identity_count: int,
) -> tuple[tuple[CaptionDiscoveryMention, ...], int]:
    """Merge by exact caption identity while keeping question state strictly bounded."""

    merged = list(existing)
    positions = {
        (
            item.generation_id,
            item.document_id,
            item.normalized_label,
            item.caption_leaf_id,
        ): index
        for index, item in enumerate(merged)
    }
    omitted_identity_count = existing_omitted_identity_count
    for candidate in incoming:
        key = (
            candidate.generation_id,
            candidate.document_id,
            candidate.normalized_label,
            candidate.caption_leaf_id,
        )
        position = positions.get(key)
        if position is None:
            if len(merged) >= _MAX_CAPTION_DISCOVERY_IDENTITIES_PER_QUESTION:
                omitted_identity_count += 1
                continue
            positions[key] = len(merged)
            retained = candidate.origins[:_MAX_CAPTION_DISCOVERY_ORIGINS_PER_IDENTITY]
            merged.append(
                replace(
                    candidate,
                    origins=retained,
                    omitted_origin_count=(
                        candidate.omitted_origin_count
                        + len(candidate.origins)
                        - len(retained)
                    ),
                )
            )
            continue
        first = merged[position]
        origins = list(first.origins)
        for origin in candidate.origins:
            if origin not in origins:
                origins.append(origin)
        retained = tuple(origins[:_MAX_CAPTION_DISCOVERY_ORIGINS_PER_IDENTITY])
        merged[position] = replace(
            first,
            origins=retained,
            omitted_origin_count=(
                first.omitted_origin_count
                + candidate.omitted_origin_count
                + len(origins)
                - len(retained)
            ),
        )
    return tuple(merged), omitted_identity_count


def _caption_discovery_trace_event(
    event: CaptionDiscoveryTraceEvent,
    *,
    roster: tuple[CaptionDiscoveryMention, ...],
    omitted_identity_occurrence_count_after_roster_cap: int,
) -> CaptionDiscoveryTraceEvent:
    """Attach only bounded identifiers and query digests to the discovery trace."""

    identities = tuple(
        CaptionDiscoveryTraceIdentity(
            generation_id=mention.generation_id,
            document_id=mention.document_id,
            document_raw_digest=mention.document_raw_digest,
            printed_label=mention.printed_label,
            normalized_label=mention.normalized_label,
            caption_leaf_id=mention.caption_leaf_id,
            caption_content_digest=mention.caption_content_digest,
            caption_element_id=mention.caption_element_id,
            origins=tuple(
                CaptionDiscoveryTraceOrigin(
                    retrieval_wave=origin.retrieval_wave,
                    lane_id=origin.lane_id[:300],
                    method=origin.method,
                    native_rank=origin.native_rank,
                    native_score=origin.native_score,
                    query_digest=origin.query_digest,
                )
                for origin in mention.origins[:4]
            ),
            omitted_origin_count=(
                mention.omitted_origin_count + max(0, len(mention.origins) - 4)
            ),
        )
        for mention in roster[:_MAX_CAPTION_DISCOVERY_IDENTITIES_PER_QUESTION]
    )
    return event.model_copy(
        update={
            "unique_identity_count_after_merge": len(roster),
            "omitted_identity_occurrence_count_after_roster_cap": (
                omitted_identity_occurrence_count_after_roster_cap
            ),
            "trace_identity_count": len(identities),
            "omitted_trace_identity_count": max(0, len(roster) - len(identities)),
            "identities": identities,
        }
    )


def _raw_figure_reference_trace_event(
    *,
    retrieval_wave: int,
    lexical_hits_by_lane: Mapping[str, tuple[LocalIndexDocumentSearchHit, ...]],
    dense_observations: tuple[DenseLaneObservation, ...],
    lexical_requested_depth: int,
    wave_mentions: tuple[RawFigureReferenceMention, ...],
    previously_seen_identity_keys: frozenset[tuple[str, str, str]],
    accumulated_roster: tuple[RawFigureReferenceMention, ...],
) -> RawFigureReferenceTraceEvent:
    """Build a bounded trace summary without copying citing text into it."""

    lexical_hit_count = sum(len(hits) for hits in lexical_hits_by_lane.values())
    dense_hit_count = sum(len(observation.hits) for observation in dense_observations)
    dense_requested_depth = sum(
        observation.requested_depth for observation in dense_observations
    )
    reference_sighting_count = sum(
        len(mention.origins) + mention.omitted_origin_count for mention in wave_mentions
    )
    wave_identity_keys = frozenset(
        (mention.generation_id, mention.document_id, mention.normalized_label)
        for mention in wave_mentions
    )
    identities: list[RawFigureReferenceTraceIdentity] = []
    omitted_origins_after_roster_cap = sum(
        mention.omitted_origin_count for mention in accumulated_roster
    )
    untraced_origin_count = 0
    for identity_index, mention in enumerate(accumulated_roster):
        if identity_index >= _MAX_RAW_FIGURE_TRACE_IDENTITIES:
            untraced_origin_count += len(mention.origins)
            continue
        trace_origins: list[RawFigureReferenceTraceOrigin] = []
        for origin in mention.origins[:_MAX_RAW_FIGURE_TRACE_ORIGINS_PER_IDENTITY]:
            trace_source_leaf_ids = origin.source_leaf_ids[:_MAX_RAW_FIGURE_TRACE_SOURCE_LEAF_IDS]
            trace_origins.append(
                RawFigureReferenceTraceOrigin(
                    retrieval_wave=origin.retrieval_wave,
                    lane_id=origin.lane_id,
                    method=origin.method,
                    native_rank=origin.native_rank,
                    native_score=origin.native_score,
                    index_document_id=origin.index_document_id,
                    representation_id=origin.representation_id,
                    parent_representation_id=origin.parent_representation_id,
                    source_leaf_ids=trace_source_leaf_ids,
                    omitted_source_leaf_count=(
                        len(origin.source_leaf_ids) - len(trace_source_leaf_ids)
                    ),
                )
            )
        traced_origin_count = len(trace_origins)
        untraced_for_identity = len(mention.origins) - traced_origin_count
        untraced_origin_count += untraced_for_identity
        identities.append(
            RawFigureReferenceTraceIdentity(
                generation_id=mention.generation_id,
                document_id=mention.document_id,
                printed_label=mention.printed_label,
                normalized_label=mention.normalized_label,
                retained_origin_count=len(mention.origins),
                origins=tuple(trace_origins),
                omitted_origins_after_roster_cap=mention.omitted_origin_count,
                untraced_origin_count=untraced_for_identity,
            )
        )
    return RawFigureReferenceTraceEvent(
        retrieval_wave=retrieval_wave,
        lexical_candidate_hit_count=lexical_hit_count,
        dense_candidate_hit_count=dense_hit_count,
        total_candidate_hit_count=lexical_hit_count + dense_hit_count,
        lexical_requested_depth=lexical_requested_depth,
        dense_requested_depth=dense_requested_depth,
        lexical_depth_limit_reached=any(
            len(hits) >= lexical_requested_depth and lexical_requested_depth > 0
            for hits in lexical_hits_by_lane.values()
        ),
        dense_depth_limit_reached=any(
            len(observation.hits) >= observation.requested_depth
            and observation.requested_depth > 0
            for observation in dense_observations
        ),
        reference_sighting_count_in_wave=reference_sighting_count,
        unique_identity_count_in_wave=len(wave_identity_keys),
        duplicate_sighting_count_in_wave=max(
            0, reference_sighting_count - len(wave_identity_keys)
        ),
        previously_seen_identity_count_in_wave=len(
            wave_identity_keys & previously_seen_identity_keys
        ),
        unique_identity_count_after_merge=len(accumulated_roster),
        trace_identity_bound=_MAX_RAW_FIGURE_TRACE_IDENTITIES,
        trace_identity_count=len(identities),
        omitted_trace_identity_count=max(
            0, len(accumulated_roster) - _MAX_RAW_FIGURE_TRACE_IDENTITIES
        ),
        origin_bound_per_identity=_MAX_RAW_FIGURE_ORIGINS_PER_IDENTITY,
        traced_origin_bound_per_identity=_MAX_RAW_FIGURE_TRACE_ORIGINS_PER_IDENTITY,
        omitted_origins_after_roster_cap=omitted_origins_after_roster_cap,
        untraced_origin_count=untraced_origin_count,
        asset_resolution_attempted_identity_count=0,
        asset_resolved_count=0,
        asset_rejected_count=0,
        asset_pending_identity_count=len(accumulated_roster),
        identities=tuple(identities),
    )


def _collect_raw_figure_reference_mentions(
    *,
    generation_id: str,
    lexical_hits_by_lane: Mapping[str, tuple[LocalIndexDocumentSearchHit, ...]],
    dense_observations: tuple[DenseLaneObservation, ...],
    documents_by_index_id: Mapping[str, LocalIndexDocument],
    representations: Mapping[str, RepresentationArtifact],
    retrieval_wave: int = 1,
) -> tuple[RawFigureReferenceMention, ...]:
    """Scan authenticated raw hit parents before fusion and group duplicate labels."""

    mentions: list[RawFigureReferenceMention] = []

    def append_hit(
        *,
        lane_id: str,
        method: RetrievalMethod,
        rank: int,
        score: float,
        index_document_id: str,
        expected_document_id: str | None = None,
        expected_representation_id: str | None = None,
        expected_source_leaf_ids: tuple[str, ...] | None = None,
    ) -> None:
        indexed = documents_by_index_id.get(index_document_id)
        if indexed is None:
            raise ValueError(
                "raw figure hit does not resolve in the current authenticated catalogue"
            )
        if indexed.kind != IndexDocumentKind.derived_representation:
            raise ValueError("raw figure hit is not a paragraph representation")
        if expected_document_id is not None and indexed.document_id != expected_document_id:
            raise ValueError("dense figure hit document differs from its index document")
        if (
            expected_representation_id is not None
            and indexed.representation_id != expected_representation_id
        ):
            raise ValueError("dense figure hit representation differs from its index document")
        if (
            expected_source_leaf_ids is not None
            and indexed.source_leaf_ids != expected_source_leaf_ids
        ):
            raise ValueError("dense figure hit source closure differs from its index document")
        representation = representations.get(indexed.representation_id or "")
        if representation is None:
            raise ValueError("raw figure hit has no authenticated representation")
        if representation.reference.generation_id != indexed.generation_id:
            raise ValueError("raw figure hit differs from its representation generation")
        if tuple(representation.reference.source_leaf_ids) != indexed.source_leaf_ids:
            raise ValueError("raw figure representation differs from its index source closure")
        parent_id = representation.parent_representation_id
        if parent_id is not None:
            parent = representations.get(parent_id)
            if (
                parent is None
                or parent.reference.generation_id != representation.reference.generation_id
                or representation.reference.representation_id
                not in parent.child_representation_ids
                or not set(representation.reference.source_leaf_ids).issubset(
                    parent.reference.source_leaf_ids
                )
            ):
                raise ValueError("raw figure hit has no authenticated parent closure")
        else:
            parent = representation
            parent_id = representation.reference.representation_id
        if parent.retrieval_text is None:
            raise ValueError("raw figure parent has no text")
        seen_labels_in_hit: set[str] = set()
        for label, start, end in _explicit_figure_reference_occurrences(parent.retrieval_text):
            normalized_label = _normalized_figure_label(label)
            if normalized_label in seen_labels_in_hit:
                continue
            seen_labels_in_hit.add(normalized_label)
            mentions.append(
                RawFigureReferenceMention(
                    generation_id=generation_id,
                    document_id=indexed.document_id,
                    printed_label=label,
                    normalized_label=normalized_label,
                    origins=(
                        RawFigureReferenceOrigin(
                            retrieval_wave=retrieval_wave,
                            lane_id=lane_id,
                            method=method,
                            native_rank=rank,
                            native_score=score,
                            index_document_id=index_document_id,
                            representation_id=representation.reference.representation_id,
                            parent_representation_id=parent_id,
                            source_leaf_ids=tuple(parent.reference.source_leaf_ids),
                            citing_excerpt=_bounded_citing_excerpt(
                                parent.retrieval_text,
                                start,
                                end,
                            ),
                        ),
                    ),
                )
            )

    for lane_id, hits in lexical_hits_by_lane.items():
        for hit in hits:
            append_hit(
                lane_id=lane_id,
                method=RetrievalMethod.bm25,
                rank=hit.rank,
                score=hit.score,
                index_document_id=hit.index_document_id,
            )
    for observation in dense_observations:
        for dense_hit in observation.hits:
            append_hit(
                lane_id=observation.lane_id,
                method=RetrievalMethod.learned_dense,
                rank=dense_hit.native_rank,
                score=dense_hit.native_score,
                index_document_id=dense_hit.index_document_id,
                expected_document_id=dense_hit.document_id,
                expected_representation_id=dense_hit.representation_id,
                expected_source_leaf_ids=dense_hit.source_leaf_ids,
            )
    return _merge_raw_figure_reference_mentions((), tuple(mentions))


_FIGURE_QUERY_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "by", "does", "do", "for", "from", "how",
        "in", "is", "it", "many", "much", "of", "on", "or", "the", "this",
        "that", "to", "what", "which", "with", "show", "shows", "figure",
        "figures", "fig", "values", "value",
    }
)


def _figure_reference_relevance(
    *,
    label: str,
    caption: str,
    question_labels: frozenset[str],
    question_terms: frozenset[str],
) -> tuple[int, int]:
    caption_terms = frozenset(re.findall(r"[a-z0-9]+", caption.casefold()))
    return (
        int(label.casefold() in question_labels),
        len(question_terms.intersection(caption_terms)),
    )


@dataclass(frozen=True)
class ExplicitFigureReferenceEvidence:
    evidence: ClaimEvidence
    origin_evidence_id: str
    reference_label: str


@dataclass(frozen=True)
class ExplicitFigureReferenceLookup:
    references: tuple[ExplicitFigureReferenceEvidence, ...] = ()
    limitations: tuple[str, ...] = ()


class LibraryRetrievalProfile(BaseModel):
    """One explicit application retrieval profile."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    profile_id: str = Field(min_length=1, max_length=200)
    kind: RetrievalProfileKind
    lexical_configuration: LexicalIndexConfiguration = REFERENCE_BM25_CONFIGURATION
    source_leaf_lexical_configuration: LexicalIndexConfiguration | None = None
    candidate_pool_depth: int = Field(default=20, ge=1, le=200)
    protected_lexical_count: int = Field(default=4, ge=0, le=20)
    paragraph_mode: Literal["none", "child", "parent", "child_parent"] = "none"
    parent_context_budget_characters: int = Field(default=6_000, ge=1, le=100_000)
    paragraph_reconstruction_version: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
        exclude_if=lambda value: value is None,
    )
    structural_recovery_policy: StructuralContextRecoveryPolicy | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    maximum_complete_scope_evidence_items: int = Field(
        default=12,
        ge=1,
        le=64,
        exclude_if=lambda value: value == 12,
    )
    learned_fusion_profile: FusionProfile | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    learned_index_profile_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=300,
        exclude_if=lambda value: value is None,
    )
    reranker_profile: RerankerProfile | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    reference_traversal_policy: ReferenceTraversalPolicy | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    pre_ranked_document_scoping: bool = Field(
        default=False,
        exclude_if=lambda value: not value,
    )

    @model_validator(mode="after")
    def _learned_components_are_closed(self) -> LibraryRetrievalProfile:
        if (self.learned_fusion_profile is None) != (self.learned_index_profile_id is None):
            raise ValueError("learned retrieval profile requires both fusion and index identity")
        if self.learned_fusion_profile is not None:
            if self.paragraph_mode == "none":
                raise ValueError("learned retrieval profile requires paragraph mode")
            if self.learned_fusion_profile.candidate_depth > self.candidate_pool_depth:
                raise ValueError("learned fusion depth exceeds retrieval candidate pool")
        if self.reference_traversal_policy is not None and self.paragraph_mode == "none":
            raise ValueError("reference traversal requires paragraph representations")
        if self.reranker_profile is not None:
            if self.learned_fusion_profile is None:
                raise ValueError("reranking requires learned fusion")
            if self.reranker_profile.input_depth > self.learned_fusion_profile.result_depth:
                raise ValueError("reranker input depth exceeds fused result depth")
        return self


@dataclass(frozen=True, slots=True)
class LearnedDenseRuntime:
    """One already-authenticated dense index and its local query provider."""

    index: InMemoryLearnedDenseIndex
    provider: EmbeddingProvider
    fusion_profile: FusionProfile
    required_access_scope: frozenset[str]
    cancellation: Event
    diagnostic_collector: RetrievalFusionDiagnosticCollector | None = None


def _search_paragraph_dense_wave(
    *,
    runtime: LearnedDenseRuntime,
    queries: tuple[DenseQueryLane, ...],
    allowed_document_ids: frozenset[str],
    allowed_document_ids_by_lane: Mapping[str, frozenset[str]],
    top_k: int,
    query_vector_batch: DenseQueryVectorBatch | None,
    query_vector_scope: DenseQueryVectorScope | None,
) -> tuple[tuple[DenseLaneObservation, ...], DenseQueryVectorUseObservation | None]:
    if (query_vector_batch is None) != (query_vector_scope is None):
        raise ValueError("paragraph query-vector batch and scope must be supplied together")
    if query_vector_batch is None or query_vector_scope is None:
        return (
            runtime.index.search_many(
                queries=queries,
                allowed_document_ids=allowed_document_ids,
                allowed_document_ids_by_lane=allowed_document_ids_by_lane,
                required_access_scope=runtime.required_access_scope,
                top_k=top_k,
                provider=runtime.provider,
                cancellation=runtime.cancellation,
            ),
            None,
        )
    wave = runtime.index.search_many_reusing_query_vectors(
        queries=queries,
        query_vector_batch=query_vector_batch,
        query_vector_scope=query_vector_scope,
        allowed_document_ids=allowed_document_ids,
        allowed_document_ids_by_lane=allowed_document_ids_by_lane,
        required_access_scope=runtime.required_access_scope,
        top_k=top_k,
        cancellation=runtime.cancellation,
    )
    return wave.lanes, wave.query_vector_use


@dataclass(frozen=True, slots=True)
class LearnedRerankerRuntime:
    """One authenticated local reranker bound to a retrieval request."""

    provider: LocalRerankerProvider
    model_profile: LocalRerankerModelProfile
    profile: RerankerProfile
    cancellation: Event


@dataclass(frozen=True, slots=True)
class InternalReferenceRuntime:
    """One authenticated document-internal reference catalogue for a query."""

    artifact: OpenInternalReferenceArtifact
    policy: ReferenceTraversalPolicy
    store: InternalReferenceArtifactStore | None = None
    resolver_profile_digest: str | None = None
    supplemental_table_anchors: Callable[[str], tuple[ReferenceTargetAnchor, ...]] | None = None
    revised_anchors: tuple[ReferenceTargetAnchor, ...] | None = None
    revised_native_observations: tuple[DocumentInternalReferenceObservation, ...] | None = None
    figure_captions: Callable[[str], tuple[FigureCaption, ...]] | None = None

    @property
    def native_observations(self) -> tuple[DocumentInternalReferenceObservation, ...]:
        if self.revised_native_observations is not None:
            return self.revised_native_observations
        return self.artifact.native_observations

    def anchors_for_mention(
        self, mention: ReferenceMentionSpan, proposal: SemanticReferenceProposal,
    ) -> tuple[ReferenceTargetAnchor, ...]:
        return self.reference_targets(mention, proposal)[0]

    def reference_targets(
        self, mention: ReferenceMentionSpan, proposal: SemanticReferenceProposal,
    ) -> tuple[tuple[ReferenceTargetAnchor, ...], CaptionMatch | None]:
        anchors = self.artifact.anchors if self.revised_anchors is None else self.revised_anchors
        if self.figure_captions and requests_figure(mention, proposal):
            if numbered_targets(anchors, mention, proposal):
                return anchors, None
            match = match_captions(mention, proposal, self.figure_captions(mention.document_id))
            if match:
                return (*anchors, match.anchor), match
            return anchors, None
        if self.supplemental_table_anchors is None or (
            proposal.expected_target_kind != ReferenceTargetKind.table
            and not table_reference_ids(mention.mention_text)
        ):
            return anchors, None
        additions = self.supplemental_table_anchors(mention.document_id)
        if not additions:
            return anchors, None
        present = {anchor.anchor_id for anchor in anchors}
        return (*anchors, *(anchor for anchor in additions if anchor.anchor_id not in present)), None


class LibraryEfficiencyProfile(BaseModel):
    """One reversible local-library work policy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    profile_id: str = Field(min_length=1, max_length=200)
    generation_index_cache_enabled: bool
    maximum_cached_generations: int = Field(default=4, ge=1, le=64)


class RetrievalSchedulingMode(StrEnum):
    concurrent = "concurrent"
    batch = "batch"
    serial = "serial"


class RetrievalSchedulingCapability(BaseModel):
    """The physical scheduling modes one provider has actually declared safe."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider_name: str = Field(min_length=1, max_length=200)
    supported_modes: tuple[RetrievalSchedulingMode, ...] = Field(min_length=1)
    selected_mode: RetrievalSchedulingMode
    maximum_tasks: int = Field(ge=1, le=20)


class RetrievalTaskObservation(BaseModel):
    """Immutable accounting for one query lane inside a logical retrieval wave."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    lane_id: str = Field(min_length=1, max_length=300)
    query_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    requirement_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    obligation_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=8)
    scheduling_mode: RetrievalSchedulingMode
    returned_candidate_count: int = Field(ge=0)
    duration_ms: float = Field(ge=0.0, allow_inf_nan=False)


LOCAL_PARAGRAPH_RETRIEVAL_CAPABILITY = RetrievalSchedulingCapability(
    provider_name="local-document-library",
    supported_modes=(RetrievalSchedulingMode.batch, RetrievalSchedulingMode.serial),
    selected_mode=RetrievalSchedulingMode.batch,
    maximum_tasks=7,
)


PRODUCTION_LIBRARY_EFFICIENCY = LibraryEfficiencyProfile(
    profile_id="ragi-library-efficiency-production.v1",
    generation_index_cache_enabled=True,
    maximum_cached_generations=4,
)

THOROUGH_LIBRARY_EFFICIENCY_CONTROL = LibraryEfficiencyProfile(
    profile_id="ragi-library-efficiency-thorough-control.v1",
    generation_index_cache_enabled=False,
    maximum_cached_generations=1,
)


def named_library_efficiency_profiles() -> dict[str, LibraryEfficiencyProfile]:
    return {
        profile.profile_id: profile
        for profile in (
            PRODUCTION_LIBRARY_EFFICIENCY,
            THOROUGH_LIBRARY_EFFICIENCY_CONTROL,
        )
    }


def library_efficiency_profile_by_id(profile_id: str) -> LibraryEfficiencyProfile:
    try:
        return named_library_efficiency_profiles()[profile_id]
    except KeyError as exc:
        raise ValueError(f"unknown library efficiency profile: {profile_id}") from exc


REFERENCE_BM25_PROFILE = LibraryRetrievalProfile(
    profile_id="local-library-bm25-reference.v1",
    kind=RetrievalProfileKind.bm25_floor,
)

RAGI_BM25_PROFILE = LibraryRetrievalProfile(
    profile_id="ragi-bm25-heading-parts.v1",
    kind=RetrievalProfileKind.bm25_floor,
    lexical_configuration=RAGI_BM25_CONFIGURATION,
    candidate_pool_depth=50,
)

RAGI_TABLE_ROUTING_PROFILE = LibraryRetrievalProfile(
    profile_id="ragi-bm25-table-routing.v1",
    kind=RetrievalProfileKind.bm25_floor,
    lexical_configuration=RAGI_TABLE_ROUTING_CONFIGURATION,
    candidate_pool_depth=20,
)

RAGI_SOURCE_QUOTA_PROFILE = LibraryRetrievalProfile(
    profile_id="ragi-bm25-conservative-source-quota.v1",
    kind=RetrievalProfileKind.bm25_source_quota,
    lexical_configuration=REFERENCE_BM25_CONFIGURATION,
    candidate_pool_depth=50,
    protected_lexical_count=5,
)

RAGI_JOINT_EVIDENCE_PROFILE = LibraryRetrievalProfile(
    profile_id="ragi-bm25-joint-evidence.v1",
    kind=RetrievalProfileKind.joint_evidence,
    lexical_configuration=REFERENCE_BM25_CONFIGURATION,
    candidate_pool_depth=50,
    protected_lexical_count=4,
)

RAGI_DECOMPOSED_JOINT_EVIDENCE_PROFILE = LibraryRetrievalProfile(
    profile_id="ragi-bm25-decomposed-joint-evidence.v1",
    kind=RetrievalProfileKind.decomposed_joint_evidence,
    lexical_configuration=REFERENCE_BM25_CONFIGURATION,
    candidate_pool_depth=50,
    protected_lexical_count=4,
)

RAGI_DECOMPOSED_TABLE_ROUTING_PROFILE = LibraryRetrievalProfile(
    profile_id="ragi-bm25-decomposed-table-routing.v1",
    kind=RetrievalProfileKind.decomposed_joint_evidence,
    lexical_configuration=RAGI_TABLE_ROUTING_CONFIGURATION,
    candidate_pool_depth=50,
    protected_lexical_count=4,
)

RAGI_PARAGRAPH_CHILD_PROFILE = LibraryRetrievalProfile(
    profile_id="ragi-bm25-paragraph-child.v1",
    kind=RetrievalProfileKind.bm25_floor,
    lexical_configuration=RAGI_PARAGRAPH_BM25_CONFIGURATION,
    source_leaf_lexical_configuration=RAGI_TABLE_ROUTING_CONFIGURATION,
    candidate_pool_depth=50,
    paragraph_mode="child",
)

RAGI_PARAGRAPH_PARENT_PROFILE = LibraryRetrievalProfile(
    profile_id="ragi-bm25-paragraph-parent.v1",
    kind=RetrievalProfileKind.bm25_floor,
    lexical_configuration=RAGI_PARAGRAPH_BM25_CONFIGURATION,
    source_leaf_lexical_configuration=RAGI_TABLE_ROUTING_CONFIGURATION,
    candidate_pool_depth=50,
    paragraph_mode="parent",
)

RAGI_PARAGRAPH_CHILD_PARENT_PROFILE = LibraryRetrievalProfile(
    profile_id="ragi-bm25-paragraph-child-parent.v1",
    kind=RetrievalProfileKind.bm25_floor,
    lexical_configuration=RAGI_PARAGRAPH_BM25_CONFIGURATION,
    source_leaf_lexical_configuration=RAGI_TABLE_ROUTING_CONFIGURATION,
    candidate_pool_depth=50,
    paragraph_mode="child_parent",
)

RAGI_DOCUMENT_ROUTING_PHASE1_PROFILE = RAGI_PARAGRAPH_CHILD_PARENT_PROFILE.model_copy(
    update={
        "profile_id": "ragi-document-routing-provider-free-phase1.v1",
        "pre_ranked_document_scoping": True,
    }
)

RAGI_PARAGRAPH_REQUIREMENT_WAVE_PROFILE = LibraryRetrievalProfile(
    profile_id="ragi-bm25-paragraph-requirement-wave.v1",
    kind=RetrievalProfileKind.bm25_floor,
    lexical_configuration=RAGI_PARAGRAPH_ENGLISH_MORPHOLOGY_CONFIGURATION,
    source_leaf_lexical_configuration=RAGI_TABLE_ROUTING_CONFIGURATION,
    candidate_pool_depth=50,
    protected_lexical_count=4,
    paragraph_mode="child_parent",
)

RAGI_PARAGRAPH_STRUCTURAL_RECOVERY_PROFILE = LibraryRetrievalProfile(
    profile_id="ragi-bm25-paragraph-structural-recovery.v2",
    kind=RetrievalProfileKind.bm25_floor,
    lexical_configuration=RAGI_PARAGRAPH_ENGLISH_MORPHOLOGY_CONFIGURATION,
    source_leaf_lexical_configuration=RAGI_TABLE_ROUTING_CONFIGURATION,
    candidate_pool_depth=50,
    protected_lexical_count=4,
    paragraph_mode="child_parent",
    # The authenticated profiles for this reader require paragraph reconstruction v3.
    paragraph_reconstruction_version=PARAGRAPH_RECONSTRUCTION_V3_VERSION,
    structural_recovery_policy=StructuralContextRecoveryPolicy(),
)

RAGI_ADAPTIVE_CONTEXT_PROFILE = RAGI_PARAGRAPH_STRUCTURAL_RECOVERY_PROFILE.model_copy(
    update={
        "profile_id": "ragi-bm25-paragraph-adaptive-context.v1",
        "parent_context_budget_characters": 180_000,
        "maximum_complete_scope_evidence_items": 64,
    }
)

RAGI_DENSE_DIAGNOSTIC_PROFILE = RAGI_PARAGRAPH_REQUIREMENT_WAVE_PROFILE.model_copy(
    update={
        "profile_id": "ragi-learned-dense-paragraph-diagnostic.v1",
        "learned_index_profile_id": "ragi-qwen3-8b-q8-paragraph-child-index.v1",
        "learned_fusion_profile": FusionProfile(
            profile_id="ragi-dense-only-no-fusion.v1",
            kind=FusionKind.none,
            method_weights=(FusionMethodWeight(method=RetrievalMethod.learned_dense, weight=1.0),),
            protected_lexical_depth=0,
            candidate_depth=50,
            result_depth=20,
        ),
    }
)

RAGI_INTERNAL_REFERENCE_TRAVERSAL_POLICY = ReferenceTraversalPolicy(
    policy_id="ragi-bounded-internal-reference-traversal.v1",
    mode=ReferenceTraversalMode.outgoing_only,
    maximum_waves=2,
    maximum_mentions=4,
    maximum_targets=4,
    maximum_targets_per_mention=1,
    maximum_context_characters=8_000,
    maximum_scoped_target_hits=4,
    detect_cycles=True,
    require_same_document=True,
)

RAGI_HYBRID_PROTECTED_RRF_PROFILE = RAGI_PARAGRAPH_STRUCTURAL_RECOVERY_PROFILE.model_copy(
    update={
        "profile_id": "ragi-learned-hybrid-protected-rrf.v1",
        "learned_index_profile_id": "ragi-qwen3-8b-q8-paragraph-child-index.v1",
        "reference_traversal_policy": RAGI_INTERNAL_REFERENCE_TRAVERSAL_POLICY,
        "learned_fusion_profile": FusionProfile(
            profile_id="ragi-bm25-learned-protected-rrf.v1",
            kind=FusionKind.protected_rrf,
            rrf_constant=60,
            method_weights=(
                FusionMethodWeight(method=RetrievalMethod.bm25, weight=1.0),
                FusionMethodWeight(method=RetrievalMethod.learned_dense, weight=1.0),
            ),
            protected_lexical_depth=4,
            candidate_depth=50,
            result_depth=20,
        ),
    }
)

RAGI_HYBRID_QWEN3_RERANKER_4B_PROFILE = RAGI_HYBRID_PROTECTED_RRF_PROFILE.model_copy(
    update={
        "profile_id": "ragi-learned-hybrid-qwen3-reranker-4b.v1",
        "reranker_profile": RerankerProfile(
            profile_id="ragi-qwen3-reranker-4b-fused-pool.v1",
            kind=RerankerKind.provider_backed,
            provider_id="ragi-local-qwen-reranker.v1",
            model_manifest_digest=(
                "sha256:4f9a848f5640246105b669f96c4172c1f5019949692a1d5c049aea1f7e61f83b"
            ),
            input_depth=20,
            output_depth=12,
            timeout_seconds=180,
            maximum_input_characters=200_000,
        ),
    }
)

RAGI_HYBRID_QWEN3_4B_PROFILE = RAGI_HYBRID_PROTECTED_RRF_PROFILE.model_copy(
    update={
        "profile_id": "ragi-learned-hybrid-qwen3-4b-protected-rrf.v1",
        "learned_index_profile_id": "ragi-qwen3-4b-q8-paragraph-child-index.v1",
    }
)

# Candidate policy: retain the same protected 20-item fusion pool, then rank its
# members by their combined score before downstream context selection.
RAGI_HYBRID_QWEN3_4B_RANKED_PROFILE = RAGI_HYBRID_QWEN3_4B_PROFILE.model_copy(
    update={
        "profile_id": "ragi-learned-hybrid-qwen3-4b-protected-ranked-rrf.v1",
        "learned_fusion_profile": FusionProfile(
            profile_id="ragi-bm25-learned-protected-ranked-rrf.v1",
            kind=FusionKind.protected_ranked_rrf,
            rrf_constant=60,
            method_weights=(
                FusionMethodWeight(method=RetrievalMethod.bm25, weight=1.0),
                FusionMethodWeight(method=RetrievalMethod.learned_dense, weight=1.0),
            ),
            protected_lexical_depth=4,
            candidate_depth=50,
            result_depth=20,
        ),
    }
)

RAGI_HYBRID_QWEN3_4B_RERANKER_PROFILE = RAGI_HYBRID_QWEN3_4B_PROFILE.model_copy(
    update={
        "profile_id": "ragi-learned-hybrid-qwen3-4b-reranker-4b.v1",
        "reranker_profile": RAGI_HYBRID_QWEN3_RERANKER_4B_PROFILE.reranker_profile,
    }
)


# Same reranking policy and bounds; separately authenticated official file layout.
RAGI_HYBRID_QWEN3_4B_CLEAN_RERANKER_PROFILE = RAGI_HYBRID_QWEN3_4B_RERANKER_PROFILE.model_copy(
    update={
        "profile_id": "ragi-learned-hybrid-qwen3-4b-reranker-clean.v1",
        "reranker_profile": RerankerProfile(
            profile_id="ragi-qwen3-reranker-4b-clean-fused-pool.v1",
            kind=RerankerKind.provider_backed,
            provider_id=QWEN3_RERANKER_4B_CLEAN_MODEL.provider_id,
            model_manifest_digest=QWEN3_RERANKER_4B_CLEAN_MODEL.model_manifest_digest,
            input_depth=20,
            output_depth=12,
            timeout_seconds=180,
            maximum_input_characters=200_000,
        ),
    }
)

# The Settings switch reuses the ordinary corpus artifacts. Keep experimental
# profiles and their existing on-disk locations independently addressable.
RAGI_OPTIONAL_RERANKER_PROFILE = RAGI_HYBRID_QWEN3_4B_PROFILE.model_copy(
    update={
        "profile_id": "ragi-ordinary-hybrid-optional-reranker.v1",
        "reranker_profile": RAGI_HYBRID_QWEN3_4B_CLEAN_RERANKER_PROFILE.reranker_profile,
    }
)


def index_storage_profile(profile: LibraryRetrievalProfile) -> LibraryRetrievalProfile:
    if profile == RAGI_OPTIONAL_RERANKER_PROFILE:
        return RAGI_HYBRID_QWEN3_4B_PROFILE
    return profile


# Use a distinct profile identity for list-aware paragraph reconstruction.
RAGI_HYBRID_QWEN3_4B_CLEAN_RERANKER_PARAGRAPH_V4_PROFILE = (
    RAGI_HYBRID_QWEN3_4B_CLEAN_RERANKER_PROFILE.model_copy(
        update={
            "profile_id": "ragi-learned-hybrid-qwen3-4b-reranker-clean.v2",
            "paragraph_reconstruction_version": PARAGRAPH_RECONSTRUCTION_V4_VERSION,
        }
    )
)

# Two paragraph algorithms share this identifier. Resolve this combination only
# with its exact profile digest.
_RAGI_HYBRID_QWEN3_4B_CLEAN_RERANKER_V4_HISTORICAL_PROFILE = (
    RAGI_HYBRID_QWEN3_4B_CLEAN_RERANKER_PROFILE.model_copy(
        update={"paragraph_reconstruction_version": PARAGRAPH_RECONSTRUCTION_V4_VERSION}
    )
)
_RAGI_HYBRID_QWEN3_4B_CLEAN_RERANKER_V4_HISTORICAL_DIGEST = (
    "sha256:437156dcf3b7b856ce7a2470ff7d8024e8ba4d8f81c3826fae9e3c376f5f2de5"
)

# Opt-in variant that reserves the original query's top dense candidate inside
# the bounded fusion pool while preserving the clean Qwen profile and ordering.
_clean_qwen_fusion_profile = RAGI_HYBRID_QWEN3_4B_CLEAN_RERANKER_PROFILE.learned_fusion_profile
assert _clean_qwen_fusion_profile is not None
RAGI_HYBRID_QWEN3_4B_CLEAN_DENSE_FLOOR_PROFILE = (
    RAGI_HYBRID_QWEN3_4B_CLEAN_RERANKER_PROFILE.model_copy(
        update={
            "profile_id": "ragi-learned-hybrid-qwen3-4b-reranker-clean-original-dense-floor.v1",
            # The protected dense match requires list-aware paragraph reconstruction.
            "paragraph_reconstruction_version": PARAGRAPH_RECONSTRUCTION_V4_VERSION,
            "learned_fusion_profile": (
                _clean_qwen_fusion_profile.model_copy(
                    update={
                        "profile_id": "ragi-bm25-learned-protected-rrf-original-dense-floor.v1",
                        "protected_original_dense_depth": 1,
                    }
                )
            ),
        }
    )
)

# Pilot variant extends the dense-floor profile to a 32-candidate fused pool.
# The distinct identities keep the change opt-in and versioned.
_clean_qwen_pilot_fusion_profile = (
    RAGI_HYBRID_QWEN3_4B_CLEAN_DENSE_FLOOR_PROFILE.learned_fusion_profile
)
assert _clean_qwen_pilot_fusion_profile is not None
_clean_qwen_pilot_reranker_profile = (
    RAGI_HYBRID_QWEN3_4B_CLEAN_DENSE_FLOOR_PROFILE.reranker_profile
)
assert _clean_qwen_pilot_reranker_profile is not None
RAGI_HYBRID_QWEN3_4B_CLEAN_RERANKER_PILOT_DEPTH32_PROFILE = (
    RAGI_HYBRID_QWEN3_4B_CLEAN_DENSE_FLOOR_PROFILE.model_copy(
        update={
            "profile_id": "ragi-learned-hybrid-qwen3-4b-reranker-clean-pilot-depth32.v1",
            "learned_fusion_profile": _clean_qwen_pilot_fusion_profile.model_copy(
                update={
                    "profile_id": "ragi-bm25-learned-protected-rrf-original-dense-floor-depth32.v1",
                    "result_depth": 32,
                }
            ),
            "reranker_profile": _clean_qwen_pilot_reranker_profile.model_copy(
                update={
                    "profile_id": "ragi-qwen3-reranker-4b-clean-fused-pool-depth32.v1",
                    "input_depth": 32,
                    "output_depth": 12,
                }
            ),
        }
    )
)

# Caption discovery is an opt-in successor to the sealed depth-32 pilot. The
# retrieval and Qwen reranking settings stay identical; workflow admits the
# caption lane only when this distinct profile identity is selected.
RAGI_HYBRID_QWEN3_4B_CAPTION_DISCOVERY_PILOT_PROFILE = (
    RAGI_HYBRID_QWEN3_4B_CLEAN_RERANKER_PILOT_DEPTH32_PROFILE.model_copy(
        update={
            "profile_id": (
                "ragi-learned-hybrid-qwen3-4b-reranker-clean-pilot-depth32-"
                "caption-discovery.v1"
            ),
        }
    )
)


def caption_discovery_enabled_for_profile(profile: LibraryRetrievalProfile) -> bool:
    """Enable discovery only for the exact, sealed successor retrieval profile."""

    return profile == RAGI_HYBRID_QWEN3_4B_CAPTION_DISCOVERY_PILOT_PROFILE

LOCAL_RETRIEVAL_STUDY_BM25_PROFILE = LibraryRetrievalProfile.model_validate(
    {
        **RAGI_HYBRID_QWEN3_4B_PROFILE.model_dump(mode="python"),
        "profile_id": "ragi-local-retrieval-study-bm25.v1",
        "kind": RetrievalProfileKind.bm25_floor,
        "learned_fusion_profile": None,
        "learned_index_profile_id": None,
        "reranker_profile": None,
    }
)

LOCAL_RETRIEVAL_STUDY_DENSE_PROFILE = LibraryRetrievalProfile.model_validate(
    {
        **RAGI_HYBRID_QWEN3_4B_PROFILE.model_dump(mode="python"),
        "profile_id": "ragi-local-retrieval-study-dense.v1",
        "kind": RetrievalProfileKind.learned_dense,
        "protected_lexical_count": 0,
        "learned_fusion_profile": FusionProfile(
            profile_id="ragi-local-retrieval-study-dense-no-fusion.v1",
            kind=FusionKind.none,
            method_weights=(FusionMethodWeight(method=RetrievalMethod.learned_dense, weight=1.0),),
            protected_lexical_depth=0,
            candidate_depth=50,
            result_depth=20,
        ),
        "reranker_profile": None,
    }
)

LEGACY_HYBRID_CONTROL_PROFILE = LibraryRetrievalProfile(
    profile_id="local-library-feature-hash-fill-control.v1",
    kind=RetrievalProfileKind.hybrid_hash_control,
)


def named_library_retrieval_profiles() -> dict[str, LibraryRetrievalProfile]:
    return {
        profile.profile_id: profile
        for profile in (
            REFERENCE_BM25_PROFILE,
            RAGI_BM25_PROFILE,
            RAGI_TABLE_ROUTING_PROFILE,
            RAGI_SOURCE_QUOTA_PROFILE,
            RAGI_JOINT_EVIDENCE_PROFILE,
            RAGI_DECOMPOSED_JOINT_EVIDENCE_PROFILE,
            RAGI_DECOMPOSED_TABLE_ROUTING_PROFILE,
            LEGACY_HYBRID_CONTROL_PROFILE,
            RAGI_PARAGRAPH_CHILD_PROFILE,
            RAGI_PARAGRAPH_PARENT_PROFILE,
            RAGI_PARAGRAPH_CHILD_PARENT_PROFILE,
            RAGI_PARAGRAPH_REQUIREMENT_WAVE_PROFILE,
            RAGI_PARAGRAPH_STRUCTURAL_RECOVERY_PROFILE,
            RAGI_ADAPTIVE_CONTEXT_PROFILE,
            RAGI_DENSE_DIAGNOSTIC_PROFILE,
            RAGI_HYBRID_PROTECTED_RRF_PROFILE,
            RAGI_HYBRID_QWEN3_RERANKER_4B_PROFILE,
            RAGI_HYBRID_QWEN3_4B_PROFILE,
            RAGI_HYBRID_QWEN3_4B_RANKED_PROFILE,
            RAGI_OPTIONAL_RERANKER_PROFILE,
            RAGI_HYBRID_QWEN3_4B_RERANKER_PROFILE,
            RAGI_HYBRID_QWEN3_4B_CLEAN_RERANKER_PROFILE,
            RAGI_HYBRID_QWEN3_4B_CLEAN_RERANKER_PARAGRAPH_V4_PROFILE,
            RAGI_HYBRID_QWEN3_4B_CLEAN_RERANKER_PILOT_DEPTH32_PROFILE,
            RAGI_HYBRID_QWEN3_4B_CAPTION_DISCOVERY_PILOT_PROFILE,
            RAGI_HYBRID_QWEN3_4B_CLEAN_DENSE_FLOOR_PROFILE,
            LOCAL_RETRIEVAL_STUDY_BM25_PROFILE,
            LOCAL_RETRIEVAL_STUDY_DENSE_PROFILE,
        )
    }


def library_retrieval_profile_by_id(profile_id: str) -> LibraryRetrievalProfile:
    try:
        return named_library_retrieval_profiles()[profile_id]
    except KeyError as exc:
        raise ValueError(f"unknown library retrieval profile: {profile_id}") from exc


def historical_library_retrieval_profile_by_identity(
    profile_id: str,
    profile_digest: str,
) -> LibraryRetrievalProfile:
    """Resolve an exact current or admitted historical retrieval identity."""

    profile = library_retrieval_profile_by_id(profile_id)
    if canonical_digest(profile.model_dump(mode="json")) == profile_digest:
        return profile
    if (
        profile_id == _RAGI_HYBRID_QWEN3_4B_CLEAN_RERANKER_V4_HISTORICAL_PROFILE.profile_id
        and profile_digest
        == _RAGI_HYBRID_QWEN3_4B_CLEAN_RERANKER_V4_HISTORICAL_DIGEST
        and canonical_digest(
            _RAGI_HYBRID_QWEN3_4B_CLEAN_RERANKER_V4_HISTORICAL_PROFILE.model_dump(
                mode="json"
            )
        )
        == profile_digest
    ):
        return _RAGI_HYBRID_QWEN3_4B_CLEAN_RERANKER_V4_HISTORICAL_PROFILE
    raise ValueError(
        "unknown historical library retrieval profile identity: "
        f"{profile_id} at {profile_digest}"
    )


class JointEvidencePlanner(Protocol):
    def select(
        self,
        *,
        query: str,
        candidates: tuple[RetrievalPoolCandidate, ...],
        source_text_by_candidate_id: dict[str, str],
        final_evidence_depth: int,
        protected_lexical_count: int,
    ) -> EvidenceRecoverySelection: ...


class RetrievalQueryPlanner(Protocol):
    def plan(
        self,
        *,
        query: str,
        candidates: tuple[RetrievalPoolCandidate, ...],
        source_text_by_candidate_id: dict[str, str],
    ) -> RetrievalQueryPlan: ...


class PlannedJointEvidencePlanner(Protocol):
    def select_with_query_plan(
        self,
        *,
        query: str,
        query_plan: RetrievalQueryPlan,
        candidates: tuple[RetrievalPoolCandidate, ...],
        source_text_by_candidate_id: dict[str, str],
        final_evidence_depth: int,
        protected_lexical_count: int,
    ) -> EvidenceRecoverySelection: ...


@dataclass(frozen=True)
class _LocalLibraryIndexBundle:
    cache_key: str
    leaves: dict[str, IndexedLeaf]
    documents: dict[str, StoredDocument]
    lexical: LocalLexicalIndex | None
    dense: LocalDenseIndex | None
    paragraph_documents: Mapping[str, LocalIndexDocument]
    paragraph_lexical: (
        LocalIndexDocumentLexicalIndex | PersistentLocalIndexDocumentLexicalIndex | None
    )
    build_ms: float


@dataclass(frozen=True)
class _LocalLibraryProviderCatalogue:
    cache_key: str
    representations: Mapping[str, RepresentationArtifact]
    parent_representation_ids: Collection[str]
    leaves: dict[str, IndexedLeaf]
    atomic_leaves: dict[str, IndexedLeaf]
    paragraph_evidence_by_representation_id: Mapping[str, IndexedLeaf]
    continuation_evidence_by_child_representation_id: Mapping[str, IndexedLeaf]
    paragraph_evidence_leaves: Mapping[str, IndexedLeaf]
    representation_id_by_paragraph_evidence_leaf_id: Mapping[str, str]
    documents: dict[str, StoredDocument]


class _DocumentScopedIndexedLeaves(dict[str, IndexedLeaf]):
    """Dictionary-compatible leaf catalogue with bounded identity lookup."""

    def __init__(self, leaves: Iterable[IndexedLeaf]) -> None:
        super().__init__()
        leaf_ids_by_document_id: dict[str, list[str]] = {}
        for leaf in leaves:
            self[leaf.leaf_id] = leaf
            leaf_ids_by_document_id.setdefault(leaf.document_id, []).append(leaf.leaf_id)
        self._leaf_ids_by_document_id = {
            document_id: tuple(leaf_ids)
            for document_id, leaf_ids in leaf_ids_by_document_id.items()
        }

    def find_by_source_identity(
        self,
        *,
        document_id: str,
        content_digest: str,
    ) -> Iterator[IndexedLeaf]:
        return (
            self[leaf_id]
            for leaf_id in self._leaf_ids_by_document_id.get(document_id, ())
            if self[leaf_id].content_digest == content_digest
        )


class LocalLibraryIndexCacheStats(BaseModel):
    """Bounded-cache work counters that contain no query or source text."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    entries: int = Field(ge=0)
    hits: int = Field(ge=0)
    misses: int = Field(ge=0)
    evictions: int = Field(ge=0)
    lexical_builds: int = Field(ge=0)
    dense_builds: int = Field(ge=0)


class LocalLibraryIndexCache:
    """Thread-safe bounded cache of immutable indexes scoped to a corpus generation."""

    def __init__(self, *, max_entries: int = 4, persistent_root: Path | None = None) -> None:
        if max_entries < 1 or max_entries > 64:
            raise ValueError("local index cache size must be between 1 and 64")
        self.max_entries = max_entries
        self.persistent_root = persistent_root
        self._lock = Lock()
        self._entries: OrderedDict[str, _LocalLibraryIndexBundle] = OrderedDict()
        self._catalogues: OrderedDict[str, _LocalLibraryProviderCatalogue] = OrderedDict()
        self._source_states: dict[
            tuple[str, str, tuple[str, ...]], dict[str, CurrentSourceState]
        ] = {}
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._lexical_builds = 0
        self._dense_builds = 0

    def acquire(
        self,
        snapshot: CorpusSnapshot,
        profile: LibraryRetrievalProfile,
        *,
        paragraph_bundles: tuple[ParagraphRepresentationBundle, ...] = (),
        representation_catalogue: FileBackedRepresentationCatalogue | None = None,
        cancellation: Event | None = None,
    ) -> tuple[_LocalLibraryIndexBundle, bool]:
        key = _index_cache_key(snapshot, profile)
        with self._lock:
            cached = self._entries.get(key)
            if cached is not None:
                self._entries.move_to_end(key)
                self._hits += 1
                return cached, True
            catalogue = self._acquire_catalogue_locked(
                snapshot,
                paragraph_bundles,
                representation_catalogue=representation_catalogue,
            )
            bundle = _build_index_bundle(
                snapshot,
                profile,
                cache_key=key,
                paragraph_bundles=paragraph_bundles,
                representation_catalogue=representation_catalogue,
                persistent_root=self.persistent_root,
                cancellation=cancellation,
                catalogue=catalogue,
            )
            self._entries[key] = bundle
            self._misses += 1
            self._lexical_builds += 1
            self._dense_builds += int(bundle.dense is not None)
            if len(self._entries) > self.max_entries:
                _, evicted = self._entries.popitem(last=False)
                if isinstance(
                    evicted.paragraph_lexical,
                    PersistentLocalIndexDocumentLexicalIndex,
                ):
                    evicted.paragraph_lexical.close()
                self._evictions += 1
            return bundle, False

    def acquire_catalogue(
        self,
        snapshot: CorpusSnapshot,
        paragraph_bundles: tuple[ParagraphRepresentationBundle, ...],
        *,
        representation_catalogue: FileBackedRepresentationCatalogue | None = None,
    ) -> _LocalLibraryProviderCatalogue:
        with self._lock:
            return self._acquire_catalogue_locked(
                snapshot,
                paragraph_bundles,
                representation_catalogue=representation_catalogue,
            )

    def _acquire_catalogue_locked(
        self,
        snapshot: CorpusSnapshot,
        paragraph_bundles: tuple[ParagraphRepresentationBundle, ...],
        *,
        representation_catalogue: FileBackedRepresentationCatalogue | None = None,
    ) -> _LocalLibraryProviderCatalogue:
        key = _provider_catalogue_key(
            snapshot,
            paragraph_bundles,
            file_backed=representation_catalogue is not None,
        )
        cached = self._catalogues.get(key)
        if cached is not None:
            self._catalogues.move_to_end(key)
            return cached
        catalogue = _build_provider_catalogue(
            snapshot,
            paragraph_bundles,
            representation_catalogue=representation_catalogue,
        )
        self._catalogues[key] = catalogue
        while len(self._catalogues) > self.max_entries:
            evicted_key, _evicted = self._catalogues.popitem(last=False)
            stale = [key for key in self._source_states if key[0] == evicted_key]
            for state_key in stale:
                del self._source_states[state_key]
        return catalogue

    def acquire_source_states(
        self,
        *,
        catalogue_key: str,
        tenant_scope: str,
        access_scope: tuple[str, ...],
        build: Callable[[], dict[str, CurrentSourceState]],
    ) -> dict[str, CurrentSourceState]:
        key = (catalogue_key, tenant_scope, access_scope)
        with self._lock:
            cached = self._source_states.get(key)
            if cached is not None:
                return cached
            states = build()
            self._source_states[key] = states
            return states

    def clear(self) -> None:
        """Release idle in-memory indexes while keeping persistent index files."""
        with self._lock:
            for bundle in self._entries.values():
                if isinstance(bundle.paragraph_lexical, PersistentLocalIndexDocumentLexicalIndex):
                    bundle.paragraph_lexical.close()
            self._entries.clear()
            self._catalogues.clear()
            self._source_states.clear()

    def stats(self) -> LocalLibraryIndexCacheStats:
        with self._lock:
            return LocalLibraryIndexCacheStats(
                entries=len(self._entries),
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                lexical_builds=self._lexical_builds,
                dense_builds=self._dense_builds,
            )


class LocalLibraryProvider:
    """No-fee hybrid provider backed by reconstructed source leaves."""

    name = "local-document-library"

    def __init__(
        self,
        snapshot: CorpusSnapshot,
        *,
        top_k: int = 5,
        profile: LibraryRetrievalProfile = REFERENCE_BM25_PROFILE,
        joint_evidence_planner: JointEvidencePlanner | None = None,
        query_planner: RetrievalQueryPlanner | None = None,
        index_cache: LocalLibraryIndexCache | None = None,
        request_started_ns: int | None = None,
        paragraph_bundles: tuple[ParagraphRepresentationBundle, ...] = (),
        representation_catalogue: FileBackedRepresentationCatalogue | None = None,
        question_requirement_plan: QuestionRequirementPlan | None = None,
        plan_document_ids: Mapping[str, str] | None = None,
        semantic_authoritative: bool = False,
        caption_discovery_enabled: bool = False,
        verified_continuation: Callable[[RepresentationArtifact], bool] | None = None,
        native_continuation: Callable[[IndexedLeaf, IndexedLeaf], bool] | None = None,
        table_composite_guard: RetainedTableCompositeGuard | None = None,
        pdf_original_fallback: Callable[[StoredDocument], PdfOriginalFallbackReceipt | None] | None = None,
        learned_dense_runtime: LearnedDenseRuntime | None = None,
        learned_reranker_runtime: LearnedRerankerRuntime | None = None,
        prepared_paragraph_index: PersistentLocalIndexDocumentLexicalIndex | None = None,
        internal_reference_runtime: InternalReferenceRuntime | None = None,
        internal_reference_runtime_factory: Callable[[], InternalReferenceRuntime] | None = None,
        progress: QuestionProgressCallback | None = None,
        cancellation: Event | None = None,
    ) -> None:
        if top_k < 1 or top_k > 20:
            raise ValueError("local library top_k must be between 1 and 20")
        self.snapshot = snapshot
        self.top_k = top_k
        self.profile = profile
        self.joint_evidence_planner = joint_evidence_planner
        self.query_planner = query_planner
        self.question_requirement_plan = question_requirement_plan
        self._plan_document_ids = dict(plan_document_ids) if plan_document_ids is not None else None
        self.semantic_authoritative = semantic_authoritative
        self._verified_continuation = verified_continuation or self._mapped_continuation
        self._native_continuation = native_continuation
        self._table_composite_guard = table_composite_guard
        self.pdf_original_fallback = pdf_original_fallback
        self.caption_discovery_enabled = caption_discovery_enabled
        self.learned_dense_runtime = learned_dense_runtime
        self.learned_reranker_runtime = learned_reranker_runtime
        self.internal_reference_runtime = internal_reference_runtime
        self._internal_reference_runtime_factory = internal_reference_runtime_factory
        self._internal_reference_runtime_lock = Lock()
        self.progress = progress
        self.cancellation = cancellation
        self._reference_candidate_sets: dict[str, tuple[ReferenceTargetCandidate, ...]] = {}
        self._prepared_reference_candidates: dict[str, tuple[ReferenceTargetCandidate, ...]] = {}
        self._request_started_ns = request_started_ns
        if profile.candidate_pool_depth < top_k:
            raise ValueError("local retrieval candidate pool cannot be smaller than top_k")
        if (profile.learned_fusion_profile is None) != (learned_dense_runtime is None):
            raise ValueError(
                "learned retrieval profile and authenticated dense runtime must be supplied together"
            )
        if learned_dense_runtime is not None:
            if profile.paragraph_mode == "none":
                raise ValueError("learned retrieval requires paragraph representations")
            if learned_dense_runtime.fusion_profile != profile.learned_fusion_profile:
                raise ValueError("learned runtime fusion profile differs from retrieval profile")
            if (
                learned_dense_runtime.index.index_profile.profile_id
                != profile.learned_index_profile_id
            ):
                raise ValueError("learned runtime index profile differs from retrieval profile")
            if (
                learned_dense_runtime.index.row_map.generation_id
                != snapshot.generation.generation_id
            ):
                raise ValueError("learned runtime index belongs to another corpus generation")
        if (profile.reranker_profile is None) != (learned_reranker_runtime is None):
            raise ValueError("reranker profile and authenticated runtime must be supplied together")
        if learned_reranker_runtime is not None:
            if learned_reranker_runtime.profile != profile.reranker_profile:
                raise ValueError("reranker runtime profile differs from retrieval profile")
            if learned_reranker_runtime.provider.profile != learned_reranker_runtime.model_profile:
                raise ValueError("reranker provider identity differs from its runtime")
        configured_reference_runtimes = sum(
            item is not None
            for item in (internal_reference_runtime, internal_reference_runtime_factory)
        )
        if configured_reference_runtimes > 1:
            raise ValueError("internal-reference runtime and factory are mutually exclusive")
        if (profile.reference_traversal_policy is None) != (
            configured_reference_runtimes == 0
        ):
            raise ValueError(
                "reference traversal profile and authenticated runtime must be supplied together"
            )
        if internal_reference_runtime is not None:
            self._validate_internal_reference_runtime(internal_reference_runtime)
        if (
            profile.kind
            in {
                RetrievalProfileKind.joint_evidence,
                RetrievalProfileKind.decomposed_joint_evidence,
            }
            and joint_evidence_planner is None
        ):
            raise ValueError("joint-evidence retrieval requires a planner")
        if (
            profile.kind
            not in {
                RetrievalProfileKind.joint_evidence,
                RetrievalProfileKind.decomposed_joint_evidence,
            }
            and joint_evidence_planner is not None
        ):
            raise ValueError("joint-evidence planner is valid only for its retrieval profile")
        if profile.kind == RetrievalProfileKind.decomposed_joint_evidence and query_planner is None:
            raise ValueError("decomposed retrieval requires a query planner")
        if (
            profile.kind == RetrievalProfileKind.decomposed_joint_evidence
            and joint_evidence_planner is not None
            and not callable(getattr(joint_evidence_planner, "select_with_query_plan", None))
        ):
            raise ValueError("decomposed retrieval requires a planned evidence selector")
        if (
            profile.kind != RetrievalProfileKind.decomposed_joint_evidence
            and query_planner is not None
        ):
            raise ValueError("query planner is valid only for decomposed retrieval")
        self.calls = 0
        self.search_calls = 0
        self.planner_calls = 0
        if prepared_paragraph_index is not None and index_cache is not None:
            raise ValueError("a prepared paragraph index cannot be combined with a working-copy cache")
        self._index_cache = index_cache
        self._prepared_paragraph_index = prepared_paragraph_index
        self._index_bundle: _LocalLibraryIndexBundle | None = None
        self._index_cache_hit: bool | None = None
        self._index_cache_enabled = index_cache is not None
        if profile.paragraph_mode != "none" and snapshot.schema_version not in {
            "super-rag-library-corpus.v5",
            "super-rag-library-corpus.v6",
        }:
            raise ValueError("paragraph retrieval requires a paragraph-aware corpus snapshot")
        if (
            profile.paragraph_mode != "none"
            and not paragraph_bundles
            and representation_catalogue is None
        ):
            raise ValueError("paragraph retrieval requires authenticated representation bundles")
        if profile.paragraph_mode == "none" and (
            paragraph_bundles or representation_catalogue is not None
        ):
            paragraph_bundles = ()
            representation_catalogue = None
        self._paragraph_bundles = paragraph_bundles
        self._representation_catalogue = representation_catalogue
        catalogue = (
            index_cache.acquire_catalogue(
                snapshot,
                paragraph_bundles,
                representation_catalogue=representation_catalogue,
            )
            if index_cache is not None
            else _build_provider_catalogue(
                snapshot,
                paragraph_bundles,
                representation_catalogue=representation_catalogue,
            )
        )
        self._catalogue_key = catalogue.cache_key
        self._representations = catalogue.representations
        self._parent_representation_ids = catalogue.parent_representation_ids
        self._leaves = catalogue.leaves
        self._atomic_leaves = catalogue.atomic_leaves
        self._paragraph_evidence_by_representation_id = (
            catalogue.paragraph_evidence_by_representation_id
        )
        self._continuation_evidence_by_child_representation_id = (
            catalogue.continuation_evidence_by_child_representation_id
        )
        self._paragraph_evidence_leaves = catalogue.paragraph_evidence_leaves
        self._representation_id_by_paragraph_evidence_leaf_id = (
            catalogue.representation_id_by_paragraph_evidence_leaf_id
        )
        self._documents = catalogue.documents
        self._projected_fallback_leaves: dict[str, IndexedLeaf] = {}
        self._projected_fallback_by_document: dict[str, tuple[IndexedLeaf, ...]] = {}
        self._retrieval_representation_id_by_leaf_id: dict[str, str] = {}
        self._last_retrieval_latency_ms: float | None = None
        self._last_time_to_first_evidence_ms: float | None = None
        self._last_lane_search_calls = 0
        self._last_search_calls = 0
        self._last_query_planner_calls = 0
        self._last_evidence_planner_calls = 0
        self._last_planner_calls = 0
        self._last_retrieval_task_observations: tuple[RetrievalTaskObservation, ...] = ()
        self._paragraph_documents: Mapping[str, LocalIndexDocument] = {}
        self._raw_figure_roster_lock = Lock()
        self._raw_figure_reference_roster: tuple[RawFigureReferenceMention, ...] = ()
        self._raw_figure_retrieval_wave_count = 0
        self._caption_discovery_roster: tuple[CaptionDiscoveryMention, ...] = ()
        self._caption_discovery_omitted_identity_count = 0
        self._paragraph_index: (
            LocalIndexDocumentLexicalIndex | PersistentLocalIndexDocumentLexicalIndex | None
        ) = None

    @property
    def raw_figure_reference_roster(self) -> tuple[RawFigureReferenceMention, ...]:
        """Return the accumulated raw figure roster for this provider's question."""
        with self._raw_figure_roster_lock:
            return self._raw_figure_reference_roster

    @property
    def caption_discovery_roster(self) -> tuple[CaptionDiscoveryMention, ...]:
        """Return the separate, bounded caption-discovery roster for this question."""
        with self._raw_figure_roster_lock:
            return self._caption_discovery_roster

    def reset_raw_figure_reference_roster(self) -> None:
        """Start a fresh roster when deliberately reusing this provider for another question."""
        with self._raw_figure_roster_lock:
            self._raw_figure_reference_roster = ()
            self._raw_figure_retrieval_wave_count = 0
            self._caption_discovery_roster = ()
            self._caption_discovery_omitted_identity_count = 0

    def _discover_caption_discovery_wave(
        self,
        *,
        retrieval_wave: int,
        paragraph_lane_specs: tuple[_ParagraphQueryLaneSpec, ...],
        lexical_hits_by_lane: Mapping[str, tuple[LocalIndexDocumentSearchHit, ...]],
        dense_observations: tuple[DenseLaneObservation, ...],
        allowed_document_ids: frozenset[str],
    ) -> tuple[tuple[CaptionDiscoveryMention, ...], CaptionDiscoveryTraceEvent]:
        """Search planned queries over captions only within documents already selected.

        This lane has its own small lexical index and never contributes a hit to
        paragraph fusion, the Qwen reranker, or the passage evidence pool.
        """

        active_generation_id = self.snapshot.generation.generation_id
        globally_authorized_documents = allowed_document_ids or frozenset(self._documents)
        lane_doc_ids: dict[str, list[str]] = {}
        selected_document_order: list[str] = []
        for lane in paragraph_lane_specs[:_MAX_CAPTION_DISCOVERY_QUERY_LANES_PER_WAVE]:
            lane_scope = globally_authorized_documents
            if lane.allowed_document_ids is not None:
                lane_scope = lane_scope & lane.allowed_document_ids
            selected_for_lane: list[str] = []

            def include_index_document(
                index_document_id: str,
                *,
                lane_scope: frozenset[str] = lane_scope,
                selected_for_lane: list[str] = selected_for_lane,
            ) -> None:
                indexed = self._paragraph_documents.get(index_document_id)
                if indexed is None or indexed.document_id not in lane_scope:
                    return
                if indexed.document_id not in self._documents:
                    return
                if indexed.document_id not in selected_for_lane:
                    selected_for_lane.append(indexed.document_id)
                if indexed.document_id not in selected_document_order:
                    selected_document_order.append(indexed.document_id)

            for hit in lexical_hits_by_lane.get(lane.lane_id, ()):
                include_index_document(hit.index_document_id)
            for observation in dense_observations:
                if observation.lane_id != lane.lane_id:
                    continue
                for dense_hit in observation.hits:
                    include_index_document(dense_hit.index_document_id)
            lane_doc_ids[lane.lane_id] = selected_for_lane

        selected_document_ids = selected_document_order[
            :_MAX_CAPTION_DISCOVERY_DOCUMENTS_PER_WAVE
        ]
        omitted_selected_document_count = max(
            0,
            len(selected_document_order) - len(selected_document_ids),
        )
        selected_document_set = frozenset(selected_document_ids)
        public_caption_leaves: list[IndexedLeaf] = []
        omitted_caption_leaf_count = 0
        for leaf in self._atomic_leaves.values():
            if (
                leaf.generation_id != active_generation_id
                or leaf.document_id not in selected_document_set
                or leaf.modality != "caption"
                or _FIGURE_CAPTION_LABEL.match(leaf.text) is None
                or len(leaf.element_ids) != 1
                or text_digest(leaf.text) != leaf.content_digest
            ):
                continue
            document = self._documents.get(leaf.document_id)
            if document is None:
                continue
            source = self._source_leaf(leaf)
            policy = _policy(source, document)
            if (
                source.generation_id != active_generation_id
                or source.document_id != leaf.document_id
                or source.source_modality != "caption"
                or source.content_digest != leaf.content_digest
                or policy.access_class != AccessClass.public
                or policy.document_status.value != "active"
            ):
                continue
            if len(public_caption_leaves) < _MAX_CAPTION_DISCOVERY_CAPTIONS_PER_WAVE:
                public_caption_leaves.append(leaf)
            else:
                omitted_caption_leaf_count += 1
        indexed_caption_leaves = public_caption_leaves
        captions_by_id = {leaf.leaf_id: leaf for leaf in indexed_caption_leaves}
        indexed_caption_document_ids = frozenset(
            leaf.document_id for leaf in indexed_caption_leaves
        )
        raw_hits: dict[
            tuple[str, str, str, str],
            tuple[CaptionDiscoveryMention, list[CaptionDiscoveryOrigin]],
        ] = {}
        caption_hit_count = 0
        caption_lane_depth_limit_reached = False
        lanes_to_search = paragraph_lane_specs[:_MAX_CAPTION_DISCOVERY_QUERY_LANES_PER_WAVE]
        for lane in lanes_to_search:
            lane_documents = tuple(
                document_id
                for document_id in lane_doc_ids.get(lane.lane_id, ())
                if document_id in selected_document_set
                and document_id in indexed_caption_document_ids
            )
            if not lane_documents or not indexed_caption_leaves:
                continue
            lane_captions = tuple(
                leaf
                for leaf in indexed_caption_leaves
                if leaf.document_id in lane_documents
            )
            if not lane_captions:
                continue
            caption_index = LocalLexicalIndex(lane_captions)
            local_hits = caption_index.search(
                lane.query,
                top_k=_MAX_CAPTION_DISCOVERY_IDENTITIES_PER_WAVE + 1,
                allowed_document_ids=frozenset(lane_documents),
            )
            caption_lane_depth_limit_reached = (
                caption_lane_depth_limit_reached
                or len(local_hits) > _MAX_CAPTION_DISCOVERY_IDENTITIES_PER_WAVE
            )
            for caption_hit in local_hits:
                caption_hit_count += 1
                leaf = captions_by_id[caption_hit.leaf_id]
                document = self._documents[leaf.document_id]
                match = _FIGURE_CAPTION_LABEL.match(leaf.text)
                if match is None:
                    continue
                printed_label = match.group(1)
                normalized_label = _normalized_figure_label(printed_label)
                source = self._source_leaf(leaf)
                origin = CaptionDiscoveryOrigin(
                    retrieval_wave=retrieval_wave,
                    lane_id=lane.lane_id,
                    method=RetrievalMethod.bm25,
                    native_rank=caption_hit.rank,
                    native_score=caption_hit.score,
                    query_digest=text_digest(lane.query),
                    generation_id=active_generation_id,
                    document_id=leaf.document_id,
                    document_raw_digest=document.raw_digest,
                    printed_label=printed_label,
                    normalized_label=normalized_label,
                    caption_leaf_id=leaf.leaf_id,
                    caption_content_digest=leaf.content_digest,
                    caption_element_id=source.element_ids[0],
                )
                key = (
                    active_generation_id,
                    leaf.document_id,
                    normalized_label,
                    leaf.leaf_id,
                )
                existing = raw_hits.get(key)
                if existing is None:
                    mention = CaptionDiscoveryMention(
                        generation_id=active_generation_id,
                        document_id=leaf.document_id,
                        document_raw_digest=document.raw_digest,
                        printed_label=printed_label,
                        normalized_label=normalized_label,
                        caption_leaf_id=leaf.leaf_id,
                        caption_content_digest=leaf.content_digest,
                        caption_element_id=source.element_ids[0],
                        origins=(origin,),
                    )
                    raw_hits[key] = (mention, [origin])
                else:
                    mention, origins = existing
                    if origin not in origins:
                        origins.append(origin)
                    raw_hits[key] = (mention, origins)

        unique_hits: list[CaptionDiscoveryMention] = []
        for mention, origins in raw_hits.values():
            retained_origins = tuple(origins[:_MAX_CAPTION_DISCOVERY_ORIGINS_PER_IDENTITY])
            unique_hits.append(
                replace(
                    mention,
                    origins=retained_origins,
                    omitted_origin_count=max(
                        0,
                        len(origins) - len(retained_origins),
                    ),
                )
            )
        wave_mentions = tuple(
            unique_hits[:_MAX_CAPTION_DISCOVERY_IDENTITIES_PER_WAVE]
        )
        event = CaptionDiscoveryTraceEvent(
            retrieval_wave=retrieval_wave,
            planned_query_lane_count=len(lanes_to_search),
            omitted_planned_query_lane_count=max(
                0,
                len(paragraph_lane_specs) - len(lanes_to_search),
            ),
            selected_public_document_count=len(
                {
                    leaf.document_id for leaf in indexed_caption_leaves
                }
            ),
            omitted_selected_document_count=omitted_selected_document_count,
            indexed_caption_leaf_count=len(indexed_caption_leaves),
            omitted_caption_leaf_count=omitted_caption_leaf_count,
            caption_hit_count=caption_hit_count,
            caption_lane_depth_limit_reached=caption_lane_depth_limit_reached,
            unique_identity_count_in_wave=len(unique_hits),
            omitted_identity_count_at_wave_cap=max(
                0,
                len(unique_hits) - len(wave_mentions),
            ),
            unique_identity_count_after_merge=0,
            roster_identity_bound=_MAX_CAPTION_DISCOVERY_IDENTITIES_PER_QUESTION,
            omitted_identity_occurrence_count_after_roster_cap=0,
            trace_identity_count=0,
            omitted_trace_identity_count=0,
            identities=(),
        )
        return wave_mentions, event

    def resolve_caption_discovery_roster(
        self,
        *,
        authorized_document_raw_digests: frozenset[str],
        allowed_access_classes: frozenset[AccessClass],
        allowed_access_scope: frozenset[str],
        figure_target_resolver: Callable[..., str | None],
        figure_asset_resolver: Callable[..., ResolvedFigureAsset | None],
    ) -> tuple[CaptionDiscoveryResolution, ...]:
        """Authenticate discovered captions separately from explicit citations."""

        with self._raw_figure_roster_lock:
            roster = self._caption_discovery_roster
        trace = getattr(self, "qa_trace", None)
        try:
            results = self._resolve_caption_discovery_roster(
                roster=roster,
                authorized_document_raw_digests=authorized_document_raw_digests,
                allowed_access_classes=allowed_access_classes,
                allowed_access_scope=allowed_access_scope,
                figure_target_resolver=figure_target_resolver,
                figure_asset_resolver=figure_asset_resolver,
            )
        except BaseException:
            if trace is not None:
                trace.record(
                    "returned_chunks",
                    "Caption-discovery asset resolution",
                    CaptionDiscoveryResolutionTraceEvent(
                        status="incomplete",
                        candidate_identity_count=len(roster),
                    ).model_dump_json(indent=2),
                )
            raise
        if trace is not None:
            resolved_count = sum(item.resolved for item in results)
            trace.record(
                "returned_chunks",
                "Caption-discovery asset resolution",
                CaptionDiscoveryResolutionTraceEvent(
                    status="completed",
                    candidate_identity_count=len(roster),
                    attempted_identity_count=len(results),
                    resolved_count=resolved_count,
                    rejected_count=len(results) - resolved_count,
                ).model_dump_json(indent=2),
            )
        return results

    def record_zero_budget_figure_asset_resolution(self) -> None:
        """Record the rosters without attempting asset resolution or image reads."""

        trace = getattr(self, "qa_trace", None)
        if trace is None:
            return
        with self._raw_figure_roster_lock:
            raw_count = len(self._raw_figure_reference_roster)
            caption_count = len(self._caption_discovery_roster)
        trace.record(
            "returned_chunks",
            "Raw referenced-figure asset resolution",
            RawFigureResolutionTraceEvent(
                status="completed",
                candidate_identity_count=raw_count,
                attempted_identity_count=0,
                resolved_count=0,
                rejected_count=0,
            ).model_dump_json(indent=2),
        )
        trace.record(
            "returned_chunks",
            "Caption-discovery asset resolution",
            CaptionDiscoveryResolutionTraceEvent(
                status="completed",
                candidate_identity_count=caption_count,
                attempted_identity_count=0,
                resolved_count=0,
                rejected_count=0,
            ).model_dump_json(indent=2),
        )

    def _resolve_caption_discovery_roster(
        self,
        *,
        roster: tuple[CaptionDiscoveryMention, ...],
        authorized_document_raw_digests: frozenset[str],
        allowed_access_classes: frozenset[AccessClass],
        allowed_access_scope: frozenset[str],
        figure_target_resolver: Callable[..., str | None],
        figure_asset_resolver: Callable[..., ResolvedFigureAsset | None],
    ) -> tuple[CaptionDiscoveryResolution, ...]:
        """Revalidate exact caption and image identities against the active snapshot."""

        active_generation_id = self.snapshot.generation.generation_id
        active_leaves = {
            leaf.leaf_id: leaf
            for leaf in self.snapshot.leaves
            if leaf.generation_id == active_generation_id
        }
        public_classes = frozenset({AccessClass.public})
        public_scope = frozenset({"public"})

        def rejected(
            mention: CaptionDiscoveryMention,
            reason: CaptionDiscoveryRejectionReason,
        ) -> CaptionDiscoveryResolution:
            return CaptionDiscoveryResolution(mention=mention, rejection_reason=reason)

        results: list[CaptionDiscoveryResolution] = []
        for mention in roster:
            if mention.generation_id != active_generation_id:
                results.append(
                    rejected(mention, CaptionDiscoveryRejectionReason.inactive_generation)
                )
                continue
            document = self._documents.get(mention.document_id)
            if document is None:
                results.append(
                    rejected(mention, CaptionDiscoveryRejectionReason.document_not_active)
                )
                continue
            if (
                document.raw_digest != mention.document_raw_digest
                or document.raw_digest not in authorized_document_raw_digests
            ):
                results.append(
                    rejected(
                        mention,
                        CaptionDiscoveryRejectionReason.document_digest_not_authorized,
                    )
                )
                continue
            if (
                allowed_access_classes != public_classes
                or allowed_access_scope != public_scope
            ):
                results.append(
                    rejected(mention, CaptionDiscoveryRejectionReason.request_scope_not_public)
                )
                continue

            matching_captions = tuple(
                leaf
                for leaf in active_leaves.values()
                if leaf.document_id == mention.document_id
                and leaf.modality == "caption"
                and (match := _FIGURE_CAPTION_LABEL.match(leaf.text)) is not None
                and _normalized_figure_label(match.group(1)) == mention.normalized_label
            )
            if not matching_captions:
                results.append(
                    rejected(mention, CaptionDiscoveryRejectionReason.missing_caption)
                )
                continue
            if len(matching_captions) != 1:
                results.append(
                    rejected(mention, CaptionDiscoveryRejectionReason.ambiguous_caption)
                )
                continue
            caption_leaf = matching_captions[0]
            caption_source = self._source_leaf(caption_leaf)
            exact_label_match = _FIGURE_CAPTION_LABEL.match(caption_leaf.text)
            if (
                exact_label_match is None
                or exact_label_match.group(1) != mention.printed_label
                or _normalized_figure_label(exact_label_match.group(1))
                != mention.normalized_label
            ):
                results.append(
                    rejected(
                        mention,
                        CaptionDiscoveryRejectionReason.caption_label_mismatch,
                    )
                )
                continue
            if (
                caption_leaf.leaf_id != mention.caption_leaf_id
                or caption_source.content_digest != mention.caption_content_digest
                or caption_source.content_digest != text_digest(caption_leaf.text)
                or len(caption_source.element_ids) != 1
                or caption_source.element_ids[0] != mention.caption_element_id
                or caption_source.generation_id != active_generation_id
                or caption_source.document_id != mention.document_id
                or caption_source.source_modality != "caption"
            ):
                results.append(
                    rejected(mention, CaptionDiscoveryRejectionReason.stale_caption)
                )
                continue
            caption_policy = _policy(caption_source, document)
            if (
                caption_policy.access_class not in public_classes
                or caption_policy.document_status.value != "active"
            ):
                results.append(
                    rejected(
                        mention,
                        CaptionDiscoveryRejectionReason.caption_policy_not_public,
                    )
                )
                continue

            authenticated_origin = next(
                (
                    origin
                    for origin in mention.origins
                    if origin.generation_id == active_generation_id
                    and origin.document_id == mention.document_id
                    and origin.document_raw_digest == document.raw_digest
                    and origin.printed_label == mention.printed_label
                    and origin.normalized_label == mention.normalized_label
                    and origin.caption_leaf_id == caption_leaf.leaf_id
                    and origin.caption_content_digest == caption_source.content_digest
                    and origin.caption_element_id == caption_source.element_ids[0]
                    and origin.retrieval_wave >= 1
                    and origin.retrieval_wave <= self._raw_figure_retrieval_wave_count
                    and origin.native_rank >= 1
                    and origin.method == RetrievalMethod.bm25
                    and _SHA256_DIGEST.fullmatch(origin.query_digest) is not None
                ),
                None,
            )
            if authenticated_origin is None:
                results.append(
                    rejected(mention, CaptionDiscoveryRejectionReason.stale_caption)
                )
                continue

            caption_evidence = ClaimEvidence(
                source_leaf=caption_source,
                source_text=caption_leaf.text,
                source_policy=caption_policy,
            )
            try:
                target_figure_element_id = figure_target_resolver(
                    generation_id=active_generation_id,
                    document_id=mention.document_id,
                    caption_element_id=caption_source.element_ids[0],
                    authorized_document_raw_digests=authorized_document_raw_digests,
                )
            except (OSError, ValueError):
                results.append(
                    rejected(
                        mention,
                        CaptionDiscoveryRejectionReason.marker_asset_rejected,
                    )
                )
                continue
            if target_figure_element_id is None:
                results.append(
                    rejected(
                        mention,
                        CaptionDiscoveryRejectionReason.missing_marker_asset,
                    )
                )
                continue
            matching_figures = tuple(
                leaf
                for leaf in active_leaves.values()
                if leaf.document_id == mention.document_id
                and leaf.modality == "figure"
                and target_figure_element_id in leaf.element_ids
            )
            if len(matching_figures) != 1:
                results.append(
                    rejected(
                        mention,
                        CaptionDiscoveryRejectionReason.marker_asset_binding_mismatch,
                    )
                )
                continue
            figure_source = self._source_leaf(matching_figures[0])
            figure_policy = _policy(figure_source, document)
            if (
                figure_source.generation_id != active_generation_id
                or figure_source.document_id != mention.document_id
                or figure_source.source_modality != "figure"
                or figure_policy.access_class not in public_classes
                or figure_policy.document_status.value != "active"
            ):
                results.append(
                    rejected(
                        mention,
                        CaptionDiscoveryRejectionReason.figure_policy_not_public,
                    )
                )
                continue
            try:
                asset = figure_asset_resolver(
                    generation_id=active_generation_id,
                    document_id=mention.document_id,
                    figure_element_id=target_figure_element_id,
                    authorized_document_raw_digests=authorized_document_raw_digests,
                )
            except (OSError, ValueError):
                results.append(
                    rejected(
                        mention,
                        CaptionDiscoveryRejectionReason.marker_asset_rejected,
                    )
                )
                continue
            if asset is None:
                results.append(
                    rejected(
                        mention,
                        CaptionDiscoveryRejectionReason.missing_marker_asset,
                    )
                )
                continue
            if (
                asset.figure_element_id != target_figure_element_id
                or asset.generation_id != active_generation_id
                or asset.document_id != mention.document_id
                or asset.document_raw_digest != document.raw_digest
                or asset.caption_element_id != caption_source.element_ids[0]
                or asset.caption_text != caption_leaf.text
                or not asset.asset_id.startswith("marker-figure-")
                or asset.asset_id
                != "marker-figure-" + asset.image_sha256.removeprefix("sha256:")
                or not asset.image_path.is_file()
                or asset.image_path.is_symlink()
            ):
                results.append(
                    rejected(
                        mention,
                        CaptionDiscoveryRejectionReason.marker_asset_binding_mismatch,
                    )
                )
                continue
            results.append(
                CaptionDiscoveryResolution(
                    mention=mention,
                    authenticated_origin=authenticated_origin,
                    caption=caption_evidence,
                    asset=asset,
                )
            )
        return tuple(results)

    def resolve_raw_figure_reference_roster(
        self,
        *,
        authorized_document_raw_digests: frozenset[str],
        allowed_access_classes: frozenset[AccessClass],
        allowed_access_scope: frozenset[str],
        figure_target_resolver: Callable[..., str | None],
        figure_asset_resolver: Callable[..., ResolvedFigureAsset | None],
    ) -> tuple[RawFigureReferenceResolution, ...]:
        """Resolve the roster and trace honest completed or incomplete counts."""

        qa_trace = getattr(self, "qa_trace", None)
        with self._raw_figure_roster_lock:
            raw_figure_roster = self._raw_figure_reference_roster
        candidate_identity_count = len(raw_figure_roster)
        try:
            results = self._resolve_raw_figure_reference_roster(
                raw_figure_roster=raw_figure_roster,
                authorized_document_raw_digests=authorized_document_raw_digests,
                allowed_access_classes=allowed_access_classes,
                allowed_access_scope=allowed_access_scope,
                figure_target_resolver=figure_target_resolver,
                figure_asset_resolver=figure_asset_resolver,
            )
        except BaseException:
            if qa_trace is not None:
                qa_trace.record(
                    "returned_chunks",
                    "Raw referenced-figure asset resolution",
                    RawFigureResolutionTraceEvent(
                        status="incomplete",
                        candidate_identity_count=candidate_identity_count,
                    ).model_dump_json(indent=2),
                )
            raise
        if qa_trace is not None:
            resolved_count = sum(item.resolved for item in results)
            qa_trace.record(
                "returned_chunks",
                "Raw referenced-figure asset resolution",
                RawFigureResolutionTraceEvent(
                    status="completed",
                    candidate_identity_count=candidate_identity_count,
                    attempted_identity_count=len(results),
                    resolved_count=resolved_count,
                    rejected_count=len(results) - resolved_count,
                ).model_dump_json(indent=2),
            )
        return results

    def _resolve_raw_figure_reference_roster(
        self,
        *,
        raw_figure_roster: tuple[RawFigureReferenceMention, ...],
        authorized_document_raw_digests: frozenset[str],
        allowed_access_classes: frozenset[AccessClass],
        allowed_access_scope: frozenset[str],
        figure_target_resolver: Callable[..., str | None],
        figure_asset_resolver: Callable[..., ResolvedFigureAsset | None],
    ) -> tuple[RawFigureReferenceResolution, ...]:
        """Resolve every raw mention through an active public caption and Marker asset.

        Raw roster entries carry no source policy. Rebuild that policy from active
        source leaves, require the exact authorized document digest, and only then
        ask the store to open the caption's Marker image asset. This stage does not
        send or interpret image content.
        """

        public_classes = frozenset({AccessClass.public})
        public_scope = frozenset({"public"})
        active_generation_id = self.snapshot.generation.generation_id
        active_leaves = {
            leaf.leaf_id: leaf
            for leaf in self.snapshot.leaves
            if leaf.generation_id == active_generation_id
        }

        def rejected(
            mention: RawFigureReferenceMention,
            reason: RawFigureReferenceRejectionReason,
        ) -> RawFigureReferenceResolution:
            return RawFigureReferenceResolution(mention=mention, rejection_reason=reason)

        results: list[RawFigureReferenceResolution] = []
        for mention in raw_figure_roster:
            if mention.generation_id != active_generation_id:
                results.append(
                    rejected(mention, RawFigureReferenceRejectionReason.inactive_generation)
                )
                continue
            document = self._documents.get(mention.document_id)
            if document is None:
                results.append(
                    rejected(mention, RawFigureReferenceRejectionReason.document_not_active)
                )
                continue
            if document.raw_digest not in authorized_document_raw_digests:
                results.append(
                    rejected(
                        mention,
                        RawFigureReferenceRejectionReason.document_digest_not_authorized,
                    )
                )
                continue
            if (
                allowed_access_classes != public_classes
                or allowed_access_scope != public_scope
            ):
                results.append(
                    rejected(
                        mention,
                        RawFigureReferenceRejectionReason.request_scope_not_public,
                    )
                )
                continue

            authenticated_origins: list[RawFigureReferenceOrigin] = []
            origin_policy_failed = False
            for origin in mention.origins:
                indexed = self._paragraph_documents.get(origin.index_document_id)
                hit_representation = self._representations.get(origin.representation_id)
                parent = self._representations.get(origin.parent_representation_id)
                if (
                    indexed is None
                    or indexed.document_id != mention.document_id
                    or indexed.representation_id != origin.representation_id
                    or hit_representation is None
                    or indexed.generation_id
                    != hit_representation.reference.generation_id
                    or hit_representation.reference.representation_id
                    != origin.representation_id
                    or tuple(hit_representation.reference.source_leaf_ids)
                    != indexed.source_leaf_ids
                    or parent is None
                    or parent.reference.generation_id
                    != hit_representation.reference.generation_id
                    or parent.reference.representation_id != origin.parent_representation_id
                    or tuple(parent.reference.source_leaf_ids) != origin.source_leaf_ids
                    or hit_representation.parent_representation_id
                    not in {None, origin.parent_representation_id}
                    or (
                        hit_representation.parent_representation_id is not None
                        and hit_representation.reference.representation_id
                        not in parent.child_representation_ids
                    )
                    or not set(hit_representation.reference.source_leaf_ids).issubset(
                        parent.reference.source_leaf_ids
                    )
                    or parent.retrieval_text is None
                    or mention.normalized_label
                    not in {
                        _normalized_figure_label(label)
                        for label in _explicit_figure_reference_labels(parent.retrieval_text)
                    }
                    or not origin.source_leaf_ids
                ):
                    continue
                origin_leaves = tuple(
                    active_leaves.get(leaf_id) for leaf_id in origin.source_leaf_ids
                )
                if any(
                    leaf is None
                    or leaf.document_id != mention.document_id
                    or leaf.modality not in _RAW_FIGURE_ORIGIN_MODALITIES
                    for leaf in origin_leaves
                ):
                    continue
                origin_policies = tuple(
                    _policy(self._source_leaf(leaf), document)
                    for leaf in origin_leaves
                    if leaf is not None
                )
                if any(
                    policy.access_class not in public_classes
                    or policy.document_status.value != "active"
                    for policy in origin_policies
                ):
                    origin_policy_failed = True
                    continue
                authenticated_source_leaves = tuple(
                    self._source_leaf(leaf) for leaf in origin_leaves if leaf is not None
                )
                if (
                    tuple(leaf.leaf_id for leaf in authenticated_source_leaves)
                    != origin.source_leaf_ids
                    or any(
                        leaf.generation_id != active_generation_id
                        or leaf.document_id != mention.document_id
                        for leaf in authenticated_source_leaves
                    )
                ):
                    continue
                authenticated_origins.append(
                    replace(origin, source_leaves=authenticated_source_leaves)
                )

            if not authenticated_origins:
                reason = (
                    RawFigureReferenceRejectionReason.origin_policy_not_public
                    if origin_policy_failed
                    else RawFigureReferenceRejectionReason.stale_origin
                )
                results.append(rejected(mention, reason))
                continue

            captions = tuple(
                leaf
                for leaf in self.snapshot.leaves
                if leaf.generation_id == active_generation_id
                and leaf.document_id == mention.document_id
                and leaf.modality == "caption"
                and (match := _FIGURE_CAPTION_LABEL.match(leaf.text)) is not None
                and _normalized_figure_label(match.group(1)) == mention.normalized_label
            )
            if not captions:
                results.append(
                    rejected(mention, RawFigureReferenceRejectionReason.missing_caption)
                )
                continue
            if len(captions) != 1:
                results.append(
                    rejected(mention, RawFigureReferenceRejectionReason.ambiguous_caption)
                )
                continue
            caption_leaf = captions[0]
            caption_source = self._source_leaf(caption_leaf)
            caption_policy = _policy(caption_source, document)
            if (
                caption_source.generation_id != active_generation_id
                or caption_source.document_id != mention.document_id
                or caption_source.source_modality != "caption"
                or not caption_source.element_ids
                or caption_source.content_digest != caption_leaf.content_digest
                or text_digest(caption_leaf.text) != caption_source.content_digest
                or caption_policy.access_class not in public_classes
                or caption_policy.document_status.value != "active"
                or allowed_access_scope != public_scope
            ):
                results.append(
                    rejected(
                        mention,
                        RawFigureReferenceRejectionReason.caption_policy_not_public,
                    )
                )
                continue

            if len(caption_source.element_ids) != 1:
                results.append(
                    rejected(mention, RawFigureReferenceRejectionReason.ambiguous_caption)
                )
                continue

            caption_evidence = ClaimEvidence(
                source_leaf=caption_source,
                source_text=caption_leaf.text,
                source_policy=caption_policy,
            )
            try:
                target_figure_element_id = figure_target_resolver(
                    generation_id=active_generation_id,
                    document_id=mention.document_id,
                    caption_element_id=caption_source.element_ids[0],
                    authorized_document_raw_digests=authorized_document_raw_digests,
                )
            except (OSError, ValueError):
                results.append(
                    rejected(mention, RawFigureReferenceRejectionReason.marker_asset_rejected)
                )
                continue
            if target_figure_element_id is None:
                results.append(
                    rejected(mention, RawFigureReferenceRejectionReason.missing_marker_asset)
                )
                continue
            matching_figure_leaves = tuple(
                leaf
                for leaf in self.snapshot.leaves
                if leaf.generation_id == active_generation_id
                and leaf.document_id == mention.document_id
                and leaf.modality == "figure"
                and target_figure_element_id in leaf.element_ids
            )
            if len(matching_figure_leaves) != 1:
                results.append(
                    rejected(
                        mention,
                        RawFigureReferenceRejectionReason.marker_asset_binding_mismatch,
                    )
                )
                continue
            figure_source = self._source_leaf(matching_figure_leaves[0])
            figure_policy = _policy(figure_source, document)
            if (
                figure_policy.access_class not in public_classes
                or figure_policy.document_status.value != "active"
                or figure_source.document_id != mention.document_id
                or figure_source.generation_id != active_generation_id
                or figure_source.source_modality != "figure"
            ):
                results.append(
                    rejected(
                        mention,
                        RawFigureReferenceRejectionReason.figure_policy_not_public,
                    )
                )
                continue
            try:
                asset = figure_asset_resolver(
                    generation_id=active_generation_id,
                    document_id=mention.document_id,
                    figure_element_id=target_figure_element_id,
                    authorized_document_raw_digests=authorized_document_raw_digests,
                )
            except (OSError, ValueError):
                results.append(
                    rejected(mention, RawFigureReferenceRejectionReason.marker_asset_rejected)
                )
                continue
            if asset is None:
                results.append(
                    rejected(mention, RawFigureReferenceRejectionReason.missing_marker_asset)
                )
                continue
            matching_figure_leaves = tuple(
                leaf
                for leaf in matching_figure_leaves
                if asset.figure_element_id in leaf.element_ids
            )
            if (
                asset.figure_element_id != target_figure_element_id
                or asset.generation_id != active_generation_id
                or asset.document_id != mention.document_id
                or asset.document_raw_digest != document.raw_digest
                or asset.caption_element_id != caption_source.element_ids[0]
                or asset.caption_text != caption_leaf.text
                or len(matching_figure_leaves) != 1
                or not asset.image_path.is_file()
                or asset.image_path.is_symlink()
            ):
                results.append(
                    rejected(
                        mention,
                        RawFigureReferenceRejectionReason.marker_asset_binding_mismatch,
                    )
                )
                continue
            results.append(
                RawFigureReferenceResolution(
                    mention=mention,
                    authenticated_origins=tuple(authenticated_origins),
                    caption=caption_evidence,
                    asset=asset,
                )
            )
        return tuple(results)

    def retrieve(self, query: str, *, generation: GenerationRef) -> RetrievalObservation:
        started_ns = perf_counter_ns()
        self.calls += 1
        if generation != self.snapshot.generation:
            raise ValueError("local provider was asked to search another corpus generation")
        if self.profile.paragraph_mode != "none":
            return self._retrieve_paragraph(
                query,
                started_ns=started_ns,
                allowed_document_ids=frozenset(),
            )
        bundle = self._ensure_index_bundle()
        retrieval_started_ns = perf_counter_ns()
        lexical = bundle.lexical
        if lexical is None:
            raise RuntimeError("source-leaf retrieval index is unavailable")
        dense = bundle.dense
        pool_depth = min(self.profile.candidate_pool_depth, len(bundle.leaves))
        lexical_hits = lexical.search(query, top_k=pool_depth)
        lexical_hits = tuple(hit for hit in lexical_hits if self.table_source_is_citable(self._leaves[hit.leaf_id]))
        lane_search_calls = 1
        search_calls = 1
        query_planner_calls = 0
        evidence_planner_calls = 0
        planner_call_diagnostics: tuple[dict[str, object], ...] = ()
        dense_hits: tuple[LocalSearchHit, ...] = ()
        recovery: EvidenceRecoverySelection | None = None
        query_plan: RetrievalQueryPlan | None = None
        lane_hits: dict[str, tuple[LocalSearchHit, ...]] = {"retrieval-lane:original": lexical_hits}
        if self.profile.kind == RetrievalProfileKind.dense_hash_control:
            assert dense is not None
            dense_hits = dense.search(query, top_k=pool_depth)
            search_calls += 1
            ranked_ids = tuple(hit.leaf_id for hit in dense_hits[: self.top_k])
        elif self.profile.kind == RetrievalProfileKind.hybrid_hash_control:
            assert dense is not None
            dense_hits = dense.search(query, top_k=pool_depth)
            search_calls += 1
            ranked_ids = _fused_leaf_ids(lexical_hits, dense_hits, top_k=self.top_k)
        elif self.profile.kind == RetrievalProfileKind.bm25_source_quota:
            ranked_ids = _source_quota_leaf_ids(
                query=query,
                lexical_hits=lexical_hits,
                documents=self._documents,
                leaves=self._leaves,
                top_k=self.top_k,
                protected_count=self.profile.protected_lexical_count,
            )
        elif self.profile.kind in {
            RetrievalProfileKind.joint_evidence,
            RetrievalProfileKind.decomposed_joint_evidence,
        }:
            planner = self.joint_evidence_planner
            assert planner is not None
            semantic_call_start = getattr(planner, "semantic_call_count", 0)
            if not lexical_hits:
                candidates: tuple[RetrievalPoolCandidate, ...] = ()
                ranked_ids = ()
            elif self.profile.kind == RetrievalProfileKind.decomposed_joint_evidence:
                decomposition_planner = self.query_planner
                assert decomposition_planner is not None
                original_candidates = tuple(
                    _recovery_candidate(hit, self._leaves[hit.leaf_id]) for hit in lexical_hits
                )
                original_text = {
                    candidate.candidate_id: self._leaves[candidate.leaf_id].text
                    for candidate in original_candidates
                }
                query_plan = decomposition_planner.plan(
                    query=query,
                    candidates=original_candidates,
                    source_text_by_candidate_id=original_text,
                )
                query_planner_calls += 1
                if query_plan.query_digest != text_digest(query):
                    raise ValueError("retrieval query plan is bound to another query")
                if query_plan.lanes[0].query != query:
                    raise ValueError("retrieval query plan changed the original query lane")
                lane_hits = {query_plan.lanes[0].lane_id: lexical_hits}
                for lane in query_plan.lanes[1:]:
                    lane_hits[lane.lane_id] = lexical.search(
                        lane.query,
                        top_k=pool_depth,
                    )
                    lane_search_calls += 1
                    search_calls += 1
                candidates = fuse_retrieval_query_lanes(
                    query_plan=query_plan,
                    lane_candidates={
                        lane_id: tuple(
                            _recovery_candidate(hit, self._leaves[hit.leaf_id]).model_copy(
                                update={"lane_ranks": {lane_id: hit.rank}}
                            )
                            for hit in hits
                        )
                        for lane_id, hits in lane_hits.items()
                    },
                    pool_depth=pool_depth,
                    protected_lexical_count=min(self.profile.protected_lexical_count, self.top_k),
                )
            else:
                candidates = tuple(
                    _recovery_candidate(hit, self._leaves[hit.leaf_id]) for hit in lexical_hits
                )
            if candidates:
                candidates = canonical_candidate_pool(candidates)
                source_text_by_candidate_id = {
                    candidate.candidate_id: self._leaves[candidate.leaf_id].text
                    for candidate in candidates
                }
                final_depth = min(self.top_k, len(candidates))
                original_candidate_count = len(candidates)
                if query_plan is not None:
                    original_lane_id = query_plan.lanes[0].lane_id
                    original_candidate_count = sum(
                        original_lane_id in candidate.lane_ranks for candidate in candidates
                    )
                protected_count = min(
                    self.profile.protected_lexical_count,
                    final_depth,
                    original_candidate_count,
                )
                if query_plan is not None:
                    planned = cast(PlannedJointEvidencePlanner, planner)
                    recovery = planned.select_with_query_plan(
                        query=query,
                        query_plan=query_plan,
                        candidates=candidates,
                        source_text_by_candidate_id=source_text_by_candidate_id,
                        final_evidence_depth=final_depth,
                        protected_lexical_count=protected_count,
                    )
                else:
                    recovery = planner.select(
                        query=query,
                        candidates=candidates,
                        source_text_by_candidate_id=source_text_by_candidate_id,
                        final_evidence_depth=final_depth,
                        protected_lexical_count=protected_count,
                    )
                evidence_planner_calls += 1
                _validate_recovery_selection(
                    recovery,
                    expected_profile=self.profile.kind,
                    candidates=candidates,
                    final_evidence_depth=final_depth,
                    protected_lexical_count=protected_count,
                )
                candidate_by_id = {item.candidate_id: item for item in candidates}
                ranked_ids = tuple(
                    candidate_by_id[candidate_id].leaf_id
                    for candidate_id in recovery.final_candidate_ids
                )
                diagnostics_since = getattr(planner, "diagnostics_since", None)
                if callable(diagnostics_since):
                    planner_call_diagnostics = tuple(diagnostics_since(semantic_call_start))
        else:
            ranked_ids = tuple(hit.leaf_id for hit in lexical_hits[: self.top_k])
        selected = tuple(
            leaf for leaf_id in ranked_ids if self.table_source_is_citable(leaf := self._leaves[leaf_id])
        )
        first_evidence_ms = (
            perf_counter_ns() - (self._request_started_ns or started_ns)
        ) / 1_000_000
        self._last_time_to_first_evidence_ms = first_evidence_ms
        source_leaves = tuple(self._source_leaf(leaf) for leaf in selected)
        returned = {
            source.evidence_id: leaf.text
            for source, leaf in zip(source_leaves, selected, strict=True)
        }
        observation = RetrievalObservation(
            provider_name=self.name,
            source_leaves=source_leaves,
            answer_text="\n\n".join(
                f"{leaf.text} {source.citation_label}"
                for source, leaf in zip(source_leaves, selected, strict=True)
            ),
            diagnostics={
                "implementation": self.profile.profile_id,
                "retrieval_kind": self.profile.kind.value,
                "top_k": self.top_k,
                "candidate_pool_depth": pool_depth,
                "returned_leaf_ids": list(ranked_ids),
                "returned_scores": [
                    next(
                        (hit.score for hit in lexical_hits if hit.leaf_id == leaf_id),
                        None,
                    )
                    for leaf_id in ranked_ids
                ],
                "lexical_candidate_ids": [hit.leaf_id for hit in lexical_hits],
                "dense_candidate_ids": [hit.leaf_id for hit in dense_hits],
                "lexical_index_digest": lexical.receipt.index_digest,
                "dense_index_digest": (dense.receipt.index_digest if dense is not None else None),
                "dense_index_built": dense is not None,
                "index_cache_enabled": self._index_cache_enabled,
                "index_cache_hit": self._index_cache_hit,
                "index_cache_key": bundle.cache_key,
                "index_build_ms": (0.0 if self._index_cache_hit else bundle.build_ms),
                "cached_index_original_build_ms": bundle.build_ms,
                "time_to_first_evidence_ms": first_evidence_ms,
                "retrieval_latency_ms": 0.0,
                "joint_evidence_selection": (
                    recovery.model_dump(mode="json") if recovery is not None else None
                ),
                "retrieval_query_plan": (
                    query_plan.model_dump(mode="json") if query_plan is not None else None
                ),
                "retrieval_lane_candidate_ids": {
                    lane_id: [hit.leaf_id for hit in hits]
                    for lane_id, hits in sorted(lane_hits.items())
                },
                "retrieval_lane_search_calls": lane_search_calls,
                "retrieval_search_calls": search_calls,
                "retrieval_query_planner_calls": query_planner_calls,
                "retrieval_evidence_planner_calls": evidence_planner_calls,
                "retrieval_planner_calls": (query_planner_calls + evidence_planner_calls),
                "retrieval_planner_call_diagnostics": list(planner_call_diagnostics),
                "corpus_calls": self.calls,
            },
            returned_text_by_evidence_id=returned,
            source_policy_records=tuple(
                _policy(source, self._documents[source.document_id]) for source in source_leaves
            ),
        )
        self._last_retrieval_latency_ms = (perf_counter_ns() - retrieval_started_ns) / 1_000_000
        self._last_lane_search_calls = lane_search_calls
        self._last_search_calls = search_calls
        self._last_query_planner_calls = query_planner_calls
        self._last_evidence_planner_calls = evidence_planner_calls
        self._last_planner_calls = query_planner_calls + evidence_planner_calls
        self.search_calls += search_calls
        self.planner_calls += self._last_planner_calls
        observation.diagnostics["retrieval_latency_ms"] = self._last_retrieval_latency_ms
        return observation

    def _page_safe_evidence(
        self, representation_id: str,
    ) -> tuple[IndexedLeaf, ...]:
        """Keep legacy materialization stable; split only new retrieval support."""
        artifact = self._representations[representation_id]
        sources = tuple(self._atomic_leaves[key] for key in artifact.reference.source_leaf_ids)
        pages = set(artifact.page_indexes) | {leaf.page_index for leaf in sources}
        if len(pages) == 1 and None not in pages:
            return (self._paragraph_evidence_by_representation_id[representation_id],)
        if artifact.child_representation_ids:
            leaves = tuple(leaf for child_id in artifact.child_representation_ids
                           for leaf in self._page_safe_evidence(child_id))
        else:
            leaves = self._projected_source_evidence(sources)
        result = tuple({leaf.leaf_id: leaf for leaf in leaves}.values())
        for leaf in result:
            self._retrieval_representation_id_by_leaf_id.setdefault(leaf.leaf_id, representation_id)
        return result

    def _projected_source_evidence(
        self, sources: tuple[IndexedLeaf, ...],
    ) -> tuple[IndexedLeaf, ...]:
        # Legacy projections contain reconstructed page-local source runs; some
        # original visual-line IDs are absent. Reuse exactly those existing runs.
        result: dict[str, IndexedLeaf] = {}
        for source in sources:
            document_id = source.document_id
            projected = self._projected_fallback_by_document.get(document_id)
            if projected is None:
                projected = reconstruct_retrieval_evidence(tuple(
                    leaf for leaf in self._atomic_leaves.values()
                    if leaf.document_id == document_id
                ))
                self._projected_fallback_by_document[document_id] = projected
            for leaf in projected:
                if (leaf.page_index == source.page_index
                        and set(leaf.element_ids).intersection(source.element_ids)):
                    result.setdefault(leaf.leaf_id, leaf)
                    self._projected_fallback_leaves.setdefault(leaf.leaf_id, leaf)
        return tuple(result.values())

    def _page_safe_complete_scope(
        self, leaves: tuple[IndexedLeaf, ...],
    ) -> tuple[IndexedLeaf, ...]:
        expanded: dict[str, IndexedLeaf] = {}
        for leaf in leaves:
            representation_id = self._representation_id_by_paragraph_evidence_leaf_id.get(leaf.leaf_id)
            for item in (self._page_safe_evidence(representation_id)
                         if representation_id is not None else (leaf,)):
                expanded.setdefault(item.leaf_id, item)
        result = tuple(expanded.values())
        if (len(result) > self.profile.maximum_complete_scope_evidence_items
                or sum(len(leaf.text) for leaf in result)
                > self.profile.parent_context_budget_characters):
            return ()
        return result

    def structural_parent(self, representation_id: str) -> RepresentationArtifact | None:
        """Locate a ranked representation's parent in the pinned catalogue."""
        artifact = self._representations.get(representation_id)
        if artifact is None:
            return None
        return self.structural_neighbour(artifact.parent_representation_id or representation_id)

    def _mapped_continuation(self, artifact: RepresentationArtifact) -> bool:
        if artifact.reference.generator_version != "super-rag-paragraph-representations.v2":
            return False
        previous = self._representations.get(artifact.previous_representation_id or "")
        return (
            previous is not None
            and previous.next_representation_id == artifact.reference.representation_id
            and continues_unfinished_text(
                previous.retrieval_text or "", artifact.retrieval_text or "",
                verified_prose=_native_prose_boundary(previous, artifact, self._atomic_leaves),
            )
        )

    def structural_neighbour(
        self, representation_id: str,
    ) -> RepresentationArtifact | None:
        if representation_id not in self._parent_representation_ids:
            return None
        return self._representations[representation_id]

    def retrieve_structural_context(
        self,
        representation_ids: tuple[str, ...],
        *,
        generation: GenerationRef,
    ) -> RetrievalObservation:
        """Rehydrate exact authenticated paragraph parents selected by the runner."""

        started_ns = perf_counter_ns()
        if generation != self.snapshot.generation:
            raise ValueError("structural retrieval requested another corpus generation")
        if self.profile.paragraph_mode == "none":
            raise ValueError("structural retrieval requires paragraph representations")
        if not representation_ids:
            raise ValueError("structural retrieval requires at least one representation")
        if len(representation_ids) > 4:
            raise ValueError("structural retrieval exceeds the fixed neighbour ceiling")
        if len(representation_ids) != len(set(representation_ids)):
            raise ValueError("structural retrieval contains duplicate representations")

        unknown = sorted(set(representation_ids) - set(self._parent_representation_ids))
        if unknown:
            raise ValueError(f"structural retrieval names unknown paragraph parents: {unknown}")
        representations = tuple(self._representations[item] for item in representation_ids)
        evidence_by_id = {
            leaf.leaf_id: (leaf, item)
            for item in representation_ids for leaf in self._page_safe_evidence(item)
        }
        evidence_leaves = tuple(pair[0] for pair in evidence_by_id.values())
        source_leaves = tuple(self._source_leaf(leaf) for leaf in evidence_leaves)
        returned = {
            source.evidence_id: leaf.text
            for source, leaf in zip(source_leaves, evidence_leaves, strict=True)
        }
        latency_ms = (perf_counter_ns() - started_ns) / 1_000_000
        return RetrievalObservation(
            provider_name=self.name,
            source_leaves=source_leaves,
            answer_text="\n\n".join(
                representation.retrieval_text or "" for representation in representations
            ),
            diagnostics={
                "implementation": self.profile.profile_id,
                "retrieval_kind": "authenticated_structural_context",
                "structural_representation_ids": list(representation_ids),
                "retrieval_search_calls": 0,
                "retrieval_latency_ms": latency_ms,
            },
            returned_text_by_evidence_id=returned,
            source_policy_records=tuple(
                _policy(source, self._documents[source.document_id]) for source in source_leaves
            ),
            retrieval_context=representations,
            candidate_source_leaf_ids=tuple(leaf.leaf_id for leaf in evidence_leaves),
            candidate_representation_id_by_source_leaf_id={
                leaf_id: pair[1] for leaf_id, pair in evidence_by_id.items()
            },
        )

    def recover_structural_context(
        self,
        request: StructuralContextRecoveryRequest,
        *,
        policy: StructuralContextRecoveryPolicy,
        admitted_source_leaves: tuple[SourceLeafRef, ...],
        admitted_context: tuple[RepresentationArtifact, ...],
        allowed_document_ids: frozenset[str],
        allowed_access_scope: frozenset[str],
    ) -> tuple[RetrievalObservation, StructuralContextRecoveryRecord]:
        """Resolve and rehydrate exact neighbours under a runner-issued request."""

        admitted_by_evidence_id = {leaf.evidence_id: leaf for leaf in admitted_source_leaves}
        if len(admitted_by_evidence_id) != len(admitted_source_leaves):
            raise ValueError("admitted evidence contains duplicate identities")
        unknown_anchors = sorted(set(request.anchor_evidence_ids) - set(admitted_by_evidence_id))
        if unknown_anchors:
            raise ValueError(
                f"structural recovery named evidence that was not admitted: {unknown_anchors}"
            )
        anchor_representation_by_evidence_id = {
            evidence_id: representation_id
            for evidence_id in request.anchor_evidence_ids
            if (
                representation_id := self._representation_id_by_paragraph_evidence_leaf_id.get(
                    admitted_by_evidence_id[evidence_id].leaf_id
                ) or self._retrieval_representation_id_by_leaf_id.get(
                    admitted_by_evidence_id[evidence_id].leaf_id
                )
            )
            is not None
        }
        selection = resolve_structural_neighbours(
            request=request,
            policy=policy,
            admitted_evidence_to_source_leaf_id={
                evidence_id: leaf.leaf_id for evidence_id, leaf in admitted_by_evidence_id.items()
            },
            anchor_representation_id_by_evidence_id=(anchor_representation_by_evidence_id),
            admitted_context=admitted_context,
            representation_catalog=self._representations,
            document_id_by_source_leaf_id={
                **{leaf_id: leaf.document_id for leaf_id, leaf in self._atomic_leaves.items()},
                **{leaf_id: leaf.document_id for leaf_id, leaf in self._projected_fallback_leaves.items()},
            },
            allowed_document_ids=allowed_document_ids,
            allowed_access_scope=allowed_access_scope,
        )
        if not selection.candidate_representation_ids:
            return (
                RetrievalObservation(
                    provider_name=self.name,
                    source_leaves=(),
                    answer_text="",
                    diagnostics={
                        "retrieval_kind": "authenticated_structural_context",
                        "structural_representation_ids": [],
                        "retrieval_search_calls": 0,
                    },
                ),
                selection.record,
            )
        observation = self.retrieve_structural_context(
            selection.candidate_representation_ids,
            generation=self.snapshot.generation,
        )
        envelopes = build_structural_context_envelopes(
            selection=selection,
            representation_catalog=self._representations,
        )
        observation.diagnostics["structural_context_envelopes"] = [
            envelope.model_dump(mode="json") for envelope in envelopes
        ]
        observation.diagnostics["visual_pixels_inspected"] = False
        return observation, selection.record

    def prepare_reference_resolution(
        self,
        *,
        request_id: str,
        proposal: SemanticReferenceProposal,
        mention: ReferenceMentionSpan,
    ) -> ReferenceResolutionRequest | ReferenceResolutionDecision | None:
        """Return a fixed ambiguous alias set, while keeping exact paths model-free."""

        runtime = self._require_internal_reference_runtime()
        source_evidence_leaf = self._reference_source_leaf(mention)
        mention = mention.model_copy(update={"source_order": source_evidence_leaf.source_order})
        if (
            self._matching_native_reference_observation(
                mention=mention,
                proposal=proposal,
            )
            is not None
        ):
            return None
        candidates = _reference_target_candidates(
            mention=mention,
            proposal=proposal,
            anchors=runtime.anchors_for_mention(mention, proposal),
            maximum_candidates=8,
            learned_dense_runtime=self.learned_dense_runtime,
        )
        if not candidates or (
            len(candidates) == 1 and candidates[0].method == ReferenceCandidateMethod.exact_alias
        ):
            preparation_key = _reference_preparation_key(request_id, proposal, mention)
            with self._internal_reference_runtime_lock:
                self._prepared_reference_candidates.pop(preparation_key, None)
                while len(self._prepared_reference_candidates) >= runtime.policy.maximum_mentions:
                    oldest_key = next(iter(self._prepared_reference_candidates))
                    del self._prepared_reference_candidates[oldest_key]
                self._prepared_reference_candidates[preparation_key] = candidates
            return None
        candidate_set_digest = canonical_digest(
            [candidate.model_dump(mode="json") for candidate in candidates]
        )
        self._reference_candidate_sets[candidate_set_digest] = candidates
        if runtime.store is not None and runtime.resolver_profile_digest is not None:
            cache_key = runtime.store.resolution_cache_key(
                base_manifest=runtime.artifact.manifest,
                source_mention=mention,
                resolver_profile_digest=runtime.resolver_profile_digest,
                candidate_set_digest=candidate_set_digest,
            )
            cached = runtime.store.get_resolution(cache_key)
            if cached is not None:
                return cached
        return ReferenceResolutionRequest(
            request_id=f"{request_id}:reference-resolution:{mention.mention_id}",
            proposal=proposal,
            candidates=candidates,
            candidate_set_digest=candidate_set_digest,
        )

    def recover_reference_context(
        self,
        *,
        request_id: str,
        query: str,
        proposal: SemanticReferenceProposal,
        mention: ReferenceMentionSpan,
        allowed_access_scope: frozenset[str],
        resolution_decision: ReferenceResolutionDecision | None = None,
        admit_caption: Callable[[tuple[str, ...]], bool] | None = None,
    ) -> tuple[RetrievalObservation, ReferenceFollowResult]:
        """Resolve one exact material mention and rehydrate its target normally."""

        runtime = self._require_internal_reference_runtime()
        if mention.generation_id != self.snapshot.generation.generation_id:
            raise ValueError("reference mention belongs to another corpus generation")
        if proposal.mention_id != mention.mention_id:
            raise ValueError("reference proposal belongs to another mention")
        source_evidence_leaf = self._reference_source_leaf(mention)
        mention = mention.model_copy(update={"source_order": source_evidence_leaf.source_order})

        anchors, caption_match = runtime.reference_targets(mention, proposal)
        native_observation = self._matching_native_reference_observation(
            mention=mention,
            proposal=proposal,
        )
        candidates: tuple[ReferenceTargetCandidate, ...] = ()
        prepared_candidates: tuple[ReferenceTargetCandidate, ...] | None = None
        if resolution_decision is None:
            preparation_key = _reference_preparation_key(request_id, proposal, mention)
            with self._internal_reference_runtime_lock:
                prepared_candidates = self._prepared_reference_candidates.pop(preparation_key, None)
        if resolution_decision is not None:
            candidates = self._reference_candidate_sets.get(
                resolution_decision.candidate_set_digest, ()
            )
        if prepared_candidates is not None:
            # An empty prepared result is meaningful: keep its original no-candidate outcome.
            candidates = prepared_candidates
        elif not candidates:
            candidates = _reference_target_candidates(
                mention=mention,
                proposal=proposal,
                anchors=anchors,
                maximum_candidates=8,
                learned_dense_runtime=self.learned_dense_runtime,
            )
        matching_anchor_ids = tuple(candidate.anchor_id for candidate in candidates)
        selected_anchor_ids: dict[str, str] = {}
        if (
            native_observation is None
            and len(candidates) == 1
            and candidates[0].method == ReferenceCandidateMethod.exact_alias
        ):
            selected_anchor_ids[mention.mention_id] = matching_anchor_ids[0]
        decisions_by_mention = {}
        if resolution_decision is not None:
            candidate_set_digest = canonical_digest(
                [candidate.model_dump(mode="json") for candidate in candidates]
            )
            if resolution_decision.mention_id != mention.mention_id:
                raise ValueError("reference resolution decision belongs to another mention")
            if resolution_decision.candidate_set_digest != candidate_set_digest:
                raise ValueError("reference resolution decision candidate digest differs")
            decisions_by_mention[mention.mention_id] = resolution_decision
        # Keep the full authenticated graph for traversal, but hydrate only targets
        # the bounded first hop or one native second hop can request.
        first_hop_anchor_ids = set(matching_anchor_ids)
        if native_observation is not None:
            first_hop_anchor_ids.add(native_observation.selected_anchor_id)
        reachable_anchor_ids = set(first_hop_anchor_ids)
        if runtime.policy.maximum_waves >= 2:
            for parent in anchors:
                if parent.anchor_id not in first_hop_anchor_ids:
                    continue
                reachable_anchor_ids.update(
                    observation.selected_anchor_id
                    for observation in runtime.native_observations
                    if observation.document_id == parent.document_id
                    and observation.mention.source_element_id in parent.target_element_ids
                )
        marker_target_leaves: dict[str, IndexedLeaf] = {}
        marker_caption_ids: set[str] = set()
        marker_table_ids: set[str] = set()
        for anchor in anchors:
            if anchor.anchor_id not in reachable_anchor_ids or anchor.target_kind != ReferenceTargetKind.table:
                continue
            leaves = tuple(self._atomic_leaves[leaf_id] for leaf_id in anchor.source_leaf_ids)
            if not any(leaf.modality == "table" for leaf in leaves):
                continue
            for leaf in leaves:
                if leaf.document_id != anchor.document_id or leaf.generation_id != anchor.generation_id:
                    raise ValueError("Marker reference source belongs to another document or generation")
                marker_target_leaves[leaf.leaf_id] = leaf
                if leaf.modality in {"caption", "paragraph", "heading"}:
                    marker_caption_ids.update(leaf.element_ids)
                elif leaf.modality == "table":
                    marker_table_ids.update(leaf.element_ids)
        supplemental_views = marker_table_reference_representations(
            marker_target_leaves.values(), caption_element_ids=frozenset(marker_caption_ids),
            table_element_ids=frozenset(marker_table_ids))
        if caption_match:
            for caption in caption_match.captions:
                for run in caption.runs:
                    if any(self._atomic_leaves.get(leaf.leaf_id) != leaf for leaf in run):
                        raise ValueError("caption differs from the authenticated original")
            supplemental_views.update((view.reference.representation_id, view) for view in caption_match.views)
        if any(key in self._representations for key in supplemental_views):
            raise ValueError("supplemental reference representation identity collides")
        target_passages: list[ReferenceTargetPassage] = []
        evidence_ids_by_anchor: dict[str, tuple[str, ...]] = {}
        for anchor in anchors:
            if anchor.anchor_id not in reachable_anchor_ids:
                continue
            anchor_passages: list[ReferenceTargetPassage] = []
            anchor_evidence_ids: set[str] = set()
            for representation_id in anchor.target_representation_ids:
                representation = supplemental_views.get(representation_id) or self._representations.get(representation_id)
                evidence_leaf = (
                    _representation_evidence_leaf(representation, atomic_leaves=self._atomic_leaves)
                    if representation_id in supplemental_views and representation is not None
                    else self._paragraph_evidence_by_representation_id.get(representation_id)
                )
                if representation is None or evidence_leaf is None:
                    continue
                page_evidence = ((evidence_leaf,) if representation_id in supplemental_views
                                 else self._page_safe_evidence(representation_id))
                for evidence_leaf in page_evidence:
                    # An anchor can name both a child and its parent. Expansion
                    # must retain the first authenticated passage only once.
                    if evidence_leaf.leaf_id in anchor_evidence_ids:
                        continue
                    anchor_evidence_ids.add(evidence_leaf.leaf_id)
                    passage = ReferenceTargetPassage(
                        evidence_id=evidence_leaf.leaf_id,
                        generation_id=anchor.generation_id,
                        document_id=anchor.document_id,
                        anchor_id=anchor.anchor_id,
                        representation_id=representation_id,
                        source_leaf_ids=tuple(representation.reference.source_leaf_ids),
                        text=evidence_leaf.text,
                        text_digest=evidence_leaf.content_digest,
                        access_scope=tuple(representation.reference.taint_access_scope),
                        source_order=evidence_leaf.source_order,
                    )
                    anchor_passages.append(passage)
            target_passages.extend(anchor_passages)
            if caption_match and anchor == caption_match.anchor:
                # Preserve each contiguous run separately, in printed order.
                # Decline the entire group if it cannot fit the existing limits.
                cost = sum(len(p.text) + 2 for p in anchor_passages) - 2
                evidence_ids_by_anchor[anchor.anchor_id] = (
                    tuple(p.evidence_id for p in anchor_passages)
                    if len(anchor_passages) == len(caption_match.views)
                    and len(anchor_passages) <= runtime.policy.maximum_scoped_target_hits
                    and (admit_caption is None or admit_caption(anchor.source_leaf_ids))
                    and cost <= runtime.policy.maximum_context_characters else ()
                )
                continue
            evidence_ids_by_anchor[anchor.anchor_id] = _rank_reference_target_passages(
                query=query,
                target_description=proposal.target_description,
                anchor=anchor,
                passages=tuple(anchor_passages),
                maximum_hits=runtime.policy.maximum_scoped_target_hits,
                maximum_characters=runtime.policy.maximum_context_characters,
            )
        follower = InMemoryReferenceFollower(
            anchors=anchors,
            native_observations=tuple(
                {
                    item.mention.mention_id: item
                    for item in (
                        *runtime.native_observations,
                        *((native_observation,) if native_observation is not None else ()),
                    )
                    if item.mention.mention_id != mention.mention_id or item is native_observation
                }.values()
            ),
            target_passages=tuple(target_passages),
            semantic_provider=RecordedReferenceSemanticProvider(
                proposals_by_mention={mention.mention_id: proposal},
                selected_anchor_ids_by_mention=selected_anchor_ids,
                decisions_by_mention=decisions_by_mention,
                candidates_by_mention={mention.mention_id: candidates},
            ),
            passage_selector=RecordedTargetPassageSelector(
                evidence_ids_by_anchor=evidence_ids_by_anchor
            ),
        )
        result = follower.follow(
            request_id=request_id,
            requirement_id=proposal.requirement_id,
            origin_evidence_id=proposal.evidence_id,
            origin_anchor_id=f"reference-origin:{proposal.evidence_id}",
            source_text=self._reference_source_text(mention),
            mentions=(mention,),
            allowed_access_scope=allowed_access_scope,
            policy=runtime.policy.model_copy(update={"maximum_mentions": 1, "maximum_targets": 1}),
        )
        result = _follow_second_native_reference_hop(
            initial=result,
            request_id=request_id,
            requirement_id=proposal.requirement_id,
            origin_evidence_id=proposal.evidence_id,
            allowed_access_scope=allowed_access_scope,
            policy=runtime.policy,
            anchors=anchors,
            native_observations=() if caption_match else runtime.native_observations,
            follower=follower,
        )
        anchors_by_id = {item.anchor_id: item for item in anchors}
        result = replace(
            result,
            target_kinds=tuple(
                anchors_by_id[step.target_anchor_id].target_kind
                for step in result.traversal.steps
                if step.disposition == "selected" and step.target_anchor_id in anchors_by_id
            ),
            resolution_methods=(
                "native_exact" if native_observation is not None else "semantic_alias",
            ),
        )
        if caption_match and any(p.anchor_id == caption_match.anchor.anchor_id for p in result.selected_passages):
            result = replace(result, resolution_methods=("printed_caption",), limitations=(
                *result.limitations,
                ReferenceLimitation(mention_id=mention.mention_id, reason=ReferenceUnresolvedReason.caption_only,
                                    public_message=caption_match.limitation(), candidate_count=1),
            ))
        if (
            resolution_decision is not None
            and runtime.store is not None
            and runtime.resolver_profile_digest is not None
        ):
            runtime.store.put_resolution(
                base_manifest=runtime.artifact.manifest,
                source_mention=mention,
                resolver_profile_digest=runtime.resolver_profile_digest,
                candidate_set_digest=resolution_decision.candidate_set_digest,
                decision=resolution_decision,
            )
        representation_ids = tuple(
            dict.fromkeys(item.representation_id for item in result.selected_passages)
        )
        observation = self._retrieve_reference_representations(
            representation_ids, supplemental_views=supplemental_views,
            selected_evidence_ids=frozenset(item.evidence_id for item in result.selected_passages),
        )
        observation.diagnostics.update(
            {
                "reference_traversal": result.traversal.model_dump(mode="json"),
                "reference_attachments": [
                    item.model_dump(mode="json") for item in result.attachments
                ],
                "reference_limitations": [
                    item.model_dump(mode="json") for item in result.limitations
                ],
                "reference_candidate_count": len(matching_anchor_ids),
                "reference_resolution_method": result.resolution_methods[0],
            }
        )
        if caption_match and result.resolution_methods == ("printed_caption",):
            observation.diagnostics["printed_figure_captions"] = caption_match.observations()
        return observation, result

    def _matching_native_reference_observation(
        self,
        *,
        mention: ReferenceMentionSpan,
        proposal: SemanticReferenceProposal,
    ) -> DocumentInternalReferenceObservation | None:
        runtime = self._require_internal_reference_runtime()
        candidates = tuple(
            observation
            for observation in runtime.native_observations
            if observation.document_id == mention.document_id
            and observation.mention.source_element_id == mention.source_element_id
            and (
                proposal.expected_target_kind is None
                or observation.target_kind == proposal.expected_target_kind
            )
        )
        if len(candidates) != 1:
            return None
        native = candidates[0]
        if requests_figure(mention, proposal):
            anchors = runtime.revised_anchors if runtime.revised_anchors is not None else runtime.artifact.anchors
            if native.selected_anchor_id not in {a.anchor_id for a in numbered_targets(anchors, mention, proposal)}:
                return None
        return native.model_copy(
            update={
                "observation_id": "native-reference-rebased:"
                + canonical_digest(
                    {
                        "observation_id": native.observation_id,
                        "mention_id": mention.mention_id,
                    }
                ).removeprefix("sha256:"),
                "mention": mention,
            }
        )

    def _reference_source_text(self, mention: ReferenceMentionSpan) -> str:
        return self._reference_source_leaf(mention).text

    def _reference_source_leaf(self, mention: ReferenceMentionSpan) -> IndexedLeaf:
        leaf_id = mention.source_leaf_ids[0]
        evidence_leaf = (
            self._paragraph_evidence_leaves.get(leaf_id)
            or self._projected_fallback_leaves.get(leaf_id)
            or self._atomic_leaves.get(leaf_id)
            or self._leaves.get(leaf_id)
        )
        if evidence_leaf is None:
            raise ValueError("reference mention source evidence is unavailable")
        # An unchanged paragraph bundle can predate the active generation.
        # The selected provider's snapshot pins its membership in this corpus.
        if (evidence_leaf.document_id != mention.document_id
                or mention.generation_id != self.snapshot.generation.generation_id):
            raise ValueError("reference mention source belongs to another document or generation")
        if evidence_leaf.content_digest != mention.source_text_digest:
            raise ValueError("reference mention source evidence digest differs")
        return evidence_leaf

    def _retrieve_reference_representations(
        self,
        representation_ids: tuple[str, ...],
        *, supplemental_views: Mapping[str, RepresentationArtifact] | None = None,
        selected_evidence_ids: frozenset[str] | None = None,
    ) -> RetrievalObservation:
        if not representation_ids:
            return RetrievalObservation(
                provider_name=self.name,
                source_leaves=(),
                answer_text="",
                diagnostics={
                    "retrieval_kind": "authenticated_internal_reference_context",
                    "reference_representation_ids": [],
                    "retrieval_search_calls": 0,
                },
            )
        runtime = self._require_internal_reference_runtime()
        if len(representation_ids) > runtime.policy.maximum_scoped_target_hits:
            raise ValueError("reference context exceeds its scoped target-hit bound")
        if len(representation_ids) != len(set(representation_ids)):
            raise ValueError("reference context repeats a representation")
        supplemental_views = supplemental_views or {}
        unknown = sorted(
            set(representation_ids) - set(self._paragraph_evidence_by_representation_id) - set(supplemental_views)
        )
        if unknown:
            raise ValueError(f"reference context names unknown representations: {unknown}")
        representations = tuple(supplemental_views.get(item) or self._representations[item] for item in representation_ids)
        evidence_by_id = {
            leaf.leaf_id: (leaf, item)
            for item in representation_ids
            for leaf in ((_representation_evidence_leaf(supplemental_views[item], atomic_leaves=self._atomic_leaves),)
                         if item in supplemental_views else self._page_safe_evidence(item))
            if selected_evidence_ids is None or leaf.leaf_id in selected_evidence_ids
        }
        evidence_leaves = tuple(pair[0] for pair in evidence_by_id.values())
        source_leaves = tuple(self._source_leaf(leaf) for leaf in evidence_leaves)
        returned = {
            source.evidence_id: leaf.text
            for source, leaf in zip(source_leaves, evidence_leaves, strict=True)
        }
        retained_context: list[RepresentationArtifact] = []
        context_characters = 0
        for representation in representations:
            cost = len(representation.retrieval_text or "") + (2 if retained_context else 0)
            if context_characters + cost <= runtime.policy.maximum_context_characters:
                retained_context.append(representation)
                context_characters += cost
        return RetrievalObservation(
            provider_name=self.name,
            source_leaves=source_leaves,
            answer_text="\n\n".join(item.retrieval_text or "" for item in retained_context)
                if retained_context else "\n\n".join(leaf.text for leaf in evidence_leaves),
            diagnostics={
                "implementation": self.profile.profile_id,
                "retrieval_kind": "authenticated_internal_reference_context",
                "reference_representation_ids": list(representation_ids),
                "retrieval_search_calls": 0,
            },
            returned_text_by_evidence_id=returned,
            source_policy_records=tuple(
                _policy(source, self._documents[source.document_id]) for source in source_leaves
            ),
            retrieval_context=tuple(retained_context),
            candidate_source_leaf_ids=tuple(leaf.leaf_id for leaf in evidence_leaves),
            candidate_representation_id_by_source_leaf_id={
                leaf_id: pair[1] for leaf_id, pair in evidence_by_id.items()
            },
        )

    def _require_internal_reference_runtime(self) -> InternalReferenceRuntime:
        runtime = self.internal_reference_runtime
        if runtime is not None:
            return runtime
        factory = self._internal_reference_runtime_factory
        if factory is None:
            raise ValueError("internal-reference runtime is unavailable")
        with self._internal_reference_runtime_lock:
            runtime = self.internal_reference_runtime
            if runtime is None:
                runtime = factory()
                self._validate_internal_reference_runtime(runtime)
                self.internal_reference_runtime = runtime
        return runtime

    def _validate_internal_reference_runtime(
        self,
        runtime: InternalReferenceRuntime,
    ) -> None:
        if runtime.policy != self.profile.reference_traversal_policy:
            raise ValueError("reference runtime policy differs from retrieval profile")
        if runtime.artifact.manifest.generation_id != self.snapshot.generation.generation_id:
            raise ValueError("reference runtime belongs to another corpus generation")

    def retrieve_scoped(
        self,
        query: str,
        *,
        generation: GenerationRef,
        allowed_document_ids: frozenset[str],
        query_vector_batch: DenseQueryVectorBatch | None = None,
        query_vector_scope: DenseQueryVectorScope | None = None,
    ) -> RetrievalObservation:
        """Search an authenticated document subset using the active question plan."""

        return self._retrieve_scoped(
            query,
            generation=generation,
            allowed_document_ids=allowed_document_ids,
            query_vector_batch=query_vector_batch,
            query_vector_scope=query_vector_scope,
            use_requirement_plan=True,
        )

    def retrieve_corrective_scoped(
        self,
        query: str,
        *,
        generation: GenerationRef,
        allowed_document_ids: frozenset[str],
        query_vector_batch: DenseQueryVectorBatch | None = None,
        query_vector_scope: DenseQueryVectorScope | None = None,
    ) -> RetrievalObservation:
        """Run one focused correction without replaying initial plan expansion."""

        return self._retrieve_scoped(
            query,
            generation=generation,
            allowed_document_ids=allowed_document_ids,
            query_vector_batch=query_vector_batch,
            query_vector_scope=query_vector_scope,
            use_requirement_plan=False,
        )

    def _retrieve_scoped(
        self,
        query: str,
        *,
        generation: GenerationRef,
        allowed_document_ids: frozenset[str],
        query_vector_batch: DenseQueryVectorBatch | None,
        query_vector_scope: DenseQueryVectorScope | None,
        use_requirement_plan: bool,
    ) -> RetrievalObservation:
        """Apply the common authenticated subset boundary."""

        if (query_vector_batch is None) != (query_vector_scope is None):
            raise ValueError("scoped query-vector batch and scope must be supplied together")
        if not allowed_document_ids:
            raise ValueError("scoped retrieval requires allowed documents")
        unknown = sorted(allowed_document_ids - set(self._documents))
        if unknown:
            raise ValueError(f"scoped retrieval names unknown documents: {unknown}")
        if generation != self.snapshot.generation:
            raise ValueError("local provider was asked to search another corpus generation")
        if self.profile.paragraph_mode == "none":
            raise ValueError("scoped corrective retrieval requires paragraph retrieval")
        if query_vector_batch is not None and self.learned_dense_runtime is None:
            raise ValueError("prepared query vectors require learned scoped retrieval")
        started_ns = perf_counter_ns()
        self.calls += 1
        return self._retrieve_paragraph(
            query,
            started_ns=started_ns,
            allowed_document_ids=allowed_document_ids,
            query_vector_batch=query_vector_batch,
            query_vector_scope=query_vector_scope,
            use_requirement_plan=use_requirement_plan,
        )

    def retrieve_excluding(
        self,
        query: str,
        *,
        generation: GenerationRef,
        excluded_document_ids: frozenset[str],
    ) -> RetrievalObservation:
        """Search authenticated documents not already admitted for this question."""

        unknown = sorted(excluded_document_ids - set(self._documents))
        if unknown:
            raise ValueError(f"exclusion retrieval names unknown documents: {unknown}")
        if generation != self.snapshot.generation:
            raise ValueError("local provider was asked to search another corpus generation")
        if self.profile.paragraph_mode == "none":
            raise ValueError("exclusion retrieval requires paragraph retrieval")
        remaining_document_ids = frozenset(self._documents) - excluded_document_ids
        if not remaining_document_ids:
            return RetrievalObservation(
                provider_name=self.name,
                source_leaves=(),
                answer_text="",
                diagnostics={
                    "implementation": self.profile.profile_id,
                    "retrieval_kind": "authenticated_document_exclusion",
                    "excluded_document_count": len(excluded_document_ids),
                    "retrieval_search_calls": 0,
                    "charged_duration_ms": 0,
                },
            )
        started_ns = perf_counter_ns()
        self.calls += 1
        return self._retrieve_paragraph(
            query,
            started_ns=started_ns,
            allowed_document_ids=remaining_document_ids,
            use_requirement_plan=False,
        )

    def _retrieve_paragraph(
        self,
        query: str,
        *,
        started_ns: int,
        allowed_document_ids: frozenset[str],
        query_vector_batch: DenseQueryVectorBatch | None = None,
        query_vector_scope: DenseQueryVectorScope | None = None,
        use_requirement_plan: bool = True,
    ) -> RetrievalObservation:
        active_requirement_plan = (
            self.question_requirement_plan if use_requirement_plan else None
        )
        bundle = self._ensure_index_bundle()
        paragraph_index = bundle.paragraph_lexical
        self._paragraph_documents = bundle.paragraph_documents
        self._paragraph_index = paragraph_index
        if paragraph_index is None:
            raise ValueError("paragraph retrieval index is unavailable")
        pool_depth = min(
            self.profile.candidate_pool_depth,
            len(self._paragraph_documents),
        )
        requirement_query_plan, paragraph_lane_specs = _paragraph_query_wave(
            query=query,
            requirement_plan=active_requirement_plan,
            plan_document_ids=self._plan_document_ids,
        )
        qa_trace = getattr(self, "qa_trace", None)
        if qa_trace is not None:
            qa_trace.record(
                "retrieval_queries",
                "Paragraph search wave",
                json.dumps(
                    {
                        "original_query": query,
                        "lanes": [
                            {
                                "lane_id": lane.lane_id,
                                "query": lane.query,
                                "requirement_ids": lane.requirement_ids,
                                "obligation_ids": lane.obligation_ids,
                                "allowed_document_ids": sorted(lane.allowed_document_ids or ()),
                            }
                            for lane in paragraph_lane_specs
                        ],
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
            )
        protect_distinct_lane_documents = bool(
            active_requirement_plan is not None
            and (
                active_requirement_plan.decomposed_scope_reading_required
                or AdaptiveContextMode.multi_scope
                in active_requirement_plan.adaptive_context_modes
            )
        )
        dense_observations: tuple[DenseLaneObservation, ...] = ()
        dense_query_vector_use: DenseQueryVectorUseObservation | None = None
        fusion_wave: FusedRetrievalWave | None = None
        reranker_observation: RerankerObservation | None = None
        learned_dense_fallback_reason: str | None = None
        if self.learned_dense_runtime is None:
            paragraph_lane_hits, task_observations = _run_paragraph_query_batch(
                paragraph_index,
                lane_specs=paragraph_lane_specs,
                top_k=pool_depth,
                allowed_document_ids=allowed_document_ids,
            )
        else:
            runtime = self.learned_dense_runtime
            authorized_documents = allowed_document_ids or frozenset(self._documents)
            dense_lane_scopes = {
                lane.lane_id: (
                    authorized_documents & lane.allowed_document_ids
                    if lane.allowed_document_ids is not None
                    else authorized_documents
                )
                for lane in paragraph_lane_specs
            }
            report_question_progress(
                self.progress,
                stage=QuestionProgressStage.embedding_queries,
                status=QuestionProgressStatus.started,
                safe_message="Embedding the question and planned evidence searches locally.",
            )
            report_question_progress(
                self.progress,
                stage=QuestionProgressStage.searching_dense_index,
                status=QuestionProgressStatus.started,
                safe_message="Searching the authenticated learned index by semantic similarity.",
            )
            try:
                dense_queries = tuple(
                    DenseQueryLane(lane_id=lane.lane_id, query=lane.query)
                    for lane in paragraph_lane_specs
                )
                dense_depth = min(
                    runtime.fusion_profile.candidate_depth,
                    len(runtime.index.row_map.rows),
                )
                with ThreadPoolExecutor(
                    max_workers=2, thread_name_prefix="ragi-hybrid-search"
                ) as pool:
                    lexical_future = pool.submit(
                        _run_paragraph_query_batch,
                        paragraph_index,
                        lane_specs=paragraph_lane_specs,
                        top_k=pool_depth,
                        allowed_document_ids=allowed_document_ids,
                    )
                    dense_future = pool.submit(
                        _search_paragraph_dense_wave,
                        runtime=runtime,
                        queries=dense_queries,
                        allowed_document_ids=authorized_documents,
                        allowed_document_ids_by_lane=dense_lane_scopes,
                        top_k=dense_depth,
                        query_vector_batch=query_vector_batch,
                        query_vector_scope=query_vector_scope,
                    )
                    paragraph_lane_hits, task_observations = lexical_future.result()
                    try:
                        dense_observations, dense_query_vector_use = dense_future.result()
                    except TimeoutError as exc:
                        if runtime.fusion_profile.kind not in {
                            FusionKind.protected_rrf,
                            FusionKind.protected_ranked_rrf,
                        }:
                            raise
                        learned_dense_fallback_reason = type(exc).__name__
                    except EmbeddingProviderError as exc:
                        transient_failure = exc.failure.retryable and exc.failure.code in {
                            LearnedRetrievalFailureCode.provider_unavailable,
                            LearnedRetrievalFailureCode.model_unavailable,
                            LearnedRetrievalFailureCode.timeout,
                            LearnedRetrievalFailureCode.provider_failed,
                        }
                        runtime_rejected = exc.failure.code in {
                            LearnedRetrievalFailureCode.runtime_version_unaccepted,
                            LearnedRetrievalFailureCode.runtime_behavior_mismatch,
                        }
                        if (
                            runtime.fusion_profile.kind
                            not in {FusionKind.protected_rrf, FusionKind.protected_ranked_rrf}
                            or not (transient_failure or runtime_rejected)
                        ):
                            raise
                        learned_dense_fallback_reason = exc.failure.code.value
            except Exception:
                for stage, message in (
                    (
                        QuestionProgressStage.embedding_queries,
                        "Local query embedding did not complete.",
                    ),
                    (
                        QuestionProgressStage.searching_dense_index,
                        "The learned-index search did not complete.",
                    ),
                ):
                    report_question_progress(
                        self.progress,
                        stage=stage,
                        status=QuestionProgressStatus.failed,
                        safe_message=message,
                    )
                raise
            if learned_dense_fallback_reason is None:
                report_question_progress(
                    self.progress,
                    stage=QuestionProgressStage.embedding_queries,
                    status=QuestionProgressStatus.completed,
                    safe_message="The local query embeddings are ready.",
                )
                report_question_progress(
                    self.progress,
                    stage=QuestionProgressStage.searching_dense_index,
                    status=QuestionProgressStatus.completed,
                    safe_message="The learned-index search is complete.",
                )
            else:
                for stage, message in (
                    (
                        QuestionProgressStage.embedding_queries,
                        "Local query embedding did not complete; protected lexical search remains available.",
                    ),
                    (
                        QuestionProgressStage.searching_dense_index,
                        "The learned-index search did not complete; protected lexical search remains available.",
                    ),
                ):
                    report_question_progress(
                        self.progress,
                        stage=stage,
                        status=QuestionProgressStatus.failed,
                        safe_message=message,
                    )
        paragraph_lane_hits = _prioritize_substantive_paragraph_lane_hits(
            paragraph_lane_hits,
            documents=self._paragraph_documents,
            representations=self._representations,
            verified_continuation=self._verified_continuation,
        )
        wave_mentions = _collect_raw_figure_reference_mentions(
            generation_id=self.snapshot.generation.generation_id,
            lexical_hits_by_lane=paragraph_lane_hits,
            dense_observations=dense_observations,
            documents_by_index_id=self._paragraph_documents,
            representations=self._representations,
        )
        with self._raw_figure_roster_lock:
            retrieval_wave = self._raw_figure_retrieval_wave_count + 1
            wave_mentions = tuple(
                replace(
                    item,
                    origins=tuple(
                        replace(origin, retrieval_wave=retrieval_wave)
                        for origin in item.origins
                    ),
                )
                for item in wave_mentions
            )
            previously_seen_identity_keys = frozenset(
                (item.generation_id, item.document_id, item.normalized_label)
                for item in self._raw_figure_reference_roster
            )
            self._raw_figure_reference_roster = _merge_raw_figure_reference_mentions(
                self._raw_figure_reference_roster,
                wave_mentions,
            )
            self._raw_figure_retrieval_wave_count = retrieval_wave
            if self.caption_discovery_enabled:
                caption_mentions, caption_event = self._discover_caption_discovery_wave(
                    retrieval_wave=retrieval_wave,
                    paragraph_lane_specs=paragraph_lane_specs,
                    lexical_hits_by_lane=paragraph_lane_hits,
                    dense_observations=dense_observations,
                    allowed_document_ids=allowed_document_ids,
                )
                (
                    self._caption_discovery_roster,
                    self._caption_discovery_omitted_identity_count,
                ) = _merge_caption_discovery_mentions(
                    self._caption_discovery_roster,
                    caption_mentions,
                    existing_omitted_identity_count=(
                        self._caption_discovery_omitted_identity_count
                    ),
                )
                if qa_trace is not None:
                    caption_event = _caption_discovery_trace_event(
                        caption_event,
                        roster=self._caption_discovery_roster,
                        omitted_identity_occurrence_count_after_roster_cap=(
                            self._caption_discovery_omitted_identity_count
                        ),
                    )
                    qa_trace.record(
                        "returned_chunks",
                        "Pre-fusion caption-discovery roster",
                        caption_event.model_dump_json(indent=2),
                    )
            if qa_trace is not None:
                raw_roster_event = _raw_figure_reference_trace_event(
                    retrieval_wave=retrieval_wave,
                    lexical_hits_by_lane=paragraph_lane_hits,
                    dense_observations=dense_observations,
                    lexical_requested_depth=pool_depth,
                    wave_mentions=wave_mentions,
                    previously_seen_identity_keys=previously_seen_identity_keys,
                    accumulated_roster=self._raw_figure_reference_roster,
                )
                qa_trace.record(
                    "returned_chunks",
                    "Pre-fusion raw referenced-figure roster",
                    raw_roster_event.model_dump_json(indent=2),
                )
        if qa_trace is not None:
            qa_trace.record(
                "returned_chunks",
                "Lexical and dense search candidates before fusion",
                json.dumps(
                    {
                        "lexical_lanes": {
                            lane_id: [
                                {
                                    "index_document_id": hit.index_document_id,
                                    "rank": hit.rank,
                                    "score": hit.score,
                                    "text": self._paragraph_documents[hit.index_document_id].text,
                                }
                                for hit in hits
                            ]
                            for lane_id, hits in paragraph_lane_hits.items()
                        },
                        "dense_observations": [
                            item.model_dump(mode="json") for item in dense_observations
                        ],
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
            )
        paragraph_query_lanes = tuple(item.query for item in paragraph_lane_specs)
        paragraph_hits = _union_paragraph_query_hits(tuple(paragraph_lane_hits.values()))
        if not self.semantic_authoritative:
            paragraph_hits = _prioritize_substantive_paragraph_hits(
                paragraph_hits,
                documents=self._paragraph_documents,
                representations=self._representations,
                verified_continuation=self._verified_continuation,
            )
            paragraph_hits = _prioritize_direct_answer_paragraph_hits(
                query,
                paragraph_hits,
                documents=self._paragraph_documents,
                representations=self._representations,
                verified_continuation=self._verified_continuation,
            )
        if requirement_query_plan is not None and self.learned_dense_runtime is None:
            paragraph_hits = _protect_requirement_lane_hits(
                paragraph_hits,
                lane_hits=paragraph_lane_hits,
                query_plan=requirement_query_plan,
                protected_original_count=min(
                    self.profile.protected_lexical_count,
                    self.top_k,
                ),
                documents=self._paragraph_documents,
                protect_distinct_documents=protect_distinct_lane_documents,
            )
        if self.learned_dense_runtime is not None and learned_dense_fallback_reason is None:
            report_question_progress(
                self.progress,
                stage=QuestionProgressStage.fusing_retrieval,
                status=QuestionProgressStatus.started,
                safe_message="Combining lexical and learned retrieval ranks.",
            )
            original_lane_id = paragraph_lane_specs[0].lane_id
            try:
                fusion_wave = fuse_learned_retrieval_wave(
                    lexical_hits_by_lane=paragraph_lane_hits,
                    dense_observations=dense_observations,
                    documents_by_index_id=self._paragraph_documents,
                    profile=self.learned_dense_runtime.fusion_profile,
                    original_lane_id=original_lane_id,
                    protect_distinct_documents=protect_distinct_lane_documents,
                    capture_diagnostics=(
                        self.learned_dense_runtime.diagnostic_collector is not None
                    ),
                )
                if runtime.diagnostic_collector is not None:
                    retrieval_profile_digest = canonical_digest(
                        self.profile.model_dump(mode="json")
                    )
                    reranker_profile = self.profile.reranker_profile
                    lane_query_digests = tuple(
                        RetrievalLaneQueryDigest(
                            lane_id=lane.lane_id,
                            query_digest=text_digest(lane.query),
                        )
                        for lane in paragraph_lane_specs
                    )
                    wave_id = canonical_digest(
                        {
                            "generation_id": self.snapshot.generation.generation_id,
                            "generation_manifest_digest": (
                                self.snapshot.generation.manifest_digest
                            ),
                            "paragraph_index_digest": paragraph_index.receipt.index_digest,
                            "dense_index_id": runtime.index.index_id,
                            "retrieval_profile_digest": retrieval_profile_digest,
                            "fusion_profile_digest": runtime.fusion_profile.digest,
                            "reranker_profile_digest": (
                                reranker_profile.digest if reranker_profile is not None else None
                            ),
                            "lane_query_digests": [
                                item.model_dump(mode="json") for item in lane_query_digests
                            ],
                        }
                    )
                    runtime.diagnostic_collector.record(
                        RetrievalFusionWaveDiagnostic(
                            wave_id=wave_id,
                            generation_id=self.snapshot.generation.generation_id,
                            paragraph_index_digest=paragraph_index.receipt.index_digest,
                            dense_index_id=runtime.index.index_id,
                            dense_index_profile_id=runtime.index.index_profile.profile_id,
                            dense_model_profile_digest=runtime.index.model_profile.digest,
                            retrieval_profile_id=self.profile.profile_id,
                            retrieval_profile_digest=retrieval_profile_digest,
                            fusion_profile_id=runtime.fusion_profile.profile_id,
                            fusion_profile_digest=runtime.fusion_profile.digest,
                            reranker_profile_id=(
                                reranker_profile.profile_id
                                if reranker_profile is not None
                                else None
                            ),
                            reranker_profile_digest=(
                                reranker_profile.digest
                                if reranker_profile is not None
                                else None
                            ),
                            candidate_depth=runtime.fusion_profile.candidate_depth,
                            result_depth=runtime.fusion_profile.result_depth,
                            lane_query_digests=lane_query_digests,
                            lane_pools=fusion_wave.diagnostic_lane_pools,
                            candidates=fusion_wave.diagnostic_candidates,
                            omitted_lane_pool_count=(
                                fusion_wave.diagnostic_omitted_lane_pool_count
                            ),
                            omitted_candidate_count=(
                                fusion_wave.diagnostic_omitted_candidate_count
                            ),
                            truncated=fusion_wave.diagnostic_truncated,
                        )
                    )
            except Exception:
                report_question_progress(
                    self.progress,
                    stage=QuestionProgressStage.fusing_retrieval,
                    status=QuestionProgressStatus.failed,
                    safe_message="The protected retrieval fusion did not complete.",
                )
                raise
            report_question_progress(
                self.progress,
                stage=QuestionProgressStage.fusing_retrieval,
                status=QuestionProgressStatus.completed,
                safe_message="Lexical and learned retrieval ranks were combined safely.",
            )
            paragraph_hits = tuple(
                LocalIndexDocumentSearchHit(
                    index_document_id=f"index-document:{hit.representation_id}",
                    score=hit.fused_score,
                    rank=hit.fused_rank,
                    index_kind=LocalIndexKind.dense_semantic,
                )
                for hit in fusion_wave.hits
            )
            if self.learned_reranker_runtime is not None and fusion_wave.hits:
                reranker = self.learned_reranker_runtime
                report_question_progress(
                    self.progress,
                    stage=QuestionProgressStage.reranking_evidence,
                    status=QuestionProgressStatus.started,
                    safe_message="Reranking the bounded fused evidence pool locally.",
                )
                try:
                    protected_candidate_ids = _reranker_lane_representatives(
                        fusion_wave.hits,
                        lane_ids=tuple(
                            lane.lane_id for lane in paragraph_lane_specs
                            if dense_lane_scopes[lane.lane_id]
                        ),
                    )
                    reranker_passages = {
                        hit.candidate_id: self._paragraph_documents[
                            f"index-document:{hit.representation_id}"
                        ].text
                        for hit in fusion_wave.hits
                    }
                    if qa_trace is not None:
                        from super_rag.ragi.reranker_server import (
                            format_qwen_reranker_prompt,
                        )

                        qa_trace.record(
                            "rerank_filter",
                            "Qwen reranker exact prompt text for each candidate",
                            json.dumps(
                                {
                                    "query": query,
                                    "protected_candidate_ids": sorted(protected_candidate_ids),
                                    "tokenizer_truncation_max_length": 32768,
                                    "candidates": [
                                        {
                                            "candidate_id": hit.candidate_id,
                                            "fused_rank": hit.fused_rank,
                                            "fused_score": hit.fused_score,
                                            "passage": reranker_passages[hit.candidate_id],
                                            "model_prompt": format_qwen_reranker_prompt(
                                                query,
                                                reranker_passages[hit.candidate_id],
                                            ),
                                        }
                                        for hit in fusion_wave.hits[: reranker.profile.input_depth]
                                    ],
                                },
                                indent=2,
                                ensure_ascii=False,
                            ),
                        )
                    reranked_hits, reranker_observation = rerank_fused_pool(
                        query=query,
                        fused_hits=fusion_wave.hits,
                        passages_by_candidate_id=reranker_passages,
                        profile=reranker.profile,
                        model_profile=reranker.model_profile,
                        provider=reranker.provider,
                        cancellation=reranker.cancellation,
                        protected_candidate_ids=protected_candidate_ids,
                    )
                    if qa_trace is not None:
                        qa_trace.record(
                            "rerank_filter",
                            "Qwen scores and resulting candidate order",
                            json.dumps(
                                {
                                    "observation": reranker_observation.model_dump(mode="json"),
                                    "reranked_hits": [
                                        item.model_dump(mode="json") for item in reranked_hits
                                    ],
                                },
                                indent=2,
                                ensure_ascii=False,
                            ),
                        )
                except Exception:
                    report_question_progress(
                        self.progress,
                        stage=QuestionProgressStage.reranking_evidence,
                        status=QuestionProgressStatus.failed,
                        safe_message="The selected local reranker did not complete.",
                    )
                    raise
                report_question_progress(
                    self.progress,
                    stage=QuestionProgressStage.reranking_evidence,
                    status=QuestionProgressStatus.completed,
                    safe_message="The bounded fused evidence pool was reranked locally.",
                )
                paragraph_hits = tuple(
                    LocalIndexDocumentSearchHit(
                        index_document_id=f"index-document:{hit.representation_id}",
                        score=next(
                            score.score
                            for score in reranker_observation.scores
                            if score.candidate_alias
                            == next(
                                item.candidate_alias
                                for item in reranker_observation.inputs
                                if item.candidate_id == hit.candidate_id
                            )
                        ),
                        rank=hit.fused_rank,
                        index_kind=LocalIndexKind.dense_semantic,
                    )
                    for hit in reranked_hits
                )
        # Learned fusion can still place structural fragments above coherent prose.
        # Keep that quality ordering for unreranked pools, while preserving the
        # reranker's ordering when its scores have already selected the candidates.
        paragraph_hits = _order_fused_paragraph_hits(
            paragraph_hits,
            reranked=reranker_observation is not None,
            documents=self._paragraph_documents,
            representations=self._representations,
            verified_continuation=self._verified_continuation,
        )
        material_lane_pools: dict[str, list[str]] = {}
        if active_requirement_plan is not None and requirement_query_plan is not None:
            paragraph_hits, material_lane_pools = _protect_material_lane_representatives(
                paragraph_hits, plan=active_requirement_plan, lanes=requirement_query_plan.lanes,
                lane_hits=paragraph_lane_hits, fusion=fusion_wave, reranked=reranker_observation is not None,
            )
        leaf_hits: tuple[LocalSearchHit, ...] = ()
        source_leaf_search_hits: tuple[LocalSearchHit, ...] = ()
        structured_scope = allowed_document_ids or None
        primary_scope = paragraph_lane_specs[0].allowed_document_ids
        if self._plan_document_ids is not None and primary_scope is not None:
            structured_scope = primary_scope
            if allowed_document_ids:
                structured_scope = primary_scope & allowed_document_ids
        if self.profile.paragraph_mode == "child_parent":
            conventional = self._ensure_index_bundle()
            structured_index = conventional.lexical
            if structured_index is None or structured_scope == frozenset():
                source_leaf_search_hits = ()
            elif structured_scope is not None and self.profile.pre_ranked_document_scoping:
                structured_leaf_ids = frozenset(
                    leaf.leaf_id
                    for leaf in structured_index.leaves
                    if leaf.document_id in structured_scope
                )
                source_leaf_search_hits = structured_index.search(
                    query,
                    top_k=min(self.profile.candidate_pool_depth, len(structured_leaf_ids)),
                    allowed_leaf_ids=structured_leaf_ids,
                )
            else:
                source_leaf_search_hits = structured_index.search(
                    query,
                    top_k=min(self.profile.candidate_pool_depth, len(structured_index.leaves)),
                )
            if structured_scope is not None and not self.profile.pre_ranked_document_scoping:
                source_leaf_search_hits = tuple(
                    hit
                    for hit in source_leaf_search_hits
                    if self._leaves[hit.leaf_id].document_id in structured_scope
                )
            # Paragraph representations are the coherent evidence surface for
            # ordinary prose. The second lane exists only to retain directly
            # indexed structured material, such as table cells and formulas.
            # Filter the bounded candidate pool before applying the structured
            # lane depth. Otherwise ordinary prose hits can occupy the prefix
            # and silently hide the best heading, list, reference, or table hit.
            leaf_hits = tuple(
                hit
                for hit in source_leaf_search_hits
                if _is_direct_structured_evidence_leaf(self._leaves[hit.leaf_id])
                and self.table_source_is_citable(self._leaves[hit.leaf_id])
            )[: self.top_k]
        routes: list[tuple[str, str, float, int]] = []
        if self.profile.paragraph_mode == "child_parent":
            routes = list(
                _bounded_child_parent_routes(
                    paragraph_hits,
                    leaf_hits,
                    top_k=self.top_k,
                )
            )
        else:
            routes = [
                (
                    f"paragraph_{self.profile.paragraph_mode}",
                    hit.index_document_id,
                    hit.score,
                    hit.rank,
                )
                for hit in paragraph_hits[: self.top_k]
            ]

        selected_leaves: list[IndexedLeaf] = []
        selected_leaf_ids: set[str] = set()
        contexts: list[str] = []
        context_keys: set[str] = set()
        context_artifacts: list[RepresentationArtifact] = []
        context_characters = 0
        route_diagnostics: list[dict[str, object]] = []
        returned_scores_by_leaf_id: dict[str, float] = {}
        for route_kind, identity, score, rank in routes:
            closure: tuple[str, ...]
            if route_kind == "source_leaf":
                route_leaf = self._leaves[identity]
                closure = (route_leaf.leaf_id,)
                context_text = route_leaf.text
                representation_id = None
                parent_id = None
                evidence_representation_id = None
                context_key = f"source:{route_leaf.leaf_id}"
                selected_context_artifact = None
            else:
                indexed = self._paragraph_documents[identity]
                representation = self._representations[indexed.representation_id or ""]
                context_representation = representation
                if self.profile.paragraph_mode == "child_parent":
                    context_representation = self._representations[
                        representation.parent_representation_id or ""
                    ]
                # Child passages locate precise matches. Their authenticated,
                # bounded parent is the coherent claim surface in child-parent mode.
                # This is the generative half of hierarchical retrieval: it avoids
                # reducing the eventual answer back to sentence-sized evidence.
                evidence_representation = (
                    context_representation
                    if self.profile.paragraph_mode == "child_parent"
                    else representation
                )
                continuation = self._continuation_evidence_by_child_representation_id.get(
                    representation.reference.representation_id
                )
                catalogue_continuation = continuation is not None
                if continuation is None and self._native_continuation is not None:
                    continuation = _continuation_evidence_for_child(
                        representation.reference.representation_id, representations=self._representations,
                        atomic_leaves=self._atomic_leaves,
                        evidence_by_representation_id=self._paragraph_evidence_by_representation_id,
                        native_continuation=self._native_continuation,
                    )
                page_evidence = self._page_safe_evidence(
                    evidence_representation.reference.representation_id
                )
                expanded_parent = (
                    self.profile.paragraph_mode == "child_parent"
                    and tuple(leaf.leaf_id for leaf in page_evidence) != (
                        self._paragraph_evidence_by_representation_id[
                            evidence_representation.reference.representation_id
                        ].leaf_id,
                    )
                )
                if expanded_parent:
                    # Preserve the retrieval hit's rank when its larger parent
                    # becomes several separately citable page passages.
                    page_evidence = tuple({leaf.leaf_id: leaf for leaf in (
                        *self._page_safe_evidence(representation.reference.representation_id),
                        *page_evidence,
                    )}.values())
                context_text = context_representation.retrieval_text or ""
                if continuation is not None:
                    # Only a catalogue entry can be cited as a synthetic passage.
                    # Retained document edges can also recover verified native sources.
                    continuation_sources = tuple(
                        leaf for leaf in self._atomic_leaves.values()
                        if leaf.document_id == continuation.document_id
                        and set(leaf.element_ids).intersection(continuation.element_ids)
                    )
                    pages = {leaf.page_index for leaf in continuation_sources}
                    covered = {element for leaf in continuation_sources for element in leaf.element_ids}
                    if (catalogue_continuation and pages == {continuation.page_index}
                            and set(continuation.element_ids) <= covered):
                        page_evidence = (continuation,)
                    else:
                        page_evidence = tuple({leaf.leaf_id: leaf for leaf in (
                            *page_evidence, *self._projected_source_evidence(continuation_sources),
                        )}.values())
                        context_text = context_text + "\n\n" + continuation.text
                closure = tuple(dict.fromkeys((
                    *((leaf.leaf_id for leaf in page_evidence) if expanded_parent else ()),
                    *(leaf_id for leaf in page_evidence
                      for leaf_id in (*_heading_context_leaf_ids(
                          leaf, atomic_leaves=self._atomic_leaves), leaf.leaf_id)),
                )))
                representation_id = representation.reference.representation_id
                parent_id = context_representation.reference.representation_id
                evidence_representation_id = evidence_representation.reference.representation_id
                context_key = f"representation:{parent_id}"
                selected_context_artifact = context_representation
            for leaf_id in closure:
                returned_scores_by_leaf_id.setdefault(leaf_id, score)
                resolved_leaf = (
                    self._paragraph_evidence_leaves.get(leaf_id)
                    or self._projected_fallback_leaves.get(leaf_id)
                    or self._atomic_leaves.get(leaf_id)
                    or self._leaves.get(leaf_id)
                )
                if resolved_leaf is None:
                    raise ValueError("paragraph retrieval resolved an unknown source leaf")
                if resolved_leaf.leaf_id not in selected_leaf_ids:
                    selected_leaf_ids.add(resolved_leaf.leaf_id)
                    selected_leaves.append(resolved_leaf)
            separator_cost = 2 if contexts else 0
            if (
                context_text
                and context_key not in context_keys
                and context_characters + separator_cost + len(context_text)
                <= self.profile.parent_context_budget_characters
            ):
                contexts.append(context_text)
                context_keys.add(context_key)
                context_characters += separator_cost + len(context_text)
                if selected_context_artifact is not None:
                    context_artifacts.append(selected_context_artifact)
            route_diagnostics.append(
                {
                    "route": route_kind,
                    "index_document_id": identity,
                    "representation_id": representation_id,
                    "parent_representation_id": parent_id,
                    "evidence_representation_id": evidence_representation_id,
                    "source_leaf_ids": list(closure),
                    "rank": rank,
                    "score": score,
                    "context_characters": len(context_text),
                }
            )

        adaptive_modes = set(
            active_requirement_plan.adaptive_context_modes
            if active_requirement_plan is not None
            else ()
        )
        planned_adaptive_documents = frozenset(
            active_requirement_plan.adaptive_context_document_ids
            if active_requirement_plan is not None
            else ()
        )
        requested_adaptive_document_ids = _local_plan_documents(
            planned_adaptive_documents, self._plan_document_ids,
        )
        unknown_adaptive_documents = requested_adaptive_document_ids - set(self._documents)
        if unknown_adaptive_documents:
            raise ValueError("adaptive context named a document outside the pinned corpus")
        adaptive_documents_dropped_by_request_scope: frozenset[str] = frozenset()
        adaptive_document_ids = requested_adaptive_document_ids
        if allowed_document_ids:
            adaptive_documents_dropped_by_request_scope = (
                requested_adaptive_document_ids - allowed_document_ids
            )
            adaptive_document_ids = requested_adaptive_document_ids & allowed_document_ids

        # Explicit full-read targets assigned to another saved version must
        # not turn into an unrestricted full read on this version.
        can_read_complete_scope = (
            self._plan_document_ids is None
            or not planned_adaptive_documents
            or bool(adaptive_document_ids)
        )
        fallback_receipts: dict[str, PdfOriginalFallbackReceipt | None] = {}

        def incomplete_pdf(document_id: str) -> PdfOriginalFallbackReceipt | None:
            if self.pdf_original_fallback is None:
                return None
            if document_id not in fallback_receipts:
                fallback_receipts[document_id] = self.pdf_original_fallback(self._documents[document_id])
            receipt = fallback_receipts[document_id]
            return receipt if receipt is not None and not receipt.permits_complete_document_scope else None

        complete_section_leaves: tuple[IndexedLeaf, ...] = ()
        if can_read_complete_scope and adaptive_modes & {
            AdaptiveContextMode.section_complete,
            AdaptiveContextMode.multi_scope,
        }:
            complete_section_leaves = _bounded_complete_section_evidence(
                atomic_leaves=self._atomic_leaves,
                representations=self._representations,
                paragraph_evidence_by_representation_id=(
                    self._paragraph_evidence_by_representation_id
                ),
                target_document_ids=adaptive_document_ids or allowed_document_ids,
                target_section_labels=(
                    active_requirement_plan.adaptive_context_section_labels
                    if active_requirement_plan is not None
                    else ()
                ),
                character_budget=self.profile.parent_context_budget_characters,
                maximum_items=self.profile.maximum_complete_scope_evidence_items,
            )
            complete_section_leaves = self._page_safe_complete_scope(complete_section_leaves)
            complete_section_leaves = tuple(
                leaf for leaf in complete_section_leaves if incomplete_pdf(leaf.document_id) is None
            )
            for complete_leaf in complete_section_leaves:
                if complete_leaf.leaf_id not in selected_leaf_ids:
                    selected_leaf_ids.add(complete_leaf.leaf_id)
                    selected_leaves.append(complete_leaf)

        complete_document_leaves: tuple[IndexedLeaf, ...] = ()
        if (
            can_read_complete_scope
            and active_requirement_plan is not None
            and active_requirement_plan.retrieval_scope
            == DocumentRetrievalScope.document_complete
        ):
            complete_document_leaves = _bounded_complete_document_evidence(
                atomic_leaves=self._atomic_leaves,
                paragraph_bundles=self._paragraph_bundles,
                representations=self._representations,
                parent_representation_ids=self._parent_representation_ids,
                paragraph_evidence_by_representation_id=(
                    self._paragraph_evidence_by_representation_id
                ),
                allowed_document_ids=adaptive_document_ids or allowed_document_ids,
                character_budget=self.profile.parent_context_budget_characters,
                maximum_items=self.profile.maximum_complete_scope_evidence_items,
            )
            complete_document_leaves = self._page_safe_complete_scope(complete_document_leaves)
            if any(incomplete_pdf(leaf.document_id) is not None for leaf in complete_document_leaves):
                complete_document_leaves = ()
            if complete_document_leaves:
                for complete_leaf in complete_document_leaves:
                    if complete_leaf.leaf_id not in selected_leaf_ids:
                        selected_leaf_ids.add(complete_leaf.leaf_id)
                        selected_leaves.append(complete_leaf)

        opening_mentions = _recover_opening_name_mentions(
            query, selected_leaves=tuple(selected_leaves), atomic_leaves=self._atomic_leaves,
            maximum_items=min(2, self.top_k),
        )
        if opening_mentions:
            opening_ids = {leaf.leaf_id for leaf in opening_mentions}
            selected_leaves = [
                *opening_mentions, *(leaf for leaf in selected_leaves if leaf.leaf_id not in opening_ids)
            ]
            selected_leaf_ids.update(opening_ids)

        selected_leaves = [leaf for leaf in selected_leaves if self.table_source_is_citable(leaf)]
        selected_leaf_ids = {leaf.leaf_id for leaf in selected_leaves}
        explicit_table_leaf_ids = _explicit_table_composite_leaf_ids(
            query,
            selected_leaves=tuple(selected_leaves),
            atomic_leaves=self._atomic_leaves,
            table_composite_guard=self._table_composite_guard,
        )
        for leaf_id in explicit_table_leaf_ids:
            if leaf_id not in selected_leaf_ids:
                selected_leaf_ids.add(leaf_id)
                selected_leaves.append(self._atomic_leaves[leaf_id])
        if explicit_table_leaf_ids:
            explicit_table_leaf_id_set = set(explicit_table_leaf_ids)
            selected_leaves = [
                *(self._atomic_leaves[leaf_id] for leaf_id in explicit_table_leaf_ids),
                *(
                    leaf
                    for leaf in selected_leaves
                    if leaf.leaf_id not in explicit_table_leaf_id_set
                ),
            ]

        candidate_leaf_ids = tuple(leaf.leaf_id for leaf in selected_leaves)
        available_leaves = list(selected_leaves)
        available_leaf_ids = set(candidate_leaf_ids)
        for context in context_artifacts:
            if query_vector_batch is not None:
                for source_leaf_id in context.reference.source_leaf_ids:
                    source_leaf = self._atomic_leaves.get(source_leaf_id)
                    if source_leaf is None:
                        raise ValueError("prepared paragraph context names an unknown source leaf")
                    if source_leaf.leaf_id not in available_leaf_ids:
                        available_leaf_ids.add(source_leaf.leaf_id)
                        available_leaves.append(source_leaf)
            related_representation_ids = context.child_representation_ids or (
                context.reference.representation_id,
            )
            for representation_id in related_representation_ids:
                for leaf in self._page_safe_evidence(representation_id):
                    if leaf.leaf_id not in available_leaf_ids:
                        available_leaf_ids.add(leaf.leaf_id)
                        available_leaves.append(leaf)
        available_leaves = [leaf for leaf in available_leaves if self.table_source_is_citable(leaf)]
        source_leaves = tuple(self._source_leaf(leaf) for leaf in available_leaves)
        returned = {
            source.evidence_id: leaf.text
            for source, leaf in zip(source_leaves, available_leaves, strict=True)
        }
        first_evidence_ms = (
            perf_counter_ns() - (self._request_started_ns or started_ns)
        ) / 1_000_000
        latency_ms = (perf_counter_ns() - started_ns) / 1_000_000
        self._last_time_to_first_evidence_ms = first_evidence_ms
        self._last_retrieval_latency_ms = latency_ms
        self._last_lane_search_calls = (
            len(paragraph_query_lanes)
            + (1 if self.profile.paragraph_mode == "child_parent" else 0)
            + (len(dense_observations) if self.learned_dense_runtime is not None else 0)
        )
        self._last_search_calls = self._last_lane_search_calls
        self._last_retrieval_task_observations = task_observations
        self.search_calls += self._last_search_calls
        selected_route_id_set = {identity for _kind, identity, _score, _rank in routes}
        candidate_ids_by_lane = _retrieval_candidate_ids_by_lane(
            lane_hits=paragraph_lane_hits,
            fusion_wave=fusion_wave,
        )
        requirement_evidence_pools = _requirement_evidence_pools(
            query_plan=requirement_query_plan,
            candidate_ids_by_lane=candidate_ids_by_lane,
        )
        obligation_evidence_pools = _obligation_evidence_pools(
            query_plan=requirement_query_plan,
            candidate_ids_by_lane=candidate_ids_by_lane,
        )
        incomplete_pdf_pages = {
            document_id: list(receipt.unresolved_page_indexes)
            for document_id in sorted({leaf.document_id for leaf in available_leaves})
            if (receipt := incomplete_pdf(document_id)) is not None
        }
        if qa_trace is not None:
            qa_trace.record(
                "returned_chunks",
                "Selected source text after retrieval and filtering",
                json.dumps(returned, indent=2, ensure_ascii=False),
            )
            qa_trace.record(
                "rerank_filter",
                "Selected routes and filtered candidate identities",
                json.dumps(
                    {
                        "selected_routes": route_diagnostics,
                        "selected_leaf_ids": [leaf.leaf_id for leaf in selected_leaves],
                        "candidate_leaf_ids": candidate_leaf_ids,
                    },
                    indent=2,
                    ensure_ascii=False,
                    default=str,
                ),
            )
        return RetrievalObservation(
            provider_name=self.name,
            source_leaves=source_leaves,
            answer_text="\n\n".join(contexts),
            diagnostics={
                "implementation": self.profile.profile_id,
                "retrieval_kind": self.profile.kind.value,
                "paragraph_mode": self.profile.paragraph_mode,
                "paragraph_profile_ids": sorted(
                    self._representation_catalogue.profile_ids
                    if self._representation_catalogue is not None
                    else {bundle.profile_id for bundle in self._paragraph_bundles}
                ),
                "paragraph_profile_digests": sorted(
                    self._representation_catalogue.profile_digests
                    if self._representation_catalogue is not None
                    else {bundle.profile_digest for bundle in self._paragraph_bundles}
                ),
                "morphology_requested_language": (
                    "en"
                    if self.profile.lexical_configuration.tokenization
                    == LexicalTokenization.surface_parts_and_english_morphology
                    else None
                ),
                "morphology_status": _morphology_status(
                    self.profile,
                    self._paragraph_bundles,
                    representation_catalogue=self._representation_catalogue,
                ),
                "effective_lexical_configuration_id": (
                    paragraph_index.configuration.configuration_id
                ),
                "paragraph_query_lanes": list(paragraph_query_lanes),
                "retrieval_query_plan": (
                    requirement_query_plan.model_dump(mode="json")
                    if requirement_query_plan is not None
                    else None
                ),
                "retrieval_scheduling_capability": (
                    LOCAL_PARAGRAPH_RETRIEVAL_CAPABILITY.model_dump(mode="json")
                ),
                "retrieval_task_observations": [
                    item.model_dump(mode="json") for item in task_observations
                ],
                "blocked_requirement_ids": (
                    list(blocked_retrieval_requirement_ids(active_requirement_plan))
                    if active_requirement_plan is not None
                    and active_requirement_plan.query_digest == text_digest(query)
                    else []
                ),
                "requirement_evidence_pools": requirement_evidence_pools,
                "obligation_evidence_pools": obligation_evidence_pools,
                "material_lane_pools": material_lane_pools,
                "requirement_lane_contributions": {
                    requirement_id: [
                        candidate_id
                        for candidate_id in candidate_ids
                        if candidate_id in selected_route_id_set
                    ]
                    for requirement_id, candidate_ids in requirement_evidence_pools.items()
                },
                "obligation_lane_contributions": {
                    obligation_id: [
                        candidate_id
                        for candidate_id in candidate_ids
                        if candidate_id in selected_route_id_set
                    ]
                    for obligation_id, candidate_ids in obligation_evidence_pools.items()
                },
                "paragraph_index_digest": paragraph_index.receipt.index_digest,
                "index_cache_enabled": self._index_cache_enabled,
                "index_cache_hit": self._index_cache_hit,
                "index_cache_key": bundle.cache_key,
                "index_build_ms": 0.0 if self._index_cache_hit else bundle.build_ms,
                "cached_index_original_build_ms": bundle.build_ms,
                "paragraph_candidate_ids": [hit.index_document_id for hit in paragraph_hits],
                "learned_dense_observations": [
                    item.model_dump(mode="json") for item in dense_observations
                ],
                "learned_dense_fallback": {
                    "used": learned_dense_fallback_reason is not None,
                    "reason": learned_dense_fallback_reason,
                },
                "dense_query_vector_use": (
                    dense_query_vector_use.model_dump(mode="json")
                    if dense_query_vector_use is not None
                    else None
                ),
                "fusion_profile": (
                    self.learned_dense_runtime.fusion_profile.model_dump(mode="json")
                    if self.learned_dense_runtime is not None
                    else None
                ),
                "fused_retrieval_hits": (
                    [item.model_dump(mode="json") for item in fusion_wave.hits]
                    if fusion_wave is not None
                    else []
                ),
                "reranker_profile": (
                    self.learned_reranker_runtime.profile.model_dump(mode="json")
                    if self.learned_reranker_runtime is not None
                    else None
                ),
                "reranker_observation": (
                    reranker_observation.model_dump(mode="json")
                    if reranker_observation is not None
                    else None
                ),
                "leaf_candidate_ids": [hit.leaf_id for hit in leaf_hits],
                "source_leaf_search_candidate_ids": [
                    hit.leaf_id for hit in source_leaf_search_hits
                ],
                "selected_routes": route_diagnostics,
                "returned_leaf_ids": [leaf.leaf_id for leaf in selected_leaves],
                "returned_scores": [
                    returned_scores_by_leaf_id.get(leaf.leaf_id) for leaf in available_leaves
                ],
                "explicit_table_composite_leaf_ids": list(explicit_table_leaf_ids),
                "complete_document_scope_requested": bool(
                    active_requirement_plan is not None
                    and active_requirement_plan.retrieval_scope
                    == DocumentRetrievalScope.document_complete
                ),
                **({"incomplete_pdf_pages_by_document": incomplete_pdf_pages} if incomplete_pdf_pages else {}),
                "complete_document_scope_leaf_ids": [
                    leaf.leaf_id for leaf in complete_document_leaves
                ],
                "complete_document_scope_fallback": (
                    "focused_ranked_evidence"
                    if active_requirement_plan is not None
                    and active_requirement_plan.retrieval_scope
                    == DocumentRetrievalScope.document_complete
                    and not complete_document_leaves
                    else None
                ),
                "complete_section_scope_requested": bool(complete_section_leaves),
                "complete_section_scope_leaf_ids": [
                    leaf.leaf_id for leaf in complete_section_leaves
                ],
                "adaptive_context_modes": sorted(item.value for item in adaptive_modes),
                "adaptive_context_document_ids": sorted(adaptive_document_ids),
                "adaptive_context_document_ids_dropped_by_request_scope": sorted(
                    adaptive_documents_dropped_by_request_scope
                ),
                "returned_source_leaf_count": len(selected_leaves),
                "context_authentication_leaf_count": len(available_leaves),
                "parent_context_characters": context_characters,
                "parent_context_budget_characters": (self.profile.parent_context_budget_characters),
                "retrieval_lane_search_calls": self._last_lane_search_calls,
                "retrieval_search_calls": self._last_search_calls,
                "time_to_first_evidence_ms": first_evidence_ms,
                "retrieval_latency_ms": latency_ms,
                "corpus_calls": self.calls,
            },
            returned_text_by_evidence_id=returned,
            source_policy_records=tuple(
                _policy(source, self._documents[source.document_id]) for source in source_leaves
            ),
            retrieval_context=tuple(context_artifacts),
            candidate_source_leaf_ids=candidate_leaf_ids,
            candidate_representation_id_by_source_leaf_id={
                leaf_id: self._retrieval_representation_id_by_leaf_id[leaf_id]
                for leaf_id in candidate_leaf_ids
                if leaf_id in self._retrieval_representation_id_by_leaf_id
            },
        )

    def performance_observation(self) -> dict[str, float | int | bool | None]:
        bundle = self._index_bundle
        return {
            "index_build_ms": (0.0 if bundle is None or self._index_cache_hit else bundle.build_ms),
            "index_cache_hit": self._index_cache_hit,
            "dense_index_built": bundle.dense is not None if bundle is not None else None,
            "retrieval_latency_ms": self._last_retrieval_latency_ms,
            "time_to_first_evidence_ms": self._last_time_to_first_evidence_ms,
            "retrieval_lane_search_calls": self._last_lane_search_calls,
            "retrieval_search_calls": self._last_search_calls,
            "retrieval_query_planner_calls": self._last_query_planner_calls,
            "retrieval_evidence_planner_calls": self._last_evidence_planner_calls,
            "retrieval_planner_calls": self._last_planner_calls,
            "retrieval_task_count": len(self._last_retrieval_task_observations),
        }

    def _ensure_index_bundle(self) -> _LocalLibraryIndexBundle:
        if self._index_bundle is not None:
            return self._index_bundle
        if self._index_cache is None:
            self._index_bundle = _build_index_bundle(
                self.snapshot,
                self.profile,
                cache_key=_index_cache_key(
                    self.snapshot,
                    self.profile,
                ),
                paragraph_bundles=self._paragraph_bundles,
                representation_catalogue=self._representation_catalogue,
                cancellation=self.cancellation,
                prepared_paragraph_index=self._prepared_paragraph_index,
            )
            self._index_cache_hit = False
        else:
            self._index_bundle, self._index_cache_hit = self._index_cache.acquire(
                self.snapshot,
                self.profile,
                paragraph_bundles=self._paragraph_bundles,
                representation_catalogue=self._representation_catalogue,
                cancellation=self.cancellation,
            )
        return self._index_bundle

    def table_source_is_citable(self, leaf: IndexedLeaf) -> bool:
        return self._table_composite_guard is None or self._table_composite_guard.permits(leaf)

    def exact_constituent_ids(
        self, observation: RetrievalObservation, source: SourceLeafRef,
    ) -> tuple[str, ...]:
        """Locate original source leaves behind a ranked evidence item."""

        if source.leaf_id in self._atomic_leaves:
            atomic_leaf = self._atomic_leaves[source.leaf_id]
            return (source.leaf_id,) if self.table_source_is_citable(atomic_leaf) else ()
        representation_id = (
            observation.candidate_representation_id_by_source_leaf_id.get(source.leaf_id)
            or self._retrieval_representation_id_by_leaf_id.get(source.leaf_id)
            or self._representation_id_by_paragraph_evidence_leaf_id.get(source.leaf_id)
        )
        artifact = self._representations.get(representation_id) if representation_id else None
        if artifact is None:
            artifact = next(
                (item for item in observation.retrieval_context
                 if item.reference.representation_id == representation_id),
                None,
            )
        if artifact is None:
            return ()
        element_ids = set(source.element_ids)
        region_ids = set(source.region_ids)
        return tuple(
            leaf_id for leaf_id in artifact.reference.source_leaf_ids
            if (leaf := self._atomic_leaves.get(leaf_id)) is not None
            and leaf.document_id == source.document_id
            and self.table_source_is_citable(leaf)
            and (element_ids.intersection(leaf.element_ids) or region_ids.intersection(leaf.region_ids))
        )

    def current_source_states(
        self,
        *,
        tenant_scope: str,
        access_scope: tuple[str, ...],
    ) -> dict[str, CurrentSourceState]:
        if self._index_cache is not None and not self._projected_fallback_leaves:
            return self._index_cache.acquire_source_states(
                catalogue_key=self._catalogue_key,
                tenant_scope=tenant_scope,
                access_scope=access_scope,
                build=lambda: self._build_current_source_states(
                    tenant_scope=tenant_scope,
                    access_scope=access_scope,
                ),
            )
        return self._build_current_source_states(
            tenant_scope=tenant_scope,
            access_scope=access_scope,
        )

    def resolve_explicit_figure_reference_evidence(
        self,
        *,
        evidence: tuple[ClaimEvidence, ...],
        generation: GenerationRef,
        question: str,
        allowed_document_ids: frozenset[str],
        allowed_access_classes: frozenset[AccessClass],
        allowed_access_scope: frozenset[str],
        authorized_document_raw_digests: frozenset[str],
    ) -> ExplicitFigureReferenceLookup:
        """Resolve explicit prose figure references to active caption leaves.

        This lookup never searches another generation or document. It accepts a
        target only when the admitted prose and the active source leaves agree
        on the exact printed label, and the target document is in the caller's
        authenticated raw-digest roster.
        """

        if not evidence:
            return ExplicitFigureReferenceLookup()
        mentioned_labels = tuple(
            label
            for item in evidence
            for label in _explicit_figure_reference_labels(item.source_text)
        )
        if not mentioned_labels:
            return ExplicitFigureReferenceLookup()
        if generation != self.snapshot.generation:
            return ExplicitFigureReferenceLookup(
                limitations=(
                    "Referenced figure values were not used because the source generation is not active.",
                )
            )

        references: dict[tuple[str, str], tuple[str, str]] = {}
        limitations: list[str] = []
        public_scope = frozenset({"public"})
        for item in evidence:
            source = item.source_leaf
            policy = item.source_policy
            mentioned = _explicit_figure_reference_labels(item.source_text)
            if not mentioned:
                continue
            if (
                source.generation_id != self.snapshot.generation.generation_id
                or source.source_modality not in {"paragraph", "text"}
                or source.document_id not in self._documents
                or policy.evidence_id != source.evidence_id
                or policy.generation_id != source.generation_id
                or policy.document_id != source.document_id
                or policy.content_digest != source.content_digest
                or policy.access_class != AccessClass.public
                or (allowed_document_ids and source.document_id not in allowed_document_ids)
            ):
                limitations.append(
                    "A referenced figure was not used because its prose source did not match the active public request scope."
                )
                continue
            if (
                allowed_access_classes != frozenset({AccessClass.public})
                or allowed_access_scope != public_scope
            ):
                limitations.append(
                    "Referenced figure values were not used because this path requires the active public pilot scope."
                )
                continue
            document = self._documents[source.document_id]
            source_element_ids = set(source.element_ids)
            if not source_element_ids:
                continue
            active_source_leaves = tuple(
                leaf
                for leaf in self.snapshot.leaves
                if leaf.document_id == source.document_id
                and leaf.generation_id == self.snapshot.generation.generation_id
                and source_element_ids.intersection(leaf.element_ids)
                and leaf.modality in {"paragraph", "text"}
            )
            if not active_source_leaves:
                limitations.append(
                    "A referenced figure was not used because its prose source leaf is not active."
                )
                continue
            admitted_labels = {
                label.casefold()
                for label in mentioned
            }
            active_labels = {
                label.casefold()
                for leaf in active_source_leaves
                for label in _explicit_figure_reference_labels(leaf.text)
            }
            missing_active_mentions = admitted_labels - active_labels
            if missing_active_mentions:
                limitations.append(
                    "A referenced figure was not used because its label could not be verified in the active source leaves."
                )
            for printed_label in _explicit_figure_reference_labels(item.source_text):
                label = printed_label.casefold()
                if label in admitted_labels.intersection(active_labels):
                    references.setdefault(
                        (source.document_id, label),
                        (source.evidence_id, printed_label),
                    )
                    if document.raw_digest not in authorized_document_raw_digests:
                        limitations.append(
                            "A referenced figure was outside the authorized pilot library; its visible values are not used."
                        )

        if not authorized_document_raw_digests and references:
            limitations.append(
                "Referenced figure values were not used because no figure documents are authorized."
            )
        resolved: list[tuple[tuple[int, int], int, ExplicitFigureReferenceEvidence]] = []
        question_labels = frozenset(
            label.casefold() for label in _explicit_figure_reference_labels(question)
        )
        question_terms = frozenset(
            term
            for term in re.findall(r"[a-z0-9]+", question.casefold())
            if term not in _FIGURE_QUERY_STOPWORDS
        )
        for reference_index, ((document_id, label), (origin_evidence_id, printed_label)) in enumerate(
            references.items()
        ):
            document = self._documents[document_id]
            if document.raw_digest not in authorized_document_raw_digests:
                continue
            captions = tuple(
                leaf
                for leaf in self.snapshot.leaves
                if leaf.document_id == document_id
                and leaf.generation_id == self.snapshot.generation.generation_id
                and leaf.modality == "caption"
                and (match := _FIGURE_CAPTION_LABEL.match(leaf.text)) is not None
                and match.group(1).casefold() == label
            )
            if len(captions) != 1:
                limitations.append(
                    f"Figure {printed_label} was not used because its active caption label is missing or ambiguous."
                )
                continue
            caption = captions[0]
            source_leaf = self._source_leaf(caption)
            source_policy = _policy(source_leaf, document)
            if (
                source_leaf.generation_id != generation.generation_id
                or source_leaf.document_id != document_id
                or source_leaf.source_modality != "caption"
                or not source_leaf.element_ids
                or text_digest(caption.text) != source_leaf.content_digest
                or source_policy.access_class != AccessClass.public
            ):
                limitations.append(
                    f"Figure {printed_label} was not used because its active caption provenance could not be verified."
                )
                continue
            reference = ExplicitFigureReferenceEvidence(
                evidence=ClaimEvidence(
                    source_leaf=source_leaf,
                    source_text=caption.text,
                    source_policy=source_policy,
                ),
                origin_evidence_id=origin_evidence_id,
                reference_label=f"Figure {printed_label}",
            )
            resolved.append(
                (
                    _figure_reference_relevance(
                        label=label,
                        caption=caption.text,
                        question_labels=question_labels,
                        question_terms=question_terms,
                    ),
                    reference_index,
                    reference,
                )
            )

        maximum_figure_references = 3
        if len(resolved) > maximum_figure_references:
            limitations.append(
                "Only three referenced figures can be interpreted for one answer; additional relevant figure references were not read."
            )
            resolved.sort(key=lambda item: (-item[0][0], -item[0][1], item[1]))
            resolved = resolved[:maximum_figure_references]
        return ExplicitFigureReferenceLookup(
            references=tuple(item[2] for item in resolved),
            limitations=tuple(dict.fromkeys(limitations)),
        )

    def _build_current_source_states(
        self,
        *,
        tenant_scope: str,
        access_scope: tuple[str, ...],
    ) -> dict[str, CurrentSourceState]:
        leaf_catalogues: tuple[Mapping[str, IndexedLeaf], ...] = (
            (
                self._paragraph_evidence_leaves,
                self._projected_fallback_leaves,
                self._atomic_leaves,
                self._leaves,
            )
            if self.profile.paragraph_mode != "none"
            else (self._leaves,)
        )

        def build_state(leaf: IndexedLeaf) -> CurrentSourceState:
            source = self._source_leaf(leaf)
            return CurrentSourceState(
                source_leaf=source,
                source_text=leaf.text,
                source_policy=_policy(source, self._documents[source.document_id]),
                tenant_scope=tenant_scope,
                access_scope=access_scope,
            )

        return cast(
            dict[str, CurrentSourceState],
            _LazyCurrentSourceStates(
                leaf_catalogues=leaf_catalogues,
                build_state=build_state,
                permits_leaf=self.table_source_is_citable,
            ),
        )

    def _source_leaf(self, leaf: IndexedLeaf) -> SourceLeafRef:
        document = self._documents[leaf.document_id]
        evidence_id = f"source-leaf:{leaf.leaf_id.removeprefix('leaf:')}"
        return SourceLeafRef(
            evidence_id=evidence_id,
            generation_id=self.snapshot.generation.generation_id,
            document_id=leaf.document_id,
            leaf_id=leaf.leaf_id,
            citation_label=(
                f"[{document.original_name}, page {leaf.page_index + 1}, "
                f"{leaf.modality.replace('_', ' ')}]"
            ),
            content_digest=leaf.content_digest,
            extraction_assurance=ExtractionAssurance.verified,
            source_modality=leaf.modality,
            element_ids=list(leaf.element_ids),
            region_ids=list(leaf.region_ids),
        )


def _recover_opening_name_mentions(
    query: str,
    *,
    selected_leaves: tuple[IndexedLeaf, ...],
    atomic_leaves: Mapping[str, IndexedLeaf],
    maximum_items: int,
) -> tuple[IndexedLeaf, ...]:
    """Recover exact opening text when PDF extraction attached a number to a queried name."""

    queried_words = {
        word.casefold() for word in re.findall(r"[^\W\d_]+", query) if len(word) >= 4
    }
    if not queried_words or maximum_items <= 0:
        return ()
    documents = dict.fromkeys(leaf.document_id for leaf in selected_leaves)
    matches: dict[str, IndexedLeaf] = {}
    for leaf in atomic_leaves.values():
        if (
            leaf.document_id not in documents
            or leaf.page_index != 0
            or leaf.modality != "paragraph"
            or len(leaf.text) > 500
        ):
            continue
        # The matching word is a retrieval signal only. Keep the original
        # passage unchanged and let claim review decide whether it is a byline.
        mentions = re.findall(r"\b([^\W\d_]+)[0-9]+\b", leaf.text)
        if not any(word[0].isupper() and word.casefold() in queried_words for word in mentions):
            continue
        previous = matches.get(leaf.document_id)
        if previous is None or leaf.source_order < previous.source_order:
            matches[leaf.document_id] = leaf
    return tuple(matches[document] for document in documents if document in matches)[:maximum_items]


def _explicit_table_composite_leaf_ids(
    query: str,
    *,
    selected_leaves: tuple[IndexedLeaf, ...],
    atomic_leaves: dict[str, IndexedLeaf],
    table_composite_guard: RetainedTableCompositeGuard | None = None,
) -> tuple[str, ...]:
    """Expand an explicitly named table to its bounded, exact composite cells."""

    references = table_reference_ids(query)
    if not references or not selected_leaves:
        return ()
    selected_document_ids = {leaf.document_id for leaf in selected_leaves}

    def matches_reference(leaf: IndexedLeaf) -> bool:
        if (
            leaf.document_id not in selected_document_ids
            or leaf.modality != "table_cell"
            or not leaf.leaf_id.startswith("leaf:table-cell:")
            or not leaf.routing_context
        ):
            return False
        caption = leaf.routing_context[0].strip()
        label = leading_table_label(caption)
        if not label or label["identifier"].casefold() not in references:
            return False
        return (
            (is_table_title(caption) or caption[label.end():].strip() in {":", "."})
            and (table_composite_guard is None or table_composite_guard.permits(leaf, require_caption=True))
        )

    matches = sorted(
        (leaf for leaf in atomic_leaves.values() if matches_reference(leaf)),
        key=lambda leaf: (leaf.source_order, leaf.leaf_id),
    )
    complete_rows = [leaf for leaf in matches if leaf.routing_context[-1:] == ("Complete row",)]
    if complete_rows:
        matches = complete_rows
    return tuple(leaf.leaf_id for leaf in matches[:_MAX_EXPLICIT_TABLE_COMPOSITE_LEAVES])


def _representation_evidence_leaf(
    artifact: RepresentationArtifact,
    *,
    atomic_leaves: dict[str, IndexedLeaf],
) -> IndexedLeaf:
    """Expose one authenticated mapped paragraph as a coherent evidence passage."""

    if artifact.retrieval_text is None:
        raise ValueError("paragraph evidence requires mapped retrieval text")
    is_marker_table = artifact.reference.generator_type == MARKER_TABLE_REFERENCE_GENERATOR
    evidence_text = artifact.retrieval_text if is_marker_table else _trim_leading_page_number(artifact.retrieval_text)
    source_leaves = tuple(atomic_leaves[leaf_id] for leaf_id in artifact.reference.source_leaf_ids)
    if not source_leaves:
        raise ValueError("paragraph evidence requires source-leaf lineage")
    return IndexedLeaf(
        leaf_id=_paragraph_evidence_leaf_id(artifact),
        generation_id=artifact.reference.generation_id,
        document_id=source_leaves[0].document_id,
        text=evidence_text,
        content_digest=text_digest(evidence_text),
        heading_path=artifact.section_path,
        routing_context=source_leaves[0].routing_context,
        page_index=(
            artifact.page_indexes[0] if artifact.page_indexes else source_leaves[0].page_index
        ),
        element_ids=(
            artifact.source_element_ids
            or tuple(
                dict.fromkeys(
                    element_id for leaf in source_leaves for element_id in leaf.element_ids
                )
            )
        ),
        region_ids=(
            artifact.source_region_ids
            or tuple(
                dict.fromkeys(region_id for leaf in source_leaves for region_id in leaf.region_ids)
            )
        ),
        source_order=min(leaf.source_order for leaf in source_leaves),
        modality=source_leaves[0].modality if is_marker_table else "paragraph",
    )


class _LazyParagraphEvidenceByRepresentation(Mapping[str, IndexedLeaf]):
    """Materialize authenticated paragraph leaves only when retrieval selects them."""

    def __init__(
        self,
        artifacts: Mapping[str, RepresentationArtifact],
        *,
        atomic_leaves: dict[str, IndexedLeaf],
    ) -> None:
        self._artifacts = artifacts
        self._atomic_leaves = atomic_leaves
        self._cache: dict[str, IndexedLeaf] = {}
        self._lock = Lock()

    def __getitem__(self, representation_id: str) -> IndexedLeaf:
        cached = self._cache.get(representation_id)
        if cached is not None:
            return cached
        artifact = self._artifacts[representation_id]
        with self._lock:
            cached = self._cache.get(representation_id)
            if cached is None:
                cached = _representation_evidence_leaf(
                    artifact,
                    atomic_leaves=self._atomic_leaves,
                )
                self._cache[representation_id] = cached
            return cached

    def __iter__(self) -> Iterator[str]:
        return iter(self._artifacts)

    def __len__(self) -> int:
        return len(self._artifacts)

    def find_by_source_identity(
        self,
        *,
        document_id: str,
        content_digest: str,
        representation_ids: Iterable[str] | None = None,
    ) -> Iterator[IndexedLeaf]:
        """Find matching evidence without retaining every paragraph leaf."""

        identities = representation_ids if representation_ids is not None else self._artifacts
        for representation_id in identities:
            artifact = self._artifacts[representation_id]
            if artifact.retrieval_text is None:
                continue
            evidence_text = _trim_leading_page_number(artifact.retrieval_text)
            if text_digest(evidence_text) != content_digest:
                continue
            leaf = self[representation_id]
            if leaf.document_id == document_id:
                yield leaf


class _LazyParagraphEvidenceLeaves(Mapping[str, IndexedLeaf]):
    """Resolve paragraph evidence IDs without retaining every evidence model."""

    def __init__(
        self,
        *,
        representation_id_by_leaf_id: Mapping[str, str] | None,
        file_catalogue: FileBackedRepresentationCatalogue | None,
        evidence_by_representation_id: Mapping[str, IndexedLeaf],
        continuations: Mapping[str, IndexedLeaf],
    ) -> None:
        self._representation_id_by_leaf_id = representation_id_by_leaf_id
        self._file_catalogue = file_catalogue
        self._evidence_by_representation_id = evidence_by_representation_id
        self._continuations = continuations
        self._continuations_by_leaf_id = (
            {leaf.leaf_id: leaf for leaf in continuations.values()}
            if not isinstance(continuations, _LazyContinuationEvidenceByChild)
            else None
        )

    def __getitem__(self, leaf_id: str) -> IndexedLeaf:
        continuation = (
            self._continuations_by_leaf_id.get(leaf_id)
            if self._continuations_by_leaf_id is not None
            else self._continuations.by_leaf_id(leaf_id)
            if isinstance(self._continuations, _LazyContinuationEvidenceByChild)
            else None
        )
        if continuation is not None:
            return continuation
        representation_id = (
            self._representation_id_by_leaf_id.get(leaf_id)
            if self._representation_id_by_leaf_id is not None
            else self._file_catalogue.representation_id_for_evidence_leaf_id(leaf_id)
            if self._file_catalogue is not None
            else None
        )
        if representation_id is None:
            raise KeyError(leaf_id)
        return self._evidence_by_representation_id[representation_id]

    def __iter__(self) -> Iterator[str]:
        if self._representation_id_by_leaf_id is not None:
            yield from self._representation_id_by_leaf_id
        elif self._file_catalogue is not None:
            yield from self._file_catalogue.evidence_leaf_ids
        if self._continuations_by_leaf_id is not None:
            yield from self._continuations_by_leaf_id
        elif isinstance(self._continuations, _LazyContinuationEvidenceByChild):
            yield from (
                leaf.leaf_id
                for child_id in self._continuations
                for leaf in (self._continuations[child_id],)
            )

    def __len__(self) -> int:
        evidence_count = (
            len(self._representation_id_by_leaf_id)
            if self._representation_id_by_leaf_id is not None
            else len(self._file_catalogue)
            if self._file_catalogue is not None
            else 0
        )
        return evidence_count + len(self._continuations)

    def find_by_source_identity(
        self,
        *,
        document_id: str,
        content_digest: str,
    ) -> Iterator[IndexedLeaf]:
        """Find matching paragraph evidence while keeping hydration bounded."""

        representation_ids: Iterable[str] | None = None
        if self._file_catalogue is not None:
            representation_ids = self._file_catalogue.representation_ids_for_document(
                document_id
            )
        finder = cast(
            _LazyParagraphEvidenceByRepresentation,
            self._evidence_by_representation_id,
        ).find_by_source_identity
        yield from finder(
            document_id=document_id,
            content_digest=content_digest,
            representation_ids=representation_ids,
        )
        for continuation in self._continuations.values():
            if (
                continuation.document_id == document_id
                and continuation.content_digest == content_digest
            ):
                yield continuation


class _LazyCurrentSourceStates(Mapping[str, CurrentSourceState]):
    """Build source-validation models only for evidence the workflow examines."""

    def __init__(
        self,
        *,
        leaf_catalogues: tuple[Mapping[str, IndexedLeaf], ...],
        build_state: Callable[[IndexedLeaf], CurrentSourceState],
        permits_leaf: Callable[[IndexedLeaf], bool],
    ) -> None:
        self._leaf_catalogues = leaf_catalogues
        self._build_state = build_state
        self._permits_leaf = permits_leaf
        self._cache: dict[str, CurrentSourceState] = {}
        self._lock = Lock()

    def __getitem__(self, evidence_id: str) -> CurrentSourceState:
        cached = self._cache.get(evidence_id)
        if cached is not None:
            return cached
        if not evidence_id.startswith("source-leaf:"):
            raise KeyError(evidence_id)
        leaf_id = f"leaf:{evidence_id.removeprefix('source-leaf:')}"
        leaf = next(
            (candidate for catalogue in self._leaf_catalogues if (candidate := catalogue.get(leaf_id))),
            None,
        )
        if leaf is None or not self._permits_leaf(leaf):
            raise KeyError(evidence_id)
        with self._lock:
            cached = self._cache.get(evidence_id)
            if cached is None:
                cached = self._build_state(leaf)
                self._cache[evidence_id] = cached
            return cached

    def __iter__(self) -> Iterator[str]:
        seen: set[str] = set()
        for catalogue in self._leaf_catalogues:
            for leaf_id, leaf in catalogue.items():
                evidence_id = f"source-leaf:{leaf_id.removeprefix('leaf:')}"
                if evidence_id not in seen and self._permits_leaf(leaf):
                    seen.add(evidence_id)
                    yield evidence_id

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def find_by_source_identity(
        self,
        *,
        document_id: str,
        content_digest: str,
        citation_label: str,
    ) -> tuple[CurrentSourceState, ...]:
        """Resolve content-addressed matches without building unrelated states."""

        matches: dict[str, CurrentSourceState] = {}
        for catalogue in self._leaf_catalogues:
            finder = getattr(catalogue, "find_by_source_identity", None)
            leaves = (
                finder(document_id=document_id, content_digest=content_digest)
                if callable(finder)
                else (
                    leaf
                    for leaf in catalogue.values()
                    if leaf.document_id == document_id
                    and leaf.content_digest == content_digest
                )
            )
            for leaf in leaves:
                evidence_id = f"source-leaf:{leaf.leaf_id.removeprefix('leaf:')}"
                if evidence_id in matches or not self._permits_leaf(leaf):
                    continue
                state = self[evidence_id]
                if state.source_leaf.citation_label == citation_label:
                    matches[evidence_id] = state
        return tuple(matches.values())


def _paragraph_evidence_leaf_id(artifact: RepresentationArtifact) -> str:
    if artifact.retrieval_text is None:
        raise ValueError("paragraph evidence requires mapped retrieval text")
    evidence_text = _trim_leading_page_number(artifact.retrieval_text)
    identity = canonical_digest(
        {
            "version": "mapped-paragraph-evidence.v2",
            "representation_id": artifact.reference.representation_id,
            "content_digest": text_digest(evidence_text),
            "mapping_digest": artifact.mapping_digest,
        }
    ).removeprefix("sha256:")[:32]
    return f"leaf:paragraph-evidence:{identity}"


def _trim_leading_page_number(text: str) -> str:
    """Remove one isolated page number while retaining an exact source substring."""

    match = re.match(r"^\s*\d{1,4}\s*(?:\r?\n){1,3}(?=\S)", text)
    return text[match.end() :] if match is not None else text


def _native_prose_boundary(
    left: RepresentationArtifact, right: RepresentationArtifact, leaves: Mapping[str, IndexedLeaf],
) -> bool:
    if (left.reference.generator_version != PARAGRAPH_REPRESENTATION_VERSION
            or right.reference.generator_version != PARAGRAPH_REPRESENTATION_VERSION):
        return False
    before = leaves[left.reference.source_leaf_ids[-1]]
    after = leaves[right.reference.source_leaf_ids[0]]
    return before.modality == after.modality == "paragraph" and before.document_id == after.document_id


def _continuation_evidence_by_child_representation_id(
    representations: Mapping[str, RepresentationArtifact],
    *,
    atomic_leaves: Mapping[str, IndexedLeaf],
    evidence_by_representation_id: Mapping[str, IndexedLeaf],
) -> dict[str, IndexedLeaf]:
    """Join a page-broken child to the first sentence of its adjacent parent."""

    result: dict[str, IndexedLeaf] = {}
    for child_id in representations:
        continuation = _continuation_evidence_for_child(
            child_id,
            representations=representations,
            atomic_leaves=atomic_leaves,
            evidence_by_representation_id=evidence_by_representation_id,
        )
        if continuation is not None:
            result[child_id] = continuation
    return result


def _continuation_evidence_for_child(
    child_id: str,
    *,
    representations: Mapping[str, RepresentationArtifact],
    atomic_leaves: Mapping[str, IndexedLeaf],
    evidence_by_representation_id: Mapping[str, IndexedLeaf],
    native_continuation: Callable[[IndexedLeaf, IndexedLeaf], bool] | None = None,
) -> IndexedLeaf | None:
    child = representations.get(child_id)
    if child is None:
        return None
    child_text = (child.retrieval_text or "").rstrip()
    if (
        child.parent_representation_id is None
        or not child_text
        or child_text.rstrip("\"'\u201d\u2019)]}").endswith((".", "?", "!"))
    ):
        return None
    parent = representations.get(child.parent_representation_id)
    if parent is None or parent.child_representation_ids[-1:] != (child_id,):
        return None
    following = representations.get(parent.next_representation_id or "")
    if (following is None or parent.section_path != following.section_path
            or parent.reference.taint_access_scope != following.reference.taint_access_scope):
        return None
    child_leaf = evidence_by_representation_id[child_id]
    following_leaf = evidence_by_representation_id[following.reference.representation_id]
    following_text = following_leaf.text.lstrip()
    if (following_leaf.document_id != child_leaf.document_id
            or not 0 <= following_leaf.page_index - child_leaf.page_index <= 1
            or not continues_unfinished_text(
                child_text, following_text, declared_continuation=(
                    native_continuation is not None and native_continuation(
                        atomic_leaves[child.reference.source_leaf_ids[-1]], atomic_leaves[following.reference.source_leaf_ids[0]],
                    )
                ), verified_prose=(
                    following.previous_representation_id == parent.reference.representation_id
                    and _native_prose_boundary(child, following, atomic_leaves)
                ),
            )):
        return None
    sentence_end = re.search(
        r"[.!?](?:[\"'\u201d\u2019)\]}]+)?(?:\s|$)",
        following_text,
    )
    continuation = (
        following_text[: sentence_end.end()].rstrip()
        if sentence_end is not None
        else following_text
    )
    separator = " "
    left_text = child_text
    if should_remove_visual_line_hyphen(left_text, continuation):
        left_text = left_text[:-1]
        separator = ""
    combined_text = f"{left_text}{separator}{continuation}"
    if len(combined_text) > 2_000:
        return None
    identity = canonical_digest(
        {
            "version": "mapped-paragraph-continuation-evidence.v1",
            "child_representation_id": child_id,
            "following_parent_representation_id": following.reference.representation_id,
            "content_digest": text_digest(combined_text),
        }
    ).removeprefix("sha256:")[:32]
    # The following parent can contain several paragraphs. Only the mapped
    # beginning quoted in the join contributes element and region identities.
    if continuation == following.retrieval_text:
        following_elements = following_leaf.element_ids
        following_regions = following_leaf.region_ids
    else:
        start = len(following.retrieval_text or "") - len(following_text)
        end = start + len(continuation)
        quoted = tuple(
            source for segment in following.text_mappings
            if segment.output_end > start and segment.output_start < end
            for source in segment.source_ranges
        )
        if not quoted:
            return None
        following_elements = tuple(source.source_element_id for source in quoted)
        following_regions = tuple(region for leaf_id in dict.fromkeys(source.source_leaf_id for source in quoted)
                                  for region in atomic_leaves[leaf_id].region_ids)
    return child_leaf.model_copy(
        update={
            "leaf_id": f"leaf:paragraph-evidence:{identity}",
            "text": combined_text,
            "content_digest": text_digest(combined_text),
            "element_ids": tuple(
                dict.fromkeys((*child_leaf.element_ids, *following_elements))
            ),
            "region_ids": tuple(
                dict.fromkeys((*child_leaf.region_ids, *following_regions))
            ),
            "source_order": min(child_leaf.source_order, following_leaf.source_order),
        }
    )


class _LazyContinuationEvidenceByChild(Mapping[str, IndexedLeaf]):
    """Compute page-break continuation evidence only for selected child passages."""

    def __init__(
        self,
        *,
        catalogue: FileBackedRepresentationCatalogue,
        atomic_leaves: Mapping[str, IndexedLeaf],
        evidence_by_representation_id: Mapping[str, IndexedLeaf],
    ) -> None:
        self._catalogue = catalogue
        self._atomic_leaves = atomic_leaves
        self._evidence_by_representation_id = evidence_by_representation_id
        self._cache: dict[str, IndexedLeaf | None] = {}
        self._by_leaf_id: dict[str, IndexedLeaf] = {}
        self._lock = Lock()

    def __getitem__(self, child_id: str) -> IndexedLeaf:
        cached = self._cache.get(child_id)
        if cached is not None:
            return cached
        if child_id in self._cache:
            raise KeyError(child_id)
        with self._lock:
            cached = self._cache.get(child_id)
            if cached is None and child_id not in self._cache:
                cached = _continuation_evidence_for_child(
                    child_id,
                    representations=self._catalogue,
                    atomic_leaves=self._atomic_leaves,
                    evidence_by_representation_id=self._evidence_by_representation_id,
                )
                self._cache[child_id] = cached
                if cached is not None:
                    self._by_leaf_id[cached.leaf_id] = cached
            if cached is None:
                raise KeyError(child_id)
            return cached

    def __iter__(self) -> Iterator[str]:
        return (key for key, value in self._cache.items() if value is not None)

    def __len__(self) -> int:
        return sum(value is not None for value in self._cache.values())

    def by_leaf_id(self, leaf_id: str) -> IndexedLeaf | None:
        return self._by_leaf_id.get(leaf_id)


def paragraph_evidence_leaves(
    leaves: tuple[IndexedLeaf, ...],
    paragraph_bundles: tuple[ParagraphRepresentationBundle, ...],
) -> tuple[IndexedLeaf, ...]:
    """Materialize authenticated mapped paragraph passages for citation projection."""

    atomic_leaves = {leaf.leaf_id: leaf for leaf in leaves}
    artifacts = {
        artifact.reference.representation_id: artifact
        for bundle in paragraph_bundles
        for artifact in (*bundle.children, *bundle.parents)
    }
    evidence_by_representation_id = {
        representation_id: _representation_evidence_leaf(
            artifact,
            atomic_leaves=atomic_leaves,
        )
        for representation_id, artifact in artifacts.items()
    }
    continuations = _continuation_evidence_by_child_representation_id(
        artifacts, atomic_leaves=atomic_leaves,
        evidence_by_representation_id=evidence_by_representation_id,
    )
    return tuple(
        (
            *evidence_by_representation_id.values(),
            *continuations.values(),
        )
    )


def paragraph_evidence_source_lineage(
    leaves: tuple[IndexedLeaf, ...],
    paragraph_bundles: tuple[ParagraphRepresentationBundle, ...],
) -> dict[str, tuple[str, ...]]:
    """Map each materialized paragraph-evidence leaf to its indexed source leaves."""

    atomic_leaves = {leaf.leaf_id: leaf for leaf in leaves}
    artifacts = {
        artifact.reference.representation_id: artifact
        for bundle in paragraph_bundles
        for artifact in (*bundle.children, *bundle.parents)
    }
    evidence_by_representation_id = {
        representation_id: _representation_evidence_leaf(
            artifact,
            atomic_leaves=atomic_leaves,
        )
        for representation_id, artifact in artifacts.items()
    }
    continuations = _continuation_evidence_by_child_representation_id(
        artifacts, atomic_leaves=atomic_leaves,
        evidence_by_representation_id=evidence_by_representation_id,
    )
    lineage = {
        evidence_by_representation_id[representation_id].leaf_id: tuple(
            artifact.reference.source_leaf_ids
        )
        for representation_id, artifact in artifacts.items()
    }
    for child_id, continuation in continuations.items():
        child = artifacts[child_id]
        assert child.parent_representation_id is not None
        parent = artifacts[child.parent_representation_id]
        assert parent.next_representation_id is not None
        following = artifacts[parent.next_representation_id]
        elements = set(continuation.element_ids)
        lineage[continuation.leaf_id] = tuple(dict.fromkeys(
            leaf_id for leaf_id in (*child.reference.source_leaf_ids, *following.reference.source_leaf_ids)
            if elements.intersection(atomic_leaves[leaf_id].element_ids)
        ))
    return lineage


def _heading_context_leaf_ids(
    paragraph_leaf: IndexedLeaf,
    *,
    atomic_leaves: dict[str, IndexedLeaf],
) -> tuple[str, ...]:
    """Return the nearest authenticated heading that scopes a paragraph passage."""

    if not paragraph_leaf.heading_path:
        return ()
    heading_text = " ".join(paragraph_leaf.heading_path[-1].split()).casefold()
    candidates = tuple(
        leaf
        for leaf in atomic_leaves.values()
        if leaf.document_id == paragraph_leaf.document_id
        and leaf.modality == "heading"
        and " ".join(leaf.text.split()).casefold() == heading_text
        and leaf.source_order <= paragraph_leaf.source_order
    )
    if not candidates:
        return ()
    nearest = max(candidates, key=lambda leaf: (leaf.source_order, leaf.leaf_id))
    return (nearest.leaf_id,)


def _bounded_complete_document_evidence(
    *,
    atomic_leaves: dict[str, IndexedLeaf],
    paragraph_bundles: tuple[ParagraphRepresentationBundle, ...],
    representations: Mapping[str, RepresentationArtifact] | None = None,
    parent_representation_ids: Collection[str] = (),
    paragraph_evidence_by_representation_id: Mapping[str, IndexedLeaf],
    allowed_document_ids: frozenset[str],
    character_budget: int,
    maximum_items: int = 12,
) -> tuple[IndexedLeaf, ...]:
    """Return complete coherent evidence only when the requested scope is safely bounded."""

    document_ids = allowed_document_ids or frozenset(
        leaf.document_id for leaf in atomic_leaves.values()
    )
    parent_ids = (
        {
            parent.reference.representation_id
            for bundle in paragraph_bundles
            for parent in bundle.parents
            if any(
                atomic_leaves[source_leaf_id].document_id in document_ids
                for source_leaf_id in parent.reference.source_leaf_ids
            )
        }
        if paragraph_bundles
        else set(representations.parent_ids_for_documents(document_ids))
        if isinstance(representations, FileBackedRepresentationCatalogue)
        else {
            representation_id
            for representation_id in parent_representation_ids
            if representations is not None
            and any(
                atomic_leaves[source_leaf_id].document_id in document_ids
                for source_leaf_id in representations[
                    representation_id
                ].reference.source_leaf_ids
            )
        }
    )
    coherent_paragraphs = (
        paragraph_evidence_by_representation_id[representation_id]
        for representation_id in parent_ids
    )
    structured = (
        leaf
        for leaf in atomic_leaves.values()
        if leaf.document_id in document_ids and _is_direct_structured_evidence_leaf(leaf)
    )
    candidates = tuple(
        sorted(
            {leaf.leaf_id: leaf for leaf in (*coherent_paragraphs, *structured)}.values(),
            key=lambda leaf: (leaf.document_id, leaf.source_order, leaf.leaf_id),
        )
    )
    if (
        len(candidates) > maximum_items
        or sum(len(leaf.text) for leaf in candidates) > character_budget
    ):
        return ()
    return candidates


def _bounded_complete_section_evidence(
    *,
    atomic_leaves: dict[str, IndexedLeaf],
    representations: Mapping[str, RepresentationArtifact],
    paragraph_evidence_by_representation_id: Mapping[str, IndexedLeaf],
    target_document_ids: frozenset[str],
    target_section_labels: tuple[str, ...],
    character_budget: int,
    maximum_items: int,
) -> tuple[IndexedLeaf, ...]:
    """Resolve exact authenticated section paths without inferring prose meaning."""

    if not target_section_labels:
        return ()
    authenticated_labels = {
        label for artifact in representations.values() for label in artifact.section_path
    }
    target_labels = set(target_section_labels) & authenticated_labels
    if not target_labels:
        return ()
    selected_representations = tuple(
        artifact
        for artifact in representations.values()
        if artifact.reference.representation_id in paragraph_evidence_by_representation_id
        and (
            not target_document_ids
            or any(
                atomic_leaves[leaf_id].document_id in target_document_ids
                for leaf_id in artifact.reference.source_leaf_ids
            )
        )
        and target_labels.intersection(artifact.section_path)
    )
    coherent = tuple(
        paragraph_evidence_by_representation_id[artifact.reference.representation_id]
        for artifact in selected_representations
    )
    structured_leaf_ids = {
        leaf_id
        for artifact in selected_representations
        for leaf_id in artifact.reference.source_leaf_ids
        if _is_direct_structured_evidence_leaf(atomic_leaves[leaf_id])
    }
    candidates = tuple(
        sorted(
            {
                leaf.leaf_id: leaf
                for leaf in (
                    *coherent,
                    *(atomic_leaves[leaf_id] for leaf_id in structured_leaf_ids),
                )
            }.values(),
            key=lambda leaf: (leaf.document_id, leaf.source_order, leaf.leaf_id),
        )
    )
    if (
        len(candidates) > maximum_items
        or sum(len(leaf.text) for leaf in candidates) > character_budget
    ):
        return ()
    return candidates


def _requires_dense_index(profile: LibraryRetrievalProfile) -> bool:
    return profile.kind in {
        RetrievalProfileKind.dense_hash_control,
        RetrievalProfileKind.hybrid_hash_control,
    }


class _PersistentLexicalSnapshotMetadata(Protocol):
    @property
    def schema_version(self) -> str: ...

    @property
    def generation(self) -> GenerationRef: ...

    @property
    def paragraph_artifacts(self) -> tuple[ParagraphArtifactRef, ...]: ...


def _index_cache_key(
    snapshot: _PersistentLexicalSnapshotMetadata,
    profile: LibraryRetrievalProfile,
) -> str:
    # The store authenticates the complete immutable snapshot before exposing it.
    # Its corpus-root and manifest digests already bind every source leaf and, for
    # v5 snapshots, every paragraph-artifact reference. Re-serialising those
    # hundreds of thousands of records here made even a cache hit proportional to
    # corpus size.
    return canonical_digest(
        {
            "snapshot_schema_version": snapshot.schema_version,
            "generation": snapshot.generation.model_dump(mode="json"),
            "retrieval_profile": index_storage_profile(profile).model_dump(mode="json"),
            "dense_required": _requires_dense_index(profile),
            "evidence_reconstruction": RETRIEVAL_EVIDENCE_RECONSTRUCTION_VERSION,
        }
    )


def _provider_catalogue_key(
    snapshot: CorpusSnapshot,
    paragraph_bundles: tuple[ParagraphRepresentationBundle, ...],
    *,
    file_backed: bool = False,
) -> str:
    del paragraph_bundles
    return canonical_digest(
        {
            "generation": snapshot.generation.model_dump(mode="json"),
            "paragraph_artifacts": [
                reference.model_dump(mode="json")
                for reference in snapshot.paragraph_artifacts
            ],
            "evidence_reconstruction": RETRIEVAL_EVIDENCE_RECONSTRUCTION_VERSION,
            "file_backed_paragraph_runtime": file_backed,
        }
    )


def _build_provider_catalogue(
    snapshot: CorpusSnapshot,
    paragraph_bundles: tuple[ParagraphRepresentationBundle, ...],
    *,
    representation_catalogue: FileBackedRepresentationCatalogue | None = None,
) -> _LocalLibraryProviderCatalogue:
    # Catalogue inputs are immutable. Validate them when constructing the cached
    # catalogue, rather than rescanning the complete generation for every provider.
    if representation_catalogue is None:
        _validate_paragraph_bundle_closure(snapshot, paragraph_bundles)
        representations: Mapping[str, RepresentationArtifact] = {
            artifact.reference.representation_id: artifact
            for paragraph_bundle in paragraph_bundles
            for artifact in (*paragraph_bundle.children, *paragraph_bundle.parents)
        }
        parent_representation_ids: Collection[str] = frozenset(
            parent.reference.representation_id
            for paragraph_bundle in paragraph_bundles
            for parent in paragraph_bundle.parents
        )
    else:
        if representation_catalogue.references != snapshot.paragraph_artifacts:
            raise ValueError("file-backed paragraph catalogue belongs to another snapshot")
        representations = representation_catalogue
        parent_representation_ids = representation_catalogue.parent_representation_ids
    atomic_leaves = _DocumentScopedIndexedLeaves(snapshot.leaves)
    paragraph_evidence: Mapping[str, IndexedLeaf] = (
        _LazyParagraphEvidenceByRepresentation(
            representations,
            atomic_leaves=atomic_leaves,
        )
    )
    continuation_evidence: Mapping[str, IndexedLeaf] = (
        _LazyContinuationEvidenceByChild(
            catalogue=representation_catalogue, atomic_leaves=atomic_leaves,
            evidence_by_representation_id=paragraph_evidence,
        )
        if representation_catalogue is not None
        else _continuation_evidence_by_child_representation_id(
            representations, atomic_leaves=atomic_leaves,
            evidence_by_representation_id=paragraph_evidence,
        )
    )
    representation_id_by_paragraph_evidence_leaf_id: Mapping[str, str] = (
        representation_catalogue.representation_id_by_evidence_leaf_id
        if representation_catalogue is not None
        else {
            _paragraph_evidence_leaf_id(artifact): representation_id
            for representation_id, artifact in representations.items()
        }
    )
    retrieval_leaves = (
        tuple(
            leaf for leaf in snapshot.leaves if _is_direct_structured_evidence_leaf(leaf)
        )
        if representation_catalogue is not None
        else reconstruct_retrieval_evidence(snapshot.leaves)
    )
    return _LocalLibraryProviderCatalogue(
        cache_key=_provider_catalogue_key(
            snapshot,
            paragraph_bundles,
            file_backed=representation_catalogue is not None,
        ),
        representations=representations,
        parent_representation_ids=parent_representation_ids,
        leaves=_DocumentScopedIndexedLeaves(retrieval_leaves),
        atomic_leaves=atomic_leaves,
        paragraph_evidence_by_representation_id=paragraph_evidence,
        continuation_evidence_by_child_representation_id=continuation_evidence,
        paragraph_evidence_leaves=_LazyParagraphEvidenceLeaves(
            representation_id_by_leaf_id=(
                representation_id_by_paragraph_evidence_leaf_id
            ),
            file_catalogue=None,
            evidence_by_representation_id=paragraph_evidence,
            continuations=continuation_evidence,
        ),
        representation_id_by_paragraph_evidence_leaf_id=(
            representation_id_by_paragraph_evidence_leaf_id
        ),
        documents={item.document_id: item for item in snapshot.documents},
    )


def _build_index_bundle(
    snapshot: CorpusSnapshot,
    profile: LibraryRetrievalProfile,
    *,
    cache_key: str,
    paragraph_bundles: tuple[ParagraphRepresentationBundle, ...] = (),
    representation_catalogue: FileBackedRepresentationCatalogue | None = None,
    persistent_root: Path | None = None,
    cancellation: Event | None = None,
    catalogue: _LocalLibraryProviderCatalogue | None = None,
    prepared_paragraph_index: PersistentLocalIndexDocumentLexicalIndex | None = None,
) -> _LocalLibraryIndexBundle:
    started_ns = perf_counter_ns()
    generation_id = snapshot.generation.generation_id
    active_catalogue = catalogue or _build_provider_catalogue(
        snapshot,
        paragraph_bundles,
        representation_catalogue=representation_catalogue,
    )
    leaves = tuple(active_catalogue.leaves.values())
    source_index_leaves = (
        leaves
        if profile.paragraph_mode == "none"
        else tuple(
            leaf
            for leaf in leaves
            if profile.paragraph_mode == "child_parent"
            and _is_direct_structured_evidence_leaf(leaf)
        )
    )
    lexical = (
        LocalLexicalIndex(
            source_index_leaves,
            configuration=(
                profile.source_leaf_lexical_configuration or profile.lexical_configuration
            ),
        )
        if source_index_leaves
        else None
    )
    dense = LocalDenseIndex(leaves) if _requires_dense_index(profile) else None
    atomic_leaves = active_catalogue.atomic_leaves
    paragraph_documents = _paragraph_index_documents(
        paragraph_bundles,
        mode=profile.paragraph_mode,
        source_leaves=atomic_leaves,
        representation_catalogue=representation_catalogue,
    )
    paragraph_configuration = _effective_paragraph_lexical_configuration(
        profile,
        paragraph_bundles,
        representation_catalogue=representation_catalogue,
    )
    paragraph_lexical: LocalIndexDocumentLexicalIndex | PersistentLocalIndexDocumentLexicalIndex | None
    paragraph_lexical = prepared_paragraph_index
    if prepared_paragraph_index is not None:
        if prepared_paragraph_index.configuration != paragraph_configuration:
            raise ValueError("prepared paragraph index configuration differs from the corpus")
    elif paragraph_documents:
        paragraph_lexical = (
            PersistentLocalIndexDocumentLexicalIndex.open_or_build(
                root=persistent_root,
                documents=paragraph_documents,
                configuration=paragraph_configuration,
                cache_key=cache_key,
                generation_id=generation_id,
                persistence_key=_persistent_lexical_store_key(
                    snapshot,
                    profile,
                ),
                cancellation=cancellation,
            )
            if persistent_root is not None
            else LocalIndexDocumentLexicalIndex(
                # The snapshot has already authenticated retained paragraph bundles.
                # Keep their original identities in storage and bind the in-memory
                # search rows to the single snapshot they serve.
                tuple(
                    document
                    if document.generation_id == generation_id
                    else document.model_copy(update={"generation_id": generation_id})
                    for document in paragraph_documents.values()
                ),
                configuration=paragraph_configuration,
            )
        )
    return _LocalLibraryIndexBundle(
        cache_key=cache_key,
        leaves={leaf.leaf_id: leaf for leaf in leaves},
        documents=active_catalogue.documents,
        lexical=lexical,
        dense=dense,
        paragraph_documents=paragraph_documents,
        paragraph_lexical=paragraph_lexical,
        build_ms=(perf_counter_ns() - started_ns) / 1_000_000,
    )


def _persistent_lexical_store_key(
    snapshot: _PersistentLexicalSnapshotMetadata,
    profile: LibraryRetrievalProfile,
) -> str:
    """Identify one append-compatible paragraph-index family across corpus generations."""
    return canonical_digest(
        {
            "profile": index_storage_profile(profile).model_dump(mode="json"),
            "paragraph_profiles": sorted(
                {
                    (reference.profile_id, reference.profile_digest)
                    for reference in snapshot.paragraph_artifacts
                }
            ),
            "evidence_reconstruction": RETRIEVAL_EVIDENCE_RECONSTRUCTION_VERSION,
            "persistent_lexical_implementation": (PERSISTENT_PARAGRAPH_BM25_IMPLEMENTATION_ID),
        }
    )


def persistent_lexical_profile_digest(
    snapshot: _PersistentLexicalSnapshotMetadata,
    profile: LibraryRetrievalProfile,
) -> str:
    return _persistent_lexical_store_key(snapshot, profile)


def persistent_lexical_status(
    snapshot: _PersistentLexicalSnapshotMetadata,
    profile: LibraryRetrievalProfile,
    *,
    root: Path,
) -> PersistentLexicalStatus | None:
    return PersistentLocalIndexDocumentLexicalIndex.status(
        root=root,
        persistence_key=_persistent_lexical_store_key(snapshot, profile),
        cache_key=_index_cache_key(snapshot, profile),
        generation_id=snapshot.generation.generation_id,
    )


def prepare_persistent_lexical_index(
    snapshot: CorpusSnapshot,
    profile: LibraryRetrievalProfile,
    *,
    paragraph_bundles: tuple[ParagraphRepresentationBundle, ...],
    root: Path,
    cancellation: Event | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> LocalIndexDocumentReceipt:
    if profile.paragraph_mode == "none":
        raise ValueError("persistent paragraph lexical preparation requires paragraph mode")
    atomic_leaves = {leaf.leaf_id: leaf for leaf in snapshot.leaves}
    documents = _paragraph_index_documents(
        paragraph_bundles,
        mode=profile.paragraph_mode,
        source_leaves=atomic_leaves,
    )
    index = PersistentLocalIndexDocumentLexicalIndex.open_or_build(
        root=root,
        documents=documents,
        configuration=_effective_paragraph_lexical_configuration(profile, paragraph_bundles),
        cache_key=_index_cache_key(snapshot, profile),
        generation_id=snapshot.generation.generation_id,
        persistence_key=_persistent_lexical_store_key(snapshot, profile),
        cancellation=cancellation,
        progress=progress,
    )
    try:
        return index.receipt
    finally:
        index.close()


def _effective_paragraph_lexical_configuration(
    profile: LibraryRetrievalProfile,
    paragraph_bundles: tuple[ParagraphRepresentationBundle, ...],
    *,
    representation_catalogue: FileBackedRepresentationCatalogue | None = None,
) -> LexicalIndexConfiguration:
    if (
        profile.lexical_configuration.tokenization
        != LexicalTokenization.surface_parts_and_english_morphology
    ):
        return profile.lexical_configuration
    languages = (
        representation_catalogue.declared_languages
        if representation_catalogue is not None
        else {(bundle.declared_language or "").casefold() for bundle in paragraph_bundles}
    )
    if languages == {"en"}:
        return profile.lexical_configuration
    return RAGI_PARAGRAPH_BM25_CONFIGURATION


def _morphology_status(
    profile: LibraryRetrievalProfile,
    paragraph_bundles: tuple[ParagraphRepresentationBundle, ...],
    *,
    representation_catalogue: FileBackedRepresentationCatalogue | None = None,
) -> str:
    if (
        profile.lexical_configuration.tokenization
        != LexicalTokenization.surface_parts_and_english_morphology
    ):
        return "disabled"
    return (
        "active:en"
        if _effective_paragraph_lexical_configuration(
            profile,
            paragraph_bundles,
            representation_catalogue=representation_catalogue,
        )
        == profile.lexical_configuration
        else "surface_fallback:unsupported_or_unknown_language"
    )


def _validate_paragraph_bundle_closure(
    snapshot: CorpusSnapshot,
    bundles: tuple[ParagraphRepresentationBundle, ...],
) -> None:
    if not bundles:
        return
    references = {reference.bundle_id: reference for reference in snapshot.paragraph_artifacts}
    if len(references) != len(snapshot.paragraph_artifacts):
        raise ValueError("paragraph artifact references contain duplicate bundle identities")
    by_id = {bundle.bundle_id: bundle for bundle in bundles}
    if len(by_id) != len(bundles) or set(by_id) != set(references):
        raise ValueError("paragraph bundles do not close over the snapshot references")
    leaves = {leaf.leaf_id: leaf for leaf in snapshot.leaves}
    for bundle_id, bundle in by_id.items():
        reference = references[bundle_id]
        for artifact in (*bundle.children, *bundle.parents):
            if tuple(artifact.reference.taint_access_scope) != ("public",):
                raise ValueError(
                    "local paragraph retrieval cannot expose a non-public representation"
                )
        # ParagraphRepresentationBundle is frozen and validates bundle_id from all
        # semantic fields at construction. The store separately authenticates the
        # serialized artifact digest before exposing a snapshot. Re-serializing the
        # full in-memory bundle here repeated that completed file-integrity check.
        if (
            bundle.generation_id != reference.source_generation_id
            or bundle.paragraph_structure_id != reference.structure_id
            or bundle.paragraph_structure_digest != reference.structure_digest
            or bundle.document_ir_digest != reference.document_ir_digest
            or bundle.profile_id != reference.profile_id
            or bundle.profile_digest != reference.profile_digest
            or bundle.declared_language != reference.declared_language
        ):
            raise ValueError("paragraph bundle is not authenticated by the snapshot")
        for artifact in (*bundle.children, *bundle.parents):
            for leaf_id in artifact.reference.source_leaf_ids:
                leaf = leaves.get(leaf_id)
                if leaf is None or leaf.document_id != reference.document_id:
                    raise ValueError("paragraph representation source closure is stale")


def _paragraph_index_documents(
    bundles: tuple[ParagraphRepresentationBundle, ...],
    *,
    mode: Literal["none", "child", "parent", "child_parent"],
    source_leaves: dict[str, IndexedLeaf],
    representation_catalogue: FileBackedRepresentationCatalogue | None = None,
) -> Mapping[str, LocalIndexDocument]:
    if mode == "none":
        return {}
    selected_artifacts: Mapping[str, RepresentationArtifact] = (
        representation_catalogue.parents
        if representation_catalogue is not None and mode == "parent"
        else representation_catalogue.children
        if representation_catalogue is not None
        else {
            artifact.reference.representation_id: artifact
            for bundle in bundles
            for artifact in (bundle.parents if mode == "parent" else bundle.children)
        }
    )
    expected_count = (
        len(selected_artifacts)
        if representation_catalogue is not None
        else sum(
            len(bundle.parents if mode == "parent" else bundle.children)
            for bundle in bundles
        )
    )
    if len(selected_artifacts) != expected_count:
        raise ValueError("paragraph index contains duplicate representation identities")
    return _LazyParagraphDocumentCatalogue(
        artifacts=selected_artifacts,
        source_leaves=source_leaves,
    )


class _LazyParagraphDocumentCatalogue(Mapping[str, LocalIndexDocument]):
    """Hydrate paragraph index documents only when indexing or selecting a candidate."""

    def __init__(
        self,
        *,
        artifacts: Mapping[str, RepresentationArtifact],
        source_leaves: dict[str, IndexedLeaf],
    ) -> None:
        self._artifacts = artifacts
        self._source_leaves = source_leaves

    def __getitem__(self, identity: str) -> LocalIndexDocument:
        artifact = self._artifacts[identity.removeprefix("index-document:")]
        return representation_index_document(
            artifact,
            source_leaves=self._source_leaves,
        )

    def __iter__(self):
        return (f"index-document:{representation_id}" for representation_id in self._artifacts)

    def __len__(self) -> int:
        return len(self._artifacts)


def _prioritize_substantive_paragraph_hits(
    hits: tuple[LocalIndexDocumentSearchHit, ...],
    *,
    documents: Mapping[str, LocalIndexDocument],
    representations: Mapping[str, RepresentationArtifact],
    verified_continuation: Callable[[RepresentationArtifact], bool] | None = None,
) -> tuple[LocalIndexDocumentSearchHit, ...]:
    """Keep BM25 order while placing answer-bearing prose before structural fragments."""

    substantive: list[LocalIndexDocumentSearchHit] = []
    structural: list[LocalIndexDocumentSearchHit] = []
    for hit in hits:
        document = documents[hit.index_document_id]
        representation = representations[document.representation_id or ""]
        target = (
            substantive
            if _is_substantive_paragraph_retrieval_text(
                representation.retrieval_text or "",
                section_path=representation.section_path,
                verify_lowercase=partial(verified_continuation, representation) if verified_continuation else None,
            )
            else structural
        )
        target.append(hit)
    return tuple((*substantive, *structural))


def _order_fused_paragraph_hits(
    hits: tuple[LocalIndexDocumentSearchHit, ...],
    *,
    reranked: bool,
    documents: Mapping[str, LocalIndexDocument],
    representations: Mapping[str, RepresentationArtifact],
    verified_continuation: Callable[[RepresentationArtifact], bool] | None = None,
) -> tuple[LocalIndexDocumentSearchHit, ...]:
    """Prioritize prose only when a reranker has not already ordered the pool."""

    if reranked:
        return hits
    return _prioritize_substantive_paragraph_hits(
        hits,
        documents=documents,
        representations=representations,
        verified_continuation=verified_continuation,
    )


def _prioritize_substantive_paragraph_lane_hits(
    hits_by_lane: Mapping[str, tuple[LocalIndexDocumentSearchHit, ...]],
    *,
    documents: Mapping[str, LocalIndexDocument],
    representations: Mapping[str, RepresentationArtifact],
    verified_continuation: Callable[[RepresentationArtifact], bool] | None = None,
) -> dict[str, tuple[LocalIndexDocumentSearchHit, ...]]:
    """Apply structural quality ordering before lexical candidates are protected."""

    return {
        lane_id: _prioritize_substantive_paragraph_hits(
            hits,
            documents=documents,
            representations=representations,
            verified_continuation=verified_continuation,
        )
        for lane_id, hits in hits_by_lane.items()
    }


def _bounded_child_parent_routes(
    paragraph_hits: tuple[LocalIndexDocumentSearchHit, ...],
    leaf_hits: tuple[LocalSearchHit, ...],
    *,
    top_k: int,
) -> tuple[tuple[str, str, float, int], ...]:
    """Keep coherent paragraph evidence primary while retaining structured evidence."""

    if not paragraph_hits:
        return tuple(
            ("source_leaf", hit.leaf_id, hit.score, hit.rank)
            for hit in leaf_hits[:top_k]
        )
    structured_budget = min(
        len(leaf_hits),
        0 if top_k == 1 else max(1, top_k // 4),
    )
    paragraph_budget = min(len(paragraph_hits), top_k - structured_budget)
    routes = [
        ("paragraph_child", hit.index_document_id, hit.score, hit.rank)
        for hit in paragraph_hits[:paragraph_budget]
    ]
    routes.extend(
        ("source_leaf", hit.leaf_id, hit.score, hit.rank)
        for hit in leaf_hits[:structured_budget]
    )
    remaining = top_k - len(routes)
    if remaining:
        routes.extend(
            ("paragraph_child", hit.index_document_id, hit.score, hit.rank)
            for hit in paragraph_hits[paragraph_budget : paragraph_budget + remaining]
        )
        remaining = top_k - len(routes)
    if remaining:
        routes.extend(
            ("source_leaf", hit.leaf_id, hit.score, hit.rank)
            for hit in leaf_hits[
                structured_budget : structured_budget + remaining
            ]
        )
    return tuple(routes)


_FOLLOW_ON_QUESTION = re.compile(
    r"(?:[,;]\s*(?:and\s+)?|\s+and\s+)"
    r"(?=(?:what|who|how|why|where|when|which)\b)",
    flags=re.IGNORECASE,
)
_DIFFERS_FROM_QUESTION = re.compile(
    r"^(?:how|in\s+what\s+ways?)\s+(?:does|do)\s+(.+?)\s+"
    r"differ(?:s)?\s+from\s+(.+?)[?.!]*$",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class _ParagraphQueryLaneSpec:
    lane_id: str
    query: str
    requirement_ids: tuple[str, ...]
    obligation_ids: tuple[str, ...] = ()
    allowed_document_ids: frozenset[str] | None = None


def _local_plan_documents(
    planned_ids: frozenset[str], plan_document_ids: Mapping[str, str] | None,
) -> frozenset[str]:
    if plan_document_ids is None:
        return planned_ids
    return frozenset(plan_document_ids[item] for item in planned_ids if item in plan_document_ids)


def _paragraph_query_wave(
    *,
    query: str,
    requirement_plan: QuestionRequirementPlan | None,
    plan_document_ids: Mapping[str, str] | None = None,
) -> tuple[RetrievalQueryPlan | None, tuple[_ParagraphQueryLaneSpec, ...]]:
    if requirement_plan is not None and requirement_plan.query_digest == text_digest(query):
        query_plan = retrieval_query_plan_from_requirements(
            user_query=query,
            requirement_plan=requirement_plan,
        )
        requirements = {item.requirement_id: item for item in requirement_plan.requirements}
        complete_document_fallback_scope = (
            frozenset(requirement_plan.adaptive_context_document_ids)
            if requirement_plan.complete_read_restricts_search
            else None
        )
        specs = []
        for lane in query_plan.lanes:
            document_scopes = []
            for requirement_id in lane.requirement_ids:
                planning = requirements[requirement_id].planning
                if planning is not None:
                    document_scopes.append(frozenset(planning.allowed_document_ids))
            allowed_documents = (
                frozenset().union(*document_scopes)
                if document_scopes and all(document_scopes)
                else complete_document_fallback_scope
            )
            specs.append(
                _ParagraphQueryLaneSpec(
                    lane_id=lane.lane_id,
                    query=lane.query,
                    requirement_ids=lane.requirement_ids,
                    obligation_ids=lane.obligation_ids,
                    allowed_document_ids=(
                        _local_plan_documents(allowed_documents, plan_document_ids)
                        if allowed_documents else None
                    ),
                )
            )
        return query_plan, tuple(specs)
    queries = _paragraph_query_lanes(query)
    return None, tuple(
        _ParagraphQueryLaneSpec(
            lane_id=(
                "retrieval-lane:original" if index == 0 else f"retrieval-lane:heuristic:{index}"
            ),
            query=lane_query,
            requirement_ids=(),
            obligation_ids=(),
        )
        for index, lane_query in enumerate(queries)
    )


def _run_paragraph_query_batch(
    index: LocalIndexDocumentLexicalIndex | PersistentLocalIndexDocumentLexicalIndex,
    *,
    lane_specs: tuple[_ParagraphQueryLaneSpec, ...],
    top_k: int,
    allowed_document_ids: frozenset[str] = frozenset(),
) -> tuple[
    dict[str, tuple[LocalIndexDocumentSearchHit, ...]],
    tuple[RetrievalTaskObservation, ...],
]:
    if not lane_specs or len(lane_specs) > LOCAL_PARAGRAPH_RETRIEVAL_CAPABILITY.maximum_tasks:
        raise ValueError("paragraph retrieval wave exceeds its declared task capability")
    hits_by_lane: dict[str, tuple[LocalIndexDocumentSearchHit, ...]] = {}
    observations: list[RetrievalTaskObservation] = []
    for lane in lane_specs:
        started_ns = perf_counter_ns()
        effective_scope: frozenset[str] | None
        if allowed_document_ids and lane.allowed_document_ids is not None:
            effective_scope = allowed_document_ids & lane.allowed_document_ids
        elif lane.allowed_document_ids is not None:
            effective_scope = lane.allowed_document_ids
        else:
            effective_scope = allowed_document_ids or None
        hits = index.search(
            lane.query,
            top_k=top_k,
            allowed_document_ids=effective_scope,
        )
        hits_by_lane[lane.lane_id] = hits
        observations.append(
            RetrievalTaskObservation(
                lane_id=lane.lane_id,
                query_digest=text_digest(lane.query),
                requirement_ids=lane.requirement_ids,
                obligation_ids=lane.obligation_ids,
                scheduling_mode=RetrievalSchedulingMode.batch,
                returned_candidate_count=len(hits),
                duration_ms=(perf_counter_ns() - started_ns) / 1_000_000,
            )
        )
    return hits_by_lane, tuple(observations)


def _protect_requirement_lane_hits(
    hits: tuple[LocalIndexDocumentSearchHit, ...],
    *,
    lane_hits: dict[str, tuple[LocalIndexDocumentSearchHit, ...]],
    query_plan: RetrievalQueryPlan,
    protected_original_count: int,
    documents: Mapping[str, LocalIndexDocument] | None = None,
    protect_distinct_documents: bool = False,
) -> tuple[LocalIndexDocumentSearchHit, ...]:
    if protect_distinct_documents and documents is None:
        raise ValueError("distinct-document lane protection requires the document catalogue")
    by_id = {item.index_document_id: item for item in hits}
    selected: list[LocalIndexDocumentSearchHit] = []
    selected_ids: set[str] = set()
    selected_document_ids: set[str] = set()

    def add(hit: LocalIndexDocumentSearchHit) -> None:
        if hit.index_document_id in by_id and hit.index_document_id not in selected_ids:
            selected.append(by_id[hit.index_document_id])
            selected_ids.add(hit.index_document_id)
            if documents is not None:
                selected_document_ids.add(documents[hit.index_document_id].document_id)

    original_lane = query_plan.lanes[0]
    for hit in lane_hits[original_lane.lane_id][:protected_original_count]:
        add(hit)
    for lane in query_plan.lanes[1:]:
        candidates = tuple(
            hit
            for hit in lane_hits[lane.lane_id]
            if hit.index_document_id not in selected_ids
        )
        representative = next(
            (
                hit
                for hit in candidates
                if not protect_distinct_documents
                or (
                    documents is not None
                    and documents[hit.index_document_id].document_id
                    not in selected_document_ids
                )
            ),
            candidates[0] if candidates else None,
        )
        if representative is not None:
            add(representative)
    for hit in hits:
        add(hit)
    return tuple(selected)


def _protect_material_lane_representatives(
    hits: tuple[LocalIndexDocumentSearchHit, ...], *, plan: QuestionRequirementPlan,
    lanes: Iterable[RetrievalQueryLane], lane_hits: Mapping[str, tuple[LocalIndexDocumentSearchHit, ...]],
    fusion: FusedRetrievalWave | None, reranked: bool = False,
) -> tuple[tuple[LocalIndexDocumentSearchHit, ...], dict[str, list[str]]]:
    """Reserve each named need's best eligible hit before prose routes are truncated."""
    material = {item.requirement_id for item in plan.requirements if item.material}
    material.update(item.obligation_id for item in plan.retrieval_obligations if item.materiality.value == "material")
    eligible = {hit.index_document_id: hit for hit in hits}
    pools: dict[str, dict[str, int]] = {}
    discovery_leads: dict[str, LocalIndexDocumentSearchHit] = {}
    for lane in lanes:
        needs = [key for key in (*lane.requirement_ids, *lane.obligation_ids) if key in material]
        if lane.original_query or not needs:
            continue
        # These are scope-filtered candidates from this particular search. A
        # specific alternative can have little support from the other queries.
        if lane.preserve_candidate_lead and not reranked and lane_hits[lane.lane_id]:
            discovery_leads[f"route:{lane.lane_id}"] = lane_hits[lane.lane_id][0]
        if fusion is None:
            ranked = [hit.index_document_id for hit in lane_hits[lane.lane_id]]
        else:
            scores = {
                f"index-document:{hit.representation_id}": sum(
                    part.rrf_contribution for part in hit.contributions if part.lane_id == lane.lane_id
                )
                for hit in fusion.hits if any(part.lane_id == lane.lane_id for part in hit.contributions)
            }
            # The existing reranked/fused order breaks equal lane scores.
            ranked = sorted((key for key in eligible if key in scores), key=scores.__getitem__, reverse=True)
        for need in needs:
            pool = pools.setdefault(need, {})
            for rank, key in enumerate(ranked, 1):
                if key in eligible:
                    pool[key] = min(pool.get(key, rank), rank)
    ordered = {need: sorted(pool, key=pool.__getitem__) for need, pool in pools.items() if pool}
    for key, lead in discovery_leads.items():
        ordered[key] = [lead.index_document_id]
        eligible.setdefault(lead.index_document_id, lead)
    representatives = dict.fromkeys(group[0] for group in ordered.values())
    return (
        tuple(eligible[key] for key in (*representatives, *(key for key in eligible if key not in representatives))),
        ordered,
    )


def _requirement_evidence_pools(
    *,
    query_plan: RetrievalQueryPlan | None,
    candidate_ids_by_lane: Mapping[str, tuple[str, ...]],
) -> dict[str, list[str]]:
    if query_plan is None:
        return {}
    pools: dict[str, list[str]] = {
        requirement_id: [] for requirement_id in query_plan.requirement_ids
    }
    for lane in query_plan.lanes:
        for requirement_id in lane.requirement_ids:
            pool = pools[requirement_id]
            for candidate_id in candidate_ids_by_lane[lane.lane_id]:
                if candidate_id not in pool:
                    pool.append(candidate_id)
    return pools


def _obligation_evidence_pools(
    *,
    query_plan: RetrievalQueryPlan | None,
    candidate_ids_by_lane: Mapping[str, tuple[str, ...]],
) -> dict[str, list[str]]:
    if query_plan is None:
        return {}
    pools: dict[str, list[str]] = {obligation_id: [] for obligation_id in query_plan.obligation_ids}
    for lane in query_plan.lanes:
        for obligation_id in lane.obligation_ids:
            pool = pools[obligation_id]
            for candidate_id in candidate_ids_by_lane[lane.lane_id]:
                if candidate_id not in pool:
                    pool.append(candidate_id)
    return pools


def _retrieval_candidate_ids_by_lane(
    *,
    lane_hits: Mapping[str, tuple[LocalIndexDocumentSearchHit, ...]],
    fusion_wave: FusedRetrievalWave | None,
) -> dict[str, tuple[str, ...]]:
    """Expose every independently retrieved candidate to requirement diagnostics."""

    if fusion_wave is None:
        return {
            lane_id: tuple(hit.index_document_id for hit in hits)
            for lane_id, hits in lane_hits.items()
        }
    if set(fusion_wave.lexical_candidate_ids_by_lane) != set(lane_hits):
        raise ValueError("fusion lexical lanes differ from the retrieval query plan")
    if set(fusion_wave.dense_candidate_ids_by_lane) != set(lane_hits):
        raise ValueError("fusion dense lanes differ from the retrieval query plan")
    return {
        lane_id: tuple(
            dict.fromkeys(
                (
                    *fusion_wave.lexical_candidate_ids_by_lane[lane_id],
                    *fusion_wave.dense_candidate_ids_by_lane[lane_id],
                )
            )
        )
        for lane_id in lane_hits
    }


def _reranker_lane_representatives(
    hits: tuple[FusedRetrievalHit, ...],
    *,
    lane_ids: tuple[str, ...],
) -> frozenset[str]:
    """Protect one available fused candidate for every planned retrieval lane."""

    protected: set[str] = set()
    for lane_id in lane_ids:
        representative = next(
            (
                hit.candidate_id
                for hit in hits
                if any(item.lane_id == lane_id for item in hit.contributions)
            ),
            None,
        )
        if representative is None:
            raise ValueError("reranker input has no representative for a planned query lane")
        protected.add(representative)
    return frozenset(protected)


def _rank_reference_target_passages(
    *,
    query: str,
    target_description: str,
    anchor: ReferenceTargetAnchor,
    passages: tuple[ReferenceTargetPassage, ...],
    maximum_hits: int,
    maximum_characters: int,
) -> tuple[str, ...]:
    """Select bounded target material using the frozen question inside one anchor."""

    if not passages:
        return ()
    index = LocalIndexDocumentLexicalIndex(
        tuple(
            LocalIndexDocument(
                index_document_id=passage.evidence_id,
                generation_id=passage.generation_id,
                document_id=passage.document_id,
                kind=IndexDocumentKind.derived_representation,
                text=passage.text,
                content_digest=passage.text_digest,
                source_leaf_ids=passage.source_leaf_ids,
                representation_id=passage.representation_id,
                heading_path=anchor.heading_path,
                source_order=passage.source_order,
            )
            for passage in passages
        ),
        configuration=RAGI_PARAGRAPH_BM25_CONFIGURATION,
    )
    ranked = index.search(
        f"{query}\n{target_description}",
        top_k=min(maximum_hits, len(passages)),
    )
    by_id = {passage.evidence_id: passage for passage in passages}
    ordered_ids = tuple(
        dict.fromkeys(
            (
                *(hit.index_document_id for hit in ranked),
                *(
                    passage.evidence_id
                    for passage in sorted(
                        passages,
                        key=lambda item: (item.source_order, item.evidence_id),
                    )
                ),
            )
        )
    )
    selected: list[str] = []
    characters = 0
    for evidence_id in ordered_ids:
        if len(selected) >= maximum_hits:
            break
        passage_characters = len(by_id[evidence_id].text)
        if characters + passage_characters > maximum_characters:
            continue
        selected.append(evidence_id)
        characters += passage_characters
    return tuple(selected)


def _reference_preparation_key(
    request_id: str,
    proposal: SemanticReferenceProposal,
    mention: ReferenceMentionSpan,
) -> str:
    return canonical_digest({
        "request_id": request_id,
        "proposal": proposal.model_dump(mode="json"),
        "mention": mention.model_dump(mode="json"),
    })


def _reference_target_candidates(
    *,
    mention: ReferenceMentionSpan,
    proposal: SemanticReferenceProposal,
    anchors: tuple[ReferenceTargetAnchor, ...],
    maximum_candidates: int,
    learned_dense_runtime: LearnedDenseRuntime | None = None,
) -> tuple[ReferenceTargetCandidate, ...]:
    eligible = tuple(
        anchor
        for anchor in anchors
        if anchor.generation_id == mention.generation_id
        and anchor.document_id == mention.document_id
        and (
            proposal.expected_target_kind is None
            or anchor.target_kind == proposal.expected_target_kind
        )
    )
    numbered_figure = requests_figure(mention, proposal)
    if numbered_figure:
        eligible = numbered_targets(eligible, mention, proposal)
    # A numbered table reference cannot be resolved to a different table number
    # by keyword or embedding similarity. Keep all same-number appendix targets.
    quoted_labels = table_reference_ids(mention.mention_text)
    numbered_table = bool(quoted_labels and proposal.expected_target_kind in {None, ReferenceTargetKind.table})
    if numbered_table:
        requested_labels = table_reference_ids(proposal.target_description)
        if requested_labels - quoted_labels:
            return ()
        target_labels = requested_labels or quoted_labels
        eligible = tuple(
            anchor for anchor in eligible
            if anchor.target_kind == ReferenceTargetKind.table
            and any(
                label["identifier"].casefold() in target_labels
                for alias in (anchor.canonical_label, *anchor.exact_aliases)
                if (label := leading_table_label(alias))
            )
        )
        # A multi-target mention cannot authenticate an individual target on its own.
        # Keep alternatives for the resolver, even if only one of them is indexed.
        exact_table = len(target_labels) == 1
    else:
        exact_table = False
    exact = tuple(
        anchor
        for anchor in eligible
        if exact_table or numbered_figure
        or proposal.target_description.casefold()
        in {alias.casefold() for alias in anchor.exact_aliases}
        or mention.mention_text.casefold() in {alias.casefold() for alias in anchor.exact_aliases}
    )
    ranked: tuple[tuple[ReferenceTargetAnchor, ReferenceCandidateMethod, float], ...]
    if exact:
        ranked = tuple(
            (anchor, ReferenceCandidateMethod.exact_alias, 1.0)
            for anchor in sorted(
                exact,
                key=lambda item: (item.source_order_start, item.anchor_id),
            )[:maximum_candidates]
        )
    elif eligible:
        documents = tuple(
            LocalIndexDocument(
                index_document_id=anchor.anchor_id,
                generation_id=anchor.generation_id,
                document_id=anchor.document_id,
                kind=IndexDocumentKind.derived_representation,
                text="\n".join((anchor.canonical_label, *anchor.heading_path)),
                content_digest=text_digest(
                    "\n".join((anchor.canonical_label, *anchor.heading_path))
                ),
                source_leaf_ids=anchor.source_leaf_ids,
                representation_id=anchor.target_representation_ids[0],
                heading_path=anchor.heading_path,
                source_order=anchor.source_order_start,
            )
            for anchor in eligible
        )
        lexical_hits = LocalIndexDocumentLexicalIndex(
            documents,
            configuration=RAGI_PARAGRAPH_BM25_CONFIGURATION,
        ).search(
            f"{proposal.target_description}\n{mention.mention_text}",
            top_k=min(maximum_candidates, len(documents)),
        )
        anchors_by_id = {anchor.anchor_id: anchor for anchor in eligible}
        lexical_rank = {
            hit.index_document_id: rank for rank, hit in enumerate(lexical_hits, start=1)
        }
        dense_rank: dict[str, int] = {}
        if learned_dense_runtime is not None:
            representation_to_anchor_ids: dict[str, list[str]] = {}
            for anchor in eligible:
                for representation_id in anchor.target_representation_ids:
                    representation_to_anchor_ids.setdefault(representation_id, []).append(
                        anchor.anchor_id
                    )
            dense_observation = learned_dense_runtime.index.search_many(
                queries=(
                    DenseQueryLane(
                        lane_id=f"reference-target:{mention.mention_id}",
                        query=(f"{proposal.target_description}\n{mention.mention_text}").strip(),
                    ),
                ),
                allowed_document_ids=frozenset({mention.document_id}),
                required_access_scope=learned_dense_runtime.required_access_scope,
                top_k=min(
                    len(learned_dense_runtime.index.row_map.rows),
                    max(64, maximum_candidates * 8),
                ),
                provider=learned_dense_runtime.provider,
                cancellation=learned_dense_runtime.cancellation,
            )[0]
            for hit in dense_observation.hits:
                for anchor_id in representation_to_anchor_ids.get(hit.representation_id, ()):
                    dense_rank.setdefault(anchor_id, hit.native_rank)
        combined_ids = set(lexical_rank) | set(dense_rank)
        reciprocal_rank = {
            anchor_id: sum(
                1.0 / (60.0 + rank)
                for rank in (
                    lexical_rank.get(anchor_id),
                    dense_rank.get(anchor_id),
                )
                if rank is not None
            )
            for anchor_id in combined_ids
        }
        combined_order = sorted(
            combined_ids,
            key=lambda anchor_id: (
                -reciprocal_rank[anchor_id],
                anchors_by_id[anchor_id].source_order_start,
                anchor_id,
            ),
        )
        protected_lexical_ids = tuple(lexical_rank)[: min(4, maximum_candidates)]
        selected_ids = list(combined_order[:maximum_candidates])
        for anchor_id in protected_lexical_ids:
            if anchor_id in selected_ids:
                continue
            if len(selected_ids) >= maximum_candidates:
                selected_ids.pop()
            selected_ids.append(anchor_id)
        selected_ids.sort(
            key=lambda anchor_id: (
                -reciprocal_rank[anchor_id],
                anchors_by_id[anchor_id].source_order_start,
                anchor_id,
            )
        )
        ranked = tuple(
            (
                anchors_by_id[anchor_id],
                (
                    ReferenceCandidateMethod.learned_dense
                    if dense_rank.get(anchor_id, 10**12) < lexical_rank.get(anchor_id, 10**12)
                    else ReferenceCandidateMethod.lexical
                ),
                reciprocal_rank[anchor_id],
            )
            for anchor_id in selected_ids
        )
    else:
        ranked = ()
    return tuple(
        ReferenceTargetCandidate(
            candidate_alias=f"target-{rank}",
            mention_id=mention.mention_id,
            anchor_id=anchor.anchor_id,
            document_id=anchor.document_id,
            target_kind=anchor.target_kind,
            label=anchor.canonical_label,
            method=method,
            native_rank=rank,
            native_score=score,
            direction=(
                ReferenceDirection.forward
                if anchor.source_order_start > mention.source_order
                else ReferenceDirection.backward
                if anchor.source_order_start < mention.source_order
                else ReferenceDirection.same_position
            ),
            source_order_start=anchor.source_order_start,
        )
        for rank, (anchor, method, score) in enumerate(ranked, start=1)
    )


def _follow_second_native_reference_hop(
    *,
    initial: ReferenceFollowResult,
    request_id: str,
    requirement_id: str,
    origin_evidence_id: str,
    allowed_access_scope: frozenset[str],
    policy: ReferenceTraversalPolicy,
    anchors: tuple[ReferenceTargetAnchor, ...],
    native_observations: tuple[DocumentInternalReferenceObservation, ...],
    follower: InMemoryReferenceFollower,
) -> ReferenceFollowResult:
    """Follow only parser-authenticated outgoing edges on the bounded second hop."""

    if policy.maximum_waves < 2 or not initial.traversal.steps:
        return initial
    anchors_by_id = {anchor.anchor_id: anchor for anchor in anchors}
    steps = list(initial.traversal.steps)
    passages = list(initial.selected_passages)
    attachments = [
        attachment.model_copy(update={"policy_digest": policy.digest})
        for attachment in initial.attachments
    ]
    limitations = list(initial.limitations)
    selected_targets = {step.target_anchor_id for step in steps}
    context_characters = initial.traversal.context_character_count

    for first_step in tuple(initial.traversal.steps):
        if len(selected_targets) >= policy.maximum_targets:
            break
        parent = anchors_by_id[first_step.target_anchor_id]
        candidates = tuple(
            sorted(
                (
                    observation
                    for observation in native_observations
                    if observation.document_id == parent.document_id
                    and observation.mention.source_element_id in parent.target_element_ids
                ),
                key=lambda item: (
                    item.mention.source_order,
                    item.observation_id,
                ),
            )
        )
        for observation in candidates:
            if len(selected_targets) >= policy.maximum_targets:
                limitations.append(
                    ReferenceLimitation(
                        mention_id=observation.mention.mention_id,
                        reason=ReferenceUnresolvedReason.target_limit,
                        public_message=(
                            "A further authenticated reference was omitted by the target limit."
                        ),
                        candidate_count=1,
                    )
                )
                break
            if observation.selected_anchor_id in selected_targets:
                limitations.append(
                    ReferenceLimitation(
                        mention_id=observation.mention.mention_id,
                        reason=ReferenceUnresolvedReason.cycle,
                        public_message=(
                            "A further authenticated reference was not followed because it "
                            "would repeat an earlier target."
                        ),
                        candidate_count=1,
                    )
                )
                continue
            remaining_characters = policy.maximum_context_characters - context_characters
            if remaining_characters < 1:
                limitations.append(
                    ReferenceLimitation(
                        mention_id=observation.mention.mention_id,
                        reason=ReferenceUnresolvedReason.context_limit,
                        public_message=(
                            "A further authenticated reference was omitted by the context limit."
                        ),
                        candidate_count=1,
                    )
                )
                break
            next_result = follower.follow(
                request_id=request_id,
                requirement_id=requirement_id,
                origin_evidence_id=origin_evidence_id,
                origin_anchor_id=parent.anchor_id,
                source_text=observation.mention.mention_text,
                mentions=(observation.mention,),
                allowed_access_scope=allowed_access_scope,
                policy=policy.model_copy(
                    update={
                        "maximum_mentions": 1,
                        "maximum_targets": 1,
                        "maximum_context_characters": remaining_characters,
                    }
                ),
                wave=2,
            )
            steps.extend(next_result.traversal.steps)
            passages.extend(next_result.selected_passages)
            attachments.extend(
                attachment.model_copy(update={"policy_digest": policy.digest})
                for attachment in next_result.attachments
            )
            limitations.extend(next_result.limitations)
            selected_targets.update(step.target_anchor_id for step in next_result.traversal.steps)
            context_characters += next_result.traversal.context_character_count

    if len(steps) == len(initial.traversal.steps) and limitations == list(initial.limitations):
        return initial
    merged_steps = tuple(steps)
    traversal = ReferenceTraversalRecord(
        record_id="reference-traversal:"
        + canonical_digest(
            {
                "request_id": request_id,
                "policy_digest": policy.digest,
                "step_ids": [step.step_id for step in merged_steps],
            }
        ).removeprefix("sha256:"),
        request_id=request_id,
        generation_id=initial.traversal.generation_id,
        policy=policy,
        policy_digest=policy.digest,
        steps=merged_steps,
        context_character_count=context_characters,
    )
    return ReferenceFollowResult(
        traversal=traversal,
        selected_passages=tuple({passage.evidence_id: passage for passage in passages}.values()),
        attachments=tuple(
            {attachment.attachment_id: attachment for attachment in attachments}.values()
        ),
        limitations=tuple(limitations),
    )


def _paragraph_query_lanes(query: str) -> tuple[str, ...]:
    """Retain the full question and add exact clause lanes for compound questions."""

    material = " ".join(query.split()).strip()
    if not material:
        return (query,)
    comparison = _DIFFERS_FROM_QUESTION.match(material)
    if comparison is not None:
        left = comparison.group(1).strip()
        right = comparison.group(2).strip()
        anaphoric = re.match(r"^(?:that|those)\s+of\s+(.+)$", right, re.IGNORECASE)
        left_head = re.match(r"^(.+?)\s+of\s+.+$", left, re.IGNORECASE)
        if anaphoric is not None and left_head is not None:
            right = f"{left_head.group(1)} of {anaphoric.group(1)}"
        return tuple(dict.fromkeys((material, left, right)))
    clauses = tuple(
        clause.strip(" ,;") for clause in _FOLLOW_ON_QUESTION.split(material) if clause.strip(" ,;")
    )
    if len(clauses) < 2:
        return (material,)
    return tuple(dict.fromkeys((material, *clauses)))


def _union_paragraph_query_hits(
    lane_hits: tuple[tuple[LocalIndexDocumentSearchHit, ...], ...],
) -> tuple[LocalIndexDocumentSearchHit, ...]:
    """Keep every bounded lane candidate once, preserving its best lane rank."""

    selected: dict[str, LocalIndexDocumentSearchHit] = {}
    for hits in lane_hits:
        for hit in hits:
            prior = selected.get(hit.index_document_id)
            if prior is None or hit.rank < prior.rank:
                selected[hit.index_document_id] = hit
    return tuple(
        sorted(
            selected.values(),
            key=lambda hit: (hit.rank, -hit.score, hit.index_document_id),
        )
    )


_DIRECT_ANSWER_QUESTION = re.compile(
    r"^\s*(?:what|who)\s+(?:is|are|was|were)\b|"
    r"^\s*what\s+(?:qualities|properties|criteria|features|characteristics)\b",
    flags=re.IGNORECASE,
)
_DEFINITION_SUBJECT = re.compile(
    r"^\s*(?:what|who)\s+(?:is|are|was|were)\s+(.+?)"
    r"(?=[,;?]|\s+and\s+(?:what|who|how|why|where|when|which)\b|$)",
    flags=re.IGNORECASE,
)
_DIRECT_ANSWER_CUE = re.compile(
    r"\b(?:is|are|was|were|means|include|includes|consists?\s+of|"
    r"defined\s+as|refers?\s+to|characteri[sz]ed\s+by)\b",
    flags=re.IGNORECASE,
)
_DIRECT_ANSWER_RERANK_DEPTH = 50
_QUESTION_FUNCTION_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "how",
        "in",
        "is",
        "of",
        "or",
        "the",
        "to",
        "was",
        "were",
        "what",
        "who",
    }
)


def _prioritize_direct_answer_paragraph_hits(
    query: str,
    hits: tuple[LocalIndexDocumentSearchHit, ...],
    *,
    documents: Mapping[str, LocalIndexDocument],
    representations: Mapping[str, RepresentationArtifact],
    verified_continuation: Callable[[RepresentationArtifact], bool] | None = None,
) -> tuple[LocalIndexDocumentSearchHit, ...]:
    """Promote concise answer openings for explicit definition and list questions."""

    if not _DIRECT_ANSWER_QUESTION.search(query):
        return hits
    query_terms = _direct_answer_query_terms(query)

    def priority(hit: LocalIndexDocumentSearchHit) -> tuple[int, int]:
        document = documents[hit.index_document_id]
        representation = representations[document.representation_id or ""]
        material = " ".join((representation.retrieval_text or "").split())
        if not _is_substantive_paragraph_retrieval_text(
            material,
            section_path=representation.section_path,
            verify_lowercase=partial(verified_continuation, representation) if verified_continuation else None,
        ):
            return (2, hit.rank)
        direct = hit.rank <= _DIRECT_ANSWER_RERANK_DEPTH and _has_direct_answer_opening(
            material,
            query_terms=query_terms,
        )
        return (0 if direct else 1, hit.rank)

    return tuple(sorted(hits, key=priority))


def _direct_answer_query_terms(query: str) -> set[str]:
    """Prefer the explicit definition subject over generic follow-on wording."""

    subject = _DEFINITION_SUBJECT.search(query)
    material = subject.group(1) if subject is not None else query
    return {
        token.casefold()
        for token in re.findall(r"[\w'-]+", material, flags=re.UNICODE)
        if len(token) > 2 and token.casefold() not in _QUESTION_FUNCTION_WORDS
    }


def _has_direct_answer_opening(text: str, *, query_terms: set[str]) -> bool:
    opening_sentences = re.split(r"(?<=[.!?])\s+", text[:800])[:3]
    for sentence in opening_sentences:
        for cue in _DIRECT_ANSWER_CUE.finditer(sentence):
            subject_terms = {
                token.casefold()
                for token in re.findall(
                    r"[\w'-]+",
                    sentence[: cue.start()],
                    flags=re.UNICODE,
                )
            }
            if query_terms & subject_terms:
                return True
    return False


def _is_direct_structured_evidence_leaf(leaf: IndexedLeaf) -> bool:
    if leaf.modality not in _DIRECT_STRUCTURED_EVIDENCE_MODALITIES:
        return False
    material = " ".join(leaf.text.split()).strip()
    if leaf.modality in {"heading", "list_item", "reference"}:
        return bool(material)
    if leaf.modality == "table_cell":
        return leaf.leaf_id.startswith("leaf:table-cell:")
    words = re.findall(r"\b[^\W\d_][\w\u2019'-]*", material, flags=re.UNICODE)
    prose_word_count = sum(len(word) > 1 for word in words)
    mathematical_signal = bool(
        re.search(
            r"[=+*/^∆∑∫→≤≥<>±×÷]",  # noqa: RUF001 - intended mathematical glyphs
            material,
        )
    )
    return mathematical_signal and prose_word_count <= 6


def _is_substantive_paragraph_retrieval_text(
    text: str,
    *,
    section_path: tuple[str, ...] = (),
    verify_lowercase: Callable[[], bool] | None = None,
) -> bool:
    """Identify prose that can safely carry an answer without corpus-specific rules."""

    material = " ".join(text.split()).strip()
    if not material:
        return False
    normalized = _normalized_section_label(material)
    normalized_sections = {_normalized_section_label(section) for section in section_path}
    if normalized in normalized_sections:
        return False
    if normalized_sections & _STRUCTURAL_SECTION_NAMES:
        return False
    if re.search(r"(?:\.\s*){4,}\d*$", material):
        return False
    words = re.findall(r"\b[^\W\d_][\w\u2019'-]*", material, flags=re.UNICODE)
    if (
        len(words) <= 12
        and material.rstrip("\"'\u201d\u2019)]}").endswith(("?", "!"))
        and sum(word[:1].isupper() for word in words) >= max(2, len(words) - 1)
    ):
        return False
    has_sentence = bool(re.search(r"[.!?](?:[\"'\u201d\u2019)\]}]|\s|$)", material))
    return has_sentence and (not material[:1].islower() or bool(verify_lowercase and verify_lowercase()))


def _normalized_section_label(text: str) -> str:
    material = " ".join(text.split()).casefold().strip(" .:;-_")
    return re.sub(r"^\d+(?:\.\d+)*\.?\s+", "", material).strip(" .:;-_")


def reconstruct_retrieval_evidence(
    leaves: tuple[IndexedLeaf, ...],
) -> tuple[IndexedLeaf, ...]:
    """Join visual PDF lines into bounded, provenance-preserving text units."""

    reconstructed: list[IndexedLeaf] = []
    pending: list[IndexedLeaf] = []

    def flush() -> None:
        if not pending:
            return
        reconstructed.append(_merge_visual_lines(tuple(pending)))
        pending.clear()

    for leaf in leaves:
        if leaf.modality not in _RECONSTRUCTABLE_TEXT_MODALITIES:
            flush()
            reconstructed.append(leaf)
            continue
        if pending and not _same_visual_text_run(pending[-1], leaf):
            flush()
        pending.append(leaf)
        combined = _joined_visual_line_text(tuple(pending))
        if (
            _ends_complete_sentence(combined)
            or len(combined) >= _MAX_RECONSTRUCTED_EVIDENCE_CHARS
            or len(pending) >= _MAX_RECONSTRUCTED_LINE_COUNT
        ):
            flush()
    flush()
    return tuple(reconstructed)


def _same_visual_text_run(left: IndexedLeaf, right: IndexedLeaf) -> bool:
    return (
        left.document_id == right.document_id
        and left.generation_id == right.generation_id
        and left.page_index == right.page_index
        and left.modality == right.modality
        and left.heading_path == right.heading_path
        and left.routing_context == right.routing_context
        and right.source_order > left.source_order
    )


def _ends_complete_sentence(text: str) -> bool:
    return text.rstrip("\"'\u201d\u2019)]}").endswith((".", "?", "!"))


def _joined_visual_line_text(leaves: tuple[IndexedLeaf, ...]) -> str:
    text = leaves[0].text.strip()
    for leaf in leaves[1:]:
        continuation = leaf.text.strip()
        if _should_remove_line_break_hyphen(text, continuation):
            text = text[:-1] + continuation
        elif text.endswith("-") and continuation[:1].islower():
            text = text + continuation
        else:
            text = f"{text} {continuation}"
    return text


def _should_remove_line_break_hyphen(left: str, right: str) -> bool:
    return should_remove_visual_line_hyphen(left, right)


def _merge_visual_lines(leaves: tuple[IndexedLeaf, ...]) -> IndexedLeaf:
    if len(leaves) == 1:
        return leaves[0]
    text = _joined_visual_line_text(leaves)
    identity = canonical_digest(
        {
            "version": RETRIEVAL_EVIDENCE_RECONSTRUCTION_VERSION,
            "generation_id": leaves[0].generation_id,
            "source_leaf_ids": [leaf.leaf_id for leaf in leaves],
            "text": text,
        }
    ).removeprefix("sha256:")[:32]
    return IndexedLeaf(
        leaf_id=f"leaf:retrieval-unit:{identity}",
        generation_id=leaves[0].generation_id,
        document_id=leaves[0].document_id,
        text=text,
        content_digest=text_digest(text),
        heading_path=leaves[0].heading_path,
        routing_context=leaves[0].routing_context,
        page_index=leaves[0].page_index,
        element_ids=tuple(
            dict.fromkeys(element_id for leaf in leaves for element_id in leaf.element_ids)
        ),
        region_ids=tuple(
            dict.fromkeys(region_id for leaf in leaves for region_id in leaf.region_ids)
        ),
        source_order=leaves[0].source_order,
        modality="paragraph",
    )


def _fused_leaf_ids(
    lexical_hits: tuple[LocalSearchHit, ...],
    dense_hits: tuple[LocalSearchHit, ...],
    *,
    top_k: int,
) -> tuple[str, ...]:
    # BM25 is the evidence-backed floor. The local feature-hash lane is not a
    # trained semantic retriever, so it may fill otherwise unused slots but may
    # not reorder or displace lexical evidence. A future promoted semantic lane
    # can replace this policy only after paired retrieval evidence.
    lexical_order = [
        hit.leaf_id for hit in sorted(lexical_hits, key=lambda hit: (hit.rank, hit.leaf_id))
    ]
    seen = set(lexical_order)
    dense_only = [
        hit.leaf_id
        for hit in sorted(dense_hits, key=lambda hit: (hit.rank, hit.leaf_id))
        if hit.leaf_id not in seen
    ]
    return tuple((*lexical_order, *dense_only)[:top_k])


def _source_quota_leaf_ids(
    *,
    query: str,
    lexical_hits: tuple[LocalSearchHit, ...],
    documents: dict[str, StoredDocument],
    leaves: dict[str, IndexedLeaf],
    top_k: int,
    protected_count: int,
) -> tuple[str, ...]:
    lexical_ids = tuple(hit.leaf_id for hit in lexical_hits)
    if len(lexical_ids) <= top_k:
        return lexical_ids
    metadata = {
        leaf_id: (
            Path(documents[leaves[leaf_id].document_id].original_name).stem,
            "",
        )
        for leaf_id in lexical_ids
    }
    return select_conservative_named_source_quotas(
        query,
        lexical_ids,
        source_metadata=metadata,
        top_k=top_k,
        protected_count=min(protected_count, top_k),
    )


def _recovery_candidate(hit: LocalSearchHit, leaf: IndexedLeaf) -> RetrievalPoolCandidate:
    return RetrievalPoolCandidate(
        candidate_id=f"retrieval-candidate:{leaf.leaf_id}",
        leaf_id=leaf.leaf_id,
        document_id=leaf.document_id,
        canonical_source_id=leaf.leaf_id,
        content_digest=leaf.content_digest,
        lexical_rank=hit.rank,
        lane_ranks={"original_query": hit.rank},
    )


def _validate_recovery_selection(
    recovery: EvidenceRecoverySelection,
    *,
    expected_profile: RetrievalProfileKind,
    candidates: tuple[RetrievalPoolCandidate, ...],
    final_evidence_depth: int,
    protected_lexical_count: int,
) -> None:
    """Reject a planner artifact that does not describe the live retrieval pool."""

    if not isinstance(recovery, EvidenceRecoverySelection):
        raise ValueError("evidence planner returned an invalid recovery artifact")
    live_digest = candidate_pool_digest(candidates)
    if recovery.candidate_pool_digest != live_digest:
        raise ValueError("evidence recovery candidate pool digest differs from the live pool")
    if recovery.profile != expected_profile:
        raise ValueError("evidence recovery uses the wrong retrieval profile")
    if (
        recovery.final_evidence_depth != final_evidence_depth
        or len(recovery.final_candidate_ids) != final_evidence_depth
    ):
        raise ValueError("evidence recovery changed the fixed effective evidence depth")

    live_ids = tuple(candidate.candidate_id for candidate in candidates)
    referenced_ids = set(
        (
            *recovery.final_candidate_ids,
            *recovery.protected_candidate_ids,
            *recovery.direct_candidate_ids,
        )
    )
    if not referenced_ids <= set(live_ids):
        raise ValueError("evidence recovery references a candidate outside the live candidate pool")

    expected_protected = live_ids[:protected_lexical_count]
    if recovery.protected_candidate_ids != expected_protected:
        raise ValueError("evidence recovery changed the protected original-query candidates")
    if recovery.final_candidate_ids[:protected_lexical_count] != expected_protected:
        raise ValueError("evidence recovery changed the protected original-query prefix")


def _policy(source: SourceLeafRef, document: StoredDocument) -> SourcePolicyRecord:
    return SourcePolicyRecord(
        evidence_id=source.evidence_id,
        generation_id=source.generation_id,
        document_id=source.document_id,
        content_digest=source.content_digest,
        source_authority=document.source_authority,
        authority_basis=document.authority_basis,
        published_at=document.published_at,
        publication_time_basis=document.publication_time_basis,
        effective_from=document.effective_from,
        effective_until=document.effective_until,
        effective_time_basis=document.effective_time_basis,
        source_series_id=document.source_series_id,
        replaces_document_id=document.replaces_document_id,
        lineage_basis=document.lineage_basis,
    )


__all__ = [
    "LEGACY_HYBRID_CONTROL_PROFILE",
    "LOCAL_PARAGRAPH_RETRIEVAL_CAPABILITY",
    "LOCAL_RETRIEVAL_STUDY_BM25_PROFILE",
    "LOCAL_RETRIEVAL_STUDY_DENSE_PROFILE",
    "RAGI_ADAPTIVE_CONTEXT_PROFILE",
    "RAGI_BM25_PROFILE",
    "RAGI_DECOMPOSED_JOINT_EVIDENCE_PROFILE",
    "RAGI_DECOMPOSED_TABLE_ROUTING_PROFILE",
    "RAGI_DENSE_DIAGNOSTIC_PROFILE",
    "RAGI_DOCUMENT_ROUTING_PHASE1_PROFILE",
    "RAGI_HYBRID_PROTECTED_RRF_PROFILE",
    "RAGI_HYBRID_QWEN3_4B_CAPTION_DISCOVERY_PILOT_PROFILE",
    "RAGI_HYBRID_QWEN3_4B_CLEAN_DENSE_FLOOR_PROFILE",
    "RAGI_HYBRID_QWEN3_4B_CLEAN_RERANKER_PARAGRAPH_V4_PROFILE",
    "RAGI_HYBRID_QWEN3_4B_CLEAN_RERANKER_PROFILE",
    "RAGI_HYBRID_QWEN3_4B_PROFILE",
    "RAGI_HYBRID_QWEN3_4B_RANKED_PROFILE",
    "RAGI_HYBRID_QWEN3_4B_RERANKER_PROFILE",
    "RAGI_HYBRID_QWEN3_RERANKER_4B_PROFILE",
    "RAGI_JOINT_EVIDENCE_PROFILE",
    "RAGI_PARAGRAPH_CHILD_PARENT_PROFILE",
    "RAGI_PARAGRAPH_CHILD_PROFILE",
    "RAGI_PARAGRAPH_PARENT_PROFILE",
    "RAGI_PARAGRAPH_REQUIREMENT_WAVE_PROFILE",
    "RAGI_PARAGRAPH_STRUCTURAL_RECOVERY_PROFILE",
    "RAGI_SOURCE_QUOTA_PROFILE",
    "RAGI_TABLE_ROUTING_PROFILE",
    "REFERENCE_BM25_PROFILE",
    "CaptionDiscoveryMention",
    "CaptionDiscoveryOrigin",
    "CaptionDiscoveryRejectionReason",
    "CaptionDiscoveryResolution",
    "JointEvidencePlanner",
    "LearnedDenseRuntime",
    "LearnedRerankerRuntime",
    "LibraryRetrievalProfile",
    "LocalLibraryProvider",
    "PlannedJointEvidencePlanner",
    "RetrievalQueryPlanner",
    "RetrievalSchedulingCapability",
    "RetrievalSchedulingMode",
    "RetrievalTaskObservation",
    "caption_discovery_enabled_for_profile",
    "historical_library_retrieval_profile_by_identity",
    "library_retrieval_profile_by_id",
    "named_library_retrieval_profiles",
    "paragraph_evidence_leaves",
    "persistent_lexical_profile_digest",
    "persistent_lexical_status",
    "prepare_persistent_lexical_index",
    "reconstruct_retrieval_evidence",
]
