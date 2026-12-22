"""Map contained Marker output into RAGI's canonical reconstruction records."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from super_rag.corpus.canonical import (
    CANONICAL_JSON_VERSION,
    HashDomain,
    canonical_json_bytes,
    hash_content,
    projection_text_bytes,
)
from super_rag.ingestion.contracts import (
    AffineTransform,
    BoundingBox,
    CoordinateUnit,
    CoverageStatus,
    DocumentElement,
    DocumentIR,
    DocumentPage,
    DocumentReconstructionRecord,
    ElementType,
    ExtractionAssurance,
    FormulaRecord,
    GeometryStatus,
    ObservationType,
    PageClassification,
    PageGeometry,
    PageSignals,
    ParseObservation,
    ParseRoute,
    ReadingOrderEdge,
    ReconstructionQualityMetrics,
    ReconstructionQualityStatus,
    ReconstructionSecurityStatus,
    RouteDecision,
    RouteStatus,
)
from super_rag.ingestion.heading_scope import apply_heading_scope
from super_rag.ingestion.isolation import ReconstructionWorkerCancelledError
from super_rag.ingestion.marker_artifacts import (
    MAX_MARKER_NATIVE_JSON_BYTES,
    UNLOCATED_PROVIDER_CLAIM_SCOPE,
    UNLOCATED_PROVIDER_GEOMETRY_REASON,
    UNLOCATED_PROVIDER_PAGE_WARNING,
    UNLOCATED_PROVIDER_POLICY,
    UNLOCATED_PROVIDER_WARNING,
    marker_native_artifact,
)
from super_rag.ingestion.marker_native import (
    MARKER_NATIVE_PARSER_VERSION,
    MarkerEmptyBlock,
    MarkerFigureBlock,
    MarkerNativeDocument,
    MarkerPage,
    MarkerTextBlock,
    parse_marker_native_json,
)
from super_rag.ingestion.marker_page_driver import has_readable_text
from super_rag.ingestion.marker_provider_payload import MarkerMetadataContext, ProviderRecordContext
from super_rag.ingestion.marker_runtime import (
    ContainedMarkerResult,
    MarkerRuntimeConfig,
    MarkerRuntimeError,
    run_marker_contained,
)
from super_rag.ingestion.marker_tables import parse_marker_table_html
from super_rag.ingestion.marker_unlocated_provider import (
    build_unlocated_provider_proof,
    derive_unlocated_provider_candidates,
    proof_identity,
    serialize_unlocated_provider_proof,
)
from super_rag.ingestion.marker_visual_review import (
    BACK_COVER_DOCUMENT_WARNING,
    BACK_COVER_IMAGE_WARNING,
    MarkerVisualPageReview,
    ReviewedMarkerBackCoverPage,
    ReviewedMarkerImageLabelPage,
    ReviewedMarkerPhotographicScenePage,
    ReviewedMarkerSourceRenderPhotographPage,
    serialize_visual_page_reviews,
    validate_visual_page_reviews,
)
from super_rag.ingestion.preparation import PdfPreparationPolicy
from super_rag.ingestion.progress import (
    DocumentPreparationStage,
    DocumentPreparationUnit,
    DocumentPreparationUpdate,
)
from super_rag.ingestion.projection import (
    MarkdownProjectionRecord,
    project_document_ir,
    validate_projection_round_trip,
)
from super_rag.ingestion.serialization import (
    RECONSTRUCTION_JSON_VERSION,
    reconstruction_json_bytes,
)
from super_rag.library.figure_assets import (
    MarkerFigureManifest,
    MarkerFigureManifestEntry,
)

if TYPE_CHECKING:
    from super_rag.ingestion.marker_services import MarkerServiceBatch
    from super_rag.library.workflow import ReconstructedDocument

_HEX_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SENSITIVE_PATTERN = re.compile(
    r"(?:\b\d+(?:\.\d+)?\b|\b(?:not|never|must|should|recommend(?:ed|ation)?)\b|"
    r"\b(?:mg|kg|ml|mmol|units?|percent|%)\b|[=±√∑])",
    flags=re.IGNORECASE,
)
_MARKER_COMPONENT_ID = "marker-pdf-2.0.0"
_CONFIDENCE_CONVENTION = (
    "Marker supplies no per-block confidence. The 1.0 minimum-confidence value follows "
    "the native-text not-applicable convention; it is not a model certainty estimate."
)
_TABLE_BOUNDARY_WARNING = (
    "Marker table rows and cell separators are retained as safe HTML-derived text; "
    "semantic correctness of the extracted row and column values is not independently verified."
)


@dataclass(frozen=True, slots=True)
class MarkerReconstructedDocument:
    """The publisher inputs produced by Marker-to-DocumentIR reconstruction."""

    document_ir: DocumentIR
    projection: MarkdownProjectionRecord
    reconstruction: DocumentReconstructionRecord
    artifact_payloads: dict[str, bytes]


class MarkerPdfReconstructor:
    """Run the admitted contained Marker runtime and adapt its native JSON."""

    def __init__(self, *, config: MarkerRuntimeConfig) -> None:
        self.config = config

    def reconstruct(
        self,
        source: Path,
        *,
        run_id: str,
        document_id: str,
        document_version: str,
        progress: Callable[..., None] | None = None,
    ) -> MarkerReconstructedDocument:
        config = replace(self.config, progress=progress)
        if progress is not None:
            progress(
                DocumentPreparationUpdate(
                    run_id=run_id,
                    stage=DocumentPreparationStage.extracting_document,
                    completed_units=0,
                    unit=DocumentPreparationUnit.steps,
                )
            )
        result = run_marker_contained(
            source,
            config=config,
            run_id=run_id,
            document_id=document_id,
            document_version=document_version,
        )
        if config.cancel_requested is not None and config.cancel_requested():
            raise ReconstructionWorkerCancelledError("Marker preparation cancelled")
        if progress is not None:
            progress(
                DocumentPreparationUpdate(
                    run_id=run_id,
                    stage=DocumentPreparationStage.validating_document,
                    completed_units=0,
                    unit=DocumentPreparationUnit.steps,
                )
            )
        return adapt_marker_result(
            result,
            source_path=source,
            document_id=document_id,
            document_version=document_version,
            run_id=run_id,
        )


class LocalOcrMarkerReconstructor:
    """Use an explicit batch lease, owning service lifetime only when no batch is supplied."""

    def __init__(
        self,
        *,
        policy: PdfPreparationPolicy,
        scratch_root: Path,
        service_batch: MarkerServiceBatch | None = None,
        pdf_tool_library_root: Path | None = None,
        cancel_requested: Callable[[], bool] | None = None,
    ):
        self.policy = policy
        self.scratch_root = scratch_root
        self.pdf_tool_library_root = pdf_tool_library_root
        self.service_batch = service_batch
        self.cancel_requested = cancel_requested

    def reconstruct(
        self,
        source: Path,
        *,
        run_id: str,
        document_id: str,
        document_version: str,
        progress: Callable[..., None] | None = None,
    ) -> ReconstructedDocument:
        from super_rag.ingestion.marker_services import MarkerServiceBatch

        if self.cancel_requested is not None and self.cancel_requested():
            raise ReconstructionWorkerCancelledError("Marker preparation cancelled")
        if progress is not None:
            progress(
                DocumentPreparationUpdate(
                    run_id=run_id,
                    stage=DocumentPreparationStage.starting_marker,
                    completed_units=0,
                    unit=DocumentPreparationUnit.steps,
                )
            )
        assert self.policy.marker_policy_path is not None
        batch_context = (
            nullcontext(self.service_batch)
            if self.service_batch is not None
            else MarkerServiceBatch(
                Path(self.policy.marker_policy_path),
                scratch_root=self.scratch_root,
                expected_policy_sha256=self.policy.marker_policy_sha256,
                cancel_requested=self.cancel_requested,
            )
        )
        with batch_context as batch:
            with batch.lease() as config:
                if self.cancel_requested is not None and self.cancel_requested():
                    raise ReconstructionWorkerCancelledError("Marker preparation cancelled")
                if (
                    config.local_ocr is None
                    or config.local_ocr.policy_sha256 != self.policy.marker_policy_sha256
                ):
                    raise MarkerRuntimeError("Marker batch policy differs from frozen preparation")
                effective = replace(
                    config,
                    limits=self.policy.limits,
                    allow_inert_link_annotations=self.policy.allow_http_link_annotations,
                    component_registry_profile=self.policy.registry_profile,
                    pdf_tool_library_root=self.pdf_tool_library_root,
                    cancel_requested=self.cancel_requested,
                )
                converted = MarkerPdfReconstructor(config=effective).reconstruct(
                    source,
                    run_id=run_id,
                    document_id=document_id,
                    document_version=document_version,
                    progress=progress,
                )

        from super_rag.library.workflow import ReconstructedDocument

        return ReconstructedDocument(
            document_ir=converted.document_ir,
            projection=converted.projection,
            reconstruction=converted.reconstruction,
            artifact_payloads=converted.artifact_payloads,
        )


def adapt_marker_result(
    result: ContainedMarkerResult,
    *,
    source_path: Path,
    document_id: str,
    document_version: str,
    run_id: str,
    visual_page_reviews: tuple[MarkerVisualPageReview, ...] = (),
) -> MarkerReconstructedDocument:
    """Create publisher records from one source-bound contained Marker result."""

    preflight = result.preflight
    if preflight.status.value != "passed":
        raise ValueError("Marker adaptation requires a passed PDF preflight")
    if preflight.run_id != run_id:
        raise ValueError("Marker result belongs to another run")
    source_digest = _validated_source_digest(result.source_sha256)
    source_payload = _read_source_payload(
        source_path,
        maximum_bytes=preflight.limits.max_file_bytes,
    )
    if hashlib.sha256(source_payload).hexdigest() != source_digest:
        raise ValueError("Marker output source hash differs from PDF preflight")
    recomputed_preflight_hash = hash_content(
        source_payload,
        domain=HashDomain.raw_bytes,
        canonicalization_version=preflight.raw_file_hash.canonicalization_version,
    )
    if (
        recomputed_preflight_hash != preflight.raw_file_hash
        or result.source_preflight_hash != preflight.raw_file_hash
    ):
        raise ValueError("Marker output source hash differs from PDF preflight")
    if not _HEX_SHA256.fullmatch(result.executable_sha256):
        raise ValueError("Marker executable hash must be a lowercase SHA-256 digest")

    if len(result.native_json) > MAX_MARKER_NATIVE_JSON_BYTES:
        raise ValueError("Marker native JSON exceeds its byte bound")
    native = parse_marker_native_json(result.native_json)
    captionless_table_ids = {
        group.table_block_id for page in native.pages for group in page.table_groups
        if group.caption_block_id is None
    }
    structured_tables = {}
    table_texts = {}
    if result.table_recognition == "local_ocr":
        pending = [json.loads(result.native_json)]
        while pending:
            node = pending.pop()
            pending.extend(node.get("children") or [])
            if node.get("block_type") == "Table" and node["id"] not in captionless_table_ids:
                block_id = node["id"]
                page_index = int(block_id.split("/")[2])
                element_id = _element_id(page_index, block_id)
                try:
                    structure, table_text = parse_marker_table_html(
                        node["html"], element_id=element_id, page_index=page_index
                    )
                    if _table_text_has_consistent_boundaries(table_text):
                        structured_tables[block_id] = structure
                        table_texts[block_id] = table_text
                except ValueError:
                    pass  # Retain malformed/unsupported native content for explicit review.

    provider_text = _provider_page_text(result, native)
    page_observations = _source_page_observations(result, native)
    validated_visual_reviews = validate_visual_page_reviews(
        visual_page_reviews,
        source_sha256=source_digest,
        original_native_sha256=hashlib.sha256(result.native_json).hexdigest(),
        native_document=json.loads(result.native_json),
        marker_meta_json=result.marker_meta_json,
        metadata_context=result.metadata_context,
        driver_sha256=result.driver_sha256,
        max_rendered_pixels_per_page=preflight.limits.max_rendered_pixels_per_page,
    )
    visual_review_payload = (
        serialize_visual_page_reviews(validated_visual_reviews)
        if validated_visual_reviews
        else None
    )
    reviewed_visual_pages = {review.page_index for review in validated_visual_reviews}
    reviewed_label_pages = {
        review.page_index for review in validated_visual_reviews
        if isinstance(review, ReviewedMarkerImageLabelPage)
    }
    reviewed_scene_pages = {
        review.page_index for review in validated_visual_reviews
        if isinstance(review, ReviewedMarkerPhotographicScenePage)
    }
    reviewed_source_render_pages = {
        review.page_index for review in validated_visual_reviews
        if isinstance(review, ReviewedMarkerSourceRenderPhotographPage)
    }
    reviewed_back_cover_pages = {
        review.page_index for review in validated_visual_reviews
        if isinstance(review, ReviewedMarkerBackCoverPage)
    }
    restricted_visual_pages = (
        reviewed_label_pages | reviewed_scene_pages | reviewed_source_render_pages
        | reviewed_back_cover_pages
    )

    confirmed_blank_pages = {
        item["page_index"] for item in page_observations if item["recovery"] == "source_blank"
    }
    metadata = result.metadata_context.metadata
    rejected = metadata.get("ragi_rejected_provider_text", [])
    if not isinstance(rejected, list):
        raise ValueError("invalid rejected provider candidate collection")
    candidate_pages = []
    for candidate in rejected:
        index = candidate.get("page_index") if isinstance(candidate, dict) else None
        if type(index) is not int or not 0 <= index < len(native.pages) or index in candidate_pages:
            raise ValueError("invalid or duplicate rejected provider page")
        candidate_pages.append(index)
    unlocated_pages = {
        index
        for index in candidate_pages
        if any(
            item["page_index"] == index and item["recovery"] == "unresolved"
            for item in page_observations
        )
        and index not in provider_text
        and not has_readable_text(json.loads(result.native_json)["children"][index])
    }
    if unlocated_pages & reviewed_visual_pages:
        raise ValueError("visual and unlocated provider page dispositions overlap")
    unlocated_proof, unlocated_payload, unlocated_candidates = None, None, {}
    if unlocated_pages:
        if not result.driver_sha256 or run_id != preflight.run_id:
            raise ValueError("unlocated provider text requires its contained driver and run")
        context: dict[str, Any] = dict(
            source_sha256=source_digest,
            original_native_sha256=hashlib.sha256(result.native_json).hexdigest(),
            marker_meta_json=result.marker_meta_json,
        metadata_context=result.metadata_context,
            driver_sha256=result.driver_sha256,
            run_id=run_id,
            document_id=document_id,
            document_version=document_version,
            source_page_bboxes={
                page.page_index: [
                    page.source_page_bbox.x0,
                    page.source_page_bbox.y0,
                    page.source_page_bbox.x1,
                    page.source_page_bbox.y1,
                ]
                for page in native.pages
            },
            page_indexes=sorted(unlocated_pages),
        )
        unlocated_proof = build_unlocated_provider_proof(**context)
        unlocated_payload = serialize_unlocated_provider_proof(unlocated_proof)
        unlocated_candidates = {
            item.page_index: item
            for item in derive_unlocated_provider_candidates(
                marker_meta_json=result.marker_meta_json,
        metadata_context=result.metadata_context,
                source_sha256=source_digest,
                driver_sha256=result.driver_sha256,
                source_page_bboxes=context["source_page_bboxes"],
                page_indexes=sorted(unlocated_pages),
            )
        }
    unlocated_bindings = (
        {page.page_index: page for page in unlocated_proof.pages} if unlocated_proof else {}
    )
    unresolved_pages = tuple(
        page.page_index
        for page in native.pages
        if page.page_index not in confirmed_blank_pages
        and page.page_index not in reviewed_visual_pages
        and page.page_index not in provider_text
        and page.page_index not in unlocated_pages
        and not any(
            isinstance(block, MarkerTextBlock) and block.text.strip() for block in page.blocks
        )
    )
    # Empty native output never proves blankness. Only a separately rendered,
    # source-bound exact-white observation from the contained driver does so.
    page_completeness_passed = not unresolved_pages
    if len(native.pages) != preflight.page_count:
        raise ValueError("Marker page count differs from PDF preflight")
    if tuple(page.page_index for page in native.pages) != tuple(range(preflight.page_count)):
        raise ValueError("Marker pages do not cover the preflighted page indexes")

    grouped_figure_ids = {
        group.figure_block_id for page in native.pages for group in page.figure_groups
    }
    has_picture_groups = any(
        isinstance(block, MarkerFigureBlock)
        and block.marker_block_type == "Picture"
        and block.block_id in grouped_figure_ids
        for page in native.pages
        for block in page.blocks
    )
    parser_spec_payload = canonical_json_bytes(
        {
            "schema_version": (
                "super-rag-marker-parser-spec.v3"
                if result.table_recognition == "local_ocr"
                else "super-rag-marker-parser-spec.v2"
            ),
            **_table_policy_provenance(result),
            **_caption_group_provenance(native),
            **_flattened_list_provenance(native),
            **_form_provenance(native),
            **(
                {"visual_page_reviews_sha256": hashlib.sha256(visual_review_payload).hexdigest()}
                if visual_review_payload is not None
                else {}
            ),
            **(
                {"picture_group_policy": "native-picture-caption-group.v1"}
                if has_picture_groups
                else {}
            ),
            "parser_version": MARKER_NATIVE_PARSER_VERSION,
            "marker_version": "2.0.0",
            "mode": "fast",
            "output_format": "json",
            "disable_ocr": result.ocr_policy_sha256 is None,
            "local_ocr": _ocr_provenance(result),
            "layout_model": result.layout_model,
            "layout_weights_sha256": _layout_weights_digest(result),
            "html_text_policy": "marker-native-safe-html-text.v1",
            "source_sha256": source_digest,
        }
    )
    parser_spec_identity = hash_content(
        parser_spec_payload,
        domain=HashDomain.canonical_json,
        canonicalization_version=CANONICAL_JSON_VERSION,
    )
    image_names_by_block = {
        block.block_id: _figure_artifact_name(
            block, _box_within_page(block.source_page_bbox, page.source_page_bbox)
        )
        for page in native.pages
        for block in page.blocks
        if isinstance(block, MarkerFigureBlock)
    }
    native_artifact = marker_native_artifact(
        result.native_json,
        native=native,
        document_id=document_id,
        document_version=document_version,
        raw_file_hash=preflight.raw_file_hash.model_dump(mode="json"),
        source_sha256=source_digest,
        image_names_by_block=image_names_by_block,
    )

    classifications: list[PageClassification] = []
    pages: list[DocumentPage] = []
    elements: list[DocumentElement] = []
    observations: list[ParseObservation] = []
    formulas: list[FormulaRecord] = []
    association_edges: list[ReadingOrderEdge] = []
    caption_edge_ids: set[str] = set()
    figure_entries: dict[str, MarkerFigureManifestEntry] = {}
    source_map_pages: list[dict[str, Any]] = []
    empty_block_count = 0
    unlinked_footnote_count = 0
    sensitive_element_count = 0
    review_element_count = 0
    review_table_count = 0

    for marker_page in native.pages:
        geometry = _page_geometry(marker_page, source_digest)
        classification = _classify_page(
            marker_page,
            geometry,
            document_id,
            document_version,
            result.ocr_policy_sha256 is not None,
        )
        classifications.append(classification)
        readable_blocks = [
            block
            for block in marker_page.blocks
            if isinstance(block, MarkerTextBlock | MarkerFigureBlock)
            or (marker_page.page_index in reviewed_source_render_pages and isinstance(block, MarkerEmptyBlock))
        ]
        block_to_element = {
            block.block_id: _element_id(marker_page.page_index, block.block_id)
            for block in readable_blocks
        }
        caption_text_by_id = {
            block.block_id: block.text
            for block in readable_blocks
            if isinstance(block, MarkerTextBlock) and block.marker_block_type == "Caption"
        }
        linked_caption_ids = {
            block.caption_block_id
            for block in marker_page.blocks
            if isinstance(block, MarkerFigureBlock)
            and block.caption_association != "unlinked"
            and block.caption_block_id is not None
        }
        supported_table_groups = [
            group
            for group in marker_page.table_groups
            if group.caption_block_id is not None and group.caption_block_id in caption_text_by_id
            and any(
                isinstance(block, MarkerTextBlock)
                and block.block_id == group.table_block_id
                and (
                    (
                        block.table_structure_supported
                        and _table_text_has_consistent_boundaries(block.text)
                    )
                    or block.block_id in structured_tables
                )
                for block in readable_blocks
            )
        ]
        linked_caption_ids.update(
            group.caption_block_id for group in supported_table_groups
            if group.caption_block_id is not None
        )
        inert_ambiguous_member_ids = {
            member_id
            for group in marker_page.ambiguous_figure_groups if group.inert_references
            for member_id in group.child_block_ids
        }
        page_element_ids: list[str] = []
        page_warnings: list[str] = []
        empty_blocks = [
            block for block in marker_page.blocks if isinstance(block, MarkerEmptyBlock)
        ]
        if empty_blocks:
            empty_block_count += len(empty_blocks)
            page_warnings.append(
                f"{len(empty_blocks)} empty Marker block(s) retained in the source map; "
                "no readable text element was created."
            )
        page_source_blocks: list[dict[str, Any]] = [
            {
                **block.model_dump(mode="json"),
                "geometry_status": (
                    "available" if _box_within_page(
                        block.source_page_bbox, marker_page.source_page_bbox
                    ) else "unavailable"
                ),
                "readable_text": "",
            }
            for block in empty_blocks
            if block.marker_block_type == "Form"
        ]

        for block in readable_blocks:
            element_id = block_to_element[block.block_id]
            geometry_valid = _box_within_page(
                block.source_page_bbox,
                marker_page.source_page_bbox,
            )
            box = (
                _canonical_bbox(block.source_page_bbox, marker_page.source_page_bbox)
                if geometry_valid
                else None
            )
            element_type, text, element_warnings, requires_review = _element_content(
                block,
                page_index=marker_page.page_index,
                linked_caption_ids=linked_caption_ids,
                caption_text_by_id=caption_text_by_id,
                geometry_valid=geometry_valid,
            )
            if block.block_id in structured_tables:
                element_type, text, element_warnings, requires_review = (
                    ElementType.table,
                    table_texts[block.block_id],
                    [_TABLE_BOUNDARY_WARNING],
                    False,
                )
            if block.block_id in captionless_table_ids:
                element_type = ElementType.paragraph
                requires_review = True
                element_warnings.append(
                    "Marker table grouped with Footnote(s) but no Caption is retained for review; "
                    "table transcription completeness and named targets are unverified. "
                    "Raw HTML topology and source membership are preserved."
                )
            if block.block_id in inert_ambiguous_member_ids:
                requires_review = True
                element_warnings.append(
                    "Marker group retains inert navigation with competing captions; "
                    "semantic members remain unlinked and require review."
                )
            if _SENSITIVE_PATTERN.search(text):
                sensitive_element_count += 1
                element_warnings.append(
                    "Marker single-route text contains policy-sensitive tokens but has no "
                    "independent agreeing extraction; it remains searchable with single-route assurance."
                )
            if marker_page.page_index in unlocated_pages:
                requires_review = True
                element_warnings.append(UNLOCATED_PROVIDER_PAGE_WARNING)
            if marker_page.page_index in reviewed_back_cover_pages:
                requires_review = True
                element_warnings.append(BACK_COVER_IMAGE_WARNING)
            elif marker_page.page_index in restricted_visual_pages:
                requires_review = True
                element_warnings.append(
                    ("Reviewed source photograph has no retained native image; empty native provenance only. "
                     if marker_page.page_index in reviewed_source_render_pages else
                     "Reviewed photograph has incidental markings that remain untranscribed. "
                     if marker_page.page_index in reviewed_scene_pages else
                     "Reviewed image label is annotation-only; no source text was recovered. ")
                    + "Textual and quantitative claims from this image are prohibited."
                )
            if requires_review:
                review_element_count += 1
                if (
                    isinstance(block, MarkerTextBlock) and block.marker_block_type == "Table"
                    and block.block_id not in captionless_table_ids
                ):
                    review_table_count += 1
            observation_id = f"observation:{run_id}:{marker_page.page_index}:{len(observations)}"
            assurance = ExtractionAssurance.single_route
            element = DocumentElement(
                element_id=element_id,
                document_id=document_id,
                document_version=document_version,
                page_index=marker_page.page_index,
                element_type=element_type,
                bounding_box=box,
                coordinate_space_id=geometry.coordinate_space_id if geometry_valid else None,
                geometry_status=(
                    GeometryStatus.available if geometry_valid else GeometryStatus.unavailable
                ),
                geometry_reason=(
                    None
                    if geometry_valid
                    else "Marker source-page bbox extends outside its declared page bounds."
                ),
                reading_order_index=block.reading_order_index,
                selected_observation_id=observation_id,
                text=None if isinstance(block, MarkerEmptyBlock) else text,
                extraction_assurance=assurance,
                warnings=element_warnings,
                requires_review=requires_review,
            )
            observation = ParseObservation(
                observation_id=observation_id,
                document_id=document_id,
                document_version=document_version,
                page_index=marker_page.page_index,
                parser_id=_MARKER_COMPONENT_ID,
                parser_version_or_model_revision="2.0.0",
                parser_specification_hash=parser_spec_identity,
                observation_type=ObservationType.layout,
                element_type=element_type,
                text=text,
                bounding_box=box,
                coordinate_space_id=geometry.coordinate_space_id if geometry_valid else None,
                geometry_status=(
                    GeometryStatus.available if geometry_valid else GeometryStatus.unavailable
                ),
                geometry_reason=(
                    None
                    if geometry_valid
                    else "Marker source-page bbox extends outside its declared page bounds."
                ),
                confidence=None,
                warnings=element_warnings,
            )
            if block.block_id in structured_tables:
                structure = structured_tables[block.block_id]
                element = element.model_copy(
                    update={"child_element_ids": [cell.element_id for cell in structure.cells]}
                )
                for cell in structure.cells:
                    elements.append(
                        DocumentElement(
                            element_id=cell.element_id,
                            document_id=document_id,
                            document_version=document_version,
                            page_index=marker_page.page_index,
                            element_type=ElementType.table_cell,
                            parent_element_id=element_id,
                            geometry_status=GeometryStatus.unavailable,
                            geometry_reason="Marker cell coordinates are crop-local; no page transform is supplied.",
                            selected_observation_id=observation_id,
                            text=cell.text or None,
                            extraction_assurance=assurance,
                        )
                    )
                    page_element_ids.append(cell.element_id)
            elements.append(element)
            observations.append(observation)
            page_element_ids.append(element_id)
            source_item: dict[str, Any] = {
                "block_id": block.block_id,
                "element_id": element_id,
                "marker_block_type": block.marker_block_type,
                "source_page_bbox": block.source_page_bbox.model_dump(mode="json"),
                "geometry_status": "available" if geometry_valid else "unavailable",
                "geometry_reason": (
                    None
                    if geometry_valid
                    else "Marker source-page bbox extends outside its declared page bounds; geometry was not clipped."
                ),
                "reading_order_index": block.reading_order_index,
                "document_element_type": element_type.value,
                "requires_review": requires_review,
                "nested_source_block_ids": list(block.nested_source_block_ids),
                "nested_source_bboxes": [
                    bbox.model_dump(mode="json") for bbox in block.nested_source_bboxes
                ],
            }
            if isinstance(block, MarkerTextBlock):
                source_item.update(
                    {
                        "figure_group_id": block.figure_group_id,
                        "table_group_id": block.table_group_id,
                        "readable_text": block.text,
                        "table_structure_supported": block.table_structure_supported,
                        **(
                            {
                                "canonical_table_structure": structured_tables[
                                    block.block_id
                                ].model_dump(mode="json"),
                                "canonical_readable_text": table_texts[block.block_id],
                            }
                            if block.block_id in structured_tables
                            else {}
                        ),
                    }
                )
                if block.marker_block_type == "Footnote":
                    unlinked_footnote_count += 1
            elif isinstance(block, MarkerFigureBlock):
                artifact_name = _figure_artifact_name(block, geometry_valid)
                source_item.update(
                    {
                        "caption_association": block.caption_association,
                        "figure_group_id": block.figure_group_id,
                        "caption_block_id": block.caption_block_id,
                        "image_sha256": block.image_sha256,
                        "image_format": block.image_format,
                        "image_artifact_name": artifact_name,
                    }
                )
                caption_text = caption_text_by_id.get(block.caption_block_id or "")
                caption_element_id = (
                    block_to_element.get(block.caption_block_id or "") if caption_text else None
                )
                if geometry_valid and box is not None:
                    figure_entries[element_id] = MarkerFigureManifestEntry(
                        artifact_name=artifact_name,
                        image_sha256=block.image_sha256,
                        content_type=("image/jpeg" if block.image_format == "jpg" else "image/png"),
                        caption_element_id=caption_element_id,
                        page_index=marker_page.page_index,
                        bbox=box,
                    )
            page_source_blocks.append(source_item)
            if element_type == ElementType.formula:
                formulas.append(
                    FormulaRecord(
                        formula_id=f"formula:{element_id}",
                        page_index=marker_page.page_index,
                        element_id=element_id,
                        source_text=text,
                        assurance=assurance,
                        warnings=["Marker text is retained without normalized formula markup."],
                    )
                )

        if any(block.marker_block_type == "Form" for block in empty_blocks):
            page_source_blocks.sort(key=lambda item: item["reading_order_index"])

        for ordinal, supplemental in enumerate(provider_text.get(marker_page.page_index, [])):
            element_id, text, source_box, record_digest = supplemental
            observation_id = f"observation:{run_id}:provider:{marker_page.page_index}:{ordinal}"
            box = _canonical_bbox(source_box, marker_page.source_page_bbox)
            warnings = [
                "Native text retained from Marker's pinned PdfProvider because layout output had no readable text; the native Marker tree is unchanged."
            ]
            elements.append(
                DocumentElement(
                    element_id=element_id,
                    document_id=document_id,
                    document_version=document_version,
                    page_index=marker_page.page_index,
                    element_type=ElementType.paragraph,
                    bounding_box=box,
                    coordinate_space_id=geometry.coordinate_space_id,
                    geometry_status=GeometryStatus.available,
                    reading_order_index=max(
                        (block.reading_order_index for block in readable_blocks), default=-1
                    )
                    + 1
                    + ordinal,
                    selected_observation_id=observation_id,
                    text=text,
                    extraction_assurance=ExtractionAssurance.single_route,
                    warnings=warnings,
                )
            )
            observations.append(
                ParseObservation(
                    observation_id=observation_id,
                    document_id=document_id,
                    document_version=document_version,
                    page_index=marker_page.page_index,
                    parser_id=_MARKER_COMPONENT_ID,
                    parser_version_or_model_revision="2.0.0",
                    parser_specification_hash=parser_spec_identity,
                    observation_type=ObservationType.native_text,
                    element_type=ElementType.paragraph,
                    text=text,
                    bounding_box=box,
                    coordinate_space_id=geometry.coordinate_space_id,
                    geometry_status=GeometryStatus.available,
                    confidence=None,
                    warnings=warnings,
                )
            )
            page_element_ids.append(element_id)
            page_source_blocks.append(
                {
                    "element_id": element_id,
                    "source": "marker-pdf-provider-pdftext.v1",
                    "provider_record_sha256": record_digest,
                    "readable_text": text,
                    "source_page_bbox": source_box.model_dump(mode="json"),
                }
            )

        for block in readable_blocks:
            if (
                not isinstance(block, MarkerFigureBlock)
                or block.caption_block_id is None
                or block.caption_association == "unlinked"
            ):
                continue
            caption_text = caption_text_by_id.get(block.caption_block_id)
            if not caption_text:
                continue
            caption_id = block_to_element[block.caption_block_id]
            figure_id = block_to_element[block.block_id]
            association_edges.append(
                ReadingOrderEdge(
                    from_element_id=caption_id,
                    to_element_id=figure_id,
                    relation="caption_of",
                )
            )
            caption_edge_ids.add(caption_id)
            page_source_blocks.append(
                {
                    "relation": "caption_of",
                    "from_element_id": caption_id,
                    "to_element_id": figure_id,
                    "source": block.caption_association,
                }
            )

        for group in supported_table_groups:
            assert group.caption_block_id is not None
            caption_id = block_to_element[group.caption_block_id]
            table_id = block_to_element[group.table_block_id]
            association_edges.append(
                ReadingOrderEdge(
                    from_element_id=caption_id, to_element_id=table_id, relation="caption_of"
                )
            )
            caption_edge_ids.add(caption_id)
            page_source_blocks.append(
                {
                    "relation": "caption_of",
                    "from_element_id": caption_id,
                    "to_element_id": table_id,
                    "source": "table_group",
                    "group_id": group.group_id,
                }
            )

        if marker_page.page_index in unlocated_pages:
            binding = unlocated_bindings[marker_page.page_index]
            candidate = unlocated_candidates[marker_page.page_index]
            elements.append(
                DocumentElement(
                    element_id=binding.element_id,
                    document_id=document_id,
                    document_version=document_version,
                    page_index=marker_page.page_index,
                    element_type=ElementType.paragraph,
                    geometry_status=GeometryStatus.unavailable,
                    geometry_reason=UNLOCATED_PROVIDER_GEOMETRY_REASON,
                    selected_observation_id=binding.observation_id,
                    text=candidate.text,
                    extraction_assurance=ExtractionAssurance.single_route,
                    requires_review=True,
                    warnings=[UNLOCATED_PROVIDER_WARNING],
                )
            )
            observations.append(
                ParseObservation(
                    observation_id=binding.observation_id,
                    document_id=document_id,
                    document_version=document_version,
                    page_index=marker_page.page_index,
                    parser_id=_MARKER_COMPONENT_ID,
                    parser_version_or_model_revision="2.0.0",
                    parser_specification_hash=parser_spec_identity,
                    observation_type=ObservationType.native_text,
                    element_type=ElementType.paragraph,
                    text=candidate.text,
                    geometry_status=GeometryStatus.unavailable,
                    geometry_reason=UNLOCATED_PROVIDER_GEOMETRY_REASON,
                    confidence=None,
                    warnings=[UNLOCATED_PROVIDER_WARNING],
                )
            )
            review_element_count += 1
            page_element_ids.append(binding.element_id)
            page_source_blocks.append(
                {
                    "element_id": binding.element_id,
                    "source": UNLOCATED_PROVIDER_POLICY,
                    "provider_candidate_sha256": candidate.candidate_sha256,
                    "readable_text": candidate.text,
                    "geometry_status": "unavailable",
                    "requires_review": True,
                }
            )

        if not any(
            _box_within_page(item.source_page_bbox, marker_page.source_page_bbox)
            for item in readable_blocks
        ):
            page_warnings.append(
                "Marker supplied no readable block with a bbox inside its source page; "
                "block text remains available without geometry."
            )
        pages.append(
            DocumentPage(
                page_index=marker_page.page_index,
                geometry=geometry,
                classification_id=classification.classification_id,
                element_ids=page_element_ids,
                warnings=page_warnings,
            )
        )
        source_map_pages.append(
            {
                "page_index": marker_page.page_index,
                "page_block_id": marker_page.page_block_id,
                "source_page_bbox": marker_page.source_page_bbox.model_dump(mode="json"),
                "blocks": page_source_blocks,
                "figure_groups": [
                    group.model_dump(mode="json") for group in marker_page.figure_groups
                ],
                **(
                    {
                        "ambiguous_figure_groups": [
                            group.model_dump(mode="json")
                            for group in marker_page.ambiguous_figure_groups
                        ]
                    }
                    if marker_page.ambiguous_figure_groups
                    else {}
                ),
                **(
                    {
                        "ambiguous_table_groups": [
                            group.model_dump(mode="json")
                            for group in marker_page.ambiguous_table_groups
                        ]
                    }
                    if marker_page.ambiguous_table_groups
                    else {}
                ),
                "table_groups": [
                    group.model_dump(mode="json") for group in marker_page.table_groups
                ],
                "list_groups": [group.model_dump(mode="json") for group in marker_page.list_groups],
            }
        )

    sorted_elements = sorted(
        elements,
        key=lambda item: (
            item.page_index,
            item.reading_order_index if item.reading_order_index is not None else 0,
            item.element_id,
        ),
    )
    next_edges = [
        ReadingOrderEdge(
            from_element_id=before.element_id,
            to_element_id=after.element_id,
            relation=("next" if before.page_index == after.page_index else "continuation"),
        )
        for before, after in pairwise(sorted_elements)
        if before.page_index not in unlocated_pages and after.page_index not in unlocated_pages
    ]
    if not elements:
        raise ValueError("Marker produced no readable text, table, or figure elements")

    document_warnings = [
        _CONFIDENCE_CONVENTION,
        "Policy-sensitive Marker text remains searchable with single-route assurance; no independent agreeing extraction is claimed.",
        _TABLE_BOUNDARY_WARNING,
    ]
    if unlocated_pages:
        document_warnings.append(
            "Unlocated genuine provider text and its page image/navigation records are review-required; "
            "observations have unknown confidence. Aggregate mapped-content/minimum-confidence values "
            "retain existing gate conventions for source accounting, not measured confidence or geometry "
            "of review-required content; an empty factual corpus remains unpublishable."
        )
    if confirmed_blank_pages:
        document_warnings.append(
            "Source pages independently rendered exactly white at 144 DPI: "
            + ", ".join(map(str, sorted(confirmed_blank_pages)))
        )
    if reviewed_label_pages:
        document_warnings.append(
            "Reviewed image-label pages preserve visible lettering only in source images and "
            "review annotations, not recovered factual text; label geometry is unknown: "
            + ", ".join(map(str, sorted(reviewed_label_pages)))
        )
    if reviewed_source_render_pages:
        document_warnings.append(
            "Reviewed source photographs lack native images; original PDF page access and empty native provenance are retained, "
            "incidental markings remain untranscribed and transcription completeness is not established: "
            + ", ".join(map(str, sorted(reviewed_source_render_pages)))
        )
    if reviewed_scene_pages:
        document_warnings.append(
            "Reviewed photographic pages retain source images; incidental markings remain "
            "untranscribed and transcription completeness is not established: "
            + ", ".join(map(str, sorted(reviewed_scene_pages)))
        )
    if reviewed_back_cover_pages:
        document_warnings.append(
            BACK_COVER_DOCUMENT_WARNING + ", ".join(map(str, sorted(reviewed_back_cover_pages)))
        )
    if reviewed_visual_pages - restricted_visual_pages:
        document_warnings.append(
            "Source-bound reviewed visual-only pages retain images; no text was recovered: "
            + ", ".join(map(str, sorted(reviewed_visual_pages - restricted_visual_pages)))
        )
    flattened_list_group_count = sum(
        isinstance(block, MarkerTextBlock) and block.marker_block_type == "ListGroup"
        for page in native.pages
        for block in page.blocks
    )
    if flattened_list_group_count:
        document_warnings.append(
            f"{flattened_list_group_count} flattened Marker list group(s) retain source HTML text "
            "as review-required paragraphs. Item identities, item geometry and numbered-reference "
            "targets are unavailable and were not invented."
        )
    ambiguous_caption_groups = [
        group
        for page in native.pages
        for group in (*page.ambiguous_figure_groups, *page.ambiguous_table_groups)
    ]
    empty_table_caption_count = sum(
        isinstance(block, MarkerEmptyBlock) and block.block_id == group.caption_block_id
        for page in native.pages
        for group in page.table_groups
        for block in page.blocks
    )
    if ambiguous_caption_groups:
        document_warnings.append(
            f"{len(ambiguous_caption_groups)} ambiguous Marker caption group(s) retained without "
            "semantic caption targets or standalone adjacency inference. Caption words and native membership remain available."
        )
    if captionless_table_ids:
        document_warnings.append(
            f"{len(captionless_table_ids)} captionless Marker table group(s) retain native table "
            "and Footnote membership as review-required text without factual cells, "
            "inferred caption or footnote targets, or named-reference aliases."
        )
    if empty_table_caption_count:
        document_warnings.append(
            f"{empty_table_caption_count} empty table caption placeholder(s) retained without "
            "invented text, caption links or named aliases. Other source text keeps its original identity."
        )
    if empty_block_count:
        document_warnings.append(
            f"{empty_block_count} empty Marker block(s) are retained in marker-source-map and omitted from text projection."
        )
    if unlinked_footnote_count:
        document_warnings.append(
            f"{unlinked_footnote_count} Marker Footnote block(s) are indexed as labeled paragraphs; Marker supplied no target, so no footnote_of edge was created."
        )
    if review_table_count:
        document_warnings.append(
            f"{review_table_count} table block(s) with inconsistent row/cell boundaries are retained as review-required text; other Marker text and figures remain searchable."
        )
    document_ir = apply_heading_scope(
        DocumentIR(
            document_id=document_id,
            document_version=document_version,
            raw_file_hash=preflight.raw_file_hash,
            preflight_id=preflight.preflight_id,
            pages=pages,
            elements=elements,
            reading_order=next_edges + association_edges,
            formulas=formulas,
            tables=[
                table.model_copy(
                    update={
                        "caption_element_id": next(
                            (
                                edge.from_element_id
                                for edge in association_edges
                                if edge.relation == "caption_of"
                                and edge.to_element_id == table.element_id
                            ),
                            None,
                        )
                    }
                )
                for table in structured_tables.values()
            ],
            warnings=document_warnings,
        )
    )
    if unlocated_pages or reviewed_source_render_pages:
        document_ir = document_ir.model_copy(
            update={
                "elements": [
                    element.model_copy(update={"section_path": []})
                    if element.page_index in unlocated_pages | reviewed_source_render_pages
                    else element
                    for element in document_ir.elements
                ]
            }
        )
    if restricted_visual_pages and not any(
        not element.requires_review and element.element_type != ElementType.figure
        and bool(element.text and element.text.strip()) for element in elements
    ):
        raise ValueError("reviewed image labels cannot supply an otherwise empty factual corpus")
    projection_result = project_document_ir(document_ir)
    validate_projection_round_trip(document_ir, projection_result)

    source_map_payload = reconstruction_json_bytes(
        {
            "schema_version": "super-rag-marker-source-map.v1",
            "source_sha256": source_digest,
            "parser_version": MARKER_NATIVE_PARSER_VERSION,
            "pages": source_map_pages,
        }
    )
    component_registry_payload = _component_registry_payload(
        result,
        native,
        source_digest,
        native_artifact,
        visual_review_payload,
        unlocated_payload,
        source_map_payload,
    )
    component_registry_hash = hash_content(
        component_registry_payload,
        domain=HashDomain.canonical_json,
        canonicalization_version=CANONICAL_JSON_VERSION,
    )
    artifact_payloads: dict[str, bytes] = {
        "preflight": result.preflight_payload,
        "component-registry": component_registry_payload,
        "marker-runtime-provenance": canonical_json_bytes(
            _runtime_provenance(result, native, source_digest)
        ),
        "marker-source-map": source_map_payload,
        "marker-meta-json": result.marker_meta_json,
        "marker-native-json": native_artifact,
    }
    if result.provider_records_json is not None:
        artifact_payloads["marker-provider-records"] = result.provider_records_json
    if visual_review_payload is not None:
        artifact_payloads["marker-visual-page-reviews"] = visual_review_payload
    if unlocated_payload is not None:
        artifact_payloads["marker-unlocated-provider-text"] = unlocated_payload
    if result.ocr_policy_payload is not None:
        artifact_payloads["marker-local-ocr-policy"] = result.ocr_policy_payload
    for native_block in (block for page in native.pages for block in page.blocks):
        if isinstance(native_block, MarkerFigureBlock):
            artifact_payloads[
                _figure_artifact_name(
                    native_block,
                    _box_within_page(
                        native_block.source_page_bbox,
                        native.pages[native_block.page_index].source_page_bbox,
                    ),
                )
            ] = native_block.image_bytes
    if figure_entries:
        artifact_payloads["marker-figure-manifest"] = reconstruction_json_bytes(
            MarkerFigureManifest(figures=figure_entries)
        )

    classification_hashes = []
    for classification in classifications:
        payload = reconstruction_json_bytes(classification)
        identity = _reconstruction_identity(payload)
        classification_hashes.append(identity)
        artifact_payloads[f"classification-{classification.page_index:05d}"] = payload
    observation_hashes = []
    for index, observation in enumerate(observations):
        payload = reconstruction_json_bytes(observation)
        identity = _reconstruction_identity(payload)
        observation_hashes.append(identity)
        artifact_payloads[f"observation-{index:08d}"] = payload

    document_ir_payload = reconstruction_json_bytes(document_ir)
    document_ir_hash = _reconstruction_identity(document_ir_payload)
    projection_payload = reconstruction_json_bytes(projection_result.record)
    projection_hash = _reconstruction_identity(projection_payload)
    markdown_payload = projection_text_bytes(projection_result.markdown)
    artifact_payloads.update(
        {
            "document-ir": document_ir_payload,
            "projection": projection_payload,
            "markdown": markdown_payload,
        }
    )
    actual_caption_ids = {
        element.element_id for element in elements if element.element_type == ElementType.caption
    }
    figure_association_passed = actual_caption_ids == caption_edge_ids
    table_topology_passed = _table_boundary_check(elements)
    quality_status = (
        ReconstructionQualityStatus.passed
        if figure_association_passed and table_topology_passed and page_completeness_passed
        else ReconstructionQualityStatus.review_required
    )
    reasons: list[str] = []
    if unresolved_pages:
        reasons.append(
            "Unresolved Marker pages with no recovered text (blankness not established): "
            + ", ".join(map(str, unresolved_pages))
        )
    if not figure_association_passed:
        reasons.append("A Marker caption lacks an explicit figure or table association.")
    if not table_topology_passed:
        reasons.append(
            "At least one Marker table does not expose consistent row and column boundaries in readable text."
        )
    quality_metrics = ReconstructionQualityMetrics(
        included_page_fraction=(len(native.pages) - len(unresolved_pages)) / len(native.pages),
        mapped_content_fraction=1.0,
        elements_with_geometry_fraction=sum(
            element.geometry_status == GeometryStatus.available for element in elements
        )
        / len(elements),
        cross_checked_sensitive_fraction=0.0 if sensitive_element_count else 1.0,
        unresolved_disagreement_count=review_element_count,
        projection_round_trip_passed=True,
        reading_order_acyclic=True,
        table_topology_passed=table_topology_passed,
        formula_binding_passed=all(
            formula.element_id in {element.element_id for element in elements}
            for formula in formulas
        ),
        page_completeness_passed=page_completeness_passed,
        hierarchy_passed=True,
        figure_caption_association_passed=figure_association_passed,
        footnote_binding_passed=True,
        minimum_selected_text_confidence=1.0,
    )
    reconstruction = DocumentReconstructionRecord(
        reconstruction_id=f"reconstruction:{run_id}",
        document_id=document_id,
        document_version=document_version,
        raw_file_hash=preflight.raw_file_hash,
        preflight_record_hash=_reconstruction_identity(result.preflight_payload),
        component_registry_hash=component_registry_hash,
        marker_visual_page_reviews_hash=(
            _reconstruction_identity(visual_review_payload)
            if visual_review_payload is not None
            else None
        ),
        marker_native_artifact_hash=hash_content(
            native_artifact, domain=HashDomain.raw_bytes, canonicalization_version="raw-bytes.v1"
        ),
        review_record_hashes=([proof_identity(unlocated_payload)] if unlocated_payload else []),
        marker_provider_records_hash=(
            hash_content(result.provider_records_json, domain=HashDomain.raw_bytes,
                         canonicalization_version=result.metadata_context.payload_version or "marker-provider-records.v1")
            if result.provider_records_json is not None else None
        ),
        page_classification_hashes=classification_hashes,
        parse_observation_hashes=observation_hashes,
        document_ir_hash=document_ir_hash,
        projection_hashes=[projection_hash, projection_result.record.markdown_hash],
        included_page_indexes=[
            index for index in range(preflight.page_count) if index not in unresolved_pages
        ],
        excluded_page_indexes=list(unresolved_pages),
        prohibited_claim_scopes=(
            (
                ["claims sourced only from review-required elements", "document-wide completeness"]
                if review_element_count or unresolved_pages
                else []
            )
            + (
                ["textual or quantitative claims inferred solely from reviewed visual-only pages"]
                if reviewed_visual_pages
                else []
            )
            + ([UNLOCATED_PROVIDER_CLAIM_SCOPE] if unlocated_pages else [])
            + (["caption targets from ambiguous Marker groups"] if ambiguous_caption_groups else [])
            + (
                ["factual or named-reference claims from captionless Marker table groups"]
                if captionless_table_ids else []
            )
            + (
                [
                    "item identities, item geometry or numbered-reference targets inferred from flattened Marker lists"
                ]
                if flattened_list_group_count
                else []
            )
        ),
        coverage_status=(
            CoverageStatus.incomplete
            if unresolved_pages
            else (
                CoverageStatus.approved_partial if review_element_count else CoverageStatus.complete
            )
        ),
        security_status=ReconstructionSecurityStatus.passed,
        quality_status=quality_status,
        minimum_extraction_assurance=ExtractionAssurance.single_route,
        quality_metrics=quality_metrics,
        publication_eligible=(quality_status == ReconstructionQualityStatus.passed),
        reasons=reasons,
    )
    artifact_payloads["reconstruction"] = reconstruction_json_bytes(reconstruction)
    if (
        sum(len(payload) for payload in artifact_payloads.values())
        > preflight.limits.max_output_bytes
        or len(artifact_payloads) > preflight.limits.max_output_files
    ):
        raise ValueError("Marker reconstructed artifacts exceed the existing output quota")
    return MarkerReconstructedDocument(
        document_ir=document_ir,
        projection=projection_result.record,
        reconstruction=reconstruction,
        artifact_payloads=artifact_payloads,
    )


def _table_policy_provenance(result: ContainedMarkerResult) -> dict[str, Any]:
    if result.table_recognition == "native":
        if result.cache_pdftext_pages is not True:
            raise ValueError("native table policy cannot change the character cache")
        return {}
    if result.table_recognition != "local_ocr" or result.ocr_policy_payload is None:
        raise ValueError("local table recognition requires its pinned policy")
    payload = json.loads(result.ocr_policy_payload)
    if (
        payload.get("schema_version")
        not in {"ragi-marker-local-ocr.v2", "ragi-marker-local-ocr.v3"}
        or payload.get("table_recognition") != "local_ocr"
    ):
        raise ValueError("table recognition differs from pinned policy")
    if payload.get("cache_pdftext_pages", True) is not result.cache_pdftext_pages:
        raise ValueError("table cache setting differs from pinned policy")
    if (
        payload.get("page_batch_size") != result.page_batch_size
        or payload.get("pdftext_workers", 4) != result.pdftext_workers
    ):
        raise ValueError("Marker batching differs from pinned policy")
    if result.page_batch_size is not None and (
        not result.driver_sha256 or not _HEX_SHA256.fullmatch(result.driver_sha256)
    ):
        raise ValueError("Marker page batching requires its driver hash")
    return {
        **(
            {
                "page_batch_size": result.page_batch_size,
                "driver_sha256": result.driver_sha256,
                "invocation": "marker-page-batches.v1",
                "marker_section_context": "batch_local",
            }
            if result.page_batch_size is not None
            else {}
        ),
        "table_recognition": "local_ocr",
        "conversion_options": {
            "min_recon_score": "1.01",
            **({"cache_pdftext_pages": False} if not result.cache_pdftext_pages else {}),
            **({"pdftext_workers": 1} if result.pdftext_workers == 1 else {}),
        },
    }


def _form_provenance(native: MarkerNativeDocument) -> dict[str, Any]:
    if any(
        block.marker_block_type == "Form"
        for page in native.pages
        for block in page.blocks
    ):
        return {"form_policy": "leaf-source-record-without-answer-or-field-bindings.v1"}
    return {}


def _flattened_list_provenance(native: MarkerNativeDocument) -> dict[str, Any]:
    if any(
        isinstance(block, MarkerTextBlock) and block.marker_block_type == "ListGroup"
        for page in native.pages
        for block in page.blocks
    ):
        return {"flattened_list_group_policy": "retained-html-text-without-item-bindings.v1"}
    return {}


def _caption_group_provenance(native: MarkerNativeDocument) -> dict[str, Any]:
    policies = {}
    if any(page.ambiguous_figure_groups or page.ambiguous_table_groups for page in native.pages):
        policies["ambiguous_groups"] = "retained-without-target-or-adjacency.v1"
    if any(
        isinstance(block, MarkerEmptyBlock) and block.block_id == group.caption_block_id
        for page in native.pages
        for group in page.table_groups
        for block in page.blocks
    ):
        policies["empty_table_captions"] = "retained-without-caption-or-alias.v1"
    if any(group.caption_block_id is None for page in native.pages for group in page.table_groups):
        policies["captionless_tables"] = "native-footnote-group-review-required.v1"
    return {"caption_group_policy": policies} if policies else {}


def _component_registry_payload(
    result: ContainedMarkerResult,
    native: MarkerNativeDocument,
    source_digest: str,
    native_artifact: bytes,
    visual_review_payload: bytes | None = None,
    unlocated_payload: bytes | None = None,
    source_map_payload: bytes | None = None,
) -> bytes:
    try:
        preflight_components = json.loads(result.component_registry_payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("preflight component registry is not JSON") from exc
    if not isinstance(preflight_components, list):
        raise ValueError("preflight component registry must be an array")
    return canonical_json_bytes(
        {
            "schema_version": (
                "super-rag-marker-component-registry.v7"
                if unlocated_payload is not None
                else "super-rag-marker-component-registry.v6"
                if visual_review_payload is not None
                else "super-rag-marker-component-registry.v5"
                if _source_page_observations(result, native)
                else "super-rag-marker-component-registry.v4"
                if result.table_recognition == "local_ocr"
                else "super-rag-marker-component-registry.v3"
            ),
            "preflight_components": preflight_components,
            "marker": {
                "component_id": _MARKER_COMPONENT_ID,
                "name": "marker-pdf",
                "version": "2.0.0",
                "executable_sha256": "sha256:" + result.executable_sha256,
                "parser_version": native.parser_version,
                **_caption_group_provenance(native),
                **_flattened_list_provenance(native),
                **_form_provenance(native),
                "mode": "fast",
                **_table_policy_provenance(result),
                "output_format": "json",
                "disable_ocr": result.ocr_policy_sha256 is None,
                "local_ocr": _ocr_provenance(result),
                "offline": True,
                "layout_model": result.layout_model,
                "layout_port": result.layout_port,
                "layout_weights_sha256": _layout_weights_digest(result),
                "source_sha256": source_digest,
                "native_artifact_sha256": hashlib.sha256(native_artifact).hexdigest(),
                **(
                    {
                        "unlocated_provider_text_sha256": hashlib.sha256(
                            unlocated_payload
                        ).hexdigest(),
                        "unlocated_provider_text_policy": UNLOCATED_PROVIDER_POLICY,
                        "source_map_sha256": hashlib.sha256(source_map_payload).hexdigest(),
                    }
                    if unlocated_payload is not None and source_map_payload is not None
                    else {}
                ),
                **(
                    {
                        "visual_page_reviews_sha256": hashlib.sha256(
                            visual_review_payload
                        ).hexdigest()
                    }
                    if visual_review_payload is not None
                    else {}
                ),
                **(
                    {
                        "marker_meta_sha256": hashlib.sha256(result.marker_meta_json).hexdigest(),
                        "runtime_provenance_sha256": hashlib.sha256(
                            canonical_json_bytes(_runtime_provenance(result, native, source_digest))
                        ).hexdigest(),
                    }
                    if _source_page_observations(result, native)
                    else {}
                ),
            },
        }
    )


def _provider_page_text(
    result: ContainedMarkerResult | ProviderRecordContext, native: MarkerNativeDocument,
    *, metadata_context: MarkerMetadataContext | None = None,
) -> dict[int, list[tuple[str, str, BoundingBox, str]]]:
    """Admit genuine source-provider records without manufacturing native Marker blocks."""
    from super_rag.ingestion.marker_provider_payload import hydrate_marker_metadata
    context = metadata_context
    if context is None:
        context = (result.metadata_context if isinstance(result, ContainedMarkerResult) else
                   hydrate_marker_metadata(result.marker_meta_json, result.provider_records_json,
                       source_sha256=result.source_sha256, driver_sha256=result.driver_sha256,
                       page_indexes=[page.page_index for page in native.pages]))
    context.require_binding(result.marker_meta_json, result.source_sha256,
                            result.driver_sha256, [page.page_index for page in native.pages])
    metadata = context.metadata
    records = context.records
    if not records:
        return {}
    if (
        not isinstance(records, list)
        or len(records) > len(native.pages)
        or result.page_batch_size is None
        or result.table_recognition != "local_ocr"
        or not result.driver_sha256
        or not _HEX_SHA256.fullmatch(result.driver_sha256)
    ):
        raise ValueError("provider text requires the contained page driver")
    output = {}
    for record in records:
        if not isinstance(record, dict) or set(record) != {"page_index", "page_bbox", "lines"}:
            raise ValueError("invalid source provider record")
        index = record["page_index"]
        if type(index) is not int or not 0 <= index < len(native.pages) or index in output:
            raise ValueError("invalid source provider page")
        page = native.pages[index]
        if any(isinstance(block, MarkerTextBlock) and block.text.strip() for block in page.blocks):
            raise ValueError("provider supplement duplicates readable native text")
        page_box = page.source_page_bbox

        def read_box(values):
            if (
                not isinstance(values, list)
                or len(values) != 4
                or any(type(v) not in {int, float} for v in values)
            ):
                raise ValueError("invalid provider text geometry")
            return BoundingBox(x0=values[0], y0=values[1], x1=values[2], y1=values[3])

        if read_box(record["page_bbox"]) != page_box:
            raise ValueError("source provider page geometry differs from Marker")
        proofs = metadata.get("ragi_page_observations", [])
        if not isinstance(proofs, list) or not any(
            isinstance(proof, dict)
            and type(proof.get("page_index")) is int
            and proof["page_index"] == index
            and proof.get("recovery") == "provider_text"
            and proof.get("all_white") is False
            for proof in proofs
        ):
            raise ValueError("source provider text lacks its page observation")
        lines = record["lines"]
        if not isinstance(lines, list) or not 1 <= len(lines) <= 100_000:
            raise ValueError("invalid source provider line count")
        selected = []
        text_bytes = 0
        for ordinal, item in enumerate(lines):
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("line"), dict)
                or not isinstance(item.get("spans"), list)
                or not 1 <= len(item["spans"]) <= 100_000
            ):
                raise ValueError("invalid source provider line")
            line = item["line"]
            if (
                type(line.get("page_id")) is not int
                or line["page_id"] != index
                or line.get("block_type") != "1"
            ):
                raise ValueError("source provider line identity differs from its page")
            if not isinstance(line.get("polygon"), dict):
                raise ValueError("invalid source provider line polygon")
            box = read_box(line["polygon"].get("bbox"))
            if not _box_within_page(box, page_box):
                raise ValueError("source provider line is outside its page")
            parts = []
            for span in item["spans"]:
                if (
                    not isinstance(span, dict)
                    or type(span.get("page_id")) is not int
                    or span["page_id"] != index
                    or span.get("block_type") != "2"
                    or span.get("text_extraction_method") != "pdftext"
                    or not isinstance(span.get("text"), str)
                ):
                    raise ValueError("invalid source provider text span")
                if not isinstance(span.get("polygon"), dict):
                    raise ValueError("invalid source provider span polygon")
                span_box = read_box(span["polygon"].get("bbox"))
                if not _box_within_page(span_box, page_box):
                    raise ValueError("source provider span is outside its page")
                # Marker gives zero-area separators positive boxes independently
                # of the parent line. They carry no printed extent, but must still
                # stay within the source page. Keep every raw span unchanged.
                if span["text"].strip() and not _box_within_page(span_box, box):
                    raise ValueError("source provider span is outside its line")
                parts.append(span["text"])
            text = "".join(parts).strip()
            text_bytes += len(text.encode("utf-8"))
            if text_bytes > 5_000_000:
                raise ValueError("source provider text exceeds its page bound")
            if not text:
                continue
            digest = hashlib.sha256(
                json.dumps(
                    item, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                ).encode()
            ).hexdigest()
            identity = hashlib.sha256(
                f"{result.source_sha256}:{index}:{ordinal}:{digest}".encode()
            ).hexdigest()
            selected.append((f"marker-provider:{index}:{identity}", text, box, digest))
        if not selected:
            raise ValueError("source provider supplement contains no readable text")
        output[index] = selected
    return output


def _source_page_observations(
    result: ContainedMarkerResult, native: MarkerNativeDocument
) -> list[dict[str, Any]]:
    """Validate source-render observations; never infer blankness from native omissions."""
    metadata = result.metadata_context.metadata
    observations = metadata.get("ragi_page_observations", []) if isinstance(metadata, dict) else []
    if not observations:
        return []
    if (
        not isinstance(observations, list)
        or len(observations) > result.preflight.page_count
        or result.page_batch_size is None
        or result.table_recognition != "local_ocr"
        or not result.driver_sha256
        or not _HEX_SHA256.fullmatch(result.driver_sha256)
    ):
        raise ValueError("source page observations require the contained page driver")
    fields = {
        "page_index",
        "render_scale",
        "width",
        "height",
        "rgb_sha256",
        "all_white",
        "recovery",
    }
    provider_text = None
    seen = set()
    for item in observations:
        if not isinstance(item, dict) or set(item) != fields:
            raise ValueError("invalid source page observation fields")
        index, width, height = item["page_index"], item["width"], item["height"]
        if (
            type(index) is not int
            or not 0 <= index < len(native.pages)
            or index in seen
            or type(width) is not int
            or type(height) is not int
            or width <= 0
            or height <= 0
            or width * height > result.preflight.limits.max_rendered_pixels_per_page
            or type(item["render_scale"]) is not int
            or item["render_scale"] != 2
            or type(item["all_white"]) is not bool
            or not isinstance(item["rgb_sha256"], str)
            or not _HEX_SHA256.fullmatch(item["rgb_sha256"])
            or item["recovery"] not in {"source_blank", "force_ocr", "provider_text", "unresolved"}
        ):
            raise ValueError("invalid source page observation values")
        seen.add(index)
        page = native.pages[index]
        box = page.source_page_bbox
        if (
            abs(width - math.ceil((box.x1 - box.x0) * 2)) > 1
            or abs(height - math.ceil((box.y1 - box.y0) * 2)) > 1
        ):
            raise ValueError("source page observation does not cover the full source page")
        if item["all_white"] != (item["recovery"] == "source_blank"):
            raise ValueError("source blank observation contradicts recovery")
        readable = any(
            isinstance(block, MarkerTextBlock) and block.text.strip() for block in page.blocks
        )
        if item["recovery"] == "provider_text":
            if not readable and provider_text is None:
                provider_text = _provider_page_text(result, native)
            if readable or provider_text is None or index not in provider_text:
                raise ValueError("source page provider recovery lacks genuine supplemental text")
        elif item["recovery"] == "force_ocr":
            stats = metadata.get("page_stats", [])
            if not readable or not any(
                isinstance(stat, dict)
                and type(stat.get("page_id")) is int
                and stat["page_id"] == index
                and stat.get("text_extraction_method") == "surya"
                for stat in stats
            ):
                raise ValueError("source page OCR recovery lacks readable Surya output")
        elif item["recovery"] == "unresolved" and readable:
            raise ValueError("unresolved source page has contradictory readable text")
        if item["all_white"]:
            digest = hashlib.sha256()
            remaining = width * height * 3
            chunk = b"\xff" * min(remaining, 1024 * 1024)
            while remaining:
                digest.update(chunk[: min(remaining, len(chunk))])
                remaining -= min(remaining, len(chunk))
            if digest.hexdigest() != item["rgb_sha256"] or any(
                isinstance(block, MarkerTextBlock) and block.text.strip() for block in page.blocks
            ):
                raise ValueError(
                    "source blank observation disagrees with rendered pixels or native text"
                )
    return observations


def _ocr_provenance(result: ContainedMarkerResult) -> dict[str, Any]:
    enabled = result.ocr_policy_sha256 is not None
    assets: dict[str, str] | None = None
    if result.ocr_policy_payload is not None:
        if hashlib.sha256(result.ocr_policy_payload).hexdigest() != result.ocr_policy_sha256:
            raise ValueError("Marker OCR policy differs from its pinned digest")
        policy = json.loads(result.ocr_policy_payload)
        assets = {
            name: digest for name, digest in policy["files"].items() if name.startswith("assets/")
        }
    metadata = result.metadata_context.metadata
    stats = metadata.get("page_stats", []) if isinstance(metadata, dict) else []
    observations = []
    seen_pages: set[int] = set()
    for item in stats if isinstance(stats, list) else []:
        if not isinstance(item, dict):
            raise ValueError("Marker OCR page metadata must be an object")
        page_index = item.get("page_id")
        if (
            type(page_index) is not int
            or not 0 <= page_index < result.preflight.page_count
            or page_index in seen_pages
        ):
            raise ValueError("Marker OCR page metadata has an invalid or duplicate page index")
        seen_pages.add(page_index)
        method = item.get("text_extraction_method")
        observations.append(
            {
                "page_index": page_index,
                "text_extraction_method": method
                if isinstance(method, str) and method in {"pdftext", "surya"}
                else "unknown",
            }
        )
    observed = (
        "used"
        if any(item["text_extraction_method"] == "surya" for item in observations)
        else ("unknown" if enabled else "not_used")
    )
    if not enabled and observed == "used":
        raise ValueError("Marker metadata reports OCR despite disabled policy")
    return {
        "enabled": enabled,
        "mode": "selective_local" if enabled else "disabled",
        "policy_sha256": result.ocr_policy_sha256,
        "asset_identities": assets,
        "observed_use": observed,
        "page_text_extraction": observations,
    }


def _layout_weights_digest(result: ContainedMarkerResult) -> str | None:
    assets = _ocr_provenance(result)["asset_identities"]
    value = assets.get("assets/layout/rfdetr_layout.pth") if assets is not None else None
    return "sha256:" + value if value is not None else None


def _runtime_provenance(
    result: ContainedMarkerResult,
    native: MarkerNativeDocument,
    source_digest: str,
) -> dict[str, Any]:
    return {
        "schema_version": (
            "super-rag-marker-runtime-provenance.v3"
            if result.table_recognition == "local_ocr"
            else "super-rag-marker-runtime-provenance.v2"
        ),
        **_table_policy_provenance(result),
        "marker_version": "2.0.0",
        "marker_executable_sha256": "sha256:" + result.executable_sha256,
        "parser_version": native.parser_version,
        **_caption_group_provenance(native),
        **_flattened_list_provenance(native),
        **_form_provenance(native),
        "source_sha256": source_digest,
        "mode": "fast",
        "output_format": "json",
        "disable_ocr": result.ocr_policy_sha256 is None,
        "local_ocr": _ocr_provenance(result),
        "source_page_observations": _source_page_observations(result, native),
        "source_provider_text": [
            {"page_index": page, "element_id": item[0], "provider_record_sha256": item[3]}
            for page, items in _provider_page_text(result, native).items()
            for item in items
        ],
        "offline": True,
        "layout_model": result.layout_model,
        "layout_port": result.layout_port,
        "layout_weights_sha256": _layout_weights_digest(result),
        "weights_hash_status": (
            "bound_to_local_ocr_policy"
            if result.ocr_policy_payload is not None
            else "not_provided_by_contained_runner"
        ),
    }


def _reconstruction_identity(payload: bytes):
    return hash_content(
        payload,
        domain=HashDomain.canonical_json,
        canonicalization_version=RECONSTRUCTION_JSON_VERSION,
    )


def _validated_source_digest(value: str) -> str:
    if not _HEX_SHA256.fullmatch(value):
        raise ValueError("Marker result source SHA-256 must be lowercase hexadecimal")
    return value


def _read_source_payload(source_path: Path, *, maximum_bytes: int) -> bytes:
    """Read the caller's PDF once through a regular-file, no-follow descriptor."""

    try:
        path_stat = source_path.lstat()
    except FileNotFoundError as exc:
        raise ValueError("Marker source PDF is missing") from exc
    except OSError as exc:
        raise ValueError("Marker source PDF cannot be inspected") from exc
    if not stat.S_ISREG(path_stat.st_mode) or path_stat.st_size <= 0:
        raise ValueError("Marker source PDF must be a non-empty regular file")
    if path_stat.st_size > maximum_bytes:
        raise ValueError("Marker source PDF exceeds the preflight byte limit")
    descriptor = -1
    try:
        descriptor = os.open(
            source_path,
            os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0),
        )
        opened_before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(opened_before.st_mode)
            or (path_stat.st_dev, path_stat.st_ino) != (opened_before.st_dev, opened_before.st_ino)
            or path_stat.st_size != opened_before.st_size
        ):
            raise ValueError("Marker source PDF changed before it could be read")
        with os.fdopen(descriptor, "rb") as stream:
            descriptor = -1
            payload = stream.read(maximum_bytes + 1)
            opened_after = os.fstat(stream.fileno())
    except ValueError:
        raise
    except FileNotFoundError as exc:
        raise ValueError("Marker source PDF is missing") from exc
    except OSError as exc:
        raise ValueError("Marker source PDF could not be read safely") from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    if len(payload) == 0 or len(payload) > maximum_bytes:
        raise ValueError("Marker source PDF exceeds the preflight byte limit")
    if (
        len(payload) != opened_before.st_size
        or (opened_before.st_dev, opened_before.st_ino, opened_before.st_size)
        != (opened_after.st_dev, opened_after.st_ino, opened_after.st_size)
        or (opened_before.st_mtime_ns, opened_before.st_ctime_ns)
        != (opened_after.st_mtime_ns, opened_after.st_ctime_ns)
    ):
        raise ValueError("Marker source PDF changed while being read")
    return payload


def _element_id(page_index: int, block_id: str) -> str:
    value = f"marker:{page_index}:{block_id}"
    if len(value) <= 500:
        return value
    return f"marker:{page_index}:sha256:{hashlib.sha256(block_id.encode()).hexdigest()}"


def _figure_artifact_name(block: MarkerFigureBlock, geometry_valid: bool) -> str:
    prefix = "marker-figure" if geometry_valid else "marker-unlocated-figure"
    return prefix + "-" + block.image_sha256.removeprefix("sha256:")


def _table_boundary_check(elements: list[DocumentElement]) -> bool:
    """Pass only when every retained table exposes stable row and cell boundaries."""

    tables = [element.text for element in elements if element.element_type == ElementType.table]
    for text in tables:
        if not text:
            return False
        rows = [line.strip() for line in text.splitlines() if line.strip()]
        if not rows or any("|" not in row for row in rows):
            return False
        column_counts = {len(row.split("|")) for row in rows}
        if len(column_counts) != 1 or min(column_counts) < 2:
            return False
    return True


def _box_within_page(box: BoundingBox, page_box: BoundingBox) -> bool:
    return (
        box.x0 >= page_box.x0
        and box.y0 >= page_box.y0
        and box.x1 <= page_box.x1
        and box.y1 <= page_box.y1
    )


def _canonical_bbox(box: BoundingBox, page_box: BoundingBox) -> BoundingBox:
    def quantize(value: float) -> float:
        return float(f"{value:.6f}")

    return BoundingBox(
        x0=quantize(box.x0 - page_box.x0),
        y0=quantize(box.y0 - page_box.y0),
        x1=quantize(box.x1 - page_box.x0),
        y1=quantize(box.y1 - page_box.y0),
    )


def _page_geometry(page: MarkerPage, source_digest: str) -> PageGeometry:
    source_box = page.source_page_bbox
    coordinate_space_id = f"marker-pdf-points:{source_digest}:page:{page.page_index}"
    return PageGeometry(
        page_index=page.page_index,
        width=source_box.x1 - source_box.x0,
        height=source_box.y1 - source_box.y0,
        unit=CoordinateUnit.pdf_point,
        rotation_degrees=0,
        source_to_canonical_transform=AffineTransform(
            values=(1, 0, 0, 1, -source_box.x0, -source_box.y0)
        ),
        coordinate_space_id=coordinate_space_id,
        numeric_precision=6,
        media_box=source_box,
    )


def _classify_page(
    page: MarkerPage,
    geometry: PageGeometry,
    document_id: str,
    document_version: str,
    local_ocr_enabled: bool = False,
) -> PageClassification:
    text_blocks = [block for block in page.blocks if isinstance(block, MarkerTextBlock)]
    text = "\n".join(block.text for block in text_blocks)
    character_count = len(text.replace("\n", ""))
    word_count = len(text.split())
    page_area = geometry.width * geometry.height
    figures = [block for block in page.blocks if isinstance(block, MarkerFigureBlock)]
    valid_figure_area = sum(
        (block.source_page_bbox.x1 - block.source_page_bbox.x0)
        * (block.source_page_bbox.y1 - block.source_page_bbox.y0)
        for block in figures
        if _box_within_page(block.source_page_bbox, page.source_page_bbox)
    )
    image_fraction = min(1.0, valid_figure_area / page_area) if page_area else 0.0
    table_present = any(block.marker_block_type == "Table" for block in text_blocks)
    formula_present = any(
        block.marker_block_type in {"Equation", "ChemicalBlock"} for block in text_blocks
    )
    flattened_list_present = any(block.marker_block_type == "ListGroup" for block in text_blocks)
    complex_layout = bool(
        figures or page.table_groups or page.list_groups or table_present or flattened_list_present
    )
    page_class: Literal["born_digital", "scan", "hybrid", "complex_layout", "unsupported"] = (
        "complex_layout"
        if complex_layout
        else ("born_digital" if character_count >= 20 and word_count >= 3 else "scan")
    )
    layout_complexity = min(1.0, len({block.marker_block_type for block in page.blocks}) / 8)
    return PageClassification(
        classification_id=f"classification:{document_id}:{document_version}:{page.page_index}",
        page_index=page.page_index,
        geometry=geometry,
        page_class=page_class,
        signals=PageSignals(
            native_character_count=character_count,
            native_word_count=word_count,
            text_density=character_count / page_area if page_area else 0.0,
            glyph_coverage=1.0 if character_count else 0.0,
            image_coverage=image_fraction,
            layout_complexity=layout_complexity,
            table_likelihood=1.0 if table_present else 0.0,
            formula_likelihood=1.0 if formula_present else 0.0,
            detected_language=None,
            native_ocr_disagreement=None,
        ),
        routes=[
            RouteDecision(
                route=ParseRoute.layout,
                status=RouteStatus.selected,
                component_id=_MARKER_COMPONENT_ID,
                reason=(
                    "Marker 2.0.0 fast JSON output was selected; "
                    + (
                        "selective local OCR was enabled; observed use is recorded in runtime provenance. "
                        if local_ocr_enabled
                        else "OCR was disabled. "
                    )
                    + "No per-block confidence was reported."
                ),
            )
        ],
        warnings=[
            "Character and word counts describe Marker-readable text; glyph completeness was not independently measured."
        ],
    )


def _element_content(
    block: MarkerTextBlock | MarkerFigureBlock | MarkerEmptyBlock,
    *,
    page_index: int,
    linked_caption_ids: set[str],
    caption_text_by_id: dict[str, str],
    geometry_valid: bool,
) -> tuple[ElementType, str, list[str], bool]:
    if isinstance(block, MarkerEmptyBlock):
        return ElementType.paragraph, "", [], True
    if isinstance(block, MarkerFigureBlock):
        if not geometry_valid:
            return (
                ElementType.figure,
                f"Figure image with unavailable source geometry\nImage SHA-256: {block.image_sha256}",
                [
                    "Image is retained as an inert unlocated artifact and is not eligible for image dispatch."
                ],
                False,
            )
        caption = (
            caption_text_by_id.get(block.caption_block_id or "", "")
            if block.caption_block_id in linked_caption_ids
            else ""
        )
        label = {
            "Picture": "Picture",
            "Diagram": "Diagram",
            "Figure": "Figure",
        }[block.marker_block_type]
        text = f"Figure: {caption}" if caption else f"{label} on page {page_index + 1}"
        text += f"\nSource image: {block.image_sha256}"
        return ElementType.figure, text, [], False

    marker_type = block.marker_block_type
    if block.kind == "heading":
        return ElementType.heading, block.text, [], False
    if marker_type == "Caption":
        if block.block_id in linked_caption_ids:
            return ElementType.caption, block.text, [], False
        prefix = "Table caption" if block.table_group_id is not None else "Caption"
        return (
            ElementType.paragraph,
            f"{prefix}: {block.text}",
            [
                "Marker caption has no supported explicit figure or table association and is preserved as labeled text."
            ],
            False,
        )
    if marker_type == "ListGroup":
        return (
            ElementType.paragraph,
            block.text,
            [
                "Marker supplied flattened list HTML without native item records; text is retained "
                "for review without invented item bindings or numbered-reference targets."
            ],
            True,
        )
    if marker_type == "Form":
        return (
            ElementType.paragraph,
            block.text,
            [
                "Marker form text is retained for review without inferred answers, field "
                "bindings, table cells or named-reference targets; original HTML is retained."
            ],
            True,
        )
    if marker_type == "Footnote":
        return (
            ElementType.paragraph,
            f"Footnote: {block.text}",
            ["Marker supplied no footnote target; no footnote_of edge was created."],
            False,
        )
    if marker_type == "Table" and (
        not block.table_structure_supported or not _table_text_has_consistent_boundaries(block.text)
    ):
        return (
            ElementType.paragraph,
            f"Table (row/column boundaries not verified):\n{block.text}",
            [
                "Marker table is preserved as searchable text, but row/cell structure is unsupported or inconsistent; original HTML is retained and requires review."
            ],
            True,
        )
    mapping = {
        "Table": ElementType.table,
        "ListItem": ElementType.list_item,
        "Line": ElementType.line,
        "Equation": ElementType.formula,
        "ChemicalBlock": ElementType.formula,
    }
    return mapping.get(marker_type, ElementType.paragraph), block.text, [], False


def _table_text_has_consistent_boundaries(text: str) -> bool:
    rows = [line.strip() for line in text.splitlines() if line.strip()]
    if not rows or any("|" not in row for row in rows):
        return False
    column_counts = {len(row.split("|")) for row in rows}
    return len(column_counts) == 1 and min(column_counts) >= 2


__all__ = [
    "MarkerPdfReconstructor",
    "MarkerReconstructedDocument",
    "adapt_marker_result",
]
