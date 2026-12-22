"""Strict contracts for contained document reconstruction and projection."""

from __future__ import annotations

import math
from collections import Counter
from datetime import datetime
from enum import StrEnum
from pathlib import PurePosixPath
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from super_rag.corpus.canonical import ContentHash


class DetectedFormat(StrEnum):
    pdf = "pdf"


class PreflightStatus(StrEnum):
    passed = "passed"
    quarantined = "quarantined"
    unsupported = "unsupported"


class SecuritySeverity(StrEnum):
    information = "information"
    warning = "warning"
    prohibited = "prohibited"


class CoordinateUnit(StrEnum):
    pdf_point = "pdf_point"
    pixel = "pixel"


class GeometryStatus(StrEnum):
    available = "available"
    unavailable = "unavailable"
    unreliable = "unreliable"


class ParseRoute(StrEnum):
    native_text = "native_text"
    layout = "layout"
    ocr = "ocr"
    vision = "vision"


class RouteStatus(StrEnum):
    selected = "selected"
    eligible = "eligible"
    unavailable = "unavailable"
    rejected = "rejected"


class ObservationType(StrEnum):
    native_text = "native_text"
    layout = "layout"
    ocr = "ocr"
    vision = "vision"
    human_review = "human_review"


class ElementType(StrEnum):
    heading = "heading"
    paragraph = "paragraph"
    line = "line"
    list_item = "list_item"
    recommendation = "recommendation"
    table = "table"
    table_cell = "table_cell"
    formula = "formula"
    figure = "figure"
    caption = "caption"
    footnote = "footnote"
    reference = "reference"
    code = "code"
    unknown = "unknown"


class ExtractionAssurance(StrEnum):
    unverified = "unverified"
    single_route = "single_route"
    cross_checked = "cross_checked"
    human_reviewed = "human_reviewed"


class CoverageStatus(StrEnum):
    complete = "complete"
    approved_partial = "approved_partial"
    incomplete = "incomplete"


class ReconstructionSecurityStatus(StrEnum):
    passed = "passed"
    quarantine = "quarantine"


class ReconstructionQualityStatus(StrEnum):
    passed = "passed"
    review_required = "review_required"
    quarantine = "quarantine"


class ReviewDecision(StrEnum):
    approved = "approved"
    rejected = "rejected"


class ProjectionSpanKind(StrEnum):
    content = "content"
    exporter_syntax = "exporter_syntax"
    warning = "warning"


class WorkerOperation(StrEnum):
    preflight = "preflight"
    reconstruct = "reconstruct"
    security_probe = "security_probe"
    resource_probe = "resource_probe"


class ResourceProbeKind(StrEnum):
    timeout = "timeout"
    memory = "memory"
    cpu = "cpu"
    crash = "crash"
    output = "output"
    aggregate_output = "aggregate_output"
    open_files = "open_files"


class WorkerStatus(StrEnum):
    completed = "completed"
    quarantined = "quarantined"
    failed = "failed"


class SourceDenialCode(StrEnum):
    non_regular_or_symlink = "non_regular_or_symlink"
    file_size = "file_size"
    wrong_magic = "wrong_magic"


class ComponentDecision(StrEnum):
    approved = "approved"
    unavailable = "unavailable"
    rejected = "rejected"


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class BoundingBox(_Record):
    x0: float
    y0: float
    x1: float
    y1: float

    @model_validator(mode="after")
    def _valid_box(self) -> BoundingBox:
        values = (self.x0, self.y0, self.x1, self.y1)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("bounding-box coordinates must be finite")
        if self.x1 <= self.x0 or self.y1 <= self.y0:
            raise ValueError("bounding boxes require positive width and height")
        return self


class AffineTransform(_Record):
    values: tuple[float, float, float, float, float, float]

    @model_validator(mode="after")
    def _invertible_transform(self) -> AffineTransform:
        if not all(math.isfinite(value) for value in self.values):
            raise ValueError("coordinate transforms must contain finite values")
        a, b, c, d, _, _ = self.values
        if abs(a * d - b * c) < 1e-12:
            raise ValueError("coordinate transforms must be invertible")
        return self

    def apply(self, x: float, y: float) -> tuple[float, float]:
        a, b, c, d, e, f = self.values
        return (a * x + c * y + e, b * x + d * y + f)

    def inverse(self) -> AffineTransform:
        a, b, c, d, e, f = self.values
        determinant = a * d - b * c
        return AffineTransform(
            values=(
                d / determinant,
                -b / determinant,
                -c / determinant,
                a / determinant,
                (c * f - d * e) / determinant,
                (b * e - a * f) / determinant,
            )
        )


class PageGeometry(_Record):
    page_index: int = Field(ge=0)
    page_label: str | None = Field(default=None, max_length=200)
    width: float = Field(gt=0)
    height: float = Field(gt=0)
    unit: CoordinateUnit
    rotation_degrees: Literal[0, 90, 180, 270]
    source_to_canonical_transform: AffineTransform
    coordinate_space_id: str = Field(min_length=1, max_length=500)
    origin: Literal["top_left"] = "top_left"
    numeric_precision: int = Field(ge=0, le=12)
    media_box: BoundingBox | None = None
    crop_box: BoundingBox | None = None
    rendered_width_pixels: int | None = Field(default=None, ge=1)
    rendered_height_pixels: int | None = Field(default=None, ge=1)
    rendered_dpi: int | None = Field(default=None, ge=36, le=1_200)

    @model_validator(mode="after")
    def _render_fields_are_complete(self) -> PageGeometry:
        values = (
            self.rendered_width_pixels,
            self.rendered_height_pixels,
            self.rendered_dpi,
        )
        if any(value is not None for value in values) and not all(
            value is not None for value in values
        ):
            raise ValueError("render dimensions and DPI must be recorded together")
        return self


class ReconstructionLimits(_Record):
    max_file_bytes: int = Field(default=25_000_000, ge=1, le=1_000_000_000)
    max_pages: int = Field(default=500, ge=1, le=100_000)
    max_objects: int = Field(default=1_000_000, ge=1)
    max_page_dimension_points: float = Field(default=20_000, gt=0)
    max_rendered_pixels_per_page: int = Field(default=50_000_000, ge=1)
    max_decompression_ratio: float = Field(default=200.0, ge=1.0)
    max_output_bytes: int = Field(default=64_000_000, ge=1)
    max_output_files: int = Field(default=10_000, ge=1, le=1_000_000)
    # Offline preparation can record a larger, still bounded elapsed window.
    max_wall_seconds: int = Field(default=120, ge=1, le=14_400)
    max_cpu_seconds: int = Field(default=90, ge=1, le=3_600)
    max_memory_bytes: int = Field(default=2_000_000_000, ge=64_000_000)
    max_open_files: int = Field(default=128, ge=16, le=4_096)
    max_subprocesses: int = Field(default=1_024, ge=1, le=4_096)


class SecurityFinding(_Record):
    code: str = Field(min_length=1, max_length=200)
    severity: SecuritySeverity
    detail: str = Field(min_length=1, max_length=4_000)
    object_reference: str | None = Field(default=None, max_length=500)


class SourceAdmissionDenial(_Record):
    schema_version: Literal["super-rag-source-admission-denial.v1"] = (
        "super-rag-source-admission-denial.v1"
    )
    run_id: str = Field(min_length=1, max_length=500)
    code: SourceDenialCode
    byte_size: int | None = Field(default=None, ge=0)
    maximum_bytes: int | None = Field(default=None, ge=1)
    detail: str = Field(min_length=1, max_length=4_000)


class DocumentPreflightRecord(_Record):
    schema_version: Literal["super-rag-document-preflight.v1"] = "super-rag-document-preflight.v1"
    preflight_id: str = Field(min_length=1, max_length=500)
    run_id: str = Field(min_length=1, max_length=500)
    raw_file_hash: ContentHash
    detected_format: DetectedFormat
    byte_size: int = Field(ge=1)
    limits: ReconstructionLimits
    page_count: int = Field(ge=0)
    object_count: int = Field(ge=0)
    maximum_page_width: float | None = Field(default=None, gt=0)
    maximum_page_height: float | None = Field(default=None, gt=0)
    estimated_decompression_ratio: float | None = Field(default=None, ge=0)
    encrypted: bool
    embedded_file_count: int = Field(ge=0)
    active_content_count: int = Field(ge=0)
    external_reference_count: int = Field(ge=0)
    malformed: bool
    status: PreflightStatus
    findings: list[SecurityFinding] = Field(default_factory=list, max_length=100_000)

    @model_validator(mode="after")
    def _security_status_is_consistent(self) -> DocumentPreflightRecord:
        prohibited = any(
            finding.severity == SecuritySeverity.prohibited for finding in self.findings
        )
        exceeds = (
            self.byte_size > self.limits.max_file_bytes
            or self.page_count > self.limits.max_pages
            or self.object_count > self.limits.max_objects
            or (
                self.maximum_page_width is not None
                and self.maximum_page_width > self.limits.max_page_dimension_points
            )
            or (
                self.maximum_page_height is not None
                and self.maximum_page_height > self.limits.max_page_dimension_points
            )
            or (
                self.estimated_decompression_ratio is not None
                and self.estimated_decompression_ratio > self.limits.max_decompression_ratio
            )
        )
        unsafe = (
            prohibited
            or exceeds
            or self.encrypted
            or self.embedded_file_count > 0
            or self.active_content_count > 0
            or self.malformed
        )
        if unsafe and self.status == PreflightStatus.passed:
            raise ValueError("unsafe preflight facts cannot have passed status")
        if not unsafe and self.status == PreflightStatus.quarantined:
            raise ValueError("quarantine requires an unsafe fact or prohibited finding")
        return self


class PageSignals(_Record):
    native_character_count: int = Field(ge=0)
    native_word_count: int = Field(ge=0)
    text_density: float = Field(ge=0)
    glyph_coverage: float = Field(ge=0, le=1)
    image_coverage: float = Field(ge=0, le=1)
    layout_complexity: float = Field(ge=0, le=1)
    table_likelihood: float = Field(ge=0, le=1)
    formula_likelihood: float = Field(ge=0, le=1)
    detected_language: str | None = Field(default=None, max_length=100)
    native_ocr_disagreement: float | None = Field(default=None, ge=0, le=1)


class RouteDecision(_Record):
    route: ParseRoute
    status: RouteStatus
    component_id: str | None = Field(default=None, max_length=500)
    reason: str = Field(min_length=1, max_length=4_000)

    @model_validator(mode="after")
    def _selected_route_has_component(self) -> RouteDecision:
        if self.status in {RouteStatus.selected, RouteStatus.eligible} and not self.component_id:
            raise ValueError("selected or eligible routes require a component")
        return self


class PageClassification(_Record):
    schema_version: Literal["super-rag-page-classification.v1"] = "super-rag-page-classification.v1"
    classification_id: str = Field(min_length=1, max_length=500)
    page_index: int = Field(ge=0)
    geometry: PageGeometry
    page_class: Literal[
        "born_digital",
        "scan",
        "hybrid",
        "complex_layout",
        "unsupported",
    ]
    signals: PageSignals
    routes: list[RouteDecision] = Field(min_length=1, max_length=20)
    warnings: list[str] = Field(default_factory=list, max_length=10_000)

    @model_validator(mode="after")
    def _one_selected_route(self) -> PageClassification:
        if self.page_index != self.geometry.page_index:
            raise ValueError("classification and geometry page indexes differ")
        routes = [item.route for item in self.routes]
        if len(routes) != len(set(routes)):
            raise ValueError("page route decisions must be unique")
        selected = [item for item in self.routes if item.status == RouteStatus.selected]
        if self.page_class != "unsupported" and len(selected) != 1:
            raise ValueError("supported pages require exactly one selected route")
        if self.page_class == "unsupported" and selected:
            raise ValueError("unsupported pages cannot select a route")
        return self


class ParseObservation(_Record):
    schema_version: Literal["super-rag-parse-observation.v1"] = "super-rag-parse-observation.v1"
    observation_id: str = Field(min_length=1, max_length=500)
    document_id: str = Field(min_length=1, max_length=500)
    document_version: str = Field(min_length=1, max_length=500)
    page_index: int = Field(ge=0)
    parser_id: str = Field(min_length=1, max_length=500)
    parser_version_or_model_revision: str = Field(min_length=1, max_length=500)
    parser_specification_hash: ContentHash
    observation_type: ObservationType
    element_type: ElementType
    text: str | None = Field(default=None, max_length=5_000_000)
    bounding_box: BoundingBox | None = None
    coordinate_space_id: str | None = Field(default=None, max_length=500)
    geometry_status: GeometryStatus
    geometry_reason: str | None = Field(default=None, max_length=2_000)
    confidence: float | None = Field(default=None, ge=0, le=1)
    parent_observation_ids: list[str] = Field(default_factory=list, max_length=100_000)
    warnings: list[str] = Field(default_factory=list, max_length=100_000)
    source_crop_artifact: ContentHash | None = None

    @model_validator(mode="after")
    def _geometry_is_explicit(self) -> ParseObservation:
        has_geometry = self.bounding_box is not None and self.coordinate_space_id is not None
        if self.geometry_status == GeometryStatus.available and not has_geometry:
            raise ValueError("available geometry requires a box and coordinate space")
        if self.geometry_status != GeometryStatus.available:
            if self.bounding_box is not None or self.coordinate_space_id is not None:
                raise ValueError("unavailable or unreliable geometry cannot carry a box")
            if not self.geometry_reason:
                raise ValueError("missing or unreliable geometry requires a reason")
        if self.text is None and self.element_type not in {
            ElementType.figure,
            ElementType.table,
        }:
            raise ValueError("text-bearing observation types require text")
        return self


class DocumentElement(_Record):
    element_id: str = Field(min_length=1, max_length=500)
    document_id: str = Field(min_length=1, max_length=500)
    document_version: str = Field(min_length=1, max_length=500)
    page_index: int = Field(ge=0)
    element_type: ElementType
    bounding_box: BoundingBox | None = None
    coordinate_space_id: str | None = Field(default=None, max_length=500)
    geometry_status: GeometryStatus
    geometry_reason: str | None = Field(default=None, max_length=2_000)
    reading_order_index: int | None = Field(default=None, ge=0)
    parent_element_id: str | None = Field(default=None, max_length=500)
    child_element_ids: list[str] = Field(default_factory=list, max_length=100_000)
    selected_observation_id: str | None = Field(default=None, max_length=500)
    alternative_observation_ids: list[str] = Field(default_factory=list, max_length=100_000)
    text: str | None = Field(default=None, max_length=5_000_000)
    extraction_assurance: ExtractionAssurance
    warnings: list[str] = Field(default_factory=list, max_length=100_000)
    language: str | None = Field(default=None, max_length=100)
    section_path: list[str] = Field(default_factory=list, max_length=100)
    requires_review: bool = False

    @model_validator(mode="after")
    def _element_geometry_and_observations(self) -> DocumentElement:
        available = self.geometry_status == GeometryStatus.available
        if available != (self.bounding_box is not None and self.coordinate_space_id is not None):
            raise ValueError("element geometry status, box, and coordinate space disagree")
        if not available and not self.geometry_reason:
            raise ValueError("missing or unreliable element geometry requires a reason")
        if self.selected_observation_id in self.alternative_observation_ids:
            raise ValueError("selected observation cannot also be an alternative")
        if self.extraction_assurance != ExtractionAssurance.unverified:
            if self.selected_observation_id is None:
                raise ValueError("assured elements require a selected observation")
        if self.requires_review and self.extraction_assurance == ExtractionAssurance.human_reviewed:
            raise ValueError("human-reviewed elements cannot remain marked for review")
        return self


class ReadingOrderEdge(_Record):
    from_element_id: str = Field(min_length=1, max_length=500)
    to_element_id: str = Field(min_length=1, max_length=500)
    relation: Literal["next", "continuation", "caption_of", "footnote_of"]

    @model_validator(mode="after")
    def _not_self_loop(self) -> ReadingOrderEdge:
        if self.from_element_id == self.to_element_id:
            raise ValueError("reading-order edges cannot be self loops")
        return self


class TableCell(_Record):
    cell_id: str = Field(min_length=1, max_length=500)
    row_index: int = Field(ge=0)
    column_index: int = Field(ge=0)
    row_span: int = Field(default=1, ge=1)
    column_span: int = Field(default=1, ge=1)
    text: str = Field(max_length=1_000_000)
    element_id: str = Field(min_length=1, max_length=500)
    is_header: bool = False
    unit: str | None = Field(default=None, max_length=200)


class TableStructure(_Record):
    table_id: str = Field(min_length=1, max_length=500)
    page_index: int = Field(ge=0)
    element_id: str = Field(min_length=1, max_length=500)
    row_count: int = Field(ge=1)
    column_count: int = Field(ge=1)
    cells: list[TableCell] = Field(min_length=1, max_length=1_000_000)
    caption_element_id: str | None = Field(default=None, max_length=500)
    footnote_element_ids: list[str] = Field(default_factory=list, max_length=10_000)
    warnings: list[str] = Field(default_factory=list, max_length=10_000)

    @model_validator(mode="after")
    def _cells_fit_without_overlap(self) -> TableStructure:
        occupied: dict[tuple[int, int], str] = {}
        ids = [cell.cell_id for cell in self.cells]
        if len(ids) != len(set(ids)):
            raise ValueError("table cell IDs must be unique")
        for cell in self.cells:
            if cell.row_index + cell.row_span > self.row_count:
                raise ValueError("table cell row span exceeds the table")
            if cell.column_index + cell.column_span > self.column_count:
                raise ValueError("table cell column span exceeds the table")
            for row in range(cell.row_index, cell.row_index + cell.row_span):
                for column in range(cell.column_index, cell.column_index + cell.column_span):
                    position = (row, column)
                    if position in occupied:
                        raise ValueError(
                            f"table cells {occupied[position]!r} and {cell.cell_id!r} overlap"
                        )
                    occupied[position] = cell.cell_id
        return self


class FormulaRecord(_Record):
    formula_id: str = Field(min_length=1, max_length=500)
    page_index: int = Field(ge=0)
    element_id: str = Field(min_length=1, max_length=500)
    source_image_artifact: ContentHash | None = None
    source_text: str | None = Field(default=None, max_length=1_000_000)
    normalized_markup: str | None = Field(default=None, max_length=1_000_000)
    markup_format: Literal["latex", "mathml", "plain"] | None = None
    assurance: ExtractionAssurance
    warnings: list[str] = Field(default_factory=list, max_length=10_000)

    @model_validator(mode="after")
    def _formula_has_a_representation(self) -> FormulaRecord:
        if self.source_image_artifact is None and self.source_text is None:
            raise ValueError("formula records require a source image or source text")
        if (self.normalized_markup is None) != (self.markup_format is None):
            raise ValueError("normalized formula markup requires its format")
        return self


class DocumentPage(_Record):
    page_index: int = Field(ge=0)
    geometry: PageGeometry
    classification_id: str = Field(min_length=1, max_length=500)
    element_ids: list[str] = Field(default_factory=list, max_length=1_000_000)
    warnings: list[str] = Field(default_factory=list, max_length=100_000)

    @model_validator(mode="after")
    def _page_matches_geometry(self) -> DocumentPage:
        if self.page_index != self.geometry.page_index:
            raise ValueError("page and geometry indexes differ")
        return self


class DocumentIR(_Record):
    schema_version: Literal["super-rag-document-ir.v1"] = "super-rag-document-ir.v1"
    document_id: str = Field(min_length=1, max_length=500)
    document_version: str = Field(min_length=1, max_length=500)
    raw_file_hash: ContentHash
    preflight_id: str = Field(min_length=1, max_length=500)
    pages: list[DocumentPage] = Field(min_length=1, max_length=100_000)
    elements: list[DocumentElement] = Field(default_factory=list, max_length=10_000_000)
    reading_order: list[ReadingOrderEdge] = Field(default_factory=list, max_length=10_000_000)
    tables: list[TableStructure] = Field(default_factory=list, max_length=1_000_000)
    formulas: list[FormulaRecord] = Field(default_factory=list, max_length=1_000_000)
    warnings: list[str] = Field(default_factory=list, max_length=100_000)

    @model_validator(mode="after")
    def _references_and_geometry_are_valid(self) -> DocumentIR:
        page_indexes = [page.page_index for page in self.pages]
        if page_indexes != list(range(len(self.pages))):
            raise ValueError("DocumentIR pages must be consecutive from zero")
        page_map = {page.page_index: page for page in self.pages}
        element_ids = [element.element_id for element in self.elements]
        if len(element_ids) != len(set(element_ids)):
            raise ValueError("DocumentIR element IDs must be unique")
        elements = {element.element_id: element for element in self.elements}
        observation_ids: list[str] = []
        for element in self.elements:
            if element.document_id != self.document_id or (
                element.document_version != self.document_version
            ):
                raise ValueError("DocumentIR elements must share document identity")
            if element.page_index not in page_map:
                raise ValueError("DocumentIR element references an unknown page")
            if element.parent_element_id and element.parent_element_id not in elements:
                raise ValueError("DocumentIR element has an unknown parent")
            if any(child not in elements for child in element.child_element_ids):
                raise ValueError("DocumentIR element has an unknown child")
            if len(element.child_element_ids) != len(set(element.child_element_ids)):
                raise ValueError("DocumentIR child element IDs must be unique")
            if element.element_id == element.parent_element_id or (
                element.element_id in element.child_element_ids
            ):
                raise ValueError("DocumentIR hierarchy cannot contain a self reference")
            observation_ids.extend(element.alternative_observation_ids)
            if element.selected_observation_id:
                observation_ids.append(element.selected_observation_id)
            if element.bounding_box is not None:
                geometry = page_map[element.page_index].geometry
                box = element.bounding_box
                if box.x0 < 0 or box.y0 < 0 or box.x1 > geometry.width or box.y1 > geometry.height:
                    raise ValueError("element bounding box falls outside its page")
                if element.coordinate_space_id != geometry.coordinate_space_id:
                    raise ValueError("element and page coordinate spaces differ")
        hierarchy_edges: list[tuple[str, str]] = []
        for element in self.elements:
            if element.parent_element_id:
                parent = elements[element.parent_element_id]
                if element.element_id not in parent.child_element_ids:
                    raise ValueError("DocumentIR parent and child references are not reciprocal")
                if parent.page_index != element.page_index:
                    raise ValueError("DocumentIR hierarchy cannot cross pages")
                hierarchy_edges.append((parent.element_id, element.element_id))
            for child_id in element.child_element_ids:
                if elements[child_id].parent_element_id != element.element_id:
                    raise ValueError("DocumentIR parent and child references are not reciprocal")
        _reject_directed_cycles(element_ids, hierarchy_edges, label="element hierarchy")
        for page in self.pages:
            if any(element_id not in elements for element_id in page.element_ids):
                raise ValueError("page references an unknown element")
            if len(page.element_ids) != len(set(page.element_ids)):
                raise ValueError("page element IDs must be unique")
            if any(
                elements[element_id].page_index != page.page_index
                for element_id in page.element_ids
            ):
                raise ValueError("page references an element from a different page")
        page_element_ids = [element_id for page in self.pages for element_id in page.element_ids]
        if len(page_element_ids) != len(set(page_element_ids)) or set(page_element_ids) != set(
            element_ids
        ):
            raise ValueError("every DocumentIR element must belong to exactly one page")
        table_caption_sources: set[str] = set()
        captioned_tables: set[str] = set()
        for edge in self.reading_order:
            if edge.from_element_id not in elements or edge.to_element_id not in elements:
                raise ValueError("reading-order edge references an unknown element")
            source = elements[edge.from_element_id]
            target = elements[edge.to_element_id]
            if edge.relation == "next" and source.page_index != target.page_index:
                raise ValueError("next reading-order edges cannot cross pages")
            if edge.relation == "caption_of" and (
                source.element_type != ElementType.caption
                or target.element_type not in {ElementType.figure, ElementType.table}
            ):
                raise ValueError("caption_of edges must bind a caption to a figure or table")
            if edge.relation == "caption_of" and target.element_type == ElementType.table:
                if source.page_index != target.page_index:
                    raise ValueError("table caption relationships cannot cross pages")
                if (
                    source.element_id in table_caption_sources
                    or target.element_id in captioned_tables
                ):
                    raise ValueError("table caption relationships must be one-to-one")
                table_caption_sources.add(source.element_id)
                captioned_tables.add(target.element_id)
            if edge.relation == "footnote_of" and source.element_type != ElementType.footnote:
                raise ValueError("footnote_of edges must originate from a footnote")
        _reject_directed_cycles(
            element_ids,
            [
                (edge.from_element_id, edge.to_element_id)
                for edge in self.reading_order
                if edge.relation in {"next", "continuation"}
            ],
            label="reading order",
        )
        for table in self.tables:
            if table.element_id not in elements:
                raise ValueError("table references an unknown element")
            if (
                elements[table.element_id].element_type != ElementType.table
                or elements[table.element_id].page_index != table.page_index
            ):
                raise ValueError("table structure does not bind its table element and page")
            related = [cell.element_id for cell in table.cells]
            if any(item not in elements for item in related):
                raise ValueError("table cell references an unknown element")
            if any(
                elements[item].element_type != ElementType.table_cell
                or elements[item].parent_element_id != table.element_id
                for item in related
            ):
                raise ValueError("table cells do not bind to their structured table parent")
        for formula in self.formulas:
            if formula.element_id not in elements:
                raise ValueError("formula references an unknown element")
            if (
                elements[formula.element_id].element_type != ElementType.formula
                or elements[formula.element_id].page_index != formula.page_index
            ):
                raise ValueError("formula does not bind its formula element and page")
        return self


class ProjectionMapping(_Record):
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    kind: ProjectionSpanKind
    element_ids: list[str] = Field(default_factory=list, max_length=100_000)
    source_region_ids: list[str] = Field(default_factory=list, max_length=100_000)

    @model_validator(mode="after")
    def _span_is_coherent(self) -> ProjectionMapping:
        if self.end <= self.start:
            raise ValueError("projection spans require end after start")
        if self.kind == ProjectionSpanKind.content and not self.element_ids:
            raise ValueError("content spans require source elements")
        if self.kind != ProjectionSpanKind.content and self.element_ids:
            raise ValueError("exporter and warning spans cannot masquerade as source content")
        if len(self.element_ids) != len(set(self.element_ids)):
            raise ValueError("projection element IDs must be unique within a span")
        if len(self.source_region_ids) != len(set(self.source_region_ids)):
            raise ValueError("projection source region IDs must be unique within a span")
        return self


class MarkdownProjectionRecord(_Record):
    schema_version: Literal["super-rag-markdown-projection.v1"] = "super-rag-markdown-projection.v1"
    projection_id: str = Field(min_length=1, max_length=500)
    document_ir_hash: ContentHash
    generator_specification_hash: ContentHash
    markdown_hash: ContentHash
    markdown_character_count: int = Field(ge=0)
    mappings: list[ProjectionMapping] = Field(default_factory=list, max_length=10_000_000)
    projection_warnings: list[str] = Field(default_factory=list, max_length=100_000)

    @model_validator(mode="after")
    def _mappings_cover_exact_projection(self) -> MarkdownProjectionRecord:
        cursor = 0
        for mapping in self.mappings:
            if mapping.start != cursor:
                raise ValueError("projection mappings must be ordered and gap free")
            cursor = mapping.end
        if cursor != self.markdown_character_count:
            raise ValueError("projection mappings must cover the complete Markdown")
        return self


class ReconstructionQualityMetrics(_Record):
    included_page_fraction: float = Field(ge=0, le=1)
    mapped_content_fraction: float = Field(ge=0, le=1)
    elements_with_geometry_fraction: float = Field(ge=0, le=1)
    cross_checked_sensitive_fraction: float = Field(ge=0, le=1)
    unresolved_disagreement_count: int = Field(ge=0)
    projection_round_trip_passed: bool
    reading_order_acyclic: bool
    table_topology_passed: bool
    formula_binding_passed: bool
    page_completeness_passed: bool
    hierarchy_passed: bool
    figure_caption_association_passed: bool
    footnote_binding_passed: bool
    minimum_selected_text_confidence: float = Field(ge=0, le=1)


class DocumentReconstructionRecord(_Record):
    schema_version: Literal["super-rag-document-reconstruction.v1"] = (
        "super-rag-document-reconstruction.v1"
    )
    reconstruction_id: str = Field(min_length=1, max_length=500)
    document_id: str = Field(min_length=1, max_length=500)
    document_version: str = Field(min_length=1, max_length=500)
    raw_file_hash: ContentHash
    preflight_record_hash: ContentHash
    component_registry_hash: ContentHash
    marker_native_artifact_hash: ContentHash | None = None
    marker_visual_page_reviews_hash: ContentHash | None = None
    marker_provider_records_hash: ContentHash | None = None
    page_classification_hashes: list[ContentHash] = Field(default_factory=list, max_length=100_000)
    parse_observation_hashes: list[ContentHash] = Field(default_factory=list, max_length=10_000_000)
    document_ir_hash: ContentHash | None = None
    projection_hashes: list[ContentHash] = Field(default_factory=list, max_length=100)
    review_record_hashes: list[ContentHash] = Field(default_factory=list, max_length=100_000)
    included_page_indexes: list[int] = Field(default_factory=list, max_length=100_000)
    excluded_page_indexes: list[int] = Field(default_factory=list, max_length=100_000)
    prohibited_claim_scopes: list[str] = Field(default_factory=list, max_length=10_000)
    coverage_status: CoverageStatus
    security_status: ReconstructionSecurityStatus
    quality_status: ReconstructionQualityStatus
    minimum_extraction_assurance: ExtractionAssurance
    quality_metrics: ReconstructionQualityMetrics | None = None
    publication_eligible: bool
    reasons: list[str] = Field(default_factory=list, max_length=100_000)

    @model_serializer(mode="wrap")
    def _omit_absent_marker_identity(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        # Historical reconstruction identities must retain their exact byte shape.
        result = handler(self)
        if self.marker_native_artifact_hash is None:
            result.pop("marker_native_artifact_hash", None)
        if self.marker_visual_page_reviews_hash is None:
            result.pop("marker_visual_page_reviews_hash", None)
        if self.marker_provider_records_hash is None:
            result.pop("marker_provider_records_hash", None)
        return result

    @model_validator(mode="after")
    def _decision_is_authoritative(self) -> DocumentReconstructionRecord:
        for label, identities in (
            ("page classifications", self.page_classification_hashes),
            ("parse observations", self.parse_observation_hashes),
            ("projections", self.projection_hashes),
            ("review records", self.review_record_hashes),
        ):
            if len(identities) != len(set(identities)):
                raise ValueError(f"{label} cannot contain duplicate artifacts")
        included = set(self.included_page_indexes)
        excluded = set(self.excluded_page_indexes)
        if included & excluded:
            raise ValueError("included and excluded pages must be disjoint")
        if len(included) != len(self.included_page_indexes) or len(excluded) != len(
            self.excluded_page_indexes
        ):
            raise ValueError("page index lists cannot contain duplicates")
        all_pages = sorted(included | excluded)
        if all_pages and all_pages != list(range(max(all_pages) + 1)):
            raise ValueError("included and excluded pages must account for every page")
        if self.coverage_status == CoverageStatus.complete and excluded:
            raise ValueError("complete reconstruction cannot exclude pages")
        if self.coverage_status == CoverageStatus.approved_partial:
            has_unresolved_elements = bool(
                self.quality_metrics and self.quality_metrics.unresolved_disagreement_count
            )
            if (not excluded and not has_unresolved_elements) or not self.prohibited_claim_scopes:
                raise ValueError(
                    "approved partial reconstruction requires exclusions and prohibited scopes"
                )
        if self.security_status == ReconstructionSecurityStatus.passed:
            page_count = len(included | excluded)
            if len(self.page_classification_hashes) != page_count:
                raise ValueError(
                    "security-passed reconstruction requires one classification per page"
                )
            if (
                not self.parse_observation_hashes
                or self.document_ir_hash is None
                or len(self.projection_hashes) != 2
            ):
                raise ValueError(
                    "security-passed reconstruction requires observations, DocumentIR, "
                    "Markdown, and projection artifacts"
                )
        if self.quality_status == ReconstructionQualityStatus.passed:
            if self.quality_metrics is None:
                raise ValueError("quality-passed reconstruction requires quality metrics")
            metrics = self.quality_metrics
            if (
                (
                    metrics.unresolved_disagreement_count
                    and self.coverage_status != CoverageStatus.approved_partial
                )
                or not metrics.projection_round_trip_passed
                or not metrics.reading_order_acyclic
                or not metrics.table_topology_passed
                or not metrics.formula_binding_passed
                or not metrics.page_completeness_passed
                or not metrics.hierarchy_passed
                or not metrics.figure_caption_association_passed
                or not metrics.footnote_binding_passed
                or metrics.minimum_selected_text_confidence < 0.85
                or metrics.mapped_content_fraction != 1.0
            ):
                raise ValueError("quality-passed reconstruction has an unresolved quality gate")
            if self.minimum_extraction_assurance == ExtractionAssurance.unverified:
                raise ValueError("quality-passed reconstruction cannot be unverified")
            if not self.included_page_indexes:
                raise ValueError("quality-passed reconstruction requires included pages")
        eligible = (
            self.security_status == ReconstructionSecurityStatus.passed
            and self.quality_status == ReconstructionQualityStatus.passed
            and self.coverage_status in {CoverageStatus.complete, CoverageStatus.approved_partial}
            and self.document_ir_hash is not None
            and bool(self.projection_hashes)
            and self.quality_metrics is not None
        )
        if self.publication_eligible != eligible:
            raise ValueError("publication eligibility does not match reconstruction gates")
        if not eligible and not self.reasons:
            raise ValueError("ineligible reconstruction requires an explicit reason")
        return self


class HumanReviewCorrection(_Record):
    element_id: str = Field(min_length=1, max_length=500)
    original_text: str = Field(max_length=5_000_000)
    corrected_text: str = Field(min_length=1, max_length=5_000_000)
    reason: str = Field(min_length=1, max_length=8_000)

    @model_validator(mode="after")
    def _actually_changes_text(self) -> HumanReviewCorrection:
        if self.original_text == self.corrected_text:
            raise ValueError("human-review corrections must change the text")
        return self


class HumanReviewRecord(_Record):
    schema_version: Literal["super-rag-reconstruction-review.v1"] = (
        "super-rag-reconstruction-review.v1"
    )
    review_id: str = Field(min_length=1, max_length=500)
    reconstruction_hash: ContentHash
    reviewer_reference: str = Field(min_length=1, max_length=500)
    decision: ReviewDecision
    reason: str = Field(min_length=1, max_length=8_000)
    reviewed_element_ids: list[str] = Field(default_factory=list, max_length=1_000_000)
    corrections: list[HumanReviewCorrection] = Field(default_factory=list, max_length=1_000_000)
    reviewed_at: str = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def _decision_has_complete_evidence(self) -> HumanReviewRecord:
        if not self.reviewed_element_ids:
            raise ValueError("review decisions require explicitly reviewed elements")
        if len(self.reviewed_element_ids) != len(set(self.reviewed_element_ids)):
            raise ValueError("reviewed element IDs must be unique")
        correction_ids = [item.element_id for item in self.corrections]
        if len(correction_ids) != len(set(correction_ids)):
            raise ValueError("review corrections must reference unique elements")
        if not set(correction_ids).issubset(self.reviewed_element_ids):
            raise ValueError("review corrections require an explicitly reviewed element")
        if self.decision == ReviewDecision.rejected and self.corrections:
            raise ValueError("rejected reviews cannot publish corrections")
        try:
            timestamp = datetime.fromisoformat(self.reviewed_at.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("reviewed_at must be an RFC 3339 timestamp") from exc
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("reviewed_at must include an explicit timezone")
        return self


class ComponentDependency(_Record):
    dependency_path: str = Field(min_length=1, max_length=4_000)
    file_hash: ContentHash | None = None
    linked_from_paths: list[str] = Field(default_factory=list, max_length=10_000)
    resolution_status: Literal["resolved", "system_provided", "unresolved"]

    @model_validator(mode="after")
    def _resolution_has_exact_identity(self) -> ComponentDependency:
        if self.resolution_status == "resolved" and self.file_hash is None:
            raise ValueError("resolved component dependencies require an exact file hash")
        if self.resolution_status == "unresolved" and self.file_hash is not None:
            raise ValueError("unresolved component dependencies cannot carry an invented hash")
        return self


class ComponentCandidate(_Record):
    schema_version: Literal["super-rag-component-candidate.v1"] = "super-rag-component-candidate.v1"
    component_id: str = Field(min_length=1, max_length=500)
    component_kind: Literal["native_pdf", "renderer", "ocr", "layout", "vision"]
    name: str = Field(min_length=1, max_length=300)
    version: str = Field(min_length=1, max_length=300)
    source_url: str = Field(min_length=1, max_length=4_000)
    source_revision: str = Field(min_length=1, max_length=500)
    licence_id: str = Field(min_length=1, max_length=200)
    executable_path: str | None = Field(default=None, max_length=4_000)
    executable_hash: ContentHash | None = None
    weight_format: str | None = Field(default=None, max_length=200)
    weight_hashes: list[ContentHash] = Field(default_factory=list, max_length=10_000)
    dependency_inventory: list[ComponentDependency] = Field(
        default_factory=list, max_length=100_000
    )
    dependency_inventory_hash: ContentHash
    no_fee: bool
    remote_code_required: bool
    runtime_network_required: bool
    install_hooks_reviewed: bool
    vulnerability_decision: str = Field(min_length=1, max_length=4_000)
    resource_profile: str = Field(min_length=1, max_length=4_000)
    decision: ComponentDecision
    decision_reason: str = Field(min_length=1, max_length=4_000)

    @model_validator(mode="after")
    def _approved_component_is_local_and_pinned(self) -> ComponentCandidate:
        if self.decision == ComponentDecision.approved:
            if not self.no_fee or self.remote_code_required or self.runtime_network_required:
                raise ValueError("approved components must be no-fee, local, and offline")
            if not self.executable_path or self.executable_hash is None:
                raise ValueError("approved executable components require a path and hash")
            if not self.install_hooks_reviewed:
                raise ValueError("approved components require install-hook review")
            if not self.dependency_inventory:
                raise ValueError("approved components require their recorded dependency tree")
            if any(
                dependency.resolution_status == "unresolved"
                for dependency in self.dependency_inventory
            ):
                raise ValueError("approved components cannot have unresolved linked dependencies")
        return self


class WorkerRequest(_Record):
    schema_version: Literal["super-rag-worker-request.v1"] = "super-rag-worker-request.v1"
    operation: WorkerOperation
    run_id: str = Field(min_length=1, max_length=500)
    document_id: str = Field(min_length=1, max_length=500)
    document_version: str = Field(min_length=1, max_length=500)
    input_relative_path: str = Field(min_length=1, max_length=1_000)
    output_relative_path: str = Field(min_length=1, max_length=1_000)
    limits: ReconstructionLimits = Field(default_factory=ReconstructionLimits)
    components: list[ComponentCandidate] = Field(default_factory=list, max_length=100)
    allow_http_link_annotations: bool = False
    native_layout_cross_check: bool = False
    probe_forbidden_path: str | None = Field(default=None, max_length=4_000)
    resource_probe_kind: ResourceProbeKind | None = None

    @model_validator(mode="after")
    def _paths_are_confined(self) -> WorkerRequest:
        for field in (self.input_relative_path, self.output_relative_path):
            path = PurePosixPath(field)
            if path.is_absolute() or ".." in path.parts or "." in path.parts:
                raise ValueError("worker paths must be confined relative paths")
        if self.operation != WorkerOperation.security_probe and self.probe_forbidden_path:
            raise ValueError("forbidden-path probes are valid only for security self-tests")
        if (self.operation == WorkerOperation.resource_probe) != (
            self.resource_probe_kind is not None
        ):
            raise ValueError("resource probes require exactly one resource-probe kind")
        component_ids = [component.component_id for component in self.components]
        if len(component_ids) != len(set(component_ids)):
            raise ValueError("worker component IDs must be unique")
        return self


class WorkerArtifact(_Record):
    name: str = Field(min_length=1, max_length=500)
    relative_path: str = Field(min_length=1, max_length=1_000)
    identity: ContentHash
    byte_size: int = Field(ge=0)

    @model_validator(mode="after")
    def _artifact_path_is_confined(self) -> WorkerArtifact:
        path = PurePosixPath(self.relative_path)
        if path.is_absolute() or ".." in path.parts or "." in path.parts:
            raise ValueError("worker artifact paths must be confined")
        return self


class ContainmentReport(_Record):
    schema_version: Literal["super-rag-containment-report.v1"] = "super-rag-containment-report.v1"
    sandbox_implementation: str = Field(min_length=1, max_length=500)
    network_denied: bool
    credentials_scrubbed: bool
    input_write_denied: bool
    filesystem_confined: bool
    cpu_limit_applied: bool
    memory_limit_applied: bool
    file_size_limit_applied: bool
    open_file_limit_applied: bool
    subprocess_limit_applied: bool
    wall_timeout_applied: bool

    @model_validator(mode="after")
    def _all_controls_are_required(self) -> ContainmentReport:
        controls = [
            self.network_denied,
            self.credentials_scrubbed,
            self.input_write_denied,
            self.filesystem_confined,
            self.cpu_limit_applied,
            self.memory_limit_applied,
            self.file_size_limit_applied,
            self.open_file_limit_applied,
            self.subprocess_limit_applied,
            self.wall_timeout_applied,
        ]
        if not all(controls):
            raise ValueError("contained reconstruction requires every declared control")
        return self


class WorkerResult(_Record):
    schema_version: Literal["super-rag-worker-result.v1"] = "super-rag-worker-result.v1"
    run_id: str = Field(min_length=1, max_length=500)
    operation: WorkerOperation
    status: WorkerStatus
    artifacts: list[WorkerArtifact] = Field(default_factory=list, max_length=100_000)
    reason_codes: list[str] = Field(default_factory=list, max_length=100_000)
    diagnostic_messages: list[str] = Field(default_factory=list, max_length=100_000)
    network_probe_denied: bool | None = None
    forbidden_path_probe_denied: bool | None = None
    input_write_probe_denied: bool | None = None
    outside_write_probe_denied: bool | None = None
    credential_probe_denied: bool | None = None

    @model_validator(mode="after")
    def _result_matches_operation(self) -> WorkerResult:
        names = [artifact.name for artifact in self.artifacts]
        if len(names) != len(set(names)):
            raise ValueError("worker artifact names must be unique")
        paths = [artifact.relative_path for artifact in self.artifacts]
        if len(paths) != len(set(paths)):
            raise ValueError("worker artifact paths must be unique")
        if self.status != WorkerStatus.completed and not self.reason_codes:
            raise ValueError("non-completed worker result requires reason codes")
        if self.operation == WorkerOperation.security_probe:
            if (
                self.network_probe_denied is None
                or self.forbidden_path_probe_denied is None
                or self.input_write_probe_denied is None
                or self.outside_write_probe_denied is None
                or self.credential_probe_denied is None
            ):
                raise ValueError("security probes require network, path, and input-write results")
        return self


class ReconstructionBundleManifest(_Record):
    schema_version: Literal["super-rag-reconstruction-bundle.v1"] = (
        "super-rag-reconstruction-bundle.v1"
    )
    run_id: str = Field(min_length=1, max_length=500)
    containment: ContainmentReport
    raw_file_hash: ContentHash
    preflight_artifact: ContentHash
    page_classification_artifacts: list[ContentHash] = Field(
        default_factory=list, max_length=100_000
    )
    observation_artifacts: list[ContentHash] = Field(default_factory=list, max_length=10_000_000)
    document_ir_artifact: ContentHash | None = None
    markdown_artifact: ContentHash | None = None
    projection_artifact: ContentHash | None = None
    reconstruction_artifact: ContentHash
    component_registry_artifact: ContentHash
    imported_worker_artifacts: list[ContentHash] = Field(default_factory=list, max_length=100_000)


def _reject_directed_cycles(
    node_ids: list[str],
    edges: list[tuple[str, str]],
    *,
    label: str,
) -> None:
    adjacency: dict[str, list[str]] = {node_id: [] for node_id in node_ids}
    indegree = Counter({node_id: 0 for node_id in node_ids})
    for source, target in edges:
        adjacency[source].append(target)
        indegree[target] += 1
    ready = [node_id for node_id in node_ids if indegree[node_id] == 0]
    seen = 0
    while ready:
        node = ready.pop()
        seen += 1
        for target in adjacency[node]:
            indegree[target] -= 1
            if indegree[target] == 0:
                ready.append(target)
    if seen != len(node_ids):
        raise ValueError(f"{label} contains a cycle")


__all__ = [
    "AffineTransform",
    "BoundingBox",
    "ComponentCandidate",
    "ComponentDecision",
    "ContainmentReport",
    "CoordinateUnit",
    "CoverageStatus",
    "DetectedFormat",
    "DocumentElement",
    "DocumentIR",
    "DocumentPage",
    "DocumentPreflightRecord",
    "DocumentReconstructionRecord",
    "ElementType",
    "ExtractionAssurance",
    "FormulaRecord",
    "GeometryStatus",
    "HumanReviewRecord",
    "MarkdownProjectionRecord",
    "ObservationType",
    "PageClassification",
    "PageGeometry",
    "PageSignals",
    "ParseObservation",
    "ParseRoute",
    "PreflightStatus",
    "ProjectionMapping",
    "ProjectionSpanKind",
    "ReadingOrderEdge",
    "ReconstructionBundleManifest",
    "ReconstructionLimits",
    "ReconstructionQualityMetrics",
    "ReconstructionQualityStatus",
    "ReconstructionSecurityStatus",
    "ReviewDecision",
    "RouteDecision",
    "RouteStatus",
    "SecurityFinding",
    "SecuritySeverity",
    "TableCell",
    "TableStructure",
    "WorkerArtifact",
    "WorkerOperation",
    "WorkerRequest",
    "WorkerResult",
    "WorkerStatus",
]
