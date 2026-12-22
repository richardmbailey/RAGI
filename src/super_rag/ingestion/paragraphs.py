"""Deterministic logical paragraphs derived from authenticated DocumentIR layout."""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping, Sequence
from enum import StrEnum
from itertools import pairwise
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.corpus.canonical import HashDomain, hash_content
from super_rag.ingestion.contracts import (
    DocumentElement,
    DocumentIR,
    ElementType,
    PageGeometry,
)
from super_rag.ingestion.heading_scope import HEADING_SCOPE_VERSION, derive_heading_scope
from super_rag.ingestion.reading_order import (
    in_page_margin,
    is_marginal_page_number,
    ordered_elements,
    prose_neighbours,
)
from super_rag.ingestion.serialization import (
    RECONSTRUCTION_JSON_VERSION,
    reconstruction_json_bytes,
)
from super_rag.retrieval.contracts import canonical_digest, text_digest
from super_rag.text_mapping import (
    SourceTextRange,
    TextMappingOperation,
    TextMappingSegment,
    should_remove_visual_line_hyphen,
    validate_text_mapping,
)

PARAGRAPH_RECONSTRUCTION_V3_VERSION = "super-rag-logical-paragraphs.v3"
PARAGRAPH_RECONSTRUCTION_V4_VERSION = "super-rag-logical-paragraphs.v4"
PARAGRAPH_RECONSTRUCTION_VERSION = "super-rag-logical-paragraphs.v5"
_PROSE_ELEMENT_TYPES = frozenset(
    {ElementType.paragraph, ElementType.recommendation, ElementType.list_item}
)


class ParagraphBoundaryReason(StrEnum):
    compatible_line_wrap = "compatible_line_wrap"
    vertical_gap = "vertical_gap"
    indentation = "indentation"
    list_item_boundary = "list_item_boundary"
    modality_boundary = "modality_boundary"
    review_required_gap = "review_required_gap"
    section_boundary = "section_boundary"
    column_boundary = "column_boundary"
    page_boundary = "page_boundary"
    explicit_cross_page_continuation = "explicit_cross_page_continuation"
    missing_geometry = "missing_geometry"
    ambiguous_reading_order = "ambiguous_reading_order"
    terminal_short_line = "terminal_short_line"
    repeated_marginal_gap = "repeated_marginal_gap"
    excluded_element_gap = "excluded_element_gap"


class ParagraphBoundaryAssurance(StrEnum):
    strong = "strong"
    conservative = "conservative"


class ParagraphExclusionReason(StrEnum):
    non_prose_modality = "non_prose_modality"
    empty_text = "empty_text"
    review_required = "review_required"
    repeated_marginal = "repeated_marginal"
    page_number = "page_number"


class ParagraphExclusionDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    element_id: str = Field(min_length=1, max_length=500)
    reason: ParagraphExclusionReason
    assurance: ParagraphBoundaryAssurance
    algorithm_version: str = PARAGRAPH_RECONSTRUCTION_VERSION


class ParagraphBoundaryDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    left_element_id: str = Field(min_length=1, max_length=500)
    right_element_id: str = Field(min_length=1, max_length=500)
    joined: bool
    reason: ParagraphBoundaryReason
    assurance: ParagraphBoundaryAssurance
    algorithm_version: str = PARAGRAPH_RECONSTRUCTION_VERSION

    @model_validator(mode="after")
    def _joined_reason_is_compatible(self) -> ParagraphBoundaryDecision:
        joined_reasons = {
            ParagraphBoundaryReason.compatible_line_wrap,
            ParagraphBoundaryReason.explicit_cross_page_continuation,
        }
        if self.joined != (self.reason in joined_reasons):
            raise ValueError("paragraph boundary join state differs from its reason")
        return self


class LogicalParagraphSourceBinding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    element_id: str = Field(min_length=1, max_length=500)
    source_leaf_id: str = Field(min_length=1, max_length=500)
    page_index: int = Field(ge=0)
    region_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    text_length: int = Field(gt=0)


class LogicalParagraph(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    paragraph_id: str = Field(min_length=1, max_length=500)
    document_id: str = Field(min_length=1, max_length=500)
    text: str = Field(min_length=1, max_length=5_000_000)
    content_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    element_ids: tuple[str, ...] = Field(min_length=1, max_length=100_000)
    source_leaf_ids: tuple[str, ...] = Field(min_length=1, max_length=100_000)
    source_bindings: tuple[LogicalParagraphSourceBinding, ...] = Field(
        min_length=1, max_length=100_000
    )
    page_indexes: tuple[int, ...] = Field(min_length=1, max_length=100_000)
    source_region_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=100_000)
    section_path: tuple[str, ...] = ()
    languages: tuple[str, ...] = ()
    has_unknown_language: bool = False
    text_mappings: tuple[TextMappingSegment, ...] = Field(
        min_length=1, max_length=1_000_000
    )

    @model_validator(mode="after")
    def _identity_and_mapping_are_closed(self) -> LogicalParagraph:
        if self.content_digest != text_digest(self.text):
            raise ValueError("logical paragraph content digest differs from its text")
        if len(self.element_ids) != len(set(self.element_ids)):
            raise ValueError("logical paragraph element IDs must be unique")
        if len(self.source_leaf_ids) != len(set(self.source_leaf_ids)):
            raise ValueError("logical paragraph source leaves must be unique")
        if tuple(
            (binding.element_id, binding.source_leaf_id) for binding in self.source_bindings
        ) != tuple(zip(self.element_ids, self.source_leaf_ids, strict=True)):
            raise ValueError("logical paragraph source bindings differ from ordered closure")
        if list(self.page_indexes) != sorted(set(self.page_indexes)):
            raise ValueError("logical paragraph page indexes must be ordered and unique")
        if tuple(sorted({binding.page_index for binding in self.source_bindings})) != (
            self.page_indexes
        ):
            raise ValueError("logical paragraph page closure differs from source bindings")
        bound_regions = tuple(
            dict.fromkeys(
                region_id for binding in self.source_bindings for region_id in binding.region_ids
            )
        )
        if bound_regions != self.source_region_ids:
            raise ValueError("logical paragraph region closure differs from source bindings")
        length_by_element = {
            binding.element_id: binding.text_length for binding in self.source_bindings
        }
        if any(
            source.end_char > length_by_element.get(source.source_element_id, -1)
            for mapping in self.text_mappings
            for source in mapping.source_ranges
        ):
            raise ValueError("logical paragraph mapping exceeds its source element")
        validate_text_mapping(self.text, self.text_mappings)
        return self


class LogicalParagraphStructure(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["super-rag-logical-paragraph-structure.v1"] = (
        "super-rag-logical-paragraph-structure.v1"
    )
    structure_id: str = Field(min_length=1, max_length=500)
    document_id: str = Field(min_length=1, max_length=500)
    document_version: str = Field(min_length=1, max_length=500)
    document_ir_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    algorithm_version: str = Field(min_length=1, max_length=200)
    paragraphs: tuple[LogicalParagraph, ...] = Field(min_length=1, max_length=1_000_000)
    boundary_decisions: tuple[ParagraphBoundaryDecision, ...] = Field(
        default_factory=tuple, max_length=10_000_000
    )
    excluded_element_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=10_000_000)
    exclusion_decisions: tuple[ParagraphExclusionDecision, ...] = Field(
        default_factory=tuple, max_length=10_000_000
    )
    prose_run_starts: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)
    warnings: tuple[str, ...] = Field(default_factory=tuple, max_length=100_000)

    @model_validator(mode="after")
    def _structure_is_closed(self) -> LogicalParagraphStructure:
        paragraph_ids = [paragraph.paragraph_id for paragraph in self.paragraphs]
        if len(paragraph_ids) != len(set(paragraph_ids)):
            raise ValueError("logical paragraph structure contains duplicate paragraph IDs")
        if any(paragraph.document_id != self.document_id for paragraph in self.paragraphs):
            raise ValueError("logical paragraph document identity differs from its structure")
        element_ids = [
            element_id for paragraph in self.paragraphs for element_id in paragraph.element_ids
        ]
        if len(element_ids) != len(set(element_ids)):
            raise ValueError("one source element cannot belong to several logical paragraphs")
        if set(element_ids) & set(self.excluded_element_ids):
            raise ValueError("included and excluded paragraph elements must be disjoint")
        exclusion_ids = [decision.element_id for decision in self.exclusion_decisions]
        if exclusion_ids != list(self.excluded_element_ids):
            raise ValueError("excluded elements require one ordered exclusion decision")
        decision_pairs = [
            (decision.left_element_id, decision.right_element_id)
            for decision in self.boundary_decisions
        ]
        if len(decision_pairs) != len(set(decision_pairs)):
            raise ValueError("paragraph boundary decisions must name unique transitions")
        return self


def reconstruct_logical_paragraphs(
    document_ir: DocumentIR,
    *,
    source_leaf_id_by_element_id: Mapping[str, str],
) -> LogicalParagraphStructure:
    """Derive conservative logical paragraphs without modifying DocumentIR."""

    document_ir = _canonical_text_view(document_ir)
    ordered = _scoped_ordered_elements(document_ir)
    if not ordered:
        raise ValueError("logical paragraph reconstruction requires document elements")
    known_element_ids = {element.element_id for element in ordered}
    unknown_bindings = sorted(set(source_leaf_id_by_element_id) - known_element_ids)
    if unknown_bindings:
        raise ValueError(f"source-leaf bindings name unknown elements: {unknown_bindings}")
    for element in ordered:
        if _eligible(element) and element.element_id not in source_leaf_id_by_element_id:
            raise ValueError(f"eligible paragraph element lacks a source leaf: {element.element_id}")

    edge_relations = {
        (edge.from_element_id, edge.to_element_id, str(edge.relation))
        for edge in document_ir.reading_order
    }
    page_geometry = {page.page_index: page.geometry for page in document_ir.pages}
    exclusions = _exclusion_decisions(ordered, page_geometry=page_geometry)
    exclusion_reason_by_id = {
        exclusion.element_id: exclusion.reason for exclusion in exclusions
    }
    decisions = tuple(
        _boundary_decision(
            left,
            right,
            edge_relations=edge_relations,
            page_geometry=page_geometry,
            exclusion_reason_by_id=exclusion_reason_by_id,
        )
        for left, right in pairwise(ordered)
    )

    groups = _paragraph_groups(
        ordered,
        decisions=decisions,
        excluded_element_ids=set(exclusion_reason_by_id),
    )
    if not groups:
        raise ValueError("document contains no publication-eligible prose paragraphs")

    document_ir_digest = hash_content(
        reconstruction_json_bytes(document_ir),
        domain=HashDomain.canonical_json,
        canonicalization_version=RECONSTRUCTION_JSON_VERSION,
    ).digest
    paragraphs = tuple(
        _build_paragraph(
            group,
            source_leaf_id_by_element_id=source_leaf_id_by_element_id,
        )
        for group in groups
    )
    excluded = tuple(exclusion.element_id for exclusion in exclusions)
    structure_identity = _structure_identity(
        document_ir=document_ir,
        document_ir_digest=document_ir_digest,
        paragraphs=paragraphs,
        decisions=decisions,
        exclusions=exclusions,
    )
    structure = LogicalParagraphStructure(
        structure_id=f"logical-paragraph-structure:{structure_identity}",
        document_id=document_ir.document_id,
        document_version=document_ir.document_version,
        document_ir_digest=document_ir_digest,
        algorithm_version=PARAGRAPH_RECONSTRUCTION_VERSION,
        paragraphs=paragraphs,
        prose_run_starts=_prose_run_starts(document_ir, paragraphs),
        boundary_decisions=decisions,
        excluded_element_ids=excluded,
        exclusion_decisions=exclusions,
        warnings=tuple(document_ir.warnings),
    )
    validate_logical_paragraph_structure(
        document_ir,
        structure,
        source_leaf_id_by_element_id=source_leaf_id_by_element_id,
    )
    # Canonical serialization must not invalidate character-offset provenance.
    LogicalParagraphStructure.model_validate_json(reconstruction_json_bytes(structure))
    return structure


def validate_logical_paragraph_structure(
    document_ir: DocumentIR,
    structure: LogicalParagraphStructure,
    *,
    source_leaf_id_by_element_id: Mapping[str, str],
) -> None:
    document_ir = _canonical_text_view(document_ir)
    expected_digest = hash_content(
        reconstruction_json_bytes(document_ir),
        domain=HashDomain.canonical_json,
        canonicalization_version=RECONSTRUCTION_JSON_VERSION,
    ).digest
    if structure.document_ir_digest != expected_digest:
        raise ValueError("logical paragraph structure binds another DocumentIR")
    if (structure.document_id, structure.document_version) != (
        document_ir.document_id,
        document_ir.document_version,
    ):
        raise ValueError("logical paragraph structure binds another document identity")
    if structure.algorithm_version != PARAGRAPH_RECONSTRUCTION_VERSION:
        raise ValueError("logical paragraph structure uses an unsupported algorithm version")
    elements = {element.element_id: element for element in document_ir.elements}
    page_geometry = {page.page_index: page.geometry for page in document_ir.pages}
    expected_exclusions = _exclusion_decisions(
        _scoped_ordered_elements(document_ir), page_geometry=page_geometry
    )
    expected_included = set(elements) - {
        exclusion.element_id for exclusion in expected_exclusions
    }
    observed_included = {
        element_id for paragraph in structure.paragraphs for element_id in paragraph.element_ids
    }
    if observed_included != expected_included:
        raise ValueError("logical paragraph structure does not cover eligible prose exactly once")
    if set(structure.excluded_element_ids) != set(elements) - expected_included:
        raise ValueError("logical paragraph excluded-element closure differs from DocumentIR")
    if structure.exclusion_decisions != expected_exclusions:
        raise ValueError("logical paragraph exclusion decisions differ from DocumentIR")
    edge_relations = {
        (edge.from_element_id, edge.to_element_id, str(edge.relation))
        for edge in document_ir.reading_order
    }
    exclusion_reason_by_id = {
        exclusion.element_id: exclusion.reason for exclusion in expected_exclusions
    }
    ordered = _scoped_ordered_elements(document_ir)
    expected_decisions = tuple(
        _boundary_decision(
            left,
            right,
            edge_relations=edge_relations,
            page_geometry=page_geometry,
            exclusion_reason_by_id=exclusion_reason_by_id,
        )
        for left, right in pairwise(ordered)
    )
    if structure.boundary_decisions != expected_decisions:
        raise ValueError("logical paragraph boundary decisions differ from DocumentIR")
    expected_paragraphs = tuple(
        _build_paragraph(
            group,
            source_leaf_id_by_element_id=source_leaf_id_by_element_id,
        )
        for group in _paragraph_groups(
            ordered,
            decisions=expected_decisions,
            excluded_element_ids=set(exclusion_reason_by_id),
        )
    )
    if structure.prose_run_starts != _prose_run_starts(document_ir, expected_paragraphs):
        raise ValueError("logical paragraph navigation differs from DocumentIR")
    if structure.paragraphs != expected_paragraphs:
        raise ValueError("logical paragraphs differ from deterministic reconstruction")
    if structure.warnings != tuple(document_ir.warnings):
        raise ValueError("logical paragraph warnings differ from DocumentIR")
    expected_structure_id = "logical-paragraph-structure:" + _structure_identity(
        document_ir=document_ir,
        document_ir_digest=expected_digest,
        paragraphs=expected_paragraphs,
        decisions=expected_decisions,
        exclusions=expected_exclusions,
    )
    if structure.structure_id != expected_structure_id:
        raise ValueError("logical paragraph structure identity is not canonical")
    source_text = {
        element_id: element.text or "" for element_id, element in elements.items()
    }
    for paragraph in structure.paragraphs:
        validate_text_mapping(
            paragraph.text,
            paragraph.text_mappings,
            source_text_by_element_id=source_text,
            source_leaf_id_by_element_id=source_leaf_id_by_element_id,
        )


def _prose_run_starts(document_ir: DocumentIR, paragraphs: Sequence[LogicalParagraph]) -> tuple[str, ...]:
    neighbours = prose_neighbours(document_ir)
    starts = []
    previous = None
    for paragraph in paragraphs:
        first = paragraph.element_ids[0]
        if previous is None or neighbours.get(first, (None, None))[0] != previous:
            starts.append(first)
        previous = paragraph.element_ids[-1]
    return tuple(starts)


def _canonical_text_view(document_ir: DocumentIR) -> DocumentIR:
    """Use persisted NFC text for decisions and offsets without mutating source IR."""
    return document_ir.model_copy(update={
        "elements": [
            element.model_copy(update={
                "text": unicodedata.normalize("NFC", element.text)
                if element.text is not None else None,
                "section_path": [unicodedata.normalize("NFC", item)
                                 for item in element.section_path],
                "language": unicodedata.normalize("NFC", element.language)
                if element.language is not None else None,
            })
            for element in document_ir.elements
        ],
        "warnings": [unicodedata.normalize("NFC", warning)
                     for warning in document_ir.warnings],
    })


def _scoped_ordered_elements(document_ir: DocumentIR) -> list[DocumentElement]:
    scope = derive_heading_scope(document_ir)
    return [
        element.model_copy(
            update={
                "section_path": list(scope.section_path_by_element_id[element.element_id])
            }
        )
        for element in ordered_elements(document_ir)
    ]


def _paragraph_groups(
    ordered: Sequence[DocumentElement],
    *,
    decisions: Sequence[ParagraphBoundaryDecision],
    excluded_element_ids: set[str],
) -> list[list[DocumentElement]]:
    groups: list[list[DocumentElement]] = []
    current: list[DocumentElement] = []
    for index, element in enumerate(ordered):
        if element.element_id in excluded_element_ids:
            if current:
                groups.append(current)
                current = []
            continue
        if not current:
            current = [element]
            continue
        decision = decisions[index - 1]
        if decision.joined and decision.left_element_id == current[-1].element_id:
            current.append(element)
        else:
            groups.append(current)
            current = [element]
    if current:
        groups.append(current)
    return groups


def _eligible(element: DocumentElement) -> bool:
    return bool(
        element.element_type in _PROSE_ELEMENT_TYPES
        and element.text
        and element.text.strip()
        and not element.requires_review
    )


def _exclusion_decisions(
    ordered: Sequence[DocumentElement],
    *,
    page_geometry: Mapping[int, PageGeometry],
) -> tuple[ParagraphExclusionDecision, ...]:
    marginal_occurrences: dict[str, set[int]] = {}
    for element in ordered:
        normalized = " ".join((element.text or "").casefold().split())
        if normalized and in_page_margin(element, page_geometry.get(element.page_index)):
            marginal_occurrences.setdefault(normalized, set()).add(element.page_index)

    repeated_marginals = {
        normalized
        for normalized, pages in marginal_occurrences.items()
        if len(pages) >= 3
    }
    decisions: list[ParagraphExclusionDecision] = []
    for element in ordered:
        normalized = " ".join((element.text or "").casefold().split())
        reason: ParagraphExclusionReason | None = None
        assurance = ParagraphBoundaryAssurance.strong
        if element.element_type not in _PROSE_ELEMENT_TYPES:
            reason = ParagraphExclusionReason.non_prose_modality
        elif not element.text or not element.text.strip():
            reason = ParagraphExclusionReason.empty_text
        elif element.requires_review:
            reason = ParagraphExclusionReason.review_required
        elif in_page_margin(element, page_geometry.get(element.page_index)) and normalized in repeated_marginals:
            reason = ParagraphExclusionReason.repeated_marginal
        elif is_marginal_page_number(element, page_geometry.get(element.page_index)):
            reason = ParagraphExclusionReason.page_number
        if reason is not None:
            decisions.append(
                ParagraphExclusionDecision(
                    element_id=element.element_id,
                    reason=reason,
                    assurance=assurance,
                )
            )
    return tuple(decisions)


def _boundary_decision(
    left: DocumentElement,
    right: DocumentElement,
    *,
    edge_relations: set[tuple[str, str, str]],
    page_geometry: Mapping[int, PageGeometry],
    exclusion_reason_by_id: Mapping[str, ParagraphExclusionReason],
) -> ParagraphBoundaryDecision:
    def decision(
        joined: bool,
        reason: ParagraphBoundaryReason,
        assurance: ParagraphBoundaryAssurance,
    ) -> ParagraphBoundaryDecision:
        return ParagraphBoundaryDecision(
            left_element_id=left.element_id,
            right_element_id=right.element_id,
            joined=joined,
            reason=reason,
            assurance=assurance,
        )

    if left.element_type not in _PROSE_ELEMENT_TYPES or right.element_type not in _PROSE_ELEMENT_TYPES:
        return decision(
            False,
            ParagraphBoundaryReason.modality_boundary,
            ParagraphBoundaryAssurance.strong,
        )
    exclusion_reasons = {
        exclusion_reason_by_id[element_id]
        for element_id in (left.element_id, right.element_id)
        if element_id in exclusion_reason_by_id
    }
    if exclusion_reasons & {
        ParagraphExclusionReason.repeated_marginal,
        ParagraphExclusionReason.page_number,
    }:
        return decision(
            False,
            ParagraphBoundaryReason.repeated_marginal_gap,
            ParagraphBoundaryAssurance.strong,
        )
    if ParagraphExclusionReason.review_required in exclusion_reasons:
        return decision(
            False,
            ParagraphBoundaryReason.review_required_gap,
            ParagraphBoundaryAssurance.strong,
        )
    if exclusion_reasons:
        return decision(
            False,
            ParagraphBoundaryReason.excluded_element_gap,
            ParagraphBoundaryAssurance.strong,
        )
    if right.element_type == ElementType.list_item:
        return decision(
            False,
            ParagraphBoundaryReason.list_item_boundary,
            ParagraphBoundaryAssurance.strong,
        )
    if tuple(left.section_path) != tuple(right.section_path):
        return decision(
            False,
            ParagraphBoundaryReason.section_boundary,
            ParagraphBoundaryAssurance.strong,
        )
    if left.bounding_box is None or right.bounding_box is None:
        return decision(
            False,
            ParagraphBoundaryReason.missing_geometry,
            ParagraphBoundaryAssurance.conservative,
        )
    if left.page_index == right.page_index:
        if (left.element_id, right.element_id, "next") not in edge_relations:
            return decision(
                False,
                ParagraphBoundaryReason.ambiguous_reading_order,
                ParagraphBoundaryAssurance.conservative,
            )
        left_box = left.bounding_box
        right_box = right.bounding_box
        line_height = max(left_box.y1 - left_box.y0, right_box.y1 - right_box.y0)
        if right_box.y0 < left_box.y0 - line_height * 0.25:
            return decision(
                False,
                ParagraphBoundaryReason.column_boundary,
                ParagraphBoundaryAssurance.strong,
            )
        overlap = max(0.0, min(left_box.x1, right_box.x1) - max(left_box.x0, right_box.x0))
        shortest_width = min(left_box.x1 - left_box.x0, right_box.x1 - right_box.x0)
        if shortest_width <= 0 or overlap / shortest_width < 0.5:
            return decision(
                False,
                ParagraphBoundaryReason.column_boundary,
                ParagraphBoundaryAssurance.strong,
            )
        indentation_limit = max(18.0, line_height * 2.0)
        if abs(right_box.x0 - left_box.x0) > indentation_limit:
            return decision(
                False,
                ParagraphBoundaryReason.indentation,
                ParagraphBoundaryAssurance.conservative,
            )
        vertical_gap = right_box.y0 - left_box.y1
        if vertical_gap > max(6.0, line_height * 0.75):
            return decision(
                False,
                ParagraphBoundaryReason.vertical_gap,
                ParagraphBoundaryAssurance.strong,
            )
        if (
            (left.text or "").rstrip().endswith((".", "?", "!"))
            and left_box.x1 - left_box.x0 < (right_box.x1 - right_box.x0) * 0.85
        ):
            return decision(
                False,
                ParagraphBoundaryReason.terminal_short_line,
                ParagraphBoundaryAssurance.conservative,
            )
        return decision(
            True,
            ParagraphBoundaryReason.compatible_line_wrap,
            ParagraphBoundaryAssurance.strong,
        )

    if right.page_index != left.page_index + 1 or (
        left.element_id,
        right.element_id,
        "continuation",
    ) not in edge_relations:
        return decision(
            False,
            ParagraphBoundaryReason.page_boundary,
            ParagraphBoundaryAssurance.conservative,
        )
    left_page = page_geometry[left.page_index]
    right_page = page_geometry[right.page_index]
    left_box = left.bounding_box
    right_box = right.bounding_box
    line_height = max(left_box.y1 - left_box.y0, right_box.y1 - right_box.y0)
    compatible = bool(
        left_box.y1 >= left_page.height * 0.85
        and right_box.y0 <= right_page.height * 0.15
        and left_box.x1 >= left_page.width * 0.75
        and abs(right_box.x0 - left_box.x0) <= max(18.0, line_height * 2.0)
    )
    if not compatible:
        return decision(
            False,
            ParagraphBoundaryReason.page_boundary,
            ParagraphBoundaryAssurance.conservative,
        )
    return decision(
        True,
        ParagraphBoundaryReason.explicit_cross_page_continuation,
        ParagraphBoundaryAssurance.strong,
    )


def _build_paragraph(
    elements: Sequence[DocumentElement],
    *,
    source_leaf_id_by_element_id: Mapping[str, str],
) -> LogicalParagraph:
    parts: list[str] = []
    mappings: list[TextMappingSegment] = []
    cursor = 0
    for index, element in enumerate(elements):
        text = element.text or ""
        leaf_id = source_leaf_id_by_element_id[element.element_id]
        continuation = (
            (elements[index + 1].text or "") if index + 1 < len(elements) else ""
        )
        dehyphenate = should_remove_visual_line_hyphen(text, continuation)
        preserve_compound = bool(
            text.endswith("-") and continuation[:1].islower() and not dehyphenate
        )
        exact_end = len(text) - 1 if dehyphenate else len(text)
        if exact_end:
            exact_text = text[:exact_end]
            parts.append(exact_text)
            mappings.append(
                TextMappingSegment(
                    output_start=cursor,
                    output_end=cursor + len(exact_text),
                    operation=TextMappingOperation.exact_copy,
                    source_ranges=(
                        SourceTextRange(
                            source_leaf_id=leaf_id,
                            source_element_id=element.element_id,
                            start_char=0,
                            end_char=exact_end,
                        ),
                    ),
                )
            )
            cursor += len(exact_text)
        if dehyphenate:
            mappings.append(
                TextMappingSegment(
                    output_start=cursor,
                    output_end=cursor,
                    operation=TextMappingOperation.removed_line_break_hyphen,
                    source_ranges=(
                        SourceTextRange(
                            source_leaf_id=leaf_id,
                            source_element_id=element.element_id,
                            start_char=len(text) - 1,
                            end_char=len(text),
                        ),
                    ),
                )
            )
        elif index + 1 < len(elements) and not preserve_compound:
            parts.append(" ")
            mappings.append(
                TextMappingSegment(
                    output_start=cursor,
                    output_end=cursor + 1,
                    operation=TextMappingOperation.inserted_separator,
                )
            )
            cursor += 1
    paragraph_text = "".join(parts)
    element_ids = tuple(element.element_id for element in elements)
    source_leaf_ids = tuple(source_leaf_id_by_element_id[element_id] for element_id in element_ids)
    source_bindings = tuple(
        LogicalParagraphSourceBinding(
            element_id=element.element_id,
            source_leaf_id=source_leaf_id_by_element_id[element.element_id],
            page_index=element.page_index,
            region_ids=_source_region_ids(element),
            text_length=len(element.text or ""),
        )
        for element in elements
    )
    identity = canonical_digest(
        {
            "algorithm_version": PARAGRAPH_RECONSTRUCTION_VERSION,
            "heading_scope_version": HEADING_SCOPE_VERSION,
            "document_id": elements[0].document_id,
            "document_version": elements[0].document_version,
            "element_ids": list(element_ids),
            "source_leaf_ids": list(source_leaf_ids),
            "content_digest": text_digest(paragraph_text),
        }
    ).removeprefix("sha256:")[:48]
    return LogicalParagraph(
        paragraph_id=f"logical-paragraph:{identity}",
        document_id=elements[0].document_id,
        text=paragraph_text,
        content_digest=text_digest(paragraph_text),
        element_ids=element_ids,
        source_leaf_ids=source_leaf_ids,
        source_bindings=source_bindings,
        page_indexes=tuple(sorted({binding.page_index for binding in source_bindings})),
        source_region_ids=tuple(
            dict.fromkeys(
                region_id
                for binding in source_bindings
                for region_id in binding.region_ids
            )
        ),
        section_path=tuple(elements[0].section_path),
        languages=tuple(
            dict.fromkeys(element.language for element in elements if element.language)
        ),
        has_unknown_language=any(
            element.language is None or element.language.casefold().startswith("und")
            for element in elements
        ),
        text_mappings=tuple(mappings),
    )


def _source_region_ids(element: DocumentElement) -> tuple[str, ...]:
    if element.bounding_box is None or element.coordinate_space_id is None:
        return ()
    box = element.bounding_box
    coordinates = ",".join(
        f"{value:.3f}" for value in (box.x0, box.y0, box.x1, box.y1)
    )
    return (f"{element.coordinate_space_id}:bbox:{coordinates}",)


def _structure_identity(
    *,
    document_ir: DocumentIR,
    document_ir_digest: str,
    paragraphs: Sequence[LogicalParagraph],
    decisions: Sequence[ParagraphBoundaryDecision],
    exclusions: Sequence[ParagraphExclusionDecision],
) -> str:
    return canonical_digest(
        {
            "algorithm_version": PARAGRAPH_RECONSTRUCTION_VERSION,
            "heading_scope_version": HEADING_SCOPE_VERSION,
            "document_id": document_ir.document_id,
            "document_version": document_ir.document_version,
            "document_ir_digest": document_ir_digest,
            "paragraph_ids": [paragraph.paragraph_id for paragraph in paragraphs],
            "boundary_decisions": [decision.model_dump(mode="json") for decision in decisions],
            "excluded_element_ids": [exclusion.element_id for exclusion in exclusions],
            "exclusion_decisions": [
                exclusion.model_dump(mode="json") for exclusion in exclusions
            ],
            "warnings": list(document_ir.warnings),
        }
    ).removeprefix("sha256:")[:48]


__all__ = [
    "PARAGRAPH_RECONSTRUCTION_V3_VERSION",
    "PARAGRAPH_RECONSTRUCTION_V4_VERSION",
    "PARAGRAPH_RECONSTRUCTION_VERSION",
    "LogicalParagraph",
    "LogicalParagraphSourceBinding",
    "LogicalParagraphStructure",
    "ParagraphBoundaryAssurance",
    "ParagraphBoundaryDecision",
    "ParagraphBoundaryReason",
    "ParagraphExclusionDecision",
    "ParagraphExclusionReason",
    "reconstruct_logical_paragraphs",
    "validate_logical_paragraph_structure",
]
