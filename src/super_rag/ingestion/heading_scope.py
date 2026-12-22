"""Versioned layout-aware heading scope derived from authenticated DocumentIR."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from statistics import median
from typing import Literal

from pydantic import BaseModel, ConfigDict

from super_rag.ingestion.contracts import DocumentElement, DocumentIR, ElementType, PageGeometry
from super_rag.ingestion.reading_order import ordered_elements

HEADING_SCOPE_VERSION = "super-rag-heading-scope.v2"
_NUMBERED_HEADING = re.compile(r"^(?:section\s+)?(\d+(?:\.\d+)*)(?:[.)])?\s+\S", re.I)
_TERMINAL_PROSE = (".", "?", "!", ";")


class HeadingScopeResult(BaseModel):
    """Replayable output of the deterministic scope derivation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["super-rag-heading-scope-result.v1"] = (
        "super-rag-heading-scope-result.v1"
    )
    algorithm_version: str = HEADING_SCOPE_VERSION
    section_path_by_element_id: Mapping[str, tuple[str, ...]]
    heading_element_ids: tuple[str, ...]
    rejected_heading_element_ids: tuple[str, ...]
    repeated_marginal_element_ids: tuple[str, ...]


def derive_heading_scope(document_ir: DocumentIR) -> HeadingScopeResult:
    """Derive heading scope from type, geometry, hierarchy, and reading order.

    Text meaning is deliberately not inferred. Numbering is treated as document
    structure, while typography and position distinguish unnumbered headings from
    ordinary prose and compact labels.
    """

    ordered = ordered_elements(document_ir)
    geometry_by_page = {page.page_index: page.geometry for page in document_ir.pages}
    page_elements: dict[int, list[DocumentElement]] = defaultdict(list)
    for element in ordered:
        page_elements[element.page_index].append(element)
    repeated_marginals = _repeated_marginal_ids(ordered, geometry_by_page)
    median_height_by_page = {
        page_index: _median_line_height(elements)
        for page_index, elements in page_elements.items()
    }
    multicolumn_by_page = {
        page_index: _is_multicolumn(elements, geometry_by_page.get(page_index))
        for page_index, elements in page_elements.items()
    }
    candidate_ids = {
        element.element_id
        for element in ordered
        if element.element_id not in repeated_marginals
        and _is_authenticated_heading(
            element,
            median_line_height=median_height_by_page[element.page_index],
            page_elements=page_elements[element.page_index],
        )
    }
    preserve_existing_scope = not candidate_ids

    document_scope: tuple[str, ...] = ()
    column_scopes: dict[str, tuple[str, ...]] = {}
    paths: dict[str, tuple[str, ...]] = {}
    accepted: list[str] = []
    rejected: list[str] = []
    for element in ordered:
        page_geometry = geometry_by_page.get(element.page_index)
        column = _column(element, page_geometry, multicolumn_by_page[element.page_index])
        current_scope = column_scopes.get(column, document_scope)
        if preserve_existing_scope and not current_scope:
            current_scope = tuple(element.section_path)
        if element.element_id in repeated_marginals:
            paths[element.element_id] = current_scope
            if element.element_type == ElementType.heading:
                rejected.append(element.element_id)
            continue
        if element.element_id in candidate_ids:
            level = _heading_level(element.text or "")
            current_scope = _replace_scope(current_scope, element.text or "", level=level)
            if column == "document":
                document_scope = current_scope
                column_scopes.clear()
            else:
                column_scopes[column] = current_scope
                # A single active column is also the best authenticated page-continuity
                # scope if the next page returns to a one-column layout.
                if len(column_scopes) == 1:
                    document_scope = current_scope
            accepted.append(element.element_id)
        elif element.element_type == ElementType.heading:
            rejected.append(element.element_id)
        paths[element.element_id] = current_scope

    return HeadingScopeResult(
        section_path_by_element_id=paths,
        heading_element_ids=tuple(accepted),
        rejected_heading_element_ids=tuple(rejected),
        repeated_marginal_element_ids=tuple(
            element.element_id for element in ordered if element.element_id in repeated_marginals
        ),
    )


def apply_heading_scope(document_ir: DocumentIR) -> DocumentIR:
    """Return a successor DocumentIR with corrected types and section paths."""

    result = derive_heading_scope(document_ir)
    accepted = set(result.heading_element_ids)
    rejected = set(result.rejected_heading_element_ids)
    elements = []
    for element in document_ir.elements:
        element_type = element.element_type
        if element.element_id in accepted:
            element_type = ElementType.heading
        elif element.element_id in rejected:
            element_type = ElementType.paragraph
        elements.append(
            element.model_copy(
                update={
                    "element_type": element_type,
                    "section_path": list(
                        result.section_path_by_element_id[element.element_id]
                    ),
                }
            )
        )
    return document_ir.model_copy(update={"elements": elements})


def _is_authenticated_heading(
    element: DocumentElement,
    *,
    median_line_height: float,
    page_elements: Sequence[DocumentElement],
) -> bool:
    text = " ".join((element.text or "").split())
    if not text or element.element_type in {
        ElementType.table,
        ElementType.table_cell,
        ElementType.caption,
        ElementType.footnote,
        ElementType.figure,
        ElementType.formula,
        ElementType.reference,
    }:
        return False
    if text.casefold().startswith("section "):
        return len(text) <= 160 and len(text.split()) <= 16
    if len(text) > 120:
        return False
    if text.endswith(_TERMINAL_PROSE) or len(text.split()) > 12:
        return False
    alphabetic = "".join(character for character in text if character.isalpha())
    if len(alphabetic) < 2 or not _has_heading_separation_after(
        element, page_elements, median_line_height=median_line_height,
    ):
        return False
    height = _height(element)
    if median_line_height > 0 and height >= median_line_height * 1.18:
        return True
    if _NUMBERED_HEADING.match(text):
        return False
    if element.element_type != ElementType.heading:
        return False
    return (
        text.isupper()
        and len(alphabetic) >= 6
        and len(text.split()) >= 2
        and median_line_height > 0
        and height >= median_line_height * 1.05
    )


def _has_heading_separation_after(
    element: DocumentElement,
    page_elements: Sequence[DocumentElement],
    *,
    median_line_height: float,
) -> bool:
    if element.bounding_box is None:
        return False
    box = element.bounding_box
    following = [
        candidate.bounding_box
        for candidate in page_elements
        if candidate.bounding_box is not None
        and candidate.element_id != element.element_id
        and not _is_decorative_text(candidate.text or "")
        and candidate.bounding_box.y0 >= box.y0 + max(_height(element) * 0.5, 1.0)
        and _horizontal_overlap_fraction(box, candidate.bounding_box) >= 0.4
    ]
    if not following:
        return True
    gap = max(0.0, min(candidate.y0 for candidate in following) - box.y1)
    return gap >= max(4.0, median_line_height * 0.45)


def _is_decorative_text(text: str) -> bool:
    compact = "".join(text.split())
    return bool(compact) and set(compact) <= {"_", "-", "—", "\u2013", "="}


def _horizontal_overlap_fraction(left, right) -> float:
    overlap = max(0.0, min(left.x1, right.x1) - max(left.x0, right.x0))
    width = min(left.x1 - left.x0, right.x1 - right.x0)
    return overlap / width if width > 0 else 0.0


def _heading_level(text: str) -> int:
    match = _NUMBERED_HEADING.match(text.strip())
    if match is None:
        return 1
    return min(match.group(1).count(".") + 1, 6)


def _replace_scope(scope: tuple[str, ...], heading: str, *, level: int) -> tuple[str, ...]:
    if scope and _heading_level(scope[-1]) == level:
        return (*scope[:-1], heading.strip())
    retained = scope[: max(level - 1, 0)]
    return (*retained, heading.strip())


def _height(element: DocumentElement) -> float:
    if element.bounding_box is None:
        return 0.0
    return max(0.0, element.bounding_box.y1 - element.bounding_box.y0)


def _median_line_height(elements: Sequence[DocumentElement]) -> float:
    heights = [
        _height(element)
        for element in elements
        if element.text and element.bounding_box is not None and _height(element) > 0
    ]
    return float(median(heights)) if heights else 0.0


def _is_multicolumn(
    elements: Sequence[DocumentElement],
    page_geometry: PageGeometry | None,
) -> bool:
    if page_geometry is None:
        return False
    boxes = [element.bounding_box for element in elements if element.bounding_box is not None]
    midpoint = page_geometry.width / 2
    left = [box for box in boxes if box.x1 <= midpoint * 1.08]
    right = [box for box in boxes if box.x0 >= midpoint * 0.92]
    return bool(left and right)


def _column(
    element: DocumentElement,
    page_geometry: PageGeometry | None,
    multicolumn: bool,
) -> str:
    if not multicolumn or element.bounding_box is None or page_geometry is None:
        return "document"
    box = element.bounding_box
    if box.x1 - box.x0 >= page_geometry.width * 0.6:
        return "document"
    return "left" if (box.x0 + box.x1) / 2 < page_geometry.width / 2 else "right"


def _repeated_marginal_ids(
    elements: Sequence[DocumentElement],
    page_geometry: Mapping[int, PageGeometry],
) -> set[str]:
    occurrences: dict[str, set[int]] = defaultdict(set)
    for element in elements:
        text = " ".join((element.text or "").casefold().split())
        geometry = page_geometry.get(element.page_index)
        if text and geometry is not None and _is_marginal(element, geometry):
            occurrences[text].add(element.page_index)
    repeated = {text for text, pages in occurrences.items() if len(pages) >= 3}
    return {
        element.element_id
        for element in elements
        if " ".join((element.text or "").casefold().split()) in repeated
        and (geometry := page_geometry.get(element.page_index)) is not None
        and _is_marginal(element, geometry)
    }


def _is_marginal(element: DocumentElement, geometry: PageGeometry) -> bool:
    if element.bounding_box is None:
        return False
    return (
        element.bounding_box.y1 <= geometry.height * 0.1
        or element.bounding_box.y0 >= geometry.height * 0.9
    )


__all__ = [
    "HEADING_SCOPE_VERSION",
    "HeadingScopeResult",
    "apply_heading_scope",
    "derive_heading_scope",
]
