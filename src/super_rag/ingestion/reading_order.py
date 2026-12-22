"""Document reading order. Parser ordinals describe positions within one page."""

from __future__ import annotations

import re
from collections import defaultdict
from heapq import heapify, heappop, heappush

from super_rag.ingestion.contracts import DocumentElement, DocumentIR, ElementType, PageGeometry


def in_page_margin(element: DocumentElement, geometry: PageGeometry | None) -> bool:
    box = element.bounding_box
    return box is not None and geometry is not None and (
        box.y1 <= geometry.height * 0.1 or box.y0 >= geometry.height * 0.9
    )


def is_marginal_page_number(element: DocumentElement, geometry: PageGeometry | None) -> bool:
    text = (element.text or "").strip()
    return text.replace("-", "").isdigit() and in_page_margin(element, geometry)


def ordered_elements(document_ir: DocumentIR) -> list[DocumentElement]:
    """Use page order, respecting explicit within-page edges before ordinal tie breaks."""
    pages: dict[int, list[DocumentElement]] = defaultdict(list)
    for element in document_ir.elements:
        pages[element.page_index].append(element)
    positions = {e.element_id: e.page_index for e in document_ir.elements}
    following: dict[str, list[str]] = defaultdict(list)
    incoming: dict[str, int] = defaultdict(int)
    for edge in document_ir.reading_order:
        if (edge.relation in {"next", "continuation"}
                and positions[edge.from_element_id] == positions[edge.to_element_id]):
            following[edge.from_element_id].append(edge.to_element_id)
            incoming[edge.to_element_id] += 1
    ordered = []
    for page in sorted(pages):
        elements = sorted(pages[page], key=lambda e: (
            e.reading_order_index is None, e.reading_order_index or 0, e.element_id,
        ))
        ranks = {e.element_id: i for i, e in enumerate(elements)}
        ready = [i for i, e in enumerate(elements) if not incoming[e.element_id]]
        heapify(ready)
        count = 0
        while ready:
            element = elements[heappop(ready)]
            ordered.append(element)
            count += 1
            for successor in following[element.element_id]:
                incoming[successor] -= 1
                if not incoming[successor]:
                    heappush(ready, ranks[successor])
        if count != len(elements):
            raise ValueError("document contains cyclic reading-order edges")
    return ordered


def prose_neighbours(document_ir: DocumentIR) -> dict[str, tuple[str | None, str | None]]:
    """Return navigable prose across layout breaks, preserving each element's own page."""
    from super_rag.ingestion.heading_scope import derive_heading_scope

    scope = derive_heading_scope(document_ir)
    headings = set(scope.heading_element_ids)
    marginal = set(scope.repeated_marginal_element_ids)
    page_geometry = {page.page_index: page.geometry for page in document_ir.pages}
    result: dict[str, tuple[str | None, str | None]] = {}
    previous: DocumentElement | None = None
    for element in ordered_elements(document_ir):
        identity = element.element_id
        if identity in marginal or is_marginal_page_number(element, page_geometry[element.page_index]):
            continue
        if (element.requires_review or identity in headings
                or element.element_type in {ElementType.table, ElementType.formula}):
            previous = None
            continue
        if element.element_type not in {ElementType.paragraph, ElementType.recommendation, ElementType.list_item}:
            continue
        if not (element.text or "").strip():
            continue
        before = None
        if (previous is not None and element.page_index <= previous.page_index + 1
                and scope.section_path_by_element_id[identity] == scope.section_path_by_element_id[previous.element_id]):
            before = previous.element_id
            result[before] = (result[before][0], identity)
        result[identity] = (before, None)
        previous = element
    return result


def adjacent_prose_element_ids(document_ir: DocumentIR, element_id: str) -> tuple[str | None, str | None]:
    return prose_neighbours(document_ir).get(element_id, (None, None))


_OPEN_COMPLEMENT = re.compile(
    r"\b(?:a|an|the|at|by|from|in|into|of|on|over|through|to|under|with|"
    r"are|is|was|were|between)\Z", re.IGNORECASE,
)
_STRUCTURAL_OPENING = re.compile(
    r"^(?:\(?\d+[.)]\s|[A-Z][.)]\s|(?:fig(?:ure)?\.?|table|plate|section|chapter)\s+\d)",
    re.IGNORECASE,
)


def continues_unfinished_text(
    left: str, right: str, *, verified_prose: bool = False, declared_continuation: bool = False,
) -> bool:
    """Recognise an unfinished sentence after order and section scope have been checked."""
    ending = left.rstrip().rstrip("\"'\u201d\u2019)]}")
    opening = right.lstrip()
    if not opening or not ending or ending.endswith((".", "?", "!", ":")):
        return False
    if opening[0].islower():
        return True
    # A capital or number can start an entirely new passage. Require a
    # native prose boundary and an unfinished grammatical phrase on the left.
    return bool(
        (opening[0].isdigit() or opening[0].isupper())
        and (declared_continuation or (verified_prose and len(ending.split()) >= 3 and _OPEN_COMPLEMENT.search(ending)))
        and not _STRUCTURAL_OPENING.match(opening)
        and any(character.isalpha() for character in opening)
    )
