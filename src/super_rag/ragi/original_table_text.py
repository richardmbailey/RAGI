"""Recover aligned table text from the authenticated, already retained document."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from super_rag.ingestion.contracts import ElementType, ExtractionAssurance
from super_rag.library.migration import _load_retained_document_ir
from super_rag.retrieval.direct_scientific_answers import reading, tabular

if TYPE_CHECKING:
    from collections.abc import Mapping

    from super_rag.library.contracts import StoredDocument
    from super_rag.library.store import DocumentLibraryStore
    from super_rag.retrieval.local_index import IndexedLeaf

_TEXT = {
    ElementType.paragraph,
    ElementType.heading,
    ElementType.line,
    ElementType.caption,
    ElementType.table_cell,
}


def locate(
    book: reading.Reading,
    store: DocumentLibraryStore | None,
    documents: Mapping[str, StoredDocument],
    leaves: Mapping[str, IndexedLeaf],
    generation: str,
) -> tuple[tuple[tabular.Placed, ...], ...]:
    """Use only eligible text, with one unambiguous link to its page and position.

    Missing geometry precludes a layout check for the page. An unadmitted
    element can interrupt an alignment but contributes no text or label.
    """
    book.validate()
    if store is None:
        return ()
    needed: dict[str, set[int]] = defaultdict(set)
    for original in book.index.values():
        if tabular.is_caption(original.text):
            needed[original.paper].add(original.page - 1)

    for label, _ in tabular.possible_pairs(book):
        line = book.index[label]
        needed[line.paper].add(line.page - 1)

    pages: list[list[tabular.Placed]] = []
    for key, selected in needed.items():
        doc = documents[key]
        if doc.document_id != key:
            raise ValueError("different article")
        ir = _load_retained_document_ir(store, doc)
        if (ir.document_id, ir.document_version, ir.raw_file_hash.digest) != (
            key,
            doc.document_version,
            doc.raw_digest,
        ):
            raise ValueError("different extraction or edition")
        approved: dict[str, reading.Line] = {}
        prefix: int | None = None
        for line in book.index.values():
            if line.paper != key or line.page - 1 not in selected:
                continue
            leaf = leaves.get(line.leaf)
            if (
                leaf is None
                or generation != leaf.generation_id
                or line.leaf != leaf.leaf_id
                or leaf.document_id != key
                or line.title != doc.original_name
                or line.text != leaf.text
                or line.digest != leaf.content_digest
                or line.page != leaf.page_index + 1
                or line.order != leaf.source_order % 1_000_000
            ):
                raise ValueError("table text or location changed")
            origin_order = leaf.source_order // 1_000_000
            if prefix is not None and origin_order != prefix:
                raise ValueError("inconsistent original order")
            prefix = origin_order
            if len(leaf.element_ids) == 1:
                element = leaf.element_ids[0]
                if element in approved:
                    raise ValueError("repeated element")
                approved[element] = line
        blocked: set[int] = set()
        spaces: dict[int, str] = {}
        boxes: dict[int, list[tabular.Placed]] = defaultdict(list)
        for entry in ir.elements:
            page = entry.page_index
            if page not in selected:
                continue
            b = entry.bounding_box
            origin = entry.coordinate_space_id
            if b is None or not origin or spaces.setdefault(page, origin) != origin:
                blocked.add(page)
                continue
            row = approved.get(entry.element_id)
            allowed = (
                row is not None
                and row.page == page + 1
                and entry.document_id == key
                and entry.document_version == doc.document_version
                and entry.text == row.text
                and entry.element_type in _TEXT
                and not entry.requires_review
                and entry.extraction_assurance != ExtractionAssurance.unverified
            )
            boxes[page].append(
                tabular.Placed(
                    row.source if row and allowed else None,
                    float(b.x0),
                    float(b.y0),
                    float(b.x1),
                    float(b.y1),
                    prose=entry.element_type in {ElementType.paragraph, ElementType.line},
                )
            )
        pages.extend(boxes[p] for p in sorted(boxes.keys() - blocked))
    return tuple(tuple(page) for page in pages)
