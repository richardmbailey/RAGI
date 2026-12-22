"""Derive bounded retrieval context from captioned, geometry-aligned PDF tables."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from typing import TYPE_CHECKING

from super_rag.ingestion.contracts import DocumentElement, DocumentIR, ElementType
from super_rag.retrieval.internal_reference_store import resolve_table_captions
from super_rag.retrieval.local_index import IndexedLeaf
from super_rag.text_mapping import should_remove_visual_line_hyphen

if TYPE_CHECKING:
    from super_rag.library.contracts import CorpusSnapshot
    from super_rag.library.store import DocumentLibraryStore

_TABLE_CAPTION = re.compile(
    r"^\s*table\s+(?:[a-z]?\d+[a-z]?|[ivxlcdm]+)\s*[:.]",
    flags=re.IGNORECASE,
)
_ROW_TOLERANCE_POINTS = 2.5
_COLUMN_TOLERANCE_POINTS = 32.0
_MAX_CAPTION_TO_HEADER_POINTS = 120.0
_MAX_TABLE_HEIGHT_POINTS = 420.0
_MAX_INTER_ROW_GAP_POINTS = 34.0
_FULL_WIDTH_FRACTION = 0.68


@dataclass(frozen=True)
class TableCompositeCell:
    page_index: int
    element_ids: tuple[str, ...]
    text: str
    routing_context: tuple[str, ...]


@dataclass(frozen=True)
class TableRoutingDerivation:
    element_contexts: dict[str, tuple[str, ...]]
    composite_cells: tuple[TableCompositeCell, ...]


class RetainedTableCompositeGuard:
    """Check caption claims in historic composites using the pinned parser record."""

    def __init__(self, store: DocumentLibraryStore, snapshot: CorpusSnapshot) -> None:
        from super_rag.library.migration import _load_retained_document_ir

        documents = {document.document_id: document for document in snapshot.documents}

        @lru_cache(maxsize=16)
        def document_bindings(document_id: str) -> tuple[dict[str, str], dict[str, str]]:
            ir = _load_retained_document_ir(store, documents[document_id])
            bindings = resolve_table_captions(ir)
            owners = {
                element.element_id: element.element_id for element in ir.elements
                if element.element_type == ElementType.table
            }
            owners.update({
                element.element_id: parent_id for element in ir.elements
                if (parent_id := element.parent_element_id) is not None and parent_id in owners
                and element.element_type == ElementType.table_cell
            })
            captions = {table_id: "" for table_id in bindings.rejected_table_ids}
            captions.update({
                table_id: (caption.text or "").strip()
                for table_id, caption in (bindings.declared | bindings.inferred).items()
            })
            return owners, captions

        self._document_bindings = document_bindings

    def permits(self, leaf: IndexedLeaf, *, require_caption: bool = False) -> bool:
        if (
            leaf.modality != "table_cell" or not leaf.leaf_id.startswith("leaf:table-cell:")
            or not leaf.routing_context or leaf.routing_context == ("Complete row",)
        ):
            return True
        caption = leaf.routing_context[0]
        if not require_caption and not leaf.text.startswith(caption + " | "):
            return True
        owners, captions = self._document_bindings(leaf.document_id)
        bindings = {owners[item] for item in leaf.element_ids if item in owners}
        if not bindings.intersection(captions):
            return True
        return len(bindings) == 1 and all(captions[body] == caption for body in bindings)


def derive_table_routing(document_ir: DocumentIR) -> TableRoutingDerivation:
    """Return routing-only caption, row, and column labels for exact source elements.

    The detector deliberately requires a conventional table caption and a repeated
    grid with at least three columns and two data rows. It does not change DocumentIR.
    """

    contexts: dict[str, tuple[str, ...]] = {}
    composite_cells: list[TableCompositeCell] = []
    bindings = resolve_table_captions(document_ir)
    table_captions = bindings.declared | bindings.inferred
    structured_ids = set()
    for table in document_ir.tables:
        structured_ids.add(table.element_id)
        structured_ids.update(cell.element_id for cell in table.cells)
        if table.caption_element_id is not None:
            structured_ids.add(table.caption_element_id)
        if table.element_id in table_captions:
            structured_ids.add(table_captions[table.element_id].element_id)
    structured_ids.update(bindings.reserved_caption_ids)
    elements_by_page: dict[int, list[DocumentElement]] = defaultdict(list)
    for element in document_ir.elements:
        if (
            element.text
            and element.text.strip()
            and element.bounding_box is not None
            and not element.requires_review
            and element.element_id not in structured_ids
        ):
            elements_by_page[element.page_index].append(element)

    for page in document_ir.pages:
        candidates = sorted(
            elements_by_page.get(page.page_index, []),
            key=lambda item: (
                item.bounding_box.y0 if item.bounding_box else 0.0,
                item.bounding_box.x0 if item.bounding_box else 0.0,
                item.element_id,
            ),
        )
        rows = _geometry_rows(candidates)
        captions = [item for item in candidates if _TABLE_CAPTION.match(item.text or "")]
        for caption_index, caption in enumerate(captions):
            next_caption_top = None
            if caption_index + 1 < len(captions):
                next_caption_box = captions[caption_index + 1].bounding_box
                assert next_caption_box is not None
                next_caption_top = next_caption_box.y0
            derived_contexts, derived_cells = _contexts_after_caption(
                caption,
                rows=rows,
                page_width=page.geometry.width,
                next_caption_top=next_caption_top,
            )
            contexts.update(derived_contexts)
            composite_cells.extend(derived_cells)
    existing = {
        (cell.page_index, cell.element_ids, cell.text) for cell in composite_cells
    }
    for cell in _structured_row_composites(document_ir, table_captions):
        identity = (cell.page_index, cell.element_ids, cell.text)
        if identity not in existing:
            composite_cells.append(cell)
            existing.add(identity)
    return TableRoutingDerivation(
        element_contexts=contexts,
        composite_cells=tuple(composite_cells),
    )


def derive_table_routing_contexts(document_ir: DocumentIR) -> dict[str, tuple[str, ...]]:
    return derive_table_routing(document_ir).element_contexts


def _structured_row_composites(
    document_ir: DocumentIR, captions: dict[str, DocumentElement],
) -> list[TableCompositeCell]:
    """Serialize only validated, review-free DocumentIR table rows for retrieval."""

    elements = {element.element_id: element for element in document_ir.elements}
    composites: list[TableCompositeCell] = []
    for table in document_ir.tables:
        caption = captions.get(table.element_id)
        caption_text = (caption.text or "").strip() if caption is not None else ""
        first_data_row = min((cell.row_index for cell in table.cells if not cell.is_header),
                             default=table.row_count)
        column_headers = sorted(
            (cell for cell in table.cells
             if cell.is_header and cell.row_index + cell.row_span <= first_data_row),
            key=lambda cell: (cell.row_index, cell.column_index),
        )
        notes = [
            elements[item] for item in table.footnote_element_ids
            if item in elements and elements[item].element_type == ElementType.footnote
        ]
        for row_index in range(table.row_count):
            cells = sorted(
                (
                    cell
                    for cell in table.cells
                    if cell.row_index <= row_index < cell.row_index + cell.row_span
                ),
                key=lambda cell: (cell.column_index, cell.cell_id),
            )
            if len(cells) < 2:
                continue
            row_elements = [elements[cell.element_id] for cell in cells]
            if any(
                element.requires_review
                or not element.text
                or element.text.strip() != cell.text.strip()
                or element.extraction_assurance.value == "unverified"
                for element, cell in zip(row_elements, cells, strict=True)
            ):
                continue
            text = " | ".join(cell.text.strip() for cell in cells if cell.text.strip())
            if not text:
                continue
            composites.append(
                TableCompositeCell(
                    page_index=table.page_index,
                    element_ids=tuple(cell.element_id for cell in cells),
                    text=text,
                    routing_context=(
                        (caption_text, "Complete row") if caption_text else ()
                    ),
                )
            )
            if row_index < first_data_row or len(notes) != len(table.footnote_element_ids):
                continue
            # Keep the legacy bare row as an alternative. The enriched row has
            # its own lineage, including the table that declares units and spans.
            fields = []
            lineage = [table.element_id]
            if caption_text and caption is not None:
                fields.append(caption_text)
                lineage.append(caption.element_id)
            for cell in cells:
                labels = [
                    header for header in column_headers
                    if header.column_index <= cell.column_index
                    and cell.column_index + cell.column_span <= header.column_index + header.column_span
                ]
                lineage.extend(header.element_id for header in labels)
                lineage.append(cell.element_id)
                value = cell.text.strip()
                if cell.unit and cell.unit.casefold() not in value.casefold().split():
                    value += f" [{cell.unit}]"
                fields.append(" / ".join([*(header.text.strip() for header in labels), value]))
            for note in notes:
                fields.append((note.text or "").strip())
                lineage.append(note.element_id)
            enriched = " | ".join(fields)
            identities = tuple(dict.fromkeys(lineage))
            contributors = [elements[item] for item in identities]
            if enriched == text or any(
                element.page_index != table.page_index or element.requires_review
                or element.extraction_assurance.value == "unverified"
                for element in contributors
            ) or any(not note.text for note in notes) or any(
                elements[header.element_id].text != header.text for header in column_headers
            ):
                continue
            composites.append(TableCompositeCell(
                page_index=table.page_index, element_ids=identities, text=enriched,
                routing_context=tuple(item for item in (caption_text, "Complete row") if item),
            ))
    return composites


def _geometry_rows(elements: list[DocumentElement]) -> list[list[DocumentElement]]:
    rows: list[list[DocumentElement]] = []
    row_y: list[float] = []
    for element in elements:
        assert element.bounding_box is not None
        for index, y0 in enumerate(row_y):
            if abs(element.bounding_box.y0 - y0) <= _ROW_TOLERANCE_POINTS:
                rows[index].append(element)
                break
        else:
            row_y.append(element.bounding_box.y0)
            rows.append([element])
    return [
        sorted(row, key=lambda item: (item.bounding_box.x0, item.element_id))  # type: ignore[union-attr]
        for _, row in sorted(zip(row_y, rows, strict=True), key=lambda item: item[0])
    ]


def _contexts_after_caption(
    caption: DocumentElement,
    *,
    rows: list[list[DocumentElement]],
    page_width: float,
    next_caption_top: float | None,
) -> tuple[dict[str, tuple[str, ...]], list[TableCompositeCell]]:
    assert caption.bounding_box is not None
    caption_bottom = caption.bounding_box.y1
    eligible = [
        row
        for row in rows
        if row[0].bounding_box is not None
        and caption_bottom < row[0].bounding_box.y0 <= caption_bottom + _MAX_TABLE_HEIGHT_POINTS
        and (next_caption_top is None or row[0].bounding_box.y0 < next_caption_top)
    ]
    header_index = next(
        (
            index
            for index, row in enumerate(eligible)
            if _row_y(row) <= caption_bottom + _MAX_CAPTION_TO_HEADER_POINTS and len(row) >= 3
        ),
        None,
    )
    if header_index is None:
        return {}, []
    header_row = eligible[header_index]
    anchors = tuple(item.bounding_box.x0 for item in header_row if item.bounding_box)
    if len(anchors) < 3:
        return {}, []

    routed_rows: list[tuple[list[DocumentElement], dict[int, list[DocumentElement]]]] = []
    previous_y: float | None = None
    for row in eligible[header_index:]:
        current_y = _row_y(row)
        if (
            previous_y is not None
            and current_y - previous_y > _MAX_INTER_ROW_GAP_POINTS
        ):
            break
        if _is_full_width_prose(row, page_width=page_width):
            break
        columns = _columns_for_row(row, anchors=anchors)
        if columns:
            routed_rows.append((row, columns))
            previous_y = current_y

    data_starts = [
        index
        for index, (_row, columns) in enumerate(routed_rows[1:], start=1)
        if 0 in columns and len(columns) >= 3
    ]
    if len(data_starts) < 2:
        return {}, []

    first_data = data_starts[0]
    headers = _column_text(routed_rows[:first_data])
    if len(headers) < 3:
        return {}, []

    result: dict[str, tuple[str, ...]] = {}
    composites: list[TableCompositeCell] = []
    caption_text = (caption.text or "").strip()
    boundaries = (*data_starts, len(routed_rows))
    for start, end in pairwise(boundaries):
        record_rows = [routed_rows[start]]
        for candidate in routed_rows[start + 1 : end]:
            record_rows.append(candidate)
        record_columns = _column_text(record_rows)
        row_labels = record_columns.get(0, "")
        if not row_labels:
            continue
        elements_by_column: dict[int, list[DocumentElement]] = defaultdict(list)
        for _row, columns in record_rows:
            for column, elements in columns.items():
                elements_by_column[column].extend(elements)
        for _row, columns in record_rows:
            for column, elements in columns.items():
                column_header = headers.get(column, "")
                for element in elements:
                    cell_text = (
                        record_columns.get(column, "")
                        if element != elements_by_column[column][0]
                        else ""
                    )
                    context = tuple(
                        dict.fromkeys(
                            item
                            for item in (
                                caption_text,
                                row_labels,
                                column_header,
                                cell_text,
                            )
                            if item and item != element.text
                        )
                    )
                    if context:
                        result[element.element_id] = context
        for column, cell_elements in sorted(elements_by_column.items()):
            if column == 0 or len(cell_elements) < 2:
                continue
            text = _join_visual_fragments(
                tuple(
                    element.text.strip()
                    for element in cell_elements
                    if element.text and element.text.strip()
                )
            )
            context = tuple(
                item for item in (caption_text, row_labels, headers.get(column, "")) if item
            )
            if text and context:
                composites.append(
                    TableCompositeCell(
                        page_index=caption.page_index,
                        element_ids=tuple(element.element_id for element in cell_elements),
                        text=text,
                        routing_context=context,
                    )
                )
        row_fields = [
            f"{headers.get(column, f'Column {column + 1}')}: {value}"
            for column, value in sorted(record_columns.items())
            if value
        ]
        row_text = " | ".join((caption_text, *row_fields))
        row_elements = tuple(
            dict.fromkeys(
                element.element_id
                for _row, columns in record_rows
                for _column, elements in sorted(columns.items())
                for element in elements
            )
        )
        if row_text and row_elements:
            composites.append(
                TableCompositeCell(
                    page_index=caption.page_index,
                    element_ids=row_elements,
                    text=row_text,
                    routing_context=(caption_text, row_labels, "Complete row"),
                )
            )
    return result, composites


def _join_visual_fragments(fragments: tuple[str, ...]) -> str:
    if not fragments:
        return ""
    text = fragments[0]
    for continuation in fragments[1:]:
        if should_remove_visual_line_hyphen(text, continuation):
            text = text[:-1] + continuation
        elif text.endswith("-") and continuation[:1].islower():
            text = text + continuation
        else:
            text = f"{text} {continuation}"
    return text


def _row_y(row: list[DocumentElement]) -> float:
    box = row[0].bounding_box
    assert box is not None
    return box.y0


def _is_full_width_prose(row: list[DocumentElement], *, page_width: float) -> bool:
    if len(row) != 1:
        return False
    box = row[0].bounding_box
    assert box is not None
    return (box.x1 - box.x0) / page_width >= _FULL_WIDTH_FRACTION


def _columns_for_row(
    row: list[DocumentElement], *, anchors: tuple[float, ...]
) -> dict[int, list[DocumentElement]]:
    columns: dict[int, list[DocumentElement]] = defaultdict(list)
    for element in row:
        box = element.bounding_box
        assert box is not None
        column = min(
            range(len(anchors)),
            key=lambda index: abs(box.x0 - anchors[index]),
        )
        if abs(box.x0 - anchors[column]) <= _COLUMN_TOLERANCE_POINTS:
            columns[column].append(element)
    return dict(columns)


def _column_text(
    rows: list[tuple[list[DocumentElement], dict[int, list[DocumentElement]]]],
) -> dict[int, str]:
    values: dict[int, list[str]] = defaultdict(list)
    for _row, columns in rows:
        for column, elements in columns.items():
            values[column].extend(
                element.text.strip()
                for element in elements
                if element.text and element.text.strip()
            )
    return {
        column: _join_visual_fragments(tuple(texts))
        for column, texts in values.items()
        if texts
    }


__all__ = [
    "TableCompositeCell",
    "TableRoutingDerivation",
    "derive_table_routing",
    "derive_table_routing_contexts",
]
