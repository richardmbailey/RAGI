"""Validate supplied HTML table cells without inferring missing content or spans."""

from __future__ import annotations

import hashlib
from html.parser import HTMLParser

from super_rag.ingestion.contracts import TableCell, TableStructure

_MAX_CELLS = 1_000_000
_MAX_EXTENT = 10_000


class _TableReader(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables = 0
        self.depth = 0
        self.row = -1
        self.in_row = False
        self.cell: tuple[int, int, bool, list[str]] | None = None
        self.cells: list[tuple[int, int, int, int, bool, str]] = []
        self.occupied: set[tuple[int, int]] = set()
        self.dropped = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "iframe", "object"}:
            self.dropped += 1
            return
        if self.dropped:
            return
        if tag == "table":
            self.tables += 1
            self.depth += 1
            if self.tables != 1 or self.depth != 1:
                raise ValueError("nested or multiple Marker tables are unsupported")
        elif tag == "tr":
            if self.depth != 1 or self.in_row or self.cell is not None:
                raise ValueError("invalid Marker table row")
            self.row += 1
            if self.row >= _MAX_EXTENT:
                raise ValueError("Marker table row bound exceeded")
            self.in_row = True
        elif tag in {"td", "th"}:
            if not self.in_row or self.cell is not None:
                raise ValueError("invalid nested Marker table cell")
            spans = {}
            for name, value in attrs:
                if name in {"rowspan", "colspan"}:
                    if name in spans or value is None or not value.isascii() or not value.isdigit():
                        raise ValueError("invalid Marker table span")
                    spans[name] = int(value)
            rs, cs = spans.get("rowspan", 1), spans.get("colspan", 1)
            if not 1 <= rs <= _MAX_EXTENT or not 1 <= cs <= _MAX_EXTENT:
                raise ValueError("Marker table span bound exceeded")
            self.cell = rs, cs, tag == "th", []
        elif self.cell is not None and tag in {"p", "li", "br", "div", "ul", "ol"}:
            self.cell[3].append("\n")

    def handle_data(self, data: str) -> None:
        if self.dropped:
            return
        if self.cell is not None:
            self.cell[3].append(data)
        elif data.strip():
            raise ValueError("unsupported text outside Marker table cells")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "iframe", "object"}:
            self.dropped = max(0, self.dropped - 1)
            return
        if self.dropped:
            return
        if tag in {"td", "th"}:
            if self.cell is None:
                raise ValueError("unmatched Marker table cell")
            rs, cs, header, parts = self.cell
            if (tag == "th") != header:
                raise ValueError("mismatched Marker table cell closing tag")
            column = 0
            while (self.row, column) in self.occupied:
                column += 1
            if column + cs > _MAX_EXTENT or rs * cs + len(self.occupied) > _MAX_CELLS:
                raise ValueError("Marker table cell bound exceeded")
            for y in range(self.row, self.row + rs):
                for x in range(column, column + cs):
                    if (y, x) in self.occupied:
                        raise ValueError("overlapping Marker table spans")
                    self.occupied.add((y, x))
            self.cells.append((self.row, column, rs, cs, header, " ".join("".join(parts).split())))
            self.cell = None
        elif tag == "tr":
            if self.cell is not None or not self.in_row:
                raise ValueError("unclosed Marker table cell")
            self.in_row = False
        elif tag == "table":
            if self.depth != 1 or self.in_row or self.cell is not None:
                raise ValueError("unclosed Marker table row or cell")
            self.depth = 0
        elif self.cell is not None and tag in {"p", "li", "div"}:
            self.cell[3].append("\n")


def parse_marker_table_html(
    html: str, *, element_id: str, page_index: int
) -> tuple[TableStructure, str]:
    reader = _TableReader()
    reader.feed(html)
    reader.close()
    if (
        reader.tables != 1
        or reader.depth
        or reader.in_row
        or reader.cell is not None
        or not reader.cells
    ):
        raise ValueError("incomplete Marker HTML table")
    rows = reader.row + 1
    columns = max(col + cs for _, col, _, cs, _, _ in reader.cells)
    if rows * columns > _MAX_CELLS or any(row + rs > rows for row, _, rs, _, _, _ in reader.cells):
        raise ValueError("Marker span exceeds actual table rows")
    # OCR can append an empty, short row after an otherwise complete grid.
    # Discard only that trailing padding, never missing data or a row touched
    # by a vertical span. Validate original span bounds before doing so.
    retained_extent = max(
        (row + rs for row, _, rs, _, _, text in reader.cells if text or rs > 1),
        default=0,
    )
    while rows > retained_extent and any(
        (rows - 1, col) not in reader.occupied for col in range(columns)
    ):
        rows -= 1
    cells = [cell for cell in reader.cells if cell[0] < rows]
    if any((row, col) not in reader.occupied for row in range(rows) for col in range(columns)):
        raise ValueError("Marker table contains an unspecified cell")
    identity = hashlib.sha256(element_id.encode()).hexdigest()
    table = TableStructure(
        table_id="marker-table:" + identity,
        page_index=page_index,
        element_id=element_id,
        row_count=rows,
        column_count=columns,
        cells=[
            TableCell(
                cell_id=f"table-cell:{identity}:{index}",
                row_index=row,
                column_index=col,
                row_span=rs,
                column_span=cs,
                text=text,
                element_id=f"marker-cell:{identity}:{index}",
                is_header=header,
            )
            for index, (row, col, rs, cs, header, text) in enumerate(cells)
        ],
    )
    rendered = [[""] * columns for _ in range(rows)]
    for cell in table.cells:
        rendered[cell.row_index][cell.column_index] = cell.text
    return table, "\n".join(" | ".join(row) for row in rendered)
