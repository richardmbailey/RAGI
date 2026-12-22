"""Use only positions of retained native text in simple aligned tables.

A layout supplies local line labels for the reader. It cannot add an observation,
settle the scientific meaning of a comparison or change an original quotation.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise

from . import quantities, reading, scale

_CAPTION = re.compile(r"Table\s+((?:[A-Z]?\d+)|[IVX]+)\b", re.I)
# Whole cells and explicit unscaled units only. No log scale or multiplier is inferred.
_NUMBER = re.compile(r"[+\u2212-]?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?")
_HEADING = re.compile(
    rf"(?:[^\W\d_]+|[^\W\d_]\s+[^\W\d_]+)\s+\(({quantities.PHYSICAL}|cm|mm|km|m|%|°C|°F)\)"
)
_FACTOR = re.compile(
    r"(?:[\u00d7\u00f7*^/⁰¹²³⁴⁵⁶⁷⁸⁹]|10\s*[eE+\-\u2212]\s*\d|"
    r"\b(?i:hundreds?|thousands?|millions?|billions?|log\d*|ln|logarithm(?:ic|s)?|"
    r"scaled|multiplied|divided)\b|\b[xX]\s*[0-9])"
)
NOTE = (
    "\nPositions of original table text. Each list gives the caption label, the "
    "column labels, then aligned rows in that order. Check the actual text, units "
    "and row identities. Cite the heading, row label and value for a calculation. "
    "There may be other columns.\n"
)


@dataclass(frozen=True, slots=True)
class Placed:
    """One text element on a single page. Unavailable elements can block a match."""

    source: str | None
    left: float
    top: float
    right: float
    bottom: float
    prose: bool = True

    @property
    def height(self) -> float:
        return self.bottom - self.top


def is_caption(text: str) -> bool:
    return bool(_CAPTION.match(text))


def bands(page: Sequence[Placed]) -> list[list[Placed]]:
    """Disallow partial overlaps that could attach a sign, exponent or another row."""
    result: list[list[Placed]] = []
    for cell in sorted(page, key=lambda c: (c.top, c.left)):
        if not all(
            math.isfinite(n) for n in (cell.left, cell.right, cell.top, cell.bottom)
        ) or not (0 <= cell.left < cell.right and 0 <= cell.top < cell.bottom):
            raise ValueError("invalid text position")
        if not result or cell.top >= max(c.bottom for c in result[-1]):
            result.append([])
        result[-1].append(cell)
    return [sorted(g, key=lambda c: c.left) for g in result]


def aligned(row: Sequence[Placed]) -> bool:
    height = min(c.bottom for c in row) - max(c.top for c in row)
    return height >= 0.60 * max(c.height for c in row) and all(
        b.left - a.right > 0.35 * min(a.height, b.height) for a, b in pairwise(row)
    )


def columns(
    page: Sequence[Placed], labels: Mapping[str, str], book: reading.Reading
) -> Iterable[reading.Table]:
    def label(cell: Placed) -> str:
        return labels[cell.source] if cell.source is not None else ""

    def text(cell: Placed) -> str:
        key = label(cell)
        return book.index[key].text if key else ""

    rows = bands(page)
    for i, heads in enumerate(rows[1:], 1):
        if len(heads) < 3 or len(rows[i - 1]) != 1 or not aligned(heads):
            continue
        caption = rows[i - 1][0]
        base = heads[0]
        if not is_caption(text(caption)) or (
            abs(caption.left - base.left) > 0.2 * base.height
            or base.top - caption.bottom > 3 * base.height
        ):
            continue
        # At a right-hand exclusion stop at the last intact column. Never
        # cross an unavailable heading or use its cells under a different label.
        width = next((j for j, h in enumerate(heads) if not label(h)), len(heads))
        if width < 3 or (
            width < len(heads) and heads[width].left - heads[width - 1].right < base.height
        ):
            continue
        previous = base
        cells = []
        for row in rows[i + 1 :]:
            if len(row) != len(heads) or row[0].top - previous.bottom > base.height:
                break
            if (
                not aligned(row)
                or (width < len(heads) and row[width].left - row[width - 1].right < base.height)
                or not any(c.isalnum() for c in text(row[0]))
                or any(
                    abs(c.left - h.left) > 0.12 * min(c.height, h.height)
                    for c, h in zip(row, heads, strict=True)
                )
                or any(not label(c) for c in row[:width])
            ):
                break
            if not all(_NUMBER.fullmatch(text(c)) for c in row[1:width]):
                break
            cells.append(tuple(label(c) for c in row[:width]))
            previous = row[0]
        if len(cells) >= 2:
            yield reading.Table(
                label(caption), tuple(label(c) for c in heads[:width]), tuple(cells)
            )


def attach(book: reading.Reading, tables: tuple[reading.Table, ...]) -> reading.Reading:
    """Append only pointers. Keep this map separate from the original text."""
    if type(tables) is not tuple or any(type(t) is not reading.Table for t in tables):
        raise ValueError("not a set of original table labels")
    if not tables:
        return book
    book.validate()
    seen = {k for t in book.tables for k in t.labels()}
    for t in tables:
        for label in t.labels():
            if label in seen or label not in book.index:
                raise ValueError("overlapping or unavailable table location")
            seen.add(label)
        page = {
            (book.index[k].paper, book.index[k].page, book.index[k].version) for k in t.labels()
        }
        if (
            len(page) != 1
            or not is_caption(book.index[t.caption].text)
            or len(t.columns) < 3
            or len(t.rows) < 2
            or any(
                len(row) != len(t.columns)
                or not any(c.isalnum() for c in book.index[row[0]].text)
                or any(not _NUMBER.fullmatch(book.index[k].text) for k in row[1:])
                for row in t.rows
            )
        ):
            raise ValueError("inconsistent table locations")
    text = (
        book.text
        + NOTE
        + json.dumps([[t.caption, t.columns, *t.rows] for t in tables], separators=(",", ":"))
    )
    if len(text.encode()) > reading.MAX_BYTES:
        raise reading.ReadingCapacityError("aligned table locations exceed reading capacity")
    return replace(book, text=text, tables=book.tables + tables, fingerprint="").sealed()


def selected(book: reading.Reading, full: reading.Reading) -> reading.Reading:
    """Restore complete layouts. A partial selection must never turn a measurement into a count."""
    complete = tuple(t for t in full.tables if set(t.labels()) <= book.index.keys())
    blocked = {k for t in full.tables if t not in complete for row in t.rows for k in row}
    blocked.update(full.unbound_cells)
    missing = tuple(sorted(blocked & book.index.keys()))
    additions = tuple(t for t in complete if t not in book.tables)
    amended = attach(book, additions)
    if amended.unbound_cells == missing:
        return amended
    return replace(amended, unbound_cells=missing, fingerprint="").sealed()


def possible_pairs(book: reading.Reading) -> Iterable[tuple[str, str]]:
    for key, left in book.index.items():
        label = key[0] + str(left.order + 1)
        right = book.index.get(label)
        if (
            right and left.version and left.paper == right.paper
            and left.page == right.page and left.version == right.version
            and scale.possible_wrap(left.text, right.text)
        ):
            yield key, label


def _neighbours(left: Placed, right: Placed, page: Sequence[Placed]) -> bool:
    """Require two successive, aligned prose lines in the same column."""
    h = min(left.height, right.height)
    if not (
        left.prose and right.prose and h > 0 and max(left.height, right.height) <= 1.6 * h
        and abs(left.left - right.left) <= 0.5 * h
        and -0.15 * h <= right.top - left.bottom <= 0.8 * h
        and left.right - left.left >= 6 * h and right.right - right.left >= 2 * h
    ):
        return False
    return not any(
        p is not left and p is not right
        and p.top < right.bottom and p.bottom > left.top
        and p.left < max(left.right, right.right) and p.right > min(left.left, right.left)
        for p in page
    )


def annotate(book: reading.Reading, pages: Iterable[Sequence[Placed]]) -> reading.Reading:
    book.validate()
    if book.tables:
        raise ValueError("table positions already assigned")
    labels = {x.source: k for k, x in book.index.items()}
    seen: set[str] = set()
    tables: list[reading.Table] = []
    possible = dict(possible_pairs(book))
    confirmed = []
    for page in pages:
        if not isinstance(page, Sequence) or any(type(p) is not Placed for p in page):
            raise ValueError("original text positions required")
        addresses = set()
        for cell in page:
            if cell.source is None:
                continue
            if cell.source in seen or cell.source not in labels:
                raise ValueError("duplicate or unknown table source")
            seen.add(cell.source)
            line = book.index[labels[cell.source]]
            addresses.add((line.paper, line.page, line.version))
        if len(addresses) > 1:
            raise ValueError("multiple documents or pages in one layout")
        if any(cell.source and is_caption(book.index[labels[cell.source]].text) for cell in page):
            tables.extend(columns(page, labels, book))
        placed = {labels[p.source]: p for p in page if p.source}
        for key, left in placed.items():
            other = possible.get(key)
            if other and other in placed and _neighbours(left, placed[other], page):
                confirmed.append((key, other))
    result = attach(book, tuple(tables))
    if not confirmed:
        return result
    blocked = {k for t in result.tables for k in t.labels()} | set(result.unbound_cells)
    pairs = tuple((a, b) for a, b in confirmed if a not in blocked and b not in blocked)
    return replace(result, continuations=pairs, fingerprint="").sealed()


def units(book: reading.Reading, local: Mapping[str, reading.Line]) -> dict[str, str | None]:
    """Bind the unit of a cell only to the same paragraph's heading and row key."""
    results: dict[str, str | None] = dict.fromkeys(k for k in book.unbound_cells if k in local)
    for t in book.tables:
        for row in t.rows:
            results.update(dict.fromkeys(k for k in row if k in local))
        title = _CAPTION.sub("", book.index[t.caption].text, count=1)
        if any(c.isnumeric() for c in title) or _FACTOR.search(title):
            continue
        for k, label in enumerate(t.columns[1:], 1):
            h = _HEADING.fullmatch(book.index[label].text)
            if h and label in local and not _FACTOR.search(book.index[label].text):
                for row in t.rows:
                    if (
                        row[k] in local
                        and row[0] in local
                        and not _FACTOR.search(book.index[row[0]].text)
                    ):
                        results[row[k]] = h[1]
    return results
