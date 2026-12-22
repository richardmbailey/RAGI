"""Read original lines across a layout break without changing the indexed text."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Iterator
from itertools import pairwise

from super_rag.ingestion.contracts import (
    DocumentElement,
    DocumentIR,
    ElementType,
    ExtractionAssurance,
)
from super_rag.ingestion.reading_order import (
    continues_unfinished_text,
    in_page_margin,
    is_marginal_page_number,
    ordered_elements,
)
from super_rag.retrieval.contracts import text_digest
from super_rag.retrieval.local_index import IndexedLeaf

_WORD = re.compile(r"[^\W\d_]+")
_PREFIX = re.compile(r"([^\W\d_]{2,})[-\u2010\u00ad]\s*$")
_SUFFIX = re.compile(r"^\s*([^\W\d_]{2,})\b")
_STOP = re.compile(r"""[.?!]["'\u2019”)\]]*\s*$""")


class SourceLayout:
    """Join the validated parser record to unambiguous, exact originals in this snapshot."""

    def __init__(self, ir: DocumentIR, leaves: Iterable[IndexedLeaf]):
        self.lines = ordered_elements(ir)
        self.pages = {page.page_index: page.geometry for page in ir.pages}
        self.originals: dict[str, IndexedLeaf | None] = {}
        for item in leaves:
            if item.document_id == ir.document_id and len(item.element_ids) == 1:
                key = item.element_ids[0]
                self.originals[key] = None if key in self.originals else item
        incoming: dict[str, set[str]] = defaultdict(set)
        outgoing: dict[str, set[str]] = defaultdict(set)
        for edge in ir.reading_order:
            if edge.relation in {"next", "continuation"}:
                incoming[edge.to_element_id].add(edge.from_element_id)
                outgoing[edge.from_element_id].add(edge.to_element_id)
        self.next = {
            a: b
            for a, targets in outgoing.items()
            if len(targets) == 1
            for b in targets
            if len(incoming[b]) == 1
        }

    def located(self, line: DocumentElement) -> bool:
        page = self.pages[line.page_index]
        box = line.bounding_box
        return bool(
            page
            and box
            and box.x1 > box.x0
            and box.y1 > box.y0
            and line.coordinate_space_id == page.coordinate_space_id
            and line.extraction_assurance != ExtractionAssurance.unverified
        )

    def placed(self, line: DocumentElement) -> bool:
        return not line.requires_review and self.located(line)

    def original(self, line: DocumentElement) -> IndexedLeaf | None:
        item = self.originals.get(line.element_id)
        if (
            item is None
            or not line.text
            or line.text != item.text
            or line.requires_review
            or line.extraction_assurance == ExtractionAssurance.unverified
            or line.page_index != item.page_index
            or item.modality != line.element_type.value
            or item.content_digest != text_digest(item.text)
        ):
            return None
        return item

    def aligned(self, previous: DocumentElement, line: DocumentElement) -> bool:
        """Successive lines on the same baseline grid with a common left margin."""
        a, b = previous.bounding_box, line.bounding_box
        if (
            not a
            or not b
            or previous.page_index != line.page_index
            or self.next.get(previous.element_id) != line.element_id
            or not self.located(previous)
            or not self.located(line)
        ):
            return False
        h = a.y1 - a.y0
        return (
            abs(a.x0 - b.x0) <= 0.6 * h
            and -0.35 * h <= b.y0 - a.y1 <= 0.65 * h
            and 0.65 * h <= b.y1 - b.y0 <= 1.55 * h
        )

    def _turn(self, left: DocumentElement, right: DocumentElement) -> bool:
        a, b = left.bounding_box, right.bounding_box
        if not a or not b or not self.placed(left) or not self.placed(right):
            return False
        page = self.pages[left.page_index]
        following = self.pages[right.page_index]
        if not page or not following:
            return False
        h = a.y1 - a.y0
        if not (a.y1 >= 0.8 * page.height and 0.7 * h <= b.y1 - b.y0 <= 1.4 * h):
            return False
        if left.page_index == right.page_index:
            return a.x0 < page.width / 2 < b.x0 and 0 < b.x0 - a.x1 < 5 * h and a.y0 - b.y1 > 4 * h
        return (
            left.page_index + 1 == right.page_index
            and b.y0 <= 0.2 * following.height
            and left.section_path == right.section_path
        )

    def uncertain_turns(
        self,
        neighbours: dict[str, tuple[str | None, str | None]],
    ) -> Iterator[tuple[str, str]]:
        """An ordinary lowercase opening cannot prove a split across columns."""
        by_id = {line.element_id: line for line in self.lines}
        for key, (_, following) in neighbours.items():
            if following is None:
                continue
            left, right = by_id[key], by_id[following]
            if _PREFIX.search(left.text or "") and self._turn(left, right):
                yield key, following

    def split_words(
        self,
        neighbours: dict[str, tuple[str | None, str | None]],
    ) -> Iterator[tuple[IndexedLeaf, ...]]:
        """Require independent spelling and a unique layout path.

        Section names may lag behind the text when the parser changes columns.
        Permit that discrepancy only at the actual split word. Never publish a
        reconstructed word or treat the intervening page number as evidence.
        """
        words = None
        for i, left in enumerate(self.lines[:-1]):
            prefix = _PREFIX.search(left.text or "")
            if (
                not prefix
                or not i
                or not self.placed(self.lines[i - 1])
                or not self.aligned(self.lines[i - 1], left)
            ):
                continue
            j = i + 1
            following = neighbours.get(left.element_id, (None, None))[1]
            skipped_running_text = False
            while j < min(i + 3, len(self.lines)):
                margin = self.lines[j]
                page = self.pages[margin.page_index]
                if (
                    margin.element_id == following
                    or margin.element_type != ElementType.paragraph
                    or not self.placed(margin)
                    or not in_page_margin(margin, page)
                ):
                    break
                if is_marginal_page_number(margin, page):
                    if (margin.text or "").strip() != str(margin.page_index + 1):
                        break
                else:
                    # Only prose_neighbours may establish a repeated running
                    # header or footer. Never skip marginal prose on position alone.
                    skipped_running_text = True
                j += 1
            if j == len(self.lines):
                continue
            right = self.lines[j]
            if skipped_running_text and following != right.element_id:
                continue
            suffix = _SUFFIX.match(right.text or "")
            if not suffix or not suffix[1].islower() or not self._turn(left, right):
                continue
            if words is None:
                words = {
                    word.casefold()
                    for e in self.lines
                    if e.element_type == ElementType.paragraph and self.placed(e) and self.original(e)
                    for word in _WORD.findall(e.text or "")
                }
            if (prefix[1] + suffix[1]).casefold() not in words:
                continue
            end = self._ending(j)
            if end is None:
                # Retain an existing verified pair even if the rest of its
                # sentence extends beyond this small reading allowance.
                if following != right.element_id:
                    continue
                end = j
            path = self.lines[i : end + 1]
            if any(self.next.get(a.element_id) != b.element_id for a, b in pairwise(path)):
                continue
            if any(line.element_type != ElementType.paragraph for line in path):
                continue
            items = [item for line in path if (item := self.original(line)) is not None]
            if len(items) != len(path) or any(
                a.generation_id != b.generation_id or a.source_order + 1 != b.source_order
                for a, b in pairwise(items)
            ):
                continue
            group = (items[0], *items[j - i :])
            if all(
                a.next_leaf_id in (None, b.leaf_id) and b.previous_leaf_id in (None, a.leaf_id)
                for a, b in pairwise(group)
            ):
                yield group

    def _ending(self, start: int) -> int | None:
        for pos in range(start, min(start + 3, len(self.lines))):
            line = self.lines[pos]
            if pos > start:
                previous = self.lines[pos - 1]
                if (
                    line.section_path != previous.section_path
                    or not self.aligned(previous, line)
                    or not continues_unfinished_text(
                        previous.text or "", line.text or "", verified_prose=True
                    )
                ):
                    return None
            if _STOP.search(line.text or ""):
                return pos
        return None
