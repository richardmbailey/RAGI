"""Offer nearby paragraphs as separate sources. Distance never proves continuity."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from super_rag.ragi.direct_paragraphs import _closed, _whole
from super_rag.retrieval.contracts import text_digest

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from super_rag.ragi.saved_project_search import _ProjectIndex
    from super_rag.retrieval.local_index import IndexedLeaf


MAX_DISTANCE = 32


def require_catalogue(index: _ProjectIndex) -> None:
    from super_rag.ragi.paper_reading import _unchanged

    _unchanged(index)
    if index.pinned_reading is None or index.read_together is not index.pinned_reading:
        raise ValueError("changed original paragraph catalogue")


def separate(
    index: _ProjectIndex,
    anchor: IndexedLeaf,
    boundaries: Sequence[IndexedLeaf],
    window: tuple[IndexedLeaf, ...],
    previous: set[str],
    remaining: int,
    check: Callable[[], None],
    current: frozenset[str] = frozenset(),
) -> tuple[IndexedLeaf, ...]:
    """Find at most one intact, unread paragraph on either side of the cited text.

    Return its nearest original line to the normal selection and admission path.
    A running header or page break between paragraphs does not connect them.
    """
    from super_rag.ragi.saved_project_search import _scoped_leaf_key

    require_catalogue(index)

    def known(k: str) -> bool:
        return "source-leaf:" + _scoped_leaf_key(index.project, k) in previous

    if (
        anchor.generation_id != index.project.corpus_generation_id
        or anchor.content_digest != text_digest(anchor.text)
        or any(
            index.leaves[x.leaf_id] != x or x.content_digest != text_digest(x.text)
            for x in boundaries
        )
        or (anchor.leaf_id in index.issued and not _whole(list(boundaries), anchor))
    ):
        raise ValueError("changed location for nearby reading")
    left, right = boundaries[0], boundaries[-1]
    groups: dict[str, list[str]] = defaultdict(list)
    items: dict[str, IndexedLeaf] = {}
    for i, (k, p) in enumerate(index.read_together.items()):
        if i % 256 == 0:
            check()
        if p.document_id != anchor.document_id or (
            p.leaf_id in index.issued and p.leaf_id not in current
        ):
            continue
        if items.setdefault(p.leaf_id, p) != p:
            raise ValueError("conflicting nearby paragraph")
        groups[p.leaf_id].append(k)
    # The ordinary reciprocal window will be offered first. Reserve space
    # for any paragraphs it might open, without charging twice for one group.
    reserved = {
        block.leaf_id: len(block.text.encode())
        for line in window
        if (block := index.read_together.get(line.leaf_id)) and block.leaf_id not in index.issued
    }
    remaining -= sum(reserved.values())
    occupied = {x.leaf_id for x in (*boundaries, *window)}
    choices: dict[int, tuple[int, str, IndexedLeaf]] = {}
    for n, (k, members) in enumerate(groups.items()):
        if n % 128 == 0:
            check()
        p = items[k]
        if not occupied.isdisjoint(members):
            continue
        end = p.source_order + len(members) - 1
        if p.source_order > right.source_order:
            direction = 1
            distance = p.source_order - right.source_order
        elif end < left.source_order:
            direction = -1
            distance = left.source_order - end
        else:
            continue
        if distance > MAX_DISTANCE or (p.page_index - anchor.page_index) * direction not in {0, 1}:
            continue
        if known(k) or any(known(line) for line in members):
            continue
        if (
            p.generation_id != anchor.generation_id
            or p.content_digest != text_digest(p.text)
            or k in index.leaves
            or any(index.leaves[t].leaf_id != t for t in members)
        ):
            raise ValueError("stale neighbouring text")
        if not _closed(index, members, p):
            continue
        line = min((index.leaves[x] for x in members), key=lambda x: direction * x.source_order)
        if direction not in choices or (distance, k) < choices[direction][:2]:
            choices[direction] = (distance, k, line)
    check()
    result = []
    for direction in (1, -1):
        if direction in choices:
            _, k, line = choices[direction]
            cost = len(items[k].text.encode())
            if k not in current and cost <= remaining:
                remaining -= cost
                result.append(line)
    return tuple(result)
