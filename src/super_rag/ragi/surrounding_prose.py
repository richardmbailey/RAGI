"""Select nearby original prose within a question's existing reading allowance."""

from collections.abc import Mapping

from super_rag.retrieval.contracts import text_digest
from super_rag.retrieval.local_index import IndexedLeaf

Links = Mapping[str, tuple[str | None, str | None]]


def _original(item: IndexedLeaf, key: str) -> bool:
    return (
        item.leaf_id == key
        and item.modality == "paragraph"
        and len(item.element_ids) == 1
        and item.content_digest == text_digest(item.text)
    )


def _step(
    start: IndexedLeaf,
    direction: int,
    leaves: Mapping[str, IndexedLeaf],
    links: Links,
) -> IndexedLeaf | None:
    adjacent = links.get(start.leaf_id)
    if not adjacent or adjacent[0] == adjacent[1]:
        return None
    key = adjacent[direction]
    if not key:
        return None
    other = leaves.get(key)
    reverse = links.get(key)
    if (
        not reverse
        or reverse[0] == reverse[1]
        or reverse[1 - direction] != start.leaf_id
        or other is None
        or not _original(other, key)
        or start.document_id != other.document_id
        or start.generation_id != other.generation_id
        or start.page_index != other.page_index
        or start.heading_path != other.heading_path
        or start.element_ids == other.element_ids
    ):
        return None
    left, right = (start, other) if direction else (other, start)
    if (
        left.source_order + 1 != right.source_order
        or left.next_leaf_id not in (None, right.leaf_id)
        or right.previous_leaf_id not in (None, left.leaf_id)
    ):
        return None
    return other


def original_window(
    anchor: IndexedLeaf,
    leaves: Mapping[str, IndexedLeaf],
    links: Links,
    *,
    radius: int = 2,
) -> tuple[IndexedLeaf, ...]:
    """Follow bounded reciprocal parser edges either way. Do not jump a gap."""
    if leaves.get(anchor.leaf_id) != anchor or not _original(anchor, anchor.leaf_id):
        return ()
    group = [anchor]
    for direction in (0, 1):
        current = anchor
        for _ in range(radius):
            found = _step(current, direction, leaves, links)
            if found is None:
                break
            group.append(found)
            current = found
    if len({item.element_ids for item in group}) != len(group):
        return ()
    return tuple(sorted(group, key=lambda item: item.source_order))


def fit_windows(
    initial: tuple[str, ...],
    protected: set[str],
    windows: Mapping[str, tuple[str, ...]],
    lengths: Mapping[str, int],
) -> tuple[tuple[str, ...], dict[str, list[str]], dict[str, str]]:
    """Keep the leading and required originals. Fit whole windows, then unused ranked hits.

    A shared passage costs one slot. If no new original fits, leave ranking untouched.
    Only a member of the initial selection can propose a window.
    """
    fixed = protected.union(initial[:2])
    selected = dict.fromkeys(key for key in initial if key in fixed)
    remaining = sum(lengths[key] for key in initial if key not in selected)

    anchors: dict[str, list[str]] = {}
    unavailable: dict[str, str] = {}
    original = set(initial)

    def include(group: tuple[str, ...], anchor: str | None = None) -> None:
        nonlocal remaining
        extra = dict.fromkeys(key for key in group if key not in selected)
        cost = sum(lengths[key] for key in extra)
        if len(selected) + len(extra) > len(initial) or cost > remaining:
            if anchor is not None:
                unavailable[anchor] = (
                    "passage_limit" if len(selected) + len(extra) > len(initial) else "text_limit"
                )
            return
        selected.update(extra)
        remaining -= cost
        if anchor is not None:
            for key in extra:
                if key not in original:
                    anchors[key] = [anchor]
            if not extra:
                unavailable[anchor] = "already_included"

    for key in initial:
        if key in windows:
            include(windows[key], key)
        else:
            include((key,))
    for key in initial:
        include((key,))
    return (tuple(selected) if anchors else initial), anchors, unavailable


def join_companions(
    groups: dict[str, tuple[str, ...]], lead: str, required: tuple[str, ...]
) -> None:
    """The reader checks companions in one step, so bind all parts of a split sentence."""
    complete = dict.fromkeys((lead, *required))
    pending = list(complete)
    while pending:
        for other in groups.get(pending.pop(), ()):
            if other not in complete:
                complete[other] = None
                pending.append(other)
    for key in complete:
        groups[key] = tuple(other for other in complete if key != other)
