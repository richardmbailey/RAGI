"""Read a display together with both adjoining passages, keeping separate citations."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from super_rag.ragi.direct_paragraphs import _closed
from super_rag.retrieval.contracts import text_digest
from super_rag.retrieval.direct_scientific_answers.writer import MAX_PARAGRAPH_BYTES

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from super_rag.ingestion.contracts import DocumentElement
    from super_rag.ragi.saved_project_search import _Passage, _ProjectIndex
    from super_rag.retrieval.local_index import IndexedLeaf


def groups(
    index: _ProjectIndex,
    document: str,
    entries: Sequence[DocumentElement],
    section: Mapping[str, tuple[str, ...]],
) -> list[tuple[IndexedLeaf, ...]]:
    """Find formulae between prose passages common to the parser and pinned originals."""
    lookup: dict[str, list[IndexedLeaf]] = defaultdict(list)
    for leaf in index.leaves.values():
        if leaf.document_id == document:
            for key in leaf.element_ids:
                lookup[key].append(leaf)
    relations: dict[str, list[str]] = defaultdict(list)
    for key, owner in index.read_together.items():
        if owner.document_id == document:
            relations[owner.leaf_id].append(key)

    def original(element: DocumentElement) -> IndexedLeaf | None:
        match = lookup[element.element_id]
        if len(match) != 1 or element.requires_review:
            return None
        source = match[0]
        if (
            source.element_ids != (element.element_id,)
            or source.modality not in {"paragraph", "formula"}
            or source.modality != element.element_type.value
            or source.text != element.text
            or source.content_digest != text_digest(source.text)
            or len(source.text.encode()) > MAX_PARAGRAPH_BYTES
            or source.generation_id != index.snapshot.generation.generation_id
            or source.page_index != element.page_index
            or section.get(element.element_id) != source.heading_path
        ):
            return None
        return source

    native = [original(e) for e in entries]

    def block(i: int) -> IndexedLeaf | None:
        item = native[i]
        if item is None or item.modality == "formula":
            return item
        p = index.read_together.get(item.leaf_id)
        if p is None:
            return None if index.split_prose_companions(item) else item
        offset = i - (item.source_order - p.source_order)
        span = native[offset : offset + len(p.element_ids)] if offset >= 0 else []
        if (
            len(span) != len(p.element_ids)
            or tuple(s.element_ids[0] for s in span if s is not None) != p.element_ids
            or p.content_digest != text_digest(p.text)
            or not _closed(index, relations[p.leaf_id], p)
        ):
            return None
        return p

    # Discover the full linked run from the retained layout before deciding
    # whether its sources are usable. A missing correction invalidates both
    # sides of the connecting phrase, including a multi-line paragraph.
    def formula(j: int) -> bool:
        return entries[j].element_type.value == "formula" or any(
            src.modality == "formula" for src in lookup[entries[j].element_id]
        )

    result: list[tuple[IndexedLeaf, ...]] = []
    i = 0
    while i < len(entries):
        if not formula(i):
            i += 1
            continue
        start = i
        left = block(start - 1) if start else None
        joined: list[IndexedLeaf | None] = [left]
        while True:
            while i < len(entries) and formula(i):
                joined.append(native[i])
                i += 1
            right = block(i) if i < len(entries) else None
            joined.append(right)
            if right is None or right.modality != "paragraph":
                break
            following = i + len(right.element_ids)
            if following >= len(entries) or not formula(following):
                break
            i = following
        if not left or not right:
            continue
        seq = native[start - 1 : i + 1]
        first = seq[0]
        if (
            first is None
            or left.modality != "paragraph"
            or right.modality != "paragraph"
            or any(value is None for value in joined)
            or any(
                not line
                or line.page_index != first.page_index
                or line.heading_path != first.heading_path
                or line.source_order != first.source_order + n
                for n, line in enumerate(seq)
            )
        ):
            continue
        result.append(tuple(p for p in joined if p is not None))
    return result


def verified(index: _ProjectIndex, document: str) -> list[tuple[IndexedLeaf, ...]]:
    from super_rag.ingestion.heading_scope import derive_heading_scope
    from super_rag.ingestion.reading_order import ordered_elements
    from super_rag.library.migration import _load_retained_document_ir

    if index.corpus is None or not any(
        row.modality == "formula" and row.document_id == document for row in index.leaves.values()
    ):
        return []
    ir = _load_retained_document_ir(index.corpus, index.documents[document])
    return groups(
        index, document, ordered_elements(ir), derive_heading_scope(ir).section_path_by_element_id
    )


def attach(
    index: _ProjectIndex,
    chosen: dict[str, _Passage],
    limit: int,
    remaining: int,
    previous: set[str],
    protected: set[str],
) -> tuple[list[list[str]], int]:
    """Use spare places only. A missing side, duplicate or oversized group stays unexpanded."""
    from super_rag.ragi.saved_project_search import _Passage, _scoped_leaf_key

    def key(leaf: IndexedLeaf) -> str:
        return "source-leaf:" + _scoped_leaf_key(index.project, leaf.leaf_id)

    # All anchors have been ranked and authorised under a single Topic.
    if len(chosen) > limit or remaining < 0:
        raise ValueError("invalid evidence allowance")
    candidates = {}
    for document in dict.fromkeys(p.leaf.document_id for p in chosen.values()):
        for group in verified(index, document):
            for item in group:
                candidates[key(item)] = group
    attached = []
    spent = 0
    occupied = {(p.leaf.document_id, k) for p in chosen.values() for k in p.leaf.element_ids}
    visited: set[str] = set()
    for anchor in list(chosen):
        if anchor in visited or anchor not in candidates:
            continue
        group = candidates[anchor]
        by_id = {key(p): p for p in group}
        if len(by_id) != len(group) or any(
            chosen[k].leaf != v
            or chosen[k].project != index.project
            or chosen[k].document != index.documents[v.document_id]
            for k, v in by_id.items()
            if k in chosen
        ):
            raise ValueError("display change at ranked anchor")
        visited.update(by_id)
        extra = {k: v for k, v in by_id.items() if k not in chosen}
        if (
            by_id.keys() & protected
            or extra.keys() & previous
            or len(chosen) + len(extra) > limit
            or any(
                occupied.intersection((v.document_id, t) for t in v.element_ids)
                or v.leaf_id in index.issued
                for v in extra.values()
            )
        ):
            continue
        charge = sum(len(v.text.encode()) for v in extra.values())
        if spent + charge > remaining:
            continue
        for k, v in extra.items():
            if v.leaf_id not in index.leaves:
                index.issued[v.leaf_id] = v
            chosen[k] = _Passage(index.project, index.documents[v.document_id], v)
            occupied.update((v.document_id, t) for t in v.element_ids)
        attached.append(list(by_id))
        spent += charge
    if attached:
        # Keep rank between independent results. Within each display, give
        # the reader the source order even if the hit was its final line.
        order = {k: group_ids for group_ids in attached for k in group_ids}
        sequence = {k: chosen[k] for lead in chosen for k in order.get(lead, [lead])}
        chosen.clear()
        chosen.update(sequence)
    return attached, spent
