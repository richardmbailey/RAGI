"""Read a ranked line in its existing paragraph when all the original words survive."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from itertools import pairwise
from typing import TYPE_CHECKING

from super_rag.library.provider import paragraph_evidence_leaves, paragraph_evidence_source_lineage
from super_rag.retrieval.answer_detail import AdaptiveContextMode
from super_rag.retrieval.contracts import text_digest
from super_rag.retrieval.contracts.requirements import DocumentRetrievalScope
from super_rag.retrieval.direct_scientific_answers.writer import MAX_PARAGRAPH_BYTES
from super_rag.retrieval.direct_scientific_answers.writer import MAX_READING_BYTES as MAX_BYTES
from super_rag.retrieval.evidence_context.selection import close_overlaps

if TYPE_CHECKING:
    from super_rag.library.contracts import CorpusSnapshot
    from super_rag.ragi.saved_project_search import _Passage, _ProjectIndex
    from super_rag.retrieval.contracts.requirements import QuestionRequirementPlan
    from super_rag.retrieval.local_index import IndexedLeaf
    from super_rag.retrieval.paragraph_chunking import ParagraphRepresentationBundle


__all__ = [
    "MAX_BYTES",
    "already_read",
    "catalogue",
    "complete_splits",
    "preserve_inventory",
    "reading_links",
    "reopen",
    "requirements",
]


def preserve_inventory(plan: QuestionRequirementPlan | None) -> bool:
    """A larger reading allowance for multiple sources need not imply a full document."""
    return (
        plan is None
        or plan.retrieval_scope != DocumentRetrievalScope.focused
        or AdaptiveContextMode.document_complete in plan.adaptive_context_modes
    )


def _intact(lines: list[IndexedLeaf], paragraph: IndexedLeaf) -> bool:
    """Match complete indexed lines. Only a word split at a line end may lose a hyphen."""
    text = " ".join(paragraph.text.split())
    cursor = 0
    parts = [" ".join(line.text.split()) for line in lines]
    if any(not part for part in parts):
        return False
    for i, part in enumerate(parts):
        last = i + 1 == len(parts)
        split = (
            not last
            and len(part) > 1
            and part.endswith("-")
            and part[-2].isalpha()
            and parts[i + 1][0].isalpha()
        )
        literal = part[:-1] if split else part
        if not text.startswith(literal, cursor):
            return False
        cursor += len(literal)
        if split:
            if text.startswith("-", cursor):
                cursor += 1
                if text.startswith(" ", cursor):
                    cursor += 1
        elif not last:
            if not text.startswith(" ", cursor):
                return False
            cursor += 1
    return cursor == len(text)


def _whole(lines: list[IndexedLeaf], paragraph: IndexedLeaf) -> bool:
    if (
        len(lines) < 2
        or len(paragraph.text.encode()) > MAX_PARAGRAPH_BYTES
        or max(len(paragraph.element_ids), len(paragraph.region_ids)) > 500
    ):
        return False
    if paragraph.modality != "paragraph" or any(
        item.modality != "paragraph"
        or item.document_id != paragraph.document_id
        or item.page_index != paragraph.page_index
        or item.heading_path != paragraph.heading_path
        or item.generation_id != paragraph.generation_id
        or item.source_order != paragraph.source_order + i
        for i, item in enumerate(lines)
    ):
        return False
    elements = tuple(dict.fromkeys(e for line in lines for e in line.element_ids))
    regions = tuple(dict.fromkeys(e for line in lines for e in line.region_ids))
    return (
        elements == paragraph.element_ids
        and regions == paragraph.region_ids
        and _intact(lines, paragraph)
    )


def partition(
    originals: dict[str, IndexedLeaf],
    passages: tuple[IndexedLeaf, ...],
    lineage: dict[str, tuple[str, ...]],
) -> dict[str, IndexedLeaf]:
    """Prefer one complete enclosing paragraph. Never pick a side in a crossing map."""
    owners: dict[str, list[tuple[frozenset[str], IndexedLeaf]]] = defaultdict(list)
    candidates = []
    seen = set()
    for p in passages:
        if p.leaf_id in originals or p.leaf_id in seen or p.content_digest != text_digest(p.text):
            raise ValueError("invalid mapped passage identity")
        seen.add(p.leaf_id)
        try:
            ids = lineage[p.leaf_id]
            lines = [originals[x] for x in ids]
        except KeyError as exc:
            raise ValueError("missing source lineage") from exc
        if any(
            x.leaf_id != k or x.content_digest != text_digest(x.text)
            for k, x in zip(ids, lines, strict=True)
        ):
            raise ValueError("changed paragraph constituent")
        if not _whole(lines, p):
            continue
        group = frozenset(ids)
        candidates.append((group, p))
        for key in ids:
            owners[key].append((group, p))
    selected: dict[str, IndexedLeaf] = {}
    for group, p in sorted(candidates, key=lambda pair: pair[1].leaf_id):
        if any(
            not other <= group or (other == group and q.text != p.text)
            for key in group
            for other, q in owners[key]
        ):
            continue
        for key in group:
            selected.setdefault(key, p)
    return selected


def pinned(p: IndexedLeaf, generation: str, creation: dict[str, str]) -> IndexedLeaf:
    """A retained paragraph bundle can predate the selected append-only snapshot."""
    if creation.get(p.document_id) != p.generation_id:
        raise ValueError("paragraph not in the document's registered source generation")
    return p.model_copy(update={"generation_id": generation})


def catalogue(
    snapshot: CorpusSnapshot, bundles: tuple[ParagraphRepresentationBundle, ...]
) -> dict[str, IndexedLeaf]:
    """Use only the store's authenticated bundles for this specific snapshot."""
    leaves = snapshot.leaves
    originals = {line.leaf_id: line for line in leaves}
    creation = {}
    for ref, bundle in zip(snapshot.paragraph_artifacts, bundles, strict=True):
        if (
            ref.bundle_id != bundle.bundle_id
            or ref.source_generation_id != bundle.generation_id
            or any(
                originals[k].document_id != ref.document_id
                for item in (*bundle.children, *bundle.parents)
                for k in item.reference.source_leaf_ids
            )
        ):
            raise ValueError("paragraph bundle outside its registered document")
        creation[ref.document_id] = ref.source_generation_id
    return partition(
        originals,
        tuple(
            pinned(p, snapshot.generation.generation_id, creation)
            for p in paragraph_evidence_leaves(leaves, bundles)
        ),
        paragraph_evidence_source_lineage(leaves, bundles),
    )


def already_read(index: _ProjectIndex, leaf: IndexedLeaf) -> bool:
    group = index.read_together.get(leaf.leaf_id)
    return bool(group and group.leaf_id in index.issued)


def _closed(
    index: _ProjectIndex, members: list[str], paragraph: IndexedLeaf,
    *, supplied_tail: tuple[IndexedLeaf, ...] = (),
) -> bool:
    """Keep external sentence continuations as their original paired pieces."""
    lines = sorted((index.leaves[k] for k in members), key=lambda x: x.source_order)
    if not _whole(lines, paragraph) or any(text_digest(x.text) != x.content_digest for x in lines):
        raise ValueError("changed paragraph constituents")
    links = index.prose_navigation(paragraph.document_id)
    if any(k not in links for k in members) or any(
        links[left.leaf_id][1] != right.leaf_id or links[right.leaf_id][0] != left.leaf_id
        for left, right in pairwise(lines)
    ):
        return False
    first, last = lines[0], lines[-1]
    before = links[first.leaf_id][0]
    after = links[last.leaf_id][1]
    if (before and (before in members or links.get(before, (None, None))[1] != first.leaf_id)) or (
        after and (after in members or links.get(after, (None, None))[0] != last.leaf_id)
    ):
        return False
    return not any(
        other.leaf_id not in members and not (end == last and other in supplied_tail)
        for end in (first, last)
        for other in index.split_prose_companions(end)
    )


def reading_links(
    index: _ProjectIndex, links: dict[str, tuple[str | None, str | None]]
) -> dict[str, tuple[str | None, str | None]]:
    """Connect the outer, original neighbours of passages actually supplied to the reader."""

    def owner(key: str | None) -> str | None:
        p = index.read_together.get(key) if key else None
        return p.leaf_id if p and p.leaf_id in index.issued else key

    result: dict[str, tuple[str | None, str | None]] = {}
    for key, (before, after) in links.items():
        name = owner(key)
        if name is None:
            raise ValueError("missing passage")
        left, right = owner(before), owner(after)
        front, back = result.get(name, (None, None))
        result[name] = (front if left == name else left, back if right == name else right)
    return result


def reopen(
    index: _ProjectIndex,
    chosen: dict[str, _Passage],
    remaining: int,
    protected: set[str],
) -> tuple[dict[str, _Passage], dict[str, str], int]:
    """After ranking, replace each selected line in place. Never buy context by dropping a hit."""
    from super_rag.ragi.saved_project_search import _source_key

    if remaining < 0:
        raise ValueError("paragraph allowance exhausted")
    blocked = set()
    for old, p in chosen.items():
        if (
            p.project != index.project
            or p.document != index.documents.get(p.leaf.document_id)
            or index.leaves.get(p.leaf.leaf_id) != p.leaf
            or old != "source-leaf:" + _source_key(p)
        ):
            raise ValueError("unverified ranked source")
        if old in protected and (whole := index.read_together.get(p.leaf.leaf_id)):
            blocked.add(whole.leaf_id)
    groups: dict[str, list[str]] = defaultdict(list)
    for line, paragraph in index.read_together.items():
        groups[paragraph.leaf_id].append(line)
    result: dict[str, _Passage] = {}
    mapping = {}
    spent = 0
    for old, p in chosen.items():
        new = old
        whole = index.read_together.get(p.leaf.leaf_id)
        if whole and whole.leaf_id not in blocked:
            key = whole.leaf_id
            cost = 0 if key in index.issued else len(whole.text.encode())
            if not _closed(index, groups[key], whole):
                blocked.add(key)
            elif spent + cost <= remaining:
                if (
                    whole.document_id != p.leaf.document_id
                    or whole.page_index != p.leaf.page_index
                    or whole.generation_id != p.leaf.generation_id
                    or whole.content_digest != text_digest(whole.text)
                    or index.issued.setdefault(key, whole) != whole
                ):
                    raise ValueError("paragraph identity changed")
                p = replace(p, leaf=whole)
                new = "source-leaf:" + _source_key(p)
                spent += cost
        mapping[old] = new
        result.setdefault(new, p)
    return result, mapping, spent


def complete_splits(
    index: _ProjectIndex, chosen: dict[str, _Passage], owners: dict[str, str], protected: set[str],
    *, limit: int, remaining: int,
) -> tuple[list[tuple[str, ...]], int]:
    """Reopen a paragraph ending mid-word only together with its verified continuation.

    An early line can rank without the last line. Wait until normal paragraph
    and display selection has finished so only unused slots can fund the ending.
    """
    from super_rag.ragi.saved_project_search import _Passage, _scoped_leaf_key

    def key(item: IndexedLeaf) -> str:
        return "source-leaf:" + _scoped_leaf_key(index.project, item.leaf_id)

    if not index.split_word_lines:
        return [], 0
    members: dict[str, list[str]] = defaultdict(list)
    for original, paragraph in index.read_together.items():
        members[paragraph.leaf_id].append(original)
    attached = []
    spent = 0
    seen = set()
    for original in tuple(chosen):
        hit = chosen.get(original)
        if hit is None or original not in owners:
            continue
        whole = index.read_together.get(hit.leaf.leaf_id)
        if not whole or whole.leaf_id in seen:
            continue
        seen.add(whole.leaf_id)
        lines = members[whole.leaf_id]
        last = max(lines, key=lambda k: index.leaves[k].source_order)
        group = index.split_word_lines.get(last)
        if not group or group[0].leaf_id != last:
            continue
        tail = group[1:]
        if any(
            index.leaves.get(part.leaf_id) != part or part.document_id != whole.document_id
            or part.generation_id != whole.generation_id or len(part.text.encode()) > MAX_PARAGRAPH_BYTES
            or (part.leaf_id in index.read_together and already_read(index, part))
            for part in tail
        ):
            continue
        if not _closed(index, lines, whole, supplied_tail=tail):
            continue
        if any(part not in group for part in index.split_prose_companions(tail[-1])):
            continue
        replaced = {key(index.leaves[k]) for k in lines} & chosen.keys()
        keys = tuple(key(part) for part in (whole, *tail))
        if (replaced & protected or set(keys) & protected or keys[0] in chosen
                or len(chosen) - len(replaced) + len(set(keys) - chosen.keys()) > limit):
            continue
        cost = 0 if whole.leaf_id in index.issued else len(whole.text.encode())
        cost += sum(len(part.text.encode()) for part in tail if key(part) not in chosen)
        if spent + cost > remaining:
            continue
        if index.issued.setdefault(whole.leaf_id, whole) != whole:
            raise ValueError("changed mapped paragraph at a column break")
        additions = {keys[0]: replace(hit, leaf=whole)}
        for part in tail:
            additions[key(part)] = chosen.get(key(part)) or _Passage(index.project, hit.document, part)
        updated = {}
        for identity, passage in chosen.items():
            if identity in replaced:
                owners[identity] = keys[0]
            if identity in replaced or identity in additions:
                updated.update(additions)
            else:
                updated[identity] = passage
        chosen.clear()
        chosen.update(updated)
        spent += cost
        attached.append(keys)
    return attached, spent


def requirements(
    groups: dict[str, tuple[str, ...]], mapping: dict[str, str]
) -> dict[str, tuple[str, ...]]:
    """A continuation inside a paragraph is already present. Keep external dependencies."""
    result: dict[str, tuple[str, ...]] = {}
    for original, others in groups.items():
        lead = mapping[original]
        needed = tuple(mapping[item] for item in others if mapping[item] != lead)
        if needed:
            result[lead] = tuple(dict.fromkeys((*result.get(lead, ()), *needed)))
    return close_overlaps(result)
