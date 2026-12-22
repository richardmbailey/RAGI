"""Find papers locally when a complete Topic will not fit into one scientific reading."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import zip_longest
from typing import TYPE_CHECKING

from super_rag.ragi.contracts import FocusedSearch, PaperReading, TopicSearchReading
from super_rag.ragi.full_text_progress import report_step
from super_rag.retrieval.direct_scientific_answers import reading
from super_rag.retrieval.learned_dense import DenseQueryLane

if TYPE_CHECKING:
    from super_rag.ragi.saved_project_search import SavedProjectSearch, _ProjectIndex
    from super_rag.retrieval.local_index import IndexedLeaf
    from super_rag.runtime.executor import RunnerRequest

MAX_PAPERS = 26  # One unambiguous A-Z label per document in the verified reading.
SEARCH_DEPTH = 32
REFERENCE_HEADINGS = frozenset({"references", "bibliography"})
Rankings = tuple[tuple[str, ...], ...]


def _size(
    lines: Iterable[IndexedLeaf], index: _ProjectIndex, *, named: frozenset[str] | None = None,
) -> tuple[int, int]:
    """Count source characters and UTF-8 bytes. A supplied set means one title per paper."""
    previous = None
    seen = set(named or ())
    chars = size = 0
    for leaf in lines:
        order = leaf.source_order % 1_000_000
        if previous != (leaf.document_id, leaf.page_index, order):
            header = "\nA"
            if named is None or leaf.document_id not in seen:
                title = index.documents[leaf.document_id].original_name
                chars += len(title)
                header += " " + json.dumps(title, ensure_ascii=False)
                seen.add(leaf.document_id)
            header += f" · Page {leaf.page_index + 1}\n"
            size += len(header.encode())
        chars += len(leaf.text)
        size += len(f"A{order} {json.dumps(leaf.text, ensure_ascii=False)}\n".encode())
        previous = (leaf.document_id, leaf.page_index, order + 1)
    return chars, size


def too_large(
    index: _ProjectIndex, documents: frozenset[str], characters: int, byte_limit: int,
) -> bool:
    if len(documents) > MAX_PAPERS:
        return True
    lines = []
    total = 0
    for leaf in index.snapshot.leaves:
        if leaf.document_id in documents:
            total += len(leaf.text)
            if total > characters:
                return True
            lines.append(leaf)
    chars, size = _size(sorted(lines, key=lambda x: (x.source_order, x.leaf_id)), index)
    return chars > characters or size > byte_limit


def questions(text: str) -> tuple[str, ...]:
    """Search the whole question first. Keep distinct questions the researcher actually wrote."""
    original = text.strip()
    parts = [s.strip() for s in re.split(r"(?<=\?)\s+|\n+", original) if len(s.split()) >= 3]
    return tuple(dict.fromkeys([original, *parts]))[:4]


def rank(
    search: SavedProjectSearch, index: _ProjectIndex, queries: tuple[str, ...],
    documents: frozenset[str],
) -> tuple[Rankings, int]:
    """Use the two authenticated indexes directly. Keep each native order until selection."""
    from super_rag.ragi.saved_project_search import _SavedFiles

    provider = index.hybrid_provider
    dense = provider.learned_dense_runtime if provider else None
    if not documents or dense is None or index.dense_fallback:
        raise ValueError("a large Topic requires both prepared search indexes")

    def check() -> None:
        search._check()
        if _SavedFiles._identity(index.index.index_path) != index.identity:
            raise ValueError("the keyword index changed during the search")

    check()
    with report_step(search._progress, "semantic"):
        lanes = tuple(DenseQueryLane(f"question-{i}", text) for i, text in enumerate(queries))
        results = dense.index.search_many(
            queries=lanes, allowed_document_ids=documents,
            required_access_scope=dense.required_access_scope, top_k=SEARCH_DEPTH,
            provider=dense.provider, cancellation=dense.cancellation,
        )
        check()
        if not results or not results[0].eligible_row_count:
            raise ValueError("no permitted semantic index rows")
        for lane, result in zip(lanes, results, strict=True):
            if (
                result.lane_id != lane.lane_id
                or result.eligible_row_count != results[0].eligible_row_count
                or not result.hits
            ):
                raise ValueError("incomplete semantic search")
            for hit in result.hits:
                paragraph = index.paragraphs[hit.index_document_id]
                if (hit.document_id not in documents or hit.document_id != paragraph.document_id
                        or hit.source_leaf_ids != paragraph.source_leaf_ids):
                    raise ValueError("semantic result differs from the saved document")
    with report_step(search._progress, "keywords"):
        ranked = []
        for query, result in zip(queries, results, strict=True):
            check()
            words = index.index.search(
                query, top_k=SEARCH_DEPTH, should_stop=search._should_stop,
                allowed_document_ids=documents if len(documents) < len(index.documents) else None,
            )
            ranked.append(tuple(item.index_document_id for item in result.hits))
            ranked.append(tuple(item.index_document_id for item in words))
        check()
    search.search_calls.update({"bm25": len(queries), "learned_dense": len(queries)})
    return tuple(ranked), results[0].eligible_row_count


def verified_matches(index: _ProjectIndex, documents: frozenset[str], rankings: Rankings) -> None:
    """Validate both native rankings, including matches that may never be sent."""
    # Unchanged paragraph bundles from an earlier generation can be reused
    # only if registered by the current snapshot.
    bundles = {a.document_id: a.source_generation_id for a in index.snapshot.paragraph_artifacts}
    current = index.snapshot.generation.generation_id
    for row in rankings:
        for key in row:
            paragraph = index.paragraphs[key]
            paper = paragraph.document_id
            if (paper not in documents or bundles.get(paper) != paragraph.generation_id
                    or not paragraph.source_leaf_ids or any(
                        index.leaves[k].document_id != paper
                        or index.leaves[k].generation_id != current
                        for k in paragraph.source_leaf_ids
                    )):
                raise ValueError("ranked paragraph outside the authorised document or version")


def _reference_pages(
    index: _ProjectIndex, pages: dict[str, dict[int, list[IndexedLeaf]]],
    rankings: Rankings, check: Callable[[], None],
) -> set[str]:
    """Identify unranked pages inside a continuous list of published works.

    A heading alone is insufficient. Keep the page with the heading, all
    pages with a hit in either ranking, and everything from the first page
    that no longer resembles a list. Tables can follow the references.
    """
    matched = {
        (index.leaves[k].document_id, index.leaves[k].page_index)
        for lane in rankings for key in lane for k in index.paragraphs[key].source_leaf_ids
    }
    defer: set[str] = set()
    for paper, sections in pages.items():
        entries_seen: set[str] = set()
        previous = -2
        for number, page in sorted(sections.items()):
            check()
            if any(x.text.strip().casefold() in REFERENCE_HEADINGS for x in page):
                previous = number
                continue
            if number != previous + 1:
                continue
            entries = sum(
                bool(re.search(r"\((?:19|20)\d{2}[a-z]?\)|\b(?:19|20)\d{2};", x.text))
                for x in page
            )
            if entries < 5 or 4 * entries < len(page) or any(
                x.heading_path and x.heading_path[-1] == x.text for x in page
            ):
                continue
            previous = number
            if (paper, number) in matched:
                entries_seen.clear()
                break
            entries_seen.update(x.leaf_id for x in page)
        defer.update(entries_seen)
    return defer


def reserve_context(
    index: _ProjectIndex, selected: frozenset[str], rankings: Rankings,
    characters: int, check: Callable[[], None],
) -> tuple[frozenset[str], int]:
    """Set space aside only before a tight initial reading of incomplete papers."""
    items = sorted((index.leaves[k] for k in selected), key=lambda x: (x.source_order, x.leaf_id))
    used, _ = _size(items, index)
    if used <= characters * 3 // 4:
        return selected, 0
    counts = Counter(x.document_id for x in items)
    for i, x in enumerate(index.snapshot.leaves):
        if i % 2_048 == 0:
            check()
        if x.document_id in counts:
            counts[x.document_id] -= 1
    if not any(counts.values()):
        return selected, 0
    pages: dict[str, dict[int, list[IndexedLeaf]]] = defaultdict(lambda: defaultdict(list))
    for line in items:
        if not counts[line.document_id]:
            pages[line.document_id][line.page_index].append(line)
    defer = _reference_pages(index, pages, rankings, check)
    if not defer:
        return selected, 0
    cost, _ = _size((x for x in items if x.leaf_id not in defer), index)
    return selected - defer, used - cost


def select(
    index: _ProjectIndex, documents: frozenset[str], rankings: Rankings, *,
    characters: int, byte_limit: int, check: Callable[[], None],
) -> frozenset[str]:
    """Protect hits from each search before letting any one study use the remaining room."""
    anchors: dict[str, tuple[IndexedLeaf, ...]] = {}
    weight: dict[str, float] = defaultdict(float)
    strongest: dict[str, int] = {}
    verified_matches(index, documents, rankings)
    # The first two rankings use the complete question. A succession of matches
    # in the same paper can conceal independent results further down the list.
    primary = [{index.paragraphs[k].document_id for k in row} for row in rankings[:2]]
    shared = primary[0] & primary[1] if len(primary) == 2 else set()
    leading = {index.paragraphs[k].document_id for row in rankings[:2] for k in row[:12]}
    added: set[str] = set()
    for rank_number, row in enumerate(zip_longest(*rankings), 1):
        for lane, key in enumerate(row):
            if key is None:
                continue
            paragraph = index.paragraphs[key]
            paper = paragraph.document_id
            # Repeated hits can help justify reading a whole paper. They cannot push a
            # different search's leading hits off the list before their text is considered.
            weight[paper] += (1 if lane < 2 else 0.5) / (rank_number + 4)
            strongest.setdefault(paper, rank_number)
            # Beyond the leading matches, prefer studies found by both searches.
            # If the leaders cover just one or two studies, allow up to two
            # additional studies even when only one search found them.
            extra = (
                lane < 2 and paper not in leading and rank_number <= 20
                and (paper in shared or (len(leading) < 3 and len(added) < 2))
            )
            if extra:
                added.add(paper)
            if rank_number <= (12 if lane < 2 else 5) or extra:
                anchors.setdefault(key, tuple(index.leaves[k] for k in paragraph.source_leaf_ids))

    pages: dict[str, dict[int, list[IndexedLeaf]]] = defaultdict(lambda: defaultdict(list))
    candidates = {lines[0].document_id for lines in anchors.values() if lines}
    for i, line in enumerate(index.snapshot.leaves):
        if i % 2048 == 0:
            check()
        if line.document_id in candidates:
            pages[line.document_id][line.page_index].append(line)
    selected: set[str] = set()
    included: set[str] = set()
    remaining = characters
    space = byte_limit - len(reading.SEARCH_NOTE.encode())

    def add(group: Iterable[IndexedLeaf]) -> bool:
        nonlocal remaining, space
        check()
        fresh = [x for x in group if x.leaf_id not in selected]
        if not fresh:
            return True
        paper = fresh[0].document_id
        if paper not in included and len(included) >= MAX_PAPERS:
            return False
        if any(len(x.text) > 100_000 for x in fresh) or sum(len(x.text) for x in fresh) > remaining:
            return False
        # Charging each addition for its own headings is conservative when two ranges meet.
        cost, count = _size(sorted(fresh, key=lambda x: (x.source_order, x.leaf_id)), index)
        if cost > remaining or count > space:
            return False
        selected.update(x.leaf_id for x in fresh)
        included.add(paper)
        remaining -= cost
        space -= count
        return True

    targets: dict[tuple[str, int], None] = {}
    for lines in anchors.values():
        if add(lines):
            for line in lines:
                targets[line.document_id, line.page_index] = None
    if not selected:
        raise reading.ReadingCapacityError("no intact matching paragraph fits this reading")

    # Establish the surrounding evidence in each paper before completing a leading study.
    visited: set[str] = set()
    for paper, page in targets:
        if paper not in visited:
            add(pages[paper][page])
            visited.add(paper)
    for paper in sorted(visited, key=lambda p: (-weight[p], strongest[p], p)):
        if strongest[paper] <= 4:
            add(line for group in pages[paper].values() for line in group)
    for paper, page in targets:
        add(pages[paper][page])

    ordered = sorted(visited, key=lambda p: (-weight[p], p))

    def openings(studies: set[str]) -> None:
        # A short publisher cover can precede the abstract.
        for doc in ordered:
            if doc in studies:
                for number in sorted(pages[doc])[:3]:
                    group = pages[doc][number]
                    if not add(group) or sum(len(x.text) for x in group) >= 1_500:
                        break

    def neighbours(studies: set[str]) -> None:
        for offset in (-1, 1):
            for doc, number in targets:
                if doc in studies:
                    add(pages[doc].get(number + offset, ()))

    # Separate parts of a question can introduce many papers. After considering
    # all direct matches, restore the scope and context of the main results first.
    if len(rankings) > 2:
        focus = visited & {index.paragraphs[k].document_id for row in rankings[:2] for k in row[:4]}
        openings(focus)
        neighbours(focus)
    for paper in ordered:
        add(pages[paper][min(pages[paper])])
    neighbours(visited)
    openings(visited)
    return frozenset(selected)


@dataclass(frozen=True)
class Selection:
    ids: frozenset[str]
    permitted: int
    searched: int
    paragraphs: int
    queries: int
    follow_ups: tuple[FocusedSearch, ...] = ()
    compact_titles: bool = False
    context_allowance: int = 0

    def report(
        self, index: _ProjectIndex, book: reading.Reading, characters: int,
    ) -> TopicSearchReading:
        available = Counter(x.document_id for x in index.snapshot.leaves)
        included = Counter(x.paper for x in book.index.values())
        pages: dict[str, set[int]] = defaultdict(set)
        for line in book.index.values():
            pages[line.paper].add(line.page)
        if {x.leaf for x in book.index.values()} != self.ids:
            raise ValueError("the selected reading changed during admission")
        return TopicSearchReading(
            eligible_documents=self.permitted, indexed_documents=self.searched,
            indexed_paragraphs=self.paragraphs, questions=self.queries, follow_ups=self.follow_ups,
            source_characters=characters, reading_digest="sha256:" + book.fingerprint,
            papers=tuple(PaperReading(
                document_id=k, name=index.documents[k].original_name, pages=tuple(sorted(pages[k])),
                included=n, available=available[k],
            ) for k, n in included.items()),
        )


def permitted(index: _ProjectIndex, request: RunnerRequest) -> frozenset[str]:
    from super_rag.ragi.saved_project_search import _scoped_document_id

    return frozenset(
        doc for doc, record in index.documents.items()
        if record.source_authority >= request.minimum_source_authority
        and (not request.allowed_document_ids
             or _scoped_document_id(index.project, doc) in request.allowed_document_ids)
    )

def available_bytes(request: RunnerRequest) -> int:
    # Leave space for the question, guidance, answer and independent review instructions.
    return reading.MAX_BYTES - 48_000 - len(request.user_query.encode())


def find(
    search: SavedProjectSearch, index: _ProjectIndex, request: RunnerRequest, limit: int,
) -> Selection | None:
    """Choose before disclosure. Every selected line must still pass ordinary admission."""
    allowed = permitted(index, request)
    byte_limit = available_bytes(request)
    if not too_large(index, allowed, limit, byte_limit):
        return None
    queries = questions(request.user_query)
    rankings, count = rank(search, index, queries, allowed)
    with report_step(search._progress, "select"):
        searchable = {p.document_id for p in index.paragraphs.values() if p.document_id in allowed}
        selected = select(
            index, allowed, rankings, characters=limit, byte_limit=byte_limit, check=search._check,
        )
        search._counts[index.project.project_id] = len(queries)
        selected, allowance = reserve_context(index, selected, rankings, limit, search._check)
        return Selection(
            selected, len(allowed), len(searchable), count, len(queries), context_allowance=allowance,
        )
