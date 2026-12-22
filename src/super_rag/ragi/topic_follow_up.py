"""Search for a missing scientific detail without discarding the first reading."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from itertools import chain, zip_longest
from typing import TYPE_CHECKING, Literal

from super_rag.ragi import topic_retrieval as retrieval
from super_rag.ragi.contracts import FocusedSearch
from super_rag.ragi.full_text_progress import report_step
from super_rag.retrieval.direct_scientific_answers import reading

if TYPE_CHECKING:
    from super_rag.ragi.saved_project_search import SavedProjectSearch, _ProjectIndex
    from super_rag.retrieval.direct_scientific_answers import science
    from super_rag.retrieval.local_index import IndexedLeaf
    from super_rag.runtime.executor import RunnerRequest


def _matches(rankings: retrieval.Rankings) -> list[str]:
    """Combine the semantic and keyword rankings. Ties retain their first occurrence."""
    scores: dict[str, float] = defaultdict(float)
    for lane in rankings:
        for number, paragraph in enumerate(lane, 1):
            scores[paragraph] += 1 / (4 + number)
    return sorted(scores, key=lambda key: -scores[key])


def _opening(pages: dict[int, list[IndexedLeaf]]) -> int:
    """Skip a short publisher cover where there is a fuller opening page."""
    first = sorted(pages)[:3]
    return next((p for p in first if sum(len(x.text) for x in pages[p]) >= 1_500), first[0])


def _priorities(
    index: _ProjectIndex, queues: list[list[str]], searches: Sequence[tuple[str | None, retrieval.Rankings]],
    pages: dict[str, dict[int, list[IndexedLeaf]]], present: set[tuple[str, int]],
) -> tuple[list[str | None], list[str | None]]:
    """After the direct result, consider one matching summary per named paper.

    A high-ranked detail can omit the population, period or comparator. If the
    opening was missed entirely, give its highest-ranked substantial match a
    chance before adding more detail from the same study. Skip a short cover.
    """
    # If two questions concern the same paper, support across the requests
    # can reveal a result otherwise just behind a short, isolated match.
    leads: list[str | None] = [None] * len(queues)
    openings: list[str | None] = [None] * len(queues)
    handled: set[str] = set()
    for i, (target, _) in enumerate(searches):
        if not queues[i]:
            continue
        if target is None:
            leads[i] = queues[i][0]
            continue
        if target in handled:
            continue
        handled.add(target)
        related = [j for j, (doc, _) in enumerate(searches) if doc == target]
        keys = _matches(tuple(lane for j in related for lane in searches[j][1]))
        # Credit a match only to a query that actually retrieved it.
        leads[next(j for j in related if keys[0] in queues[j])] = keys[0]
        page = _opening(pages[target])
        if (target, page) in present:
            continue
        for key in keys:
            group = index.paragraphs[key].source_leaf_ids
            if (index.leaves[group[0]].page_index == page
                    and sum(len(index.leaves[k].text) for k in group) >= 200):
                openings[next(j for j in related if key in queues[j])] = key
                break
    return leads, openings


def _contexts(
    index: _ProjectIndex, queues: list[list[str]], neighbours: dict[tuple[str, int], IndexedLeaf],
    selected: frozenset[str],
) -> Callable[[str, bool], Iterator[list[IndexedLeaf]]]:
    """Offer the widest relevant original context first, then the intact match alone."""
    # A PDF page break can put the qualification on a different page from
    # the result. Only join neighbours that actually matched these searches.
    starts: dict[tuple[str, int], list[IndexedLeaf]] = {}
    ends: dict[tuple[str, int], list[IndexedLeaf]] = {}
    blocks: dict[str, list[IndexedLeaf]] = {}
    for key in dict.fromkeys(chain.from_iterable(queues)):
        paragraph = index.paragraphs[key]
        group = sorted(
            (index.leaves[k] for k in paragraph.source_leaf_ids), key=lambda x: x.source_order,
        )
        blocks[key] = group
        starts.setdefault((paragraph.document_id, group[0].source_order), group)
        ends.setdefault((paragraph.document_id, group[-1].source_order), group)

    def options(key: str, opening: bool) -> Iterator[list[IndexedLeaf]]:
        group = blocks[key]
        paper = group[0].document_id
        low, high = group[0].source_order, group[-1].source_order
        left = [neighbours[paper, n] for n in (low - 2, low - 1) if (paper, n) in neighbours]
        right = [neighbours[paper, n] for n in (high + 1, high + 2) if (paper, n) in neighbours]
        familiar = all(x.leaf_id in selected for x in group)
        if opening or familiar:
            prior = ends.get((paper, low - 1))
            after = starts.get((paper, high + 1))
            if prior or after:
                joined = (prior or left) + group + (after or right)
                if familiar:
                    # A previous reading may start after both the assumption
                    # and its caveat. Try one more adjoining match on either side.
                    before = ends.get((paper, prior[0].source_order - 1), []) if prior else []
                    beyond = starts.get((paper, after[-1].source_order + 1), []) if after else []
                    if before or beyond:
                        yield before + joined + beyond
                yield joined
        if left or right:
            yield left + group + right
        yield group

    return options


def _page_context(
    index: _ProjectIndex, neighbours: dict[tuple[str, int], IndexedLeaf],
    added: set[str], seen: set[str], check: Callable[[], None],
) -> set[str]:
    """Supply nearby originals when a match reached only the top of the next page.

    Headers and captions can intervene. Preserve them and the page boundary.
    A nearby paragraph is potential context, never a declared continuation.
    """
    for line in sorted((index.leaves[k] for k in added), key=lambda x: (x.source_order, x.leaf_id)):
        paper, start = line.document_id, line.source_order
        previous = neighbours.get((paper, start - 1))
        if (previous is None or previous.leaf_id not in added
                or previous.page_index + 1 != line.page_index):
            continue
        prefix: dict[str, int] = {}
        chars = 0
        while part := neighbours.get((paper, start + len(prefix))):
            if part.page_index != line.page_index or (part.leaf_id in seen and part.leaf_id not in added):
                break
            chars += len(part.text)
            if chars > 1_500:
                break
            if (part.leaf_id in prefix or part.generation_id != index.snapshot.generation.generation_id
                    or index.leaves.get(part.leaf_id) != part):
                raise ValueError("page context outside the verified snapshot")
            prefix[part.leaf_id] = part.source_order
        if added.issuperset(prefix):
            continue
        # End at an existing paragraph boundary. Only the snapshot above
        # supplies text. An index entry cannot introduce a source line here.
        boundaries = []
        for n, (key, paragraph) in enumerate(index.paragraphs.items()):
            if n % 2_048 == 0:
                check()
            if paragraph.document_id != paper:
                continue
            group = paragraph.source_leaf_ids
            if group[-1] in prefix and all(k in prefix for k in group):
                boundaries.append(key)
        if not boundaries:
            return set()
        retrieval.verified_matches(index, frozenset({paper}), (tuple(boundaries),))
        end = max(prefix[index.paragraphs[k].source_leaf_ids[-1]] for k in boundaries)
        return {k for k, order in prefix.items() if order <= end}
    return set()


def _matched_pages(
    index: _ProjectIndex, searches: Sequence[tuple[str | None, retrieval.Rankings]],
    pages: dict[str, dict[int, list[IndexedLeaf]]], neighbours: dict[tuple[str, int], IndexedLeaf],
    results: list[set[str]], selected: frozenset[str], seen: set[str], check: Callable[[], None],
) -> Iterator[tuple[int, list[IndexedLeaf]]]:
    """Offer original context after the direct results of a named search.

    A hit can be the last few words of a sentence. Use the page containing
    a matched section opening, even if the adjoining design or qualification
    was not itself indexed as a match. No heading supplies evidence.
    """
    choices: list[list[list[IndexedLeaf]]] = []
    summaries: list[tuple[int, list[IndexedLeaf], set[str]]] = []
    preceding: list[tuple[int, int, IndexedLeaf, list[IndexedLeaf]]] = []
    references: list[tuple[int, list[IndexedLeaf]]] = []
    for i, (target, rankings) in enumerate(searches):
        groups: list[list[IndexedLeaf]] = []
        choices.append(groups)
        if not target or len(rankings) < 2 or not all(rankings):
            continue
        agreed = set(rankings[0]).intersection(*rankings[1:])
        sections: dict[int, int] = {}
        hits: dict[int, dict[str, int]] = defaultdict(dict)
        opening = _opening(pages[target])
        front: set[str] = set()
        turns: list[tuple[IndexedLeaf, set[str]]] = []
        for rank, key in enumerate(_matches(rankings)):
            check()
            ids = index.paragraphs[key].source_leaf_ids
            start = index.leaves[ids[0]]
            hits[start.page_index].setdefault(start.leaf_id, rank)
            before = neighbours.get((target, start.source_order - 1))
            # A single table cell beside a label can look like a new section.
            # Require a longer match or independent support for a short one.
            if ((len(ids) > 1 or key in agreed)
                    and before and before.page_index == start.page_index and before.heading_path
                    and before.heading_path[-1] == before.text and before.text.replace(" ", "").isalpha()):
                number = start.page_index
                sections[number] = min(sections.get(number, before.source_order), before.source_order)
            if start.page_index == opening:
                front.add(key)
            if key not in agreed:
                continue
            familiar = not selected.isdisjoint(ids) or bool(before and before.leaf_id in selected)
            end = index.leaves[ids[-1]]
            # The match may end just before a page number. A later request
            # can rank material on both sides yet add no new line at the break.
            bridge = set(ids)
            for offset in (1, 2):
                after = neighbours.get((target, end.source_order + offset))
                if not after:
                    break
                bridge.add(after.leaf_id)
                if after.page_index != end.page_index:
                    if after.page_index == end.page_index + 1 and (
                        familiar or (seen.issuperset(ids) and after.leaf_id in results[i])
                    ):
                        turns.append((after, bridge))
                    break
        for first, bridge in turns:
            if not hits.get(first.page_index) and first.leaf_id not in results[i]:
                continue
            for offset in (1, 2):
                line = neighbours.get((target, first.source_order + offset))
                if not line or line.page_index != first.page_index or line.leaf_id not in seen:
                    break
                bridge.add(line.leaf_id)
            extra = _page_context(index, neighbours, bridge, seen, check)
            if extra:
                groups.append([index.leaves[k] for k in extra | bridge])
                break
        for number in sorted(sections):
            if len(hits[number]) > 1:
                included = [index.leaves[k].source_order for k in hits[number].keys() & seen]
                start_at = min([sections[number], *included])
                section = [x for x in pages[target][number] if x.source_order >= start_at]
                # A match in the final section can share its page with a
                # bibliography. Defer only the optional part of that page.
                for j, line in enumerate(section):
                    if line.text.strip().casefold() in retrieval.REFERENCE_HEADINGS:
                        references.append((i, section[j:]))
                        section = section[:j]
                        break
                if section:
                    groups.append(section)
                # A matched account of sample selection can precede the
                # heading for the analysis. Give the analysis priority.
                for key, rank in hits[number].items():
                    if index.leaves[key].source_order < start_at:
                        prefix = [x for x in pages[target][number] if x.source_order < start_at]
                        preceding.append((rank, i, neighbours[target, start_at], prefix))
                        break
        if all(not front.isdisjoint(lane) for lane in rankings) and any(
            not results[i].isdisjoint(index.paragraphs[k].source_leaf_ids) for k in front
        ):
            summaries.append((i, pages[target][opening], front))
    for row in zip_longest(*choices):
        for i, group in enumerate(row):
            if group:
                yield i, group
    # Full title pages can displace a method or the end of a statement.
    # First restore any clipped match and its immediate original neighbours.
    for i, page, front in summaries:
        for key in _matches(searches[i][1]):
            ids = index.paragraphs[key].source_leaf_ids
            if key in front and not seen.isdisjoint(ids):
                low, high = index.leaves[ids[0]].source_order, index.leaves[ids[-1]].source_order
                yield i, [x for x in page if low - 2 <= x.source_order <= high + 2]
    for i, page, _ in summaries:
        # Independent matches on a two-column front page can surround
        # an entire unranked abstract. Keep a short clipped opening too.
        included = [x.source_order for x in page if x.leaf_id in seen]
        if included:
            low, high = min(included), max(included)
            yield i, [x for x in page if low < x.source_order < high]
            if sum(len(x.text) for x in page if x.leaf_id not in seen) <= 1_500:
                yield i, page
    # The search rank matters more than the order of pages in the paper.
    for _, i, first, prefix in sorted(preceding, key=lambda row: row[0]):
        if (first.leaf_id in seen and sum(len(x.text) for x in prefix) <= 1_500
                and all(line.source_order == first.source_order - offset
                        for offset, line in enumerate(reversed(prefix), 1))):
            yield i, prefix
    yield from references


def additions(
    index: _ProjectIndex,
    selected: frozenset[str],
    permitted: frozenset[str],
    searches: Sequence[tuple[str | None, retrieval.Rankings]],
    *,
    characters: int,
    byte_limit: int,
    check: Callable[[], None],
    compact_titles: bool = False,
    finish_context: bool = False,
    revisit_page: bool = False,
    context_allowance: int = 0,
) -> tuple[tuple[frozenset[str], ...], bool]:
    """Return new lines for each question and whether to show each title once."""
    check()
    existing = sorted((index.leaves[k] for k in selected), key=lambda x: (x.source_order, x.leaf_id))
    papers = {x.document_id for x in existing}
    if not selected or not papers <= permitted:
        raise ValueError("the preceding reading is outside the selected Topic")
    used, size = retrieval._size(existing, index, named=frozenset() if compact_titles else None)
    space = byte_limit - size - len(reading.SEARCH_NOTE.encode())
    if context_allowance < 0 or (finish_context and context_allowance):
        raise ValueError("invalid initial context allowance")
    available = characters
    characters -= context_allowance
    remaining = characters - used
    seen = set(selected)
    results: list[set[str]] = []
    queues = []
    candidates: set[str] = set()
    for target, rankings in searches:
        check()
        if target is not None and target not in papers:
            raise ValueError("the requested article is outside the original reading")
        scope = frozenset({target}) if target is not None else permitted
        retrieval.verified_matches(index, scope, rankings)
        results.append(set())
        queues.append(_matches(rankings))
        candidates.update(index.paragraphs[key].document_id for key in queues[-1])

    # PDF lines can cross a paragraph boundary in the index. Recover the adjacent
    # original lines, including ones with no direct entry in either search index.
    neighbours: dict[tuple[str, int], IndexedLeaf] = {}
    pages: dict[str, dict[int, list[IndexedLeaf]]] = defaultdict(lambda: defaultdict(list))
    if candidates:
        for n, line in enumerate(index.snapshot.leaves):
            if n % 2048 == 0:
                check()
            if line.document_id in candidates:
                neighbours[line.document_id, line.source_order] = line
                pages[line.document_id][line.page_index].append(line)
    leads, openings = _priorities(
        index, queues, searches, pages, {(x.document_id, x.page_index) for x in existing},
    )
    contexts = _contexts(index, queues, neighbours, selected)

    def add(i: int, group: list[IndexedLeaf], *, compact: bool = False) -> bool:
        nonlocal remaining, space
        fresh = [x for x in group if x.leaf_id not in seen]
        if not fresh:
            return False
        paper = fresh[0].document_id
        if paper not in papers and len(papers) >= retrieval.MAX_PAPERS:
            return False
        if any(len(x.text) > 100_000 for x in fresh):
            return False
        named = frozenset(papers) if compact or compact_titles else None
        cost, count = retrieval._size(fresh, index, named=named)
        if cost > remaining or count > space:
            return False
        remaining -= cost
        space -= count
        papers.add(paper)
        results[i].update(x.leaf_id for x in fresh)
        seen.update(x.leaf_id for x in fresh)
        return True

    # Consider a familiar match too. Its immediate qualification may have no
    # index entry of its own. A match with no new context uses no space.
    accepted = [0] * len(queues)
    for row in chain((leads, openings), zip_longest(*queues)):
        for i, key in enumerate(row):
            check()
            if key is None or accepted[i] >= 8:
                continue
            if any(add(i, group) for group in contexts(key, row is openings)):
                accepted[i] += 1
        if row is openings:
            # In multi-column layouts the summary can be extracted at the end
            # of the opening page. Finish a short remainder only after all
            # the direct results and opening matches have had a turn.
            for i, key in enumerate(openings):
                if not key:
                    continue
                match = index.paragraphs[key]
                if not seen.issuperset(match.source_leaf_ids):
                    continue
                start = index.leaves[match.source_leaf_ids[0]]
                page = sorted(pages[start.document_id][start.page_index], key=lambda x: x.source_order)
                end = max(x.source_order for x in page if x.leaf_id in seen)
                rest = [x for x in page if x.source_order > end]
                if rest and sum(len(x.text) for x in rest) <= 1_500:
                    add(i, rest)

    def section_starts(i: int, target: str, rankings: retrieval.Rankings) -> Iterator[tuple[str, ...]]:
        # A focused search can return just a caption and the opening
        # summary. Only use spare room if the search supplied no substantial
        # match beyond the opening page.
        opening = openings[i]
        front = index.leaves[index.paragraphs[opening].source_leaf_ids[0]].page_index if opening else None
        candidates = []
        for key in queues[i]:
            check()
            group = index.paragraphs[key].source_leaf_ids
            first = index.leaves[group[0]]
            if sum(len(index.leaves[k].text) for k in group) < 200:
                continue
            if seen.issuperset(group):
                if first.page_index != front and not fresh_ids.isdisjoint(group):
                    return
            elif all(key in lane for lane in rankings):
                candidates.append((first, group))
        for first, group in candidates:
            # A heading marks a location. It cannot establish what the
            # following passage means. Require a verified original line.
            heading = neighbours.get((target, first.source_order - 1))
            if (heading is None or heading.page_index != first.page_index
                    or not heading.heading_path or heading.heading_path[-1] != heading.text
                    or not heading.text.replace(" ", "").isalpha()):
                continue
            if (heading.generation_id != index.snapshot.generation.generation_id
                    or index.leaves.get(heading.leaf_id) != heading):
                raise ValueError("heading outside the verified snapshot")
            yield (heading.leaf_id, *group)

    def continuations() -> Iterator[tuple[int, tuple[str, ...], bool]]:
        # During writing or review the request identifies a specific gap.
        # Try the page turn, then clipped paragraphs in the original ranking.
        if remaining <= 0:
            return
        if finish_context:
            for i, fresh in enumerate(results):
                yield i, tuple(_page_context(index, neighbours, fresh, seen, check)), True
        for row in zip_longest(*queues):
            check()
            for i, key in enumerate(row):
                if key is None:
                    continue
                if finish_context or sum(key in lane for lane in searches[i][1]) >= 2:
                    yield i, index.paragraphs[key].source_leaf_ids, True
        if finish_context and revisit_page:
            # The earlier search may have reached only the running title.
            # Recheck that turn only if this paper-specific search again
            # found the paragraph immediately before it. New matches and
            # their own continuations have already had priority.
            for i, (target, _) in enumerate(searches):
                if target is None or i in finished or not results[i]:
                    continue
                turns: set[str] = set()
                for key in queues[i]:
                    check()
                    group = index.paragraphs[key].source_leaf_ids
                    if not selected.issuperset(group):
                        continue
                    last = max((index.leaves[k] for k in group), key=lambda x: x.source_order)
                    nearby = {last.leaf_id}
                    for offset in (1, 2):
                        line = neighbours.get((target, last.source_order + offset))
                        if line is None or line.leaf_id not in selected:
                            break
                        nearby.add(line.leaf_id)
                        if line.page_index == last.page_index + 1:
                            turns.update(nearby)
                if turns:
                    yield i, tuple(_page_context(index, neighbours, turns, seen, check)), False
        # Combining searches gives each paper only one leading match. When
        # two questions about the same paper found another leading result,
        # try the intact paragraph after completing the existing passages.
        if not finish_context:
            for i, (target, rankings) in enumerate(searches):
                if target is None:
                    continue
                related = [j for j, (doc, _) in enumerate(searches) if i != j and doc == target]
                for lane in rankings:
                    if lane and any(lane[0] in queues[j] for j in related):
                        yield i, index.paragraphs[lane[0]].source_leaf_ids, False
            for i, (target, rankings) in enumerate(searches):
                if target is not None and i not in finished and len(rankings) >= 2:
                    for section in section_starts(i, target, rankings):
                        yield i, section, False
                        if i in finished:
                            break

    if (not compact_titles or finish_context) and seen != selected:
        # At first spend at most half the repeated title space. Later, after
        # the directly requested results, use spare room for one short passage.
        fresh_ids = seen - selected
        ordered = sorted((index.leaves[k] for k in seen), key=lambda x: (x.source_order, x.leaf_id))
        short, _ = retrieval._size(ordered, index, named=frozenset())
        allowance = 1_500
        if not finish_context:
            full, _ = retrieval._size(ordered, index)
            allowance = (full - short) // 2
        remaining = min(characters - short, allowance)
        finished: set[int] = set()
        for i, group, continuation in continuations():
            if i in finished or (continuation and fresh_ids.isdisjoint(group)) or seen.issuperset(group):
                continue
            missing = set(group) - seen
            cost = sum(len(index.leaves[k].text) for k in missing)
            if cost > remaining:
                continue
            # These lines can join two runs on the same page. Measure
            # the resulting headings instead of charging for a new one.
            combined = ordered + [index.leaves[k] for k in missing]
            combined.sort(key=lambda x: (x.source_order, x.leaf_id))
            _, size = retrieval._size(combined, index, named=frozenset())
            if size + len(reading.SEARCH_NOTE.encode()) <= byte_limit:
                remaining -= cost
                ordered = combined
                seen.update(missing)
                results[i].update(missing)
                finished.add(i)
                if len(finished) == len(queues):
                    break
        compact_titles = compact_titles or bool(finished)
    if not finish_context and candidates:
        # Leave space for later requests by the writer and reviewer.
        ordered = sorted((index.leaves[k] for k in seen), key=lambda x: (x.source_order, x.leaf_id))
        used, size = retrieval._size(ordered, index, named=frozenset())
        remaining = min(available - used, max(context_allowance, (available - used) // 2))
        space = byte_limit - size - len(reading.SEARCH_NOTE.encode())
        for i, context in _matched_pages(index, searches, pages, neighbours, results, selected, seen, check):
            check()
            if remaining <= 0 or space <= 0:
                break
            if any(
                x.document_id != searches[i][0] or index.leaves.get(x.leaf_id) != x
                or x.generation_id != index.snapshot.generation.generation_id for x in context
            ):
                raise ValueError("matched page outside the verified snapshot")
            if add(i, sorted(context, key=lambda x: x.source_order), compact=True):
                compact_titles = True

    return tuple(frozenset(keys) for keys in results), compact_titles


def expand(
    search: SavedProjectSearch, index: _ProjectIndex, request: RunnerRequest,
    selection: retrieval.Selection, book: reading.Reading, needs: tuple[science.Need, ...],
    by: Literal["reader", "writer", "reviewer"], limit: int,
) -> retrieval.Selection:
    """Resolve letters locally. A proposed question can never supply an access scope."""
    if not 1 <= len(needs) <= (3 if by == "reader" else 1):
        raise ValueError("unexpected number of follow-up questions")
    book.validate()
    allowed = retrieval.permitted(index, request)
    if len(allowed) != selection.permitted or {x.leaf for x in book.index.values()} != selection.ids:
        raise ValueError("the reading or permissions changed before the follow-up")
    labels = {label[0]: line.paper for label, line in book.index.items()}
    queries = []
    for need in needs:
        if (not need.question.strip() or not need.importance.strip()
                or len(need.question) > 500 or len(need.importance) > 500
                or (need.article != "all" and need.article not in labels)):
            raise ValueError("invalid scientific search request")
        target = labels.get(need.article)
        if target is not None and target not in allowed:
            raise ValueError("the requested paper is no longer authorised")
        queries.append((target, need.question.strip()))

    results = []
    for target, query in queries:
        documents = frozenset({target}) if target is not None else allowed
        rankings, _ = retrieval.rank(search, index, (query,), documents)
        results.append((target, rankings))
    with report_step(search._progress, "follow_up"):
        # Initially reserve repeated titles for clipped paragraphs. Later
        # questions and a full initial reading can use them for any match.
        byte_limit = retrieval.available_bytes(request)
        headings = {p.source for p in book.titles}
        text = sum(len(x.text) for x in book.index.values())
        names = sum(len(x.title) for x in book.index.values() if x.source in headings)
        compact = (
            selection.compact_titles or by != "reader"
            or text + names >= limit or len(book.text.encode()) >= byte_limit
        )
        if compact:
            names = sum(len(index.documents[doc].original_name) for doc in labels.values())
        allowance = selection.context_allowance if by == "reader" else 0
        reserved = 0
        prior_request = any(s.by != "reader" for s in selection.follow_ups)
        if not prior_request:
            reserved = min(1_500, max(0, limit - text - names - allowance) // 4)
        changes, compact = additions(
            index, selection.ids, allowed, results, characters=limit - reserved,
            byte_limit=byte_limit, check=search._check, compact_titles=compact,
            finish_context=by != "reader", revisit_page=prior_request, context_allowance=allowance,
        )
        follow_ups = tuple(
            FocusedSearch(by=by, document_id=doc, added_lines=len(keys))
            for (doc, _), keys in zip(queries, changes, strict=True)
        )
        return replace(
            selection, ids=selection.ids.union(*changes), queries=selection.queries + len(results),
            follow_ups=selection.follow_ups + follow_ups,
            # An unsuccessful enquiry must not change the active reading.
            compact_titles=compact if any(changes) else selection.compact_titles,
        )
