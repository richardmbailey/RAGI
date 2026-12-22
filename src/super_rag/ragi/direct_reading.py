"""Complement a ranked reading with distinct, authenticated paragraphs from the same papers."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import pairwise
from typing import TYPE_CHECKING, cast

from super_rag.ragi.direct_paragraphs import _closed
from super_rag.retrieval.contracts import text_digest

if TYPE_CHECKING:
    from collections.abc import Callable

    from super_rag.ragi.saved_project_search import _Passage, _ProjectIndex
    from super_rag.retrieval.associative_evidence.session import Session
    from super_rag.retrieval.local_index import IndexedLeaf

# These are extra slots after the existing reading. The ranker, comparison prompts
# and input limits remain independent of the experiment.
INITIAL_SLOTS = 10
EXTRA_BYTES = 12_000
FOCUSED_SLOTS = 6
FOCUSED_BYTES = 8_000
SHORT_RUN = 8
LINE_SLOTS = 20
LINE_BYTES = 2_400
VERSION = (
    "related-originals.v4",
    INITIAL_SLOTS,
    EXTRA_BYTES,
    FOCUSED_SLOTS,
    FOCUSED_BYTES,
    LINE_SLOTS,
    LINE_BYTES,
)


def _pairs(text: str) -> set[tuple[str, str]]:
    words = re.findall(r"[^\W_]{2,}", unicodedata.normalize("NFKC", text).casefold())
    return {(a, b) for a, b in pairwise(words) if min(len(a), len(b)) >= 4}


def _terms(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"[^\W_]{2,}", unicodedata.normalize("NFKC", text).casefold()))


def add(
    index: _ProjectIndex,
    ranked: tuple[tuple[int, _Passage], ...],
    chosen: dict[str, _Passage],
    question: str,
    *,
    previous: set[str],
    slots: int,
    remaining: int,
    guard: Callable[[], None],
) -> list[dict[str, object]]:
    """Never substitute for an existing hit or manufacture text from separate locations."""
    from super_rag.ragi.saved_project_search import _Passage, _scoped_leaf_key

    if not ranked or not chosen or slots <= 0 or remaining <= 0:
        return []
    guard()
    project = index.project

    def source(k: str) -> str:
        return "source-leaf:" + _scoped_leaf_key(project, k)

    documents = {}
    anchors: dict[str, str] = {}
    rank: dict[str, int] = {}
    for position, hit in ranked:
        leaf = hit.leaf
        if (
            hit.project != project
            or hit.document != index.documents.get(leaf.document_id)
            or index.leaves.get(leaf.leaf_id) != leaf
            or leaf.generation_id != project.corpus_generation_id
        ):
            raise ValueError("unverified document in ranked reading")
        documents[leaf.document_id] = hit.document
        anchors.setdefault(leaf.document_id, source(leaf.leaf_id))
        if group := index.read_together.get(leaf.leaf_id):
            rank.setdefault(group.leaf_id, position)

    # A title, an internal citation or the model's preferred label cannot expand
    # the set of permitted documents. Only an actual hit in this search can do so.
    paragraphs: dict[str, IndexedLeaf] = {}
    members: dict[str, list[str]] = defaultdict(list)
    occupied = {
        (p.leaf.document_id, element) for p in chosen.values() for element in p.leaf.element_ids
    }
    used = {p.leaf.content_digest for p in chosen.values()}
    seen = previous | chosen.keys()
    for line, p in index.read_together.items():
        if p.document_id in documents and p.leaf_id not in index.issued:
            if paragraphs.setdefault(p.leaf_id, p) != p:
                raise ValueError("conflicting paragraph identity")
            members[p.leaf_id].append(line)

    query = _terms(question)
    cues: dict[str, set[str]] = defaultdict(set)
    counts: Counter[str] = Counter()
    sections: Counter[tuple[str, tuple[str, ...]]] = Counter()
    for hit in chosen.values():
        doc = hit.leaf.document_id
        cues[doc].update(_terms(hit.leaf.text))
        counts[doc] += 1
        sections[doc, hit.leaf.heading_path] += 1
    pool = {}
    frequency: Counter[str] = Counter()
    for i, (k, p) in enumerate(paragraphs.items()):
        if i % 128 == 0:
            guard()
        if (
            p.content_digest in used
            or source(k) in seen
            or any((p.document_id, e) in occupied for e in p.element_ids)
            or any(source(line) in seen for line in members[k])
        ):
            continue
        terms = _terms(p.text)
        if not terms or len(p.text.encode()) > remaining:
            continue
        frequency.update(terms)
        pool[k] = terms

    # Weight infrequent terms within the actual candidate set. Keep the hybrid
    # rank as a prior and reduce repetition of the same study and section.
    weights = {t: math.log1p(len(pool) / n) for t, n in frequency.items()}
    values = {}
    for k, terms in pool.items():
        p = paragraphs[k]
        common = terms & query
        related = terms & cues[p.document_id]
        if not common and k not in rank and len(related) < 2:
            continue
        relevance = sum(weights[t] for t in sorted(common))
        overlap = sum(weights[t] for t in sorted(related - common))
        prior = 1 / (1 + rank[k] / 12) if k in rank else 0.0
        # Broken column turns and strings of abbreviated names can be useful,
        # but prefer self-contained text. Punctuation only affects rank.
        edge = 0.55 if p.text.lstrip()[:1].islower() else 1.0
        if not p.text.rstrip().endswith((".", "!", "?", ")", "”")):
            edge *= 0.70
        punctuation = sum(c in ".,;" for c in p.text)
        density = min(1.0, len(p.text) / max(1, 22 * punctuation))
        values[k] = ((relevance + 0.12 * overlap) / math.sqrt(len(terms)) + prior) * edge * density

    additions: list[dict[str, object]] = []
    while values and len(additions) < slots:
        guard()

        def score(k: str) -> tuple[float, int, int, str]:
            item = paragraphs[k]
            times = counts[item.document_id]
            section = sections[item.document_id, item.heading_path] if item.heading_path else 0
            return (
                values[k] / math.sqrt(1 + times + section),
                -rank.get(k, 10**9),
                -item.source_order,
                k,
            )

        k = max(values, key=score)
        del values[k]
        p = paragraphs[k]
        cost = len(p.text.encode())
        if cost > remaining or p.content_digest in used or not _closed(index, members[k], p):
            continue
        if (
            p.generation_id != project.corpus_generation_id
            or p.content_digest != text_digest(p.text)
            or any(index.leaves[t].generation_id != p.generation_id for t in members[k])
        ):
            raise ValueError("changed paragraph in additional reading")
        key = source(k)
        if k in index.leaves or k in index.issued or key in chosen:
            raise ValueError("repeated source identity")
        guard()
        chosen[key] = _Passage(project, documents[p.document_id], p)
        index.issued[k] = p
        additions.append(
            dict(
                source=key,
                anchor=anchors[p.document_id],
                lines=[
                    source(t)
                    for t in sorted(members[k], key=lambda t: index.leaves[t].source_order)
                ],
                origin="ranked" if k in rank else "same document",
                rank=rank.get(k),
                bytes=cost,
            )
        )
        counts[p.document_id] += 1
        sections[p.document_id, p.heading_path] += 1
        used.add(p.content_digest)
        remaining -= cost
    guard()
    return additions


def window(
    index: _ProjectIndex,
    ranked: tuple[tuple[int, _Passage], ...],
    chosen: dict[str, _Passage],
    question: str,
    *,
    previous: set[str],
    slots: int,
    remaining: int,
    guard: Callable[[], None],
    focused: bool = False,
) -> dict[str, object]:
    """Return one related run without an enclosing paragraph. Every line keeps its identity."""
    from super_rag.ragi.saved_project_search import _Passage, _scoped_leaf_key

    maximum = min(slots, LINE_SLOTS)
    if maximum < 3 or remaining <= 0 or not chosen or not ranked:
        return {}
    guard()
    project = index.project

    def source(p: IndexedLeaf) -> str:
        return "source-leaf:" + _scoped_leaf_key(project, p.leaf_id)

    anchors: dict[str, str] = {}
    order: dict[str, int] = {}
    for rank, hit in ranked:
        p = hit.leaf
        if (
            hit.project != project
            or hit.document != index.documents.get(p.document_id)
            or index.leaves.get(p.leaf_id) != p
            or p.generation_id != project.corpus_generation_id
        ):
            raise ValueError("unverified document in native reading")
        anchors.setdefault(p.document_id, source(p))
        order.setdefault(p.leaf_id, rank)

    occupied = {
        (p.leaf.document_id, k)
        for p in chosen.values()
        for k in p.leaf.element_ids
        if not (focused and p.leaf.leaf_id in index.leaves)
    }
    by_doc: dict[str, list[IndexedLeaf]] = defaultdict(list)
    termsets = {}
    freq: Counter[str] = Counter()
    for i, (k, p) in enumerate(index.leaves.items()):
        if i % 128 == 0:
            guard()
        if (
            p.document_id not in anchors
            or p.leaf_id != k
            or p.modality != "paragraph"
            or k in index.read_together
            or len(p.element_ids) != 1
            or p.generation_id != project.corpus_generation_id
            or (p.document_id, p.element_ids[0]) in occupied
            or (source(p) in previous and not (focused and source(p) in chosen))
        ):
            continue
        by_doc[p.document_id].append(p)
        termsets[k] = _terms(p.text)
        freq.update(termsets[k])

    # Rank short windows rather than single lines. A definition and the clause
    # that restricts it can occupy different lines. Never join their source text.
    query = _terms(question)
    phrases = _pairs(question)
    weights = {k: math.log1p(len(termsets) / n) for k, n in freq.items() if k in query}
    best: tuple[float, int, int, str] | None = None
    found: tuple[IndexedLeaf, ...] = ()
    for doc, leaves in by_doc.items():
        guard()
        links = index.prose_navigation(doc)
        split = getattr(index, "split_word_lines", {})
        run: list[IndexedLeaf] = []
        for n, p in enumerate(sorted(leaves, key=lambda p: p.source_order)):
            if n % 128 == 0:
                guard()
            if p.leaf_id not in links or p.leaf_id in split:
                run = []
                continue
            if run:
                prev = run[-1]
                if (
                    p.page_index != prev.page_index
                    or p.heading_path != prev.heading_path
                    or p.source_order != prev.source_order + 1
                    or links[p.leaf_id][0] != prev.leaf_id
                    or links[prev.leaf_id][1] != p.leaf_id
                ):
                    run = []
            run = [*run[-(maximum - 1) :], p]
            if len(run) < 3 or not p.text.rstrip().endswith((".", "?", "!", "”")):
                continue
            # A tail may reverse the result if the previous line says, for
            # example, "no evidence that". Only take an intact sentence group.
            # Prefer a shorter excerpt if the complete thought fits within
            # eight lines. Preserve a longer run when no nearer boundary exists.
            offset = next(
                (
                    i
                    for i in range(max(0, len(run) - SHORT_RUN), len(run) - 2)
                    if i and run[i - 1].text.rstrip().endswith((".", "?", "!", "”"))
                ),
                0,
            )
            if offset and (not focused or len(run) > SHORT_RUN):
                run = run[offset:]
            ids = {part.leaf_id for part in run}
            if any(
                other.leaf_id not in ids
                for end in (run[0], p)
                for other in index.split_prose_companions(end)
            ):
                continue
            cost = sum(len(row.text.encode()) for row in run)
            if cost > min(remaining, LINE_BYTES):
                continue
            if focused and all(source(x) in chosen for x in run):
                continue
            words = set().union(*(termsets[x.leaf_id] for x in run))
            common = words & weights.keys()
            position = min(order.get(x.leaf_id, 10**9) for x in run)
            if len(common) < 2 and position == 10**9:
                continue
            overlap = sum(weights[t] for t in sorted(common))
            # Preserve local query context even when an intact clause needs
            # more lines than a short passage about the same two terms.
            nearby = phrases.intersection(_pairs(" ".join(row.text for row in run)))
            overlap += sum(weights[a] + weights[b] for a, b in sorted(nearby))
            score = overlap / math.sqrt(24 + len(words)) + 1 / (1 + position / 12)
            if run[0].text.lstrip()[:1].isupper():
                score *= 1.15
            rank_key = (score, -position, -p.source_order, p.leaf_id)
            if best is None or rank_key > best:
                best = rank_key
                found = tuple(run)
    guard()
    if not found:
        return {}
    if any(item.content_digest != text_digest(item.text) for item in found):
        raise ValueError("changed native text")
    additions = {source(x): _Passage(project, index.documents[x.document_id], x) for x in found}
    if len(additions) != len(found) or any(
        not focused
        or chosen[k].leaf != additions[k].leaf
        or chosen[k].project != project
        or chosen[k].document != additions[k].document
        for k in additions.keys() & chosen.keys()
    ):
        raise ValueError("ambiguous native reading")
    for k, hit in additions.items():
        chosen.setdefault(k, hit)
    return dict(
        lines=list(additions),
        anchor=anchors[found[0].document_id],
        bytes=sum(len(x.text.encode()) for x in found),
    )


def extend(
    index: _ProjectIndex,
    ranked: tuple[tuple[int, _Passage], ...],
    chosen: dict[str, _Passage],
    previous: set[str],
    session: Session,
    links: dict[str, tuple[str, ...]],
    guard: Callable[[], None],
) -> dict[str, object]:
    """Append context after normal selection, keeping each occurrence at its own page."""
    from super_rag.ragi.saved_project_search import _source_key
    from super_rag.ragi.surrounding_prose import join_companions
    from super_rag.retrieval.direct_scientific_answers import modes

    budget = session.corrections
    if not budget:
        raise ValueError("missing budget for additional reading")
    inquiry = session.direct_answer in modes.INQUIRY
    revisit = session.revisit if inquiry else None
    question = session.question
    slots = min(INITIAL_SLOTS, max(0, 64 - len(chosen)))
    remaining = EXTRA_BYTES
    if revisit:
        revisit.require(session)
        if budget.reading_priority != tuple(k for k, _ in revisit.supplied):
            raise ValueError("changed first reading")
        ranked = tuple(
            (n, p) for n, p in ranked if "source-leaf:" + _source_key(p) in budget.focus_hits
        )
        question = revisit.proposal.query
        slots = min(FOCUSED_SLOTS, max(0, 64 - len(chosen)))
        remaining = FOCUSED_BYTES

    before = len(chosen)
    extras = add(
        index,
        ranked,
        chosen,
        question,
        previous=previous,
        slots=slots,
        remaining=remaining,
        guard=guard,
    )
    optional: tuple[tuple[str, ...], ...] = tuple((k,) for k in tuple(chosen)[before:])
    candidates = chosen.copy() if revisit else chosen
    run = window(
        index,
        ranked,
        candidates,
        question,
        previous=previous,
        slots=min(LINE_SLOTS, max(0, 64 - len(chosen))),
        remaining=LINE_BYTES,
        guard=guard,
        focused=bool(revisit),
    )
    if run:
        lines = tuple(cast(list[str], run["lines"]))
        if revisit:
            # An overlapping run makes its new lines required for the old hit.
            # Check the complete set before changing any dependencies.
            required = links.copy()
            join_companions(required, lines[0], lines[1:])
            request = dict.fromkeys((*budget.reading_priority, lines[0], *required[lines[0]]))
            if len(request) <= budget.reading_limit:
                budget.reading_priority = tuple(request)
                chosen.update(candidates)
                links.update(required)
            else:
                run = {}
        else:
            join_companions(links, lines[0], lines[1:])
            optional += (lines,)
    budget.supplements += optional
    return dict(
        supplement=extras,
        extra_slots=slots,
        native=run,
        reading_hits=["source-leaf:" + _source_key(p) for _, p in ranked],
        **({"focused": revisit.first.seal} if revisit else {}),
    )
