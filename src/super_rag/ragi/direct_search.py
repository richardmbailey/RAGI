"""Preserve the ordinary hit order. A supplementary search should buy new reading."""

from __future__ import annotations

from typing import TYPE_CHECKING

from super_rag.ragi.surrounding_prose import original_window
from super_rag.retrieval.associative_evidence import session as study
from super_rag.retrieval.associative_evidence.search import _normal
from super_rag.retrieval.direct_scientific_answers import modes

if TYPE_CHECKING:
    from super_rag.ragi.contracts import SavedProjectVersion
    from super_rag.ragi.saved_project_search import SavedProjectSearch, _Passage, _ProjectIndex


def unseen(hits: tuple[str, ...], earlier: set[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(k for k in hits if k not in earlier))


def _nearby(
    search: SavedProjectSearch,
    project: SavedProjectVersion,
    anchor: str,
    documents: frozenset[str],
    *,
    across: bool = False,
    current: frozenset[str] | None = None,
) -> tuple[_Passage, ...]:
    from super_rag.ragi.saved_project_search import _Passage, _scoped_document_id, _scoped_leaf_key

    card = search.citations[anchor]
    if card.saved_project != project:
        return ()
    index = search._indexes[project.project_id]
    search._check()
    document = index.documents[card.document_id]
    leaf = index.leaves.get(card.source_leaf_id) or index.issued[card.source_leaf_id]
    if (
        not card.current
        or card.evidence_id != anchor
        or anchor != "source-leaf:" + _scoped_leaf_key(project, leaf.leaf_id)
        or index.project != project
        or leaf.document_id != document.document_id
        or leaf.content_digest != card.content_digest
        or _scoped_document_id(project, document.document_id) not in documents
    ):
        raise ValueError("changed or unselected document for neighbouring text")
    links = index.prose_navigation(leaf.document_id)
    if leaf.leaf_id in index.issued:
        boundaries = sorted(
            (index.leaves[key] for key, p in index.read_together.items() if p == leaf),
            key=lambda line: line.source_order,
        )
        if not boundaries:
            raise ValueError("missing original paragraph components")
        window = tuple(
            other
            for edge in (boundaries[0], boundaries[-1])
            for other in original_window(edge, index.leaves, links, radius=3)
            if other not in boundaries
        )
    else:
        boundaries = [leaf]
        window = original_window(leaf, index.leaves, links, radius=3)
    if across:
        from super_rag.ragi.direct_neighbours import separate
        from super_rag.ragi.direct_paragraphs import MAX_BYTES

        separate_lines = separate(
            index,
            leaf,
            boundaries,
            window,
            search._candidate_evidence_ids,
            MAX_BYTES - search._paragraph_bytes,
            search._check,
            current or frozenset(),
        )
        window = separate_lines if current is not None else window + separate_lines
    search._check()
    return tuple(_Passage(project, document, other) for other in window if other != leaf)


def prepare(
    search: SavedProjectSearch,
    session: study.Session,
    passages: tuple[_Passage, ...],
    project: SavedProjectVersion,
    allowed: frozenset[str],
    queries: tuple[str, ...],
) -> tuple[_Passage, ...]:
    from super_rag.ragi.saved_project_search import _scoped_document_id, _source_key

    session.guard()
    if session.direct_answer not in modes.LOOKUP or project not in search._projects:
        raise ValueError("unregistered selection change")
    old = search._candidate_evidence_ids
    revisit = session.revisit
    neighbours: tuple[_Passage, ...] = ()
    if revisit:
        revisit.require(session)
        target = frozenset(revisit.proposal.document_ids)
        if queries != (revisit.proposal.query,) or (target and allowed != target):
            raise ValueError("the further search changed scope")
        if revisit.adjacent and revisit.anchor:
            if session.resolve(revisit.anchor).document not in allowed:
                raise ValueError("the neighbouring source is outside the request")
            local = session.direct_answer in modes.INQUIRY and len(search._projects) == 1
            if local and passages:
                from super_rag.ragi.direct_neighbours import require_catalogue

                require_catalogue(search._indexes[project.project_id])
            neighbours = _nearby(
                search,
                project,
                revisit.anchor,
                allowed,
                across=not passages and local,
            )
    else:
        session.direct_queries.update(
            _normal(q) for q in (*queries, *search.initial_evidence_queries)
        )

    def identify(p: _Passage) -> str:
        if p.project != project or (
            allowed and _scoped_document_id(project, p.document.document_id) not in allowed
        ):
            raise ValueError("a ranked result is outside the search")
        return "source-leaf:" + _source_key(p)

    original = tuple(map(identify, passages))
    offered = passages
    if session.corrections and not revisit and not session.corrections.lookup:
        return passages
    if old or revisit:
        selected: dict[str, _Passage] = {}
        for item in (*neighbours, *passages):
            if session.direct_answer in modes.MAPPED:
                from super_rag.ragi.direct_paragraphs import already_read

                if already_read(search._indexes[project.project_id], item.leaf):
                    continue
            if (
                search._publication_owners.get(search._passage_identity(item), project.project_id)
                == project.project_id
            ):
                selected.setdefault(identify(item), item)
        keys = unseen(tuple(selected), old)
        offered = tuple(selected[k] for k in keys[: search._top_k])
        if revisit and session.direct_answer in modes.INQUIRY:
            if not session.corrections:
                raise ValueError("unregistered inquiry")
            session.corrections.focus_hits = frozenset(original)
            if not passages and neighbours and len(search._projects) == 1:
                free = session.corrections.reading_limit - len(session.corrections.reading_priority)
                offered = offered[: max(0, free)]
            if not offered and passages:
                # Reuse a genuine index hit as the anchor for a different
                # reading. Repeating just that hit never counts as progress.
                offered = tuple(
                    p
                    for p in passages
                    if (
                        search._publication_owners.get(
                            search._passage_identity(p), project.project_id
                        )
                        == project.project_id
                    )
                )[:1]
    session.guard()
    study.observe(
        "direct_ranked",
        dict(
            topic=project.project_id,
            raw=original,
            additional=bool(revisit),
            neighbours=list(map(identify, neighbours)),
            queries=queries,
            offered=list(map(identify, offered)),
            earlier=sorted(old),
        ),
    )
    return offered


def append_nearby(
    search: SavedProjectSearch,
    index: _ProjectIndex,
    chosen: dict[str, _Passage],
) -> tuple[list[dict[str, str]], int]:
    """Keep the entire ranked selection. Use only spare capacity for a new location."""
    from super_rag.ragi.direct_paragraphs import MAX_BYTES, reopen
    from super_rag.ragi.saved_project_search import _source_key

    session = search._direct_session
    if not session or session.direct_answer not in modes.INQUIRY:
        raise ValueError("unregistered local reading")
    revisit = session.revisit
    budget = session.corrections
    if (
        not revisit
        or not budget
        or not revisit.adjacent
        or not revisit.anchor
        or len(search._projects) != 1
        or not budget.focus_hits
    ):
        return [], 0
    revisit.require(session)
    if search._indexes.get(index.project.project_id) is not index:
        raise ValueError("different index for adjacent text")
    positions = _nearby(
        search,
        index.project,
        revisit.anchor,
        frozenset(revisit.proposal.document_ids),
        across=True,
        current=frozenset(p.leaf.leaf_id for p in chosen.values()),
    )
    occupied = {(p.leaf.document_id, e) for p in chosen.values() for e in p.leaf.element_ids}
    cost = 0
    added = []
    for item in positions:
        if len(chosen.keys() | set(budget.reading_priority)) >= budget.reading_limit:
            break
        line = "source-leaf:" + _source_key(item)
        paragraph = index.read_together[item.leaf.leaf_id]
        if any((paragraph.document_id, e) in occupied for e in paragraph.element_ids):
            continue
        if (
            search._publication_owners.get(search._passage_identity(item), index.project.project_id)
            != index.project.project_id
        ):
            continue
        entries, mapping, used = reopen(
            index, {line: item}, MAX_BYTES - search._paragraph_bytes - cost, set()
        )
        new = mapping[line]
        if new == line:
            continue
        if new in chosen or new in search._candidate_evidence_ids:
            raise ValueError("already read nearby paragraph")
        cost += used
        chosen.update(entries)
        budget.reading_priority += (new,)
        added.append(dict(anchor=revisit.anchor, line=line, passage=new))
    search._check()
    return added, cost
