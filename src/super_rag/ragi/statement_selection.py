"""Map verified native prose to request-local evidence ids before Chat admission."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from super_rag.ragi.surrounding_prose import join_companions, original_window
from super_rag.retrieval.associative_evidence.policy import exact_digest
from super_rag.retrieval.evidence_context.lines import Catalogue, Line, Statement, ended, statements
from super_rag.retrieval.evidence_context.policy import MAX_LINE, MAX_PARTS
from super_rag.retrieval.evidence_context.selection import select

if TYPE_CHECKING:
    from super_rag.ragi.saved_project_search import SavedProjectSearch, _Passage


def reconsider(
    search: SavedProjectSearch,
    catalogue: Catalogue,
    initial: dict[str, _Passage],
    *,
    protected: set[str],
    required: dict[str, tuple[str, ...]],
    prior: set[str],
    diagnostics: dict[str, object],
    expand: bool,
) -> dict[str, _Passage]:
    """Retain material leads and protect the existing topic, table and source rules."""
    from super_rag.ragi.saved_project_search import ProjectSearchBudgetError, _scoped_leaf_key

    choices = initial.copy()
    owners = {search._passage_identity(v): k for k, v in initial.items()}
    topics: set[str] = set()
    proposals: dict[str, tuple[Statement, ...]] = {}
    rejected: dict[str, str] = {}
    registered: dict[str, Line] = {}

    def check() -> None:
        if search._stopped.is_set() or search._cancellation.cancelled:
            raise ProjectSearchBudgetError("cancelled during evidence context selection")
        if expand and search._clock() >= search._deadline:
            raise ProjectSearchBudgetError("no time for evidence context selection")

    def inspect(key: str, passage: _Passage, *, propose: bool) -> None:
        check()
        leaf, project, document = passage.leaf, passage.project, passage.document
        index = search._indexes.get(project.project_id)

        def scoped(leaf_id: str) -> str:
            return "source-leaf:" + _scoped_leaf_key(project, leaf_id)

        if (
            leaf.modality != "paragraph"
            or index is None
            or project not in search._projects
            or index.project != project
            or index.documents.get(leaf.document_id) != document
            or key != scoped(leaf.leaf_id)
            or len(leaf.text) > MAX_LINE
        ):
            return
        # Lexical-only indexes have no parser map. Record a single original
        # without inferring any neighbour from its index position.
        window = original_window(
            leaf,
            index.leaves,
            index.prose_navigation(document.document_id),
            radius=MAX_PARTS if propose else 1,
        )
        if not window:
            return
        pos = window.index(leaf)
        previous = window[pos - 1] if pos else None
        following = window[pos + 1] if pos + 1 < len(window) else None
        # The ordinary neighbouring window deliberately stops at page and
        # heading changes. Register only the specific split proved by layout.
        split = index.split_word_lines.get(leaf.leaf_id)
        if split is not None and leaf in split:
            if leaf == split[0]:
                following = split[1]
            elif leaf == split[1]:
                previous = split[0]
        registered[key] = Line(
            exact_digest(leaf.text),
            scoped(previous.leaf_id) if previous else None,
            scoped(following.leaf_id) if following else None,
            bool(previous and not ended(previous.text)),
        )
        if not propose:
            return

        # Use only an unbroken sequence. A line too large for the normal
        # citation card cannot supply the missing context of a continuation.
        left, right = pos, pos
        while left and len(window[left - 1].text) <= MAX_LINE:
            left -= 1
        while right + 1 < len(window) and len(window[right + 1].text) <= MAX_LINE:
            right += 1
        entries = {scoped(item.leaf_id): item for item in window[left : right + 1]}
        groups = statements(
            tuple((k, item.text) for k, item in entries.items()),
            before=left > 0 or pos == MAX_PARTS,
        )
        opportunities = []
        for group in groups:
            if not group.bounded or key not in group.keys:
                continue
            if set(group.keys) <= initial.keys():
                opportunities.append(group)
                continue
            additions = {}
            locations: dict[str, str] = {}
            for identity in group.keys:
                candidate = replace(passage, leaf=entries[identity], table_companions=())
                raw = search._passage_identity(candidate)
                if (
                    search._publication_owners.get(raw, project.project_id) != project.project_id
                    or owners.get(raw, identity) != identity
                    or locations.setdefault(raw, identity) != identity
                    or (identity in choices and choices[identity].leaf != candidate.leaf)
                ):
                    rejected[key] = "different_original"
                    break
                additions[identity] = candidate
            else:
                for name, item in additions.items():
                    choices.setdefault(name, item)
                owners.update(locations)
                opportunities.append(group)

        proposals[key] = tuple(opportunities)

    for key, item in initial.items():
        if (
            item.project.project_id not in topics
            or item.leaf.modality != "paragraph"
            or item.table_companions
            or search._passage_identity(item) in prior
        ):
            protected.add(key)
        topics.add(item.project.project_id)
        inspect(key, item, propose=expand and not item.table_companions)
    lengths = {k: len(p.leaf.text) for k, p in choices.items()}
    result = select(tuple(initial), protected, required, proposals, lengths)
    chosen = {k: choices[k] for k in result.keys}
    added = [k for k in chosen if k not in initial]
    displaced = [k for k in initial if k not in chosen]
    for key in added:
        inspect(key, chosen[key], propose=False)
    check()
    catalogue.remember({k: v for k, v in registered.items() if k in chosen})
    for key in displaced:
        original = search._passage_identity(initial[key])
        if original not in prior:
            search._publication_owners.pop(original, None)
        required.pop(key, None)
    for key in added:
        owner = chosen[key]
        location = search._passage_identity(owner)
        search._publication_owners[location] = owner.project.project_id
        search._origins.setdefault(location, set()).add(key)
    for group_ids in result.included:
        join_companions(required, group_ids[0], group_ids[1:])
    if any(k not in chosen or not set(v) <= chosen.keys() for k, v in required.items()):
        raise ValueError("evidence context split a required group")
    diagnostics["evidence_context"] = dict(
        original=list(initial),
        selected=list(chosen),
        original_characters=sum(lengths[k] for k in initial),
        selected_characters=sum(lengths[k] for k in chosen),
        added=added,
        displaced=displaced,
        groups=result.included,
        unavailable={**rejected, **result.unavailable},
    )
    return chosen
