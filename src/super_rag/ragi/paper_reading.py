"""Select original passages across the eligible prose of a small, pinned Topic."""

from __future__ import annotations

from itertools import zip_longest
from typing import TYPE_CHECKING, TypedDict

from super_rag.retrieval.admission import AccessClass
from super_rag.retrieval.answer_detail import AdaptiveContextMode, decide_remote_context_disclosure
from super_rag.retrieval.associative_evidence import session as study
from super_rag.retrieval.contracts import text_digest
from super_rag.retrieval.direct_scientific_answers import modes, papers

if TYPE_CHECKING:
    from collections.abc import Callable

    from super_rag.ragi.saved_project_search import SavedProjectSearch, _Passage, _ProjectIndex
    from super_rag.retrieval.answer_detail import AnswerDetailPolicyBundle
    from super_rag.retrieval.local_index import IndexedLeaf
    from super_rag.runtime.executor import RunnerRequest
    from super_rag.wiki.routing_contracts import EvidenceLaneProfile

SHORT_COLLECTION = 64
READING_BYTES = 34_000
READING_ITEMS = 64


def retained_limit(
    search: SavedProjectSearch, lane: EvidenceLaneProfile, assessment: int, writer: int
) -> Callable[[], int]:
    """Avoid applying a second smaller limit to an already bounded paper reading.

    The source provider evaluates this only after its first retrieval.
    Duplicate or rejected ranges do not change the ordinary allowance.
    """
    limit = min(READING_ITEMS, lane.max_total_candidates, assessment, writer)
    if limit < 1:
        raise ValueError("no authorisation to read passages")
    return lambda: limit if search._paper_added else lane.final_evidence_limit


def key(index: _ProjectIndex, local: str) -> str:
    from super_rag.ragi.saved_project_search import _scoped_leaf_key

    return "source-leaf:" + _scoped_leaf_key(index.project, local)


def _unchanged(index: _ProjectIndex) -> None:
    snapshot = index.snapshot
    if (
        index.project.corpus_generation_id != snapshot.generation.generation_id
        or len(snapshot.documents) != len(index.documents)
        or any(index.documents.get(d.document_id) != d for d in snapshot.documents)
        or len(snapshot.leaves) != len(index.leaves)
        or any(index.leaves.get(x.leaf_id) != x for x in snapshot.leaves)
    ):
        raise ValueError("different Topic version or original location")


def eligible(
    index: _ProjectIndex, request: RunnerRequest, allowed: frozenset[str]
) -> tuple[papers.Paper, ...]:
    from super_rag.ragi.saved_project_search import _scoped_document_id

    if (
        request.tenant_scope != "public"
        or request.allowed_access_scope != {"public"}
        or AccessClass.public not in request.allowed_access_classes
    ):
        return ()
    _unchanged(index)
    snapshot = index.snapshot
    books: list[papers.Paper] = []
    for original in snapshot.documents:
        doc = original.document_id
        scoped = _scoped_document_id(index.project, doc)
        if (
            (request.allowed_document_ids and scoped not in request.allowed_document_ids)
            or (allowed and scoped not in allowed)
            or original.source_authority < request.minimum_source_authority
        ):
            continue
        lines = []
        for leaf in snapshot.leaves:
            if leaf.document_id != doc or leaf.modality not in {"heading", "paragraph"}:
                continue
            if (
                index.leaves.get(leaf.leaf_id) != leaf
                or leaf.content_digest != text_digest(leaf.text)
                or leaf.generation_id != index.project.corpus_generation_id
            ):
                raise ValueError("paper source changed")
            lines.append(
                papers.Line(
                    key(index, leaf.leaf_id),
                    leaf.source_order % 1_000_000,
                    leaf.page_index + 1,
                    leaf.text,
                    leaf.content_digest,
                )
            )
        if lines:
            books.append(
                papers.Paper(
                    scoped,
                    original.original_name,
                    request.generation.generation_id,
                    tuple(sorted(lines, key=lambda item: item.number)),
                )
            )
    return tuple(books)


def prepare(
    search: SavedProjectSearch, request: RunnerRequest, bundle: AnswerDetailPolicyBundle | None
) -> tuple[tuple[str, ...], ...]:
    """Run before timed index retrieval. No passage is issued or made citable here."""
    session = search._direct_session
    if (
        not session
        or not search._isolated_study
        or not search._single_chat
        or session.direct_answer not in modes.PAPERS
    ):
        raise ValueError("unregistered full paper reading")
    session.guard()
    if (
        session.request != request.request_id
        or session.question != request.user_query
        or request.generation != search.generation
        or session.generation != search.generation.generation_id
    ):
        raise ValueError("different paper request")

    def skip(reason: str) -> tuple[tuple[str, ...], ...]:
        study.observe("paper_skip", dict(reason=reason))
        return ()

    from super_rag.ragi.direct_paragraphs import preserve_inventory

    # Match admission in SavedProjectSearch. A plan covering several sources
    # can allow a larger search while still retrieving focused passages.
    plan = request.question_requirement_plan
    if (
        not plan
        or request.planning_terminal_kind
        or not bundle
        or len(search._projects) != 1
        or preserve_inventory(plan)
    ):
        return skip("scope or prior terminal")
    (project,) = search._projects
    index = search._indexes.get(project.project_id)
    if not index or index.project != project:
        return skip("no authenticated planning index")
    if len(index.documents) > papers.MAX_PAPERS or len(index.leaves) <= SHORT_COLLECTION:
        return skip("collection size")
    # A named study can be one part of a broader question. Narrow the
    # pooled reading only when every material part is restricted. The
    # request's own access limits are always checked in eligible().
    scopes = [
        frozenset(r.planning.allowed_document_ids) if r.planning else frozenset()
        for r in plan.requirements
        if r.material
    ]
    allowed: frozenset[str] = frozenset().union(*scopes) if scopes and all(scopes) else frozenset()
    books: list[papers.Paper] = []
    for paper in eligible(index, request, allowed):
        session.guard()
        try:
            # Only complete, sendable papers count towards the pooled request.
            # The dispatch boundary repeats these checks on the actual bytes.
            papers.invocation(session, paper, len(books) + 1)
        except papers.PaperSizeError:
            study.observe(
                "paper_skip", dict(document=paper.document, reason="paper exceeds a single reading")
            )
            continue
        books.append(paper)
    if not books:
        return skip("no applicable papers")
    total = sum(len(b.name) + sum(len(item.text) for item in b.lines) for b in books)
    if total > bundle.remote_context_disclosure.maximum_remote_context_characters:
        return skip("collection exceeds the remote context allowance")
    decision = decide_remote_context_disclosure(
        request_id=request.request_id,
        modes=(AdaptiveContextMode.document_complete,),
        access_scopes=request.allowed_access_scope,
        requested_characters=total,
        policy=bundle.remote_context_disclosure,
    )
    if decision.admitted_characters != total:
        return skip(decision.reason_code)
    found = []
    for i, paper in enumerate(books, 1):
        if index.files is not None:
            index.files.require_read_files_unchanged()
        found.append(papers.locate(session, paper, i))
    session.guard()
    return tuple(group for row in zip_longest(*found) for group in row if group)


class Added(TypedDict):
    requested: list[str]
    sources: list[str]
    members: list[list[str]]
    bytes: int
    anchor: str


class Selection(TypedDict):
    added: list[Added]
    skipped: list[dict[str, object]]


def include(
    index: _ProjectIndex,
    ranked: tuple[tuple[int, _Passage], ...],
    chosen: dict[str, _Passage],
    groups: tuple[tuple[str, ...], ...],
    *,
    guard: Callable[[], None],
    max_items: int = READING_ITEMS,
    max_bytes: int = READING_BYTES,
) -> Selection:
    """Keep the indexed reading. A whole location may contain incomplete outer sentences."""
    from collections import defaultdict

    from super_rag.ragi.direct_paragraphs import _whole
    from super_rag.ragi.saved_project_search import _Passage

    guard()
    _unchanged(index)
    project = index.project
    anchors: dict[str, str] = {}
    for _, hit in ranked:
        doc = hit.leaf.document_id
        if (
            hit.project != project
            or hit.document != index.documents.get(doc)
            or hit.leaf != index.leaves.get(hit.leaf.leaf_id)
            or hit.leaf.generation_id != project.corpus_generation_id
        ):
            raise ValueError("unverified search anchor")
        anchors.setdefault(doc, key(index, hit.leaf.leaf_id))
    by_key = {key(index, k): v for k, v in index.leaves.items()}
    members: dict[str, list[IndexedLeaf]] = defaultdict(list)
    for local, paragraph in index.read_together.items():
        members[paragraph.leaf_id].append(index.leaves[local])
    for parts in members.values():
        parts.sort(key=lambda item: item.source_order)
    report: Selection = {"added": [], "skipped": []}
    pending: dict[str, _Passage] = {}
    issued = {}
    used = sum(len(p.leaf.text.encode()) for p in chosen.values())

    # Keep model order within two groups. A single 24-line run must not use up
    # most of the available slots before other papers have contributed.
    def cost(group: tuple[str, ...]) -> bool:
        return (
            sum(1 for k in group if k in by_key and by_key[k].leaf_id not in index.read_together)
            > 4
        )

    for group in sorted(groups, key=cost):
        guard()
        if not group or len(group) > papers.MAX_POSITIONS or not set(group) <= by_key.keys():
            raise ValueError("unknown paper positions")
        first = by_key[group[0]]
        doc = first.document_id
        sources = {}
        for i, k in enumerate(group):
            leaf = by_key[k]
            if (
                leaf.document_id != doc
                or leaf.page_index != first.page_index
                or leaf.modality not in {"paragraph", "heading"}
                or leaf.source_order != first.source_order + i
                or leaf.generation_id != project.corpus_generation_id
                or leaf.content_digest != text_digest(leaf.text)
            ):
                raise ValueError("unverified passage range")
            target = index.read_together.get(leaf.leaf_id, leaf)
            source = key(index, target.leaf_id)
            if source not in chosen and source not in pending:
                sources[source] = target

        size = sum(len(t.text.encode()) for t in sources.values())
        reason = ""
        if doc not in anchors:
            reason = "no ranked source in the permitted search"
        elif not sources:
            reason = "already selected"
        elif len(chosen) + len(pending) + len(sources) > max_items or used + size > max_bytes:
            reason = "context limit"
        if reason:
            report["skipped"].append(dict(requested=list(group), reason=reason))
            continue
        lineage = []
        for source, target in sources.items():
            name = target.leaf_id
            constituent = members.get(name, [target])
            if name in members:
                if (
                    name in index.leaves
                    or name in index.issued
                    or not _whole(constituent, target)
                    or target.content_digest != text_digest(target.text)
                    or any(
                        index.read_together.get(row.leaf_id) != target
                        or row.content_digest != text_digest(row.text)
                        for row in constituent
                    )
                ):
                    raise ValueError("unverified mapped source in paper reading")
                issued[name] = target
            elif index.leaves.get(name) != target:
                raise ValueError("missing original")
            lineage.append([key(index, t.leaf_id) for t in constituent])
            pending[source] = _Passage(project, index.documents[doc], target)
        used += size
        report["added"].append(
            dict(
                requested=list(group),
                sources=list(sources),
                members=lineage,
                bytes=size,
                anchor=anchors[doc],
            )
        )
    guard()
    chosen.update(pending)
    index.issued.update(issued)
    return report
