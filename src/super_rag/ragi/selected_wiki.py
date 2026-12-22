"""Read-only graph projections for explicitly selected saved topics and reviewed answers."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.library.contracts import StoredDocument
from super_rag.library.provider import LibraryRetrievalProfile, paragraph_evidence_source_lineage
from super_rag.library.store import DocumentLibraryStore
from super_rag.ragi.citation_excerpts import saved_source_text
from super_rag.ragi.contracts import (
    CITATION_EXCERPT_SEPARATOR,
    WIKI_GRAPH_LABEL_LIMIT,
    ChatMessageView,
    CitationView,
    GraphPosition,
    ProjectSearchStatus,
    SavedProjectVersion,
)
from super_rag.ragi.database import RagiDatabase
from super_rag.ragi.knowledge_body import KnowledgeBodyStore
from super_rag.ragi.reviewed_claims import ReviewedAnswerClaims, ReviewedClaimBinding
from super_rag.ragi.saved_project_search import (
    _hybrid_index_directory,
    _saved_index_path,
    _SavedCorpus,
    _SavedFiles,
)
from super_rag.ragi.wiki_reader import _graph_node_label, _question_node_label
from super_rag.ragi.wiki_semantic_layout import semantic_source_positions
from super_rag.retrieval.contracts import canonical_digest
from super_rag.retrieval.local_index import IndexedLeaf
from super_rag.wiki.contracts import (
    WikiGenerationManifest,
    WikiRevision,
    wiki_revision_id_for_payload,
)
from super_rag.wiki.store import WikiStore

MAX_SELECTED_WIKI_TOPICS = 100
MAX_GRAPH_NODES = 10_000
MAX_GRAPH_EDGES = 30_000
_MAX_OVERVIEW_ANSWERS = 20
_MAX_WIKI_FILE_BYTES = 32 * 1024 * 1024

NodeType = Literal["topic", "entry", "revision", "claim", "source_leaf", "answer"]
EdgeType = Literal["contains_entry", "active_revision", "contains_claim", "supported_by", "cites_topic"]


class _View(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SelectedWikiNode(_View):
    node_id: str
    node_type: NodeType
    label: str = Field(min_length=1, max_length=WIKI_GRAPH_LABEL_LIMIT)
    topic_node_id: str | None = None
    message_id: str | None = None
    evidence_id: str | None = None
    claim_alias: str | None = None
    entry_ids: tuple[str, ...] = Field(default_factory=tuple, exclude_if=lambda value: not value)
    semantic_position: GraphPosition | None = Field(default=None, exclude_if=lambda value: value is None)


class SelectedWikiEdge(_View):
    edge_id: str
    source_id: str
    target_id: str
    edge_type: EdgeType


class SelectedWikiGraph(_View):
    nodes: tuple[SelectedWikiNode, ...] = Field(max_length=MAX_GRAPH_NODES)
    edges: tuple[SelectedWikiEdge, ...] = Field(max_length=MAX_GRAPH_EDGES)
    truncated: bool = False

    @model_validator(mode="after")
    def _graph_is_closed(self) -> SelectedWikiGraph:
        nodes = {node.node_id for node in self.nodes}
        if len(nodes) != len(self.nodes) or len({edge.edge_id for edge in self.edges}) != len(self.edges):
            raise ValueError("selected Wiki graph contains duplicate identities")
        if (
            any(edge.source_id not in nodes or edge.target_id not in nodes for edge in self.edges)
            or any(node.topic_node_id is not None and node.topic_node_id not in nodes for node in self.nodes)
        ):
            raise ValueError("selected Wiki graph references an absent node")
        return self


class SelectedWikiTopic(_View):
    project: SavedProjectVersion
    node_id: str
    wiki_state: Literal["ready", "empty", "unavailable", "other_page"]


class SelectedWikiOverview(_View):
    schema_version: Literal["ragi-selected-wiki-overview.v1"] = "ragi-selected-wiki-overview.v1"
    topics: tuple[SelectedWikiTopic, ...]
    graph: SelectedWikiGraph
    next_page: str | None = Field(default=None, exclude_if=lambda value: value is None)
    more_answers: bool = Field(default=False, exclude_if=lambda value: not value)


class SelectedWikiSource(_View):
    node_id: str
    evidence_id: str
    project: SavedProjectVersion
    document_id: str
    document_name: str
    page_index: int | None
    source_leaf_id: str
    content_digest: str
    available: bool
    excerpt: str | None = None
    passage_unavailable: bool = Field(default=False, exclude_if=lambda value: not value)


class SelectedWikiAnswer(_View):
    schema_version: Literal["ragi-selected-wiki-answer.v1"] = "ragi-selected-wiki-answer.v1"
    message_id: str
    question: str
    outcome: Literal["completed", "partial_answer"]
    projects: tuple[SavedProjectVersion, ...]
    project_searches: tuple[ProjectSearchStatus, ...]
    claims: tuple[ReviewedClaimBinding, ...]
    sources: tuple[SelectedWikiSource, ...]
    graph: SelectedWikiGraph


def _node_id(kind: str, *identities: str) -> str:
    return f"selected-wiki:{kind}:" + canonical_digest(list(identities)).removeprefix("sha256:")


def _topic_node(project: SavedProjectVersion) -> SelectedWikiNode:
    return SelectedWikiNode(
        node_id=_node_id("topic", project.project_id, project.version_id),
        node_type="topic", label=project.title,
    )


def _answer_node(message: ChatMessageView) -> SelectedWikiNode:
    return SelectedWikiNode(
        node_id=_node_id("answer", message.message_id), node_type="answer",
        label=_graph_node_label(message.question), message_id=message.message_id,
    )


def _edge(source: str, target: str, kind: EdgeType) -> SelectedWikiEdge:
    return SelectedWikiEdge(
        edge_id=_node_id("edge", source, target, kind),
        source_id=source, target_id=target, edge_type=kind,
    )


def _sha256(payload: bytes) -> str:
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def _read_saved_wiki_file(files: _SavedFiles, body: Path, path: Path) -> bytes:
    return files.read_bytes(path.relative_to(body).as_posix(), maximum=_MAX_WIKI_FILE_BYTES)


@dataclass(frozen=True)
class _WikiRevisionGraph:
    nodes: dict[str, tuple[NodeType, str]]
    edges: set[tuple[str, str, EdgeType]]


def _revision_graph(revision: WikiRevision, *, heading_only: bool) -> _WikiRevisionGraph:
    nodes: dict[str, tuple[NodeType, str]] = {
        revision.entry_id: ("entry", revision.title),
        revision.revision_id: ("revision", _question_node_label(revision.title)),
    }
    edges: set[tuple[str, str, EdgeType]] = {
        (revision.entry_id, revision.revision_id, "active_revision"),
    }
    if not heading_only:
        for citation in revision.citation_bindings:
            nodes[citation.source_leaf_id] = ("source_leaf", citation.citation_label)
        for claim in revision.claim_bindings:
            nodes[claim.claim_id] = ("claim", claim.claim_text)
            edges.add((revision.revision_id, claim.claim_id, "contains_claim"))
            edges.update((claim.claim_id, leaf, "supported_by") for leaf in claim.source_leaf_ids)
    return _WikiRevisionGraph(nodes, edges)


# A full graph resumes at an entry boundary. An exceptionally dense single
# entry may span edge pages, each of which repeats its nodes for context.
_Position = tuple[int, int]


def _saved_wiki_graph(
    files: _SavedFiles,
    body: Path,
    topic: SelectedWikiNode,
    *,
    node_budget: int,
    edge_budget: int,
    start: _Position | None,
    source_positions: Callable[[tuple[str, ...]], dict[str, GraphPosition]] | None = None,
) -> tuple[Literal["ready", "empty"], SelectedWikiGraph, _Position | None]:
    generation_id = files.manifest.wiki_generation_id
    if generation_id is None:
        return "empty", SelectedWikiGraph(nodes=(), edges=()), None
    wiki = WikiStore(DocumentLibraryStore(body).wiki_root)
    generation_path = wiki._generation_path(generation_id)
    manifest = WikiGenerationManifest.model_validate_json(
        _read_saved_wiki_file(files, body, generation_path / "manifest.json"),
    )
    if manifest.generation_id != generation_id:
        raise ValueError("saved Wiki manifest names another generation")
    if not manifest.entry_revision_ids:
        return "empty", SelectedWikiGraph(nodes=(), edges=()), None

    if node_budget < 2 or edge_budget < 2:
        return "ready", SelectedWikiGraph(nodes=(), edges=(), truncated=True), start

    payload = _read_saved_wiki_file(files, body, generation_path / "graph.json")
    if _sha256(payload) != manifest.file_digests.get("graph.json"):
        raise ValueError("saved Wiki graph digest differs from its generation")
    artifact = json.loads(payload)
    native_nodes = {node["id"]: node["type"] for node in artifact["nodes"]}
    native_edges = {(edge["source"], edge["target"], edge["type"]) for edge in artifact["edges"]}

    nodes: dict[str, tuple[NodeType, str]] = {}
    edges: set[tuple[str, str, EdgeType]] = set()
    entries: list[str] = []
    ownership: dict[str, set[str]] = {}
    semantic_leaves: set[str] = set()
    truncated = False
    resume: _Position | None = None
    first, edge_start = start or (0, 0)
    inventory = sorted(manifest.entry_revision_ids.items())
    for index in range(first, len(inventory)):
        entry_id, revision_id = inventory[index]
        if len(nodes) + 2 > node_budget or len(edges) + len(entries) + 2 > edge_budget:
            if start is not None:
                resume = (index, 0)
            truncated = True
            break
        revision = WikiRevision.model_validate_json(
            _read_saved_wiki_file(files, body, wiki.revision_path(revision_id)),
        )
        if (
            revision.entry_id != entry_id or revision.revision_id != revision_id
            or wiki_revision_id_for_payload(revision.model_dump(mode="json")) != revision_id
        ):
            raise ValueError("saved Wiki revision differs from its manifest")
        group = _revision_graph(revision, heading_only=False)
        if (
            any(native_nodes.get(identity) != kind for identity, (kind, _label) in group.nodes.items())
            or not group.edges <= native_edges
            or any(source not in group.nodes or target not in group.nodes for source, target, _ in group.edges)
        ):
            raise ValueError("saved Wiki graph is not closed over its reviewed revision")
        # Explicitly bounded previews may use headings. Normal browsing must
        # retain all claims and sources, even for a disproportionately large Topic.
        fits_nodes = len(nodes.keys() | group.nodes.keys()) <= node_budget
        room = edge_budget - len(edges) - len(entries) - 1
        if start is None:
            if not fits_nodes or len(group.edges - edges) > room:
                group = _revision_graph(revision, heading_only=True)
                truncated = True
        elif not fits_nodes or (entries and len(group.edges - edges) > room):
            resume = (index, 0)
            truncated = True
            break
        elif edge_start or (not entries and len(group.edges) > room):
            ordered = sorted(group.edges)
            group = _WikiRevisionGraph(group.nodes, set(ordered[edge_start:edge_start + room]))
            if edge_start + room < len(ordered):
                resume = (index, edge_start + room)
                truncated = True
            edge_start = 0
        nodes.update(group.nodes)
        for identity, (kind, _label) in group.nodes.items():
            ownership.setdefault(identity, set()).add(entry_id)
            if kind == "source_leaf" and revision.corpus_generation_id == files.manifest.corpus_generation_id:
                semantic_leaves.add(identity)
        edges.update(group.edges)
        entries.append(entry_id)
        if resume is not None:
            break

    scoped = {identity: _node_id("wiki", topic.node_id, identity) for identity in nodes}
    positions = source_positions(tuple(sorted(semantic_leaves))) if source_positions else {}
    return "ready", SelectedWikiGraph(
        # The public combined graph adds the parent; this scoped subgraph stays closed.
        nodes=(topic, *(SelectedWikiNode(
            node_id=scoped[identity], node_type=kind, label=_graph_node_label(label),
            topic_node_id=topic.node_id,
            entry_ids=tuple(scoped[owner] for owner in sorted(ownership[identity])),
            semantic_position=positions.get(identity),
        ) for identity, (kind, label) in nodes.items())),
        edges=(
            *(_edge(scoped[source], scoped[target], kind) for source, target, kind in sorted(edges)),
            *(_edge(topic.node_id, scoped[entry], "contains_entry") for entry in entries),
        ),
        truncated=truncated,
    ), resume


@dataclass(frozen=True)
class _SavedPassages:
    documents: dict[str, StoredDocument]
    leaves: dict[str, IndexedLeaf]


def _accessible_snapshot(store: KnowledgeBodyStore, project: SavedProjectVersion) -> _SavedPassages:
    if project.corpus_generation_id is None:
        raise ValueError("saved topic has no corpus")
    files = _SavedFiles(store, project, lambda: None)
    snapshot = _SavedCorpus(files.body, files).load_snapshot(project.corpus_generation_id)
    files.require_read_files_unchanged()
    return _SavedPassages(
        documents={document.document_id: document for document in snapshot.documents},
        leaves={leaf.leaf_id: leaf for leaf in snapshot.leaves},
    )


def _cited_projects(message: ChatMessageView) -> set[str]:
    return {cite.saved_project.project_id for cite in message.citations if cite.saved_project is not None}


class SelectedWikiReader:
    def __init__(
        self,
        database: RagiDatabase,
        store: KnowledgeBodyStore,
        *,
        search_profile: LibraryRetrievalProfile | None = None,
    ) -> None:
        self.database = database
        self.store = store
        self.search_profile = search_profile

    def _semantic_positions(
        self, project: SavedProjectVersion, source_leaf_ids: tuple[str, ...], *,
        files: _SavedFiles | None = None,
    ) -> dict[str, GraphPosition]:
        profile = self.search_profile
        generation_id = project.corpus_generation_id
        # Saved Wiki revisions use evidence IDs; learned rows use the underlying leaf IDs.
        native_ids = {leaf: leaf.replace("source-leaf:", "leaf:", 1) if leaf.startswith("source-leaf:") else leaf
                      for leaf in source_leaf_ids}
        requested = tuple(sorted(set(native_ids.values())))
        if profile is None or profile.learned_index_profile_id is None or generation_id is None or len(requested) < 2:
            return {}
        try:
            directory = _hybrid_index_directory(
                _saved_index_path(self.store, project, profile),
                require_references=profile.reference_traversal_policy is not None,
            )
            positions = semantic_source_positions(
                directory, source_leaf_ids_by_generation={generation_id: requested},
            )
            if len(positions) == len(requested):
                return {leaf: positions[native] for leaf, native in native_ids.items() if native in positions}
            files = files or _SavedFiles(self.store, project, lambda: None)
            corpus = _SavedCorpus(files.body, files)
            snapshot = corpus.load_snapshot(generation_id)
            lineage = paragraph_evidence_source_lineage(
                snapshot.leaves, corpus.load_paragraph_bundles(snapshot),
            )
            if not any(leaf in lineage for leaf in requested if leaf not in positions):
                return {leaf: positions[native] for leaf, native in native_ids.items() if native in positions}
            originals = {leaf: lineage.get(leaf, (leaf,)) for leaf in requested}
            projected = semantic_source_positions(directory, source_leaf_ids_by_generation={
                generation_id: tuple(sorted({source for leaves in originals.values() for source in leaves})),
            })
            resolved = {}
            for leaf, origins in originals.items():
                points = [projected[origin] for origin in origins if origin in projected]
                if points:
                    resolved[leaf] = GraphPosition(
                        x=sum(point.x for point in points) / len(points),
                        y=sum(point.y for point in points) / len(points),
                    )
            files.require_read_files_unchanged()
            return {leaf: resolved[native] for leaf, native in native_ids.items() if native in resolved}
        except (OSError, ValueError, KeyError, MemoryError):
            # Plot geometry is optional. Missing learned indexes never hide the saved graph.
            return {}

    def overview(
        self, project_ids: tuple[str, ...], *, limit: int | None = None,
        semantic: bool = False, after: str | None = None,
    ) -> SelectedWikiOverview:
        browsing = limit is None
        if limit is None:
            limit = MAX_GRAPH_NODES
        elif after is not None:
            raise ValueError("selected_wiki_preview_has_no_pages")
        selected = tuple(dict.fromkeys(project_ids))
        if not 1 <= len(selected) <= MAX_SELECTED_WIKI_TOPICS:
            raise ValueError("selected_wiki_topic_limit")
        if not len(selected) <= limit <= MAX_GRAPH_NODES:
            raise ValueError("selected_wiki_limit_too_small")
        projects = self.database.latest_saved_projects(selected)
        topic_nodes = {project.project_id: _topic_node(project) for project in projects}
        nodes = list(topic_nodes.values())
        edges: list[SelectedWikiEdge] = []
        # A cursor is a position in these exact saved versions, never a source
        # of permissions or filenames. Re-resolve the selection on every page.
        scope = [topic.node_id for topic in nodes]

        def page_id(topic: int, entry: int, edge: int) -> str:
            return f"{canonical_digest([scope, topic, entry, edge])}.{topic}.{entry}.{edge}"

        first = 0
        start = (0, 0)
        if after is not None:
            try:
                _, t, i, j = after.split(".")
                first, entry, edge = int(t), int(i), int(j)
            except ValueError as exc:
                raise ValueError("selected_wiki_page_changed") from exc
            if (not 0 <= first < len(projects) or min(entry, edge) < 0
                    or after != page_id(first, entry, edge)):
                raise ValueError("selected_wiki_page_changed")
            start = (entry, edge)
        next_page = None
        answer_slots = min(_MAX_OVERVIEW_ANSWERS, (limit - len(nodes)) // 3)
        answers = () if after else self.database.reviewed_answers_for_projects(selected, limit=answer_slots + 1)
        more_answers = len(answers) > answer_slots
        truncated = more_answers
        for message, _claims in answers[:answer_slots]:
            if (message.corpus_generation_id or "").startswith("project-scope:"):
                if not message.project_scope or not set(message.project_scope.projects).issubset(projects):
                    continue
            cited = _cited_projects(message)
            if not cited or not cited <= topic_nodes.keys():
                continue
            if len(edges) + len(cited) > MAX_GRAPH_EDGES:
                truncated = True
                break
            answer = _answer_node(message)
            nodes.append(answer)
            edges.extend(_edge(answer.node_id, topic_nodes[project_id].node_id, "cites_topic")
                         for project_id in selected if project_id in cited)

        node_share, extra_nodes = divmod(limit - len(nodes), len(projects))
        edge_share, extra_edges = divmod(MAX_GRAPH_EDGES - len(edges), len(projects))
        topics = []
        for offset, project in enumerate(projects):
            topic = topic_nodes[project.project_id]
            if offset < first or next_page is not None:
                topics.append(SelectedWikiTopic(project=project, node_id=topic.node_id, wiki_state="other_page"))
                continue
            state: Literal["ready", "empty", "unavailable", "other_page"]
            try:
                files = _SavedFiles(self.store, project, lambda: None)
                state, graph, resume = _saved_wiki_graph(
                    files, files.body, topic,
                    node_budget=limit - len(nodes) if browsing else node_share + (offset < extra_nodes),
                    edge_budget=MAX_GRAPH_EDGES - len(edges) if browsing else edge_share + (offset < extra_edges),
                    start=(start if offset == first else (0, 0)) if browsing else None,
                    source_positions=partial(self._semantic_positions, project, files=files) if semantic else None,
                )
            except (OSError, ValueError, KeyError, TypeError):
                state = "unavailable"
            else:
                nodes.extend(node for node in graph.nodes if node.node_id != topic.node_id)
                edges.extend(graph.edges)
                truncated |= graph.truncated
                if resume is not None:
                    next_page = page_id(offset, *resume)
                    if not graph.edges:
                        state = "other_page"
            topics.append(SelectedWikiTopic(project=project, node_id=topic.node_id, wiki_state=state))
        return SelectedWikiOverview(
            topics=tuple(topics), next_page=next_page, more_answers=more_answers,
            graph=SelectedWikiGraph(
                nodes=tuple(nodes), edges=tuple(edges), truncated=truncated,
            ),
        )

    def answer(self, message_id: str, *, semantic: bool = False) -> SelectedWikiAnswer:
        saved = self.database.get_reviewed_answer(message_id)
        if saved is None:
            raise KeyError(message_id)
        message, record = saved
        scope = message.project_scope
        if scope is None or (
            len(scope.projects) < 2 and not (message.corpus_generation_id or "").startswith("project-scope:")
        ):
            raise KeyError(message_id)
        outcome = cast(Literal["completed", "partial_answer"], message.job.chat_outcome)
        evidence_by_claim = {
            claim.claim_alias: (
                claim.evidence_ids if claim.displayed_evidence_ids is None else claim.displayed_evidence_ids
            )
            for claim in record.claims
        }
        displayed_ids = {evidence_id for ids in evidence_by_claim.values() for evidence_id in ids}
        sources = self._answer_sources(message, record, displayed_ids=displayed_ids)
        topic_nodes = {project: _topic_node(project) for project in dict.fromkeys(
            source.project for source in sources
        )}
        answer = _answer_node(message)
        nodes = [answer, *topic_nodes.values()]
        edges: list[SelectedWikiEdge] = []
        by_evidence_id = {source.evidence_id: source for source in sources}
        displayed_sources = tuple(source for source in sources if source.available)
        positions = {
            project: self._semantic_positions(project, tuple(
                source.source_leaf_id for source in displayed_sources if source.project == project
            ))
            for project in topic_nodes
        } if semantic else {}
        for source in displayed_sources:
            nodes.append(SelectedWikiNode(
                node_id=source.node_id, node_type="source_leaf", evidence_id=source.evidence_id,
                topic_node_id=topic_nodes[source.project].node_id,
                semantic_position=positions.get(source.project, {}).get(source.source_leaf_id),
                label=_graph_node_label(
                    source.document_name if source.page_index is None
                    else f"{source.document_name} · Page {source.page_index + 1}"
                ),
            ))
        for claim in record.claims:
            claim_node_id = _node_id("claim", message_id, claim.claim_alias)
            nodes.append(SelectedWikiNode(
                node_id=claim_node_id, node_type="claim", claim_alias=claim.claim_alias, label=_graph_node_label(claim.claim_text),
            ))
            edges.append(_edge(answer.node_id, claim_node_id, "contains_claim"))
            for evidence_id in evidence_by_claim[claim.claim_alias]:
                source = by_evidence_id[evidence_id]
                if source.available:
                    edges.append(_edge(claim_node_id, source.node_id, "supported_by"))
        return SelectedWikiAnswer(
            message_id=message_id, question=message.question, outcome=outcome,
            projects=scope.projects, project_searches=message.project_searches, claims=record.claims,
            sources=sources, graph=SelectedWikiGraph(nodes=tuple(nodes), edges=tuple(edges)),
        )

    def _answer_sources(
        self, message: ChatMessageView, record: ReviewedAnswerClaims,
        *, displayed_ids: set[str],
    ) -> tuple[SelectedWikiSource, ...]:
        snapshots: dict[SavedProjectVersion, _SavedPassages | None] = {}
        sources = []
        for citation in message.citations:
            if citation.evidence_id not in record.citation_digests:
                continue
            project = citation.saved_project
            assert project is not None  # The joined record validated its citations.
            excerpt = None
            if citation.evidence_id in displayed_ids:
                if project not in snapshots:
                    try:
                        snapshots[project] = _accessible_snapshot(self.store, project)
                    except (OSError, KeyError, ValueError):
                        snapshots[project] = None
                excerpt = _exact_excerpt(snapshots[project], citation)
            sources.append(SelectedWikiSource(
                node_id=_node_id("source", project.project_id, project.version_id, citation.evidence_id),
                evidence_id=citation.evidence_id, project=project, document_id=citation.document_id,
                document_name=citation.document_name, page_index=citation.page_index,
                source_leaf_id=citation.source_leaf_id, content_digest=citation.content_digest,
                available=excerpt is not None, excerpt=excerpt,
                passage_unavailable=citation.passage_unavailable,
            ))
        return tuple(sources)


def _exact_excerpt(snapshot: _SavedPassages | None, citation: CitationView) -> str | None:
    if snapshot is None or citation.passage_unavailable:
        return None
    document = snapshot.documents.get(citation.document_id)
    leaf = snapshot.leaves.get(citation.source_leaf_id)
    text = saved_source_text(citation, document, leaf)
    if text is None:
        return None
    if citation.excerpt_ranges:
        if citation.excerpt_ranges[-1][1] > len(text):
            return None
        excerpt = CITATION_EXCERPT_SEPARATOR.join(
            text[start:end] for start, end in citation.excerpt_ranges
        )
    else:
        excerpt = text[:4_000]
    return excerpt if excerpt == citation.excerpt else None
