"""Authenticated wiki graph, entry list, and drawer projection tests."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

import super_rag.ragi.selected_wiki as selected_wiki_module
import super_rag.ragi.wiki_reader as wiki_reader_module
from super_rag.library.contracts import QuestionSpec, StoredDocument
from super_rag.library.provider import (
    paragraph_evidence_leaves,
    paragraph_evidence_source_lineage,
)
from super_rag.library.store import DocumentLibraryStore
from super_rag.library.workflow import DocumentLibraryApplication
from super_rag.ragi.contracts import (
    CITATION_EXCERPT_SEPARATOR,
    PASSAGE_UNAVAILABLE,
    ChatMessageView,
    ChatProjectScope,
    CitationView,
    GraphPosition,
    JobRecord,
    SavedProjectVersion,
)
from super_rag.ragi.database import RagiDatabase
from super_rag.ragi.knowledge_body import KnowledgeBodyStore
from super_rag.ragi.reviewed_claims import (
    ReviewedAnswerClaims,
    ReviewedClaimBinding,
    saved_citation_digest,
)
from super_rag.ragi.selected_wiki import SelectedWikiReader, _exact_excerpt, _SavedPassages
from super_rag.ragi.wiki_reader import WikiCursorError, WikiReader, _question_node_label
from super_rag.retrieval.contracts import text_digest
from super_rag.retrieval.local_index import IndexedLeaf
from super_rag.wiki.contracts import WikiRevision
from tests.unit.test_super_rag_document_library import SOURCE, _Clock, _FixtureReconstructor


def _reader(tmp_path: Path, *, entries: int = 1) -> tuple[DocumentLibraryStore, WikiReader]:
    store = DocumentLibraryStore(tmp_path / "library")
    application = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(),
        now=_Clock(),
    )
    application.initialize()
    shutil.copyfile(SOURCE, store.inbox / "source.pdf")
    application.process_inbox(run_id="wiki-reader:source")
    questions = [
        ("What is the synthetic source entry?", "Synthetic source entry"),
        (
            "What does this page contain for reconstruction testing?",
            "Reconstruction test content",
        ),
    ]
    questions.extend(
        (
            f"What is the synthetic source entry for authenticated graph fixture {index}?",
            f"Authenticated graph entry {index}",
        )
        for index in range(2, entries)
    )
    for index, (question, title) in enumerate(questions[:entries]):
        application.run_question(
            QuestionSpec(
                question_id=f"question:wiki-reader:{index}",
                question=question,
                wiki_title=title,
            ),
            session_id=f"session:wiki-reader:{index}",
            run_id=f"wiki-reader:question:{index}",
        )
    return store, WikiReader(store.root)


@pytest.fixture
def saved_passage_citations() -> tuple[_SavedPassages, CitationView, CitationView]:
    first = "The café reported a ten percent increase."
    second = "Demand later returned to the earlier level."
    source_text = "A long introduction. " * 220 + first + " Background details. " + second
    document = StoredDocument(
        raw_digest=text_digest("paper"), document_id="document:paper", document_version="one",
        original_name="paper.pdf", artifact_directory="papers/paper", reconstruction_id="reconstruction:paper",
        ingested_at="2026-11-27T12:00:00Z",
    )
    leaf = IndexedLeaf(
        leaf_id="leaf:paper", generation_id="generation:one", document_id=document.document_id,
        text=source_text, content_digest=text_digest(source_text), page_index=2,
        element_ids=("element:paper",), source_order=0, modality="text",
    )
    snapshot = _SavedPassages({document.document_id: document}, {leaf.leaf_id: leaf})
    prefix = CitationView(
        evidence_id="evidence:paper", document_id=document.document_id,
        document_name=document.original_name, page_index=leaf.page_index,
        source_leaf_id=leaf.leaf_id, content_digest=leaf.content_digest, excerpt=source_text[:4_000],
    )
    spans = tuple((source_text.index(part), source_text.index(part) + len(part)) for part in (first, second))
    excerpt = CITATION_EXCERPT_SEPARATOR.join((first, second))
    ranged = CitationView.model_validate({**prefix.model_dump(), "excerpt": excerpt, "excerpt_ranges": spans})
    return snapshot, prefix, ranged


def test_selected_wiki_requires_exact_saved_ranges_and_source_identity(saved_passage_citations) -> None:
    snapshot, prefix, ranged = saved_passage_citations
    leaf = snapshot.leaves[prefix.source_leaf_id]
    excerpt = ranged.excerpt
    start, end = ranged.excerpt_ranges[-1]
    assert _exact_excerpt(snapshot, prefix) == prefix.excerpt
    assert _exact_excerpt(snapshot, prefix.model_copy(update={"excerpt": excerpt})) is None
    assert _exact_excerpt(snapshot, ranged) == excerpt

    invalid_variants = (
        {"excerpt": "x" + excerpt[1:]},
        {"excerpt_ranges": (*ranged.excerpt_ranges[:1], (len(leaf.text), len(leaf.text) + end - start))},
        {"content_digest": text_digest("other text")},
        {"document_id": "document:other"},
        {"document_name": "other.pdf"},
        {"page_index": 3},
        {"source_leaf_id": "leaf:other"},
    )
    for edits in invalid_variants:
        assert _exact_excerpt(snapshot, CitationView.model_validate({**ranged.model_dump(), **edits})) is None
    assert _exact_excerpt(None, ranged) is None
    unavailable = CitationView.model_validate({
        **prefix.model_dump(), "excerpt": PASSAGE_UNAVAILABLE, "passage_unavailable": True,
    })
    assert _exact_excerpt(snapshot, unavailable) is None


def test_selected_wiki_restricts_a_shared_source_to_its_supported_claims(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, saved_passage_citations,
) -> None:
    snapshot, prefix, ranged = saved_passage_citations
    projects = tuple(SavedProjectVersion(
        project_id=f"knowledge-body:{key * 32}", title=f"Topic {key}",
        version_id=f"knowledge-body-version:{key * 32}", manifest_digest=text_digest(key),
    ) for key in ("a", "b"))
    source = ranged.model_copy(update={"saved_project": projects[0]})
    metadata_only = source.model_copy(update={"evidence_id": "evidence:second", "saved_project": projects[1]})
    citations = (source, metadata_only)
    job = JobRecord(
        job_id="job:one", kind="chat", state="completed", attempt_count=1,
        message_id="message:one", result_id="request:one", chat_outcome="completed",
        created_at="2026-11-27T12:00:00Z", updated_at="2026-11-27T12:00:00Z",
    )
    message = ChatMessageView(
        message_id=job.message_id, session_id="session:one", question="What changed?", job=job,
        created_at=job.created_at, request_id=job.result_id, answer_text="Two reviewed claims.",
        project_scope=ChatProjectScope(projects=projects, explicit_selection=True), citations=citations,
        evidence_ids=tuple(citation.evidence_id for citation in citations),
    )
    record = ReviewedAnswerClaims(
        request_id=job.result_id, answer_digest=text_digest(message.answer_text),
        claims=(
            ReviewedClaimBinding(claim_alias="C1", claim_text="Demand increased.",
                evidence_ids=(source.evidence_id,), displayed_evidence_ids=(source.evidence_id,)),
            ReviewedClaimBinding(claim_alias="C2", claim_text="Measured costs increased.",
                evidence_ids=message.evidence_ids, displayed_evidence_ids=()),
        ),
        citation_digests={citation.evidence_id: saved_citation_digest(citation) for citation in citations},
    )
    record.validate_message_binding(message)
    assert ReviewedAnswerClaims.model_validate_json(record.model_dump_json()) == record
    monkeypatch.setattr(selected_wiki_module, "_accessible_snapshot", lambda *_args: snapshot)
    database = RagiDatabase(tmp_path)
    monkeypatch.setattr(database, "get_reviewed_answer", lambda _id: (message, record))
    result = SelectedWikiReader(database, KnowledgeBodyStore(tmp_path)).answer(message.message_id)

    sources = {item.evidence_id: item for item in result.sources}
    assert sources[source.evidence_id].excerpt == source.excerpt
    assert not sources[metadata_only.evidence_id].available
    assert sources[metadata_only.evidence_id].excerpt is None
    assert tuple(node.evidence_id for node in result.graph.nodes if node.node_type == "source_leaf") == (source.evidence_id,)
    claims = {node.claim_alias: node.node_id for node in result.graph.nodes if node.node_type == "claim"}
    assert [(edge.source_id, edge.target_id) for edge in result.graph.edges if edge.edge_type == "supported_by"] == [
        (claims["C1"], sources[source.evidence_id].node_id),
    ]

    old_source = prefix.model_copy(update={"saved_project": projects[0]})
    old_message = message.model_copy(update={"citations": (old_source, metadata_only)})
    old_record = record.model_copy(update={"citation_digests": {
        old_source.evidence_id: saved_citation_digest(old_source),
        metadata_only.evidence_id: saved_citation_digest(metadata_only),
    }})
    with pytest.raises(ValueError, match="requires source-anchored citation ranges"):
        old_record.validate_message_binding(old_message)

    implicit_record = record.model_copy(update={
        "claims": (record.claims[0], record.claims[1].model_copy(update={"displayed_evidence_ids": None})),
    })
    with pytest.raises(ValueError, match="require explicit claim-level displayed evidence"):
        implicit_record.validate_message_binding(message)


def test_graph_projects_only_authenticated_nodes_edges_and_ownership(tmp_path: Path) -> None:
    _store, reader = _reader(tmp_path)

    graph = reader.graph()

    node_ids = {node.node_id for node in graph.nodes}
    assert graph.generation_id.startswith("wiki-generation:")
    assert {node.node_type for node in graph.nodes} == {
        "entry",
        "revision",
        "claim",
        "source_leaf",
    }
    assert all(edge.source_id in node_ids and edge.target_id in node_ids for edge in graph.edges)
    assert {edge.edge_type for edge in graph.edges} == {
        "active_revision",
        "contains_claim",
        "supported_by",
    }
    assert all(node.label and node.entry_ids for node in graph.nodes)
    revision_node = next(node for node in graph.nodes if node.node_type == "revision")
    assert revision_node.label == "Synthetic source entry"
    assert not revision_node.label.startswith("Revision")


@pytest.mark.parametrize("claim_length", [500, 600])
def test_graph_bounds_claim_labels_but_keeps_full_entry_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, claim_length: int,
) -> None:
    _store, reader = _reader(tmp_path)
    load_revision = reader.store.load_revision
    claim_text = ("A claim with detailed supporting context. " * 20)[:claim_length]

    def load_revision_with_long_claim(revision_id: str) -> WikiRevision:
        revision = load_revision(revision_id)
        content = revision.model_dump()
        content["claim_bindings"][0]["claim_text"] = claim_text
        return WikiRevision.model_validate(content)

    monkeypatch.setattr(reader.store, "load_revision", load_revision_with_long_claim)
    graph = reader.graph()
    entry_node = next(node for node in graph.nodes if node.node_type == "entry")
    entry = reader.entry(entry_node.node_id)
    claim = entry.claims[0]
    graph_claim = next(node for node in graph.nodes if node.node_id == claim.claim_id)

    assert claim.claim_text == claim_text
    assert graph_claim.entry_ids == (entry.entry_id,)
    assert any(edge.target_id == graph_claim.node_id for edge in graph.edges)
    expected_label = claim_text if claim_length == 500 else claim_text[:499].rstrip() + "…"
    assert graph_claim.label == expected_label


def test_graph_loads_semantic_positions_only_when_requested_and_caches_them(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _store, reader = _reader(tmp_path)
    requests: list[dict[str, tuple[str, ...]]] = []

    def project_sources(
        _library_root: Path,
        *,
        source_leaf_ids_by_generation: dict[str, tuple[str, ...]],
    ) -> dict[str, GraphPosition]:
        requests.append(source_leaf_ids_by_generation)
        return {
            source_leaf_id: GraphPosition(x=0.25, y=-0.5)
            for source_leaf_ids in source_leaf_ids_by_generation.values()
            for source_leaf_id in source_leaf_ids
        }

    monkeypatch.setattr(
        wiki_reader_module,
        "semantic_source_positions",
        project_sources,
    )

    ordinary = reader.graph()
    semantic = reader.graph(include_semantic_positions=True)
    cached = reader.graph(include_semantic_positions=True)
    restarted_reader = WikiReader(reader.library.root)
    restarted = restarted_reader.graph(include_semantic_positions=True)

    assert requests and len(requests) == 1
    assert all(node.semantic_position is None for node in ordinary.nodes)
    assert any(
        node.semantic_position == GraphPosition(x=0.25, y=-0.5)
        for node in semantic.nodes
        if node.node_type == "source_leaf"
    )
    assert semantic == cached
    assert semantic == restarted
    assert tuple(
        (
            reader.library.scratch
            / "wiki-presentation-cache"
            / "semantic-layout"
        ).glob("*.json")
    )


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Revision - What does this paper mean?", "What does this paper mean?"),
        ("Revision · What does this paper mean?", "What does this paper mean?"),
        ("revision: What does this paper mean?", "What does this paper mean?"),
        ("Revision — What does this paper mean?", "What does this paper mean?"),
        ("Revision planning in coastal policy", "Revision planning in coastal policy"),
        ("Revision -", "Revision -"),
    ],
)
def test_question_node_label_removes_only_a_delimited_revision_prefix(
    title: str,
    expected: str,
) -> None:
    assert _question_node_label(title) == expected


def test_entry_detail_resolves_claims_citations_and_current_sources(tmp_path: Path) -> None:
    _store, reader = _reader(tmp_path)
    summary = reader.entries().items[0]

    entry = reader.entry(summary.entry_id)

    assert entry.title == "Synthetic source entry"
    assert entry.answer_text
    assert entry.answer_presentation is not None
    assert entry.answer_presentation.units
    assert entry.answer_presentation.references
    assert entry.answer_presentation.plain_text.endswith(
        "\n".join(
            f"[{reference.reference_number}] {reference.display_text}"
            for reference in entry.answer_presentation.references
        )
    )
    assert entry.claims and entry.citations
    assert entry.source_revalidation == "current"
    assert summary.source_revalidation == entry.source_revalidation
    assert all(citation.current for citation in entry.citations)
    assert all(citation.document_name == "source.pdf" for citation in entry.citations)
    assert all(citation.page_index is not None for citation in entry.citations)
    assert all(citation.excerpt for citation in entry.citations)
    assert set(entry.claim_ids) == {claim.claim_id for claim in entry.claims}


def test_current_generation_wiki_list_does_not_reconstruct_the_corpus(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _store, reader = _reader(tmp_path)
    monkeypatch.setattr(
        reader.library,
        "active_snapshot",
        lambda: pytest.fail(
            "current-generation Wiki freshness should not materialise the corpus"
        ),
    )
    monkeypatch.setattr(
        reader.library,
        "active_citation_projection",
        lambda: pytest.fail(
            "current-generation Wiki freshness should not load the citation projection"
        ),
    )

    page = reader.entries()

    assert page.items
    assert all(item.source_revalidation == "current" for item in page.items)


def test_current_generation_wiki_detail_streams_only_requested_citations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _store, reader = _reader(tmp_path)
    summary = reader.entries().items[0]
    monkeypatch.setattr(
        reader.library,
        "load_citation_projection",
        lambda _generation_id: pytest.fail(
            "current-generation Wiki detail should not materialise the full projection"
        ),
    )

    entry = reader.entry(summary.entry_id)

    assert entry.citations
    assert all(citation.document_name for citation in entry.citations)
    assert all(citation.excerpt for citation in entry.citations)


def test_current_source_map_includes_authenticated_paragraph_evidence(tmp_path: Path) -> None:
    store, reader = _reader(tmp_path)
    snapshot = store.active_snapshot()
    assert snapshot is not None
    paragraph_leaves = paragraph_evidence_leaves(
        snapshot.leaves,
        store.load_paragraph_bundles(snapshot),
    )
    paragraph_lineage = paragraph_evidence_source_lineage(
        snapshot.leaves,
        store.load_paragraph_bundles(snapshot),
    )

    current_digests = reader._current_source_digests()

    assert current_digests is not None
    assert paragraph_leaves
    assert set(paragraph_lineage) == {leaf.leaf_id for leaf in paragraph_leaves}
    assert all(
        source_ids and all(source_id.startswith("leaf:") for source_id in source_ids)
        for source_ids in paragraph_lineage.values()
    )
    assert all(
        current_digests[f"source-leaf:{leaf.leaf_id.removeprefix('leaf:')}"]
        == leaf.content_digest
        for leaf in paragraph_leaves
    )


def test_graph_bounds_and_search_match_accessible_entry_list(tmp_path: Path) -> None:
    _store, reader = _reader(tmp_path, entries=2)

    bounded = reader.graph(limit=2)
    searched_graph = reader.graph(query="Reconstruction")
    searched_list = reader.entries(query="Reconstruction")
    first_page = reader.entries(limit=1)
    second_page = reader.entries(limit=1, cursor=first_page.next_cursor)

    assert bounded.truncated is True and len(bounded.nodes) == 2
    graph_entries = {
        node.node_id for node in searched_graph.nodes if node.node_type == "entry"
    }
    assert graph_entries == {item.entry_id for item in searched_list.items}
    assert first_page.next_cursor is not None and second_page.next_cursor is None
    with pytest.raises(WikiCursorError):
        reader.entries(limit=1, cursor=first_page.next_cursor, query="different")


def test_dense_authenticated_graph_is_bounded_at_two_hundred_nodes(
    tmp_path: Path,
) -> None:
    _store, reader = _reader(tmp_path, entries=110)

    graph = reader.graph(limit=200)
    entry_nodes = tuple(node for node in graph.nodes if node.node_type == "entry")
    node_ids = {node.node_id for node in graph.nodes}

    assert len(entry_nodes) >= 9
    assert len(graph.nodes) <= 200
    assert graph.truncated is True
    assert all(
        edge.source_id in node_ids and edge.target_id in node_ids
        for edge in graph.edges
    )


def test_tampered_graph_artifact_is_rejected_before_projection(tmp_path: Path) -> None:
    store, reader = _reader(tmp_path)
    graph_path = next((store.wiki_root / "generations").glob("*/graph.json"))
    graph_path.write_text('{"nodes":[],"edges":[]}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="digest mismatch"):
        reader.graph()
