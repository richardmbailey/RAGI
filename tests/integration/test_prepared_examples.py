"""Open the shipped data using the native readers without an account or a model."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import pytest

from scripts.check_release import ROOT, example_topics
from scripts.install_examples import RECEIPT, install
from super_rag.ingestion.observation_files import GROUP, read_group
from super_rag.library.application_profiles import (
    RAGI_V042_APPLICATION_PROFILE_ID,
    application_runtime_profile_by_id,
)
from super_rag.library.provider import library_retrieval_profile_by_id
from super_rag.library.store import DocumentLibraryStore
from super_rag.ragi.database import RagiDatabase
from super_rag.ragi.knowledge_body import KnowledgeBodyStore
from super_rag.ragi.saved_project_search import saved_hybrid_readiness
from super_rag.ragi.selected_wiki import SelectedWikiReader, _node_id
from super_rag.wiki.store import WikiStore

# Fingerprints of the original indexed text, made before the figure edits.
# These include page boundaries and passage order, independently of the PDF
# and archive checksums. Review the source pages before changing a value.
EDITION_TEXT_SHA256 = {
    "a025": "14120e06223a3fe8c1769f19b0bded59ab88f2dd47dcda463f0a3476e6de3a54",
    "a144": "aeeb6351829f3f12049b75bfa177dbb83451c8ec32d9aaf7a72f1c3af826092c",
    "a212": "4347641376b577f1f1f1499c382ba79cd769194fd3304b471c0a39b18bba9cd3",
    "a238": "3e22735d3e8478bd93512e4cccd0c80a9a76a0ba9f13256aea7da5f6cf76efa1",
    "b052": "da34bea29c003771039fce491eb69d32b7690ecede8696bbb03c2e504a08e94c",
}


def test_adapted_publications_identify_changes() -> None:
    with (ROOT / "publications/credits.csv").open(encoding="utf-8", newline="") as stream:
        catalogue = {row["ID"]: row for row in csv.DictReader(stream)}
    for code in EDITION_TEXT_SHA256:
        row = catalogue[code]
        assert row["PDF"] and row["Licence"] == "https://creativecommons.org/licenses/by/4.0/"
        assert "Figure" in row["Edition notes"] or "advertisement" in row["Edition notes"], code


def check_page_bodies(name: str, pages: dict[int, list[str]]) -> None:
    # Ignore changing page numbers, line breaks and punctuation. Short headings,
    # blank pages and isolated figure labels do not count as substantial text.
    seen: dict[str, int] = {}
    for page, lines in pages.items():
        text = " ".join(lines)
        body = "".join(c for c in text.casefold() if c.isalpha())
        if len(body) >= 220:
            assert body not in seen, f"{name} repeats pages {seen[body] + 1} and {page + 1}"
            seen[body] = page
        assert "file:///tmp/" not in text, (name, page + 1)

    content = " ".join(" ".join(lines) for lines in pages.values())
    if name.startswith("b013-"):
        assert "63\u201382% per unit of electricity generated" in content
        assert "BS 8905:2011" in content
        assert "Recommended articles" not in content
        assert "Mendeley Readers" not in content
        assert "Recovery of excreted n-butanol" not in content
    if name.startswith("a161-"):
        assert "people-centred energy policies for the transition" in content
        assert "Subscribe to newsletters" not in content
        assert "Listen to our podcast" not in content


def test_repeated_article_with_different_page_labels_is_rejected() -> None:
    paragraph = "Measurements taken before and after the intervention. " * 8
    check_page_bodies("paper", {0: ["Figure 1"], 1: ["Figure 2"]})
    with pytest.raises(AssertionError, match="repeats pages 1 and 2"):
        check_page_bodies("paper", {
            0: ["Original article page 1", paragraph, "1/15"],
            1: ["Original article page 2", paragraph, "2/15"],
        })


def test_every_example_opens_and_relaunch_keeps_changes(tmp_path: Path) -> None:
    root = tmp_path.resolve() / "new example library"
    roster = {item["title"]: item for item in example_topics(ROOT)}
    assert install(ROOT, root)["topic_count"] == len(roster)
    receipt = (root / RECEIPT).read_bytes()
    store = KnowledgeBodyStore(root)
    database = RagiDatabase(root)
    assert not database.list_sessions().items
    manifests = [record for _, record in store.discover_package_manifests()]
    projects = database.latest_saved_projects(tuple(record.body_id for record in manifests))
    assert len(projects) == len(manifests) == len(roster)
    assert sum(m.document_count for m in manifests) == 91
    # Count the entries in the installed versions, independently of PDF eligibility.
    assert sum(m.wiki_entry_count for m in manifests) == 88
    assert {project.title for project in projects} == set(roster)
    profile = application_runtime_profile_by_id(RAGI_V042_APPLICATION_PROFILE_ID)
    retrieval = library_retrieval_profile_by_id(profile.retrieval_profile_id)
    observations = 0
    checked_editions = set()
    # Compare the actual combined view with each independently stored graph.
    # A fair per-Topic preview used to omit nodes even when the full set fitted.
    view = SelectedWikiReader(database, store).overview(tuple(p.project_id for p in projects))
    assert not view.graph.truncated and not view.next_page
    parents = {topic.project.project_id: topic.node_id for topic in view.topics}
    assert len(parents) == len(projects)
    expected_nodes = {parent: "topic" for parent in parents.values()}
    expected_edges = set()
    for project in projects:
        package, record = store.verify_saved_package(project.project_id, project.version_id)
        assert project.corpus_generation_id and record.wiki_entry_count
        body = DocumentLibraryStore(package / "body")
        parent = parents[project.project_id]
        saved = WikiStore(body.wiki_root).load_graph(record.wiki_generation_id)
        scoped = {node["id"]: _node_id("wiki", parent, node["id"]) for node in saved["nodes"]}
        for node in saved["nodes"]:
            expected_nodes[scoped[node["id"]]] = node["type"]
            if node["type"] == "entry":
                expected_edges.add((parent, scoped[node["id"]], "contains_entry"))
        expected_edges.update(
            (scoped[edge["source"]], scoped[edge["target"]], edge["type"]) for edge in saved["edges"]
        )
        item = roster[project.title]
        assert record.document_count == len(item["papers"])
        # Check the original words available to search and citation, independently
        # of the file hashes. An intact archive can still contain a bad conversion.
        snapshot = body.load_snapshot(project.corpus_generation_id)
        pages: dict[str, dict[int, list[str]]] = defaultdict(lambda: defaultdict(list))
        for leaf in sorted(snapshot.leaves, key=lambda item: item.source_order):
            pages[leaf.document_id][leaf.page_index].append(leaf.text)
        assert len(pages) == record.document_count
        for doc in snapshot.documents:
            assert pages[doc.document_id]
            text_by_page = pages[doc.document_id]
            check_page_bodies(doc.original_name, text_by_page)
            code = doc.original_name.split("-", 1)[0]
            if code in EDITION_TEXT_SHA256:
                page_bytes = json.dumps(
                    sorted(text_by_page.items()), ensure_ascii=False, separators=(",", ":")
                ).encode("utf-8")
                assert hashlib.sha256(page_bytes).hexdigest() == EDITION_TEXT_SHA256[code], code
                checked_editions.add(code)
        groups = [
            package / "body" / f.relative_path
            for f in record.files if Path(f.relative_path).name == GROUP
        ]
        assert len(groups) == record.document_count
        for path in groups:
            rows = read_group(path.parent)
            assert rows
            observations += len(rows)
        assert record.digest == item["manifest_digest"] == project.manifest_digest
        assert (project.project_id, project.version_id) == (item["project_id"], item["version_id"])
        assert saved_hybrid_readiness(store, project, retrieval) == {
            "keyword": "ready", "semantic": "ready", "internal_references": "ready",
        }
    assert {node.node_id: node.node_type for node in view.graph.nodes} == expected_nodes
    assert {(edge.source_id, edge.target_id, edge.edge_type) for edge in view.graph.edges} == expected_edges
    assert checked_editions == set(EDITION_TEXT_SHA256)
    # Three omitted images had figure records without text.
    assert observations == 179_891
    changes = root / "state/wiki-settings.json"
    changes.write_text('{"automatic_updates":false}')
    assert install(ROOT, root)["state"] == "already_installed"
    assert (root / RECEIPT).read_bytes() == receipt
    assert changes.read_text() == '{"automatic_updates":false}'
