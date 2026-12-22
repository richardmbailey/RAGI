"""A selected passage must be reviewable in Chat on its original page."""

import re

import pytest

from tests.integration.test_super_rag_direct_scientific_answers import (
    ENTRY,
    challenge,
    no_memory,
    paragraph,
    run,
    stages,
    verdict,
)
from tests.integration.test_super_rag_direct_scientific_answers import chat as chat
from tests.integration.test_super_rag_direct_scientific_answers import direct as direct
from tests.integration.test_super_rag_direct_scientific_answers import playback as playback
from tests.integration.test_super_rag_direct_scientific_answers import tmp_path as tmp_path
from tests.integration.test_super_rag_evidence_context import printed_lines as printed_lines


def configure_reading(monkeypatch, modes, scope="focused"):
    """Give the real search a larger reading allowance, as a multi-source plan does."""
    from super_rag.ragi.saved_project_search import (
        SavedProjectSearch,
        _scoped_document_id,
        _scoped_leaf_key,
    )
    from super_rag.retrieval.answer_detail import AdaptiveContextMode
    from super_rag.retrieval.contracts.requirements import DocumentRetrievalScope

    saved = SavedProjectSearch.configure_plan
    inventories = []

    def configure(self, plan, progress):
        expected = {
            _scoped_document_id(index.project, doc_id): [
                "leaf:" + _scoped_leaf_key(index.project, leaf.leaf_id)
                for leaf in index.snapshot.leaves
                if leaf.document_id == doc_id
            ]
            for index in self._indexes.values()
            for doc_id in index.documents
        }
        planned = plan.model_copy(
            update={
                "adaptive_context_modes": tuple(AdaptiveContextMode(m) for m in modes),
                "retrieval_scope": DocumentRetrievalScope(scope),
                "adaptive_context_document_ids": tuple(expected),
            }
        )
        saved(self, planned, progress)
        if scope == "document_complete":
            inventories.append((expected, self._complete_scope_inventory()))

    monkeypatch.setattr(SavedProjectSearch, "configure_plan", configure)
    return inventories


@pytest.mark.parametrize("working", [True, False])
@pytest.mark.parametrize(
    "modes",
    [
        None,
        ["multi_scope", "focused_passages"],
        ["multi_scope", "section_complete", "focused_passages"],
    ],
)
def test_existing_mapped_paragraph_reaches_writer_reader_and_the_current_citation(
    printed_lines, chat, playback, direct, working, monkeypatch, modes
):
    if modes:
        configure_reading(monkeypatch, modes)
    challenge(chat, direct, "paragraphs")
    _, start, end, _ = printed_lines
    sent = []

    def answer(kind, prompt):
        if kind.endswith("write.v1"):
            rows = dict(
                re.findall(r'^(E\d+) "\[.*?\]"\n([\s\S]*?)\n(?=\nE\d+ "\[|\Z)', prompt, re.M)
            )
            sent.extend(rows.items())
            refs = [alias for alias, text in sent if start in text and end in text]
            return dict(paragraphs=[paragraph(ENTRY + ".", refs or ["E1"])])
        return verdict()

    direct["respond"] = answer
    item = run(chat, working=working)
    selected = [text for alias, text in sent if start in text and end in text]
    assert len(selected) == 1, (sent, stages(direct), item["job"])
    assert stages(direct) == ["write", "review"]
    assert selected[0] in direct["calls"][1][1]
    assert "both sides" in direct["calls"][0][1]
    assert "step1" in direct["calls"][1][1]
    assert "both sides" in direct["calls"][1][1]
    assert item["answer_text"].startswith(ENTRY)
    assert [card["reviewed_context"] for card in item["citations"] if card["current"]] == selected
    assert item["citations"][0]["source_leaf_id"].startswith("leaf:paragraph-evidence:")
    assert any(name == "direct_paragraphs" and row["bytes"] > 0 for name, row in direct["events"])
    no_memory(chat, item)


def test_whole_document_reading_keeps_the_original_inventory(
    printed_lines, chat, direct, monkeypatch
):
    inventories = configure_reading(
        monkeypatch, ["focused_passages", "document_complete"], "document_complete"
    )
    challenge(chat, direct, "paragraphs", dict(paragraphs=[paragraph()]), verdict())
    item = run(chat)
    assert any(
        name == "direct_paragraphs" and row.get("skipped") == "complete scope"
        for name, row in direct["events"]
    )
    assert inventories
    for expected, actual in inventories:
        assert expected and all(expected.values())
        assert actual == {"complete_document_scope_by_document": expected}
    assert item["citations"] and any(c["current"] for c in item["citations"]), item["job"]
    assert all(
        not c["source_leaf_id"].startswith("leaf:paragraph-evidence:") for c in item["citations"]
    )
