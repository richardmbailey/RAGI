"""A formula can finish the statement in the printed source without changing its type."""

import json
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


@pytest.fixture
def calculation(tmp_path, monkeypatch):
    from tests.unit import test_super_rag_document_library as fixtures

    original = fixtures.GOLDEN
    doc = json.loads((original / "document-ir.json").read_text())
    lines = [
        "Measurement protocol.",
        "Synthetic source entry. The reported estimate is",
        "7.6 ± 1.3",
        "at noon only.",
    ]
    for e, t in zip(doc["elements"][1:], lines, strict=True):
        e.update(element_type="formula" if t == lines[2] else "paragraph", text=t)
    root = tmp_path / "calculation"
    root.mkdir()
    (root / "reconstruction.json").write_bytes((original / "reconstruction.json").read_bytes())
    (root / "document-ir.json").write_text(json.dumps(doc))
    monkeypatch.setattr(fixtures, "GOLDEN", root)
    return lines


@pytest.mark.parametrize("mode, anchor", [("displays", n) for n in (1, 2, 3)] + [("paragraphs", 1)])
@pytest.mark.parametrize("working", [True, False])
def test_one_original_hit_can_carry_the_intervening_result_and_qualification(
    calculation, chat, direct, monkeypatch, working, anchor, mode
):
    from super_rag.ragi.saved_project_search import SavedProjectSearch, _Passage

    def hits(self, project, *args, **kwargs):
        index = self._indexes[project.project_id]
        leaf = next(x for x in index.leaves.values() if x.text == calculation[anchor])
        return (_Passage(project, index.documents[leaf.document_id], leaf),)

    monkeypatch.setattr(SavedProjectSearch, "_search", hits)
    if anchor == 3:
        from super_rag.ragi import direct_paragraphs

        monkeypatch.setattr(direct_paragraphs, "catalogue", lambda snapshot, bundles: {})
    challenge(chat, direct, mode)

    def respond(kind, prompt):
        if kind.endswith("write.v1"):
            ids = re.findall(r'^(E\d+) "\[.*?\]"$', prompt, re.M)
            return dict(paragraphs=[paragraph(ENTRY, ids)])
        return verdict()

    direct["respond"] = respond
    item = run(chat, working=working)
    assert stages(direct) == ["write", "review"], (item["job"], [x[0] for x in direct["events"]])
    if mode == "paragraphs":
        assert all(
            calculation[1] in body and calculation[2] not in body for _, body in direct["calls"]
        )
        events = [x for tag, x in direct["events"] if tag == "direct_paragraphs"]
        assert events and all("displays" not in event and "limit" not in event for event in events)
        assert len([c for c in item["citations"] if c["current"]]) == 1
        no_memory(chat, item)
        return
    for _, body in direct["calls"]:
        assert all(text in body for text in calculation[1:]), body[-864:]
        assert body.index(calculation[1]) < body.index(calculation[2]) < body.index(calculation[3])
    groups = [
        g
        for tag, x in direct["events"]
        if tag == "direct_paragraphs"
        for g in x.get("displays", [])
    ]
    assert len(groups) == 1 and len(groups[0]) == 3
    assert item["answer_text"].startswith(ENTRY)
    assert len([c for c in item["citations"] if c["current"]]) == 3
    no_memory(chat, item)
