"""A unit glyph cannot decide a semantic issue or require an invented edit."""

import json
import re

import pytest

from tests.integration.test_super_rag_direct_scientific_answers import (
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
def field_log(tmp_path, monkeypatch):
    from tests.unit import test_super_rag_document_library as fixtures

    original = fixtures.GOLDEN
    doc = json.loads((original / "document-ir.json").read_text())
    lines = [
        "Measurement protocol.",
        "Synthetic source entry. The rock warmed by 13.2 ° C and the sand by 7.2 ° C.",
        "Both estimates concern a single transect.",
        "No other site was visited.",
    ]
    for e, t in zip(doc["elements"][1:], lines, strict=True):
        e.update(element_type="paragraph", text=t)
    root = tmp_path / "transect"
    root.mkdir()
    (root / "reconstruction.json").write_bytes((original / "reconstruction.json").read_bytes())
    (root / "document-ir.json").write_text(json.dumps(doc))
    monkeypatch.setattr(fixtures, "GOLDEN", root)
    return lines


@pytest.mark.parametrize("working", [True, False])
@pytest.mark.parametrize("mode", ["paragraphs", "displays", "explain", "reconstruct"])
@pytest.mark.parametrize("valid", [True, False])
def test_actual_editor_preserves_scientific_content_after_an_unrelated_qualification(
    field_log, chat, direct, working, mode, valid
):
    challenge(chat, direct, mode)
    text = "The difference in heating was 13.2 °C \u2212 7.2 °C = 6 °C."
    if not valid:
        text = text.replace("7.2 °C", "7.2 °F")
    prior = "This applies at every site."
    changed = "The observations cover only the measured transect."
    first = verdict("supported", "qualification", decision="correct")
    last = verdict("supported", "supported", resolution="resolved", decision="partial")
    refs = []

    def answer(kind, prompt):
        if kind.endswith("write.v1"):
            rows = dict(
                re.findall(r'^(E\d+) "\[.*?\]"\n([\s\S]*?)\n(?=\nE\d+ "\[|\Z)', prompt, re.M)
            )
            refs.extend(rows)
            for review in (first, last):
                origin = next(alias for alias, s in rows.items() if field_log[1] in s)
                review["paragraphs"][0]["calculations"] = [
                    dict(
                        inputs=[dict(source=origin, value=v, unit="°C") for v in ("13.2", "7.2")],
                        expression="x1 - x2",
                        result="6",
                        unit="°C",
                        places=None,
                    )
                ]
            return dict(paragraphs=[paragraph(text, refs), paragraph(prior, refs)])
        if kind.endswith("edit.v1"):
            return dict(
                changes=[dict(paragraph=2, replacement=paragraph(changed, refs))], append=[]
            )
        return first if not any(k.endswith("edit.v1") for k, _ in direct["calls"]) else last

    direct["respond"] = answer
    item = run(chat, working=working)
    if valid and mode in {"explain", "reconstruct"}:
        assert stages(direct) == ["write", "review", "edit", "review"], (
            item["job"],
            [e for k, e in direct["events"] if k == "direct_revision"],
        )
        assert [s["text"] for s in item["answer_presentation"]["units"]] == [text, changed]
        assert text in direct["calls"][-1][1] and changed in direct["calls"][-1][1]
    else:
        assert stages(direct) == ["write", "review", "edit"]
        assert not item.get("answer_text") and not item.get("answer_presentation")
    no_memory(chat, item)
