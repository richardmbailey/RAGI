"""Unrelated attribution and locator cases at the citation display boundary."""
import json
import subprocess
from pathlib import Path

import pytest
from pydantic import ValidationError

from super_rag.ragi.citation_excerpts import render_citation
from super_rag.ragi.contracts import CitationView
from super_rag.retrieval.citation_windows import citation_windows
from super_rag.retrieval.contracts import text_digest


def _citation(text):
    return CitationView(evidence_id="e:lab", document_id="doc:lab", document_name="Materials laboratory",
                        source_leaf_id="leaf:lab", content_digest=text_digest(text), excerpt=text[:4000])


def test_reviewed_context_preserves_distant_speaker_without_changing_preview():
    quote = "The ceramic shell remained intact."
    source = 'Mira Chen, the lead engineer, gave the following account.\n\n' + (
        "We recorded the furnace settings. " * 200) + quote + "\n\nOmar reported a different trial."
    ranges = citation_windows(source, (quote,))
    preview = render_citation(_citation(source), source, ranges)
    assert "Mira Chen" not in preview.excerpt  # reproduces the original clipping defect
    repaired = render_citation(_citation(source), source, ranges, reviewed_range=(0, len(source)))
    assert repaired.excerpt == preview.excerpt
    assert repaired.reviewed_context == source
    assert repaired.reviewed_context_range == (0, len(source))
    assert CitationView.model_validate(repaired.model_dump()) == repaired


def test_separate_table_caption_survives_without_pretending_it_contains_the_row_quote():
    caption = "Table 7. Furnace tests under reduced pressure."
    repaired = render_citation(_citation(caption), caption, (), reviewed_range=(0, len(caption)))
    assert repaired.passage_unavailable  # no selected quotation from this source
    assert repaired.reviewed_context == caption
    assert repaired.excerpt_ranges == ()


def test_context_does_not_expose_uninspected_text_or_changed_sources():
    source = "Uninspected opening.\nOnly the blue sample was measured.\nUninspected appendix."
    start, end = source.index("Only"), source.index("\nUninspected appendix")
    repaired = render_citation(_citation(source), source, (), reviewed_range=(start, end))
    assert repaired.reviewed_context == "Only the blue sample was measured."
    for text, bounds in [(source + " changed", (start, end)), (source, (-1, end)),
                         (source, (start, len(source) + 1)), (source, (end, start)), (None, (start, end))]:
        invalid = render_citation(repaired, text, (), reviewed_range=bounds)
        assert invalid.reviewed_context is None and invalid.reviewed_context_range is None


def test_context_contract_rejects_wrong_lengths_and_keeps_legacy_serialization():
    citation = _citation("Clay test")
    assert "reviewed_context" not in citation.model_dump()
    with pytest.raises(ValidationError):
        CitationView.model_validate({**citation.model_dump(), "reviewed_context": "Clay", "reviewed_context_range": [0, 9]})


def test_browser_shows_context_as_escaped_text_even_without_a_quote():
    script = Path("src/super_rag/ragi/static/chat.js").read_text()
    fn = script[script.index("function citationHtml("):script.index("function sourceLocation(")]
    source = "Table 7 <script>alert(1)</script>"
    citation = render_citation(_citation(source), source, (), reviewed_range=(0, len(source)))
    harness = "const escapeHtml = x => String(x).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');\n"
    output = subprocess.run(["node", "-e", harness + fn + "\nconsole.log(citationHtml(" +
                             json.dumps(citation.model_dump(mode="json")) + ", true));"],
                            check=True, text=True, capture_output=True).stdout
    assert "Source context used for this answer" in output
    assert "Table 7 &lt;script&gt;" in output
    assert "<script>alert" not in output


def test_context_is_closed_to_released_claims_and_inspected_intervals():
    from types import SimpleNamespace

    from super_rag.library.citation_presentation import reviewed_source_context_ranges
    from super_rag.retrieval.answer_pipeline import DisclosureStatus
    from tests.unit.test_super_rag_answer_input_fitting import FACT, answer, source

    full = "Uninspected prefix. " * 100 + FACT + " Uninspected suffix." * 100
    start = full.index(FACT)
    item = source("E3", full)
    result = answer(30000, (item,), assessed_excerpts_by_alias={"E3": (start, start + len(FACT))})
    leaf = SimpleNamespace(evidence_id="leaf-E3", document_id="doc-E3", generation_id=None,
                           content_digest=text_digest(full))
    outcome = SimpleNamespace(answer_text=result.answer_text, evidence_ids=(leaf.evidence_id,))
    run = SimpleNamespace(terminal_outcome=outcome, semantic_answer=result,
        semantic_evidence_id_by_alias={"E3": leaf.evidence_id},
        canonical_run=SimpleNamespace(outcome=outcome, evidence=SimpleNamespace(source_leaves=(leaf,))),
        semantic_disclosure=SimpleNamespace(status=DisclosureStatus.approved))
    assert reviewed_source_context_ranges(run, {leaf.evidence_id: full, "unbound": "Private note"}) == {
        leaf.evidence_id: (start, start + len(FACT))}
    assert not reviewed_source_context_ranges(run, {leaf.evidence_id: full + " changed"})
    run.semantic_disclosure = None
    assert not reviewed_source_context_ranges(run, {leaf.evidence_id: full})


def test_working_library_materializes_context_only_after_source_authentication():
    from types import SimpleNamespace

    from super_rag.library.contracts import QuestionCitationPassage
    from super_rag.ragi.runtime import RagiRuntime

    text = "Procedure 4. Cool the ceramic sample before opening the chamber."
    view = _citation(text)
    entry = SimpleNamespace(model_dump=lambda **kwargs: {
        k: v for k, v in view.model_dump().items() if k not in {"schema_version", "current"}})
    leaf = SimpleNamespace(document_id=view.document_id, page_index=None,
                           content_digest=view.content_digest, text=text)
    runtime = SimpleNamespace(store=SimpleNamespace(load_citation_projection=lambda _: SimpleNamespace(resolve=lambda _: (entry,))),
                              _citation_sources=lambda *args: {view.source_leaf_id: leaf})
    passage = QuestionCitationPassage(content_digest=view.content_digest, ranges=(),
                                     reviewed_context_range=(0, len(text)))
    result, = RagiRuntime._citations(runtime, (view.evidence_id,), "generation:test", {view.evidence_id: passage})
    assert result.reviewed_context == text
    leaf.document_id = "doc:other"
    rejected, = RagiRuntime._citations(runtime, (view.evidence_id,), "generation:test", {view.evidence_id: passage})
    assert rejected.reviewed_context is None and rejected.passage_unavailable
