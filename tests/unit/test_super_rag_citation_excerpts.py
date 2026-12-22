from super_rag.ragi.contracts import CitationView
from super_rag.retrieval.contracts import text_digest


def test_public_citation_uses_reviewed_part_of_original_leaf():
    from super_rag.ragi.citation_excerpts import present_citation

    fact = "Because the ink was damp, the archivist withdrew the earlier forecast."
    text = ("Temperatures were logged daily. " * 220) + fact
    citation = CitationView(
        evidence_id="evidence:1", document_id="document:1", document_name="Archive",
        source_leaf_id="leaf:1", content_digest=text_digest(text), excerpt=text[:4000],
    )
    start = text.index(fact)
    projected = present_citation(citation, text, (fact,), (start, len(text)))
    assert projected.excerpt == fact
    assert projected.excerpt_ranges == ((start, len(text)),)
    for source, quotes, inspected in [
        (text + " Changed.", (fact,), (start, len(text))),
        (text, ("No drawers were opened.",), (start, len(text))),
        (text, (fact,), (0, start)),
    ]:
        missing = present_citation(citation, source, quotes, inspected)
        assert missing.passage_unavailable and not missing.excerpt_ranges


def test_reviewed_dye_observation_projects_only_from_authenticated_source():
    import json
    from types import SimpleNamespace

    from super_rag.library.citation_presentation import reviewed_passage_projections
    from super_rag.retrieval.answer_pipeline import DisclosureStatus
    from super_rag.retrieval.semantic_answer_slice import (
        SemanticAnswerSlice,
        SemanticAnswerSliceEvidence,
    )
    from tests.unit.test_super_rag_semantic_answer_slice import _runtime

    quote = "The violet dye remained stable."
    text = f"Forecast: {quote}\nLab notebook, signed observation: {quote}"
    runtime = _runtime(
        json.dumps({"claims": [{"claim_alias": "C1", "text": quote, "exact_quote": quote,
                                "evidence_aliases": ["E1"], "requirement_aliases": ["R1"], "qualifiers": []}]}),
        json.dumps({"units": [{"text": quote, "claim_aliases": ["C1"], "requirement_aliases": ["R1"],
                               "unit_kind": "direct_answer"}]}),
        json.dumps({"accepted": True, "reasons": ["The signed observation supports the finding."],
                    "unit_reviews": [{"unit_index": 0, "decision": "supported", "claim_aliases": ["C1"],
                                      "reasons": ["The analyst recorded the result."]}]}),
        json.dumps({"action": "accept", "gap_classification": "none", "reasons": ["The finding is stated."]}),
    )
    answer = SemanticAnswerSlice(runtime).answer(
        request_id="request:dye", question="What happened to the dye?",
        evidence=(SemanticAnswerSliceEvidence(evidence_alias="E1", document_id="document:dye",
                  source_text=text, source_digest=text_digest(text), citation_label="[Lab notebook]"),),
    )
    leaf = SimpleNamespace(evidence_id="evidence:lab", content_digest=text_digest(text))
    outcome = SimpleNamespace(answer_text=answer.answer_text, evidence_ids=(leaf.evidence_id,))
    run = SimpleNamespace(
        terminal_outcome=outcome, semantic_answer=answer, semantic_evidence_id_by_alias={"E1": leaf.evidence_id},
        canonical_run=SimpleNamespace(outcome=outcome, evidence=SimpleNamespace(source_leaves=(leaf,))),
        semantic_disclosure=SimpleNamespace(status=DisclosureStatus.approved),
    )
    assert reviewed_passage_projections(run, {leaf.evidence_id: text}) == {
        leaf.evidence_id: (((0, len(text)),), {quote})
    }
    assert not reviewed_passage_projections(run, {leaf.evidence_id: text + " Revised edition."})
