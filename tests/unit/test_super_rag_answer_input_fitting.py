import hashlib
import json

import pytest

from super_rag.retrieval.contracts.requirements import DocumentRetrievalScope
from super_rag.retrieval.evidence_budget import EvidenceInputSizeError
from super_rag.retrieval.semantic_answer_slice import (
    MaterialAnswerRequirementCoverage,
    SemanticAnswerRequirementCoverage,
    SemanticAnswerSlice,
    SemanticAnswerSliceEvidence,
)
from super_rag.retrieval.sufficiency import AssessedMaterialFinding, FindingSourceQuote
from super_rag.semantic.contracts import SemanticWorkloadLimits
from tests.unit.test_super_rag_semantic_answer_slice import _runtime


def source(alias, text, rank=1):
    return SemanticAnswerSliceEvidence(
        evidence_alias=alias,
        document_id=f"doc-{alias}",
        source_artifact_id=f"leaf-{alias}",
        source_text=text,
        source_digest="sha256:" + hashlib.sha256(text.encode()).hexdigest(),
        citation_label=f"[Manual {alias}]",
        retrieval_rank=rank,
    )


FACT = "The kiln interlock engages when the latch turns blue."


def reader(limit, fact=FACT):
    runtime = _runtime(
        json.dumps(
            {
                "claims": [
                    {
                        "claim_alias": "C01",
                        "text": fact,
                        "exact_quote": fact,
                        "evidence_aliases": ["E3"],
                        "requirement_aliases": ["R1"],
                    }
                ]
            }
        ),
        json.dumps(
            {
                "units": [
                    {
                        "text": fact,
                        "claim_aliases": ["C01"],
                        "requirement_aliases": ["R1"],
                        "unit_kind": "direct_answer",
                    }
                ]
            }
        ),
        json.dumps(
            {
                "accepted": True,
                "unsupported_unit_indexes": [],
                "finding_codes": [],
                "reasons": ["Supported."],
                "unit_reviews": [
                    {
                        "unit_index": 0,
                        "decision": "supported",
                        "claim_aliases": ["C01"],
                        "reasons": ["Supported."],
                    }
                ],
            }
        ),
        '{"action":"accept","missing_requirement_aliases":[],"reasons":["Complete."]}',
    )
    return SemanticAnswerSlice(
        runtime, limits=SemanticWorkloadLimits(maximum_evidence_pack_chars=limit)
    )


def answer(limit, evidence, **kwargs):
    return reader(limit).answer(
        request_id="request:test",
        question="When does the kiln interlock engage?",
        evidence=evidence,
        requirement_coverage=(
            SemanticAnswerRequirementCoverage(
                requirement_alias="R1", state="covered", evidence_aliases=("E3",)
            ),
        ),
        **kwargs,
    )


def test_answer_keeps_reviewed_source_and_required_companion_when_optional_source_will_not_fit():
    items = (
        source("E1", "Other notes. " * 1_000),
        source("E2", "Key to kiln latch colours."),
        source("E3", FACT, 3),
    )
    result = answer(3_000, items, required_companions_by_alias={"E3": ("E2",)})
    assert result.audit_passed
    assert result.answer_text == FACT + " [Manual E3]"
    assert set(result.evidence_pack.evidence_aliases) == {"E3", "E2"}
    assert len(result.evidence_pack.rendered_text) <= 3_000
    assert result.evidence_pack.size_adjustment.omitted_aliases == ("E1",)


def test_long_required_source_retains_a_late_source_bound_passage():
    text = ("General maintenance is recorded separately. " * 300) + FACT
    result = answer(3_000, (source("E3", text),))
    assert result.audit_passed
    (excerpt,) = result.evidence_pack.size_adjustment.excerpts
    assert excerpt.evidence_alias == "E3"
    assert excerpt.start > 6_000
    assert FACT in text[excerpt.start : excerpt.end] in result.evidence_pack.rendered_text
    assert result.answer_text == FACT + " [Manual E3]"


def test_at_limit_preserves_the_original_pack_and_answer_exactly():
    items = (source("E3", FACT),)
    normal = answer(50_000, items)
    boundary = answer(len(normal.evidence_pack.rendered_text), items)
    assert normal.evidence_pack == boundary.evidence_pack
    assert normal.answer_text == boundary.answer_text
    assert "size_adjustment" not in boundary.evidence_pack.model_dump()


def test_fitted_answer_prioritizes_a_passage_from_each_requested_document():
    companion = source("E2", "A second report explains the calibration method.", 2)
    other = source("E1", companion.source_text, 1)
    mandatory = source("E3", FACT, 3)
    limit = len(answer(50_000, (companion, mandatory)).evidence_pack.rendered_text)
    before = answer(limit, (other, companion, mandatory))
    assert set(before.evidence_pack.evidence_aliases) == {"E1", "E3"}

    result = answer(
        limit,
        (other, companion, mandatory),
        required_document_ids=("doc-E3", "doc-E2"),
    )

    assert result.audit_passed
    assert set(result.evidence_pack.evidence_aliases) == {"E2", "E3"}
    assert len(result.evidence_pack.rendered_text) <= limit
    assert not result.evidence_limitations


def test_fitted_answer_reports_a_requested_document_it_could_not_keep():
    mandatory = source("E3", FACT)
    companion = source("E2", "The calibration paper describes the method.")
    limit = len(answer(50_000, (mandatory,)).evidence_pack.rendered_text)
    slice_ = reader(limit)
    result = slice_.answer(
        request_id="request:missing-paper",
        question="When does the kiln interlock engage?",
        evidence=(mandatory, companion),
        requirement_coverage=(
            SemanticAnswerRequirementCoverage(
                requirement_alias="R1", state="covered", evidence_aliases=("E3",),
            ),
        ),
        required_document_ids=("doc-E3", "doc-E2"),
    )

    assert result.audit_passed
    assert result.evidence_pack.evidence_aliases == ("E3",)
    assert result.evidence_limitations == (
        "The supplied passages do not cover every document requested for this answer.",
    )
    assert any(
        "Identify the missing coverage and limit cross-document conclusions accordingly."
        in prompt for prompt in slice_.runtime.provider.prompts
    )


def test_publication_record_does_not_count_as_a_requested_paper_passage():
    publication = source("E2", "Publication details for the calibration paper.").model_copy(
        update={"source_modality": "publication_details"}
    )

    result = answer(
        50_000,
        (source("E3", FACT), publication),
        required_document_ids=("doc-E3", "doc-E2"),
    )

    assert result.audit_passed
    assert "E2" in result.evidence_pack.evidence_aliases
    assert result.evidence_limitations == (
        "The supplied passages do not cover every document requested for this answer.",
    )


def test_complete_document_request_reports_processing_limit_instead_of_quietly_dropping_evidence():
    with pytest.raises(EvidenceInputSizeError) as failure:
        answer(
            3_000,
            (source("E3", FACT), source("E1", "Other notes. " * 400)),
            retrieval_scope=DocumentRetrievalScope.document_complete,
        )
    assert failure.value.actual > failure.value.limit == 3_000
    assert failure.value.stage == "answer_evidence_pack"


def test_distant_reviewed_qualification_cannot_disappear_during_excerpt_selection():
    text = (
        FACT
        + " "
        + "General maintenance is recorded separately. " * 300
        + "The override inhibits it."
    )
    material = MaterialAnswerRequirementCoverage(
        requirement_alias="R1",
        state="conflicting",
        evidence_aliases=("E3",),
        material_findings=(
            AssessedMaterialFinding(
                description="The interlock has a conditional override.",
                source_quotes=tuple(
                    FindingSourceQuote(evidence_id="leaf-E3", exact_quote=part)
                    for part in (FACT, "The override inhibits it.")
                ),
            ),
        ),
    )
    with pytest.raises(EvidenceInputSizeError) as failure:
        reader(3_000).answer(
            request_id="request:test",
            question="When does the kiln interlock engage?",
            evidence=(source("E3", text),),
            requirement_coverage=(material,),
        )
    assert failure.value.omitted == 1


def test_fit_measures_original_even_above_the_serialized_pack_hard_limit():
    items = (
        *(source(f"E{index}", "Other notes. " * 7_000) for index in (1, 2, 4, 5, 6, 7)),
        source("E3", FACT),
    )
    result = answer(3_000, items)
    assert result.evidence_pack.size_adjustment.original_characters > 500_000
    assert result.evidence_pack.evidence_aliases == ("E3",)


@pytest.mark.parametrize("double_fit", [False, True])
def test_assessed_excerpt_is_the_only_text_disclosed_and_offsets_remain_original(double_fit):
    outside = "This account number is outside the inspected portion. "
    before = outside * 160
    reviewed = "Routine service reports. " * 170 + FACT + " " + "Audit complete. " * 170
    item = source("E3", before + reviewed + outside * 160)
    limit = 3_000 if double_fit else 30_000
    slice_ = reader(limit)
    sent = []
    invoke = slice_.runtime.invoke

    def capture(call):
        sent.append(call)
        return invoke(call)

    slice_.runtime.invoke = capture
    result = slice_.answer(
        request_id="request:bounded",
        question="When does the kiln interlock engage?",
        evidence=(item,),
        assessed_excerpts_by_alias={"E3": (len(before), len(before) + len(reviewed))},
    )
    assert result.audit_passed
    assert all(outside.strip() not in call.prompt for call in sent)
    assert all(
        outside.strip() not in d.source_text for call in sent for d in call.source_disclosures
    )
    assert sent[0].input_artifact_digests == (item.source_digest,)
    pack = result.evidence_pack
    assert pack.size_adjustment.assessment_fitted
    (fragment,) = pack.size_adjustment.excerpts
    (binding,) = pack.source_bindings
    assert binding.source_digest == fragment.source_digest == item.source_digest
    assert binding.source_artifact_id == item.source_artifact_id
    retained = item.source_text[fragment.start : fragment.end]
    assert FACT in retained
    assert retained.strip() in pack.rendered_text
    assert len(before) <= fragment.start < fragment.end <= len(before) + len(reviewed)
    assert (len(retained) < len(reviewed)) is double_fit
    assert type(pack).model_validate_json(pack.model_dump_json()) == pack


@pytest.mark.parametrize(
    "variant",
    [
        "original",
        "swap",
        "duplicate",
        "wrong_content",
        "wrong_origin",
        "right_excerpt",
        "forged_excerpt",
        "forged_pair",
        "forged_rendered_source",
        "forged_rendered_provenance",
    ],
)
@pytest.mark.parametrize("reversed_input", [False, True])
def test_preserved_fitted_answer_authenticates_each_whole_source(variant, reversed_input):
    from super_rag.retrieval.contracts import TerminalOutcomeKind, text_digest
    from tests.unit.test_super_rag_preserved_semantic_answer import (
        _request,
        _runner,
        _TwoLeafProvider,
    )

    request = _request()
    observation = _TwoLeafProvider().retrieve(request.user_query, generation=request.generation)
    originals = tuple(
        source(alias, observation.returned_text_by_evidence_id[leaf.evidence_id]).model_copy(
            update={
                "source_artifact_id": leaf.evidence_id,
                "document_id": leaf.document_id,
                "generation_id": leaf.generation_id,
                "source_modality": leaf.source_modality,
                "citation_label": leaf.citation_label,
            }
        )
        for alias, leaf in zip(("E2", "E3"), observation.source_leaves, strict=True)
    )
    full = originals[1].source_text
    intervals = {}
    if variant.endswith("_excerpt"):
        intervals["E3"] = (full.index("the preserved"), len(full))
    fact = full[slice(*intervals["E3"])] if intervals else full
    writer = reader(3_000, fact)
    if reversed_input:
        from super_rag.retrieval.passage_order import PassageOrder
        writer.presentation = PassageOrder("search")
        writer.presentation.remember(
            (item.source_artifact_id, item.source_digest, None) for item in reversed(originals)
        )
    fitted = writer.answer(
        request_id="request:before-replay",
        question=request.user_query,
        evidence=originals,
        assessed_excerpts_by_alias=intervals,
    )
    if reversed_input:
        assert fitted.evidence_pack.evidence_aliases == ("E3", "E2")
    assert set(b.evidence_alias for b in fitted.evidence_pack.source_bindings) == {"E2", "E3"}
    assert bool(fitted.evidence_pack.size_adjustment.excerpts) == bool(intervals)
    # Simulate a checkpoint round trip; the fresh replay reader cannot call a provider.
    fitted = type(fitted).model_validate_json(fitted.model_dump_json())
    mapping = {item.evidence_alias: item.source_artifact_id for item in originals}
    if variant == "swap":
        mapping["E2"], mapping["E3"] = mapping["E3"], mapping["E2"]
    elif variant == "forged_pair":
        mapping["E2"], mapping["E3"] = mapping["E3"], mapping["E2"]
        first, second = fitted.evidence_pack.source_bindings
        forged = (
            second.model_copy(update={"evidence_alias": first.evidence_alias}),
            first.model_copy(update={"evidence_alias": second.evidence_alias}),
        )
        fitted = fitted.model_copy(update={
            "evidence_pack": fitted.evidence_pack.model_copy(update={"source_bindings": forged})
        })
    elif variant in {"forged_rendered_source", "forged_rendered_provenance"}:
        pack = fitted.evidence_pack
        if variant == "forged_rendered_source":
            before, after = originals[1].source_text, originals[1].source_text.swapcase()
        else:
            before, after = '"document_id":"document:2"', '"document_id":"document:1"'
        assert before in pack.rendered_text
        rendered = pack.rendered_text.replace(before, after)
        changed_digest = text_digest(rendered)
        fitted = fitted.model_copy(update={
            "evidence_pack": pack.model_copy(update={"rendered_text": rendered, "pack_digest": changed_digest}),
            "assurance_bindings": tuple(
                binding.model_copy(update={"evidence_pack_digest": changed_digest})
                for binding in fitted.assurance_bindings
            ),
        })
    elif variant == "duplicate":
        mapping["E3"] = mapping["E2"]
    elif variant == "forged_excerpt":
        pack = fitted.evidence_pack
        (entry,) = pack.size_adjustment.excerpts
        adjusted = pack.size_adjustment.model_copy(
            update={
                "excerpts": (entry.model_copy(update={"start": entry.start + 1}),),
            }
        )
        fitted = fitted.model_copy(
            update={"evidence_pack": pack.model_copy(update={"size_adjustment": adjusted})}
        )
    elif variant.startswith("wrong_"):
        pack = fitted.evidence_pack
        first, second = pack.source_bindings
        changed = (
            {"source_digest": first.source_digest}
            if variant == "wrong_content"
            else {"generation_id": "generation:wrong"}
        )
        fitted = fitted.model_copy(
            update={
                "evidence_pack": pack.model_copy(
                    update={
                        "source_bindings": (first, second.model_copy(update=changed)),
                    }
                )
            }
        )
    result = _runner(answer_calls=[], sufficiency_calls=[]).run_preserved_semantic_answer(
        request,
        semantic_answer=fitted,
        semantic_evidence_id_by_alias=mapping,
    )
    if variant in {"original", "right_excerpt"}:
        assert result.terminal_outcome.kind == TerminalOutcomeKind.completed
        assert result.terminal_outcome.evidence_ids == ["source-leaf:2"]
    else:
        assert result.terminal_outcome.kind != TerminalOutcomeKind.completed
        assert result.semantic_answer is None
