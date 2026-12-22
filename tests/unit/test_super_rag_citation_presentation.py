from __future__ import annotations

import hashlib

import pytest
from pydantic import ValidationError

from super_rag.library.citation_presentation import (
    CitationPresentationSource,
    QuestionAnswerPresentation,
    build_question_answer_presentation,
)
from super_rag.library.contracts import QuestionCitationBinding


def _digest(value: str) -> str:
    return f"sha256:{hashlib.sha256(value.encode('utf-8')).hexdigest()}"


def _source(
    evidence_id: str,
    *,
    page_index: int | None,
    source_leaf_id: str,
    named_locator: str | None = None,
) -> CitationPresentationSource:
    return CitationPresentationSource(
        evidence_id=evidence_id,
        document_id="document:paper",
        document_name="Unlimited OCR.pdf",
        page_index=page_index,
        source_leaf_id=source_leaf_id,
        named_locator=named_locator,
    )


def test_projection_groups_first_use_locations_and_keeps_evidence() -> None:
    first = "R-SWA keeps the reference tokens visible throughout decoding."
    second = "The generated-token window contains 128 tokens by default."
    presentation = build_question_answer_presentation(
        bindings=(
            QuestionCitationBinding(
                unit_index=0,
                unit_text=first,
                unit_digest=_digest(first),
                evidence_ids=("evidence:a", "evidence:b"),
            ),
            QuestionCitationBinding(
                unit_index=1,
                unit_text=second,
                unit_digest=_digest(second),
                evidence_ids=("evidence:c", "evidence:a"),
            ),
        ),
        sources=(
            _source("evidence:a", page_index=2, source_leaf_id="leaf:a"),
            _source("evidence:b", page_index=2, source_leaf_id="leaf:b"),
            _source("evidence:c", page_index=5, source_leaf_id="leaf:c"),
        ),
    )

    assert presentation.schema_version == "ragi-answer-presentation.v1"
    assert [unit.reference_numbers for unit in presentation.units] == [(1,), (2, 1)]
    assert [reference.reference_number for reference in presentation.references] == [1, 2]
    assert presentation.references[0].evidence_ids == ("evidence:a", "evidence:b")
    assert presentation.references[0].page_index == 2
    assert presentation.plain_text == (
        f"{first} [1]\n\n{second} [2, 1]\n\nReferences\n"
        "[1] Unlimited OCR.pdf, p. 3.\n[2] Unlimited OCR.pdf, p. 6."
    )
    QuestionAnswerPresentation.model_validate(presentation.model_dump(mode="json"))


def test_unknown_evidence_and_changed_unit_text_fail_closed() -> None:
    text = "A supported unit."
    binding = QuestionCitationBinding(
        unit_index=0,
        unit_text=text,
        unit_digest=_digest(text),
        evidence_ids=("evidence:missing",),
    )
    with pytest.raises(ValueError, match="unknown evidence"):
        build_question_answer_presentation(bindings=(binding,), sources=())

    with pytest.raises(ValidationError, match="unit text digest"):
        QuestionCitationBinding(
            unit_index=0,
            unit_text="Changed text.",
            unit_digest=_digest(text),
            evidence_ids=("evidence:a",),
        )


def test_unknown_page_locations_do_not_collapse_distinct_source_leaves() -> None:
    first = "First unit."
    second = "Second unit."
    presentation = build_question_answer_presentation(
        bindings=(
            QuestionCitationBinding(
                unit_index=0,
                unit_text=first,
                unit_digest=_digest(first),
                evidence_ids=("evidence:a",),
            ),
            QuestionCitationBinding(
                unit_index=1,
                unit_text=second,
                unit_digest=_digest(second),
                evidence_ids=("evidence:b",),
            ),
        ),
        sources=(
            _source("evidence:a", page_index=None, source_leaf_id="leaf:a"),
            _source("evidence:b", page_index=None, source_leaf_id="leaf:b"),
        ),
    )

    assert [item.reference_numbers for item in presentation.units] == [(1,), (2,)]
    assert [item.display_text for item in presentation.references] == [
        "Unlimited OCR.pdf, page not recorded.",
        "Unlimited OCR.pdf, page not recorded.",
    ]


def test_legacy_binding_without_clean_text_is_not_projected() -> None:
    binding = QuestionCitationBinding(
        unit_index=0,
        unit_digest=_digest("Legacy answer text."),
        evidence_ids=("evidence:a",),
    )
    with pytest.raises(ValueError, match="clean unit text"):
        build_question_answer_presentation(
            bindings=(binding,),
            sources=(_source("evidence:a", page_index=0, source_leaf_id="leaf:a"),),
        )


def test_named_locator_is_grouped_only_when_document_page_and_locator_match() -> None:
    texts = ("Appendix result.", "Table result.")
    presentation = build_question_answer_presentation(
        bindings=tuple(
            QuestionCitationBinding(
                unit_index=index,
                unit_text=text,
                unit_digest=_digest(text),
                evidence_ids=(f"evidence:{index}",),
            )
            for index, text in enumerate(texts)
        ),
        sources=(
            _source(
                "evidence:0",
                page_index=7,
                source_leaf_id="leaf:appendix",
                named_locator="Appendix A",
            ),
            _source(
                "evidence:1",
                page_index=7,
                source_leaf_id="leaf:table",
                named_locator="Table 2",
            ),
        ),
    )

    assert [item.reference_numbers for item in presentation.units] == [(1,), (2,)]
    assert [item.display_text for item in presentation.references] == [
        "Unlimited OCR.pdf, Appendix A, p. 8.",
        "Unlimited OCR.pdf, Table 2, p. 8.",
    ]


def test_projection_is_idempotent_and_rejects_duplicate_sources_or_unit_gaps() -> None:
    text = "One supported unit."
    binding = QuestionCitationBinding(
        unit_index=0,
        unit_text=text,
        unit_digest=_digest(text),
        evidence_ids=("evidence:a",),
    )
    source = _source("evidence:a", page_index=0, source_leaf_id="leaf:a")
    first = build_question_answer_presentation(bindings=(binding,), sources=(source,))
    second = build_question_answer_presentation(bindings=(binding,), sources=(source,))
    assert first == second

    with pytest.raises(ValueError, match="source evidence IDs must be unique"):
        build_question_answer_presentation(
            bindings=(binding,),
            sources=(source, source),
        )
    with pytest.raises(ValueError, match="unit indexes must be contiguous"):
        build_question_answer_presentation(
            bindings=(binding.model_copy(update={"unit_index": 1}),),
            sources=(source,),
        )


def test_presentation_validator_rejects_marker_reference_mismatch() -> None:
    text = "One supported unit."
    presentation = build_question_answer_presentation(
        bindings=(
            QuestionCitationBinding(
                unit_index=0,
                unit_text=text,
                unit_digest=_digest(text),
                evidence_ids=("evidence:a",),
            ),
        ),
        sources=(_source("evidence:a", page_index=0, source_leaf_id="leaf:a"),),
    )
    payload = presentation.model_dump(mode="json")
    payload["units"][0]["reference_numbers"] = [2]
    with pytest.raises(ValidationError, match="marker and reference sets differ"):
        QuestionAnswerPresentation.model_validate(payload)


def test_presentation_validator_rejects_evidence_and_plain_text_transplants() -> None:
    text = "One supported unit."
    presentation = build_question_answer_presentation(
        bindings=(
            QuestionCitationBinding(
                unit_index=0,
                unit_text=text,
                unit_digest=_digest(text),
                evidence_ids=("evidence:a",),
            ),
        ),
        sources=(_source("evidence:a", page_index=0, source_leaf_id="leaf:a"),),
    )

    evidence_payload = presentation.model_dump(mode="json")
    evidence_payload["references"][0]["evidence_ids"] = ["evidence:other"]
    with pytest.raises(ValidationError, match="unit names unreferenced evidence"):
        QuestionAnswerPresentation.model_validate(evidence_payload)

    text_payload = presentation.model_dump(mode="json")
    text_payload["plain_text"] = "A different answer with plausible markers. [1]"
    with pytest.raises(ValidationError, match="plain text differs"):
        QuestionAnswerPresentation.model_validate(text_payload)

    display_payload = presentation.model_dump(mode="json")
    display_payload["references"][0]["display_text"] = "Invented paper, p. 99."
    with pytest.raises(ValidationError, match="display text differs"):
        QuestionAnswerPresentation.model_validate(display_payload)


def test_bounded_maximum_projection_retains_all_600_evidence_ids() -> None:
    bindings = []
    sources = []
    for unit_index in range(100):
        text = f"Supported answer unit {unit_index}."
        evidence_ids = tuple(
            f"evidence:{unit_index}:{source_index}" for source_index in range(6)
        )
        bindings.append(
            QuestionCitationBinding(
                unit_index=unit_index,
                unit_text=text,
                unit_digest=_digest(text),
                evidence_ids=evidence_ids,
            )
        )
        sources.extend(
            _source(
                evidence_id,
                page_index=0,
                source_leaf_id=f"leaf:{unit_index}:{source_index}",
            )
            for source_index, evidence_id in enumerate(evidence_ids)
        )

    presentation = build_question_answer_presentation(
        bindings=tuple(bindings),
        sources=tuple(sources),
    )

    assert len(presentation.units) == 100
    assert len(presentation.references) == 1
    assert len(presentation.references[0].evidence_ids) == 600


def test_the_same_document_and_page_in_two_saved_versions_get_distinct_references() -> None:
    sources = tuple(
        _source(evidence_id, page_index=2, source_leaf_id="leaf:shared").model_copy(
            update={"saved_project_version_id": version_id}
        )
        for evidence_id, version_id in (("evidence:a", "version:a"), ("evidence:b", "version:b"))
    )
    text = "Both saved versions include this page."
    presentation = build_question_answer_presentation(
        bindings=(QuestionCitationBinding(
            unit_index=0, unit_text=text, unit_digest=_digest(text),
            evidence_ids=("evidence:a", "evidence:b"),
        ),),
        sources=sources,
    )

    assert presentation.units[0].reference_numbers == (1, 2)
    assert [reference.saved_project_version_id for reference in presentation.references] == [
        "version:a", "version:b",
    ]


def test_legacy_saved_reference_recovery_requires_exact_unambiguous_labels() -> None:
    from super_rag.ragi.contracts import CitationView
    from super_rag.ragi.saved_project_search import legacy_saved_citation_bindings

    first = CitationView(
        evidence_id="evidence:a", document_id="document:report",
        document_name="A report [generated from HTML].pdf", page_index=4,
        source_leaf_id="leaf:a", content_digest=_digest("excerpt a"), excerpt="excerpt a",
    )
    second = first.model_copy(update={"page_index": 6, "evidence_id": "evidence:b"})
    long_label = f"[{first.document_name}, page 5]"
    next_label = f"[{second.document_name}, page 7]"
    text = "A supported point with a literal [condition].\n\nIts follow-up."
    saved = f"{text}\n\n{long_label} {next_label}\n\nAnother point. {long_label}"
    first_unit, second_unit = legacy_saved_citation_bindings(saved, (first, second))

    assert (first_unit.unit_text, first_unit.evidence_ids) == (text, ("evidence:a", "evidence:b"))
    assert (second_unit.unit_text, second_unit.evidence_ids) == ("Another point.", ("evidence:a",))
    assert not legacy_saved_citation_bindings(saved, (first, second, first.model_copy(
        update={"evidence_id": "evidence:another-passage"},
    )))
    assert not legacy_saved_citation_bindings(saved.replace(next_label, ""), (first, second))
