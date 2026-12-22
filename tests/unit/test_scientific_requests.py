"""Direct scientific requests must preserve the question, original evidence and review roles."""

import json
from dataclasses import replace
from hashlib import sha256
from threading import Event

import pytest

from super_rag.retrieval.direct_scientific_answers import (
    manuscript,
    reading,
    science,
    sentence_edits,
    transport,
)

from .test_super_rag_text_manuscript import fixture, paragraph, sample

QUESTION = 'What does “survival” mean here?\n\nWorking material\nCheck the denominator, not 5/5.'
PREFERENCE = 'Distinguish trees from seeds. Preserve “±” and Δ.\n\nOriginal texts\nUse observed counts.'
GUIDANCE = science.Guidance(
    "topic", 1, "sha256:" + "a" * 64,
    (("scope", PREFERENCE), ("evidence", "Retain both groups.")),
)


def requests():
    book, anchors = fixture()
    draft = sample()
    shown = manuscript.present(book, anchors, draft)
    layout = sentence_edits.locate(draft)
    target = sentence_edits.Target(paragraph=2, sentences=[1], remove=[], reason="Specify the group.")
    edits = {2: ["Say which group survived."]}
    need = science.Need(article="A", question="How many trees?", importance="Check the denominator.")
    return (
        science.write(QUESTION, book),
        science.write(QUESTION, book, guidance=GUIDANCE, full_text_chat=True, search=True),
        science.gaps(QUESTION, book, {"more": "B"}),
        science.reread(QUESTION, book, need),
        science.links(QUESTION, book, draft, {1: "Check line number."}, attempt=1),
        science.review(QUESTION, book, shown, ()),
        science.review(QUESTION, book, shown, (), full_text_chat=True, layout=layout),
        science.review(QUESTION, book, shown, (), full_text_chat=True, layout=layout,
                       locate_calculations=True),
        science.correct(QUESTION, book, draft, edits, ()),
        science.correct(QUESTION, book, draft, edits, (), guidance=GUIDANCE, full_text_chat=True,
                        editable=sentence_edits.permitted(layout, [target])),
        science.coverage(QUESTION, book, shown, GUIDANCE, allow_addition=True),
        science.coverage(QUESTION, book, shown, GUIDANCE, allow_addition=False),
    )


def invocation(call):
    scope = {"experiment": "saved:experiment", "test": "saved:test"}
    return transport.invocation(call, scope, "request", "generation", Event(), 1, chat_limit=16)


def test_all_reader_roles_preserve_their_original_evidence_and_permitted_inputs():
    calls = requests()
    assert {c.role for c in calls} == set(transport.ROLES)
    for call in calls:
        assert call.fingerprint == call.identity()
        assert call.sealed() == call
        actual = invocation(call)
        assert actual.prompt == call.prompt and QUESTION in actual.prompt
        assert actual.prompt.endswith(call.book.text)
        assert bool(call.reviewed) == (call.role in {"review", "coverage"})
        guided = call.guidance is not None
        assert (GUIDANCE.fingerprint in actual.input_artifact_digests) == guided
        assert (json.dumps(PREFERENCE, ensure_ascii=False) in actual.prompt) == guided
        assert not guided or call.role in {"write", "correct", "coverage"}
        assert all(
            json.loads(actual.prompt[d.prompt_start:d.prompt_end]) == d.source_text
            for d in actual.source_disclosures
        )
        if call.role == "read":
            assert set(call.book.index) == {"A0", "A1", "A2", "A3"}
    assert sum(c.guidance is not None for c in calls) == 4


@pytest.mark.parametrize("change", [
    {"topic": None}, {"topic": 1}, {"topic": "\t\n"}, {"topic": "invalid\0topic"},
    {"revision": True}, {"revision": 0}, {"revision": 1.0}, {"revision": "2"},
    {"fingerprint": "  "}, {"fingerprint": 2},
    {"sections": None}, {"sections": ()}, {"sections": [("scope", "text")]},
    {"sections": (["scope", "text"],)}, {"sections": ("ab",)},
    {"sections": (None,)}, {"sections": (("scope",),)}, {"sections": (("a", "b", "c"),)},
    {"sections": (([], "text"),)}, {"sections": ((1, "text"),)},
    {"sections": ((" \t", "text"),)}, {"sections": (("scope", 1),)},
    {"sections": (("scope", "invalid\0value"),)}, {"sections": (("scope", "\n"),)},
    {"sections": (("scope", "a"), ("scope", "b"))},
])
def test_bad_guidance_has_one_failure_type_before_serialisation(change):
    with pytest.raises(ValueError, match="guidance"):
        replace(GUIDANCE, **change)


@pytest.mark.parametrize("change", [
    {"prompt": None}, {"prompt": 1}, {"prompt": ""}, {"prompt": " \t"},
    {"question": None}, {"question": 2}, {"question": "\n\t"},
    {"model": None}, {"model": str}, {"book": None},
    {"role": []}, {"role": "unregistered"},
    {"guidance": False}, {"guidance": {}}, {"guidance": "scope"},
])
def test_invalid_request_fields_fail_even_before_sealing(change):
    book, _ = fixture()
    with pytest.raises(ValueError):
        replace(science.write(QUESTION, book), fingerprint="", **change)


def test_invalid_inputs_fail_consistently_before_a_builder_uses_them():
    book, anchors = fixture()
    shown = manuscript.present(book, anchors, sample())
    need = science.Need(article="all", question="Count?", importance="Different denominators")
    for make in (
        lambda: science.write(None, book),
        lambda: science.reread(0, book, need),
        lambda: science.reread(QUESTION, book, need.model_copy(update={"importance": []})),
        lambda: science.reread(QUESTION, None, need),
        lambda: science.review(QUESTION, None, shown, ()),
        lambda: science.write(QUESTION, book, guidance={}),
        lambda: science.correct(QUESTION, book, sample(), {}, (), guidance="wrong"),
        lambda: science.review(QUESTION, book, None, ()),
        lambda: science.coverage(QUESTION, book, False, GUIDANCE, allow_addition=True),
        lambda: science.coverage(QUESTION, book, shown, None, allow_addition=False),
    ):
        with pytest.raises(ValueError):
            make()


def test_review_metadata_is_exclusive_to_review_and_coverage():
    calls = requests()
    shown = next(c.reviewed for c in calls if c.reviewed is not None)
    for call in calls:
        invalid = (None, False, "text") if call.role in {"review", "coverage"} else (shown,)
        for reviewed in invalid:
            with pytest.raises(ValueError):
                replace(call, reviewed=reviewed, fingerprint="")
        if call.role not in {"write", "correct", "coverage"}:
            with pytest.raises(ValueError):
                replace(call, guidance=GUIDANCE, fingerprint="")


@pytest.mark.parametrize("value", [False, 0, None, [], " ", "0" * 64])
def test_false_or_wrong_fingerprints_are_not_the_unsealed_sentinel(value):
    book, _ = fixture()
    with pytest.raises(ValueError, match="fingerprint"):
        replace(science.write(QUESTION, book), fingerprint=value)


def test_new_requests_bind_the_actual_question_and_the_registered_response_type():
    for call in requests():
        with pytest.raises(ValueError):
            replace(call, question="Which denominator was used?", fingerprint="")
        other = science.Links if call.role != "links" else science.Edits
        wrong_model = replace(call, model=other, fingerprint="").sealed()
        with pytest.raises(ValueError):
            invocation(wrong_model)


def test_copying_a_sealed_request_cannot_silently_change_its_inputs():
    book, _ = fixture()
    call = science.write(QUESTION, book, guidance=GUIDANCE)
    for change in (
        {"prompt": "Extra instruction. " + call.prompt},
        {"question": "A different question?"},
        {"guidance": replace(GUIDANCE, revision=2)},
        {"guidance": replace(GUIDANCE, topic="elsewhere")},
        {"guidance": replace(GUIDANCE, fingerprint="sha256:" + "b" * 64)},
        {"model": science.Edits},
    ):
        with pytest.raises(ValueError):
            replace(call, **change)


def test_dispatch_rechecks_the_request_and_resealing_cannot_hide_later_damage():
    book, _ = fixture()
    call = science.write(QUESTION, book)
    unsigned = replace(call, fingerprint="")
    with pytest.raises(ValueError):
        invocation(unsigned)
    assert invocation(unsigned.sealed()).prompt == call.prompt
    object.__setattr__(call, "prompt", "Changed after construction. " + call.prompt)
    with pytest.raises(ValueError):
        invocation(call)
    with pytest.raises(ValueError):
        call.sealed()


def test_guidance_cannot_be_detached_or_moved_into_an_independent_review():
    book, anchors = fixture()
    written = science.write(QUESTION, book, guidance=GUIDANCE)
    shown = manuscript.present(book, anchors, sample())
    review = science.review(QUESTION, book, shown, ())
    with pytest.raises(ValueError):
        replace(written, guidance=None, fingerprint="")
    injected = review.prompt.replace(QUESTION, QUESTION + science._preferences(GUIDANCE))
    with pytest.raises(ValueError):
        replace(review, prompt=injected, fingerprint="")


def test_saved_instructions_cannot_be_prepended_to_an_unguided_request():
    for call in requests():
        if call.guidance is None:
            with pytest.raises(ValueError):
                replace(call, prompt=science._preferences(GUIDANCE) + call.prompt, fingerprint="")


def test_literal_guidance_headings_are_legitimate_in_questions_and_originals():
    original, anchors = fixture()
    quoted = QUESTION + science._preferences(GUIDANCE)
    first, *others = original.index.values()
    line = replace(first, text=quoted, digest="sha256:" + sha256(quoted.encode()).hexdigest())
    book = reading.reading((line, *others))
    shown = manuscript.present(book, anchors, sample())
    request = invocation(science.review(quoted, book, shown, ()))
    assert quoted in request.prompt
    assert any(d.source_text == quoted for d in request.source_disclosures)
    assert request.prompt.endswith(book.text)


def test_review_and_coverage_cannot_name_a_different_displayed_answer_or_reference():
    book, anchors = fixture()
    shown = manuscript.present(book, anchors, sample())
    for changed in (paragraph("All trees survived.", ["A0"]), paragraph(shown.bindings[0].unit_text, ["B0"])):
        other = manuscript.present(book, anchors, reading.Draft(paragraphs=[changed, *sample().paragraphs[1:]]))
        for call in (science.review(QUESTION, book, shown, ()),
                     science.coverage(QUESTION, book, shown, GUIDANCE, allow_addition=True)):
            with pytest.raises(ValueError):
                replace(call, reviewed=other, fingerprint="")


@pytest.mark.parametrize("role", ["review", "coverage"])
def test_both_readers_check_the_visible_answer_and_its_evidence_before_use(role):
    book, anchors = fixture()
    shown = manuscript.present(book, anchors, sample())

    def build(candidate, source=book):
        if role == "review":
            return science.review(QUESTION, source, candidate, ())
        return science.coverage(QUESTION, source, candidate, GUIDANCE, allow_addition=False)

    with pytest.raises(ValueError):
        build(shown, science.subset(book, {"A0"}))
    for damaged in (
        replace(shown, text="Unseen answer"),
        replace(shown, presentation=None),
        replace(shown, presentation=shown.presentation.model_copy(update={"plain_text": "Unseen."})),
        replace(shown, originals=()),
        replace(shown, originals=(*shown.originals, shown.originals[0])),
        replace(shown, labels=(("B1",), *shown.labels[1:])),
        replace(shown, labels=(("B0",), *shown.labels[1:]),
                originals=((book.index["B0"],), *shown.originals[1:])),
    ):
        with pytest.raises(ValueError):
            build(damaged)
        with pytest.raises(ValueError):
            replace(build(shown), reviewed=damaged, fingerprint="")


def test_mismatched_or_malformed_review_material_is_rejected_without_parsing_prose():
    book, anchors = fixture()
    shown = manuscript.present(book, anchors, sample())
    review = science.review(QUESTION, book, shown, ())
    prefix = review.prompt.removesuffix(book.text)
    header, _, _ = prefix.rpartition("\n\nWorking material\n")
    for bad in ("[]", "not JSON", "{}", "[" * 1500 + "]" * 1500):
        candidate = header + "\n\nWorking material\n" + bad + "\n\nOriginal texts\n" + book.text
        with pytest.raises(ValueError):
            replace(review, prompt=candidate, fingerprint="")


def test_limits_still_apply_to_utf8_bytes_and_never_truncate_the_evidence(monkeypatch):
    book, _ = fixture()
    guided = science.write(QUESTION, book, guidance=GUIDANCE)
    size = len(guided.prompt.encode())
    assert size > len(guided.prompt)
    monkeypatch.setattr(reading, "MAX_BYTES", size)
    assert invocation(science.write(QUESTION, book, guidance=GUIDANCE)).prompt == guided.prompt
    monkeypatch.setattr(reading, "MAX_BYTES", size - 1)
    with pytest.raises(reading.ReadingCapacityError):
        science.write(QUESTION, book, guidance=GUIDANCE)
