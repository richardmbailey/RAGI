"""A page break can be lossless. Only a fresh review can accept the science."""

from dataclasses import replace
from itertools import product

import pytest

from super_rag.retrieval.direct_scientific_answers import manuscript as m
from super_rag.retrieval.direct_scientific_answers import reading as r
from super_rag.retrieval.direct_scientific_answers import reference_repair as repair
from super_rag.retrieval.direct_scientific_answers import science as s

from .test_super_rag_text_decisions import (
    adjust,
    answer,
    change,
    checked,
    covered,
    issue,
    opinion,
    preferences,
    run,
    structural,
)
from .test_super_rag_text_manuscript import example_calculation, fixture, paragraph, sample


def draft(*labels):
    return r.Draft(paragraphs=[paragraph("Compare the two groups.", labels)])


@pytest.mark.parametrize("label", ["A0-3", "A0-A3", "A0\u2013A3"])
def test_page_break_keeps_all_and_only_the_original_locations_in_order(label):
    book, anchors = fixture()
    before = draft(label, "B1", "A2")
    with pytest.raises(ValueError):
        m.present(book, anchors, before)
    report = repair.inspect(book, before)
    assert report.page_splits == 1 and not report.problems
    assert report.draft == draft("A0-1", "A2-3", "B1", "A2")
    assert before == draft(label, "B1", "A2")
    final, calls, _ = run(answer(before), checked(), chat=True)
    assert [c.role for c in calls] == ["write", "review"]
    assert final.shown and final.shown == calls[-1].reviewed
    assert final.shown.checking()["links"] == [{"1": ["A0", "A1"], "2": ["A2", "A3"], "3": ["B1"]}]
    assert final.shown.text == before.paragraphs[0].text


def test_no_silent_join_across_a_gap_or_an_inaccessible_original():
    book, anchors = fixture()
    subset = s.subset(book, set(book.index) - {"A1"})
    initial = draft("A0-3", "A1", "B1-4", "A3-2")
    checked = repair.inspect(subset, initial)
    assert checked.draft == initial and checked.page_splits == 0 and checked.invalid == 4
    assert checked.has_gap
    reason = checked.problems[1]
    assert "Missing A1." in reason and "A0, A2-3" in reason and "Missing B4." in reason
    assert all(f"Entry {i}" in reason for i in range(1, 5))
    with pytest.raises(ValueError):
        m.present(subset, anchors, checked.draft)
    with pytest.raises(ValueError, match="complete original"):
        run(answer(initial), full=book, anchors=anchors, book=subset, chat=True)


def test_every_range_in_six_positions_with_all_page_breaks_and_omissions():
    # Include one endpoint past the paper, every reversed pair and every nonempty subset.
    book, _ = fixture(6)
    candidates = [(a, b, draft(f"A{a}-{b}")) for a, b in product(range(7), repeat=2)]
    for breaks in product((0, 1), repeat=5):
        lines = tuple(
            replace(book.index[f"A{i}"], page=1 + sum(breaks[:i])) for i in range(6)
        )
        for keep in product((False, True), repeat=6):
            if not any(keep):
                continue
            available = r.reading(tuple(x for x in lines if keep[x.order]))
            for a, b, before in candidates:
                checked = repair.inspect(available, before)
                if not (a <= b < len(lines) and all(keep[a:b + 1])):
                    assert checked.draft == before and checked.invalid == 1 and checked.problems
                    continue
                cited = checked.draft.paragraphs[0]
                assert cited.text == before.paragraphs[0].text
                assert not checked.problems and not m.link_problems(available, checked.draft)
                assert tuple(x for ref in cited.references for x in available.lookup(ref)) == lines[a:b + 1]
                assert checked.page_splits == int(lines[a].page != lines[b].page)


@pytest.mark.parametrize("ref", ["A0-B2", "A0-99999999", "A00", "Z42", "2", "A2-0", "", "A0\nB1"])
def test_bad_ranges_are_never_rewritten_as_valid(ref):
    book, _ = fixture()
    checked = repair.inspect(book, draft(ref))
    assert checked.problems and not checked.can_edit and checked.draft == draft(ref)
    assert not checked.has_gap


def test_diagnoses_both_a_hole_and_too_many_distinct_lines_with_overlapping_ranges():
    book, _ = fixture(114)
    book = s.subset(book, set(book.index) - {"A96"})
    before = draft("A0-87", "A51-93", "A92-103", "A90", "Z42")
    checked = repair.inspect(book, before)
    reason = checked.problems[1]
    assert checked.invalid == 2 and checked.over_limit
    assert all(x in reason for x in ("Missing A96", "Z42", "94 distinct", "103 distinct", "100"))
    assert checked.draft == before


def test_answer_limit_counts_known_lines_in_a_paragraph_with_an_unresolved_reference():
    book, _ = fixture(401)
    before = r.Draft(paragraphs=[
        paragraph("Observation.", [f"{doc}{i}-{i + 99}"])
        for i in (0, 100, 200) for doc in "AB"
    ] + [paragraph("Limit.", ["A300", "A299-300", "B402"])])
    checked = repair.inspect(book, before)
    assert checked.over_limit and set(checked.problems) == set(range(1, 8))
    assert all("601 bound" in x and "600 overall" in x for x in checked.problems.values())
    assert "B402" in checked.problems[7]
    # A hypothetical extra line cannot grant authority to change other paragraphs.
    before.paragraphs[-1] = paragraph("Limit.", ["A400-401"])
    assert set(repair.inspect(book, before).problems) == {7}


def test_unsupported_references_still_stop_without_review_and_study_replay_is_unchanged():
    bad = draft("Z42")
    for chat in (False, True):
        result, calls, _ = run(
            answer(bad), adjust(1, ["Z42"]), adjust(1, ["Z42"]), chat=chat
        )
        assert not result.shown and result.decision == "withhold"
        assert [c.role for c in calls] == ["write", "links", "links"]
        assert ("Entry 1 (Z42)" in calls[1].prompt) == chat
    final, calls, _ = run(answer(draft("A0-3")), adjust(1, ["A0-1", "A2-3"]), opinion())
    assert final.shown and [c.role for c in calls] == ["write", "links", "review"]


@pytest.mark.parametrize("gap", [False, True])
def test_optional_guidance_cannot_disturb_an_approved_answer(gap):
    addition = s.Coverage(
        checks=[s.Attention(section="scope", status="omitted")],
        addition=paragraph("The group differed from the reference.", ["A1-4" if gap else "A1-2"]),
    )
    result, calls, _ = run(
        answer(), checked(), addition, *([] if gap else [opinion(), covered()]),
        chat=True, guidance=preferences("Explain the comparison."),
    )
    assert result.shown is not None
    if gap:
        assert result.shown == calls[1].reviewed
    else:
        assert result.shown == calls[3].reviewed
        # The added paragraph spans two pages. It now precedes the conclusion.
        original = calls[1].reviewed
        assert result.shown.labels == (*original.labels[:-1], ("A1", "A2"), original.labels[-1])
        assert result.shown.presentation.units[-1].text == original.presentation.units[-1].text


def test_repeating_a_valid_but_overlong_selection_explains_the_actual_remaining_problem():
    book, anchors = fixture(101)
    result, calls, _ = run(
        answer(draft("A0-100")), adjust(1, ["A0-100"]), adjust(1, ["A0-1"]),
        checked(), full=book, anchors=anchors, chat=True,
    )
    assert "101 distinct lines" in calls[2].prompt
    assert "same unbound location" not in calls[2].prompt
    assert result.shown == calls[-1].reviewed and result.shown.labels == (("A0", "A1"),)


def test_after_two_failed_choices_a_supported_paragraph_can_be_split_then_reviewed():
    book, anchors = fixture(105)
    initial = sample()
    initial.paragraphs[1] = paragraph("Five survived in the light group.", ["A0-101"])
    split = s.Edits(changes=[m.Change(paragraph=2, replacement=[
        paragraph("The group had 10 trees.", ["A0"]), paragraph("Five survived.", ["A1"])
    ])], reason="Separate the initial population from its outcome.")
    result, calls, _ = run(
        answer(initial), adjust(2, ["A0-100"]), s.Links(changes=[]), split,
        checked("partial"), covered(), chat=True, full=book, anchors=anchors,
        guidance=preferences("Keep the groups distinct."),
    )
    assert [c.role for c in calls] == ["write", "links", "links", "correct", "review", "coverage"]
    assert all("Keep the groups distinct." not in calls[i].prompt for i in (1, 2, 4))
    assert result.decision == "partial" and result.shown == calls[4].reviewed
    assert result.shown.labels == (("A0",), ("A0",), ("A1",), ("A2",))
    assert result.shown.presentation.units[0].text == initial.paragraphs[0].text
    assert result.shown.presentation.units[-1].text == initial.paragraphs[-1].text


def test_local_editor_has_one_opportunity_no_access_to_other_paragraphs_and_no_approval():
    initial = sample()
    initial.paragraphs[1] = paragraph("Five survived.", ["A0", "A4"])
    failed = [s.Links(changes=[])] * 2
    start = [answer(initial), *failed]
    for tail in (
        [change(1, "Alter another paragraph.")],
        [change(), checked("withhold")],
        [change(refs=["A1", "A5"]), *failed],
    ):
        result, calls, _ = run(*start, *tail, chat=True)
        assert "No replacement was proposed" in calls[2].prompt
        assert not result.shown and sum(c.role == "correct" for c in calls) == 1


def test_after_scientific_revision_the_new_page_labels_still_require_fresh_approval():
    result, calls, events = run(
        answer(), checked("revise", [issue()]), structural(change(refs=["A1-2"])), checked("withhold"),
        chat=True,
    )
    assert not result.shown and [c.role for c in calls] == ["write", "review", "correct", "review"]
    assert calls[-1].reviewed.labels[1] == ("A1", "A2")
    assert any(name == "reference_split" for name, _ in events)


def test_split_cannot_validate_an_altered_page_or_untrue_calculation():
    book, anchors = fixture()
    key = "id-experiment-2"
    anchors[key] = anchors[key].model_copy(update={"page_index": 0})
    with pytest.raises(ValueError, match="citation address changed"):
        run(answer(draft("A0-2")), full=book, anchors=anchors, chat=True)
    cal = example_calculation().model_copy(update={"expression": "x2/x1"})
    incorrect = s.Derivation(paragraph=1, calculation=cal)
    candidate = r.Draft(paragraphs=[paragraph("5 out of 10 gives 50%.", ["A0-2"])])
    result, calls, _ = run(
        answer(candidate), checked(proofs=[incorrect]), checked(technical=(1,)),
        structural(change(1, text="Five survived.", refs=["A1"])), checked(), chat=True,
    )
    assert result.shown and "50%" not in result.shown.text
    assert [c.role for c in calls] == ["write", "review", "review", "correct", "review"]
    with pytest.raises(ValueError):
        run(answer(candidate), full=replace(book, text=book.text + "changed"), anchors=anchors, chat=True)
