"""Only the first scientific review receives suggestions, within the evidence budget."""

import pytest

from super_rag.retrieval.direct_scientific_answers import decisions, reading, science
from super_rag.retrieval.direct_scientific_answers import review_questions as i
from tests.unit.test_super_rag_text_decisions import answer, opinion, scoped
from tests.unit.test_super_rag_text_manuscript import fixture

QUESTION = "How was the control chosen, and could selection change the estimate?"


def part(**values):
    return i.Component(**{
        "question": "How were controls matched?",
        "importance": "essential",
        "reason": "Controls supply the untreated outcome.",
        "search": "reference population matching pre-treatment variables",
        "challenge": "Check imbalance in baseline risk and follow-up time.",
        **values,
    })


def prepared():
    return i.prepare(i.Plan(parts=[part()]), QUESTION)


def test_late_reviewer_gets_only_a_short_ordered_list_of_provisional_questions():
    parts = [part(question=q, importance=priority) for q, priority in [
        ("Supplement?", "supplementary"), ("First?", "important"), ("Second?", "important"),
        ("Third?", "important"), ("Fourth?", "important"), ("Essential?", "essential"),
    ]]
    note = i.prepare(i.Plan(parts=parts), QUESTION).advice()
    assert note and note["provisional_questions"] == ["Essential?", "First?", "Second?", "Third?"]
    assert all(value not in str(note) for value in (part().search, part().reason, part().challenge))
    assert i.prepare(i.Plan(parts=parts[:1]), QUESTION).advice() is None


def test_cannot_use_questions_from_another_answer():
    book, anchors = fixture()
    with pytest.raises(ValueError, match="another question"):
        decisions.decide(
            QUESTION, book, book, anchors, lambda c: answer(), lambda *args: None,
            full_text_chat=True, review_plan=lambda: i.Prepared("Another question", ()),
        )


@pytest.mark.parametrize("reason", ["review allowance", "reading size"])
def test_the_review_can_proceed_when_advice_does_not_fit(monkeypatch, reason):
    book, anchors = fixture()
    real = science.review
    events = []
    calls = []

    def tight(*args, **kwargs):
        review = real(*args, **kwargs)
        if part().question in review.prompt:
            raise reading.ReadingCapacityError("no space for provisional questions")
        return review

    monkeypatch.setattr(science, "review", tight)
    result = decisions.decide(
        QUESTION, book, book, anchors,
        lambda c: calls.append(c) or (answer() if c.role == "write" else scoped(opinion())),
        lambda k, r: events.append((k, r)), full_text_chat=True,
        review_plan=lambda: None if reason == "review allowance" else prepared(),
        request_calls=lambda: pytest.fail("a suggestion may not ask for an extension"),
    )
    assert result.shown == calls[-1].reviewed
    assert [c.role for c in calls] == ["write", "review"]
    assert part().question not in calls[-1].prompt and calls[-1].book == book
    assert [row["reason"] for k, row in events if k == "advice_omitted"] == [reason]
    assert events[-1][1]["calls"] == (2 if reason == "review allowance" else 3)


def test_the_late_list_is_consumed_on_first_review_even_if_target_selection_retries():
    from .test_sentence_corrections import example, patch, proposal, review, target
    from .test_super_rag_text_decisions import issue

    book, anchors = fixture()
    calls = []
    steps = iter([
        answer(example()), review(decision="revise", issues=[issue()]),
        review(target()), proposal(patch()), review(),
    ])
    result = decisions.decide(
        QUESTION, book, book, anchors, lambda call: calls.append(call) or next(steps),
        lambda *args: None, full_text_chat=True,
        review_plan=lambda: prepared(),
    )
    assert result.shown == calls[-1].reviewed
    assert [c.role for c in calls] == ["write", "review", "review", "correct", "review"]
    assert [n for n, c in enumerate(calls) if "provisional_questions" in c.prompt] == [1]
    assert [n for n, c in enumerate(calls) if part().question in c.prompt] == [1]


@pytest.mark.parametrize("field", ["question", "reason", "search", "challenge"])
@pytest.mark.parametrize("value", [" ", "\0", "a" * 501])
def test_malformed_planning_fields_are_not_exposed_to_the_reviewer(field, value):
    with pytest.raises(i.InvalidPlanError):
        i.prepare(i.Plan(parts=[part(**{field: value})]), QUESTION)


def test_limit_suggestions_by_count_and_total_size_before_using_them():
    for items in (
        [part(question=f"Definition {n}?") for n in range(9)],
        [part(question=f"Definition {n}?", challenge="界" * 480) for n in range(8)],
        [part(question="How many?"), part(question="HOW   MANY?")],
    ):
        with pytest.raises(i.InvalidPlanError):
            i.prepare(i.Plan(parts=items), QUESTION)
