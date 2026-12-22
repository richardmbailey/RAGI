"""Exercise the complete decision path with deterministic, invented scientific proposals."""

import pytest

from super_rag.retrieval.direct_scientific_answers import curation as c
from super_rag.retrieval.direct_scientific_answers import decisions as d
from super_rag.retrieval.direct_scientific_answers import manuscript as m
from super_rag.retrieval.direct_scientific_answers import reading as r
from super_rag.retrieval.direct_scientific_answers import science as s
from super_rag.retrieval.direct_scientific_answers import sentence_edits

from .test_super_rag_text_manuscript import example_calculation, fixture, paragraph, sample


def answer(candidate=None, request=None):
    return s.Draft(paragraphs=(candidate or sample()).paragraphs, request=request)


def issue(index=2, kind="support"):
    return s.Issue(
        paragraph=index, kind=kind, consequence="Different group", correction="Correct the group"
    )


def opinion(decision="complete", issues=(), *, need=None, proofs=()):
    return s.Review(
        decision=decision,
        judgement="The reported outcomes concern separate groups.",
        issues=list(issues),
        calculations=list(proofs),
        request=need,
    )


def scoped(review, *paragraphs):
    """Explicitly permit the structural rewrites in these proof-transfer tests."""
    return s.ScopedReview(
        **review.model_dump(),
        targets=[sentence_edits.Target(
            paragraph=i, sentences=None, remove=[],
            reason="Review the structure and support of this entire paragraph.",
        ) for i in paragraphs],
    )


def structural(edits):
    return sentence_edits.Proposal(
        request=[], reason=edits.reason,
        changes=[sentence_edits.Patch(
            paragraph=c.paragraph, edits=[], add=[], remove=[], restructure=c.replacement,
        ) for c in edits.changes],
    )


def checked(decision="complete", issues=(), *, need=None, proofs=(), technical=()):
    """Permission for the whole-paragraph operations in the original transcripts."""
    targets = {i.paragraph for i in issues if i.kind not in ("optional", "limitation")}
    return scoped(opinion(decision, issues, need=need, proofs=proofs), *sorted(targets | set(technical)))


def change(index=2, text="Five of them survived.", refs=("A1",)):
    return s.Edits(
        changes=[m.Change(paragraph=index, replacement=[paragraph(text, refs)])],
        reason="Limit to observed trees",
    )


def adjust(index=2, refs=("A1",)):
    return s.Links(changes=[m.References(paragraph=index, references=list(refs))])


def need(article="A", question="How many died?"):
    return s.Need(article=article, question=question, importance="Is a percentage justified?")


@pytest.mark.parametrize("article", ["B", "all"])
def test_rereading_a_search_selection_keeps_its_limits_and_original_letters(article):
    full, _ = fixture()
    selected = r.reading(tuple(x for k, x in full.index.items() if k != "B1"), selected=True)
    task = s.reread("How many?", selected, need(article))
    expected = {k for k in selected.index if article == "all" or k.startswith(article)}
    assert set(task.book.index) == expected
    assert all(task.book.index[k] == full.index[k] for k in expected)
    assert "all eligible text of the requested" not in task.prompt
    assert r.SEARCH_NOTE in task.prompt
    assert "Other passages may be missing" in task.prompt
    ordinary = s.reread("How many?", full, need(article))
    assert "all eligible text of the requested" in ordinary.prompt
    assert r.SEARCH_NOTE not in ordinary.prompt


def find(*loc):
    return c.Selection(groups=[c.Group(why="Check the original count", locations=list(loc))])


def run(*outputs, first=None, book=None, full=None, anchors=None, guidance=None, chat=False, local=None):
    calls = []
    events = []
    if not full:
        full, anchors = fixture()

    def invoke(step):
        calls.append(step)
        result = outputs[len(calls) - 1]
        if isinstance(result, Exception):
            raise result
        return result

    result = d.decide(
        "How many?",
        full,
        book or full,
        anchors,
        invoke,
        lambda name, row: events.append((name, row)),
        first=first,
        guidance=guidance,
        full_text_chat=chat,
        local=local,
    )
    assert len(outputs) == len(calls)
    return result, calls, events


def preferences(text):
    return s.Guidance("topic", 1, "sha256:" + "b" * 64, (("scope", text),))


def covered():
    return s.Coverage(checks=[s.Attention(section="scope", status="discussed")], addition=None)


def test_search_requests_keep_letters_and_locations_and_guidance_stays_with_the_writer():
    original, anchors = fixture()
    start = r.reading(tuple(x for key, x in original.index.items() if key not in {"A3", "B2", "B3"}),
                      selected=True)
    final = r.reading(tuple(original.index.values()), selected=True)
    first = {x.source: anchors[x.source] for x in start.index.values()}
    trace = []
    requests = [need(), need("B", "What was the comparison?"), need("all", "Which species?")]

    def expand(needs, by):
        trace.append((needs, by))
        return final, anchors

    local = d.LocalSearch(
        lambda: ({"A": 0, "B": 0}, 10) if trace else ({"A": 1, "B": 2}, 10), expand,
    )
    extra = "Consider the role of shading."
    result, calls, events = run(
        s.Gaps(needs=[need("Z"), need("A", "   "), need("A", "How many?"),
                      need("B", "q" * 501), need(), need("A", " How  many DIED? "),
                      *requests, need("all", "A fourth request?")]),
        answer(), checked(), covered(), full=start, anchors=first, guidance=preferences(extra),
        chat=True, local=local,
    )
    assert trace == [(tuple(requests), "reader")]
    assert result.shown and result.decision == "complete"
    assert [call.role for call in calls] == ["gaps", "write", "review", "coverage"]
    assert [extra in call.prompt for call in calls] == [False, True, False, True]
    assert calls[0].book == start
    assert all(c.book == final for c in calls[1:])
    assert "Which species?" in calls[1].prompt and "Which species?" not in calls[2].prompt
    for task in calls[1:3]:
        assert "methods and results" in task.prompt and "abstract alone" in task.prompt
    assert "abstract alone" not in calls[0].prompt
    assert [e["new_locations"] for k, e in events if k == "follow_up"] == [["A3", "B2-3"]]


def test_a_search_cannot_reassign_an_existing_citation_even_with_a_valid_new_reading():
    original, anchors = fixture()
    first = r.reading(tuple(original.index.values()), selected=True)
    changed = dict(anchors)
    changed["id-experiment-0"] = anchors["id-test-0"]
    local = d.LocalSearch(lambda: ({"A": 1}, 0), lambda *_: (first, changed))
    with pytest.raises(ValueError, match="cannot replace"):
        run(s.Gaps(needs=[need()]), full=first, anchors=anchors, local=local, chat=True)


def test_writer_and_reviewer_can_check_separate_gaps_before_approval():
    original, locations = fixture()
    remaining = {"A3", "B3"}

    def selected():
        lines = tuple(x for k, x in original.index.items() if k not in remaining)
        return r.reading(lines, selected=True), {x.source: locations[x.source] for x in lines}

    def expand(needs, by):
        request, = needs
        assert request.article == ("A" if by == "writer" else "B")
        remaining.remove(request.article + "3")
        return selected()

    local = d.LocalSearch(
        lambda: ({k: int(k + "3" in remaining) for k in ("A", "B")}, 0), expand,
    )
    start, first = selected()
    result, calls, events = run(
        s.Gaps(needs=[]), answer(request=need("A", "What did the experiment count?")),
        checked(need=need("B", "What was counted in the second study?")),
        checked("revise", [issue(1)]), structural(change(1, "There were 10 trees.", ("A0",))),
        checked("partial"), full=start, anchors=first, chat=True, local=local,
    )
    assert result.decision == "partial" and result.shown == calls[-1].reviewed
    assert [c.role for c in calls] == ["gaps", "write", "review", "review", "correct", "review"]
    assert [v["by"] for k, v in events if k == "follow_up"] == ["writer", "reviewer"]
    assert "A3" in calls[2].book.index and "B3" not in calls[2].book.index
    assert all(c.book.index == original.index for c in calls[3:])
    assert calls[2].reviewed == calls[3].reviewed != result.shown


@pytest.mark.parametrize("guided", [False, True])
def test_chat_answers_the_question_at_both_ends_and_keeps_review_independent(guided):
    notes = preferences("Use the specialist's terminology.") if guided else None
    result, steps, _ = run(
        answer(), checked("revise", [issue(1)]), structural(change(1)), checked("partial"),
        *([covered()] if guided else []), guidance=notes, chat=True,
    )
    assert result.shown and result.decision == "partial"
    writer, review, editor, final_review = steps[:4]
    assert "first sentence" in writer.prompt and "final paragraph" in writer.prompt
    assert "one paragraph" in writer.prompt and "own supporting" in writer.prompt
    assert "first sentence alone" in writer.prompt and "what the findings mean together" in writer.prompt
    for task in (writer, editor):
        assert "Use separate paragraphs for distinct points." not in task.prompt
        assert "each answer the whole question" in task.prompt
        assert "a few sentences" in task.prompt and "background" in task.prompt
        assert "direction of change" in task.prompt
        assert "abstract alone" not in task.prompt
        assert "Split a long point if helpful." not in task.prompt
    for task in (review, final_review):
        assert "opening and conclusion" in task.prompt and "optional" in task.prompt
        assert "in isolation" in task.prompt
        assert "supporting detail in the body" in task.prompt
        assert "coverage across the whole answer" in task.prompt
        assert "specific error, unsupported claim or missing answer" in task.prompt
        assert "Additional detail, repetition and stylistic preferences are optional." in task.prompt
        assert "reassess the whole displayed answer" in task.prompt
        assert "specialist's terminology" not in task.prompt
    assert "opening or conclusion" in editor.prompt
    assert final_review.reviewed == result.shown
    assert all(call.fingerprint == call.identity() for call in steps)

    # Registered study prompts remain reproducible.
    _, original, _ = run(answer(), opinion("revise", [issue()]), change(), opinion())
    assert "Use separate paragraphs for distinct points." in original[0].prompt
    assert "Split a long point if helpful." in original[2].prompt
    assert all("first sentence" not in call.prompt for call in original)
    assert all("opening and conclusion" not in call.prompt for call in original)
    assert all("opening or conclusion" not in call.prompt for call in original)
    assert all("direction of change" not in call.prompt for call in original)


def test_guidance_insertion_keeps_conclusion_citations_and_arithmetic_together():
    opening = paragraph("The light group comprised 10 trees.", ["A0"])
    closing = paragraph("5 out of 10 gives 50%.", ["A0", "A2"])
    proof = s.Derivation(paragraph=2, calculation=example_calculation())
    addition = s.Coverage(
        checks=[s.Attention(section="scope", status="omitted")],
        addition=paragraph("The other group also comprised 10 trees.", ["B0"]),
    )
    result, calls, events = run(
        answer(r.Draft(paragraphs=[opening, closing])), checked(proofs=[proof]),
        addition, opinion(), covered(), guidance=preferences("Consider the other group."), chat=True,
    )
    assert result.shown and result.shown.text.split("\n\n") == [
        opening.text, addition.addition.text, closing.text,
    ]
    assert "before the concluding paragraph" in calls[2].prompt
    assert calls[3].reviewed == result.shown
    assert result.shown.checking()["links"] == [
        {"1": ["A0"]}, {"2": ["B0"]}, {"1": ["A0"], "3": ["A2"]},
    ]
    # Even if the second reviewer omits the derivation it must still be checked.
    last = [row for name, row in events if name == "mechanical"][-1]
    assert last["proofs"] == {3: [proof.calculation.model_dump()]}
    assert not last["problems"]


def test_unsound_guidance_insertion_leaves_original_conclusion_approved():
    addition = s.Coverage(
        checks=[s.Attention(section="scope", status="omitted")],
        addition=paragraph("Some survived.", ["B1"]),
    )
    result, steps, _ = run(
        answer(), checked(), addition, opinion("revise", [issue(3)]),
        guidance=preferences("Consider the other group."), chat=True,
    )
    assert steps[3].reviewed.text.split("\n\n")[-1] == sample().paragraphs[-1].text
    assert result.shown == steps[1].reviewed and "Some survived." not in result.shown.text


def test_approval_does_not_turn_a_preferred_number_into_a_reported_observation():
    draft = sample()
    draft.paragraphs[1] = paragraph("There were 9,791 survivors.", ["A1"])
    final, calls, events = run(
        answer(draft), opinion(), change(), opinion(), covered(),
        guidance=preferences("Assume 9.791 \u00d7 10³ survived."),
    )
    assert [c.role for c in calls] == ["write", "review", "correct", "review", "coverage"]
    assert final.shown and "9,791" not in final.shown.text
    assert set(next(row["problems"] for name, row in events if name == "mechanical")) == {2}


def test_a_repeated_number_still_needs_support_in_its_own_paragraph():
    draft = sample()
    draft.paragraphs[1] = paragraph("There were 10 survivors.", ["A1"])
    final, calls, _ = run(
        answer(draft), opinion(), change(), opinion(), covered(),
        guidance=preferences("Count all 10 survivors."),
    )
    assert any(c.role == "correct" for c in calls)
    assert final.shown and "10 survivors" not in final.shown.text
    assert "10 trees" in final.shown.text


def test_matching_preference_allows_genuine_observations_and_checked_derived_results():
    draft = r.Draft(paragraphs=[
        paragraph("5 out of 10 gives 50%.", ["A0", "A2"]),
        paragraph("The number of survivors was 5.", ["A1"]),
    ])
    proof = s.Derivation(paragraph=1, calculation=example_calculation())
    final, calls, _ = run(
        answer(draft), opinion(proofs=[proof]), covered(),
        guidance=preferences("Distinguish 5 and 10 from the suggested 50%."),
    )
    assert [c.role for c in calls] == ["write", "review", "coverage"]
    assert final.shown and "50%" in final.shown.text


def test_useful_partial_ends_after_approval_even_with_optional_opportunities():
    final, calls, _ = run(
        answer(), opinion("partial", [issue(kind="optional"), issue(kind="limitation")])
    )
    assert final.shown and final.decision == "partial"
    assert [x.role for x in calls] == ["write", "review"]
    assert final.shown.checking()["shown"].split("References")[0].startswith("The light group")
    assert final.review == opinion("partial", [issue(kind="optional"), issue(kind="limitation")])


def test_a_claimed_approval_cannot_clear_a_consequential_objection():
    final, calls, _ = run(answer(), opinion("complete", [issue()]), change(), opinion())
    assert final.shown and "Five of them survived." in final.shown.text
    assert [x.role for x in calls] == ["write", "review", "correct", "review"]
    assert "Five survived." in calls[-1].prompt and "Five of them survived." in calls[-1].prompt
    assert calls[1].book == calls[-1].book
    assert "Different group" in calls[-1].prompt


def test_reference_and_scientific_repairs_have_independent_allowances():
    initial = sample()
    initial.paragraphs[1] = paragraph("Five survived.", ["X3"])
    final, calls, events = run(
        adjust(2, ["B77"]),
        adjust(),
        opinion("revise", [issue()]),
        change(refs=["A200"]),
        adjust(2, ["B33"]),
        adjust(),
        opinion("revise", [issue()]),
        change(text="The authors report five survivors."),
        opinion(),
        first=initial,
    )
    assert final.shown and final.shown.text.startswith(initial.paragraphs[0].text)
    assert [x.role for x in calls] == [
        "links",
        "links",
        "review",
        "correct",
        "links",
        "links",
        "review",
        "correct",
        "review",
    ]
    assert initial.paragraphs[1].references == ["X3"]
    assert len([e for e in events if e[0] == "candidate"]) >= 5


def test_only_affected_paragraphs_can_be_touched_and_whole_result_is_reviewed():
    initial = sample()
    final, calls, _ = run(
        opinion("revise", [issue()]),
        change(index=3, text="Smuggled."),
        change(),
        opinion("partial"),
        first=initial,
    )
    assert final.shown and "Smuggled." not in final.shown.text
    assert final.shown.presentation.units[2].text == initial.paragraphs[2].text
    assert all(
        t in calls[-1].prompt for t in ["The light group", "Five of them", "There were 5 seeds."]
    )


def test_past_concerns_follow_the_edited_paragraph_only_to_the_editor():
    old = issue(2).model_copy(update={
        "consequence": "The measurement period is unresolved.",
        "correction": "Old proposed remedy",
    })
    decorative = issue(2, "optional").model_copy(update={"consequence": "Stylistic option"})
    split = s.Edits(
        changes=[m.Change(paragraph=2, replacement=[
            paragraph("The group was exposed to light.", ["A0"]),
            paragraph("Five trees survived.", ["A1"]),
        ])],
        reason="Old editor rationale",
    )
    delete = s.Edits(
        changes=[m.Change(paragraph=1, replacement=[])],
        reason="Remove repetition",
    )
    final, calls, _ = run(
        checked("revise", [old, decorative]), structural(split),
        checked("revise", [issue(1)]), structural(delete),
        checked("revise", [issue(2)]), structural(change(2, "Five of the trees survived.", ["A1"])),
        checked(), first=sample(), chat=True,
    )
    assert final.shown and final.shown == calls[-1].reviewed
    assert [v.role for v in calls] == ["review", "correct"] * 3 + ["review"]
    assert all("earlier_concerns" not in v.prompt for j, v in enumerate(calls) if j != 5)
    second = calls[5].prompt
    assert '"earlier_concerns":{"2":["The measurement period is unresolved."]}' in second
    assert all(t not in second for t in ("Old proposed remedy", "Old editor rationale", "Stylistic option"))
    assert old.consequence not in calls[-1].prompt
    assert calls[5].prompt.endswith(calls[5].book.text)


@pytest.mark.parametrize("chat", [False, True])
def test_earlier_concerns_never_displace_the_current_request_or_source(monkeypatch, chat):
    book, _ = fixture()
    def edit(previous=None):
        return s.correct(
            "What happened?", book, sample(), {2: "Latest concern"}, (),
            full_text_chat=chat, earlier_concerns=previous,
        )
    initial = edit()
    earlier = {2: ("Older concern about an incomplete statement.",)}
    added = edit(earlier)
    assert ("earlier_concerns" in added.prompt) == chat
    assert "Latest concern" in added.prompt and added.prompt.endswith(book.text)
    assert initial.prompt == edit({3: ("Unrelated concern",)}).prompt
    assert initial.prompt == edit({2: ("x" * 6000,)}).prompt
    monkeypatch.setattr(r, "MAX_BYTES", len(initial.prompt.encode()))
    assert initial.prompt == edit(earlier).prompt
    monkeypatch.setattr(r, "MAX_BYTES", len(initial.prompt.encode()) - 1)
    with pytest.raises(r.ReadingCapacityError):
        edit(earlier)


def test_technical_failure_and_an_exhausted_edit_do_not_publish():
    invalid = sample()
    invalid.paragraphs[1] = paragraph("Five survived.", ["C33"])
    final, _, _ = run(adjust(2, ["B33"]), adjust(2, ["C99"]), first=invalid)
    assert final.shown is None and "reference" in final.reason
    final, _, _ = run(
        opinion("revise", [issue()]),
        change(),
        opinion("revise", [issue()]),
        change(text="In the other group."),
        opinion("revise", [issue()]),
        first=sample(),
    )
    assert final.shown is None and "correction" in final.reason


def test_review_authorises_exact_arithmetic_with_cited_operands():
    initial = r.Draft(paragraphs=[paragraph("5 out of 10 gives 50%.", ["A0", "A2"])])
    cal = example_calculation()
    bad = s.Derivation(paragraph=1, calculation=cal.model_copy(update={"expression": "x2/x1"}))
    good = s.Derivation(paragraph=1, calculation=cal)
    final, steps, _ = run(opinion(proofs=[bad]), opinion(proofs=[good]), first=initial)
    assert final.shown and final.shown.text == "5 out of 10 gives 50%."
    assert [x.role for x in steps] == ["review", "review"]
    assert "arithmetic" in steps[1].prompt


def test_numerical_failure_cannot_be_erased_by_an_approval_without_a_proof():
    bad = r.Draft(paragraphs=[paragraph("5 - 2 = 9.", ["A0", "A2"])])
    final, _, _ = run(
        opinion(),
        change(index=1, text="They reported 8 - 1 = 9."),
        opinion(),
        change(index=1, text="They reported 2 - 1 = 9."),
        opinion(),
        first=bad,
    )
    assert final.shown is None


def test_readers_can_resolve_a_need_in_the_same_paper_or_a_different_paper():
    full, anchors = fixture()
    start = s.subset(full, {"A0", "A1", "A2", "B2"})
    final, steps, events = run(
        answer(request=need()),
        find("A0", "A3"),
        opinion("revise", [issue()], need=need("B", "Which comparison?")),
        find("B0-1"),
        opinion("revise", [issue()]),
        change(),
        opinion("partial"),
        book=start,
        full=full,
        anchors=anchors,
    )
    assert final.shown and [x.role for x in steps] == [
        "write",
        "read",
        "review",
        "read",
        "review",
        "correct",
        "review",
    ]
    assert list(steps[-1].book.index) == ["A0", "A1", "A2", "B2", "A3", "B0", "B1"]
    assert all(step.book.text.startswith(start.text) for step in steps if step.role != "read")
    assert any(name == "reread" and data.get("added") == ["A3"] for name, data in events)
    assert "How many died?" in steps[-1].prompt


def test_repeated_question_or_unknown_article_does_not_trigger_unbounded_access():
    final, calls, events = run(
        answer(request=need()),
        c.Selection(groups=[]),
        opinion("revise", [issue()], need=need()),
        change(),
        opinion("partial", need=need()),
        opinion("partial"),
    )
    assert sum(x.role == "read" for x in calls) == 1 and final.shown
    assert any("repeat" in str(v) for k, v in events if k == "reread")
    final, calls, _ = run(answer(request=need("../bad")), opinion("partial"))
    assert final.shown and all(x.role != "read" for x in calls)


def test_do_not_claim_a_need_is_met_with_a_foreign_or_malformed_selection():
    final, calls, events = run(answer(request=need("A")), find("B1"), opinion("partial"))
    assert final.shown and "unresolved" in calls[-1].prompt.lower()
    assert any("unresolved" in str(payload) for name, payload in events if name == "reread")


def test_no_answer_without_a_source_bound_review_or_after_an_interruption():
    for failure in [RuntimeError("cancelled"), PermissionError("changed scope"), TimeoutError()]:
        with pytest.raises(type(failure)):
            run(answer(), failure)
    with pytest.raises(ValueError):
        run(answer(), answer())
    with pytest.raises(ValueError):
        run(opinion(), book=fixture(7)[0], first=sample())


def test_unknown_request_cannot_become_its_own_authorisation():
    final, calls, _ = run(answer(), opinion("complete", need=need("Z")), opinion("partial"))
    assert final.shown and final.decision == "partial"
    assert "unresolved" in calls[-1].prompt


def test_incorrect_proof_cannot_disappear_between_reviews_of_identical_text():
    draft = r.Draft(paragraphs=[paragraph("5 out of 10 gives 60%.", ["A0", "A2"])])
    bad = s.Derivation(
        paragraph=1, calculation=example_calculation().model_copy(update={"result": "60"})
    )
    final, calls, _ = run(
        opinion(proofs=[bad]),
        opinion(),
        change(index=1, text="The count was 10 trees.", refs=["A0"]),
        opinion("partial"),
        first=draft,
    )
    assert final.shown and "60%" not in final.shown.text
    assert calls[2].role == "correct" and "calculation" in calls[2].prompt


def test_chat_can_drop_an_unverified_extra_ratio_but_keeps_the_supported_answer():
    draft = sample()
    draft.paragraphs[0] = paragraph("Five trees survived in the light group.", ["A0-1"])
    draft.paragraphs[1] = paragraph("5 out of 10 gives 50%.", ["A0-1"])
    draft.paragraphs[2] = paragraph("Five survived among the ten trees studied.", ["A0-1"])
    # The proposed operand points at a different group, outside this paragraph.
    bad = s.Derivation(paragraph=2, calculation=example_calculation())
    final, calls, _ = run(
        answer(draft), checked(proofs=[bad]), checked(proofs=[bad], technical=(2,)),
        structural(change(2, "The light group comprised 10 trees.", ["A0"])), checked(), chat=True,
    )
    assert [c.role for c in calls] == ["write", "review", "review", "correct", "review"]
    assert "a further calculation" in calls[0].prompt
    assert "optional calculation" in calls[3].prompt and "Verify" in calls[3].prompt
    assert "do not recommend keeping" in calls[2].prompt
    assert "takes priority over a suggestion" in calls[3].prompt
    assert all("takes priority over a suggestion" not in task.prompt for task in calls if task.role != "correct")
    assert final.shown and final.shown == calls[-1].reviewed
    assert final.shown.text.split("\n\n") == [
        draft.paragraphs[0].text, "The light group comprised 10 trees.", draft.paragraphs[2].text,
    ]
    assert final.shown.labels == (("A0", "A1"), ("A0",), ("A0", "A1"))


def test_raw_display_error_can_be_fixed_locally():
    draft = sample()
    draft.paragraphs[1] = paragraph("  A paragraph. ", ["A0"])
    final, calls, _ = run(change(), opinion(), first=draft)
    assert final.shown and [t.role for t in calls] == ["correct", "review"]
    assert final.shown.presentation.units[0].text == draft.paragraphs[0].text
    assert final.shown.presentation.units[2].text == draft.paragraphs[2].text


def test_each_next_problem_receives_its_own_allowance_but_resource_limit_still_applies(monkeypatch):
    monkeypatch.setattr(d, "MAX_CALLS", 5)
    final, steps, _ = run(
        answer(),
        opinion("revise", [issue()]),
        change(),
        opinion("revise", [issue(1)]),
        change(index=1),
    )
    assert not final.shown and "allowance" in final.reason and len(steps) == 5


def test_same_manuscript_cannot_cycle_even_with_different_review_comments():
    final, calls, _ = run(
        answer(),
        opinion("revise", [issue()]),
        change(),
        opinion("revise", [issue(kind="misleading")]),
        change(text="Five survived.", refs=["A0-1", "B2"]),
    )
    assert len(calls) == 5 and not final.shown and "repeat" in final.reason


@pytest.mark.parametrize("branch", ["reread", "unknown", "bad issue"])
def test_failed_calculation_is_recorded_even_on_an_interrupted_review(branch):
    initial = r.Draft(paragraphs=[paragraph("5 out of 10 gives 60%.", ["A0", "A2"])])
    bad = s.Derivation(
        paragraph=1, calculation=example_calculation().model_copy(update={"result": "60"})
    )
    first = opinion(
        need=need() if branch == "reread" else need("Z") if branch == "unknown" else None,
        issues=[issue(100)] if branch == "bad issue" else [],
        proofs=[bad],
    )
    steps = [first]
    if branch == "reread":
        steps.append(c.Selection(groups=[]))
    final, _, _ = run(
        *steps,
        opinion(),
        change(index=1, text="There were 10 trees.", refs=["A0"]),
        opinion("partial"),
        first=initial,
    )
    assert final.shown and "60%" not in final.shown.text


@pytest.mark.parametrize("extra", ["", " Indeed."])
def test_prior_correct_arithmetic_depends_on_the_citations_used_after_revision(extra):
    text = "5 out of 10 gives 50%."
    initial = r.Draft(paragraphs=[paragraph(text, ["A0", "A2"])])
    good = s.Derivation(paragraph=1, calculation=example_calculation())
    final, calls, _ = run(
        opinion("revise", [issue(1)], proofs=[good]),
        change(index=1, text=text + extra, refs=["A1"]),
        opinion(),
        change(index=1, text="The count was 10 trees.", refs=["A0"]),
        opinion("partial"),
        first=initial,
    )
    assert final.shown and final.shown.text == "The count was 10 trees."
    assert calls[-2].role == "correct"


def test_withhold_without_a_supported_remedy_cannot_be_replaced_by_an_arithmetic_retry():
    initial = r.Draft(paragraphs=[paragraph("5 out of 10 gives 60%.", ["A0", "A2"])])
    bad = s.Derivation(
        paragraph=1, calculation=example_calculation().model_copy(update={"result": "60"})
    )
    final, _, _ = run(opinion("withhold", proofs=[bad]), first=initial)
    assert final.shown is None


def test_duplicate_prose_does_not_transfer_support_between_paragraphs():
    text = "5 out of 10 gives 50%."
    initial = r.Draft(paragraphs=[paragraph(text, ["A1"]), paragraph(text, ["A0", "A2"])])
    both = [s.Derivation(paragraph=i, calculation=example_calculation()) for i in (1, 2)]
    result, calls, _ = run(
        opinion(proofs=both),
        opinion(),
        change(index=1, text="Five of them survived.", refs=["A1"]),
        opinion(),
        first=initial,
    )
    assert result.shown and result.shown.text.count("50%") == 1 and calls[2].role == "correct"


@pytest.mark.parametrize("revisit", [False, True])
def test_reject_unchanged_manuscript_with_reordered_sources_even_after_rereading(revisit):
    steps = [opinion(need=need()), find("A3")] if revisit else []
    result, calls, _ = run(
        *steps,
        opinion("revise", [issue()]),
        change(),
        opinion("revise", [issue()]),
        change(text="Five survived.", refs=["B2", "A0-1"]),
        first=sample(),
    )
    assert not result.shown and len(calls) == 4 + len(steps)


@pytest.mark.parametrize(
    "variant", ["spacing", "terminator", "shorten", "split", "merge", "equivalent"]
)
def test_checked_claim_surviving_a_local_edit_keeps_its_proof(variant):
    text = "5 out of 10 gives 60%."
    initial = r.Draft(
        paragraphs=[paragraph(text + " Other.", ["A0", "A2"]), paragraph("Closing.", ["A1"])]
    )
    bad = s.Derivation(
        paragraph=1, calculation=example_calculation().model_copy(update={"result": "60"})
    )
    revised = {
        "spacing": text.replace("out", "out  "),
        "terminator": text[:-1] + "!",
        "shorten": text,
        "split": text,
        "merge": "Closing. " + text,
        "equivalent": text.replace("60%", "60.0 %"),
    }[variant]
    corrections = [paragraph(revised, ["A0", "A2"])]
    if variant == "split":
        corrections.append(paragraph("Other.", ["A0"]))
    edits = [m.Change(paragraph=1, replacement=corrections)]
    if variant == "merge":
        edits = [
            m.Change(paragraph=1, replacement=[]),
            m.Change(paragraph=2, replacement=corrections),
        ]
    result, steps, _ = run(
        opinion(proofs=[bad]),
        opinion("revise", [issue(1), issue(2)], proofs=[bad]),
        s.Edits(changes=edits, reason="clarify"),
        opinion(),
        change(index=1, text="The count was 10 trees.", refs=["A0"]),
        opinion(),
        first=initial,
    )
    assert result.shown and "60" not in result.shown.text and len(steps) == 6


@pytest.mark.parametrize("action", ["repeat", "missing", "malformed", "nothing"])
def test_no_implicit_overturn_of_withhold(action):
    steps = [answer(request=need()), find("A0")] if action == "repeat" else [answer()]
    steps.append(
        opinion(
            "withhold",
            [issue(99 if action == "malformed" else 1)],
            need=need("Z" if action == "missing" else "A"),
        )
    )
    if action in {"malformed", "nothing"}:
        steps.append(c.Selection(groups=[]))
    result, _, _ = run(*steps)
    assert result.shown is None


def test_same_value_from_different_groups_stays_local_through_joint_edits():
    original = r.Draft(
        paragraphs=[paragraph(f"5 out of 10 gives 50% in {x}.", [x + "0", x + "2"]) for x in "AB"]
    )
    proofs = []
    for i, x in enumerate("AB", 1):
        base = example_calculation()
        c1 = base.model_copy(
            update={
                "inputs": tuple(
                    y.model_copy(update={"source": x + y.source[1:]}) for y in base.inputs
                )
            }
        )
        proofs.append(s.Derivation(paragraph=i, calculation=c1))
    edited = s.Edits(
        changes=[
            m.Change(paragraph=i, replacement=[paragraph("Result. " + orig.text, orig.references)])
            for i, orig in enumerate(original.paragraphs, 1)
        ],
        reason="Label",
    )
    final, calls, events = run(
        opinion("revise", [issue(1), issue(2)], proofs=proofs),
        edited,
        opinion(proofs=proofs),
        first=original,
    )
    assert final.shown and len(calls) == 3
    assert all(
        len(proof) == 1
        for name, row in events
        if name == "mechanical"
        for proof in row["proofs"].values()
    )


def test_proofs_do_not_multiply_after_repeated_edits_with_shared_numeric_results():
    full, anchors = fixture()
    session = d._Question("How many?", full, full, anchors, lambda _: opinion(), lambda *a: None)
    initial = r.Draft(
        paragraphs=[paragraph(f"Test {i} gives 50%.", ["A0", "A2"]) for i in range(1, 5)]
    )
    session.pending = {i: (example_calculation(),) for i in range(1, 5)}
    for n in range(1, 9):
        changes = s.Edits(
            changes=[
                m.Change(
                    paragraph=i,
                    replacement=[paragraph(f"Group {i}, reading {n}, gives 50%.", ["A0", "A2"])],
                )
                for i in range(1, 5)
            ],
            reason="Change all",
        )
        initial = session.apply(initial, changes, {1, 2, 3, 4})
        assert sum(len(v) for v in session.pending.values()) == 4


@pytest.mark.parametrize("own", ["Survival was 50%.", "5 out of 10 gives 50%."])
def test_copied_or_moved_arithmetic_needs_support_where_it_is_now_displayed(own):
    original = "5 out of 10 gives 50%."
    initial = r.Draft(
        paragraphs=[paragraph(original, ["A0", "A2"]), paragraph("Other detail.", ["A1"])]
    )
    good = s.Derivation(paragraph=1, calculation=example_calculation())
    changes = [m.Change(paragraph=2, replacement=[paragraph("Other detail. " + original, ["A1"])])]
    if own != original:
        changes.append(m.Change(paragraph=1, replacement=[paragraph(own, ["A0", "A2"])]))
    final, calls, _ = run(
        opinion("revise", [issue(1), issue(2)], proofs=[good]),
        s.Edits(changes=changes, reason="Move calculation"),
        opinion(),
        change(index=2, text="Another detail.", refs=["A1"]),
        opinion("partial"),
        first=initial,
    )
    assert final.shown and final.shown.text.count("50%") == 1
    assert calls[-2].role == "correct"


def test_reader_distinguishes_a_fresh_check_from_obtaining_more_text():
    full, anchors = fixture()
    initial = s.subset(full, {"A0", "A1", "A2", "B2"})
    _, calls, events = run(
        answer(request=need()),
        find("A0", "A3"),
        opinion("partial"),
        full=full,
        anchors=anchors,
        book=initial,
    )
    assert '"available_beyond_this_reading":{"A":1,"B":3}' in calls[0].prompt
    assert '"available_beyond_this_reading":{"A":0,"B":3}' in calls[-1].prompt
    assert "all eligible text of the requested" in calls[1].prompt
    assert "another extraction" in calls[0].prompt
    final, calls, events = run(answer(request=need()), find("A0"), opinion("partial"))
    assert final.shown
    assert '"available_beyond_this_reading":{"A":0,"B":0}' in calls[-1].prompt
    assert '"new_lines":0' in calls[-1].prompt
    assert '"previously_supplied":1' in calls[-1].prompt
    assert '"rereadings_left":1' in calls[-1].prompt
    assert "Check the original count" in calls[-1].prompt
    assert any(k == "reread" and data.get("new_lines") == 0 for k, data in events)


@pytest.mark.parametrize(
    "field,wrong",
    [
        ("article", "B"),
        ("article", "all"),
        ("question", "Which trees?"),
        ("importance", "Check something else."),
    ],
)
def test_focused_request_cannot_be_exchanged_for_a_different_valid_request(
    monkeypatch, field, wrong
):
    full, anchors = fixture()
    calls = []
    reader = s.reread

    def substitute(q, book, request):
        return reader(q, book, request.model_copy(update={field: wrong}))

    def invoke(task):
        calls.append(task.role)
        return find("A0")

    monkeypatch.setattr(s, "reread", substitute)
    question = d._Question("How many?", full, full, anchors, invoke, lambda *_: None)
    with pytest.raises(ValueError, match="focused request"):
        question.investigate(need(), "writer")
    assert calls == []


@pytest.mark.parametrize("remaining,count", [(6, 2), (5, 1), (4, 1), (3, 0), (2, 0), (1, 0)])
def test_capacity_includes_a_call_to_request_each_new_reading(remaining, count):
    full, anchors = fixture()
    q = d._Question(
        "How many?",
        full,
        full,
        anchors,
        lambda _: None,
        lambda *_: None,
        calls=d.MAX_CALLS - remaining,
    )
    assert q.context()[0]["rereadings_left"] == count


def test_chat_rechecks_the_replaced_text_without_inheriting_a_proposed_conclusion():
    objection = issue().model_copy(update={"correction": "Require a second winter survey"})
    first = checked("revise", [objection]).model_copy(update={"judgement": "It must be a seasonal effect"})
    edit = structural(change()).model_copy(update={"reason": "The editor is convinced by the seasonal effect"})
    final, calls, events = run(answer(), first, edit, checked(), chat=True)
    assert [call.role for call in calls] == ["write", "review", "correct", "review"]
    proposed, reviewed = calls[2:]
    assert objection.correction in proposed.prompt and objection.consequence in proposed.prompt
    assert all(t not in reviewed.prompt for t in (edit.reason, objection.correction, first.judgement))
    assert "Five survived." in reviewed.prompt and "Five of them survived." in reviewed.prompt
    assert final.shown == reviewed.reviewed and reviewed.book == calls[1].book
    assert final.shown.labels[1] == ("A1",)
    assert any(event == "edit" and record["response"]["reason"] == edit.reason for event, record in events)


def test_chat_review_checks_each_paragraph_and_editor_keeps_unaffected_support():
    final, calls, _ = run(
        answer(), checked("revise", [issue(2)]), structural(change()), checked("partial"), chat=True,
    )
    writer, review, editor, second = calls
    assert final.shown == second.reviewed
    for task in (writer, editor):
        assert "what the comparison would have been" in task.prompt
        assert "before and after" in task.prompt
        assert "Count both endpoints" in task.prompt
        assert "takes priority over a suggestion" not in task.prompt
    for task in (review, second):
        assert "one brief finding for each paragraph" in task.prompt
        assert "Verify the proposed repair" in task.prompt
        assert "Check the opening and conclusion" in task.prompt
        assert task.prompt.count("one brief finding for each paragraph") == 1
    assert "original references remain attached automatically" in editor.prompt
    assert "Check the support for every remaining clause" in editor.prompt
    assert "Copy the existing ranges" not in second.prompt
    _, study, _ = run(answer(), opinion("revise", [issue(2)]), change(), opinion())
    for task in study:
        assert "one brief finding for each paragraph" not in task.prompt
        assert "Copy the existing ranges" not in task.prompt
        assert "what the comparison would have been" not in task.prompt


def test_independent_review_remains_free_to_object_to_an_unchanged_paragraph():
    final, calls, _ = run(
        answer(), checked("revise", [issue()]), structural(change()),
        checked("complete", [issue(1, "misleading")]),
        structural(change(1, "The group included 10 trees.", ("A0",))), checked("partial"), chat=True,
    )
    assert [task.role for task in calls] == ["write", "review", "correct", "review", "correct", "review"]
    assert final.shown and final.shown == calls[-1].reviewed and final.decision == "partial"
    assert calls[1].reviewed.labels[0] == calls[3].reviewed.labels[0]
    assert final.shown.presentation.units[0].text == "The group included 10 trees."


def test_next_review_can_compare_original_and_revised_support_for_the_same_words():
    final, calls, _ = run(
        answer(), checked("revise", [issue()]), structural(change(text="Five survived.", refs=("A0-1",))),
        checked(), chat=True,
    )
    assert final.shown and calls[-1].reviewed == final.shown
    assert calls[1].reviewed.labels[1] == ("A0", "A1", "B2")
    assert calls[-1].reviewed.labels[1] == ("A0", "A1")
    assert '"previously_reviewed"' in calls[-1].prompt and '"lines":["A0","A1","B2"]' in calls[-1].prompt


def test_editor_can_see_a_failed_calculation_after_a_different_correction():
    draft = r.Draft(paragraphs=[paragraph("5 out of 10 gives 60%.", ["A0", "A2"])])
    bad = s.Derivation(
        paragraph=1, calculation=example_calculation().model_copy(update={"result": "60"}),
    )
    final, calls, _ = run(
        checked(proofs=[bad]), checked(proofs=[bad], technical=(1,)),
        structural(change(1, "The sample contained 10 trees.", ["A0"])),
        checked("revise", [issue(1)]),
        structural(change(1, "Five trees survived.", ["A1"])),
        checked("partial"), first=draft, chat=True,
    )
    assert final.shown and final.shown.text == "Five trees survived."
    assert '"earlier_concerns"' in calls[-2].prompt
    assert "Previous calculation failed verification" in calls[-2].prompt
    assert "60 %" in calls[-2].prompt
    assert all("Previous calculation failed verification" not in c.prompt for c in calls if c.role == "review")


def test_a_qualified_summary_still_needs_full_review_after_a_pure_link_change():
    result, calls, _ = run(
        answer(), checked("revise", [issue()]), structural(change(text="Five survived.", refs=["A1"])),
        checked("revise", [issue(2, "misleading")]),
        structural(change(text="The count was five.", refs=["A1"])), checked("partial"), chat=True,
    )
    assert result.shown == calls[-1].reviewed
    assert [c.role for c in calls] == ["write", "review", "correct", "review", "correct", "review"]
    assert calls[1].reviewed.text == calls[3].reviewed.text
    assert calls[1].reviewed.labels != calls[3].reviewed.labels
    assert calls[3].reviewed.text != calls[-1].reviewed.text
