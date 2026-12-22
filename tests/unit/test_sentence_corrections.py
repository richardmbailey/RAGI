"""Locality at the boundary between scientific review, the editor and the reader."""

from dataclasses import replace

import pytest

from super_rag.retrieval.direct_scientific_answers import manuscript as m
from super_rag.retrieval.direct_scientific_answers import reading as r
from super_rag.retrieval.direct_scientific_answers import science as s
from super_rag.retrieval.direct_scientific_answers import sentence_edits as se

from .test_super_rag_text_decisions import issue, opinion, run
from .test_super_rag_text_manuscript import fixture, paragraph


def example():
    return r.Draft(
        paragraphs=[
            paragraph("The light group comprised 10 trees.", ["A0"]),
            paragraph(
                "The experiment followed trees.  All survived.\u00a0Five seeds formed the comparison.",
                ["A0-1", "A2"],
            ),
            paragraph("The comparison concerned seeds.", ["B2"]),
        ]
    )


def test_an_editor_cannot_replace_neighbours_for_a_single_sentence_problem():
    # A reply that would have been accepted by the old paragraph editor.
    rewrite = s.Edits(
        changes=[
            m.Change(
                paragraph=2,
                replacement=[
                    paragraph(
                        "All plants were studied. Five survived. The comparison concerned trees.",
                        ["A1"],
                    )
                ],
            )
        ],
        reason="Correct the survival count.",
    )
    with pytest.raises(ValueError, match="unexpected response schema"):
        run(review(target()), rewrite, review(), first=example(), chat=True)


def review(*targets, decision=None, issues=None, proofs=()):
    if issues is None:
        issues = [issue(t.paragraph) for t in targets]
    response = opinion(decision or ("revise" if targets else "complete"), issues, proofs=proofs)
    return s.ScopedReview(**response.model_dump(), targets=list(targets))


def target(n=2, ids=(2,), remove=(), why="Only the survival count is incorrect."):
    return se.Target(
        paragraph=n,
        sentences=list(ids) if ids is not None else None,
        remove=list(remove),
        reason=why,
    )


def patch(n=2, edits=((2, "Five survived."),), add=(), remove=(), restructure=None):
    return se.Patch(
        paragraph=n,
        edits=[se.Replacement(sentence=i, text=t) for i, t in edits],
        add=list(add),
        remove=list(remove),
        restructure=restructure,
    )


def proposal(*changes, request=()):
    return se.Proposal(changes=list(changes), request=list(request), reason="Repair the claim.")


def corrected(draft=None, *, permission=None, change=None):
    original = draft or example()
    positions = se.locate(original)
    book, _ = fixture()
    changes, guard = se.prepare(
        positions,
        book,
        [permission or target()],
        proposal(change or patch()),
    )
    result = m.edit(original, changes, {2})
    record = guard.check(book, original, result)
    assert record["before"] == record["after"] and record["before"].startswith("sha256:")
    return result, guard


def test_sentence_and_line_edits_preserve_all_other_text_and_references():
    draft = example()
    changed, guard = corrected(draft)
    assert changed.paragraphs[0::2] == draft.paragraphs[0::2]
    assert changed.paragraphs[1] == paragraph(
        "The experiment followed trees.  Five survived.\u00a0Five seeds formed the comparison.",
        ["A0-1", "A2"],
    )
    assert "All survived." in draft.paragraphs[1].text
    links, _ = corrected(
        permission=target(ids=(), remove=("A1",)),
        change=patch(edits=(), add=("B1",), remove=("A1",)),
    )
    assert links.paragraphs[1].text == draft.paragraphs[1].text
    assert links.paragraphs[1].references == ["A0", "A2", "B1"]
    book, _ = fixture()
    with pytest.raises(ValueError, match="draft changed"):
        guard.check(book, changed, changed)
    with pytest.raises(ValueError, match="material changed"):
        guard.check(replace(book, fingerprint="stale"), draft, changed)


@pytest.mark.parametrize(
    "i,attr,value",
    [
        (0, "text", "Another change."),
        (
            1,
            "text",
            "The experiment followed trees. Five survived.\u00a0Five seeds formed the comparison.",
        ),
        (
            1,
            "text",
            "The experiment followed trees.  None died.\u00a0Five seeds formed the comparison.",
        ),
        (1, "references", ["A1", "A2"]),
        (1, "references", ["A0-1", "A2", "B1"]),
        (2, "references", ["A2"]),
    ],
)
def test_independent_check_rejects_a_leak_after_splicing(i, attr, value):
    original = example()
    changed, guard = corrected(original)
    changed.paragraphs[i] = changed.paragraphs[i].model_copy(update={attr: value})
    with pytest.raises(ValueError):
        guard.check(fixture()[0], original, changed)


@pytest.mark.parametrize(
    "bad",
    [
        dict(edits=((1, "Some trees were enrolled."),)),
        dict(edits=((2, "Five survived."), (2, "Another answer."))),
        dict(edits=((2, "Five survived. This claim was added."),)),
        dict(edits=((2, "Combine the next sentence with"),)),
        dict(edits=((2, " Five survived."),)),
        dict(edits=((2, "Five survived.\nIt was sunny."),)),
        dict(edits=((2, ""),)),
        dict(edits=((2, "Five survived."),), remove=("A0",)),
        dict(add=("Z11",)),
        dict(restructure=[]),
        dict(n=1),
    ],
)
def test_editor_cannot_expand_permission_by_changing_the_reply(bad):
    with pytest.raises(ValueError):
        corrected(change=patch(**bad))


def test_exact_offsets_for_duplicates_abbreviations_and_decimal_values():
    draft = example()
    draft.paragraphs[1] = paragraph(
        "Dr. Hu estimated 1.5 °C (p = 0.03). A limit remained.  A limit remained.",
        ["A1"],
    )
    result, _ = corrected(
        draft, permission=target(ids=(3,)), change=patch(edits=((3, "Resolved."),))
    )
    assert result.paragraphs[1].text == (
        "Dr. Hu estimated 1.5 °C (p = 0.03). A limit remained.  Resolved."
    )


def test_explicit_structure_change_may_split_without_touching_the_next_paragraph():
    replacement = [paragraph("Some survived.", ["A1"]), paragraph("Five seeds.", ["A2"])]
    result, _ = corrected(
        permission=target(ids=None, why="Separate the two study populations."),
        change=patch(edits=(), restructure=replacement),
    )
    assert result.paragraphs == [example().paragraphs[0], *replacement, example().paragraphs[2]]


def test_missing_or_ambiguous_targets_grant_no_authority():
    book, _ = fixture()
    layout = se.locate(example())
    for targets in [
        [],
        [target(), target()],
        [target(n=0)],
        [target(n=3)],
        [target(why=" ")],
        [target(ids=[0])],
        [target(ids=[4])],
        [target(ids=[2, 2])],
        [target(remove=["A3"])],
    ]:
        with pytest.raises(ValueError):
            se.validate(layout, book, targets, {2})


def test_review_locks_the_rest_and_rechecks_the_actual_display():
    allowed = target()
    invalid = proposal(patch(edits=((1, "All the plants were recorded."),)))
    final, calls, events = run(
        review(allowed),
        invalid,
        proposal(patch()),
        review(decision="partial"),
        first=example(),
        chat=True,
    )
    assert final.decision == "partial" and final.shown == calls[-1].reviewed
    assert [c.model for c in calls] == [s.ScopedReview, se.Proposal, se.Proposal, s.ScopedReview]
    assert '"sentence_starts"' in calls[0].prompt
    assert '"sentences":{"2":"All survived."}' in calls[1].prompt
    assert "authorised by the reviewer" in calls[2].prompt
    assert "All the plants" not in calls[-1].prompt
    assert allowed.reason not in calls[-1].prompt
    assert final.shown.text == "\n\n".join(p.text for p in corrected()[0].paragraphs)
    assert calls[0].reviewed.labels == final.shown.labels
    assert final.shown.presentation.plain_text == final.shown.checking()["shown"]
    assert [v["call"] for event, v in events if event == "sentence_rejected"] == [2]
    (record,) = [v for event, v in events if event == "sentence_edit"]
    assert record["before"] == record["after"] and record["sentences"] == {2: [2]}


def test_reference_change_preserves_exact_words_and_all_other_support_across_pages():
    before = example()
    change = patch(edits=(), add=("B1-3",), remove=("A1",))
    final, calls, _ = run(
        review(target(ids=(), remove=("A1",))),
        proposal(change),
        review(),
        first=before,
        chat=True,
    )
    assert final.shown == calls[-1].reviewed
    assert final.shown.text == calls[0].reviewed.text
    assert final.shown.labels[1] == ("A0", "A2", "B1", "B2", "B3")
    assert final.shown.labels[::2] == calls[0].reviewed.labels[::2]
    assert "B3" in final.shown.material(fixture()[0], 2)
    assert "A1" not in final.shown.material(fixture()[0], 2)


def test_two_different_lengths_are_applied_by_original_location_only():
    two = ((3, "Five seeds were compared."), (1, "The study enrolled trees."))
    updated, _ = corrected(permission=target(ids=(1, 3)), change=patch(edits=two))
    assert updated.paragraphs[1].text == (
        "The study enrolled trees.  All survived.\u00a0Five seeds were compared."
    )
    with pytest.raises(ValueError, match="neither the text"):
        corrected(change=patch(edits=(), add=("A1",)))


def test_an_editor_must_wait_for_independent_permission_to_widen_an_edit():
    more = target(ids=(1, 2), why="The editor's private rationale for changing both.")
    change = patch(edits=((1, "The study followed trees."), (2, "Five survived.")))
    final, calls, events = run(
        review(target()),
        proposal(request=[more]),
        review(target(ids=(1, 2))),
        proposal(change),
        review(),
        first=example(),
        chat=True,
    )
    assert final.shown == calls[-1].reviewed
    assert final.shown.text.startswith("The light group")
    assert "The study followed trees.  Five survived.\u00a0Five seeds" in final.shown.text
    assert [c.role for c in calls] == ["review", "correct", "review", "correct", "review"]
    assert calls[0].reviewed == calls[2].reviewed
    assert '"proposed_targets"' in calls[2].prompt and more.reason not in calls[2].prompt
    assert '"scope_reviewed"' in calls[3].prompt
    assert [v["call"] for k, v in events if k == "scope_request"] == [2]
    assert [v["call"] for k, v in events if k == "sentence_edit"] == [4]


@pytest.mark.parametrize("refuse", [False, True])
def test_denied_expansion_keeps_the_original_issue_and_does_not_restart_forever(refuse):
    wider = proposal(request=[target(ids=(1, 2))])
    original = review(target())
    tail = [wider, wider] if refuse else [proposal(patch()), review()]
    final, calls, events = run(
        original,
        wider,
        original,
        *tail,
        first=example(),
        chat=True,
    )
    assert len([1 for k, _ in events if k == "scope_request"]) == 1
    if refuse:
        assert final.shown is None and final.decision == "withhold"
        assert not [1 for k, _ in events if k == "sentence_edit"]
        assert len(calls) == 5
    else:
        assert final.shown == calls[-1].reviewed
        assert "The experiment followed trees.  Five survived." in final.shown.text


@pytest.mark.parametrize(
    "incorrect",
    [
        proposal(patch(), request=[target(ids=(1, 2))]),
        proposal(request=[target()]),
        proposal(request=[target(ids=None, why="   ")]),
        proposal(request=[target(n=9)]),
        proposal(request=[target(ids=(3,)), target(ids=(1,))]),
        proposal(request=[target(remove=("A3",))]),
    ],
)
def test_bad_expansion_requests_never_authorise_a_change(incorrect):
    with pytest.raises(ValueError):
        se.request(se.locate(example()), fixture()[0], [target()], incorrect)


def test_missing_targets_are_rechecked_and_optional_preferences_never_grant_access():
    comments = [issue(2), issue(1, "optional")]
    bad = review(target(), target(n=1, ids=(1,)), issues=comments)
    final, calls, events = run(
        bad,
        review(target(), issues=comments),
        proposal(patch()),
        review(),
        first=example(),
        chat=True,
    )
    assert final.shown == calls[-1].reviewed and final.shown.text.startswith("The light group")
    assert [c.role for c in calls] == ["review", "review", "correct", "review"]
    assert [(v["call"], v["affected"]) for k, v in events if k == "edit"] == [(3, [2])]
    missing = review(decision="revise", issues=[issue()])
    failed, calls, _ = run(missing, missing, missing, first=example(), chat=True)
    assert not failed.shown and [c.role for c in calls] == ["review"] * 3


def test_reviewer_can_still_reject_flawed_meaning_despite_matching_hashes():
    bad_science = patch(edits=((2, "None survived."),))
    final, calls, events = run(
        review(target()),
        proposal(bad_science),
        review(decision="withhold", issues=[issue()]),
        first=example(),
        chat=True,
    )
    assert final.shown is None and final.decision == "withhold"
    assert "None survived." in calls[-1].reviewed.text
    (audit,) = [record for key, record in events if key == "sentence_edit"]
    assert audit["before"] == audit["after"]


def test_guidance_cannot_authorise_edits_or_disclose_reasons_to_the_reviewer():
    from .test_super_rag_text_decisions import answer, covered, preferences

    tip = "Use the preferred study name."
    extra = target(ids=(1, 2), why=tip)
    final, calls, _ = run(
        answer(example()),
        review(target()),
        proposal(request=[extra]),
        review(target()),
        proposal(patch()),
        review(),
        covered(),
        chat=True,
        guidance=preferences(tip),
    )
    assert final.shown == calls[-2].reviewed
    for c in calls:
        assert (tip in c.prompt) == (c.role in ("coverage", "correct", "write"))


def test_identical_protected_number_retains_its_proof_when_a_neighbour_changes():
    from .test_super_rag_text_manuscript import example_calculation

    before = example()
    before.paragraphs[1] = paragraph("The ratio is 50%. All survived.", ["A0-1", "A2"])
    cal = example_calculation()
    good = s.Derivation(paragraph=2, calculation=cal)
    final, calls, events = run(
        review(target(), proofs=[good]),
        proposal(patch()),
        review(),
        first=before,
        chat=True,
    )
    assert final.shown == calls[-1].reviewed
    assert "The ratio is 50%. Five survived." in final.shown.text
    assert [v["proofs"] for key, v in events if key == "mechanical"] == [
        {2: [cal.model_dump()]},
        {2: [cal.model_dump()]},
    ]


def test_failed_calculation_is_corrected_in_one_sentence_without_moving_the_qualification():
    from .test_super_rag_quantity_recovery import failed

    first, bad = failed()
    remove = patch(edits=((2, "The counts describe different groups."),))
    final, calls, events = run(
        bad,
        review(target(), decision="complete", issues=[]),
        proposal(remove),
        review(decision="partial"),
        first=first,
        chat=True,
    )
    assert [c.role for c in calls] == ["review", "review", "correct", "review"]
    assert final.shown == calls[-1].reviewed and final.decision == "partial"
    assert final.shown.text.endswith(
        "There were 5 reference seeds. The counts describe different groups."
    )
    assert calls[0].reviewed.labels == final.shown.labels
    assert [v["sentences"] for k, v in events if k == "sentence_edit"] == [{2: [2]}]


def test_reviewed_sentence_models_are_separate_from_registered_studies():
    from threading import Event

    from super_rag.retrieval.direct_scientific_answers import transport

    book, anchors = fixture()
    scope = {a.document_id: "scoped:" + a.document_id for a in anchors.values()}
    draft = example()
    shown = m.present(book, anchors, draft)
    layout = se.locate(draft)
    tasks = [
        s.review("How many?", book, shown, (), full_text_chat=True, layout=layout),
        s.correct(
            "How many?",
            book,
            draft,
            {2: ["Check the sentence."]},
            (),
            full_text_chat=True,
            editable=se.permitted(layout, [target()]),
        ),
    ]
    for call in tasks:
        args = (scope, "x", "g", Event(), 1)
        assert transport.invocation(call, *args, chat_limit=16)
        with pytest.raises(ValueError, match="changed scope"):
            transport.invocation(call, *args)
        # Use a fresh, valid fingerprint so this exercises the schema check.
        wrong = replace(call, model=se.Target, fingerprint="").sealed()
        assert wrong.fingerprint == wrong.identity()
        with pytest.raises(ValueError, match="changed scope"):
            transport.invocation(wrong, *args, chat_limit=16)
    with pytest.raises(ValueError, match="locations"):
        s.review(
            "How many?", book, shown, (), full_text_chat=True, layout=se.locate(corrected()[0])
        )
    with pytest.raises(ValueError, match="targets"):
        s.correct(
            "How many?",
            book,
            draft,
            {2: ["Change."]},
            (),
            editable=se.permitted(layout, [target()]),
        )


def test_a_failed_generation_or_cancellation_cannot_use_the_old_review_as_approval():
    for kind in [TimeoutError, InterruptedError]:
        with pytest.raises(kind):
            run(review(target()), proposal(patch()), kind(), first=example(), chat=True)


def test_a_missing_boundary_cannot_grant_permission_to_replace_a_paragraph(monkeypatch):
    def uncertain(_):
        raise ValueError("uncertain boundary")

    monkeypatch.setattr(se, "segment_exact_sentence_offsets", uncertain)
    positions = se.locate(example())
    assert se.index(positions) == {1: {}, 2: {}, 3: {}}
    with pytest.raises(ValueError, match="sentence numbers"):
        se.prepare(positions, fixture()[0], [target()], proposal(patch()))


def test_citation_pressure_after_a_structural_edit_cannot_unlock_an_unrelated_paragraph():
    from .test_super_rag_text_decisions import adjust

    book, anchors = fixture(420)
    full = [
        paragraph("An observation.", [f"{doc}{n}-{n + 99}"])
        for doc in ("A", "B")
        for n in (0, 100, 200)
    ]
    before = r.Draft(paragraphs=[*full[:-1], paragraph("One observation. Another.", ["B200-298"])])
    change = patch(
        n=6,
        edits=(),
        restructure=[
            paragraph("One result.", ["B200-299"]),
            paragraph("Another.", ["X1", "B300"]),
        ],
    )
    with pytest.raises(ValueError, match="citations"):
        changes, guard = se.prepare(
            se.locate(before), book, [target(n=6, ids=None)], proposal(change)
        )
        guard.check(book, before, m.edit(before, changes, {6}))
    # An initially permissible local repair must not expand to the entire answer either.
    from super_rag.retrieval.direct_scientific_answers import decisions

    initial = r.Draft(paragraphs=[*full, paragraph("More.", ["X1"])])
    proposals = iter([adjust(7, ["B300"]), adjust(7, ["B299"])])
    inspected = decisions._Question(
        "How many?",
        book,
        book,
        anchors,
        lambda _: next(proposals),
        lambda *a: None,
        full_text_chat=True,
    ).fix_references(initial)
    assert not inspected.problems and inspected.draft.paragraphs[:-1] == full
    assert inspected.draft.paragraphs[-1].references == ["B299"]


def test_removal_approved_on_the_last_turn_can_still_be_applied(monkeypatch):
    """A request for permission cannot consume the remaining chance to use it."""
    monkeypatch.setattr(m, "PARAGRAPH_LINES", 3)
    original = review(target(ids=()))
    limited = patch(edits=(), add=("A3",))
    extra = target(ids=(), remove=("A2",), why="One line supports no retained claim.")
    replace_one = patch(edits=(), add=("A3",), remove=("A2",))
    final, calls, events = run(
        original,
        proposal(limited),
        proposal(request=[extra]),
        review(extra),
        proposal(replace_one),
        review(),
        first=example(),
        chat=True,
    )
    assert [c.role for c in calls] == [
        "review",
        "correct",
        "correct",
        "review",
        "correct",
        "review",
    ]
    assert calls[0].reviewed == calls[3].reviewed
    assert final.shown == calls[-1].reviewed and final.shown.text == calls[0].reviewed.text
    assert final.shown.labels[1] == ("A0", "A1", "A3")
    assert [(r["call"], r["sentences"]) for k, r in events if k == "sentence_edit"] == [
        (5, {2: []})
    ]
    assert [r["call"] for k, r in events if k == "scope_request"] == [3]


def test_new_problem_may_need_a_second_distinct_request_for_the_same_draft():
    original = review(target())
    a = target(ids=(1, 2))
    b = target(ids=(1, 2, 3))
    final, calls, events = run(
        original,
        proposal(request=[a]),
        review(a),
        proposal(request=[b]),
        review(b),
        proposal(patch()),
        review(),
        first=example(),
        chat=True,
    )
    assert [r["call"] for k, r in events if k == "scope_request"] == [2, 4]
    assert calls[0].reviewed == calls[2].reviewed == calls[4].reviewed
    assert final.shown == calls[-1].reviewed
    assert '"distinct_lines_in_use"' in calls[1].prompt
    assert '"distinct_lines_in_use"' in calls[2].prompt
    assert '"wider_requests_remaining":0' in calls[5].prompt
    assert sum(k == "sentence_edit" for k, _ in events) == 1


def test_a_third_distinct_request_cannot_consume_another_review_on_an_unchanged_draft():
    first = target(ids=(1, 2))
    second = target(ids=(1, 2, 3))
    third = target(ids=None)
    final, calls, events = run(
        review(target()),
        proposal(request=[first]),
        review(first),
        proposal(request=[second]),
        review(second),
        proposal(request=[third]),
        proposal(patch()),
        review(),
        first=example(),
        chat=True,
    )
    assert [r["call"] for k, r in events if k == "scope_request"] == [2, 4]
    assert [r["call"] for k, r in events if k == "sentence_rejected"] == [6]
    assert [r["call"] for k, r in events if k == "sentence_edit"] == [7]
    assert final.shown == calls[-1].reviewed


def test_distinct_line_counts_agree_with_the_top_level_and_each_paragraph():
    b, anchors = fixture()
    draft = example()
    draft.paragraphs[1] = paragraph("The sample was rechecked.", ["A0-1", "A0", "A1", "B2"])
    shown = m.present(b, anchors, draft)
    assert se.counts(shown) == {
        "answer": 3,
        "answer_limit": m.ANSWER_LINES,
        "paragraphs": {1: 1, 2: 3, 3: 1},
        "paragraph_limit": m.PARAGRAPH_LINES,
    }


def test_rechecking_a_calculation_does_not_use_a_sentence_selection_attempt():
    from .test_super_rag_quantity_recovery import failed

    draft, calculation = failed()
    missing = review(decision="partial", issues=[issue(2, "limitation")])
    repair = target(ids=(2,), why="The ratio still lacks a verifiable denominator.")
    result, calls, events = run(
        calculation,
        missing,
        missing,
        review(repair, issues=[]),
        proposal(patch(edits=((2, "The comparison cannot be verified."),))),
        review(decision="partial"),
        first=draft,
        chat=True,
    )
    assert [c.role for c in calls] == ["review"] * 4 + ["correct", "review"]
    assert all(c.reviewed == calls[0].reviewed for c in calls[1:4])
    assert "unverified_derivations" in calls[2].prompt
    assert "missing_targets" in calls[3].prompt
    assert result.shown == calls[-1].reviewed and result.decision == "partial"
    assert result.shown.text == (
        "There were 10 trees.\n\nThere were 5 reference seeds. The comparison cannot be verified."
    )
    assert [r["sentences"] for k, r in events if k == "sentence_edit"] == [{2: [2]}]


def test_omitted_calculation_target_cannot_grant_automatic_editing_or_publication():
    from .test_super_rag_quantity_recovery import failed

    draft, calculation = failed()
    result, calls, _ = run(calculation, review(), review(), review(), first=draft, chat=True)
    assert result.shown is None and result.decision == "withhold"
    assert len(calls) == 4 and all(c.role == "review" for c in calls)
    assert "boundaries" in result.reason


def test_final_location_check_cannot_discard_an_unrelated_scientific_objection():
    from .test_super_rag_quantity_recovery import failed

    draft, calculation = failed()
    first = target(n=1, ids=(1,), why="Clarify the treatment.")
    second = target(ids=(2,), why="Remove only the unverifiable comparison.")
    result, calls, _ = run(
        calculation, review(first), review(first), review(second, issues=[]),
        proposal(
            patch(n=1, edits=((1, "There were 10 trees in the light group."),)),
            patch(edits=((2, "The comparison cannot be verified."),)),
        ),
        review(decision="partial"),
        first=draft, chat=True,
    )
    assert result.shown == calls[-1].reviewed and result.decision == "partial"
    assert "missing_targets" in calls[3].prompt and "unverified_derivations" in calls[3].prompt
    assert first.reason in calls[4].prompt and second.reason in calls[4].prompt
    assert "The comparison cannot be verified." in result.shown.text


@pytest.mark.parametrize("extra", [
    review(target(ids=None), issues=[]), review(target(remove=("A0",)), issues=[]),
    review(target(ids=()), issues=[]), review(target(), target(n=1, ids=(1,)), issues=[]),
    review(target(), decision="withhold", issues=[]), review(target(), issues=[issue(1)]),
])
def test_calculation_location_check_cannot_expand_its_authority(extra):
    from .test_super_rag_quantity_recovery import failed

    draft, calculation = failed()
    result, calls, _ = run(calculation, review(), review(), extra, first=draft, chat=True)
    assert not result.shown and len(calls) == 4
    assert all(c.role == "review" for c in calls)


def test_changing_a_neighbour_keeps_a_failed_proof_for_a_scaled_result():
    from super_rag.retrieval.direct_scientific_answers import checks, decisions

    book, anchors = fixture()
    draft = example()
    draft.paragraphs[1] = paragraph(
        "The result was 31 million plants. The group was small.", ["A0-1", "A2"]
    )
    failed = checks.Calculation(
        expression="x1 - x2", result="31", unit="million plants", places=None,
        inputs=(
            checks.Operand(source="A1", value="36", unit="million plants"),
            checks.Operand(source="A2", value="5", unit="million plants"),
        ),
    )
    q = decisions._Question("How many?", book, book, anchors, pytest.fail, lambda *a: None,
                            full_text_chat=True, pending={2: (failed,)}, failed={2: [failed]})
    changes, guard = se.prepare(se.locate(draft), book, [target()], proposal(patch()))
    corrected = q.apply(draft, s.Edits(changes=changes, reason="Clarify."), {2}, guard=guard)
    assert corrected.paragraphs[1].text == "The result was 31 million plants. Five survived."
    assert q.pending == {2: (failed,)}
    assert 2 in q.measure(m.present(book, anchors, corrected), review())


def working(call):
    import json

    return json.loads(call.prompt.split("\n\nWorking material\n", 1)[1].split("\n\nOriginal texts\n", 1)[0])


def test_a_wider_request_retains_the_other_paragraphs_exact_citation_problem():
    first = target(n=1, ids=(), why="The date of assignment needs separate evidence.")
    separate = issue(1).model_copy(update={
        "consequence": "A measurement date cannot establish the date of assignment.",
        "correction": "Add A1 for the date of assignment.",
    })
    original = review(first, target(), issues=[separate, issue()])
    removal = target(remove=("A2",), why="Private editor suggestion.")
    final, calls, _ = run(
        original, proposal(request=[removal]), review(removal),
        review(first, removal, issues=[separate, issue()]),
        proposal(patch(n=1, edits=(), add=("A1",)), patch(remove=("A2",))),
        review(), first=example(), chat=True,
    )
    assert final.shown == calls[-1].reviewed and final.shown.labels[0] == ("A0", "A1")
    for task in calls[2:4]:
        assert task.reviewed == calls[0].reviewed
        assert separate.consequence in task.prompt and separate.correction in task.prompt
        assert first.reason in task.prompt and removal.reason not in task.prompt
    assert working(calls[3])["history"][-1]["missing_targets"] == [1]
    assert separate.correction not in calls[-1].prompt


def test_reconsideration_cannot_publish_or_grant_access_by_forgetting_a_citation():
    first = target(n=1, ids=())
    final, calls, _ = run(
        review(first, target()), proposal(request=[target(remove=("A2",))]),
        review(), review(), review(), first=example(), chat=True,
    )
    assert final.decision == "withhold" and not final.shown
    assert working(calls[-1])["history"][-1]["missing_targets"] == [1, 2]


def test_repeat_edit_counts_follow_the_sentence_and_do_not_override_a_new_objection():
    other = target(n=1, ids=None)
    final, calls, _ = run(
        review(target()), proposal(patch()),
        review(other), proposal(patch(n=1, edits=(), restructure=[])),
        review(target(n=1)), proposal(patch(n=1, edits=((2, "Five trees survived."),))),
        review(decision="withhold"), first=example(), chat=True,
    )
    assert not final.shown and "Five trees survived." in calls[-1].reviewed.text
    assert working(calls[2])["history"][-1]["sentence_revisions"] == {"2": {"2": 1}}
    assert working(calls[2])["history"][-1]["unchanged_paragraphs"] == [1, 3]
    assert working(calls[4])["history"][-1]["sentence_revisions"] == {"1": {"2": 1}}
    assert working(calls[5])["history"][-1]["repeat_edits"] == {"1": {"2": 1}}
    assert working(calls[6])["history"][-1]["sentence_revisions"] == {"1": {"2": 2}}
    assert "repeat_edits" not in calls[3].prompt
    assert "material" in calls[4].prompt and target().reason not in calls[4].prompt


def test_editor_omission_after_approval_cannot_clear_the_separate_citation_fix():
    first = target(n=1, ids=())
    removal = target(remove=("A2",))
    just_one = patch(remove=("A2",))
    final, calls, events = run(
        review(first, target()), proposal(request=[removal]), review(first, removal),
        proposal(just_one), proposal(patch(n=1, edits=(), add=("A1",)), just_one),
        review(), first=example(), chat=True,
    )
    assert final.shown and final.shown.labels[0] == ("A0", "A1")
    assert "outstanding paragraphs [1]" in calls[4].prompt
    assert [r["call"] for k, r in events if k == "sentence_edit"] == [5]


def test_link_only_repairs_do_not_inflate_sentence_counts_or_hide_new_evidence():
    final, calls, _ = run(
        review(target(ids=())), proposal(patch(edits=(), add=("A3",))),
        review(target()), proposal(patch()), review(), first=example(), chat=True,
    )
    assert final.shown and "A3" in final.shown.labels[1]
    assert working(calls[2])["history"][-1]["sentence_revisions"] == {}
    assert working(calls[2])["history"][-1]["unchanged_paragraphs"] == [1, 3]
    assert "repeat_edits" not in calls[3].prompt
