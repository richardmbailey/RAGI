"""Check wrapping, proof repair and fresh assessment without a live model."""

from dataclasses import replace
from hashlib import sha256

import pytest

from super_rag.retrieval.direct_scientific_answers import (
    checks,
    decisions,
    manuscript,
    reading,
    science,
    tabular,
)

from .test_super_rag_text_decisions import change, checked, issue, opinion, run, scoped, structural
from .test_super_rag_text_manuscript import example_calculation, fixture, paragraph


def repeated_measure(value, result, other, *, reverse=False, elsewhere=None):
    original, anchors = fixture()
    selected = "B0" if elsewhere == "paper" else "A2" if elsewhere == "page" else "A1"
    updated = {"A0": result, selected: other}
    book = reading.reading(tuple(
        replace(row, text=updated[key], digest="sha256:" + sha256(updated[key].encode()).hexdigest())
        if key in updated else row
        for key, row in original.index.items()
    ))
    units = [
        paragraph(f"The observed value was {value}.", ["A0"]),
        paragraph(f"The result of {value} applies to this sample.", [selected]),
    ]
    if reverse:
        units.reverse()
    return book, anchors, reading.Draft(paragraphs=units)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(("claimed", "stated"), [
    ("2 °C", "2.0 °C"),
    ("0.5 °C", "0.5 ± 0.3 °C"),
    ("175 kPa", "175 kPa"),
    ("\u22124.1 K", "\u22124.1 K"),
    ("4%", "4 %"),
])
def test_repeated_measure_requires_its_own_source_even_when_the_reviewer_approves(
    reverse, claimed, stated,
):
    book, anchors, draft = repeated_measure(
        claimed, f"We found {stated} in April.", "Sampling ended in June.", reverse=reverse,
    )
    number = 1 if reverse else 2
    replacement = change(number, draft.paragraphs[number - 1].text, ("A0-1",))
    result, calls, _ = run(
        checked(technical=(number,)), structural(replacement), checked(), first=draft, full=book, anchors=anchors, chat=True,
    )
    assert [v.role for v in calls] == ["review", "correct", "review"]
    assert "repeated measurement" in calls[1].prompt
    assert calls[0].reviewed.checking()["links"][number - 1] == {"1": ["A1"]}
    assert result.shown == calls[2].reviewed
    assert result.shown.checking()["links"][number - 1] == {"1": ["A0", "A1"]}
    assert result.shown.text == calls[0].reviewed.text


@pytest.mark.parametrize(("value", "result", "other", "elsewhere", "chat"), [
    ("2 °C", "2 °C", "The mean was 2.0 °C.", None, True),
    ("2 °C", "2 °C", "The mean was 2 ± 1 °C.", None, True),
    ("2 °C", "2 °C", "The mean was two degrees Celsius.", None, True),
    ("175 kPa", "175 kPa", "The reading was 175 kilopascals.", None, True),
    ("2 °C", "2 °C", "The survey was short.", "paper", True),
    ("2 °C", "2 °C", "The survey was short.", "page", True),
    ("2 °C", "2 °C", "The survey was short.", None, False),
    ("2 °C", "2 K", "The survey was short.", None, True),
    ("Sensor-8", "Sensor-8", "Monitoring continued.", None, True),
    ("31 January", "31 January", "Monitoring continued.", None, True),
])
def test_repeated_measure_check_needs_a_shared_page_and_an_unaccounted_number(
    value, result, other, elsewhere, chat,
):
    book, anchors, draft = repeated_measure(value, result, other, elsewhere=elsewhere)
    result, calls, _ = run(checked() if chat else opinion(), first=draft, full=book, anchors=anchors, chat=chat)
    assert result.shown and [v.role for v in calls] == ["review"]


def test_repeated_measure_accepts_a_verified_local_conversion_but_requires_a_proof():
    book, anchors, draft = repeated_measure("175 kPa", "It was 175 kPa.", "We recorded 175000 Pa.")
    proof = checks.Calculation(
        expression="x1", result="175", unit="kPa", places=None,
        inputs=(checks.Operand(source="A1", value="175000", unit="Pa"),),
    )
    declaration = science.Derivation(paragraph=2, calculation=proof)
    # A pressure followed by an unrecognised qualifier requires clarification.
    # Keep that protection even when a different paragraph states the number.
    old = manuscript.present(book, anchors, draft)
    assert 2 in manuscript.faults(old, book, "How many?", {2: (proof,)})
    draft.paragraphs[1] = paragraph("For this sample the pressure was 175 kPa.", ["A1"])
    good, calls, _ = run(
        checked(proofs=[declaration]), first=draft, full=book, anchors=anchors, chat=True,
    )
    assert good.shown and len(calls) == 1
    wrong = checks.Operand(source="A1", value="174000", unit="Pa")
    bad = declaration.model_copy(update={"calculation": proof.model_copy(update={"inputs": (wrong,)})})
    fixed, calls, _ = run(
        checked(proofs=[bad]), checked(proofs=[declaration]),
        first=draft, full=book, anchors=anchors, chat=True,
    )
    assert fixed.shown and [c.role for c in calls] == ["review", "review"]
    repair = change(2, draft.paragraphs[1].text, ("A0",))
    corrected, calls, _ = run(
        checked(technical=(2,)), structural(repair), checked(), first=draft, full=book, anchors=anchors, chat=True,
    )
    assert corrected.shown and [c.role for c in calls] == ["review", "correct", "review"]
    assert "repeated measurement" in calls[1].prompt
    with pytest.raises(TimeoutError):
        run(checked(technical=(2,)), TimeoutError(), first=draft, full=book, anchors=anchors, chat=True)


def wrapped(
    left="The model anomaly was \u22121.8 million",
    right="km² in the historical runs.",
    *,
    shift=0,
    gap=0,
    page=1,
    obstruction=False,
    prose=True,
    quote=False,
    refs=("A0", "A1", "A2"),
    result="82",
    expression="(-x1)/x2",
    sign="\u2212",
):
    old, anchors = fixture()
    rows = []
    for i, text in enumerate((left, right, "The measured shortfall was 2.2 million km².")):
        row = old.index[f"A{i}"]
        if i == 1:
            row = replace(row, page=page)
            anchors[row.source] = anchors[row.source].model_copy(update={"page_index": page - 1})
        rows.append(replace(row, text=text, digest="sha256:" + sha256(text.encode()).hexdigest()))
    b = reading.reading(tuple(rows))
    boxes = [
        tabular.Placed(rows[0].source, 10, 10, 246, 20),
        tabular.Placed(rows[1].source, 10 + shift, 22 + gap, 181 + shift, 32 + gap, prose=prose),
    ]
    if obstruction:
        boxes.append(tabular.Placed(None, 100, 20, 120, 22))
    book = tabular.annotate(b, [boxes]) if page == 1 else b
    assert book.text == b.text
    text = f"About {result}%."
    if quote:
        text += " They wrote “\u22121.8 million km²”."
    draft = reading.Draft(paragraphs=[paragraph(text, refs)])
    shown = manuscript.present(book, anchors, draft)
    inputs = tuple(
        checks.Operand(value=v, source=k, unit="million km²")
        for k, v in (("A0", sign + "1.8"), ("A2", "2.2"))
    )
    calc = checks.Calculation(
        inputs=inputs, expression=expression, result=result, unit="%", places=0
    )
    return manuscript.faults(shown, book, "How large?", {1: (calc,)})


def test_cited_unit_can_continue_on_the_next_original_line():
    assert not wrapped()
    assert not wrapped(right="km^2 in 2020.")
    assert not wrapped(right="km² vs \u22122.5 million km² in other runs.")


@pytest.mark.parametrize(
    "changes",
    [
        dict(right="km 2 in 2020."),
        dict(right="km² per day."),
        dict(right="km² yr\u22121."),
        dict(right="km²/s."),
        dict(right="km² ± 4."),
        dict(right="km³ in 2020."),
        dict(right="2.1 million km²."),
        dict(right="km² 3."),
        dict(quote=True),
        dict(left="The model anomaly was \u2212 1.8 million", sign=""),
        dict(left="The error was ±1.8 million", sign=""),
        dict(left="The anomaly was \u22121.8 million."),
        dict(left="\u22121.8 million"),
        dict(prose=False),
        dict(shift=260),
        dict(gap=45),
        dict(obstruction=True),
        dict(page=2),
        dict(refs=("A0", "A2")),
        dict(refs=("A1", "A2")),
        dict(result="83"),
        dict(sign=""),
        dict(expression="x1/x2"),
    ],
)
def test_never_invent_a_continuation_or_bypass_other_checks(changes):
    assert wrapped(**changes)


def failed():
    draft = reading.Draft(
        paragraphs=[
            paragraph("There were 10 trees.", ["A0"]),
            paragraph("There were 5 reference seeds. The ratio was 50%.", ["A2", "A0"]),
        ]
    )
    c = example_calculation()
    bad = c.model_copy(
        update={"inputs": (c.inputs[0].model_copy(update={"source": "A1"}), c.inputs[1])}
    )
    return draft, scoped(opinion(proofs=[science.Derivation(paragraph=2, calculation=bad)]))


def test_failed_proof_then_empty_edit_targets_the_calculation_and_rechecks_everything():
    draft, review = failed()
    final, calls, events = run(
        review,
        scoped(opinion(), 2),
        structural(science.Edits(changes=[], reason="Prose is fine")),
        structural(change(text="There were 5 reference seeds.", refs=("A2",))),
        checked("partial"),
        first=draft,
        chat=True,
    )
    assert final.decision == "partial"
    assert final.shown.text == "There were 10 trees.\n\nThere were 5 reference seeds."
    assert final.shown.labels == (("A0",), ("A2",))
    assert "operand" in calls[1].prompt.lower()
    assert "unverified_derivations" in calls[2].prompt and "x1/x2" in calls[2].prompt
    assert "remove_only_derivation" in calls[3].prompt
    assert calls[-1].reviewed == final.shown
    assert any(name == "calculation_recovery" for name, _ in events)


def test_omission_needs_fresh_approval_and_repeated_noops_never_release():
    draft, review = failed()
    empty = science.Edits(changes=[], reason="No edit")
    for responses in [
        (structural(empty), structural(empty)),
        (structural(empty), structural(change(text="The seeds survived.")), checked("withhold")),
        (structural(change(text="Still 50%.", refs=("A2", "A0"))), checked(), checked(technical=(2,)), structural(empty)),
    ]:
        final, _, _ = run(review, scoped(opinion(), 2), *responses, first=draft, chat=True)
        assert final.shown is None and final.decision == "withhold"


def test_reviewer_can_correct_the_proof_and_keep_the_prose():
    draft, review = failed()
    fixed = science.Derivation(paragraph=2, calculation=example_calculation())
    final, calls, _ = run(review, scoped(opinion(proofs=[fixed])), first=draft, chat=True)
    assert final.shown and final.shown.text == "\n\n".join(p.text for p in draft.paragraphs)
    assert [c.role for c in calls] == ["review", "review"]


@pytest.mark.parametrize("split", [False, True])
def test_other_objections_cannot_restart_repair_of_the_same_calculation(split):
    draft, bad = failed()
    first_edit = change(1, "The light group comprised 10 trees.", ("A0",))
    if split:
        first_edit.changes[0].replacement.append(paragraph("Five survived.", ["A1"]))
    affected = 3 if split else 2
    final, calls, events = run(
        bad, scoped(opinion("revise", [issue(1)]), 1, 2), structural(first_edit),
        scoped(opinion()), scoped(opinion(), affected),
        structural(change(affected, "There were 5 reference seeds.", ("A2",))),
        checked("partial"), first=draft, chat=True,
    )
    assert final.decision == "partial" and final.shown == calls[-1].reviewed
    assert final.shown.text.endswith("There were 5 reference seeds.")
    assert final.shown.labels[-1] == ("A2",)
    assert "remove_only_derivation" not in calls[2].prompt
    assert f'"remove_only_derivation":[{affected}]' in calls[5].prompt
    assert [v["affected"] for k, v in events if k == "calculation_recovery"] == [[affected]]


def test_a_corrected_proof_after_an_unrelated_edit_keeps_the_calculation():
    draft, bad = failed()
    good = science.Derivation(paragraph=2, calculation=example_calculation())
    final, calls, events = run(
        bad, scoped(opinion("revise", [issue(1)]), 1, 2),
        structural(change(1, "The light group comprised 10 trees.", ("A0",))),
        scoped(opinion(proofs=[good])), first=draft, chat=True,
    )
    assert final.shown == calls[-1].reviewed and "50%" in final.shown.text
    assert all(k != "calculation_recovery" for k, _ in events)


def test_repeated_result_only_in_the_review_requires_a_rechecked_restatement():
    # A reviewer can compute a number for its own comparison and report it
    # as though the writer had derived it. No displayed text contains 50%.
    draft, _ = failed()
    draft.paragraphs[1] = paragraph("There were 5 reference seeds.", ["A2", "A0"])
    proof = science.Derivation(paragraph=2, calculation=example_calculation())
    declaration = opinion(proofs=[proof])
    final, calls, events = run(
        scoped(declaration), checked("revise", [issue(1)], proofs=[proof], technical=(2,)),
        structural(change(1, "The light group comprised 10 trees.", ("A0",))),
        scoped(declaration), scoped(declaration, 2),
        structural(change(2, "The reference comprised 5 seeds.", ("A2",))),
        checked("partial"), first=draft, chat=True,
    )
    assert [i.role for i in calls] == [
        "review", "review", "correct", "review", "review", "correct", "review",
    ]
    assert [v["affected"] for k, v in events if k == "calculation_recovery"] == [[2]]
    assert "only in the review" in calls[5].prompt
    assert final.shown == calls[-1].reviewed and final.decision == "partial"
    assert final.shown.text == "The light group comprised 10 trees.\n\nThe reference comprised 5 seeds."
    assert final.shown.labels == (("A0",), ("A2",))


def test_a_failed_calculation_moved_between_paragraphs_still_needs_repair():
    draft, bad = failed()
    swap = science.Edits(
        changes=[
            manuscript.Change(paragraph=1, replacement=[draft.paragraphs[1]]),
            manuscript.Change(paragraph=2, replacement=[draft.paragraphs[0]]),
        ],
        reason="Lead with the reference group.",
    )
    final, calls, events = run(
        bad, scoped(opinion("revise", [issue(1)]), 1, 2), structural(swap),
        scoped(opinion()), scoped(opinion(), 1),
        structural(change(1, "There were 5 reference seeds.", ("A2",))),
        checked("partial"), first=draft, chat=True,
    )
    assert final.shown == calls[-1].reviewed
    assert final.shown.labels == (("A2",), ("A0",))
    assert [v["affected"] for k, v in events if k == "calculation_recovery"] == [[1]]


def test_a_different_calculation_in_the_same_paragraph_gets_its_own_repair():
    draft, bad = failed()
    second = example_calculation().model_copy(
        update={"expression": "x2-x1", "result": "6", "unit": "1"}
    )
    updated = opinion(proofs=[science.Derivation(paragraph=2, calculation=second)])
    final, calls, events = run(
        bad, scoped(opinion(), 2),
        structural(change(2, "The two counts differ by 6.", ("A0", "A2"))),
        scoped(updated), checked(technical=(2,)),
        structural(change(2, "There were 5 reference seeds.", ("A2",))),
        checked("partial"), first=draft, chat=True,
    )
    assert final.shown == calls[-1].reviewed and final.decision == "partial"
    assert [v["visit_attempt"] for k, v in events if k == "edit"] == [1, 1]
    assert all(k != "calculation_recovery" for k, _ in events)


@pytest.mark.parametrize("unit", ["°C", "°F", "℃", "K", "mg", "km²"])
def test_uncertainty_cannot_disguise_a_measurement_as_a_dimensionless_result(unit):
    ratio = example_calculation().model_copy(update={"result": "0.5", "unit": "1"})
    measure = ratio.model_copy(update={"unit": unit})
    text = f"The change was 0.5 ± 0.3 {unit}."
    assert not checks.still_displayed(ratio, text)
    # Adding the uncertainty cannot clear an earlier error in the central value.
    assert checks.still_displayed(measure, text)
    assert checks.still_displayed(ratio, text + " The separate ratio was 0.50.")
    with pytest.raises(ValueError, match="displayed result"):
        checks.verify(
            ratio, {"A2": "5 seeds", "A0": "10 seeds"}, text, steps={},
            measured=True, precise=True, extra=True,
        )


@pytest.mark.parametrize("move", [False, True])
def test_editing_a_measurement_does_not_inherit_an_unrelated_failed_ratio(move):
    full, anchors = fixture()
    session = decisions._Question(
        "How much?", full, full, anchors, lambda _: opinion(), lambda *a: None,
        full_text_chat=True,
    )
    initial = reading.Draft(paragraphs=[
        paragraph("The comparison gave one half.", ["A0", "A2"]),
        paragraph("The measured change was 0.5 °C.", ["B1"]),
    ])
    ratio = example_calculation().model_copy(update={"result": "0.5", "unit": "1"})
    session.pending = {1: (ratio,)}
    session.failed = {1: [ratio]}
    body = "The measured change was 0.5 ± 0.3 °C."
    if move:
        body += " In the other study, the ratio was 0.5."
    revised = science.Edits(
        changes=[
            manuscript.Change(paragraph=1, replacement=[paragraph("The count was 5.", ["A2"])]),
            manuscript.Change(paragraph=2, replacement=[paragraph(body, ["B1"])]),
        ],
        reason="State the count and include the uncertainty in the other study.",
    )
    session.apply(initial, revised, {1, 2})
    assert session.pending == ({2: (ratio,)} if move else {})
    assert (2 in session.failed) == move


def test_removing_one_unverified_number_does_not_approve_another_error():
    draft, bad = failed()
    final, calls, _ = run(
        bad, scoped(opinion("revise", [issue(1)]), 1, 2),
        structural(change(1, "The light group comprised 10 trees.", ("A0",))),
        scoped(opinion()), scoped(opinion(), 2),
        structural(change(2, "There were 5 reference trees.", ("A2",))),
        checked("withhold", [issue(2, "misleading")]), first=draft, chat=True,
    )
    assert "reference trees" in calls[-1].reviewed.text
    assert final.shown is None and final.decision == "withhold"


def test_no_silent_paragraph_deletion_after_proof_failure():
    draft, review = failed()
    empty = science.Edits(changes=[], reason="Sound wording")
    drop = science.Edits(changes=[manuscript.Change(paragraph=2, replacement=[])], reason="Drop")
    final, _, _ = run(review, scoped(opinion(), 2), structural(drop), structural(empty), first=draft, chat=True)
    assert final.decision == "withhold" and final.shown is None


def test_review_can_still_object_to_an_arithmetically_correct_ratio():
    draft, _ = failed()
    good = science.Derivation(paragraph=2, calculation=example_calculation())
    final, _, _ = run(scoped(opinion("withhold", proofs=[good])), first=draft, chat=True)
    assert final.decision == "withhold" and final.shown is None


def test_stored_layout_identifies_only_an_authenticated_prose_join(monkeypatch):
    from super_rag.ingestion.contracts import ElementType
    from tests.unit import test_super_rag_original_table_text as stored
    from tests.unit.test_super_rag_text_tables import example

    old, anchors, boxes = example(("The model anomaly was \u22121.8 million", "km² in winter."))
    boxes[0] = replace(boxes[0], right=206)
    monkeypatch.setattr(stored, "example", lambda: (old, anchors, boxes))
    inspect, _, _, calls, items, _, _ = stored.mapped(monkeypatch)
    result = inspect()
    assert len(calls) == 1 and not result.tables
    assert result.continuations == (("A0", "A1"),)
    assert result.text == old.text and result.fingerprint != old.fingerprint
    with pytest.raises(ValueError, match="altered reading"):
        replace(result, continuations=()).validate()
    items[1].element_type = ElementType.table_cell
    assert inspect() == old
    items[1].element_type = ElementType.line
    items[1].requires_review = True
    assert inspect() == old
    items[1].requires_review = False
    items[1].bounding_box = None
    assert inspect() == old


def test_neighbour_must_belong_to_the_same_paper_version_and_source_order():
    from tests.unit.test_super_rag_text_tables import example

    book, _, _ = example(("The model anomaly was \u22121.8 million", "km² in winter."))
    a, b = book.index.values()
    assert list(tabular.possible_pairs(book)) == [("A0", "A1")]
    for other in (replace(b, order=2), replace(b, paper="second")):
        assert not list(tabular.possible_pairs(reading.reading((a, other))))
    with pytest.raises(ValueError, match="ambiguous"):
        reading.reading((a, replace(b, version="second")))


@pytest.mark.parametrize(
    "left",
    [
        "The anomaly was \u22121.8 thousand",
        "The errors were 3.0 ± 1.8 million",
        "The ratio was 1.8 to 2.5 million",
        "The anomaly was \u22121.8 million.",
        "The anomaly was 1.8 million",
        "Model | \u22121.8 million",
    ],
)
def test_exact_scale_and_operand_must_cross_the_line_boundary(left):
    assert wrapped(left=left)


def test_recovery_does_not_silently_clear_a_repeated_number():
    draft, review = failed()
    empty = science.Edits(changes=[], reason="No change")
    final, _, _ = run(
        review,
        scoped(opinion(), 2),
        structural(empty),
        structural(change(text="The ratio remains 50 percent.", refs=("A0", "A2"))),
        first=draft,
        chat=True,
    )
    assert final.decision == "withhold" and final.shown is None
