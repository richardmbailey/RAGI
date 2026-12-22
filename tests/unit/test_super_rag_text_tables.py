"""Scientific table readings on invented text. Do not use raster data or an index."""

from dataclasses import replace
from hashlib import sha256

import pytest

from super_rag.library.citation_presentation import CitationPresentationSource
from super_rag.retrieval.direct_scientific_answers import manuscript, reading, science, tabular
from super_rag.retrieval.direct_scientific_answers.checks import Calculation, Operand

WORDS = (
    "Table 4     Observations",
    "Visit",
    "Height (m)",
    "Mass (mg)",
    "Dry",
    "Wet",
    "12",
    "24",
    "33",
    "42",
)


def example(words=WORDS):
    # Deliberately in column order rather than row order.
    lines = []
    anchors = {}
    boxes = []
    for i, text in enumerate(words):
        key = f"original-{i}"
        row = 0 if i == 0 else 1 if i < 4 else 2 + i % 2
        column = 0 if not i else i - 1 if i < 4 else (i - 4) // 2
        left = 20 + 120 * column
        top = 10 + row * 13
        boxes.append(tabular.Placed(key, left, top, left + 53, top + 9))
        line = reading.Line(
            "doc",
            "Example.pdf",
            4,
            i,
            key,
            "sha256:" + sha256(text.encode()).hexdigest(),
            text,
            key,
            "edition",
        )
        lines.append(line)
        anchors[key] = CitationPresentationSource(
            evidence_id=key,
            document_id=line.paper,
            document_name=line.title,
            page_index=3,
            source_leaf_id=key,
            saved_project_version_id="edition",
        )
    return reading.reading(tuple(lines)), anchors, boxes


def place(words=WORDS):
    book, anchors, boxes = example(words)
    return tabular.annotate(book, [boxes]), anchors


def proof(a="42", b="33", ids=("A9", "A8"), unit="mg", total="9"):
    return Calculation(
        expression="x1-x2",
        inputs=(
            Operand(source=ids[0], value=a, unit=unit),
            Operand(source=ids[1], value=b, unit=unit),
        ),
        result=total,
        unit=unit,
        places=None,
    )


def faults(book, anchors, *, declaration=None, refs=("A0-9",), text="Mass rose by 9 mg."):
    row = reading.Paragraph(text=text, references=list(refs))
    shown = manuscript.present(book, anchors, reading.Draft(paragraphs=[row]))
    return manuscript.faults(shown, book, "What changed?", {1: (declaration or proof(),)})


def test_only_new_material_is_a_map_of_existing_labels():
    old, _, boxes = example()
    new, anchors = place()
    assert old.text in new.text and new.text.count("Mass (mg)") == 1
    assert new.positions == old.positions and new.index == old.index
    assert new.tables[0].columns == ("A1", "A2", "A3")
    assert new.tables[0].rows == (("A4", "A6", "A8"), ("A5", "A7", "A9"))
    assert tabular.annotate(old, [boxes[::-1]]) == new
    assert faults(old, anchors) and not faults(new, anchors)
    assert not faults(new, anchors, refs=("A3", "A4-5", "A8-9"))
    assert faults(new, anchors, text="Mass rose by 9 mg from “33 mg”.")
    assert faults(
        new,
        anchors,
        text="Height rose by 12 m.",
        declaration=proof("24", "12", ("A7", "A6"), "mg", "12"),
    )
    assert not faults(
        new,
        anchors,
        text="Height rose by 12 m.",
        declaration=proof("24", "12", ("A7", "A6"), "m", "12"),
    )
    forged = replace(new, tables=(replace(new.tables[0], columns=("A1", "A3", "A2")),))
    with pytest.raises(ValueError):
        forged.validate()


@pytest.mark.parametrize(
    "refs", [("A0-2", "A4-9"), ("A3", "A5", "A8-9"), ("A3", "A4", "A8-9"), ("A3-8",)]
)
def test_header_and_both_row_labels_must_be_cited_here(refs):
    new, anchors = place()
    assert faults(new, anchors, refs=refs)


@pytest.mark.parametrize(
    "formula,display",
    [
        (proof("33", "42", ("A8", "A9")), "Mass rose by 9 mg."),
        (proof("12", "33", ("A6", "A8"), "mg", "-21"), "Mass fell by \u221221 mg."),
        (proof("42", "33", ("A9", "A8"), "m"), "Height rose by 9 m."),
        (proof("42", "33", ("A9", "A8"), "1"), "The count rose by 9."),
        (proof("42", "33", ("A9", "A8"), "mg", "8"), "Mass rose by 8 mg."),
        (proof("42", "33", ("A8", "A9")), "Mass rose by 9 mg."),
        (proof("42", "-33", ("A9", "A8"), "mg", "75"), "Mass rose by 75 mg."),
        (proof(), "Mass rose by 9 g."),
    ],
)
def test_same_digits_do_not_grant_a_different_result_unit_or_role(formula, display):
    new, anchors = place()
    assert faults(new, anchors, declaration=formula, text=display)


@pytest.mark.parametrize(
    "issue",
    [
        "overlap",
        "unknown",
        "repeat",
        "missing",
        "diagonal",
        "distant",
        "two-rows",
        "footnote",
        "different edition",
        "column shift",
        "merged header",
        "scaled",
        "ambiguous",
        "unlabelled",
        "sign",
        "side",
        "compound",
        "gap",
    ],
)
def test_do_not_repair_ambiguous_tables(issue):
    words = list(WORDS)
    if issue == "scaled":
        words[3] = "Mass (10³ mg)"
    if issue == "ambiguous":
        words[3] = "Height (m), Mass (mg)"
    if issue == "compound":
        words[3] = "Mass (mg/kg)"
    if issue == "unlabelled":
        words[0] = "Panel showing a chart"
    if issue == "sign":
        words[-1] = "\u221242"
    book, anchors, boxes = example(words)
    if issue == "unknown":
        boxes[3] = replace(boxes[3], source=None)
    if issue == "overlap":
        boxes.append(replace(boxes[9], source=None))
    if issue == "repeat":
        boxes.append(boxes[3])
    if issue == "missing":
        boxes.pop(6)
    if issue == "diagonal":
        boxes[9] = replace(boxes[9], left=274)
    if issue == "distant":
        boxes[3] = replace(boxes[3], top=2, bottom=7)
    if issue == "two-rows":
        boxes[8] = replace(boxes[8], bottom=58)
    if issue == "footnote":
        boxes.append(tabular.Placed(None, 314, 47, 320, 51))
    if issue == "side":
        boxes.append(tabular.Placed(None, 257, 50, 259, 56))
    if issue == "column shift":
        boxes[3] = replace(boxes[3], left=236)
    if issue == "merged header":
        boxes[2] = replace(boxes[2], right=292)
    if issue == "different edition":
        lines = list(book.index.values())
        lines[-1] = replace(lines[-1], paper="other", version="different")
        book = reading.reading(tuple(lines))
    if issue == "gap":
        boxes[9] = replace(boxes[9], top=111, bottom=119)
    try:
        new = tabular.annotate(book, [boxes])
    except ValueError:
        return
    assert faults(new, anchors)


def test_focus_preserves_alignment_without_importing_omitted_cells():
    new, anchors = place()
    only = science.subset(new, {"A0", "A3", "A8", "A9"})
    assert not only.tables and "A4 " not in only.text
    entire = science.subset(new, set(new.index))
    assert entire == new
    assert (
        science.reread(
            "Focus", new, science.Need(article="A", question="Which?", importance="Compare")
        ).book
        == new
    )
    more, _ = science.retain(
        new,
        new,
        new,
        science.curation.Selection(
            groups=[science.curation.Group(why="Support", locations=["A3", "A8"])]
        ),
    )
    assert more.tables == new.tables and not faults(more, anchors)


@pytest.mark.parametrize(
    "i,value",
    [
        (0, "Table 4 All masses \u00d7 10³"),
        (0, "Table 4 All masses in thousands"),
        (3, "Mass in thousands (mg)"),
        (3, "log Mass (mg)"),
        (3, "Mass ÷ ten (mg)"),
        (3, "Mass (10³ mg)"),
        (3, "Mass (mg/kg)"),
        (3, "Height (m), Mass (mg)"),
        (4, "\u2212"),
        (4, "±"),
    ],
)
def test_scale_and_label_conditions(i, value):
    words = list(WORDS)
    words[i] = value
    new, anchors = place(words)
    assert faults(new, anchors)
    if i == 3:
        assert faults(new, anchors, text="The count rose by 9.", declaration=proof(unit="1"))


def test_an_unverified_change_of_header_does_not_change_a_unit():
    new, anchors = place()
    altered = replace(new, tables=(replace(new.tables[0], columns=("A1", "A3", "A2")),))
    with pytest.raises(ValueError):
        faults(altered, anchors, declaration=proof(unit="m"), text="The change was 9 m.")


def test_only_a_complete_restore_yields_units_without_exposing_missing_keys():
    new, anchors = place()
    ref = ("A3", "A4", "A5", "A8", "A9")
    part = science.subset(new, set(ref))
    assert "A1 " not in part.text and not part.tables
    assert faults(part, anchors, refs=ref, text="The count rose by 9.", declaration=proof(unit="1"))
    assert faults(part, anchors, refs=ref)
    union, _ = science.retain(
        new,
        part,
        new,
        science.curation.Selection(
            groups=[science.curation.Group(why="Complete reading", locations=["A0-9"])]
        ),
    )
    assert union.tables == new.tables
    assert not faults(union, anchors)
    assert faults(union, anchors, text="The count rose by 9.", declaration=proof(unit="1"))


@pytest.mark.parametrize(
    "value",
    [
        "\u2212 9",
        "\u20139",
        "\u2212(9",
        "±9",
        "± 9",
        "\u22129",
        "\u2212\u200b9",
        "\u2212   ( 9",
        "∓9",
        "--9",
    ],
)
def test_signed_difference_cannot_be_proved_by_its_magnitude(value):
    new, anchors = place()
    assert faults(
        new, anchors, text="The change was " + value + " mg" + (")" if "(" in value else "") + "."
    )


def test_legitimate_signed_and_uncertain_results():
    new, anchors = place()
    negative = proof("33", "42", ("A8", "A9"), "mg", "-9")
    for result in ["\u22129 mg", "-9 mg"]:
        assert not faults(
            new,
            anchors,
            text=f"The earlier mass minus the later mass was {result}.",
            declaration=negative,
        )
    assert not faults(new, anchors, text="The estimated difference was 9 mg (uncertainty 2 mg).")


def test_outer_columns_must_not_turn_into_bare_counts():
    words = list(WORDS)
    words[1], words[4], words[5] = "Mass (mg)", "33", "42"
    new, anchors = place(words)
    assert faults(
        new, anchors, text="The count was 9.", declaration=proof(ids=("A5", "A4"), unit="1")
    )


def test_dangling_symbols_cannot_form_a_separate_column():
    book, anchors, boxes = example()
    boxes.extend(tabular.Placed(None, 317, 23 + 13 * i, 320, 32 + 13 * i) for i in range(3))
    assert faults(tabular.annotate(book, [boxes]), anchors)


@pytest.mark.parametrize(
    "n,fault",
    [
        (3, "Log (mg)"),
        (3, "ln (mg)"),
        (3, "Thousands (mg)"),
        (0, "Table 4 mass log10"),
        (0, "Table 4 Mass x 1000"),
        (0, "Table 4 Mass multiplied by 1000"),
        (0, "Table 4 values scaled by 0.01"),
        (4, "Dry \u00d7 1000"),
        (4, "Dry x1000"),
    ],
)
def test_scaling_on_any_relevant_label(n, fault):
    words = list(WORDS)
    words[n] = fault
    new, anchors = place(words)
    assert faults(new, anchors)
    assert faults(new, anchors, text="The count rose by 9.", declaration=proof(unit="1"))


@pytest.mark.parametrize(
    "token", ["\uff0d", "⁻", "minus ", "negative ", "\u2212\u2063", "\u2212\u00ad"]
)
def test_non_ascii_or_written_negative_cannot_supply_a_positive_change(token):
    new, anchors = place()
    assert faults(new, anchors, text="The difference was " + token + "9 mg.")


@pytest.mark.parametrize(
    "suffix", [" m\u22122", " s\u22121", " \u22c5 kg⁻¹", "/kg", " cm⁻²", " s", "·h", " h", " d"]
)
def test_inverse_unit_is_not_a_standalone_result(suffix):
    new, anchors = place()
    assert faults(new, anchors, text=f"The change was 9 mg{suffix}.")
    assert faults(new, anchors, text=f"An estimate was 9 mg{suffix}. The change was \u2212 9 mg.")


@pytest.mark.parametrize(
    "caption",
    ["Table 4 units of 100 mg", "Table 4 Mass in 1000s", "Table 4 All values are logarithms"],
)
def test_numeric_or_transformed_captions_need_a_prose_source(caption):
    new, anchors = place((caption, *WORDS[1:]))
    assert faults(new, anchors)


def test_same_source_labels_do_not_justify_an_arbitrary_table_structure():
    raw, _, _ = example()
    annotated, _ = place()
    (t,) = annotated.tables
    for broken in (
        replace(t, caption="A1", columns=("A0", "A2", "A3")),
        replace(t, columns=t.columns[:-1]),
        replace(t, rows=t.rows[:1]),
        replace(t, rows=(t.rows[0], t.rows[-1][:-1])),
        replace(t, rows=(t.rows[0], ("A7", "A5", "A9"))),
    ):
        with pytest.raises(ValueError):
            tabular.attach(raw, (broken,))
