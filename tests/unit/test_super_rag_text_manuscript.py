"""Publication and editing of invented results, with no library or application calls."""

from dataclasses import replace
from hashlib import sha256

import pytest

from super_rag.library.citation_presentation import CitationPresentationSource
from super_rag.retrieval.direct_scientific_answers import manuscript as m
from super_rag.retrieval.direct_scientific_answers import reading as r
from super_rag.retrieval.direct_scientific_answers.checks import Calculation, Operand


def fixture(n=4):
    original = []
    anchors = {}
    for doc in ["experiment", "test"]:
        for i in range(n):
            page = 1 + i // 2 if n <= 10 else 1
            text = (
                "The light group comprised 10 trees.",
                "Five of them survived.",
                "The reference comprised 5 seeds.",
                "Eight dead leaves remained.",
            )[i % 4]
            key = f"id-{doc}-{i}"
            row = r.Line(
                doc,
                doc + ".pdf",
                page,
                i,
                key,
                "sha256:" + sha256(text.encode()).hexdigest(),
                text,
                key,
                "local",
            )
            original.append(row)
            anchors[key] = CitationPresentationSource(
                evidence_id=key,
                document_id=doc,
                document_name=row.title,
                saved_project_version_id="local",
                page_index=page - 1,
                source_leaf_id=key,
            )
    return r.reading(tuple(original)), anchors


def paragraph(text, refs):
    return r.Paragraph(text=text, references=list(refs))


def sample():
    return r.Draft(
        paragraphs=[
            paragraph("The light group comprised 10 trees.", ["A0"]),
            paragraph("Five survived.", ["A0-1", "B2"]),
            paragraph("There were 5 seeds.", ["A2"]),
        ]
    )


def example():
    b, loc = fixture()
    return b, m.present(b, loc, sample())


def test_display_grouping_never_gives_an_unrelated_unit_credit_for_a_page():
    b, s = example()
    assert s.text == "\n\n".join(x.text for x in sample().paragraphs)
    assert s.sources == ("id-experiment-0", "id-experiment-1", "id-test-2", "id-experiment-2")
    assert [x.reference_numbers for x in s.presentation.units] == [(1,), (1, 2), (3,)]
    check = s.checking()
    assert check["shown"] == s.presentation.plain_text
    assert check["links"] == [{"1": ["A0"]}, {"1": ["A0", "A1"], "2": ["B2"]}, {"3": ["A2"]}]
    assert list(s.material(b, 1)) == ["A0"]
    assert "A1" in s.material(b, 2)
    for number in [0, 4, -1]:
        with pytest.raises(ValueError):
            s.material(b, number)


@pytest.mark.parametrize("ref", ["A099", "B9", "A1-2", "A2-1", "B1-2", ""])
def test_authority_is_not_applied_to_missing_or_cross_page_citations(ref):
    b, loc = fixture()
    assert 1 in m.link_problems(b, r.Draft(paragraphs=[paragraph("Text", [ref])]))
    with pytest.raises(ValueError):
        m.present(b, loc, r.Draft(paragraphs=[paragraph("Text", [ref])]))


def test_overlapping_evidence_is_bound_once_and_technical_limit_is_explicit():
    b, loc = fixture(101)
    d = r.Draft(paragraphs=[paragraph("First", ["A1-80", "A70-100"])])
    assert len(m.present(b, loc, d).sources) == 100
    assert not m.link_problems(b, d)
    d = r.Draft(paragraphs=[paragraph("Other", ["A0-100"])])
    assert "101" in str(m.link_problems(b, d)[1])
    with pytest.raises(ValueError):
        m.present(b, loc, d)
    b, loc = fixture(401)
    many = r.Draft(
        paragraphs=[
            paragraph("Group " + str(i), [f"{doc}{i}-{i + 99}"])
            for i in range(0, 400, 100)
            for doc in "AB"
        ]
    )
    assert set(m.link_problems(b, many)) == set(range(1, 9))


def test_location_and_wording_cannot_drift():
    b, loc = fixture()
    key = "id-experiment-1"
    for change in [
        "page_index",
        "document_name",
        "source_leaf_id",
        "evidence_id",
        "document_id",
        "saved_project_version_id",
    ]:
        fake = {
            **loc,
            key: loc[key].model_copy(update={change: 9 if change == "page_index" else "changed"}),
        }
        with pytest.raises(ValueError):
            m.present(b, fake, sample())
    s = m.present(b, loc, sample())
    changed = dict(b.index)
    changed["A1"] = replace(changed["A1"], text="Four survived.")
    with pytest.raises(ValueError):
        s.material(replace(b, index=changed), 2)


def example_calculation():
    args = [Operand(source=k, value=v, unit="1") for k, v in (("A2", "5"), ("A0", "10"))]
    return Calculation(expression="x1/x2", inputs=tuple(args), result="50", unit="%", places=None)


def proof(text, refs, calcs):
    b, loc = fixture()
    candidate = r.Draft(paragraphs=[paragraph(text, refs), sample().paragraphs[0]])
    s = m.present(b, loc, candidate)
    return m.faults(s, b, "By how much?", calcs)


def test_calculation_checks_own_origins_arithmetic_and_quotes_independently_of_judgement():
    c = example_calculation()
    refs = ["A0", "A2"]
    text = "5 out of 10 gives 50%."
    assert not proof(text, refs, {1: (c,)})
    assert proof(text, ["A2"], {1: (c,)})
    assert proof(text, refs, {1: (c.model_copy(update=dict(expression="x2/x1")),)})
    assert proof(text.replace("50", "55"), refs, {1: (c,)})
    assert proof("The “five surviving trees” were counted.", ["A1"], {})
    assert not proof("It says “Five of them survived.”", ["A1"], {})
    assert proof("It says “Five of them survived.”", ["A0"], {})
    assert not proof("The group comprised 10 trees.", ["A0"], {})
    assert proof("The result was 6 - 4 = 3.", ["A0"], {})
    assert proof("The result was 5 - 2 = 3.", ["A0"], {})
    with pytest.raises(ValueError):
        proof(text, refs, {9: (c,)})


def test_changes_and_link_repairs_are_local_and_preserve_the_draft():
    d = sample()
    first = d.model_dump_json()
    one = m.References(paragraph=2, references=["A1"])
    changed = m.relink(d, [one], {2})
    assert changed.paragraphs[1].text == d.paragraphs[1].text
    assert changed.paragraphs[1].references == ["A1"]
    assert changed.paragraphs[0] == d.paragraphs[0]
    for updates in (
        [],
        [one, one],
        [one.model_copy(update=dict(paragraph=0))],
        [one.model_copy(update=dict(paragraph=1))],
    ):
        with pytest.raises(ValueError):
            m.relink(d, updates, {2})
    replacement = m.Change(
        paragraph=2,
        replacement=[paragraph("Correction.", ["A0"]), paragraph("Limitation.", ["A2"])],
    )
    updated = m.edit(changed, [replacement], {2})
    assert updated.paragraphs == [d.paragraphs[0], *replacement.replacement, d.paragraphs[2]]
    assert d.model_dump_json() == first
    for changes in (
        [],
        [replacement, replacement],
        [replacement.model_copy(update=dict(paragraph=3))],
        [replacement.model_copy(update=dict(paragraph=0))],
    ):
        with pytest.raises(ValueError):
            m.edit(changed, changes, {2})


@pytest.mark.parametrize(
    "text", ["First.\u2029Hidden.", "First.\u2028Hidden.", "Claim [A0].", "Claim [A1-3, B4]."]
)
def test_no_second_paragraph_or_injected_link(text):
    assert proof(text, ["A1"], {})


def test_legacy_failure_order():
    from super_rag.retrieval.direct_scientific_answers import checks, writer

    old = writer.Draft(paragraphs=(writer.Paragraph(text="text [2]", sources=("E99",)),))
    errors = checks.mechanical(old, {}, {})
    assert errors[1][0].startswith("Use a plain paragraph")
    assert errors[1][1].startswith("Supply distinct")


def test_no_two_bindings_for_a_leaf_or_two_versions_of_one_paper():
    book, _ = fixture()
    first, second, *later = book.index.values()
    for bad in [
        replace(second, version="old"),
        replace(second, leaf=first.leaf),
        replace(second, version="", leaf=""),
    ]:
        with pytest.raises(ValueError):
            r.reading((first, bad, *later))


@pytest.mark.parametrize("unit", ["mag", "daltons", "pixels", "ticks"])
@pytest.mark.parametrize("equal", [True, False])
def test_checked_equation_can_keep_the_same_named_unit_on_both_sides(unit, equal):
    a, b = ("0.6", "0.6") if equal else ("0.3", "0.9")
    text = f"{a} {unit} + {b} {unit} = 1.2 {unit}."

    def checked(display=text, source_unit=unit, operation="x1+x2", output="1.2", include=True):
        originals, loc = fixture()
        lines = list(originals.index.values())
        for n, value in enumerate((a, b)):
            source = f"The contribution was ~{value} {source_unit}."
            lines[n] = replace(
                lines[n], text=source, digest="sha256:" + sha256(source.encode()).hexdigest()
            )
        book = r.reading(tuple(lines))
        args = tuple(Operand(source=f"A{n}", value=x, unit=unit) for n, x in enumerate((a, b)))
        calc = Calculation(expression=operation, inputs=args, result=output, unit=unit, places=None)
        draft = r.Draft(paragraphs=[paragraph(display, ["A0", "A1"])])
        shown = m.present(book, loc, draft)
        return m.faults(shown, book, "What is the sum?", {1: (calc,)} if include else {})

    assert not checked()
    assert checked(include=False)
    assert checked(text.replace("1.2", "1.3"), output="1.3")
    assert checked(text.replace(" + ", " - "))
    assert checked(text.replace(unit, "other", 1))
    assert checked(text.replace(f"{b} {unit} =", f"{b} counts ="))
    assert checked(text.replace(f"1.2 {unit}", "1.2 other") + f" This is 1.2 {unit}.")
    assert checked(source_unit="other")
    assert checked(f"{a} {unit} / 1 + " + text)
    assert checked(text[:-1] + " per hectare.")
    for prefix in ["2(", "2.5(", "(1+1)(", "-2( (", "4 divided by (", "3 multiplied by ("]:
        assert checked(
            prefix + text.replace(" = ", ")" * (prefix.count("(") - prefix.count(")")) + " = ")
        )
    assert not checked("Case 2: (" + text.replace(" = ", ") = "))
    assert checked(f"2 {unit} plus " + text)
    assert checked(f"4 {unit} minus (" + text.replace(" = ", ") = "))
    assert checked(f"3 {unit} times (" + text.replace(" = ", ") = "))
    assert checked("2 " + text)
    assert checked(f"2 {unit} +" + text)
    assert checked(f"2 {unit} (" + text.replace(" = ", ") = "))
    assert checked(f"2 {unit} of material +" + text)
    assert not checked("The change was +" + text)
    assert not checked("The fitted value was " + text)
    assert not checked("The result was (" + text.replace(" = ", ") = "))
    if not equal:
        assert checked(f"{b} {unit} + {a} {unit} = 1.2 {unit}.")
