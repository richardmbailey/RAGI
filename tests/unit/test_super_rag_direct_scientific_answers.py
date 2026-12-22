"""Exact checks cannot resolve a treatment label or an incomplete observation."""

from types import SimpleNamespace

import pytest

from super_rag.retrieval.direct_scientific_answers.checks import Calculation, mechanical, verify
from super_rag.retrieval.direct_scientific_answers.writer import Draft, Paragraph

BASIS = {
    "E1": "Under shade 135 of 180 survived.",
    "E2": "Open frames had 90 survivors of 180.",
    "E3": "The original length was 2 km.",
    "E4": "The inlet was 50 m long.",
}


def calc(
    expr="x1/x2",
    values=(("E1", "135", "1"), ("E1", "180", "1")),
    result="75",
    unit="%",
    places=None,
):
    return Calculation(
        expression=expr,
        inputs=tuple(dict(source=s, value=v, unit=u) for s, v, u in values),
        result=result,
        unit=unit,
        places=places,
    )


def test_number_roles_and_arithmetic_are_distinct():
    verify(calc(), BASIS, "Under the screen 75% survived.")
    verify(
        calc(), BASIS, "In the open 75% survived."
    )  # same arithmetic, false scientific assertion
    verify(
        calc(
            "x1/x2 - x3/x4",
            (("E1", "135", "1"), ("E1", "180", "1"), ("E2", "90", "1"), ("E2", "180", "1")),
            "25",
            "percentage points",
        ),
        BASIS,
        "The gap was 25 percentage points.",
    )
    verify(calc("x1", (("E3", "2", "km"),), "2000", "m"), BASIS, "This is 2000 m.")
    verify(
        calc("x1+x2", (("E3", "2", "km"), ("E4", "50", "m")), "2.05", "km"),
        BASIS,
        "In all, 2.05 km.",
    )
    verify(
        calc("x1/x2", (("E1", "135", "1"), ("E2", "90", "1")), "1.5", "1"),
        BASIS,
        "The ratio is 1.5.",
    )
    verify(
        calc("x1/x2", (("E2", "90", "1"), ("E1", "135", "1")), "66.7", "%", 1),
        BASIS,
        "About 66.7%.",
    )


@pytest.mark.parametrize(
    "record,text",
    [
        (calc(result="50"), "In all, 50%."),
        (calc(), "In all, 175%."),
        (calc(), "In all, 75 percentage points."),
        (calc(values=(("E1", "35", "1"), ("E1", "180", "1"))), "In all, 75%."),
        (calc(values=(("E2", "135", "1"), ("E1", "180", "1"))), "In all, 75%."),
        (calc("x1", (("E3", "2", "m"),), "2", "m"), "Length 2 m."),
        (calc("x1", (("E3", "2", "km"),), "2000", "kg"), "Mass 2000 kg."),
        (calc("x1", (("E3", "2", "km"),), "2000", "m"), "Speed 2000 m/s."),
        (calc("x1/(x2-x2)"), "In all, 75%."),
        (calc("__import__('os')"), "In all, 75%."),
        (calc("x1/x2", (("E2", "90", "1"), ("E1", "135", "1")), "66.6", "%", 1), "In all, 66.6%."),
    ],
)
def test_reject_missing_wrong_or_unsupported_calculation(record, text):
    with pytest.raises(ValueError):
        verify(record, BASIS, text)


def check(text, refs=("E1",), calc_records=()):
    rows = {k: SimpleNamespace(source_text=v) for k, v in BASIS.items()}
    draft = Draft(paragraphs=(Paragraph(text=text, sources=refs),))
    return mechanical(draft, rows, {1: calc_records})


def test_direct_quotation_and_location_use_only_this_paragraphs_evidence():
    assert not check('The source says "135 of 180 survived."')
    assert check('The source says "135 of 180 survived."', ("E2",))
    assert check("Survival was “certain”.")
    assert check('The study says "135 of 180')
    assert check("See [3].")
    assert check("No source.", ())
    assert check("Unknown source.", ("E999",))
    assert check("Duplicated.", ("E1", "E1"))
    assert check("135 / 180 = 75%.")
    assert not check("135 / 180 = 75%.", calc_records=(calc(),))
    assert check("135 / 180 = 75%.", ("E2",), (calc(),))


@pytest.mark.parametrize(
    "text",
    [
        "Figure 2 and Table 3 name the examples.",
        "Compare the two at a common time.",
        "A proposed check could inspect three sites.",
        "Site A12 is the control.",
    ],
)
def test_no_lexical_quantitative_veto_on_references_or_procedures(text):
    assert not check(text)


def test_printed_arithmetic_cannot_be_replaced_by_a_different_calculation():
    assert check("90 / 180 = 75%.", ("E1", "E2"), (calc(),))
    assert check("135 / 180 = 75.", ("E1",), (calc(),))
    assert not check("The original sample (n = 180) included 135 survivors.")
    assert not check("The authors report P = 0.01.")


def test_result_elsewhere_does_not_excuse_the_wrong_units_in_an_equality():
    assert check("135 / 180 = 75 kg, with 75% in the control.", calc_records=(calc(),))
    assert check("135 / 180 = 75 percentage points. Another share was 75%.", calc_records=(calc(),))
    assert not check("135 / 180 = 75% of the sample.", calc_records=(calc(),))
    assert not check("135 / 180 \u00d7 100 = 75%.", calc_records=(calc(),))
    assert check("135 / 180 \u00d7 10 = 75%.", calc_records=(calc(),))


def test_parentheses_protect_the_actual_operation():
    assert check("(90 / 180) = 75%.", ("E1", "E2"), (calc(),))
    assert check("(90 / 180) = 75%.", ("E1", "E2"))
    assert not check("(135 / 180) = 75%.", calc_records=(calc(),))
    assert not check("(135 / 180) \u00d7 100 = 75%.", calc_records=(calc(),))
    total = calc("x1/(x2+x2)", (("E1", "135", "1"), ("E2", "90", "1")))
    assert not check("135 / (90 + 90) = 75%.", ("E1", "E2"), (total,))
    assert check("135 / 90 + 90 = 75%.", ("E1", "E2"), (total,))


@pytest.mark.parametrize("marker", ["[7, 8]", "[ E1, E2 ]", "[1-4]", "[7\u20138]", "[1; 3]"])
def test_reserved_citation_marker_lists_cannot_masquerade_as_real_links(marker):
    assert check("A result " + marker + ".")


@pytest.mark.parametrize(
    "marker", ["pp. 8\u20139", "pages 7-9", "page 1\u201345", "p. 1, 90", "page 1 and 8"]
)
def test_page_range_cannot_extend_beyond_bound_location(marker):
    rows = {"E1": SimpleNamespace(source_text="Original", citation_label="[trial.pdf, page 1]")}

    def issues(location):
        return mechanical(
            Draft(paragraphs=(Paragraph(text="On " + location + ".", sources=("E1",)),)), rows, {}
        )

    assert issues(marker)
    assert not issues("page 1")
