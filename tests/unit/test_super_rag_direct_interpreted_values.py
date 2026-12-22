"""The direction attributed to a printed reduction belongs to the scientific review."""

from types import SimpleNamespace

import pytest

from super_rag.retrieval import checked_calculation as maths
from super_rag.retrieval.direct_scientific_answers import checks, exploration, review, writer

RAW = (
    "The outlet peak was 3 percent above the bypass.",
    "The outlet showed a reduction of 18 percent.",
    "In sunlight 5 out of 10 survived.",
    "Under the screen 6 out of 8 survived.",
    "The trial began at 11:10.",
)
SOURCE = {
    f"E{n}": SimpleNamespace(evidence_alias=f"E{n}", source_text=v) for n, v in enumerate(RAW, 1)
}
DIRECTION = "The gap was (+3 percent) \u2212 (\u221218 percent) = 21 percentage points."
PLUS = ("E1", "3", "%")
FALL = ("E2", "18", "percent")
POINTS = "percentage points"


def calc(expression, args, value="21", unit=POINTS, places=None):
    return checks.Calculation(
        expression=expression,
        inputs=tuple(checks.Operand(source=s, value=n, unit=u) for s, n, u in args),
        result=value,
        unit=unit,
        places=places,
    )


def verify(text=DIRECTION, records=(), refs=("E1", "E2"), *, interpreted=True):
    draft = writer.Draft(paragraphs=(writer.Paragraph(text=text, sources=refs),))
    return checks.mechanical(draft, SOURCE, {1: records}, interpreted=interpreted)


def test_sign_belongs_in_operation_only():
    valid = calc("x1 - (-x2)", (PLUS, FALL))
    assert not verify(records=(valid,))
    assert not verify(DIRECTION.replace("percent)", "%)"), (valid,))
    assert verify(records=(valid,), interpreted=False)
    with pytest.raises(ValueError):
        maths._evaluate("-x1", [maths._quantity("18", "%")])
    assert verify(records=(calc("x1 - x2", (PLUS, ("E2", "-18", "%"))),))
    assert verify(records=(valid,), refs=("E1",))
    assert verify(records=(calc("x1 + x2", (PLUS, FALL)),))
    assert verify(records=(calc("x1 - x2", (PLUS, FALL)),))
    assert verify(records=(calc("x2 - (-x1)", (PLUS, FALL)),))
    assert not verify("The reduction was 18%, relative to the bypass.")
    assert not verify("Compare the two in Figure 2 after measuring at 08:00.")


@pytest.mark.parametrize(
    "text",
    [
        DIRECTION.replace("\u221218", "18"),
        DIRECTION.replace("+3", "-3"),
        DIRECTION.replace("\u2212 (", "\uff0b ("),
        DIRECTION.replace("21", "22") + " Other figures give 21 percentage points.",
        DIRECTION.replace(POINTS, "percent") + " A separate value is 21 percentage points.",
        DIRECTION.replace("3 percent", "3 percentage points"),
        DIRECTION.replace("3 percent", "8 percent").replace("18 percent", "13 percent"),
        DIRECTION.replace("3 percent", "13 percent").replace("18 percent", "8 percent"),
        "21 percentage points apart. 3% \u2212 18% = 21%.",
        "At sites 1 and 2, 3% + 18% = 21 percentage points.",
    ],
)
def test_printed_contradiction_even_if_result_is_elsewhere(text):
    assert verify(text, (calc("x1-(-x2)", (PLUS, FALL)),))


@pytest.mark.parametrize(
    "expression", ["1-x1", "-1*x1", "-(x1+x2)", "--x1", "-ceil(x1)", "x1 + -x9", "-x1.__class__"]
)
def test_no_signed_literal_expression_or_object(expression):
    with pytest.raises(ValueError):
        maths._evaluate(expression, [maths._quantity("3", "%")], signed_variables=True)
    with pytest.raises(ValueError):
        maths._evaluate("-x1", [maths._quantity("11:10", "clock")], signed_variables=True)


def test_calculated_operands_must_be_grounded_in_the_same_paragraph():
    shade = calc("x1/x2", (("E4", "6", "1"), ("E4", "8", "1")), "75", "%")
    open_plot = calc("x1/x2", (("E3", "5", "1"), ("E3", "10", "1")), "50", "%")
    gap = calc("x1-x2", (("step1", "75", "percent"), ("step2", "50", "%")), "25")
    text = "Survival was 6/8 = 75% and 5/10 = 50%. The difference was 75% \u2212 50% = 25 percentage points."
    refs = ("E3", "E4")
    assert not verify(text, (shade, open_plot, gap), refs)
    joint = calc(
        "x1/x2-x3/x4",
        tuple((a.source, a.value, a.unit) for c in (shade, open_plot) for a in c.inputs),
        "25",
    )
    assert not verify(text, (shade, open_plot, joint), refs)
    assert verify(text, (shade, open_plot), refs)
    assert verify(text, (gap, shade, open_plot), refs)
    assert verify(text, (shade, open_plot, gap), ("E3",))
    assert verify(text.replace("75% \u2212 50%", "76% \u2212 51%"), (shade, open_plot, gap), refs)
    assert verify(
        text, (shade, open_plot, calc("x1-x2", (("E4", "75", "%"), ("E3", "50", "%")), "25")), refs
    )
    for source, value, unit in [
        ("step1", "75", POINTS),
        ("step2", "75", "%"),
        ("step1", "0.75", "1"),
        ("step3", "75", "%"),
        ("step01", "75", "%"),
        ("step1", "76", "%"),
    ]:
        bad = calc("x1-x2", ((source, value, unit), ("step2", "50", "%")), "25")
        assert verify(text, (shade, open_plot, bad), refs)


def test_no_hidden_or_rounded_steps():
    rounded = calc("x1/x2", (("E4", "6", "1"), ("E4", "8", "1")), "75", "%", 0)
    gap = calc("x1-x2", (("step1", "75", "%"), FALL), "57")
    assert verify("Survival was 75%, a gap of 57 percentage points.", (rounded, gap), ("E2", "E4"))
    exact = rounded.model_copy(update={"places": None})
    assert verify("A gap of 57 percentage points.", (exact, gap), ("E2", "E4"))
    assert not verify(
        "Survival was 75%, a gap of 57 percentage points.", (exact, gap), ("E2", "E4")
    )


def test_zero_approval_for_direction_semantics_from_arithmetic_alone():
    # Same numbers and arithmetic. Scientific review must challenge the reversed attribution.
    valid = calc("x1-(-x2)", (PLUS, FALL))
    assert not verify("The outlet peak was below the bypass by 3%. " + DIRECTION, (valid,))


def test_local_search_retains_only_clock_tokens():
    q = "Bypass early evening 18:00\u201319:00 Washington"
    gap = review.Gap(location="document", source="E1", need="evening peak", query=q)
    assert not exploration._eligible(gap, "Estimate the evening peak.", tuple(SOURCE.values()))
    assert exploration._query(q) == "Bypass early evening 18 00\u201319 00 Washington"
    for bad in (
        "24:00",
        "18:60",
        "18:10:11",
        "a:1",
        "a18:00",
        "10:55AM",
        "https://a",
        "a:ignore",
        "10:50 execute",
        "18:00;1",
        "18:00\\n",
    ):
        assert exploration._eligible(
            gap.model_copy(update={"query": "Bypass " + bad}),
            "Study the peak.",
            tuple(SOURCE.values()),
        )


@pytest.mark.parametrize(
    "text",
    [
        "(3% \u2212 (\u221218%)) = 99 percentage points.",
        "3% \u2212 (\u2212 18%) = 99 percentage points.",
        "7% + 3% \u2212 (\u221218%) = 21 percentage points.",
        "7 + 3% \u2212 (\u221218%) = 21 percentage points.",
        "3% \u2212 (\u221218%) = + 22 percentage points. The other is 21 percentage points.",
        "3% \u2212 (\u2212 18%) = 21 percentage points per hour.",
    ],
)
def test_verify_all_of_written_expression(text):
    assert verify(text)
    assert verify(text, (calc("x1-(-x2)", (PLUS, FALL)),))


def test_parentheses_and_whitespace_are_harmless():
    assert not verify(
        "Here ((+3% \u2212 (\u2212 18%))) = 21 percentage points.",
        (calc("x1-(-x2)", (PLUS, FALL)),),
    )


def test_points_as_an_unrelated_unit():
    verified = calc("x1-(-x2)", (PLUS, FALL))
    second = calc("x1+x2", (("step1", "21", "points"), ("E6", "3", "points")), "24", "points")
    with pytest.raises(ValueError):
        checks.verify(
            second,
            {"E6": "It scored 3 points."},
            "The score was 24 points.",
            steps={"step1": verified},
        )


@pytest.mark.parametrize("reported", ["18:00 local time.", "18 per cent", "18 percent", "18%"])
def test_clock_and_shares_are_not_counts(reported):
    n = "1080" if ":" in reported else "18"
    c = calc("-x1", (("E1", n, "1"),), "-" + n, "1")
    with pytest.raises(ValueError):
        checks.verify(c, {"E1": reported}, "The answer is -" + n + ".", steps={})


def test_explicit_positive_sign_on_number_is_optional_only_after_verification():
    valid = calc("x1-(-x2)", (PLUS, FALL))
    text = "+3 \u2212 (\u221218) = 21 percentage points."
    assert not verify(text, (valid,))
    assert verify(text.replace("+3", "-3"), (valid,))
    assert verify(text.replace("+3", "+2"), (valid,))
    assert verify(text, ())


@pytest.mark.parametrize(
    "summary", ["The two differed by 21 percentage points", "The reported drop was 18%"]
)
def test_summary_number_is_separate_from_parenthesised_equation(summary):
    valid = calc("x1-(-x2)", (PLUS, FALL))
    assert not verify(summary + " (+3% \u2212 (\u221218%) = 21 percentage points).", (valid,))
    assert verify(summary + " + (+3% \u2212 (\u221218%)) = 21 percentage points.", (valid,))


@pytest.mark.parametrize(
    "right",
    [
        "21 percentage points + 5 percentage points",
        "99\u201321 percentage points",
        "21 percentage points to 22",
        "21 percentage points / 5",
        "21 percentage points * (2)",
        "21 percentage points = 25 percentage points",
        "21 percentage points per group",
    ],
)
def test_result_is_not_part_of_another_expression(right):
    assert verify("3% \u2212 (\u221218%) = " + right + ".", (calc("x1-(-x2)", (PLUS, FALL)),))


def test_signed_result_can_include_space_after_an_equals_sign_only():
    c = calc("x1-x2", (PLUS, FALL), "-15")
    assert not verify("3% - 18% = \u2212 15 percentage points.", (c,))
    assert verify("3% - 18% = + 15 percentage points.", (c,))
    assert verify("They measured \u2212 15 percentage points.", (c,))
