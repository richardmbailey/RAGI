"""A reviewer can read a unit without authorising substitutions of quantity or scale."""

from types import SimpleNamespace

import pytest

from super_rag.retrieval.direct_scientific_answers import checks, writer

ORIGINAL = "The afternoon contrast (6.7 ° C) exceeded the morning value (1.6 ° C)."
CLAIM = "The fitted contrasts differ by 6.7 °C \u2212 1.6 °C = 5.1 °C."


def calculation(*, x="6.7", y="1.6", z="5.1", op="x1 - x2", unit="°C"):
    return checks.Calculation(
        inputs=[checks.Operand(source="E1", value=i, unit=unit) for i in (x, y)],
        expression=op,
        result=z,
        unit=unit,
        places=None,
    )


def objection(text=CLAIM, source=ORIGINAL, comps=None, links=("E1",), mode=True):
    draft = writer.Draft(paragraphs=(writer.Paragraph(text=text, sources=links),))
    data = {
        "E1": SimpleNamespace(source_text=source),
        "E2": SimpleNamespace(source_text="Independent record."),
    }
    return checks.mechanical(
        draft,
        data,
        {1: (calculation(),) if comps is None else comps},
        interpreted=mode,
        measured=mode,
    )


@pytest.mark.parametrize("unit", ["°C", "° C", "°\u2009C", "℃"])
def test_printed_unit_is_a_word_in_the_numeric_check_only(unit):
    assert not objection(source=ORIGINAL.replace("° C", unit))
    assert not objection(text=CLAIM.replace("°C", "℃"), source=ORIGINAL.replace("° C", unit))
    assert objection(source=ORIGINAL.replace("° C", unit), mode=False)
    assert objection(links=("E2",))
    assert objection(CLAIM + ' The report prints "6.7 °C".', ORIGINAL)
    assert not objection(CLAIM + ' The report prints "6.7 ° C".', ORIGINAL)


@pytest.mark.parametrize(
    "variant",
    [
        "6.7 F",
        "6.7 C",
        "6.7 °F",
        "6.7 K",
        "6.7 °",
        "6.7 C°",
        "6.7 °Celsius",
        "6.7 k°C",
        "6.7 °C²",
        "6.7 °C⁻¹",
        "6.7 °C/h",
        "6.7 °C h-1",
        "6.7 °C per hour",
        "6.7 °C km⁻¹",
        "6.7 °C·h",
        "6.7 °C h",
        "6.7 °C m\u22122",
        "6.7 °C to 8.1 °C",
        "6.7 mol",
        "16.7 °C",
        "6.7 ± 0.2 °C",
        "6.7%",
        "\u22126.7 °C",
        "1/6.7 °C",
        "6.7\u20139.8 °C",
        "6.7 ◦\nC",
        "6.7\n° C",
        "6.7 ° Category",
        "6.7 ◦ C - comment",
        "6.7) ° C",
        "6.7/9 °C",
        "6.7 x 10³ °C",
        "6.7 °C^2",
        "6.7 ℃/s",
    ],
)
def test_changing_a_source_unit_scale_rate_or_sign_is_material(variant):
    assert objection(source=ORIGINAL.replace("6.7 ° C", variant))


@pytest.mark.parametrize(
    "incorrect",
    [
        "1.6 °C \u2212 6.7 °C = 5.1 °C",
        "6.7 °C \u2212 1.6 °C = 5.1 °F",
        "6.7 °C \u2212 1.6 °F = 5.1 °C",
        "6.7 °C + 1.6 °C = 5.1 °C",
        "6.7 °C \u2212 1.6 °C = \u22125.1 °C",
        "6.7 °C \u2212 1.6 °C = 5.1",
        "6.7 °C \u2212 1.6 °C = 5.1 °C/h",
        "6.7 °C \u2212 1.6 °C = 5.1 °C + 2 °C",
        "6.7 °C \u2212 1.6 °C = 5.1 °C per decade",
        "6.7 °C \u2212 1.6 °C = 51 °C",
        "6.7 °C \u2212 1.6 °C = 5.1 °C to 10 °C",
        "9 °C + 6.7 °C \u2212 1.6 °C = 5.1 °C",
        "6.7 °C \u2212 1.6 °C = 5.1 ◦ C",
        "5.7 °C - 0.6 °C = 5.1 °C",
    ],
)
def test_a_correct_result_elsewhere_cannot_launder_a_bad_display(incorrect):
    assert objection("We measured 5.1 °C. " + incorrect + ".")


def test_even_a_sound_calculation_needs_a_declaration():
    assert objection(comps=())
    assert objection(comps=[calculation(z="7.2")])
    assert objection(comps=[calculation(op="x2 - x1")])
    assert objection(comps=[calculation(unit="1")])
    assert not objection("Record 5.1 °C and compare two sites in figure 3.", comps=())
    assert not objection("Measure T = 5 °C.", comps=())
    assert not objection("The mean was 2.0 ± 0.5 °C (n = 14).", comps=())
    assert not objection("During 2018\u20132020, the difference was 6.7 °C \u2212 1.6 °C = 5.1 °C.")
    assert not objection("In 2018\u20132020 a temperature of T = 5 °C was reported.", comps=())
    assert list(checks.percentage.printed("At 25 °C, 9 / 12 = 75%.", measured=True)) == []
    assert not objection("We took a 10-year mean, then found " + CLAIM)
    assert not objection("In 2020 and 2021, T = 5 °C and RH = 40%.", comps=())
    assert not objection("At 9 °C or 10 °C, report T = 5 °C.", comps=())
    assert not objection("Use 6.7 °C and 1.6 °C as instrument settings.", comps=())
    assert not objection("The difference (6.7 °C \u2212 1.6 °C = 5.1 °C) is conditional.")


def test_distinct_units_and_explicit_negative_measurements():
    assert not objection(
        "The independent contrast was 6.7°F - 1.6 °F = 5.1 ℉.",
        ORIGINAL.replace("° C", "°F"),
        [calculation(unit="°F")],
    )
    assert not objection(
        "The change was \u22121.6 °C \u2212 (\u22126.7 °C) = 5.1 °C.",
        "It was \u22126.7 °C before and \u22121.6 °C afterwards.",
        [calculation(x="-1.6", y="-6.7")],
    )
    assert objection("The difference was 5.1 °C.", ORIGINAL, [calculation(unit="1")])
    assert objection("The difference was 5.1.", ORIGINAL, [calculation(unit="1")])
    assert objection("The difference was 5.1 °C.", "The maximum (6.7 ° C) was above 1.6 ± 1.6 °C.")


@pytest.mark.parametrize(
    "bad",
    [
        "6.7 ◦ C - coarse\n1.6 ◦ C - fine",
        "The trial (6.7 ◦ C) had 1.6 °C.",
        "6.7\n°C",
        "6.7\t°C",
        "6.7 °\fC",
        "6.7\u2028°C",
        "6.7\t°\tC",
        "1\u202f006.7 °C",
        "1 006.7 °C",
        "6.7 °C d",
        "6.7 °C (h⁻¹)",
        "6.7 °C [hr\u22121]",
        "6.7 °C yr\u22121",
        "6.7 °C/s",
        "6.7 °C day\u22121",
        "1.5 to 6.7 °C",
        "1.5 °C to 6.7 °C",
        "1.5 ℃ through 6.7 ℃",
        "6.7 °C through 7.2 °C",
        "(6.7 °C)/h",
        "[6.7 °C] per day",
        "(6.7 °C) h⁻¹",
        "(6.7 °C)²",
        "5\u20136.7 °C",
    ],
)
def test_unverified_glyph_layout_grouped_digit_or_denominator(bad):
    assert objection(source=bad + " and 1.6 °C.")


@pytest.mark.parametrize(
    "bad",
    [
        "6.7 K \u2212 1.6 °C = 5.1 °C.",
        "6.7 K \u2212 1.6 K = 5.1 °C.",
        "6.7 °C \u00d7 1.6 °C = 5.1 °C.",
        "6.7 °C / 1.6 °C = 5.1 °C.",
        "(6.7 °C \u2212 1.6 °C = 5.1 °C.",
        "6.7 °C \u2212 1.6 °C = 5.1 °C).",
        "6.7 kW + 6.7 °C \u2212 1.6 °C = 5.1 °C.",
        "6.7 °C - 1.6 K = 5.1 K.",
        "6.7 °C/h \u2212 1.6 °C = 5.1 °C.",
        "6.7 °C \u2212 1.6 °C/h = 5.1 °C.",
        "6.7 °c \u2212 1.6 °C = 5.1 °C.",
        "6.7 °C⁻¹ \u2212 1.6 °C = 5.1 °C.",
        "6.7 °C \u2013 1.6 °C = 5.1 °C.",
        "6.7 °C = 5.1 °C + 1.6 °C.",
        "6.7 °C \u2212 1.6 °C = 5.1 °C + x.",
        "6.7 °C \u2212 1.6 °C = 5.1 °C +.",
        "T = (6.7 °C \u2212 1.6 °C).",
        "6.7 °C/h + 6.7 °C \u2212 1.6 °C = 5.1 °C.",
        "6.7 °C ◦ 1.6 °C = 5.1 °C.",
        "6.7 °C/h \u2212 1.6 °C/h = 5.1 °C/h.",
    ],
)
def test_reject_a_partially_recognised_written_temperature_expression(bad):
    assert objection("We measured 5.1 °C. " + bad)
    assert objection(bad, comps=())


def test_only_a_standalone_count_can_use_a_dimensionless_result():
    for unit in ["℃", "℉", "◦ C"]:
        assert objection(
            "The value was 5.1. 6.7 \u2212 1.6 = 5.1 " + unit + ".",
            "6.7 and 1.6",
            [calculation(unit="1")],
        )


def test_scale_setting_is_not_automatically_the_end_of_a_range():
    assert not objection(source="It warmed to 6.7 °C. The other changed to 1.6 ℃.")
    assert not objection(
        source="It warmed by 6.7 °C to reach equilibrium. The other warmed by 1.6 °C."
    )


def test_scientific_explanation_invites_a_counterargument_without_an_extra_phase():
    from super_rag.retrieval.direct_scientific_answers import review
    from super_rag.runtime.profiles import ChatStudyOptions

    old = ChatStudyOptions(direct_answer="displays", answer_verification=True)
    new = ChatStudyOptions(direct_answer="explain", answer_verification=True)
    assert new.study_digest() != old.study_digest()
    assert "alternative" in writer.instructions("explain", writer.WRITE)
    assert "alternative" in review.directions("explain")
    assert "local" in review.directions("explain")
    assert "step1" in review.directions("explain")
    assert "unverified" in writer.instructions("explain", review.EDIT)
    assert "alternative" not in writer.LOCAL
    assert ChatStudyOptions().model_dump() == {}
