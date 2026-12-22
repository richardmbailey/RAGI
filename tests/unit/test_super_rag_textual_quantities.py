"""Scientific meaning remains an independent judgement after the calculation passes."""

import pytest

from tests.fixtures.quantities import PROBES


@pytest.mark.parametrize("probe", PROBES, ids=lambda item: item.issue)
def test_numeric_proof(probe):
    errors = probe.check(True)
    assert (not errors) == probe.valid, errors


def test_normalising_does_not_change_the_meaning_of_products_or_an_interval():
    from super_rag.retrieval.direct_scientific_answers.quantities import numeric, source

    assert numeric("3 \u00d7 100") == "3 \u00d7 100"
    assert numeric("2 \u00d7 10^6") == "2000000"
    assert "2.5" not in source("2.5 \u00d7 10 \u22123 Pa")
    assert "3650" in source("3650 \u00b1 25 K") and "25" not in source("3650 \u00b1 25 K")
    assert "3550 K" not in source("3550\n\u00b1 25 K")
    assert numeric("12 km 217\u201318") == "12 km 217\u201318"


@pytest.mark.parametrize(
    "show",
    [
        "3650 K\u22123600 K=50 K.",
        "3650 K \u2212 (3600 K) = 50 K.",
        "3650 K - 3600 K = 50.0 K.",
        "3650 K \u2212 3600 K = 50 K.",
    ],
)
def test_spacing_and_parentheses_around_a_complete_operand(show):
    from tests.fixtures.quantities import KELVIN

    assert not KELVIN.alter("spelling", display=show).check(True)
    assert KELVIN.alter("spelling", display=show.replace("3600", "3650")).check(True)


@pytest.mark.parametrize(
    "bad",
    [
        "3650 K - 3600 K = 50 K/day. The actual change is 50 K.",
        "3650 K - 3600 K = 50 K h\u207b\u00b9. The temperature change is 50 K.",
        "3650 K - 3600 K = 50 K per year. The temperature change is 50 K.",
        "3650 K - 3600 K = 50 K \u00d7 10. Independent reading 50 K.",
        "3650 K - 3600 K = 50 K + 3 K. The difference is 50 K.",
        "3650 K + (3600 K) = 50 K.",
        "1.5 \u00d7 (3650 K - 3600 K) = 50 K.",
        "3650 K - 3600 K = 50.0000000000000000001 K. Another result is 50 K.",
        "3650 K - 3600 K = 50 mK. Another change is 50 K.",
    ],
)
def test_units_must_not_borrow_a_result_elsewhere(bad):
    from tests.fixtures.quantities import KELVIN

    assert KELVIN.alter("damaged", display=bad).check(True)


def test_the_arithmetic_cannot_establish_which_trial_was_randomised():
    from tests.fixtures.quantities import GAP

    for name in ("nonrandom allocation", "random allocation"):
        # Same exact calculation. Only checking the study can decide this.
        assert not GAP.alter("roles", display=name + ". " + GAP.display).check(True)


@pytest.mark.parametrize(
    "marker", ["10^-3", "10^\u22123", "10⁻³", "10 ^ -3", "2^\u22123", "r^-3", "10⁰ x 10^-3"]
)
def test_an_exponent_cannot_become_a_signed_measurement(marker):
    from tests.fixtures.quantities import BAD

    bad = BAD.alter(
        "part of an exponent",
        texts=(f"Pressure {marker} Pa.",),
        display="Pressure was -3 Pa.",
        inputs=(("-3", "Pa"),),
        unit="Pa",
        result="-3",
    )
    assert bad.check(True)


@pytest.mark.parametrize(
    "tail",
    [
        "million",
        " + 1",
        " K",
        "%",
        "/3",
        "e-3",
        " \u00d7 3",
        " * 4",
        " \u2212 1",
        " \u00d7 10",
        " day⁻¹",
        "^2",
        " + x",
    ],
)
def test_the_result_at_the_equals_sign_is_checked_for_extra_terms(tail):
    from tests.fixtures.quantities import COUNTS

    assert COUNTS.alter("tail", display=f"2500 / 1000 = 2.5 {tail}. The ratio was 2.5.").check(True)


@pytest.mark.parametrize(
    "unit,result", [("L", "2000"), ("mL", "2000000"), ("cm³", "2000000"), ("m3", "2")]
)
def test_equivalence_between_volume_units(unit, result):
    from tests.fixtures.quantities import AREA

    valid = AREA.alter(
        "volume",
        valid=True,
        texts=("Volume was 2 m³.",),
        inputs=(("2", "m³"),),
        result=result,
        unit=unit,
        display=f"That corresponds to {result} {unit}.",
    )
    assert not valid.check(True)
    assert valid.alter("missing factor", result="20", display=f"The volume was 20 {unit}.").check(
        True
    )


def test_a_ratio_with_parenthesised_complete_operands_keeps_its_direction():
    from tests.fixtures.quantities import BAD, KELVIN, PRESSURE, TEMP

    assert not PRESSURE.alter("ratio", display="(0.0025 Pa) / (0.00125 Pa) = 2.").check(True)
    assert PRESSURE.alter("reversed", display="(0.00125 Pa) / (0.0025 Pa) = 2.").check(True)
    assert KELVIN.alter("sign", display="3650 K +3.6e3 K = 50 K.").check(True)
    assert KELVIN.alter("dim", texts=("The fit was 3650 K s⁻².", KELVIN.texts[1])).check(True)
    assert TEMP.alter("dim", display="The change was 50 K s⁻².").check(True)
    assert BAD.alter("count", texts=("The fit used 2.5/3.",)).check(True)
    assert BAD.alter("denominator", texts=("The fit used 7/2.5.",)).check(True)


def test_explicit_power_without_coefficient_is_one_number():
    from tests.fixtures.quantities import BAD

    for num in ("10^-3", "10⁻³", "10 ^ \u22123"):
        assert not BAD.alter(
            "power",
            texts=(f"Pressure {num} Pa.",),
            display="Pressure was 0.001 Pa.",
            inputs=(("0.001", "Pa"),),
            unit="Pa",
            result="0.001",
        ).check(True)


@pytest.mark.parametrize(
    "expression,accepted",
    [
        ("(2500 / 1000 = 2.5).", True),
        ("(2500 / 1000) = 2.5.", True),
        ("(2500 / 1000 = 2.5.", False),
        ("(1000 / 2500 = 2.5).", False),
        ("2500 / 1000 = 2.5).", False),
        ("2500 / 1000 = 2.5.", True),
    ],
)
def test_parenthesis_around_the_whole_operation(expression, accepted):
    from tests.fixtures.quantities import COUNTS

    errors = COUNTS.alter("outer", display="In the sample " + expression).check(True)
    assert (not errors) == accepted


@pytest.mark.parametrize("power", ["^2", "^-1", "s⁻²", "^3"])
def test_lost_or_ambiguous_powers_are_never_plain_measurements(power):
    from tests.fixtures.quantities import KELVIN

    assert KELVIN.alter(
        "unit power", texts=(f"The first fit was 3650 K{power}.", KELVIN.texts[1])
    ).check(True)


@pytest.mark.parametrize("suffix", [" + 10%", " / 60", " x 2", " per hour", " + (4%)"])
def test_percent_is_also_checked_at_its_own_result(suffix):
    from tests.fixtures.quantities import COUNTS

    ex = COUNTS.alter(
        "ratio",
        texts=("75 survived.", "100 entered."),
        inputs=(("75", "1"), ("100", "1")),
        unit="%",
        result="75",
    )
    assert not ex.alter("good", display="75 / 100 = 75%.").check(True)
    assert ex.alter("bad", display=f"75 / 100 = 75%{suffix}. Another result was 75%.").check(True)


@pytest.mark.parametrize("unit", ["K s^-1", "K m^2", "K mol ^ -1", "K s^-2"])
def test_source_power_on_the_next_unit_is_not_a_plain_temperature(unit):
    from tests.fixtures.quantities import KELVIN

    assert KELVIN.alter("units", texts=(f"The fit was 3650 {unit}.", KELVIN.texts[1])).check(True)


@pytest.mark.parametrize(
    "spelling", ["2.5e-3Pa", "2.5E\u22123Pa", "2.5\u00d710^-3Pa", "2.5\u00d710⁻³Pa"]
)
def test_compact_pressure_exponent_always_belongs_to_the_coefficient(spelling):
    from tests.fixtures.quantities import BAD, PRESSURE

    text = f"Pressure was {spelling}."
    for value in ("3", "-3"):
        assert BAD.alter(
            "partial",
            texts=(text,),
            inputs=((value, "Pa"),),
            result=value,
            unit="Pa",
            display=f"Pressure was {value} Pa.",
        ).check(True)
    assert not PRESSURE.alter("compact", texts=(text, PRESSURE.texts[1])).check(True)


@pytest.mark.parametrize("tail", [" Million", "-million", " MILLION", "\u2013million", " million"])
def test_scaled_quantity_cannot_become_a_bare_count(tail):
    from tests.fixtures.quantities import BAD

    assert BAD.alter("scaled", texts=(f"Population of 2.5{tail}.",)).check(True)


@pytest.mark.parametrize(
    "lhs,rhs,ok", [("(", ")", True), ("(", "", False), ("", ")", False), ("(", ") + 10%", False)]
)
def test_parentheses_enclose_the_unit_as_well_as_the_amount(lhs, rhs, ok):
    from tests.fixtures.quantities import COUNTS

    ex = COUNTS.alter(
        "ratio",
        texts=("75 survived.", "100 entered."),
        inputs=(("75", "1"), ("100", "1")),
        unit="%",
        result="75",
        display=f"{lhs}75 / 100 = 75%{rhs}.",
    )
    assert (not ex.check(True)) == ok


def counted(show):
    from tests.fixtures.quantities import COUNTS

    return COUNTS.alter(
        "counted proportions",
        texts=("42 live colonies remained in the treatment.", "There were 120 original cultures."),
        inputs=(("42", "1"), ("120", "1")),
        unit="%",
        result="35",
        display=show,
    )


@pytest.mark.parametrize(
    "lhs",
    [
        "42 / 120",
        "42 live colonies ÷ 120 original cultures",
        "42 colonies / 120",
        "42 ÷ 120 cultures",
        "42 surviving two-day colonies / 120 cultures",
    ],
)
@pytest.mark.parametrize(
    "rhs",
    [
        "35% under shade.",
        "35% in this group.",
        "35 percent for the controls.",
        "35% and the contrast was small.",
    ],
)
def test_valid_rate_with_explanation(lhs, rhs):
    # Noun labels and treatment identity remain part of the scientific review.
    assert not counted(f"{lhs} = {rhs}").check(True)


@pytest.mark.parametrize(
    "equation",
    [
        "42 live colonies ÷ 120 cultures = 53%",
        "42 live colonies ÷ 120 cultures = 35 percentage points",
        "42 kg ÷ 120 cultures = 35%",
        "42 million colonies ÷ 120 cultures = 35%",
        "42 colonies per hour ÷ 120 cultures = 35%",
        "42 colonies ÷ 120 million cultures = 35%",
        "42 colonies ÷ 120 cultures = 35% per year",
        "42 colonies ÷ 120 cultures = 35% + 4%",
        "42 colonies ÷ 120 cultures = 35% \u2212 8%",
        "42 colonies ÷ 120 cultures = 35% \u00d7 10",
        "42 colonies ÷ 120 cultures = 35% / 2",
        "42 colonies ÷ 120 cultures = 35% yr⁻¹",
        "42 colonies ÷ 120 cultures = 35% ± 10%",
        "42 colonies ÷ 120 cultures = 35% to 65%",
        "42 live colonies ÷ 120 cultures = 35.00000000000000001%",
        "42 live colonies ÷ 120 cultures = 35",
        "42 live colonies ÷ 130 cultures = 35%",
        "43 live colonies ÷ 120 cultures = 35%",
        "120 cultures ÷ 42 live colonies = 35%",
        "42 live colonies \u00d7 120 cultures = 35%",
        "42 live colonies - 120 cultures = 35%",
        "0.5 \u00d7 42 live colonies ÷ 120 cultures = 35%",
        "\u221242 live colonies ÷ 120 cultures = 35%",
    ],
)
def test_other_occurrence_of_a_rate_cannot_rescue_a_bad_counted_equation(equation):
    assert counted(f"42 / 120 = 35%. A second rate was {equation}.").check(True)


def test_unverified_counted_equation_is_a_defect():
    from types import SimpleNamespace

    from super_rag.retrieval.direct_scientific_answers import checks, writer

    line = "42 live colonies ÷ 120 cultures = 35% in this arm."
    draft = writer.Draft(paragraphs=(writer.Paragraph(text=line, sources=("E1",)),))
    assert checks.mechanical(
        draft, {"E1": SimpleNamespace(source_text="42 live from 120.")}, {}, precise=True
    )


@pytest.mark.parametrize(
    "show",
    [
        "(42 colonies / 120 cultures = 35%).",
        "(42 colonies / 120 cultures) = 35%.",
        "(42 colonies) / (120 cultures) = 35%.",
        "42 colonies ÷ 120 cultures \u00d7 100 = 35%.",
        "42 colonies ÷ 120 cultures x 100 = 35%.",
        "(42 colonies ÷ 120 cultures) \u00d7 100 = 35%.",
    ],
)
def test_grouping_a_supported_count_ratio(show):
    assert not counted(show).check(True)


@pytest.mark.parametrize(
    "show",
    [
        "(42 colonies / 120 cultures) = 53%.",
        "(42 colonies) / (130 cultures) = 35%.",
        "42 colonies · 120 cultures = 53%.",
        "42-million colonies / 120 cultures = 35%.",
        "42% / 120 cultures = 53%.",
        "0.5 x 42 colonies / 120 cultures = 35%.",
        "0.5 x (42 colonies / 120 cultures) = 35%.",
        "42 colonies / 120 cultures \u00d7 1000 = 35%.",
        "(42 colonies / 120 cultures = 35%) + 5%.",
        "42 colonies / 120 cultures) = 35%.",
    ],
)
def test_parentheses_and_factors_cannot_hide_a_changed_equation(show):
    assert counted("42 / 120 = 35%. " + show).check(True)


@pytest.mark.parametrize(
    "extra",
    [
        " of the sample \u00d7 2 = 99%",
        " of baseline per year",
        " in year⁻¹",
        " of the group / 2",
        " in arm A + 1%",
        " in a group and \u00d7 2",
        " of data = 35%",
        " of controls and 4 \u00d7 2 = 99%",
    ],
)
def test_arithmetic_or_rate_does_not_hide_in_a_suffix(extra):
    assert counted(f"42 / 120 = 35%{extra}.").check(True)


@pytest.mark.parametrize(
    "show",
    [
        "42 in group A / 120 in group A = 35%.",
        "42 colonies / 120 cultures = 35% survival.",
        "42 colonies / 120 cultures = 35% at 30 days.",
        "42 colonies / 120 cultures = 35% under cover and 42 / 120 = 35% in sunlight.",
        "42 / 120 = 35% and 42 colonies / 120 cultures = 35% in sunlight.",
    ],
)
def test_continuations_that_do_not_change_the_result(show):
    assert not counted(show).check(True)


@pytest.mark.parametrize(
    "end,ok",
    [
        ("162 colonies.", True),
        ("162 colonies in all.", True),
        ("162 colonies + 2.", False),
        ("162 colonies per hour.", False),
        ("162 kg.", False),
        ("162 million colonies.", False),
    ],
)
def test_count_totals_have_a_label_at_the_result_too(end, ok):
    total = counted("42 colonies + 120 colonies = " + end)
    assert (not total.alter("total", expression="x1+x2", result="162", unit="1").check(True)) == ok


@pytest.mark.parametrize(
    "suffix",
    ["a year", "annually", "each year", "every week", "in kg", "per week", "of the sample daily"],
)
def test_interval_or_physical_unit_is_not_a_count_label(suffix):
    assert counted(f"42 / 120 = 35% {suffix}.").check(True)


@pytest.mark.parametrize(
    "left,ok",
    [
        ("42 / 120 x 1000", False),
        ("42 % / 120 cultures", False),
        ("42 colonies / 120 \u00d7 100", True),
        ("42 colonies / 120 \u00d7 1000", False),
        ("42 colonies / 120 cultures \u00d7 100", True),
        ("42 colonies / 120", True),
        ("42 in group A / 120 in group A", True),
    ],
)
def test_trailing_factor_belongs_to_the_whole_calculation(left, ok):
    assert (not counted(f"{left} = 35% in group A.").check(True)) == ok


@pytest.mark.parametrize("operator", ["÷", "/", "\u00d7", "*"])
def test_unverified_ratio_of_percentages_after_a_verified_rate(operator):
    assert counted(f"42 / 120 = 35% and 42 % {operator} 120 % = 53%.").check(True)


@pytest.mark.parametrize("exact", [False, True])
def test_probes_use_the_same_signed_operands_with_both_versions(monkeypatch, exact):
    from hashlib import sha256

    from super_rag.retrieval.semantic_answer_slice import SemanticAnswerSliceEvidence
    from tests.fixtures import quantities as q

    def inspect(draft, rows, calculations, **options):
        assert ("precise" in options) is exact
        for name, original in zip(("E1", "E2"), q.MEAN.texts, strict=True):
            r = rows[name]
            assert isinstance(r, SemanticAnswerSliceEvidence)
            assert (r.evidence_alias, r.source_text) == (name, original)
            assert r.source_digest == "sha256:" + sha256(original.encode()).hexdigest()
        assert calculations[1][0] == q.MEAN.proof()
        return {}

    monkeypatch.setattr(q.checks, "mechanical", inspect)
    assert q.MEAN.check(exact) == {}
