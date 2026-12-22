"""Exactness probes, with the same paragraph, declarations and citations across configurations."""

from dataclasses import dataclass, replace
from hashlib import sha256
from typing import TypedDict

from super_rag.retrieval.direct_scientific_answers import checks, writer


class OptionalChecks(TypedDict, total=False):
    # The archived comparator predates this keyword.
    precise: bool


@dataclass(frozen=True)
class Probe:
    issue: str
    texts: tuple[str, ...]
    display: str
    expression: str
    inputs: tuple[tuple[str, str], ...]
    result: str
    unit: str
    valid: bool = True
    places: int | None = None

    def proof(self):
        return checks.Calculation(
            inputs=tuple(
                checks.Operand(source=f"E{i}", value=v, unit=u)
                for i, (v, u) in enumerate(self.inputs, 1)
            ),
            expression=self.expression,
            result=self.result,
            unit=self.unit,
            places=self.places,
        )

    def check(self, exact: bool):
        local = {
            f"E{i}": writer.Evidence(
                evidence_alias=f"E{i}",
                source_text=source,
                citation_label=f"Invented source {i}",
                source_digest="sha256:" + sha256(source.encode()).hexdigest(),
            )
            for i, source in enumerate(self.texts, 1)
        }
        optional: OptionalChecks = {"precise": True} if exact else {}
        draft = writer.Draft(
            paragraphs=(writer.Paragraph(text=self.display, sources=tuple(local)),)
        )
        return checks.mechanical(
            draft,
            local,
            {1: (self.proof(),)},
            interpreted=True,
            measured=True,
            bounded=True,
            ratios=True,
            **optional,
        )

    def alter(self, issue, *, valid=False, **updates):
        return replace(self, issue=issue, valid=valid, **updates)


TEMP = Probe(
    "central estimate",
    ("Fit A was 3550 ± 25 K.", "Fit B was 3500 ± 30 K."),
    "The fitted temperatures differ by 50 K.",
    "x1-x2",
    (("3550", "K"), ("3500", "K")),
    "50",
    "K",
)
KELVIN = Probe(
    "kelvin subtraction",
    ("The first fit was 3650 K.", "The second fit was 3600 K."),
    "3650 K \u2212 3600 K = 50 K.",
    "x1-x2",
    (("3650", "K"), ("3600", "K")),
    "50",
    "K",
)
PRESSURE = Probe(
    "scientific notation",
    ("The nominal pressure was 2.5 \u00d7 10⁻³ Pa.", "The second pressure was 1.25e-3 Pa."),
    "The pressure ratio was 2.",
    "x1/x2",
    (("0.0025", "Pa"), ("0.00125", "Pa")),
    "2",
    "1",
)
AREA = Probe(
    "area conversion",
    ("The reported area was 2.5 km².",),
    "This corresponds to 2,500,000 m².",
    "x1",
    (("2.5", "km²"),),
    "2500000",
    "m²",
)
COUNTS = Probe(
    "decimal spelling",
    ("The total count was 2,500.", "The first group contained 1000."),
    "2,500 / 1000 = 2.50.",
    "x1/x2",
    (("2500", "1"), ("1000", "1")),
    "2.5",
    "1",
)
GAP = Probe(
    "difference of percentages",
    ("A total of 75% survived.", "A total of 50 percent survived."),
    "The contrast was 75% \u2212 50% = 25 percentage points.",
    "x1-x2",
    (("75", "%"), ("50", "%")),
    "25",
    "percentage points",
)
MEAN = Probe(
    "scaled area contrast",
    (
        "The first anomaly was \u22121.8 million km².",
        "The reference anomaly was \u22122.5 million km².",
    ),
    "The magnitude ratio was 0.72.",
    "x1/x2",
    (("\u22121.8", "million km²"), ("\u22122.5", "million km²")),
    "0.72",
    "1",
)
DEG = Probe(
    "degree spacing",
    ("The first change was \u22121.5 ° C.", "The second change was \u22122.0 ℃."),
    "The difference was 0.5 °C.",
    "x1-x2",
    (("\u22121.5", "°C"), ("\u22122.0", "°C")),
    "0.5",
    "°C",
)
BAD = Probe(
    "partial scientific notation",
    ("The pressure was 2.5 \u00d7 10⁻³ Pa.",),
    "The count was 2.5.",
    "x1",
    (("2.5", "1"),),
    "2.5",
    "1",
    False,
)
ROLE = Probe(
    "denominator of relative change",
    GAP.texts,
    "The relative increase was 50%.",
    "(x1-x2)/x2",
    GAP.inputs,
    "50",
    "%",
)

PROBES = (
    TEMP,
    KELVIN,
    PRESSURE,
    AREA,
    COUNTS,
    GAP,
    MEAN,
    DEG,
    ROLE,
    PRESSURE.alter(
        "explicit exponent in declaration",
        valid=True,
        inputs=(("2.5e-3", "Pa"), ("1.25 \u00d7 10^-3", "Pa")),
    ),
    PRESSURE.alter(
        "powers in display",
        valid=True,
        display="The ratio was 2.5 \u00d7 10⁻³ Pa / 1.25e-3 Pa = 2.",
    ),
    AREA.alter("power in unit", valid=True, texts=("The area was 2.5 km^2.",)),
    AREA.alter(
        "volume conversion",
        valid=True,
        texts=("The volume was 2.5 m³.",),
        inputs=(("2.5", "m³"),),
        display="That gives 2,500,000 cm³.",
        result="2500000",
        unit="cm³",
    ),
    COUNTS.alter("integer operands", valid=True, display="2500 / 1000 = 2.5."),
    MEAN.alter(
        "equivalent notation of area",
        valid=True,
        texts=(
            "The first anomaly was \u22121.8 million km².",
            "The second anomaly was \u22122.5 million km^2.",
        ),
    ),
    Probe(
        "ratio and rounding",
        ("There were 12 sunny plots.", "There were 19 plots."),
        "The fraction was 0.63.",
        "x1/x2",
        (("12", "1"), ("19", "1")),
        "0.63",
        "1",
        places=2,
    ),
    BAD,
    BAD.alter(
        "detached exponent as pressure",
        texts=("The fit used 2.0 \u00d7 10 \u22123 Pa.",),
        inputs=(("\u22123", "Pa"),),
        display="The pressure was \u22123 Pa.",
        result="-3",
        unit="Pa",
    ),
    BAD.alter(
        "detached minus before percent",
        texts=("Relative change was \u2212 8%.",),
        inputs=(("8", "%"),),
        display="The change was 8%.",
        result="8",
        unit="%",
    ),
    BAD.alter("scaled quantity counted as scalar", texts=("The area was 2.5 million km².",)),
    BAD.alter("kelvin counted as scalar", texts=("The temperature was 2.5 K.",)),
    BAD.alter(
        "clock as scalar",
        texts=("Reading at 02:30.",),
        inputs=(("2", "1"),),
        display="Count 2.",
        result="2",
    ),
    BAD.alter(
        "uncertain unit power",
        texts=("The area was 2.5 km 217\u201318.",),
        inputs=(("2.5", "km"),),
        display="It spans 2.5 km.",
        unit="km",
    ),
    KELVIN.alter("addition hiding behind subtraction", display="3650 K + 3600 K = 50 K."),
    KELVIN.alter("swapped K inputs", display="3600 K \u2212 3650 K = 50 K."),
    KELVIN.alter(
        "different visible operation", display="3650 K / 3600 K = 50 K. The difference was 50 K."
    ),
    KELVIN.alter("lost dimension", display="3650 K \u2212 3600 K = 50. Elsewhere it is 50 K."),
    KELVIN.alter("reassigned source", texts=KELVIN.texts[::-1]),
    TEMP.alter(
        "error as central measurement",
        inputs=(("25", "K"), ("30", "K")),
        display="The estimates differed by \u22125 K.",
        result="-5",
    ),
    PRESSURE.alter("false ratio", display="The pressure ratio was 3.", result="3"),
    AREA.alter(
        "linear conversion of squared quantity", result="2500", display="That gives 2,500 m²."
    ),
    AREA.alter("unit power assimilated to reference", texts=("The area was 2.5 km 2.",)),
    AREA.alter("square to cube", display="That gives 2,500,000 m³.", unit="m³"),
    COUNTS.alter("reversed displayed quotient", display="1000 / 2500 = 2.5."),
    COUNTS.alter(
        "different last place", display="2500 / 1000 = 2.50000000000000001. The ratio is 2.5."
    ),
    GAP.alter("percent for points", display="The contrast was 75% \u2212 50% = 25%."),
    ROLE.alter("different denominator", expression="(x1-x2)/x1"),
    MEAN.alter(
        "one magnitude changes direction", texts=("Change was 1.8 million km².", MEAN.texts[1])
    ),
    MEAN.alter("missing scale", texts=("Change was \u22121.8 km².", MEAN.texts[1])),
    DEG.alter("degrees per day", texts=("The first change was \u22121.5 ° C/day.", DEG.texts[1])),
)


def summary(exact):
    return [(p.issue, p.valid, not bool(p.check(exact))) for p in PROBES]
