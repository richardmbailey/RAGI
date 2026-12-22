"""Check simple printed metric contrasts without guessing at lost superscripts."""

from __future__ import annotations

import ast
import re
from typing import TYPE_CHECKING

from super_rag.retrieval import checked_calculation as maths

from .quantities import PHYSICAL, PRESSURE, standalone

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .checks import Calculation


_SCALE = r"(?:hundred|thousand|million|billion)"
_METRIC = r"(?:km|cm|mm|m)(?:²|³|2|3)?"
_MEASURE = re.compile(rf"(?:(?P<scale>{_SCALE}) +)?(?P<unit>{_METRIC})")
_MASS = r"(?:tonnes?|megatonnes?|megagrams?|kilograms?|grams?|Mt|Mg|kg|t|g)"
_SCALED_MASS = re.compile(rf"(?P<scale>{_SCALE}) +(?P<unit>{_MASS})")
_START = re.compile(rf"\s*({_METRIC})(?!\w)")
_NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_AMOUNT = rf"[+\-\u2212]?{_NUMBER}(?: +{_SCALE})?"
_BAD_TAIL = re.compile(
    r"\s*(?:\d|[⁰¹²³⁴⁵⁶⁷⁸⁹^/\u2044\u00d7*·±=]|per\b|squared\b|cubed\b|[-+\u2212]\s*[\d(])", re.I
)


_WRAPPED = re.compile(rf"(?<![\w.,]){_AMOUNT}$")
_UNIT_HEAD = re.compile(r"(?:km|cm|mm|m)(?:²|³)?(?=\s|[.,;:)])")


def possible_wrap(left: str, right: str) -> bool:
    # Do not treat lists, table cells or an isolated value as flowing prose.
    match = _WRAPPED.search(left.rstrip())
    return bool(
        match and re.search(r"[^\W\d_]{2,}", left[:match.start()])
        and not re.search(r"[|\t\n]", left + right)
        and re.match(r"^(?:km|cm|mm|m)(?![a-zA-Z])", right.lstrip())
    )


def across(value: str, unit: str, left: str, right: str) -> bool:
    """Check only the amount crossing this exact seam. Never import another number."""
    left, right = left.rstrip(), right.lstrip()
    amount = _WRAPPED.search(left)
    suffix = _UNIT_HEAD.match(right)
    if not amount or not suffix or suffix[0] != unit:
        return False
    prefix = left[:amount.start()]
    if not re.search(r"(?:[a-zA-Z]\s+|[(:=]\s*)$", prefix):
        return False
    tail = right[suffix.end():]
    # Require an explicit terminator or a separate prose clause. In particular,
    # "km 2" cannot prove either length or area after a superscript was lost.
    if not re.match(
        r"(?:[.,;:)](?:\s|$)|\s+(?:and|or|in|from|for|at|on|to|with|by|was|were|is|are|than|below|above)\b)",
        tail,
    ):
        comparison = re.match(rf"\s+vs\.?\s+{_AMOUNT}\s+{re.escape(unit)}(?!\w)", tail)
        if not comparison or _BAD_TAIL.match(tail, comparison.end()):
            return False
        # The comparison introduces a second measurement, not an inverse power.
        tail = ", " + tail
    joined = left + " " + unit + tail
    return maths._anchors(
        value, unit, joined, crossing=len(left),
        allow_span=lambda t, i, j: (
            i == amount.start() and j == len(left) + 1 + len(unit)
            and whole_unit(t, i, j, unit)
        ),
    )


def whole_unit(text: str, start: int, end: int, unit: str) -> bool:
    """Check a whole, unqualified pressure or mass occurrence before conversion.

    The shared evaluator also accepts words, monetary prefixes and ranges.
    A conversion must not start halfway through a number or use part of a
    compound unit. Keep the unit literal here, including its case.
    """
    if not standalone(text, start, end):
        return False
    if unit not in PRESSURE and not re.fullmatch(_MASS, unit):
        return True
    measure = re.escape(unit) if unit in PRESSURE else _MASS
    if not re.fullmatch(rf"{_AMOUNT}\s*{measure}", text[start:end]):
        return False
    # Whitespace is also used between groups of digits. Only a separate
    # preceding word or an explicit clause boundary can start a measure.
    prefix = text[:start]
    before = prefix.rstrip()
    if before and (
        re.search(r"\d\s*[:xXeE,]$", before)
        or not (before[-1] in ":;=(" or re.search(r"[a-zA-Z],?\s+$", prefix))
    ):
        return False
    after = text[end:]
    # A qualifier on the unit cannot be inferred by dropping the end of
    # a rate. Accept clause boundaries and explicit connections to prose.
    return bool(
        re.match(
            r"^\s*(?:$|[.,;:!?](?:\s|$)|\)(?:[.,;:!?]|\s*$)|"
            r"(?:and|or|in|from|for|at|on|to|with|by|was|were|is|are|when|if|than|each)\b)",
            after,
        )
    )


def _quantity(value: str, unit: str, mass: bool) -> tuple[str, str]:
    if mass:
        unit = unit.strip()
        if not unit:
            raise ValueError("Missing measurement unit.")
    found = _MEASURE.fullmatch(unit)
    if mass and not found:
        found = _SCALED_MASS.fullmatch(unit)
    if not found or not found["scale"]:
        return value, unit
    if not re.fullmatch(rf"[+\-\u2212]?{_NUMBER}", value):
        raise ValueError("State the scale exactly once on each metric quantity.")
    return value + " " + found["scale"], found["unit"]


def normal(c: Calculation, *, mass: bool = False) -> Calculation:
    values = []
    for item in c.inputs:
        amount, unit = _quantity(item.value, item.unit, mass)
        values.append(item.model_copy(update=dict(value=amount, unit=unit)))
    result, unit = _quantity(c.result, c.unit, mass)
    return c.model_copy(update=dict(inputs=tuple(values), result=result, unit=unit))


def rounding_factor(c: Calculation, *, mass: bool = False) -> int:
    parts = c.result.lower().split()
    if len(parts) == 2 and (
        re.fullmatch(_METRIC, c.unit) or (mass and re.fullmatch(_MASS, c.unit))
    ):
        return maths._SCALES.get(parts[1], 1)
    return 1


def check_boundaries(c: Calculation, cited: Mapping[str, str]) -> None:
    for item in c.inputs:
        if item.source not in cited or not _MEASURE.fullmatch(item.unit):
            continue
        text = cited[item.source]
        for n in maths._SOURCE_NUMBER.finditer(text):
            suffix = _START.match(text, n.end())
            if (
                suffix
                and suffix[1] == item.unit
                and maths._number(n[0]) == maths._number(item.value)
                and (
                    _BAD_TAIL.match(text, suffix.end())
                    or re.search(r"[-+\u2212\u2013\u2014±∓]\s*$", text[: n.start()])
                )
            ):
                raise ValueError(
                    f"The sign or unit boundary in {item.source} is uncertain. Check for a "
                    "detached sign, power, reference or rate. Use a clear local passage or "
                    "omit the calculation and keep the supported scientific comparison."
                )


def _fragment(c: Calculation, *, ratios: bool, measure: re.Pattern[str] = _MEASURE) -> str | None:
    """Generate the comparison from previously checked operands in their declared order."""
    if len(c.inputs) != 2:
        return None
    op = ast.parse(c.expression, mode="eval").body
    if not (
        isinstance(op, ast.BinOp)
        and isinstance(op.left, ast.Name)
        and op.left.id == "x1"
        and isinstance(op.right, ast.Name)
        and op.right.id == "x2"
    ):
        return None
    left, right = c.inputs
    if ratios and isinstance(op.op, ast.Div):
        if c.unit != "1" or left.unit != right.unit or not measure.fullmatch(left.unit):
            return None
        return f"{left.value} {left.unit} / {right.value} {right.unit} = {c.result}"
    if not isinstance(op.op, (ast.Sub, ast.Add)) or not measure.fullmatch(c.unit):
        return None
    sign = "-" if isinstance(op.op, ast.Sub) else "+"
    return f"{left.value} {left.unit} {sign} {right.value} {right.unit} = {c.result} {c.unit}"


def _left_operand_pair(expected: str, before: str) -> str | None:
    """Vary only operator spacing and parentheses around a complete operand."""
    parts = re.split(r" ([-+/]) ", expected)
    if len(parts) != 3:
        return None

    def operand(part: str) -> str:
        token = re.escape(part)
        return rf"(?:{token}|\( *{token} *\))"

    a, sign, b = parts
    match = re.search(rf"{operand(a)} *{re.escape(sign)} *{operand(b)}$", before)
    return match[0] if match else None


def printed(
    text: str, checked: tuple[Calculation, ...], *, ratios: bool = False, physical: bool = False
) -> None:
    """Stop a matching result elsewhere in the paragraph from hiding a changed equation."""
    if "=" not in text:
        return
    plain = " ".join(text.replace("\u2212", "-").split())
    if ratios:
        plain = plain.replace("\u00f7", "/")
    # Recognise common substitutions even though only the two supported
    # division signs can match a checked ratio. Count x between digits or
    # on its own as multiplication, without matching the x within a word.
    operator = (
        r"(?:[-+\u00d7*/\u2215\u2217\u00b7\u22c5\u2219\u2044]|(?<![^\W\d])[xX](?![^\W\d]))"
        if ratios
        else r"[-+\u00d7*/÷]"
    )
    units = rf"(?:{_METRIC}|{PHYSICAL})" if physical else _METRIC
    measure = re.compile(units) if physical else _MEASURE
    for match in re.finditer("=", plain):
        before = plain[: match.start()].rstrip()
        after = plain[match.end() :].lstrip()
        # Do not let a changed or missing divisor unit hide the equation.
        metric = re.search(rf"\d(?: {_SCALE})? ?{units}$", before) or re.match(
            rf"{_AMOUNT} ?{units}(?!\w)", after
        )
        if physical and not metric:
            # The final unit can be inside a parenthesis and the result a ratio.
            metric = re.search(rf"\d(?: {_SCALE})? ?{units} *(?:\) *)*$", before)
        if not metric and ratios:
            metric = re.search(
                rf"\d(?: {_SCALE})? ?{units} *{operator} *{_AMOUNT}[^=;:]{{0,24}}$", before
            )
            if not metric and any(
                c.unit == "1" and any(measure.fullmatch(i.unit) for i in c.inputs) for c in checked
            ):
                metric = re.search(rf"\d +\w+ *{operator} *{_AMOUNT} *\w+$", before)
        if not metric or not re.search(
            rf"\d[^=;:]{{0,64}}{operator}[^=;:]{{0,64}}\d[^=;:]{{0,24}}$", before
        ):
            continue
        for c in checked:
            expr = _fragment(c, ratios=ratios, measure=measure)
            if expr is None:
                continue
            left, right = expr.replace("\u2212", "-").split(" = ")
            if physical and not before.endswith(left):
                variant = _left_operand_pair(left, before)
                if variant is None:
                    continue
                left = variant
            if not before.endswith(left) or not after.startswith(right):
                continue
            start, rest = before[: -len(left)], after[len(right) :]
            # A dimensionless result must end here. A trailing unit, operation
            # or decimal digit would make it a different printed assertion.
            if c.unit == "1":
                if not re.match(r"^\)?(?:$|[.,;:!?](?:\s|$))", rest):
                    continue
            if ratios and (
                re.search(rf"(?:[±∓⁻⁺√]|{operator})\s*\(?\s*$", start)
                or re.match(rf"\s*\)?\s*{operator}", rest)
            ):
                continue
            if (
                re.search(r"[\w.,\u2212+\-*/\u00d7÷]$|[+\-*/\u00d7÷]\s*$", start)
                or re.match(r"\w", rest)
                or _BAD_TAIL.match(rest)
                or (
                    physical
                    and re.match(r"\s*[A-Za-z]+\s*(?:\^|[-\u2212]\s*[0-9]|[⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹])", rest)
                )
            ):
                continue
            break
        else:
            raise ValueError(
                "Check both printed metric operands, signs, operation, scale, result "
                "and units. Print the units on each term of a simple contrast."
            )
