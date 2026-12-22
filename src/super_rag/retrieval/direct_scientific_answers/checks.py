"""Only check syntax, identity and explicit arithmetic. Source meaning belongs to the reader."""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Mapping
from fractions import Fraction

from pydantic import BaseModel, ConfigDict, Field

from super_rag.retrieval import checked_calculation as maths

from . import notation, percentage
from . import quantities as proof
from . import scale as metric_scale
from .writer import Draft, Evidence


class Operand(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    source: str = Field(min_length=1, max_length=12)
    value: str = Field(min_length=1, max_length=48)
    unit: str = Field(min_length=1, max_length=100)


class Calculation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    expression: str = Field(min_length=1, max_length=256)
    inputs: tuple[Operand, ...] = Field(min_length=1, max_length=16)
    result: str = Field(min_length=1, max_length=48)
    unit: str = Field(min_length=1, max_length=100)
    places: int | None = Field(ge=0, le=8, strict=True)


def _visible(
    value: str,
    unit: str,
    material: str,
    *,
    strict: bool = False,
    measured: bool = False,
    precise: bool = False,
    extra: bool = False,
) -> bool:
    if measured and notation.symbol(unit) in {"°C", "°F"}:
        return notation.visible(value, unit, material, extra=extra)
    if unit != "1":
        return maths._anchors(
            value,
            unit,
            proof.labelled(material, unit) if precise else material,
            allow_span=(lambda t, i, j: metric_scale.whole_unit(t, i, j, unit)) if extra else None,
        )
    # The reader has assigned a count or dimensionless role. Do not infer its
    # treatment from the surrounding words. Never accept a substring of a number.
    for match in maths._NUMBER.finditer(material):
        if extra and not proof.standalone(material, match.start(), match.end()):
            continue
        if precise and not proof.count_boundary(material, match.start(), match.end()):
            continue
        if strict and (
            ":" in match[0]
            or (measured and notation.marked(material[match.end() :]))
            or re.match(r"\s*per\s+cent\b", material[match.end() :], re.I)
        ):
            continue
        if maths._number(match[0]) != maths._number(value):
            continue
        if not re.match(
            rf"\s*(?:[%°]|percent(?:age)?\b|{maths._COMPACT_UNIT})",
            material[match.end() :],
            re.I,
        ):
            return True
    return False


def verify(
    c: Calculation,
    cited: Mapping[str, str],
    displayed: str,
    *,
    steps: Mapping[str, Calculation] | None = None,
    measured: bool = False,
    result_scale: int = 1,
    precise: bool = False,
    extra: bool = False,
    continuations: Mapping[str, str] | None = None,
) -> None:
    """Recompute each declared expression with exact fractions and the shared unit evaluator."""
    quantity = proof.quantity if precise else maths._quantity
    if precise and extra:
        quantity = proof.scientific_quantity
    quantities = []
    for operand in c.inputs:
        if steps is not None and operand.source in steps:
            earlier = steps[operand.source]
            if (
                earlier.places is not None
                or _scale(operand.unit) != _scale(earlier.unit)
                or maths._number(operand.value) != maths._number(earlier.result)
            ):
                raise ValueError("Use an exact earlier result in its displayed units.")
        elif operand.source not in cited or not _visible(
            operand.value,
            operand.unit,
            cited[operand.source],
            extra=extra,
            strict=steps is not None,
            measured=measured,
            precise=precise,
        ):
            next_label = (continuations or {}).get(operand.source)
            if not (
                next_label and next_label in cited and operand.source in cited
                and metric_scale.across(
                    operand.value, operand.unit, cited[operand.source], cited[next_label]
                )
            ):
                raise ValueError(f"Verify {operand.value} {operand.unit} in {operand.source}.")
        quantities.append(
            quantity(operand.value, notation.symbol(operand.unit) if measured else operand.unit)
        )
    value = maths._evaluate(c.expression, quantities, signed_variables=steps is not None)
    expected = quantity(c.result, notation.symbol(c.unit) if measured else c.unit)
    if value.units != expected.units:
        raise ValueError("The resulting units do not follow from the operands.")
    if c.unit.lower() in maths._POINTS and (
        "-" not in c.expression
        or (
            steps is not None
            and not any(
                isinstance(n, ast.Sub) for n in ast.walk(ast.parse(c.expression, mode="eval"))
            )
        )
    ):
        raise ValueError("A percentage point result needs a difference.")
    amount = value.amount
    if c.places is not None:
        if ":" in c.result:
            raise ValueError("Do not round a clock time.")
        factor = quantity("1", c.unit).amount * result_scale
        scale = 10**c.places
        digits = math.floor(abs(amount) * scale / factor + Fraction(1, 2))
        amount = (1 if amount >= 0 else -1) * Fraction(digits, scale) * factor
    if amount != expected.amount:
        raise ValueError("The arithmetic differs from the proposed result.")
    if steps is not None:
        displayed = re.sub(r"(=\s*[+\-\u2212])\s+(?=\d)", r"\1", displayed)
    if not _visible(
        c.result,
        c.unit,
        displayed,
        strict=steps is not None,
        measured=measured,
        precise=precise,
        extra=extra,
    ):
        raise ValueError("The displayed result or unit differs from the calculation.")


_MARKER = re.compile(
    r"\[\s*(?:E?\d+(?:\s*[,;\-\u2013\u2014]\s*E?\d+)*|[^\[\]\n]+,\s*page\s*\d+)\s*\]"
    r"|\]\(|<[/!]?[a-zA-Z][^>\n]*>",
    re.I,
)
_QUOTE = re.compile(
    r""""([^"]+)"|“([^”]+)”|«([^»]+)»|(?<!\w)\u2018(.+?)\u2019(?!\w)|(?<!\w)'(.+?)'(?!\w)"""
)
_PAGE = re.compile(r"\b(?:pages?|pp?\.)\s*(\d+)(\s*(?:[-,\u2013\u2014]|to\b|and\b)\s*\d+)?", re.I)
_LITERAL = r"[+\-\u2212]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_TERM = rf"(?:\(\s*)*{_LITERAL}(?:\s*\))*"
_EQUALITY = re.compile(
    rf"(?<![\w.(])({_TERM}(?:\s*[+*/\u00d7\u00f7\-\u2212]\s*{_TERM})+)\s*=\s*({_LITERAL})"
)


def _tree(expression: str, *, precise: bool = False) -> str:
    # Compare the arithmetic structure, ignoring redundant parentheses. Never
    # execute the submitted expression. Its arithmetic is checked independently.
    if len(expression) > 512:
        raise ValueError("written expression exceeds the comparison limit")
    if precise:
        # Distinct decimal strings must not become the same binary float.
        expression = re.sub(
            r"[0-9]+(?:\.[0-9]+)?", lambda m: "n" + m[0].replace(".", "_"), expression
        )
    return ast.dump(ast.parse(expression.replace(",", ""), mode="eval"))


def _printed(
    computation: Calculation,
    equality: re.Match[str],
    *,
    interpreted: bool = False,
    measured: bool = False,
    precise: bool = False,
    counted: bool = False,
) -> bool:
    left, right = equality.groups()

    def literal(match: re.Match[str]) -> str:
        i = int(match[1])
        return computation.inputs[i - 1].value if 0 < i <= len(computation.inputs) else "?"

    written = re.sub(r"x([1-9]\d?)\b", literal, computation.expression)
    symbols = str.maketrans("\u2212\u00d7\u00f7", "-*/")
    operation = re.sub(r"\s+", "", written.translate(symbols))
    numeral = re.sub(r"\s+", "", left.translate(symbols))
    if interpreted:
        # Normalise only an explicit unary plus on a number. Preserve binary signs.
        operation = re.sub(r"(?<![\w.)])\+(?=\d)", "", operation)
        numeral = re.sub(r"(?<![\w.)])\+(?=\d)", "", numeral)
    if right.translate(symbols) != computation.result.translate(symbols):
        return False
    if precise:
        if re.search(r"[*/+\u00d7\u00f7\u2212-]\s*$", equality.string[: equality.start()]):
            return False
        suffix = equality.string[equality.end(2) :]
        if computation.unit != "1":
            unit = re.escape(computation.unit)
            if computation.unit.lower() in maths._PERCENT:
                unit = r"(?i:%|per\s*cent)"
            elif computation.unit.lower() in maths._POINTS:
                unit = r"(?i:percentage points?)"
            elif notation.symbol(computation.unit) in {"°C", "°F"}:
                unit = notation.SYMBOL
            ending = re.match(rf"\s*(?:{unit})", suffix)
            if not ending:
                return False
            suffix = suffix[ending.end() :]
        prose = (
            computation.unit.lower() in maths._PERCENT or (counted and computation.unit == "1")
        ) and proof.plain_continuation(suffix)
        suffix = suffix.lstrip()
        if numeral.startswith("(") and numeral.count("(") == numeral.count(")") + 1:
            if not suffix.startswith(")"):
                return False
            numeral = numeral[1:]
            suffix = suffix[1:].lstrip()
        if suffix.startswith(")") or not (prose or proof.ends_here(suffix)):
            return False
    try:
        valid = {_tree(operation, precise=precise)}
        if computation.unit.lower() in maths._PERCENT:
            valid.add(_tree("(" + operation + ")*100", precise=precise))
        if _tree(numeral, precise=precise) not in valid:
            return False
    except (SyntaxError, ValueError, RecursionError):
        return False
    # The result's own unit must be present here. Another occurrence elsewhere in
    # the paragraph cannot complete this equation.
    surface = equality.string[equality.start(2) :]
    if computation.unit == "1":
        if measured and notation.marked(surface[len(right) :]):
            return False
        return not re.match(
            r"\s*(?:[%°]|percent(?:age)?\b|" + maths._COMPACT_UNIT + ")",
            surface[len(right) :],
            re.I,
        )
    if measured and notation.symbol(computation.unit) in {"°C", "°F"}:
        return notation.visible(computation.result, computation.unit, surface, leading=True)
    try:
        return maths._anchors(computation.result, computation.unit, surface, crossing=1)
    except (ValueError, ArithmeticError):
        return False


def _scale(unit: str) -> str:
    label = " ".join(unit.lower().split())
    if label in maths._PERCENT:
        return "%"
    if label in maths._POINTS:
        return "percentage points"
    return "literal:" + notation.symbol(unit)


def still_displayed(c: Calculation, text: str) -> bool:
    """Does the earlier numerical result still appear in this replacement?"""
    try:
        normalized = metric_scale.normal(proof.declaration(c), mass=True)

        def present(material: str) -> bool:
            return _visible(
                normalized.result, normalized.unit, material,
                strict=True, measured=True, precise=True,
            )

        # A revision can add an uncertainty before the unit. Keep any
        # existing proof obligation for the centre. This second view only
        # retains a check and cannot approve a result or the uncertainty.
        return present(proof.numeric(text)) or (
            normalized.unit != "1" and "±" in text and present(proof.source(text))
        )
    except (ValueError, ArithmeticError):
        # A malformed declaration cannot make an unchanged assertion safe.
        return c.result in text


def stated_result(c: Calculation) -> tuple[Fraction | str, str, bool]:
    """A second reading must still check each original result, including repetitions."""
    try:
        clean = metric_scale.normal(proof.declaration(c), mass=True)
        return maths._number(clean.result), _scale(clean.unit), len(clean.inputs) > 1
    except (ValueError, ArithmeticError):
        return c.result, c.unit, len(c.inputs) > 1


def _side(node: ast.expr, inputs: tuple[Operand, ...], unit: str, value: str) -> bool:
    """Compare each side of a printed contrast, even if it involved subsidiary arithmetic."""
    # Only called on a previously verified expression. Renumber each subtree separately
    # so the shared evaluator can enforce that every input it is given participates.
    relevant: list[Operand] = []

    def select(m: re.Match[str]) -> str:
        relevant.append(inputs[int(m[1]) - 1])
        return "x" + str(len(relevant))

    expression = re.sub(r"x([1-9]\d?)\b", select, ast.unparse(node))
    amounts = [maths._quantity(item.value, notation.symbol(item.unit)) for item in relevant]
    if isinstance(node, (ast.Name, ast.UnaryOp)):
        if _scale(relevant[0].unit) != _scale(unit):
            return False
    elif _scale(unit) != "%":
        # Express a computed percentage point input as a checked step.
        return False
    return maths._evaluate(expression, amounts, signed_variables=True) == maths._quantity(
        value, notation.symbol(unit)
    )


def _contrast(c: Calculation, equation: percentage.Contrast) -> bool:
    node = ast.parse(c.expression, mode="eval").body
    return (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, equation.operator)
        and _scale(c.unit) == _scale(equation.unit)
        and _side(node.left, c.inputs, *equation.left)
        and _side(node.right, c.inputs, *equation.right)
        and maths._number(c.result) == maths._number(equation.result)
    )


def source_groups(
    refs: tuple[str, ...],
    rows: Mapping[str, Evidence],
    *,
    compact: bool = False,
) -> tuple[tuple[str, ...], ...]:
    """Keep the exact sequence. Group consecutive references only within a single page."""
    if not refs or len(set(refs)) != len(refs) or not set(refs) <= rows.keys():
        raise ValueError("Supply distinct original source identifiers for this paragraph.")
    if len(refs) <= 20 and not compact:
        return tuple((s,) for s in refs)
    groups: list[tuple[str, ...]] = []
    for ref in refs:
        row = rows[ref]
        if groups and len(groups[-1]) < 20:
            start = rows[groups[-1][0]]
            if start.document_id == row.document_id and start.citation_label == row.citation_label:
                groups[-1] += (ref,)
                continue
        groups.append((ref,))
    if len(groups) > 20:
        raise ValueError(
            "Chat can show at most 20 groups here. Keep the necessary evidence. "
            "List references to the same page together."
        )
    return tuple(groups)


def mechanical(
    draft: Draft,
    rows: Mapping[str, Evidence],
    calculations: Mapping[int, tuple[Calculation, ...]],
    question: str = "",
    *,
    interpreted: bool = False,
    measured: bool = False,
    bounded: bool = False,
    ratios: bool = False,
    precise: bool = False,
    numerical_only: set[int] | None = None,
) -> dict[int, tuple[str, ...]]:
    errors = {}
    for i, paragraph in enumerate(draft.paragraphs, 1):
        refs = paragraph.sources
        faults: list[str] = []
        try:
            source_groups(refs, rows)
        except ValueError as exc:
            faults.append(str(exc))
        local = {a: rows[a].source_text for a in refs if a in rows}
        problems, numeric = check_text(
            paragraph.text,
            local,
            {a: rows[a].citation_label for a in local} if _PAGE.search(paragraph.text) else {},
            calculations.get(i, ()),
            question,
            interpreted=interpreted,
            measured=measured,
            bounded=bounded,
            ratios=ratios,
            precise=precise,
            reference_errors=tuple(faults),
        )
        if numeric and numerical_only is not None:
            numerical_only.add(i)
        if problems:
            errors[i] = problems
    return errors


def numeric_literals(text: str) -> set[tuple[bool, Fraction]]:
    """Compare explicit figures across notation without interpreting prose as quantities."""
    values: set[tuple[bool, Fraction]] = set()
    for match in maths._SOURCE_NUMBER.finditer(proof.numeric(text)):
        if any(c.isdigit() for c in match[0]):
            values.update(maths.numbers(match[0]))
    return values


def supported_numbers(text: str) -> set[tuple[bool, Fraction]]:
    """A cited number may also be written in words, for example 'five' for 5."""
    return maths.numbers(proof.numeric(text), include_words=True)


def check_text(
    text: str,
    local: Mapping[str, str],
    labels: Mapping[str, str],
    declared: tuple[Calculation, ...],
    question: str,
    *,
    interpreted: bool,
    measured: bool,
    bounded: bool,
    ratios: bool,
    precise: bool,
    named_units: bool = False,
    reference_errors: tuple[str, ...] = (),
    column_units: Mapping[str, str | None] | None = None,
    continuations: Mapping[str, str] | None = None,
    failed: list[Calculation] | None = None,
) -> tuple[tuple[str, ...], bool]:
    """Check one paragraph only after its citations have been bound to its original text."""
    faults: list[str] = []
    if (
        not text.strip()
        or any(ord(c) < 32 for c in text)
        or any(c in text for c in "\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")
        or _MARKER.search(text)
    ):
        faults.append("Use a plain paragraph without embedded markup, references or controls.")
    faults.extend(reference_errors)
    for page, interval in _PAGE.findall(text):
        if interval or not any(labels[a].endswith(f", page {page}]") for a in local):
            faults.append("Remove or correct the unbound page location.")
    for match in _QUOTE.finditer(text):
        quote = next(g for g in match.groups() if g is not None)
        if not any(quote in original for original in local.values()):
            faults.append("Quote the cited text exactly or paraphrase it.")
    if any(c in _QUOTE.sub("", text) for c in '"“”«»\u2018'):
        faults.append("Remove unpaired quotation marks.")
    other_errors = bool(faults)
    checked: dict[str, Calculation] = {}
    cited = {**local, "question": question}
    # Only the arithmetic view may resolve a unit through a separately
    # cited column heading. The quotation test above uses the original alone.
    if column_units:
        for source, unit in column_units.items():
            cited[source] = f"{local[source]} {unit}" if unit else ""
    if precise and (declared or "=" in text):
        if declared:
            cited = {k: proof.source(v) for k, v in cited.items()}
        text = proof.numeric(text)
        if "\ufffc" in text and "=" in text:
            faults.append("Use an explicit exponent in the displayed equation.")
    for position, computation in enumerate(declared, 1):
        try:
            if column_units:
                for item in computation.inputs:
                    if item.source in column_units and column_units[item.source] != item.unit:
                        raise ValueError(
                            f"Check {item.source} against its original column unit and cite the row label and heading."
                        )
            if precise:
                computation = proof.declaration(computation)
            if bounded:
                computation = metric_scale.normal(computation, mass=named_units)
                metric_scale.check_boundaries(computation, cited)
            verify(
                computation,
                cited,
                text,
                extra=named_units,
                precise=precise,
                steps=checked if interpreted else None,
                continuations=continuations,
                measured=measured,
                result_scale=metric_scale.rounding_factor(computation, mass=named_units)
                if bounded
                else 1,
            )
            checked[f"step{position}"] = computation
        except (ValueError, ArithmeticError) as exc:
            faults.append(str(exc))
            if failed is not None:
                failed.append(declared[position - 1])
    if bounded:
        try:
            metric_scale.printed(text, tuple(checked.values()), ratios=ratios, physical=precise)
        except (ValueError, ArithmeticError):
            faults.append("Verify both sides of the metric equation, including units and scale.")
    # A printed equality is a syntactic request to check its result. Whether
    # prose describes a derived value, observation or label is a semantic decision.
    counted: dict[int, tuple[str, str, str]] = {}
    if precise and "=" in text:
        try:
            counted = proof.labelled_equations(text, check_prefix=named_units)
            for expression, left_unit, right_unit in counted.values():
                equation_match = _EQUALITY.match(expression)
                if not equation_match or not any(
                    (
                        all(operand.unit == "1" for operand in c.inputs)
                        or (
                            named_units
                            and left_unit == right_unit == c.unit
                            and bool(left_unit)
                            and len(c.inputs) == 2
                            and all(v.unit == c.unit for v in c.inputs)
                        )
                    )
                    and _printed(
                        c,
                        equation_match,
                        interpreted=interpreted,
                        measured=measured,
                        precise=True,
                        counted=True,
                    )
                    for c in checked.values()
                ):
                    faults.append(
                        "Verify both values, their units, the operation and the displayed result."
                        if named_units
                        else "Verify both counts, the operation and the displayed result."
                    )
        except ValueError as exc:
            faults.append(str(exc))
    for match in _EQUALITY.finditer(text):
        if counted and text.rfind("=", match.start(), match.start(2)) in counted:
            continue
        if not any(
            _printed(c, match, interpreted=interpreted, measured=measured, precise=precise)
            for c in (tuple(checked.values()) if precise else declared)
        ):
            faults.append("Verify the explicit equality or remove it.")
    if interpreted:
        try:
            for equation in percentage.printed(text, measured=measured):
                if not any(_contrast(c, equation) for c in checked.values()):
                    faults.append(
                        "Verify the whole written comparison, including its signs and units."
                        if measured
                        else "Verify the whole written percentage comparison, including its signs and units."
                    )
        except (ValueError, ArithmeticError, RecursionError):
            faults.append(
                "Check the operands and units of the written comparison."
                if measured
                else "Check the operands and units of the written percentage comparison."
            )
    return tuple(dict.fromkeys(faults)), bool(faults and declared and not other_errors)
