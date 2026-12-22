"""Identify explicit numerical contrasts without assigning their scientific meaning."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from dataclasses import dataclass

from . import notation

# A small, deliberately restricted grammar. Never pass prose or source text to an evaluator.
_TOKENS = re.compile(
    r"(?<![\w.,])(?P<number>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"\s*(?P<unit>%|per\s*cent\b|percentage points?\b)?"
    r"|(?P<operator>[-+*/()=])|(?P<space>\s+)|.",
    re.I,
)
_MEASURES = re.compile(
    r"(?<![\w.,])(?P<number>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    rf"\s*(?P<unit>%|per\s*cent\b|percentage points?\b|(?-i:{notation.SYMBOL})(?!\w)|[a-zµμ]{{1,12}}\b)?"
    r"|(?P<operator>[-+*/()=])|(?P<space>\s+)|.",
    re.I,
)


_RESULT = re.compile(
    r"([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*"
    rf"(percentage points?\b|(?-i:{notation.SYMBOL})(?!\w))"
    r"(?!\s*\)*\s*(?:per\b|[=/*]|(?:to\b|[-+\u2013\u2014])\s*[(+\-\d]))",
    re.I,
)


@dataclass(frozen=True)
class Contrast:
    left: tuple[str, str]
    right: tuple[str, str]
    operator: type[ast.Add] | type[ast.Sub]
    result: str
    unit: str


def _parse(expression: str, numbers: list[tuple[str, str]], result: str) -> Contrast:
    # Only placeholder names, arithmetic symbols and parentheses from _TOKENS.
    endpoint = _RESULT.match(result)
    if not endpoint or (
        notation.symbol(endpoint[2]) in {"°C", "°F"}
        and not notation.standalone(result[endpoint.end() :])
    ):
        raise ValueError("Write a single difference with units.")
    scale = notation.symbol(endpoint[2])
    if scale in {"°C", "°F"}:
        tail = result[endpoint.end() :].lstrip()
        pending = expression.count("(") - expression.count(")")
        if pending not in {0, 1} or pending != int(tail.startswith(")")) or tail.startswith("))"):
            raise ValueError("Unbalanced printed calculation.")
        if any(not unit or notation.symbol(unit) != scale for unit, _ in numbers[-2:]):
            raise ValueError("Different scales in a printed calculation.")
    # A summary immediately before an equation in parentheses is outside it.
    if (
        len(numbers) == 3
        and expression.startswith("n0(")
        and expression.count("(") == expression.count(")") + 1
        and result[endpoint.end() :].lstrip().startswith(")")
    ):
        expression = expression[2:].replace("n1", "n0").replace("n2", "n1")
        numbers = numbers[1:]
    if len(numbers) != 2 or len(expression) > 128 or not all(unit for unit, _ in numbers):
        raise ValueError("Unsupported operands in a printed percentage comparison.")
    if expression.startswith("(") and expression.count("(") == expression.count(")") + 1:
        expression = expression[1:]  # outer parentheses enclosing the whole equation
    try:
        node = ast.parse(expression, mode="eval").body
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("Invalid quantity expression.") from exc

    def amount(arg: ast.expr) -> tuple[str, str]:
        sign = ""
        if isinstance(arg, ast.UnaryOp) and isinstance(arg.op, (ast.UAdd, ast.USub)):
            sign = "-" if isinstance(arg.op, ast.USub) else ""
            arg = arg.operand
        if not isinstance(arg, ast.Name) or arg.id not in {"n0", "n1"}:
            raise ValueError("Unsupported quantity expression.")
        unit, value = numbers[int(arg.id[1])]
        return unit, sign + value

    if not isinstance(node, ast.BinOp) or not isinstance(node.op, (ast.Add, ast.Sub)):
        raise ValueError("Expected a sum or difference.")
    return Contrast(amount(node.left), amount(node.right), type(node.op), endpoint[1], endpoint[2])


def printed(text: str, *, measured: bool = False) -> Iterator[Contrast]:
    """Inspect complete contiguous numerical contrasts. Do not accept a suffix as proof."""
    text = text.translate(str.maketrans("\u2212\uff0b\u00d7\u00f7", "-+*/"))
    expression: list[str] = []
    numbers: list[tuple[str, str]] = []
    with_scales = measured and bool(re.search(r"[°℃℉◦]", text))
    required = notation.calculations(text) if with_scales else {}
    first_number = 0
    tokens = _MEASURES if with_scales else _TOKENS
    for token in tokens.finditer(text):
        if token["number"]:
            if not numbers:
                first_number = token.start()
            expression.append(f"n{len(numbers)}")
            numbers.append((" ".join((token["unit"] or "").split()), token["number"]))
        elif token["space"]:
            continue
        elif token["operator"] and token[0] != "=":
            expression.append(token[0])
        else:
            if (
                token[0] == "="
                and len(numbers) >= 2
                and (
                    (
                        any(
                            re.fullmatch(r"%|per\s*cent|percentage points?", unit, re.I)
                            for unit, _ in numbers
                        )
                        and ("+" in expression or "-" in expression)
                    )
                    or any(notation.symbol(unit) in {"°C", "°F"} for unit, _ in numbers)
                    or (
                        with_scales
                        and re.match(
                            rf"\s*[-+]?\s*[\d,.]+\s*{notation.SYMBOL}", text[token.end() :]
                        )
                    )
                )
            ):
                result = re.sub(r"^([+-])\s+", r"\1", text[token.end() :].lstrip())
                if first_number > required.pop(token.start(), first_number):
                    raise ValueError("Include every operand in the printed comparison.")
                yield _parse("".join(expression), numbers, result)
            numbers.clear()
            expression.clear()
    if required:
        raise ValueError("Unrecognised temperature calculation.")
