"""Compare explicit degree scales. Ambiguous glyphs require independent source proof."""

import re
from itertools import pairwise

from super_rag.retrieval import checked_calculation as maths

# Unicode space separators only. Never join columns or lines across a control.
SPACE = r"[ \u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]"
SYMBOL = rf"(?:°{SPACE}*[CF]|[℃℉])"
_LABEL = re.compile(rf"{SPACE}*({SYMBOL})(?!\w)")
_ORIGIN = re.compile(
    r"(?:[/\u2044±∓\u00d7*+\u2212\u2013\u2014-]|\bper|"
    rf"\d(?:\s*{SYMBOL})?\s+(?:to|through)|\d)\s*$",
    re.I,
)
_SUFFIX = re.compile(
    r"(?:\s*[\])])*\s*[\[(]?\s*(?:[/\u2044^*\u00d7·⋅=±∓%°]|[⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹]|(?:per|squared|cubed)\b|(?:to|through)\s+[+\u2212-]?\d|"
    r"(?:[a-z]+)\s*(?:\^|[\u2212\u2013-]\s*\d|[⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹])|"
    r"(?:d|h|s|min|days?|hours?|hrs?|months?|years?)\b|"
    r"[-+\u2212\u2013\u2014]\s*[(+\-\d])",
    re.I,
)


def symbol(unit: str) -> str:
    """No case folding and no temperature conversion. C or F without a mark is different."""
    if not re.fullmatch(SYMBOL, unit):
        return unit
    return "°C" if unit.endswith(("C", "℃")) else "°F"


def standalone(right: str) -> bool:
    return not _SUFFIX.match(right)


def marked(text: str) -> bool:
    return bool(re.match(r"\s*[◦℃℉°]", text))


def visible(
    value: str, unit: str, text: str, *, leading: bool = False, extra: bool = False
) -> bool:
    from . import quantities

    target = symbol(unit)
    target_n = maths._number(value)
    for m in maths._NUMBER.finditer(text):
        if leading and m.start():
            return False
        suffix = _LABEL.match(text, m.end())
        if not suffix or ":" in m[0] or _ORIGIN.search(text[: m.start()]):
            continue
        if symbol(suffix[1]) != target or not standalone(text[suffix.end() :]):
            continue
        if extra and not quantities.standalone(text, m.start(), suffix.end()):
            continue
        if maths._number(m[0]) == target_n:
            return True
    return False


_SIGN = re.compile(r"[-+*/\u2013\u2014±∓◦^·⋅]")
_FIGURE = re.compile(r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def calculations(text: str) -> dict[int, int]:
    """Find a connected calculation even when a malformed unit breaks tokenisation."""
    required = {}
    for clause in re.finditer(r"(?:^|[.!?;]\s+)(.*?)(?=$|[.!?;]\s+)", text):
        if "=" not in clause[1] or not re.search(r"[°℃℉◦]", clause[1]):
            continue
        parts = clause[1].split("=")
        start = clause.start(1)
        for left, right in pairwise(parts):
            eq = start + len(left)
            start = eq + 1
            # Discard unrelated dates, observations and named sample sizes.
            # Only amounts joined by a mathematical sign can belong to the left side.
            amounts = list(_FIGURE.finditer(left))
            endpoint = re.match(r"\s*[(+\- ]*[\d,.]+\s*[°◦℃℉]", right)
            if re.match(
                rf"\s*[(+\- ]*[\d,.]+\s*{SYMBOL}\s*\)*\s*[-+*/\u2013\u2014]",
                right,
            ):
                raise ValueError("Place a single temperature result last.")
            if len(amounts) < 2 or re.search(
                r"[,;:(]|\s+\w+\s+\w+\s+\w+", left[amounts[-1].end() :]
            ):
                continue
            last = amounts.pop()
            while amounts:
                previous = amounts.pop()
                gap = left[previous.end() : last.start()]
                if not _SIGN.search(gap) or re.search(r"[,;:]|\s+\w+\s+\w+\s+\w+", gap):
                    break
                last = previous
                if endpoint or re.search(r"[°℃℉◦]", left[last.end() :]):
                    required[eq] = eq - len(left) + last.start()
    return required
