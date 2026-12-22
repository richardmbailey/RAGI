"""Exact numeric views used only for arithmetic. Neither citations nor prose are rewritten."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from fractions import Fraction
from typing import TYPE_CHECKING

from super_rag.retrieval import checked_calculation as maths

if TYPE_CHECKING:
    from .checks import Calculation


# These forms carry a visible exponent marker. Never infer one from ordinary
# numbers separated by a blank or by a possible subtraction at a column break.
_SP = r"[ \u00a0\u2009\u202f]*"
_N = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
_POWER = re.compile(
    rf"(?<![\w.,])(?P<base>[-+\u2212]?{_N})"
    rf"(?:[eE](?P<e>[-+\u2212]?[0-9]+)|{_SP}[x\u00d7*]{_SP}10"
    rf"(?:{_SP}\^{_SP}(?P<hat>[-+\u2212]?[0-9]+)|(?P<super>[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)))"
    rf"(?:(?!\w|[.,][0-9]|\^|[⁺⁻])|(?={maths._COMPACT_UNIT}))"
)
_BARE = re.compile(
    rf"(?<![\w.,])10(?:{_SP}\^{_SP}([+\u2212-]?\d+)|([⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+))(?!\w|[.,]\d|\^)"
)
_RESIDUAL = re.compile(rf"\^{_SP}[-+\u2212]?{_SP}{_N}")
_LOST = re.compile(
    rf"(?<![\w.,])[-+\u2212]?{_N}{_SP}[x\u00d7*]{_SP}10"
    rf"(?:(?:{_SP}[\^+\u2212\u2013-]{_SP}|[ \u00a0\u2009\u202f]+)[+\u2212-]?[0-9]+(?:\.[0-9]+)?|[⁺⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)"
    r"(?!\w)"
)
_FLAT = re.compile(rf"(?<![\w.,])[+\-\u2212]?{_N}{_SP}[x\u00d7*]{_SP}10[0-9]+(?!\w)")
_NORMAL = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻\u2212", "0123456789+--")
_DIMENSION = re.compile(r"(?<!\w)(cm|mm|km|m)\^([23])(?!\w)")
_DECIMAL = re.compile(rf"(?<![\w.,]){_N}(?!\w|[.,]\d)")
# A scientific unit written after both numbers in a centre ± error pair
# belongs to the centre. This does not assert how the error was computed.
PHYSICAL = r"(?:K|[kMhmun]?Pa|[km\u00b5\u03bc]?g|[km]?s|[km]?L|[kmM]?W|[kM]?Hz|mas)"
_SYMBOL = rf"({PHYSICAL}|%|[kcm]?m[²³]?|°{_SP}[CF]|[℃℉])(?!\w)"
_CENTRE = re.compile(
    rf"(?<![\w.,])([+\-\u2212]?{_N}){_SP}\u00b1{_SP}{_N}{_SP}{_SYMBOL}"
)
_MEASURE = re.compile(rf"(?<![\w.,])([+\-\u2212]?{_N}){_SP}{_SYMBOL}")
_DETACHED = re.compile(rf"(?<![+\-\u2212])(?:[+\u2212\u2013\u2014-]\s+|[±∓]\s*){_N}(?!\w|[.,]\d)")
_COUNT_TAIL = re.compile(
    rf"\s*(?:{PHYSICAL}(?!\w)|[kcm]?m[²³23](?!\w)|[º°%℃℉]|"
    r"(?:seconds?|minutes?|hours?|km|meters?|metres?|days?|years?|percent(?:age)?|per\s+cent|"
    r"[-\u2010\u2011\u2013]?\s*(?i:hundred|thousand|million|billion))\b|[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻^]|\u00d7\s*10)"
)
_AMBIGUOUS = "\ufffc"


def _power(m: re.Match[str]) -> str:
    exponent = (m["e"] or m["hat"] or m["super"]).translate(_NORMAL)
    base = m["base"].translate(_NORMAL).replace(",", "")
    if len(exponent) > 3 or abs(int(exponent)) > 36 or len(base) > 40:
        return _AMBIGUOUS
    sign = base[:1] if base.startswith(("+", "-")) else ""
    integer, _, fraction = base.lstrip("+-").partition(".")
    digits = integer + fraction
    pos = len(integer) + int(exponent)
    if pos <= 0:
        return sign + "0." + "0" * (-pos) + digits
    if pos >= len(digits):
        return sign + digits + "0" * (pos - len(digits))
    return sign + digits[:pos] + "." + digits[pos:]


def _decimal(m: re.Match[str]) -> str:
    n = m[0].replace(",", "")
    return n.rstrip("0").rstrip(".") if "." in n else n


def numeric(text: str) -> str:
    text = _POWER.sub(_power, text)
    text = _BARE.sub(lambda m: _POWER.sub(_power, "1e" + (m[1] or m[2]).translate(_NORMAL)), text)
    text = _LOST.sub(_AMBIGUOUS, text)
    text = _DIMENSION.sub(lambda m: m[1] + ("²" if m[2] == "2" else "³"), text)
    return _DECIMAL.sub(_decimal, text)


_FACTOR_AFTER = re.compile(
    rf"\s*(?:[\u22c5\u2219\u00d7·*/^]|[⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹]|per\b|"
    rf"[A-Za-z]+\s*(?:[\-\u2212\u2013+]\s*[0-9]|[⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹]|\^)|"
    rf"{PHYSICAL}(?!\w)|(?:m|cm|mm|km|min|hr|h|d|mol)(?!\w))"
)


def standalone(text: str, start: int, end: int) -> bool:
    """Reject detached signs, error terms and shortened unit products at the original position."""
    prefix = text[:start].rstrip()
    while prefix and unicodedata.category(prefix[-1]) in {"Cf", "Ps"}:
        prefix = prefix[:-1].rstrip()
    return not (
        (
            prefix
            and (
                unicodedata.category(prefix[-1]) == "Pd"
                or unicodedata.normalize("NFKC", prefix[-1]) in "+-\u2212±∓"
                or re.search(r"\b(?:negative|minus)$", prefix, flags=re.I)
            )
        )
        or _FACTOR_AFTER.match(text, end)
    )


def source(text: str) -> str:
    # Use the intact local unit as written. Exclude a free-standing error bar
    # or a detached sign from consideration as a new central measurement.
    text = _CENTRE.sub(r"\1 \2", _FLAT.sub(_AMBIGUOUS, numeric(text)))
    return _DETACHED.sub(_AMBIGUOUS, _RESIDUAL.sub("^" + _AMBIGUOUS, text))


def measures(text: str) -> set[tuple[str, str]]:
    """Locate repeated measurements. A numerical match cannot establish support."""
    material = source(text)
    return {
        (match[1], "".join(match[2].split()))
        for match in _MEASURE.finditer(material)
        if standalone(material, match.start(), match.end())
    }


_RATE = re.compile(
    r"\s*(?:[/\u2044^·\u00d7*\ufffc]|per\b|[⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹]|[A-Za-z]+\s*(?:\^|[-\u2212]\s*[0-9]|[⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹]))"
)


def count_boundary(text: str, start: int, end: int) -> bool:
    return not (
        _COUNT_TAIL.match(text[end:])
        # In "0.5 ± 0.3 °C" the first number is a temperature too.
        or _CENTRE.match(text, start)
        or _RATE.match(text[end:])
        or re.search(r"[±∓\u2212\u2013\u2014+\-^/\u2044]\s*$", text[:start])
    )


def labelled(text: str, unit: str) -> str:
    if not re.fullmatch(PHYSICAL, unit):
        return text
    pattern = rf"(?<![^\W\d_]){re.escape(unit)}(?!\w)"
    return re.sub(pattern, lambda m: _AMBIGUOUS if _RATE.match(text[m.end() :]) else m[0], text)


def ends_here(after: str) -> bool:
    return bool(re.match(r"^\s*\)*\s*(?:$|[.,;:!?](?:\s|$))", after))


# A written count can carry a short label. Reduce just this local equation
# for comparison with a checked calculation. Keep the labels in the material
# presented to the scientific reviewer, the source record and the answer.
_WORD = r"[^\W\d_]{1,32}(?:[-\u2010\u2011][^\W\d_]{1,32})?"
_UNIT = re.compile(rf"(?:{PHYSICAL}|[kcm]?m(?:[23²³])?)")
_OPERATOR = (
    r"[-\u2212+*/\u00d7\u00f7\u2215\u2217\u00b7\u22c5\u2219\u2044]|(?<![^\W\d])[xX](?![^\W\d])"
)
_LABEL = rf"(?:\s*%|[-\u2010\u2011]{_WORD})?(?:\s+(?![xX]\b){_WORD}){{0,8}}"
_COUNT = rf"([+\-\u2212]?{_N})({_LABEL})"
_PAIR = re.compile(
    rf"(?<![\w.]){_COUNT}([)\s]*(?:{_OPERATOR})[(\s]*){_COUNT}"
    rf"([)\s]*(?:[xX\u00d7*]\s*{_N}[)\s]*)?)="
)
_NOT_LABEL = re.compile(
    r"(?i)\b(?:per|hundred|thousand|million|billion|trillion|percent|percentage|"
    r"times|plus|minus|divided|squared|cubed|x|hourly|daily|weekly|monthly|annually|yearly)\b|%"
)
_NONCOUNT = re.compile(
    rf"(?:{maths._COMPACT_UNIT}|{PHYSICAL}|(?i:seconds?|minutes?|hours?|days?|weeks?|"
    r"months?|years?|metres?|meters?|degrees?|kilograms?|grams?|litres?|liters?))\b"
)


def plain_continuation(after: str) -> bool:
    """Require the whole local continuation to be free of another operation or rate."""
    if not after.startswith((" ", "\u00a0", "\u2009", "\u202f")):
        return False
    local = re.split(r"[.,;:!?](?:\s|$)", after, maxsplit=1)[0].strip()
    # A conjunction can introduce a second, independently checked equation.
    following = re.search(r"\b(?:and|but|whereas|while)\s+(?=[(+\-\u2212\d])", local)
    if following and (pair := _PAIR.match(local[following.end() :].lstrip("("))):
        # Only sums and differences have an independent percentage check.
        if any(
            label.strip().lower() in maths._PERCENT for label in (pair[2], pair[5])
        ) and not re.search(r"[+\-\u2212]", pair[3]):
            return False
        local = local[: following.start()].rstrip()
        if not local:
            return True
    if re.fullmatch(
        rf"(?:at|after|by|during)\s+{_N}\s+(?:seconds?|minutes?|hours?|days?|months?|years?)", local
    ):
        return True
    labels = re.sub(r"\b(arm|group|cohort|trial|treatment) [A-Z]\b", r"\1", local)
    return bool(
        re.fullmatch(rf"{_WORD}(?:\s+{_WORD}){{0,15}}", local)
        and not _NOT_LABEL.search(local)
        and not any(_NONCOUNT.match(w) for w in labels.split())
    )


def labelled_equations(text: str, *, check_prefix: bool = False) -> dict[int, tuple[str, str, str]]:
    """Index full expressions by their equals sign. Never check a shorter suffix alone."""
    equations = {}
    for match in _PAIR.finditer(text):
        left, a, middle, right, b, end = match.groups()
        a, b = a.strip(), b.strip()
        if (
            not (a or b)
            and not re.search("[xX]", end)
            and re.search(r"[-+*/\u00d7\u00f7\u2212]", middle)
        ) or (a in maths._PERCENT and b in maths._PERCENT):
            continue  # plain number or percentage contrasts
        if _UNIT.fullmatch(a) and _UNIT.fullmatch(b):
            continue  # already checked with dimensions intact
        prefix = text[: match.start()].rstrip()
        before = prefix.rstrip("( ")
        if check_prefix:
            # Reject an implicit multiplier or an earlier operator, including
            # cases where the expression starts inside nested parentheses.
            before = re.sub(r"[\s(]+$", "", prefix)
            previous_operand = (
                left.startswith(("+", "-", "\u2212")) or before != prefix
            ) and re.search(rf"(?<![\w.]){_COUNT}$", before)
            if previous_operand or re.search(
                r"(?:[\d)\]%⁰¹²³⁴⁵⁶⁷⁸⁹]|\b(?:plus|minus|times|divided\s+by|"
                r"multiplied\s+by|added\s+to|subtracted\s+from|over))$",
                before,
                flags=re.I,
            ):
                raise ValueError("Verify the entire equation, including any preceding operation.")
        if any(_NONCOUNT.match(w) or _NOT_LABEL.search(w) for w in (a, b)) or re.search(
            rf"(?:{_OPERATOR}|[±∓^])$", before
        ):
            raise ValueError("Count labels cannot contain an extra unit, scale or operation.")
        symbols = str.maketrans("xX", "**")
        expression = prefix[len(before) :].strip() + left + middle + right + end
        equations[match.end() - 1] = (
            expression.translate(symbols) + "=" + text[match.end() :],
            a,
            b,
        )
    return equations


def counted_equations(text: str) -> dict[int, str]:
    return {i: row[0] for i, row in labelled_equations(text).items()}


def declaration(c: Calculation) -> Calculation:
    def part(value: str) -> str:
        n = numeric(value)
        if _AMBIGUOUS in n or len(n) > 80:
            raise ValueError("Use an unambiguous number and exponent.")
        return n

    operands = tuple(
        p.model_copy(update=dict(value=part(p.value), unit=part(p.unit))) for p in c.inputs
    )
    return c.model_copy(update=dict(inputs=operands, result=part(c.result), unit=part(c.unit)))


PRESSURE = {
    prefix + "Pa": Fraction(10) ** power
    for prefix, power in (
        ("n", -9),
        ("\u00b5", -6),
        ("\u03bc", -6),
        ("u", -6),
        ("m", -3),
        ("", 0),
        ("h", 2),
        ("k", 3),
        ("M", 6),
    )
}


def scientific_quantity(value: str, unit: str) -> maths._Quantity:
    if unit in PRESSURE:
        return maths._Quantity(maths._number(value) * PRESSURE[unit], Counter(Pa=1))
    return quantity(value, unit)


def quantity(value: str, unit: str) -> maths._Quantity:
    area = re.fullmatch(r"(cm|mm|km|m)([²³])", unit)
    if not area:
        return maths._quantity(value, unit)
    dimension = 2 if area[2] == "²" else 3
    multiplier = maths._quantity("1", area[1]).amount
    scaled = maths._number(value) * Fraction(multiplier) ** dimension
    if dimension == 3:
        return maths._Quantity(scaled * 1000, Counter(litre=1))
    return maths._Quantity(scaled, Counter(metre=2))
