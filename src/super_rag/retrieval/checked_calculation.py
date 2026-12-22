"""Check arithmetic on quantities bound to the question or an approved source quotation."""

from __future__ import annotations

import ast
import math
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CalculationInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    origin: str = Field(pattern=r"^(question|C[0-9]{1,3})$")
    quote: str = Field(min_length=1, max_length=1500)
    value: str = Field(min_length=1, max_length=48)
    unit: str = Field(min_length=1, max_length=100)
    applicability: Literal["applies", "conditional", "incompatible"]
    role_and_conditions: str = Field(min_length=1, max_length=500)


class CalculationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    question_scope: str = Field(min_length=1, max_length=1500)
    inputs: tuple[CalculationInput, ...] = Field(min_length=1, max_length=16)
    expression: str = Field(min_length=1, max_length=256)
    result_value: str = Field(min_length=1, max_length=48)
    result_unit: str = Field(min_length=1, max_length=100)
    decimal_places: int | None = Field(default=None, ge=0, le=8)
    condition: str | None = Field(default=None, min_length=1, max_length=500)


# A suffix immediately after the last digit is allowed for physical-unit symbols,
# while version names, ordinals and ordinary alphanumeric identifiers stay intact.
_COMPACT_UNIT = r"(?:[kMGTcmnuµμ]?(?:g|L|l|m|s|A|V|W|J|N|Pa|Hz|mol|B)|kg|ms|hr|min|ft|lb|oz)(?!\w)"
_NUMERIC_LITERAL = r"[-\u2212+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?::[0-5]\d|\.\d+)?"
_NUMBER_END = rf"(?:(?!\w|[.,]\d)|(?={_COMPACT_UNIT}))"
_NUMBER = re.compile(rf"(?<![\w.,]){_NUMERIC_LITERAL}{_NUMBER_END}")
_TIME: dict[str, int | Fraction] = {
    "hour": 60,
    "hr": 60,
    "minute": 1,
    "min": 1,
    "second": Fraction(1, 60),
    "sec": Fraction(1, 60),
}
_PERCENT = {"%", "percent", "per cent"}
_POINTS = {"percentage point", "percentage points"}
_SHARE_DIFFERENCE = re.compile(
    r"\b(?:difference|change|effect) in (?:the )?(?:share|proportion|probability)\b", re.I
)


_SMALL = dict(
    zip(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(),
        range(20),
        strict=True,
    )
)
_TENS = dict(
    zip(
        "twenty thirty forty fifty sixty seventy eighty ninety".split(),
        range(20, 100, 10),
        strict=True,
    )
)
_SCALES = {"hundred": 100, "thousand": 1000, "million": 1000000, "billion": 1000000000}
_WORDS = "|".join((*_SMALL, *_TENS))
_WORD_NUMBER = rf"(?i:(?:{_WORDS})(?:[- ](?:{'|'.join(list(_SMALL)[1:10])}))?)"
_FRACTIONS = {"half": Fraction(1, 2), "quarter": Fraction(1, 4), "single": Fraction(1)}
_SOURCE_NUMBER = re.compile(
    rf"(?<![\w.,])(?:[-+]?\d+/[1-9]\d*|{_NUMERIC_LITERAL}|{_WORD_NUMBER}|(?i:half|quarter|single))(?:[ -](?i:{'|'.join(_SCALES)}))?{_NUMBER_END}"
)
_REFERENCE = re.compile(
    r"\b(?:pp?\.|pages?|fig(?:ure)?\.?|tables?|sections?|chapters?|appendix)\s*$", re.I
)


def _number(text: str) -> Fraction:
    if text.lower() in _FRACTIONS:
        return _FRACTIONS[text.lower()]
    if re.fullmatch(r"[+-]?\d+/[1-9]\d*", text):
        return Fraction(text)
    parts = text.lower().split()
    if len(parts) > 1 and parts[-1] in _SCALES:
        return _number(" ".join(parts[:-1])) * _SCALES[parts[-1]]
    if text.lower() in _SMALL:
        return Fraction(_SMALL[text.lower()])
    words = text.lower().replace("-", " ").split()
    if words and words[0] in _TENS:
        if len(words) == 1:
            return Fraction(_TENS[words[0]])
        if len(words) == 2 and words[1] in _SMALL and 1 <= _SMALL[words[1]] <= 9:
            return Fraction(_TENS[words[0]] + _SMALL[words[1]])
    if not _NUMBER.fullmatch(text):
        raise ValueError(
            "Use an explicit numeric value, supported number word or 24-hour clock time."
        )
    clean = text.replace(",", "").replace("\u2212", "-")
    if ":" in clean:
        if not re.fullmatch(r"(?:[01]?\d|2[0-3]):[0-5]\d", clean):
            raise ValueError("The clock time is invalid.")
        hours, minutes = map(int, clean.split(":"))
        return Fraction(60 * hours + minutes)
    return Fraction(clean)


def numbers(text: str, *, include_words: bool = False) -> set[tuple[bool, Fraction]]:
    result = set()
    for match in _SOURCE_NUMBER.finditer(text):
        if not include_words and match.group().casefold() == "one":
            following = text[match.end() :]
            # "one can", "one of", "on the one hand" and a standalone pronoun
            # use the word without asserting a numerical result.
            if re.match(
                r"\s+(?:(?:results?|methods?|discussion)\s+)?(?:passage|section|paragraph|excerpt)"
                r"\s+(?:reports?|gives?|states?|uses?|says?|describes?|mentions?)\b", following, re.I
            ):
                continue
            if not re.match(r"\s+[^\W\d_]", following) or re.match(
                r"\s+(?:can|could|may|might|must|should|would|of|that|which|who|"
                r"hand|way|example|reason|option|approach|possibility|interpretation)\b",
                following,
                re.I,
            ):
                continue
        if _REFERENCE.search(text[max(0, match.start() - 20) : match.start()]):
            continue
        # Skip numbered list markers.
        if re.fullmatch(
            r"[ \t]*", text[text.rfind("\n", 0, match.start()) + 1 : match.start()]
        ) and re.match(r"[.)] ", text[match.end() :]):
            continue
        try:
            result.add((":" in match.group(), _number(match.group())))
            if include_words and "/" not in match.group():
                first = _NUMBER.match(match.group())
                if first:
                    result.add((":" in first.group(), _number(first.group())))
        except ValueError:
            pass
    return result


@dataclass
class _Quantity:
    amount: Fraction
    units: Counter[str]


_MASS_SCALE: dict[str, int | Fraction] = {"t": 1, "tonne": 1, "Mg": 1, "megagram": 1, "Mt": 10**6,
               "megatonne": 10**6, "kg": Fraction(1, 1000), "kilogram": Fraction(1, 1000),
               "g": Fraction(1, 10**6), "gram": Fraction(1, 10**6)}
_FORMULA = r"(?:[A-Z][a-z]?[0-9]*)+"
_SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_ATOM_ALIAS = {"ha": "hectare", "yr": "year", "US$": "USD", "US dollar": "USD"}

# Exact factors only. Symbols are case sensitive, particularly mW and MW.
_METRIC_UNITS = {
    spelling: (base, Fraction(scale))
    for base, scale, spellings in (
        ("metre", 1, ("metre", "meter", "m")),
        ("metre", "1/1000", ("millimetre", "millimeter", "mm")),
        ("metre", "1/100", ("centimetre", "centimeter", "cm")),
        ("metre", 1000, ("kilometre", "kilometer", "km")),
        ("litre", 1, ("litre", "liter", "L")),
        ("litre", "1/1000", ("millilitre", "milliliter", "mL")),
        ("litre", 1000, ("cubic metre", "cubic meter", "m³", "m3")),
        ("watt", 1, ("watt", "W")),
        ("watt", "1/1000", ("milliwatt", "mW")),
        ("watt", 1000, ("kilowatt", "kW")),
        ("watt", 1_000_000, ("megawatt", "MW")),
    )
    for spelling in spellings
}


def _metric_dimension(name: str) -> bool:
    return name in {"metre", "litre", "watt"} or name.endswith((" metre", " litre", " watt"))


def _source_aliases(sources: list[str]) -> dict[str, str]:
    aliases: dict[str, set[str]] = {}
    for source in sources:
        for name, formula in re.findall(
            rf"(?:^|[|:;.\n])\s*([A-Za-z][a-z-]+(?: [a-z][a-z-]+){{0,3}})\s*\(({_FORMULA})\)",
            source.translate(_SUBSCRIPTS)
        ):
            aliases.setdefault(formula, set()).add(name.lower())
    unique = {symbol: next(iter(names)) for symbol, names in aliases.items() if len(names) == 1}
    context = " ".join(sources)
    if re.search(r"\bUSD\b|US\$|US dollars?\b", context) and not re.search(
        r"\b(?!USD\b)[A-Z]{3}\b|\b(?!US\b)[A-Z][a-z]+ dollars?\b", context
    ):
        unique["$"] = "USD"
    return unique


def _singular(name: str) -> str:
    if len(name) > 3 and name.endswith("s") and not name.endswith(("ss", "us", "is")):
        return name[:-3] + "y" if name.endswith("ies") else name[:-1]
    return name


def _unit_atom(part: str, aliases: dict[str, str]) -> tuple[str, Fraction]:
    part = " ".join(part.split())
    mass = re.fullmatch(
        r"(tonnes?|megatonnes?|megagrams?|kilograms?|grams?|Mt|Mg|kg|t|g)"
        rf"(?:\s+(?:of\s+)?(.+)|({_FORMULA}))?", part
    )
    if mass:
        material = mass[2] or mass[3] or ""
        return "mass:" + aliases.get(material, material), Fraction(_MASS_SCALE[_singular(mass[1])])
    # Keep the named material when normalising e.g. litres of water.
    measure, _, material = part.partition(" of ")
    symbol = _singular(measure)
    if symbol in _METRIC_UNITS and symbol not in aliases:
        base, scale = _METRIC_UNITS[symbol]
        return (material + " " + base if material else base), scale
    name = _singular(part)
    if name in _TIME:
        return "minutes", Fraction(_TIME[name])
    return aliases.get(name, _ATOM_ALIAS.get(name, name)), Fraction(1)


def _quantity(value: str, unit: str, aliases: dict[str, str] | None = None) -> _Quantity:
    amount = _number(value)
    if ":" in value:
        if unit != "clock":
            raise ValueError("A time of day requires unit clock.")
        return _Quantity(amount, Counter({"minutes": 1, "@clock": 1}))
    if unit == "clock":
        raise ValueError("A clock result requires an explicit time of day.")
    if unit == "1":
        return _Quantity(amount, Counter())
    if unit.lower() in _PERCENT | _POINTS:
        return _Quantity(amount / 100, Counter())
    units: Counter[str] = Counter()
    # Inverse powers in printed research papers correspond to successive divisors.
    unit = unit.translate(_SUBSCRIPTS).translate(str.maketrans("⁻¹\u2212", "-1-"))
    unit = re.sub(r"\s+([A-Za-z]+)\s*(?:\^\s*)?-\s*1(?!\d)", r"/\1", unit)
    parts = re.split(r"\s*/\s*|\s+per\s+", unit.strip())
    if any(not part.strip() for part in parts):
        raise ValueError("Each divisor requires an explicit unit.")
    for index, part in enumerate(parts):
        direction = 1 if index == 0 else -1
        name, scale = _unit_atom(part.strip(), aliases or {})
        units[name] += direction
        amount *= scale ** direction
    return _Quantity(amount, units)


def _evaluate(
    expression: str, inputs: list[_Quantity], *, signed_variables: bool = False
) -> _Quantity:
    used = set()

    def walk(node: ast.AST) -> _Quantity:
        if isinstance(node, ast.Name) and re.fullmatch(r"x(?:[1-9]|1[0-6])", node.id):
            index = int(node.id[1:]) - 1
            if index < len(inputs):
                used.add(index)
                return inputs[index]
        if (
            signed_variables and isinstance(node, ast.UnaryOp)
            and isinstance(node.operand, ast.Name)
            and isinstance(node.op, (ast.UAdd, ast.USub))
        ):
            quantity = walk(node.operand)
            if quantity.units.get("@clock"):
                raise ValueError("A clock time cannot be given a sign.")
            sign = -1 if isinstance(node.op, ast.USub) else 1
            return _Quantity(sign * quantity.amount, quantity.units)
        if not signed_variables and isinstance(node, ast.Constant) and type(node.value) is int and node.value == 1:
            return _Quantity(Fraction(1), Counter())
        if (
            not signed_variables and isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and len(node.args) == 1
            and not node.keywords
            and node.func.id in {"ceil", "floor"}
        ):
            item = walk(node.args[0])
            operation = math.ceil if node.func.id == "ceil" else math.floor
            if item.units.get("minutes") or item.units.get("@clock") or any(
                (name.startswith("mass:") or _metric_dimension(name)) and power
                for name, power in item.units.items()
            ):
                raise ValueError("Rounding a physical quantity requires an explicit rounding unit.")
            return _Quantity(Fraction(operation(item.amount)), item.units)
        if isinstance(node, ast.BinOp):
            left, right = walk(node.left), walk(node.right)
            dims = left.units.copy()
            if isinstance(node.op, (ast.Add, ast.Sub)):
                lclock, rclock = dims.pop("@clock", 0), right.units.get("@clock", 0)
                rhs = right.units.copy()
                rhs.pop("@clock", None)
                subtract = isinstance(node.op, ast.Sub)
                result_clock = lclock - rclock if subtract else lclock + rclock
                if dims != rhs or result_clock not in (0, 1):
                    raise ValueError(
                        "The quantities have incompatible units for addition or subtraction."
                    )
                dims["@clock"] = result_clock
                return _Quantity(
                    left.amount - right.amount if subtract else left.amount + right.amount, dims
                )
            if dims.get("@clock") or right.units.get("@clock"):
                raise ValueError("A clock time cannot serve as a rate or factor.")
            if isinstance(node.op, ast.Mult):
                dims.update(right.units)
                return _Quantity(left.amount * right.amount, dims)
            if isinstance(node.op, ast.Div) and right.amount:
                dims.subtract(right.units)
                return _Quantity(left.amount / right.amount, dims)
        raise ValueError(
            "The expression uses an unsupported operation, missing input, or zero divisor."
        )

    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError("The calculation expression is invalid.") from exc
    if sum(1 for _ in ast.walk(tree)) > 100:
        raise ValueError("The calculation exceeds the supported expression size.")
    result = walk(tree.body)
    if used != set(range(len(inputs))):
        raise ValueError("Each declared input must participate in the arithmetic.")
    return result


def _anchors(
    value: str, unit: str, text: str, *, within: str | None = None,
    crossing: int | None = None, visible: bool = False, question_material: bool = False,
    matched_values: set[tuple[bool, Fraction]] | None = None, aliases: dict[str, str] | None = None,
    allow_span: Callable[[str, int, int], bool] | None = None,
) -> bool:
    # Match within the original text, then require the selected words to lie
    # inside the cited quotation. Truncating a quote cannot erase a denominator.
    quote_ranges = (
        [(match.start(), match.end()) for match in re.finditer(re.escape(within), text)]
        if within
        else [(0, len(text))]
    )

    def inside(start: int, end: int) -> bool:
        # Evaluate an optional extra boundary check on this very occurrence,
        # without editing adjacent units, signs or powers.
        if allow_span is not None and not allow_span(text, literal.start(), end):
            return False
        return (crossing is None or start < crossing < end) and any(
            lo <= start and end <= hi for lo, hi in quote_ranges
        )

    target = _quantity(value, unit, aliases)

    def compatible(surface: str, source_unit: str, start: int, end: int) -> bool:
        if source_unit.lower() in _PERCENT and unit.lower() in _POINTS:
            return False
        if unit.lower() in _PERCENT and source_unit.lower() in _POINTS:
            return False
        if not inside(start, end):
            return False
        # Do not shorten a rate, scientific inverse power, or material identity.
        if re.match(r"\s*(?:/|per\b|[A-Za-z]+\s*(?:\^?[-\u2212]\s*1|⁻¹)|equivalents?\b)",
                    text[end:]):
            return False
        qualified_physical = any(
            key.startswith("mass:") or _metric_dimension(key) for key in target.units
        )
        # A trailing factor may change the dimension entirely (W h or W m⁻²).
        if qualified_physical and re.match(
            r"\s*(?:of\b|[·\u00d7\u22c5\u2219*^]|squared\b|cubed\b|"
            r"[A-Za-z]+\s*(?:\^|[-\u2212\u2013]\s*\d|[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]))",
            text[end:],
        ):
            return False
        if "watt" in target.units and re.match(
            rf"\s+(?:{_COMPACT_UNIT}|K|secs?|(?:milli|micro|nano)?seconds?|mins?|minutes?|"
            r"h|hrs?|hours?|d|days?|yrs?|years?|[kcm]?m[23]?|met(?:re|er)s?)\b",
            text[end:],
        ):
            return False
        if re.search(r"\b(?:tonnes?|megagrams?|kilograms?|grams?|Mt|Mg|kg|t|g)\b", source_unit):
            # An immediately following noun can be part of the material name
            # (for example, a metal and its oxide). Keep the complete identity.
            if re.match(r"\s+(?!(?:and|or|in|from|for|at|on|to|with|by|was|were|is|are|"
                        r"each|per|when|if|than)\b)[^\W\d_]", text[end:]):
                return False
        try:
            candidate = _quantity(surface, source_unit, aliases)
        except ValueError:
            return False
        if visible and source_unit.lower() in _POINTS:
            decrease = re.search(r"\b(?:reduction|decrease|fall|drop)\s+(?:of|by)\s*$", text[:start], re.I)
            lower = re.match(r"\s+(?:lower|less|below)\b", text[end:], re.I)
            if (decrease or lower) and candidate.amount >= 0:
                candidate.amount *= -1
        if question_material and candidate.units != target.units:
            # A qualified material can instantiate its generic material class.
            # Keep qualifiers when the declared material itself specifies one.
            dims: Counter[str] = Counter()
            for key, power in candidate.units.items():
                generic = re.sub(r"^mass:(?:conventional |[a-z]+-based )+", "mass:", key)
                dims[generic if generic in target.units else key] += power
            candidate.units = dims
        if candidate != target:
            return False
        if matched_values is not None:
            matched_values.add((":" in surface, _number(surface)))
        return True

    def following_units(end: int):
        # Only try complete lexical tokens from the same clause. The declared
        # unit length is bounded, as is the amount of source read per literal.
        for match in re.finditer(r"[\w%$£€¥⁻¹\u2212^/-]+", text[end:end + 100]):
            phrase = text[end:end + match.end()].strip()
            if not re.fullmatch(r"[\w%$£€¥⁻¹\u2212^/\s-]+", phrase):
                break
            yield phrase, end + match.end()

    for literal in _SOURCE_NUMBER.finditer(text):
        surface = literal.group()
        start, end = literal.span()
        left, right = text[:start], text[end:]
        if unit == "clock":
            if ":" in surface and _number(surface) == target.amount and inside(start, end):
                return True
            continue
        if ":" in surface:
            continue
        # In a range both endpoints share the surrounding denomination and
        # suffix. Require the complete range in the exact quotation.
        second = re.match(rf"\s*(?:[\u2013—-]|to\b)\s*({_NUMERIC_LITERAL}){_NUMBER_END}", right)
        first = re.search(rf"(?<![\w.,])({_NUMERIC_LITERAL})\s*(?:[\u2013—-]|\bto)\s*$", left)
        bound_start = first.start() if first else start
        bound_end = end + second.end() if second else end
        if unit == "1":
            if _number(surface) != target.amount:
                continue
            if surface.casefold() in {"quarter", "half"} and re.match(r"\s+(?:of|the|an?)\b", right):
                if inside(start, end):
                    return True
            # A bare number cannot shed the unit attached to it in the source.
            if re.match(r"\s*(?:[%°$£€¥/]|(?!and\b|or\b|to\b|if\b|when\b|with\b|for\b|in\b|than\b|times\b)[^\W\d_])",
                        text[bound_end:], re.I):
                continue
            preceding_word = re.search(r"([^\W\d_]+)\s*$", text[:bound_start])
            if preceding_word and preceding_word[1].lower() not in {
                "of", "by", "is", "was", "are", "were", "equals", "factor", "ratio",
                "multiplier", "and", "or", "to", "than",
            }:
                continue
            if re.search(r"[$£€¥%°/]\s*$", text[:bound_start]):
                continue
            # A labelled table cell may only be treated as a scalar when its
            # heading explicitly names a dimensionless quantity.
            label = re.search(r"(?:^|[|\n])\s*([^|:\n]+):\s*$", left)
            if label:
                if not _SHARE_DIFFERENCE.fullmatch(label[1].strip()) and label[1].strip().lower() not in {"coefficient", "ratio", "fraction", "proportion", "multiplier"}:
                    continue
                bound_start = label.start(1)
            if inside(bound_start, bound_end):
                return True
            continue
        # Native table rows store each value against its own heading. Do not
        # bridge a pipe, another heading, or a separate row to find a unit.
        label = re.search(r"(?:^|[|\n])\s*([^|:\n]+):\s*$", left)
        if label and re.match(r"\s*(?:[|.;\n]|$)", right):
            heading = label[1].strip().lower()
            if compatible(surface, heading, label.start(1), end):
                return True
            head = re.fullmatch(r"([a-z]+)\s+(?:on|in|at|for)\s+[a-z ]+", heading)
            if head and compatible(surface, head[1], label.start(1), end):
                return True
        prefix = re.search(r"(?<!\w)([A-Z]{3}|US\$|[$£€¥])\s*$", text[:bound_start])
        if prefix and compatible(surface, prefix[1], prefix.start(), bound_end):
            return True
        for phrase, finish in following_units(bound_end):
            if prefix and phrase.startswith(("/", "per ")):
                if compatible(surface, prefix[1] + " " + phrase, prefix.start(), finish):
                    return True
            if not phrase.startswith("/") and compatible(surface, phrase, bound_start, finish):
                return True
    return False


class CalculationContinuation(BaseModel):
    """Sentence fragments retained from the ends of two adjacent native passages."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    left_alias: str
    right_alias: str
    left_text: str
    right_text: str

    @classmethod
    def from_passages(
        cls, left_alias: str, right_alias: str, left: str, right: str,
    ) -> CalculationContinuation | None:
        # A physical line break is not a sentence ending. Decline an open
        # right-hand fragment: the remaining unit could be in a third passage.
        ending = re.compile(r"[.!?](?=\s|$)")
        left = left.strip()
        right = right.strip()
        previous_end = max((match.end() for match in ending.finditer(left)), default=0)
        left_fragment = left[previous_end:].strip()
        right_end = ending.search(right)
        if not left_fragment or right_end is None or left_fragment.rstrip("\"'\u201d\u2019)]}").endswith((".", "!", "?", ":")):
            return None
        return cls(left_alias=left_alias, right_alias=right_alias,
                   left_text=left_fragment, right_text=right[:right_end.end()])


def verify_calculation(
    record: CalculationRecord, question: str, quotes: dict[str, str], text: str,
    *, continuations: dict[tuple[str, str], str] | None = None,
    source_contexts: dict[str, str] | None = None,
) -> set[str]:
    """Return the source claims the factual reviewer must verify for these operands."""
    required_claims = set()
    if record.question_scope not in question:
        raise ValueError(
            "Bind the requested scenario or comparator to the question's exact wording."
        )
    if any(item.applicability == "incompatible" for item in record.inputs):
        raise ValueError("A bound input describes an incompatible scenario or comparator.")
    if any(item.applicability == "conditional" for item in record.inputs) and not record.condition:
        raise ValueError("State the unresolved applicability condition alongside the result.")
    if record.condition and record.condition not in text:
        raise ValueError("The stated applicability condition must appear in the visible answer.")
    aliases = _source_aliases([question, *(quotes[item.origin] for item in record.inputs if item.origin in quotes)])
    inputs = []
    for item in record.inputs:
        origin = question if item.origin == "question" else quotes.get(item.origin, "")
        if item.origin != "question":
            required_claims.add(item.origin)
        full_context = (source_contexts or {}).get(item.origin, origin)
        local_aliases = _source_aliases([origin])
        bound_unit = item.unit
        # When a question gives a bare mass as the declared unit, recover an
        # adjacent material only if another declared unit explicitly names it
        # and the entire qualified quantity can be bound to the question.
        if item.origin == "question" and "mass:" in _quantity(item.value, item.unit, local_aliases).units:
            materials = {
                key.removeprefix("mass:")
                for other in record.inputs if other is not item
                for key in _quantity(other.value, other.unit, aliases).units
                if key.startswith("mass:") and key != "mass:"
            }
            candidates = [f"{item.unit} of {material}" for material in materials]
            bound = [unit for unit in candidates if _anchors(item.value, unit, full_context, within=item.quote, aliases=local_aliases, question_material=item.origin == "question")]
            if len(bound) == 1:
                bound_unit = bound[0]
        if item.quote not in origin or not _anchors(item.value, bound_unit, full_context, within=item.quote, aliases=local_aliases, question_material=item.origin == "question"):
            matches = []
            for (first, second), sentence in (continuations or {}).items():
                if first != item.origin or second not in quotes or not origin:
                    continue
                if sentence != origin + " " + quotes[second]:
                    continue
                if item.quote == sentence:
                    selected = sentence
                elif origin.endswith(item.quote):
                    selected = item.quote + " " + quotes[second]
                else:
                    continue
                whole_left = item.quote == sentence and _anchors(
                    item.value, bound_unit, sentence, within=origin, aliases=local_aliases
                )
                if whole_left or _anchors(item.value, bound_unit, sentence, within=selected, crossing=len(origin), aliases=local_aliases):
                    matches.append(second)
            if len(matches) != 1:
                raise ValueError(
                    "An input value and its unit must occur together in its exact bound quotation "
                    "or in one uniquely bound adjacent source sentence."
                )
            required_claims.add(matches[0])
        inputs.append(_quantity(item.value, bound_unit, local_aliases))
    actual = _evaluate(record.expression, inputs)
    expected = _quantity(record.result_value, record.result_unit, aliases)
    if record.result_unit.lower() in _POINTS:
        source_difference = any(
            item.unit.lower() in _POINTS or (item.unit == "1" and _SHARE_DIFFERENCE.search(item.quote))
            for item in record.inputs
        )
        difference_of_percentages = (
            len(record.inputs) == 2 and all(item.unit.lower() in _PERCENT for item in record.inputs)
            and re.fullmatch(r"\s*x[12]\s*-\s*x[12]\s*", record.expression)
        )
        if not source_difference and not difference_of_percentages:
            raise ValueError("Percentage points require a bound difference in shares or percentages.")
    if actual.units != expected.units:
        raise ValueError("The result unit does not follow from the bound inputs.")
    checked_amount = actual.amount
    if record.decimal_places is not None:
        if ":" in record.result_value:
            raise ValueError("Clock rounding requires an explicit timing rule.")
        unit_scale = _quantity("1", record.result_unit, aliases).amount
        # Round ties away from zero in the requested result unit using exact fractions.
        scale = 10**record.decimal_places
        displayed = checked_amount * scale / unit_scale
        rounded = math.floor(abs(displayed) + Fraction(1, 2))
        checked_amount = Fraction(rounded if displayed >= 0 else -rounded, scale) * unit_scale
    if checked_amount != expected.amount:
        raise ValueError("The proposed result differs from the exact arithmetic.")
    visible_values: set[tuple[bool, Fraction]] = set()
    if not _anchors(record.result_value, record.result_unit, text, visible=True,
                    matched_values=visible_values, aliases=aliases):
        raise ValueError("State the checked result and its unit together in the answer.")
    grounded = numbers(question, include_words=True) | numbers(
        record.result_value, include_words=True
    )
    grounded |= visible_values
    for quote in quotes.values():
        grounded |= numbers(quote, include_words=True)
    if numbers(text) - grounded:
        raise ValueError("Put each distinct calculated result in its own checked answer unit.")
    return required_claims
