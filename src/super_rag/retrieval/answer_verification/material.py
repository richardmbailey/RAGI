"""Bind a proposed answer to the same text and citation groups that will be shown."""

from __future__ import annotations

import re

from super_rag.retrieval.associative_evidence.policy import exact_digest
from super_rag.retrieval.checked_calculation import numbers
from super_rag.retrieval.semantic_answer_slice import (
    CheckedCalculationDraftUnit,
    SemanticAnswerDraftProposal,
    SemanticAnswerRejectedError,
    SemanticAnswerSliceEvidence,
    SemanticClaimProposal,
    SemanticDerivedAnswerDraftUnit,
    _render_unit_text,
)

from .review import Submission


class MaterialError(SemanticAnswerRejectedError):
    """A local check that the writer may be able to repair without changing sources."""


# Apostrophes between letters belong to the quoted words.
_QUOTED = re.compile(
    r'"([^"]+)"|“([^”]+)”|«([^»]+)»|'
    r"\u2018((?:[^\u2019]|(?<=\w)\u2019(?=\w))+)\u2019(?!\w)|"
    r"(?<!\w)'((?:[^']|(?<=\w)'(?=\w))+)'(?!\w)"
)
_REFERENCE = re.compile(r"\[\s*(?:[CE]?\d+)(?:\s*[,\-\u2013]\s*[CE]?\d+)*\s*\]|\]\s*\(")


def _contains(text: str, quote: str) -> bool:
    words = " ".join(quote.split())
    return bool(words) and words in " ".join(text.split())


def _check_words(text: str, originals: tuple[str, ...]) -> None:
    if _REFERENCE.search(text):
        raise MaterialError("Remove manual reference numbers or links. Use the bound citations.")
    for match in _QUOTED.finditer(text):
        quoted = next(fragment for fragment in match.groups() if fragment)
        if not any(_contains(p, quoted) for p in originals):
            raise MaterialError("The quoted words do not occur in the cited text.")


_GROUPED = re.compile(r"(?<![\w.,])\d{1,3}(?:[ \u00a0\u2009\u202f]\d{3})+(?!\w)")


def _numeric_text(value: str) -> str:
    """Use a copy solely for numerical screening. Preserve the source and quoted characters."""
    return _GROUPED.sub(lambda match: "".join(match[0].split()), value)


# A clearly marked location can establish a reference, never a measurement.
# Preserve ambiguous uses of "figure" for the usual quantity check.
_LOCATION = re.compile(
    r"\b(?P<kind>fig(?:ure)?\.?|table|section|chapter|appendix|page|p\.)"
    r"\s*(?P<number>\d+(?:\.\d+)*)(?P<panel>\s*\([a-z]\)|[a-z])?(?!\w|[.,:/]\d)",
    re.I,
)
_END_OF_LABEL = re.compile(r"\s*(?:$|[.,;:)\]!?])")
_LABEL_START = re.compile(r"(?:^|[.!?]\s+|\b(?:see|consult|in)\s+)$", re.I)


def _separate(text: str) -> tuple[str, set[tuple[str, str, str]]]:
    labels = set()

    def classify(match: re.Match[str]) -> str:
        kind = match["kind"].casefold().rstrip(".")
        suffix = match["panel"] or ""
        panel = suffix.strip().strip("()").casefold()
        if kind == "figure" and not suffix.startswith("("):
            # A bare number can also express an amount. Only recognise a
            # free-standing label or explicit reference with a clear end.
            if not _LABEL_START.search(text[: match.start()]) or not (
                suffix.strip().startswith("(")
                or (not panel and _END_OF_LABEL.match(text, match.end()))
            ):
                return match[0]
        labels.add(({"fig": "figure", "p": "page"}.get(kind, kind), match["number"], panel))
        return " <location> "

    return _numeric_text(_LOCATION.sub(classify, text)), labels


def _check_figures(text: str, question: str, originals: tuple[str, ...]) -> None:
    """Screen explicit quantities. Direction, meaning, unit and denominator still require review."""
    locations = set()
    available = numbers(_separate(question)[0], include_words=True)
    for passage in originals:
        quantities, labels = _separate(passage)
        locations.update(labels)
        available |= numbers(quantities, include_words=True)
    amounts, mentioned = _separate(text)
    if mentioned - locations:
        raise MaterialError("A document location needs the matching label in the cited passages.")
    # Both "3% less" and "-3%" can describe the same amount. A magnitude
    # match never establishes that the direction, comparison or scale is sound.
    magnitudes = {(clock, abs(value)) for clock, value in available}
    for token in re.finditer(r"(?<![\w.,])[-+\u2212]?\d+(?:[.,:/]\d+)*", amounts):
        for clock, value in numbers(token[0]):
            if (clock, abs(value)) not in magnitudes:
                raise MaterialError(
                    f"The figure {token[0]} needs a source or a checked calculation."
                )


def prepare(
    question: str,
    draft: SemanticAnswerDraftProposal,
    claims: dict[str, SemanticClaimProposal],
    evidence: dict[str, SemanticAnswerSliceEvidence],
    concerns: tuple[str, ...],
    layout: bool,
) -> Submission:
    if any(
        alias != item.evidence_alias
        or item.source_digest != exact_digest(item.source_text)
        or not item.source_text.strip()
        for alias, item in evidence.items()
    ):
        raise ValueError("changed source input")
    bindings: dict[str, dict[str, object]] = {}
    for key, claim in claims.items():
        aliases = claim.evidence_aliases
        if (
            key != claim.claim_alias
            or len(set(aliases)) != len(aliases)
            or not set(aliases) <= evidence.keys()
            or not any(_contains(evidence[a].source_text, claim.exact_quote) for a in aliases)
        ):
            raise MaterialError("A claim quotation does not match its bound evidence.")
        bindings[key] = dict(
            sources=aliases, anchor=claim.exact_quote, qualifications=claim.qualifiers
        )
    units: list[dict[str, object]] = []
    for index, unit in enumerate(draft.units):
        material = _render_unit_text(unit, layout)
        if (
            len(set(unit.claim_aliases)) != len(unit.claim_aliases)
            or not set(unit.claim_aliases) <= claims.keys()
        ):
            raise MaterialError("Unknown or duplicated claim in answer.")
        originals = tuple(
            evidence[e].source_text
            for key in unit.claim_aliases
            for e in claims[key].evidence_aliases
        )
        calc = unit.calculation if isinstance(unit, CheckedCalculationDraftUnit) else None
        if isinstance(unit, SemanticDerivedAnswerDraftUnit) and (
            (unit.derived_explanation_kind == "calculation") != (calc is not None)
            or not set(unit.premise_claim_aliases) <= set(unit.claim_aliases)
        ):
            raise MaterialError("Missing calculation or unbound premise.")
        _check_words(material, originals)
        # Checked computations use the existing exact operand and unit verifier
        # before entry and again at checkpoint creation.
        if calc is None:
            _check_figures(material, question, originals)
        units.append(
            dict(
                index=index,
                text=material,
                claims=unit.claim_aliases,
                checked_calculation=calc.model_dump(mode="json") if calc else None,
            )
        )
    for note in draft.limitations:
        if not note.strip():
            raise MaterialError("A limitation is empty.")
        _check_words(note, ())
    return Submission(
        question, tuple(units), draft.limitations, bindings, tuple(evidence.values()), concerns
    )
