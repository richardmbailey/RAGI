"""Deterministic checks for whether extractive material can stand as an answer."""

from __future__ import annotations

import re

_NUMERIC_AXIS_PREFIX = re.compile(
    r"^\d+(?:\.\d+)?(?:\s+\d+(?:\.\d+)?){2,}(?:\s|$)"
)
_DANGLING_NUMERIC_REFERENCE = re.compile(
    r"^\d+(?:\.\d+)+(?:\s*,)?\s+(?:where|which|that)\b",
    flags=re.IGNORECASE,
)
_DISPLAY_EQUATION_TERMINAL = re.compile(
    "[=\u2248\u223c<>\u2264\u2265\u2202\u2211][\\s\\S]{0,500}"
    r"\(\d+(?:\.\d+)+\)\s*$"
)
_CONTEXT_DEPENDENT_OPENING = re.compile(
    r"^(?:"
    r"wait a minute\.?$|"
    r"exercise\s+\d+(?:\.\d+)?\b|"
    r"the answer (?:is|was)\b|"
    r"in fact,\s+(?:it|they|this|these|those|he|she)\b|"
    r"this (?:means|shows|implies|suggests|matrix|model|method|result)\b|"
    r"according to\b|"
    r"to (?:understand|see|show|illustrate)\b"
    r")",
    flags=re.IGNORECASE,
)
_CONTEXT_DEPENDENT_NOUN_PHRASE = re.compile(
    r"\b(?:this|that|these|those)\s+(?:new\s+)?"
    r"(?:thing|matrix|model|method|operator|property|properties|result)\b",
    flags=re.IGNORECASE,
)
_TRUNCATED_ELLIPSIS = re.compile(r"(?:\.\s*){3,}$")
_LIST_HEADING_TERMINAL = re.compile(r":\s*\d+\.$")


def is_obvious_non_answer_surface(material: str) -> bool:
    """Reject fragments, source questions, and chart-axis debris."""

    stripped = material.strip()
    return bool(
        not stripped
        or stripped[0].islower()
        or stripped.endswith("?")
        or _NUMERIC_AXIS_PREFIX.match(stripped)
        or _DANGLING_NUMERIC_REFERENCE.match(stripped)
        or _CONTEXT_DEPENDENT_OPENING.match(stripped)
        or _CONTEXT_DEPENDENT_NOUN_PHRASE.search(stripped)
        or _TRUNCATED_ELLIPSIS.search(stripped)
        or _LIST_HEADING_TERMINAL.search(stripped)
    )


def has_terminal_answer_surface(material: str) -> bool:
    """Accept prose punctuation or a displayed equation that completes a clause."""

    stripped = material.rstrip()
    return stripped.endswith((".", "!")) or bool(
        _DISPLAY_EQUATION_TERMINAL.search(stripped)
    )


__all__ = ["has_terminal_answer_surface", "is_obvious_non_answer_surface"]
