"""Conservative temporal-scope classification for explicit query wording."""

from __future__ import annotations

import re
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from super_rag.retrieval.temporal_resolution import TemporalQueryScope


class TemporalScopeReason(StrEnum):
    explicit_current_marker = "explicit_current_marker"
    explicit_historical_marker = "explicit_historical_marker"
    mixed_temporal_markers = "mixed_temporal_markers"
    ambiguous_temporal_lexeme = "ambiguous_temporal_lexeme"
    no_explicit_temporal_marker = "no_explicit_temporal_marker"


class TemporalScopeClassification(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    scope: TemporalQueryScope
    reason: TemporalScopeReason
    matched_markers: tuple[str, ...] = Field(default=(), max_length=20)


_CURRENT_PATTERNS = (
    re.compile(r"\bcurrently\b", re.IGNORECASE),
    re.compile(r"\bas\s+of\s+(?:right\s+)?now\b", re.IGNORECASE),
    re.compile(r"\btoday['\u2019]s\b", re.IGNORECASE),
    re.compile(r"\btoday\b(?!['\u2019]s)", re.IGNORECASE),
    re.compile(r"\bat\s+present\b", re.IGNORECASE),
    re.compile(
        r"\b(?:latest|most\s+recent)\s+"
        r"(?:version|revision|edition|policy|guidance|release|requirements?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bcurrent\s+"
        r"(?:version|revision|edition|policy|guidance|release|requirements?|status|state)\b",
        re.IGNORECASE,
    ),
)

_DATE_EXPRESSION = (
    r"(?:[12]\d{3}-\d{2}-\d{2}|[12]\d{3}|"
    r"(?:january|february|march|april|may|june|july|august|september|"
    r"october|november|december)\s+(?:\d{1,2}(?:st|nd|rd|th)?(?:,\s*)?)?[12]\d{3})"
)
_HISTORICAL_PATTERNS = (
    re.compile(
        rf"\b(?:in|during|as\s+of|on|by)\s+{_DATE_EXPRESSION}\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bat\s+the\s+time\b", re.IGNORECASE),
    re.compile(r"\bprevious(?:ly)?\b", re.IGNORECASE),
    re.compile(r"\bformerly\b", re.IGNORECASE),
    re.compile(r"\bbefore\b", re.IGNORECASE),
    re.compile(r"\bafter\b", re.IGNORECASE),
    re.compile(r"\bhistoric(?:al|ally)?\b", re.IGNORECASE),
    re.compile(r"\bpast\b", re.IGNORECASE),
)

_AMBIGUOUS_TEMPORAL_LEXEME = re.compile(
    r"\b(?:current|present|latest|recent|today|now)\b",
    re.IGNORECASE,
)
_QUOTED_TEXT = re.compile(r"(['\"\u201c\u2018])(?:(?!\1).)*?(['\"\u201d\u2019])")


def classify_temporal_query_scope(query: str) -> TemporalScopeClassification:
    """Classify explicit temporal wording without inferring unstated intent."""

    if not query.strip():
        raise ValueError("query must contain non-whitespace text")
    unquoted_query = _mask_quoted_text(query)
    current = _find_markers(unquoted_query, _CURRENT_PATTERNS)
    historical = _find_markers(unquoted_query, _HISTORICAL_PATTERNS)
    markers = tuple(marker for _, marker in sorted((*current, *historical)))

    if current and historical:
        return TemporalScopeClassification(
            scope=TemporalQueryScope.historical,
            reason=TemporalScopeReason.mixed_temporal_markers,
            matched_markers=markers,
        )
    if historical:
        return TemporalScopeClassification(
            scope=TemporalQueryScope.historical,
            reason=TemporalScopeReason.explicit_historical_marker,
            matched_markers=markers,
        )
    if current:
        return TemporalScopeClassification(
            scope=TemporalQueryScope.current_state,
            reason=TemporalScopeReason.explicit_current_marker,
            matched_markers=markers,
        )
    if _AMBIGUOUS_TEMPORAL_LEXEME.search(query):
        return TemporalScopeClassification(
            scope=TemporalQueryScope.unspecified,
            reason=TemporalScopeReason.ambiguous_temporal_lexeme,
        )
    return TemporalScopeClassification(
        scope=TemporalQueryScope.unspecified,
        reason=TemporalScopeReason.no_explicit_temporal_marker,
    )


def _find_markers(
    query: str,
    patterns: tuple[re.Pattern[str], ...],
) -> tuple[tuple[int, str], ...]:
    matches: list[tuple[int, str]] = []
    occupied: set[tuple[int, int]] = set()
    for pattern in patterns:
        for match in pattern.finditer(query):
            span = match.span()
            if span in occupied:
                continue
            occupied.add(span)
            marker = " ".join(match.group(0).lower().replace("\u2019", "'").split())
            matches.append((match.start(), marker))
    return tuple(sorted(matches))


def _mask_quoted_text(query: str) -> str:
    return _QUOTED_TEXT.sub(lambda match: " " * len(match.group(0)), query)


__all__ = [
    "TemporalScopeClassification",
    "TemporalScopeReason",
    "classify_temporal_query_scope",
]
