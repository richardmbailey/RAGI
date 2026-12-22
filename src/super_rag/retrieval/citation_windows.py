"""Select excerpts around exact quotations in saved source text."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from itertools import islice
from typing import NamedTuple

CITATION_EXCERPT_LIMIT = 4_000
_REPEAT_CONTEXT_CHARS = 150
CITATION_EXCERPT_SEPARATOR = "\n\n[…]\n\n"


def citation_windows(
    source: str, quotes: tuple[str, ...], *, limit: int = CITATION_EXCERPT_LIMIT
) -> tuple[tuple[int, int], ...]:
    """Return half-open source offsets around all uniquely located quotes.

    Matching tolerates whitespace differences. The returned slices preserve the
    original text and fit the character limit even after omission markers are added.
    """
    matches = [span for quote in set(quotes) if (span := unique_quote_span(source, quote)) is not None]
    return _windows_around_matches(len(source), matches, limit)


def _windows_around_matches(
    length: int, matches: list[tuple[int, int]], limit: int,
) -> tuple[tuple[int, int], ...]:
    matches = sorted(matches)
    if not matches or limit <= 0:
        return ()
    if length <= limit:
        return ((0, length),)

    best = _merge_close_windows(matches)
    if _display_length(best) > limit:
        return ()

    # Grow all available sides equally so each quote gains nearby context.
    # A short omitted gap can cost more to mark than to include in full.
    lowest, highest = 1, limit
    while lowest <= highest:
        radius = (lowest + highest) // 2
        expanded = _merge_close_windows(
            (max(0, start - radius), min(length, end + radius)) for start, end in matches
        )
        if _display_length(expanded) <= limit:
            best = expanded
            lowest = radius + 1
        else:
            highest = radius - 1
    return best


def render_citation_windows(source: str, ranges: tuple[tuple[int, int], ...]) -> str:
    """Join original source slices with a visible marker for each omitted gap."""
    return CITATION_EXCERPT_SEPARATOR.join(source[start:end] for start, end in ranges)


def unique_quote_span(source: str, quote: str) -> tuple[int, int] | None:
    spans = _quote_spans(source, quote)
    first = next(spans, None)
    return first if next(spans, None) is None else None


def _quote_spans(source: str, quote: str) -> Iterator[tuple[int, int]]:
    words = quote.split()
    if words:
        pattern = re.compile(r"\s+".join(re.escape(word) for word in words))
        match = pattern.search(source)
        while match is not None:
            yield match.span()
            match = pattern.search(source, match.start() + 1)


class DisplayedQuotes(NamedTuple):
    ranges: tuple[tuple[int, int], ...]
    visible_quotes: set[str]


def project_reviewed_quotes(
    sources: Mapping[str, str], bindings: Sequence[tuple[str, tuple[str, ...]]],
) -> dict[str, DisplayedQuotes]:
    """Project released claims within the inspected text supplied for each bound source."""
    quotes_by_source: dict[str, set[str]] = {}
    for quote, evidence_ids in bindings:
        for eid in evidence_ids:
            if eid in sources:
                quotes_by_source.setdefault(eid, set()).add(quote)

    displayed: dict[str, DisplayedQuotes] = {}
    for eid, quotes in quotes_by_source.items():
        source = sources[eid]
        unique = {q: span for q in quotes if (span := unique_quote_span(source, q)) is not None}
        ranges = _windows_around_matches(len(source), list(unique.values()), CITATION_EXCERPT_LIMIT)
        if ranges:
            displayed[eid] = DisplayedQuotes(ranges, set(unique))

    # Revisit only unavailable citations for claims without any displayed support.
    missing: dict[str, set[str]] = {}
    for quote, evidence_ids in bindings:
        if any(eid in displayed and quote in displayed[eid].visible_quotes for eid in evidence_ids):
            continue
        for eid in evidence_ids:
            if eid in sources and eid not in displayed:
                missing.setdefault(eid, set()).add(quote)
    for eid, quotes in missing.items():
        recovered = _repeated_quote_context(sources[eid], quotes)
        if recovered:
            displayed[eid] = recovered
    return displayed


def _repeated_quote_context(source: str, quotes: set[str]) -> DisplayedQuotes | None:
    context: list[tuple[int, int]] = []
    repeated = set()
    for quote in quotes:
        # Distinct match starts each need at least one displayed character.
        spans = list(islice(_quote_spans(source, quote), CITATION_EXCERPT_LIMIT + 1))
        if len(spans) > CITATION_EXCERPT_LIMIT:
            return None
        if len(spans) < 2:
            continue
        repeated.add(quote)
        for start, end in spans:
            context.append((max(0, start - _REPEAT_CONTEXT_CHARS), min(len(source), end + _REPEAT_CONTEXT_CHARS)))
        merged = _merge_close_windows(sorted(context))
        if _display_length(merged) > CITATION_EXCERPT_LIMIT:
            return None
        context = list(merged)
    ranges = _windows_around_matches(len(source), context, CITATION_EXCERPT_LIMIT)
    return DisplayedQuotes(ranges, repeated) if ranges else None


def _merge_close_windows(windows: Iterable[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    merged: list[tuple[int, int]] = []
    for start, end in windows:
        if merged and start - merged[-1][1] <= len(CITATION_EXCERPT_SEPARATOR):
            previous_start, previous_end = merged[-1]
            merged[-1] = (previous_start, max(previous_end, end))
        else:
            merged.append((start, end))
    return tuple(merged)


def _display_length(windows: tuple[tuple[int, int], ...]) -> int:
    return sum(end - start for start, end in windows) + (
        (len(windows) - 1) * len(CITATION_EXCERPT_SEPARATOR)
    )
