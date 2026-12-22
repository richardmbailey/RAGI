"""Select exact source text for an over-budget evidence handoff."""

from __future__ import annotations

import re
from collections import Counter

_WORD = re.compile(r"\w+")


class EvidenceInputSizeError(ValueError):
    """A source-grounded input could not fit before model dispatch."""

    def __init__(self, stage: str, actual: int, limit: int, omitted: int = 0) -> None:
        self.stage = stage
        self.actual = actual
        self.limit = limit
        self.omitted = omitted
        super().__init__(f"{stage} exceeds its input character budget ({actual} characters, limit {limit})")


def ranked_source_interval(text: str, query: str, maximum_chars: int) -> tuple[int, int] | None:
    """Locate one contiguous verbatim excerpt around matching terms.

    Rank clusters of distinct query terms by their rarity in this source. Reserve half
    the available space for surrounding context. Exact offsets always index the original
    string, including when Unicode case folding changes the length of a token.
    """
    if maximum_chars <= 0 or not text:
        return None
    if len(text) <= maximum_chars:
        return 0, len(text)
    terms = {word.casefold() for word in _WORD.findall(query)}
    hits = [
        (match.start(), match.end(), token)
        for match in _WORD.finditer(text)
        if (token := match.group().casefold()) in terms and len(match.group()) <= maximum_chars
    ]
    if not hits:
        return None
    frequencies = Counter(token for _, _, token in hits)
    weights = {token: len(hits) // count for token, count in frequencies.items()}
    active: Counter[str] = Counter()
    left = score = best_score = 0
    first, last, _ = hits[0]
    for right, (_, end, token) in enumerate(hits):
        if active[token] == 0:
            score += weights[token]
        active[token] += 1
        while left < right and end - hits[left][0] > maximum_chars // 2:
            previous = hits[left][2]
            active[previous] -= 1
            if active[previous] == 0:
                score -= weights[previous]
            left += 1
        if score > best_score:
            best_score = score
            first, last = hits[left][0], end

    start = max(0, min((first + last - maximum_chars) // 2, len(text) - maximum_chars))
    end = start + maximum_chars
    # Keep the matched tokens intact and avoid introducing a partial word at either edge.
    while (
        start < first
        and start > 0
        and _WORD.fullmatch(text[start - 1])
        and _WORD.fullmatch(text[start])
    ):
        start += 1
    while (
        end > last
        and end < len(text)
        and _WORD.fullmatch(text[end - 1])
        and _WORD.fullmatch(text[end])
    ):
        end -= 1
    while start < first and text[start].isspace():
        start += 1
    while end > last and text[end - 1].isspace():
        end -= 1
    return start, end
