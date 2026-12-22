"""Conservative named-source coverage over a protected lexical ranking."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from urllib.parse import urlparse

SOURCE_QUOTA_VERSION = "ragi-conservative-named-source-quota.v1"

_SOURCE_TOKEN = re.compile(r"[a-z0-9]+")


def select_conservative_named_source_quotas(
    query: str,
    lexical_ids: Sequence[str],
    *,
    source_metadata: Mapping[str, tuple[str, str]],
    top_k: int,
    protected_count: int,
) -> tuple[str, ...]:
    """Fill literal named-source gaps without disturbing protected BM25 hits."""

    lexical = tuple(lexical_ids)
    if not query.strip():
        raise ValueError("source-quota query must not be empty")
    if not lexical or len(lexical) != len(set(lexical)):
        raise ValueError("source-quota lexical pool must contain unique identifiers")
    if (
        top_k < 1
        or top_k > len(lexical)
        or protected_count < 0
        or protected_count > top_k
    ):
        raise ValueError("source-quota depths must fit the lexical pool")
    if set(source_metadata) != set(lexical):
        raise ValueError("source metadata must cover the complete lexical pool")

    query_tokens = tuple(_SOURCE_TOKEN.findall(query.casefold()))
    lexical_rank = {identifier: rank for rank, identifier in enumerate(lexical, 1)}
    source_groups: dict[str, list[str]] = {}
    aliases_by_group: dict[str, set[tuple[str, ...]]] = {}
    identifier_group: dict[str, str] = {}
    for identifier in lexical:
        source_name, source_url = source_metadata[identifier]
        source_name = source_name.strip()
        hostname = (urlparse(source_url.strip()).hostname or "").removeprefix("www.")
        group = source_name.casefold() if source_name else hostname.casefold()
        identifier_group[identifier] = group
        if not group:
            continue
        source_groups.setdefault(group, []).append(identifier)
        aliases = aliases_by_group.setdefault(group, set())
        variants = [source_name]
        for separator in ("|", " - ", ":"):
            if separator in source_name:
                variants.append(source_name.split(separator, 1)[0].strip())
        if hostname:
            variants.append(hostname.split(".", 1)[0])
        for value in variants:
            tokens = tuple(_SOURCE_TOKEN.findall(value.casefold()))
            if tokens and sum(len(token) for token in tokens) >= 3:
                aliases.add(tokens)

    candidate_spans: list[tuple[int, int, str, tuple[str, ...]]] = []
    for group, aliases in aliases_by_group.items():
        for alias in aliases:
            width = len(alias)
            for start in range(0, len(query_tokens) - width + 1):
                if query_tokens[start : start + width] == alias:
                    candidate_spans.append((start, start + width, group, alias))
    accepted: list[tuple[int, int, str, tuple[str, ...]]] = []
    occupied: set[int] = set()
    for span in sorted(
        candidate_spans,
        key=lambda item: (-(item[1] - item[0]), item[0], item[2], item[3]),
    ):
        start, end, _, _ = span
        positions = set(range(start, end))
        if positions.isdisjoint(occupied):
            accepted.append(span)
            occupied.update(positions)
    if not accepted:
        return lexical[:top_k]

    spans_by_group: dict[str, list[tuple[int, int]]] = {}
    for start, end, group, _ in accepted:
        spans_by_group.setdefault(group, []).append((start, end))
    requirements: list[tuple[int, str, int]] = []
    for group, spans in spans_by_group.items():
        plural = any(
            "articles" in query_tokens[max(0, start - 3) : end + 4]
            for start, end in spans
        )
        requirements.append(
            (
                min(start for start, _ in spans),
                group,
                max(len(spans), 2 if plural else 1),
            )
        )
    requirements.sort(key=lambda item: (item[0], item[1]))
    explicit_groups = {group for _, group, _ in requirements}
    selected = list(lexical[:top_k])
    for _, group, quota in requirements:
        candidates = source_groups[group]
        while sum(identifier_group[item] == group for item in selected) < quota:
            addition = next((item for item in candidates if item not in selected), None)
            evictable = [
                item
                for item in selected
                if lexical_rank[item] > protected_count
                and identifier_group[item] not in explicit_groups
            ]
            if addition is None or not evictable:
                break
            eviction = max(evictable, key=lambda item: (lexical_rank[item], item))
            selected.remove(eviction)
            selected.append(addition)
            selected.sort(key=lexical_rank.__getitem__)
    return tuple(selected)


__all__ = ["SOURCE_QUOTA_VERSION", "select_conservative_named_source_quotas"]
