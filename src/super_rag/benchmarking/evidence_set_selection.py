"""Deterministic information-demand coverage for bounded retrieval sets."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from urllib.parse import urlparse

_FACET_CONNECTOR = re.compile(
    r"\s*(?:,\s*)?(?:"
    r"while(?:\s+also)?|whereas|compared\s+to|"
    r"align(?:s|ed|ing)?\s+with|"
    r"and\s+does\s+another|"
    r"and\s+do\s+both(?:\s+of)?(?:\s+these)?\s+claims?\s+contrast\s+with"
    r")\s+",
    flags=re.IGNORECASE,
)
_SYNTHESIS_SUFFIX = re.compile(
    r",\s*(?:"
    r"indicating|suggesting|showing|with\s+one\s+showing|"
    r"or\s+(?:are|do|does|did)\s+(?:there|they|both)"
    r")\b.*[?]?\s*$",
    flags=re.IGNORECASE,
)
_SOURCE_TOKEN = re.compile(r"[a-z0-9]+")


def comparison_information_demands(query: str) -> tuple[str, ...]:
    """Return the whole question plus high-confidence comparison facets."""

    whole = query.strip()
    if not whole:
        raise ValueError("comparison query must not be empty")
    core = _SYNTHESIS_SUFFIX.sub("", whole).strip(" ,;?")
    facets = [part.strip(" ,;?") for part in _FACET_CONNECTOR.split(core)]
    facets = [part for part in facets if len(part.split()) >= 4]
    demands = [whole]
    observed = {whole.casefold()}
    if len(facets) >= 2:
        for facet in facets:
            key = facet.casefold()
            if key not in observed:
                demands.append(facet)
                observed.add(key)
    return tuple(demands)


def select_demand_coverage_set(
    lexical_ids: Sequence[str],
    *,
    demand_scores: Sequence[Mapping[str, float]],
    top_k: int,
    protected_count: int,
    coverage_depth: int = 1,
    credit_protected: bool = True,
) -> tuple[str, ...]:
    """Greedily cover distinct demands, then return the set in lexical order."""

    identifiers = tuple(lexical_ids)
    if not identifiers or len(identifiers) != len(set(identifiers)):
        raise ValueError("lexical pool must contain different non-empty identifiers")
    if (
        top_k < 1
        or top_k > len(identifiers)
        or protected_count < 0
        or coverage_depth < 1
        or coverage_depth > top_k
    ):
        raise ValueError("demand-set selection depths must fit the lexical pool")
    if not demand_scores:
        raise ValueError("demand-set selection requires at least one information demand")
    identifier_set = set(identifiers)
    lexical_rank = {identifier: rank for rank, identifier in enumerate(identifiers, start=1)}
    utilities: list[dict[str, float]] = []
    for scores in demand_scores:
        if set(scores) != identifier_set:
            raise ValueError("demand scores must cover the complete lexical pool")
        if any(not math.isfinite(float(value)) for value in scores.values()):
            raise ValueError("demand scores must be finite")
        ranked = sorted(
            identifiers,
            key=lambda identifier: (
                -float(scores[identifier]),
                lexical_rank[identifier],
                identifier,
            ),
        )
        utilities.append(
            {identifier: 1.0 / rank for rank, identifier in enumerate(ranked, start=1)}
        )

    selected = list(identifiers[: min(protected_count, top_k)])
    selected_set = set(selected)
    coverage_selected = list(selected) if credit_protected else []
    def coverage(utility: Mapping[str, float], chosen: Sequence[str]) -> float:
        values = sorted((utility[identifier] for identifier in chosen), reverse=True)
        return math.fsum(values[:coverage_depth])

    covered = [coverage(utility, coverage_selected) for utility in utilities]
    while len(selected) < top_k:
        remaining = [identifier for identifier in identifiers if identifier not in selected_set]

        def objective(identifier: str) -> tuple[float, int, str]:
            marginal_coverage = math.fsum(
                coverage(utility, (*coverage_selected, identifier)) - covered[index]
                for index, utility in enumerate(utilities)
            )
            lexical_prior = 1.0 / lexical_rank[identifier]
            return (marginal_coverage + lexical_prior, -lexical_rank[identifier], identifier)

        chosen = max(remaining, key=objective)
        selected.append(chosen)
        selected_set.add(chosen)
        coverage_selected.append(chosen)
        for index, utility in enumerate(utilities):
            covered[index] = coverage(utility, coverage_selected)

    selected.sort(key=lexical_rank.__getitem__)
    return tuple(selected)


def apply_named_source_quotas(
    query: str,
    lexical_ids: Sequence[str],
    selected_ids: Sequence[str],
    *,
    source_metadata: Mapping[str, tuple[str, str]],
    top_k: int,
    protected_count: int,
) -> tuple[str, ...]:
    """Overlay literal query-named source quotas on a fixed retrieval set."""

    lexical = tuple(lexical_ids)
    selected = tuple(selected_ids)
    if not lexical or len(lexical) != len(set(lexical)):
        raise ValueError("source-quota lexical pool must contain unique identifiers")
    if (
        top_k < 1
        or top_k > len(lexical)
        or protected_count < 0
        or protected_count > top_k
    ):
        raise ValueError("source-quota depths must fit the lexical pool")
    if len(selected) != top_k or len(selected) != len(set(selected)) or not set(
        selected
    ).issubset(lexical):
        raise ValueError("selected source-quota set must be unique, in-pool, and top_k")
    if set(source_metadata) != set(lexical):
        raise ValueError("source metadata must cover the complete lexical pool")

    query_tokens = tuple(_SOURCE_TOKEN.findall(query.casefold()))
    if not query_tokens:
        return selected
    lexical_rank = {identifier: rank for rank, identifier in enumerate(lexical)}

    source_groups: dict[str, list[str]] = {}
    aliases_by_group: dict[str, set[tuple[str, ...]]] = {}
    for identifier in lexical:
        source_name, source_url = source_metadata[identifier]
        source_name = source_name.strip()
        hostname = (urlparse(source_url.strip()).hostname or "").removeprefix("www.")
        group = source_name.casefold() if source_name else hostname.casefold()
        if not group:
            continue
        source_groups.setdefault(group, []).append(identifier)
        aliases = aliases_by_group.setdefault(group, set())
        source_variants = [source_name]
        for separator in ("|", " - ", ":"):
            if separator in source_name:
                source_variants.append(source_name.split(separator, 1)[0].strip())
        if hostname:
            source_variants.append(hostname.split(".", 1)[0])
        for value in source_variants:
            tokens = tuple(_SOURCE_TOKEN.findall(value.casefold()))
            if tokens and sum(len(token) for token in tokens) >= 3:
                aliases.add(tokens)

    requirements: list[tuple[int, str, bool]] = []
    for group, aliases in aliases_by_group.items():
        occurrences: list[tuple[int, int]] = []
        for alias in aliases:
            width = len(alias)
            for start in range(0, len(query_tokens) - width + 1):
                if query_tokens[start : start + width] == alias:
                    occurrences.append((start, width))
        if not occurrences:
            continue
        start, width = min(occurrences, key=lambda item: (item[0], -item[1]))
        local_tokens = query_tokens[max(0, start - 3) : start + width + 4]
        requirements.append((start, group, "articles" in local_tokens))
    requirements.sort(key=lambda item: (item[0], item[1]))
    if not requirements:
        return selected

    overlaid = list(lexical[:protected_count])
    overlaid_set = set(overlaid)

    def add(identifier: str) -> None:
        if len(overlaid) < top_k and identifier not in overlaid_set:
            overlaid.append(identifier)
            overlaid_set.add(identifier)

    # Cover every literally named source once before allocating second slots to
    # sources that the query describes with the local plural word "articles".
    for _, group, _ in requirements:
        candidates = source_groups[group]
        if candidates:
            add(candidates[0])
    for _, group, plural in requirements:
        candidates = source_groups[group]
        if plural and len(candidates) >= 2:
            add(candidates[1])
    for identifier in (*selected, *lexical):
        add(identifier)
        if len(overlaid) == top_k:
            break
    overlaid.sort(key=lexical_rank.__getitem__)
    return tuple(overlaid)


def select_conservative_named_source_quotas(
    query: str,
    lexical_ids: Sequence[str],
    *,
    source_metadata: Mapping[str, tuple[str, str]],
    top_k: int,
    protected_count: int,
) -> tuple[str, ...]:
    """Start from BM25 and add only genuinely missing named-source evidence."""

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
            eviction = max(
                evictable,
                key=lambda item: (lexical_rank[item], item),
            )
            selected.remove(eviction)
            selected.append(addition)
            selected.sort(key=lexical_rank.__getitem__)
    return tuple(selected)
