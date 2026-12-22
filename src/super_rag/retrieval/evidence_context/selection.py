"""Choose complete runs while preserving the original reading allowances."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from .lines import Statement


@dataclass(frozen=True)
class Selection:
    keys: tuple[str, ...]
    included: tuple[tuple[str, ...], ...]
    unavailable: dict[str, str]


def select(
    initial: tuple[str, ...],
    protected: set[str],
    required: Mapping[str, tuple[str, ...]],
    candidates: Mapping[str, tuple[Statement, ...]],
    lengths: Mapping[str, int],
) -> Selection:
    """Swap only if the original material becomes more readable overall.

    Credit retained characters by their original rank. Give an equal bonus
    for those whose containing statement is intact. New characters earn no
    direct credit. The question and answers play no part in this decision.
    """
    original = set(initial)
    budget = sum(lengths[key] for key in initial)
    weight = {k: len(initial) - i for i, k in enumerate(initial)}

    def fit(reserve: set[str]) -> tuple[set[str], str]:
        held: set[str] = set()
        allowance = budget

        def admit(keys: set[str]) -> str:
            nonlocal allowance
            pending = list(keys)
            additional: set[str] = set()
            while pending:
                key = pending.pop()
                if key not in held and key not in additional:
                    additional.add(key)
                    pending.extend(required.get(key, ()))
            if len(held) + len(additional) > len(initial):
                return "passage_limit"
            cost = sum(lengths[k] for k in additional)
            if cost > allowance:
                return "text_limit"
            held.update(additional)
            allowance -= cost
            return ""

        reason = admit(reserve)
        if not reason:
            for key in initial:
                admit({key})
        return held, reason

    bonuses: dict[tuple[str, ...], int] = {}
    # Each original is partitioned once, even if several ranked anchors
    # propose the same sentence. Distinct spans on one line can both count.
    for key in initial:
        for group in dict.fromkeys(candidates.get(key, ())):
            if not group.bounded:
                continue
            length = sum(p.end - p.start for p in group.parts if p.key == key)
            if length:
                bonuses[group.keys] = bonuses.get(group.keys, 0) + weight[key] * length

    def score(selection: set[str]) -> int:
        retained = sum(weight[k] * lengths[k] for k in selection & original)
        return retained + sum(v for keys, v in bonuses.items() if all(k in selection for k in keys))

    if not protected <= original or not all(set(v) <= original for v in required.values()):
        raise ValueError("missing protected passage in evidence context")
    reserve = protected.copy()
    held = original
    included = []
    unavailable: dict[str, str] = {}
    while True:
        best = score(held)
        winner = None
        unavailable = {}
        for group_ids in bonuses:
            if all(k in held for k in group_ids) or all(k in original for k in group_ids):
                continue
            trial, reason = fit(reserve.union(group_ids))
            value = score(trial) if not reason else -1
            if value > best:
                best, winner = value, (group_ids, trial)
            for key in group_ids:
                if key in original:
                    unavailable[key] = reason or "insufficient_gain"
        if winner is None:
            break
        group_ids, held = winner
        included.append(group_ids)
        reserve.update(group_ids)
    if held == original:
        return Selection(initial, (), unavailable)

    # Preserve the original ranking. A new companion follows its first
    # retained anchor, but is never given an independent search rank.
    picked: dict[str, None] = {}
    for key in initial:
        if key in held:
            picked[key] = None
            for group_ids in included:
                if key in group_ids:
                    picked.update(dict.fromkeys(k for k in group_ids if k not in original))
    if picked.keys() != held:
        raise ValueError("inconsistent evidence context selection")
    return Selection(tuple(picked), tuple(included), unavailable)


def close_overlaps(groups: Mapping[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
    """The bounded assessment checks one hop. Unite intersecting prose groups across waves."""
    if any(k not in groups.get(peer, ()) for k, peers in groups.items() for peer in peers):
        raise ValueError("nonreciprocal required statement group")
    joined: dict[str, tuple[str, ...]] = {}
    for lead in groups:
        if lead in joined:
            continue
        members = dict.fromkeys((lead,))
        pending = [lead]
        while pending:
            for other in groups.get(pending.pop(), ()):
                if other not in members:
                    members[other] = None
                    pending.append(other)
        for key in members:
            joined[key] = tuple(m for m in members if m != key)
    return joined
