"""Optional attention priorities. The walk never selects, drops or approves source text."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence

import numpy as np

from .graph import Graph, Link

MAX_STEPS = 96
RESTART = 0.25
TOLERANCE = 1e-9


def _weight(edge: Link) -> float:
    if not 0 <= edge.strength <= 1:
        raise ValueError("invalid strength")
    if edge.origin == "interpretation":
        if edge.relevance is None or not 0 <= edge.relevance <= 1:
            raise ValueError("invalid relevance")
        return edge.strength * (0.5 + 0.5 * edge.relevance)
    return edge.strength


def propagate(
    graph: Graph, edges: Sequence[Link] | None = None, *, max_steps: int = MAX_STEPS
) -> tuple[dict[str, float], ...]:
    """A damped walk on the bounded graph, including step zero for inspection.

    A repeated pair contributes its strongest connection once. Discount generic
    destinations by their count of different neighbours. Divide each row by its
    sum so a sender cannot create mass. Dangling senders return to the seed.
    """
    if not 1 <= max_steps <= MAX_STEPS:
        raise ValueError("unbounded walk")
    names = (
        "Q",
        *graph.requirements,
        *graph.passages,
        *(f"M{i + 1}" for i in range(len(graph.associations))),
        *(f"G{i + 1}" for i in range(len(graph.leads))),
    )
    index = {k: i for i, k in enumerate(names)}
    n = len(index)
    weights = np.zeros((n, n), dtype=np.float64)
    seed = np.zeros(n, dtype=np.float64)
    for edge in graph.links() if edges is None else edges:
        if edge.left not in index or edge.right not in index or edge.left == edge.right:
            raise ValueError("invalid connection")
        i, j = index[edge.left], index[edge.right]
        w = _weight(edge)
        weights[i, j] = weights[j, i] = max(weights[i, j], w)
        if edge.origin == "overlap":
            if edge.right not in graph.passages or (
                edge.left != "Q" and edge.left not in graph.requirements
            ):
                raise ValueError("invalid overlap")
            seed[j] = max(seed[j], w)
    if seed.sum() > 0:
        seed = 0.2 * (seed / seed.sum())
    share = (1.0 - float(seed.sum())) / 2
    seed[0] = share
    seed[1 : 1 + len(graph.requirements)] = share / len(graph.requirements)

    degree = np.count_nonzero(weights, axis=0)
    weights /= np.maximum(1, degree)
    totals = weights.sum(axis=1)
    dangling = totals == 0
    # Sparse multiplication in a fixed order makes regeneration independent of BLAS threads.
    source, target = np.nonzero(weights)
    shares = weights[source, target] / totals[source]
    current = seed
    trajectory = [dict(zip(names, current.tolist(), strict=True))]
    for _ in range(max_steps):
        moved = np.bincount(target, weights=current[source] * shares, minlength=n)
        moved = moved + current[dangling].sum() * seed
        nxt = RESTART * seed + (1 - RESTART) * moved
        if not np.isfinite(nxt).all() or np.any(nxt < 0) or abs(float(nxt.sum()) - 1) > 1e-12:
            raise ArithmeticError("invalid activation mass")
        trajectory.append(dict(zip(names, nxt.tolist(), strict=True)))
        if np.abs(nxt - current).sum() < TOLERANCE:
            return tuple(trajectory)
        current = nxt
    raise ArithmeticError("activation did not converge")


def lead_order(graph: Graph, first: int, scores: Mapping[str, float]) -> tuple[int, ...]:
    """Only rank new leads. The ordinary search checks and challenge slot still apply."""
    return tuple(sorted(range(first, len(graph.leads)), key=lambda i: -scores[f"G{i + 1}"]))


def note_order(
    graph: Graph, aliases: Mapping[str, str], passes: Sequence[int], scores: Mapping[str, float]
) -> tuple[int, ...]:
    """Prioritise recent readings and make space for a less represented perspective.

    Choose one highly activated note first. Where possible consider a different
    source next. Prefer those also prompting a challenge, then rarer sources.
    These are proxies for diversity. We never infer agreement from these values.
    """
    if len(passes) != len(graph.associations):
        raise ValueError("missing reading numbers")
    visible = {
        i: set(a.passages)
        for i, a in enumerate(graph.associations)
        if set(a.passages) <= aliases.keys()
    }
    challenges = {p for lead in graph.leads if lead.challenge for p in lead.passages}
    counts = Counter(p for refs in visible.values() for p in refs)
    result: list[int] = []
    for stage in sorted({passes[i] for i in visible}, reverse=True):
        group = sorted(
            (i for i in visible if passes[i] == stage), key=lambda i: -scores[f"M{i + 1}"]
        )
        first = group.pop(0)
        result.append(first)
        other = {i: visible[i] - visible[first] for i in group if visible[i] - visible[first]}
        if other:
            second = min(
                other,
                key=lambda i: (not bool(challenges & other[i]), min(counts[p] for p in other[i])),
            )
            group.remove(second)
            result.append(second)
        result.extend(group)
    return tuple(result)
