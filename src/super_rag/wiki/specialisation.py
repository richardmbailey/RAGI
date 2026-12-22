"""Pure positive-use derivation and bounded question-seed ranking."""

from __future__ import annotations

import math
from typing import Protocol

from pydantic import Field, model_validator

from super_rag.retrieval.contracts.base import CanonicalContract
from super_rag.wiki.routing_contracts import (
    QuestionRoutingNode,
    QuestionRoutingSnapshot,
    QuestionSeedCandidate,
    QuestionSeedChannel,
)


class SeedUtilityRecord(CanonicalContract):
    question_id: str = Field(min_length=1, max_length=300)
    distinct_proven_successor_count: int = Field(ge=0)
    contributing_question_ids: tuple[str, ...]

    @model_validator(mode="after")
    def _contributors_are_canonical(self) -> SeedUtilityRecord:
        expected = tuple(sorted(set(self.contributing_question_ids)))
        if self.contributing_question_ids != expected:
            raise ValueError("seed utility contributors must be sorted and unique")
        if self.distinct_proven_successor_count != len(expected):
            raise ValueError("seed utility count must match its distinct contributors")
        return self


class SeedUtilityProvider(Protocol):
    def derive(self, snapshot: QuestionRoutingSnapshot) -> tuple[SeedUtilityRecord, ...]: ...


class AuthenticatedGraphSeedUtilityProvider:
    """Derive positive utility only from reconciled active graph edges and audits."""

    def derive(self, snapshot: QuestionRoutingSnapshot) -> tuple[SeedUtilityRecord, ...]:
        audits = {audit.question_id: audit for audit in snapshot.answer_audits}
        nodes = {node.question_id: node for node in snapshot.nodes}
        successors: dict[str, set[str]] = {node_id: set() for node_id in nodes}
        for edge in snapshot.edges:
            seed_id = edge.target_question_id
            if seed_id is None or seed_id not in nodes:
                continue
            source = nodes.get(edge.source_question_id)
            audit = audits.get(edge.source_question_id)
            if (
                source is None
                or audit is None
                or audit.revision_id != source.active_revision_id
                or edge.admitted_from_revision_id != source.active_revision_id
                or seed_id not in audit.graph_seed_question_ids
                or not audit.graph_read
                or not audit.graph_written
            ):
                continue
            successors[seed_id].add(source.question_id)
        return tuple(
            SeedUtilityRecord(
                question_id=question_id,
                distinct_proven_successor_count=len(contributors),
                contributing_question_ids=tuple(sorted(contributors)),
            )
            for question_id, contributors in sorted(successors.items())
        )


class SeedRankingPolicy(Protocol):
    def rank(
        self,
        *,
        candidates: tuple[QuestionSeedCandidate, ...],
        utilities: tuple[SeedUtilityRecord, ...],
        limit: int,
    ) -> SeedRankingResult: ...


class RankedSeed(CanonicalContract):
    question_id: str = Field(min_length=1, max_length=300)
    relevance_score: float = Field(ge=0.0, le=1.0)
    utility_count: int = Field(ge=0)
    utility_adjustment: float = Field(ge=0.0, le=1.0)
    ranking_score: float = Field(ge=0.0, le=2.0)
    selected_rank: int = Field(ge=1)


class SeedRankingResult(CanonicalContract):
    policy_version: str = Field(min_length=1, max_length=200)
    ranked: tuple[RankedSeed, ...]
    fallback: str | None = Field(default=None, max_length=100)


class RelevanceFirstSeedRankingPolicy:
    """Use capped positive utility only among candidates with near-equal relevance."""

    policy_version = "wiki-seed-ranking.v1"

    def __init__(
        self,
        *,
        relevance_floor: float = 0.55,
        near_relevance_band: float = 0.08,
        maximum_utility_adjustment: float = 0.08,
        utility_count_cap: int = 8,
        preserve_one_unproven_seed: bool = True,
    ) -> None:
        if maximum_utility_adjustment > near_relevance_band:
            raise ValueError("utility adjustment cannot exceed the near-relevance band")
        self.relevance_floor = relevance_floor
        self.near_relevance_band = near_relevance_band
        self.maximum_utility_adjustment = maximum_utility_adjustment
        self.utility_count_cap = utility_count_cap
        self.preserve_one_unproven_seed = preserve_one_unproven_seed

    def rank(
        self,
        *,
        candidates: tuple[QuestionSeedCandidate, ...],
        utilities: tuple[SeedUtilityRecord, ...],
        limit: int,
    ) -> SeedRankingResult:
        utility_by_id = {
            item.question_id: min(item.distinct_proven_successor_count, self.utility_count_cap)
            for item in utilities
        }
        rows: list[tuple[bool, float, int, float, QuestionSeedCandidate]] = []
        maximum_relevance = max((_relevance(item) for item in candidates), default=0.0)
        for candidate in candidates:
            relevance = _relevance(candidate)
            utility = utility_by_id.get(candidate.question_id, 0)
            near_peer = maximum_relevance - relevance <= self.near_relevance_band
            adjustment = (
                self.maximum_utility_adjustment
                * math.log1p(utility)
                / math.log1p(self.utility_count_cap)
                if utility > 0 and near_peer
                else 0.0
            )
            rows.append(
                (
                    QuestionSeedChannel.exact in candidate.channels,
                    relevance,
                    utility,
                    adjustment,
                    candidate,
                )
            )
        rows.sort(
            key=lambda row: (
                -int(row[0]),
                -(row[1] + row[3]),
                -row[1],
                row[4].question_id,
            )
        )
        selected = rows[:limit]
        if self.preserve_one_unproven_seed and selected and all(row[2] > 0 for row in selected):
            unproven = next(
                (
                    row
                    for row in rows[limit:]
                    if row[2] == 0 and row[1] >= self.relevance_floor and not row[0]
                ),
                None,
            )
            if unproven is not None:
                selected[-1] = unproven
        ranked = tuple(
            RankedSeed(
                question_id=row[4].question_id,
                relevance_score=row[1],
                utility_count=row[2],
                utility_adjustment=row[3],
                ranking_score=row[1] + row[3],
                selected_rank=rank,
            )
            for rank, row in enumerate(selected, start=1)
        )
        return SeedRankingResult(policy_version=self.policy_version, ranked=ranked)


def _relevance(candidate: QuestionSeedCandidate) -> float:
    if QuestionSeedChannel.exact in candidate.channels:
        return 1.0
    return max(candidate.channel_scores.values())


def resolve_ranked_seed_nodes(
    snapshot: QuestionRoutingSnapshot,
    ranking: SeedRankingResult,
) -> tuple[QuestionRoutingNode, ...]:
    """Resolve a ranked result against the same pinned graph or fail closed."""

    nodes = {node.question_id: node for node in snapshot.nodes}
    missing = [item.question_id for item in ranking.ranked if item.question_id not in nodes]
    if missing:
        raise ValueError("ranked seed refers to a question outside the pinned graph")
    return tuple(nodes[item.question_id] for item in ranking.ranked)


__all__ = [
    "AuthenticatedGraphSeedUtilityProvider",
    "RankedSeed",
    "RelevanceFirstSeedRankingPolicy",
    "SeedRankingPolicy",
    "SeedRankingResult",
    "SeedUtilityProvider",
    "SeedUtilityRecord",
    "resolve_ranked_seed_nodes",
]
