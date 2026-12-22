"""Bounded query decomposition and jointly sufficient evidence-set recovery."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.contracts import canonical_digest, text_digest

EVIDENCE_RECOVERY_VERSION = "ragi-joint-evidence-recovery.v2"


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RetrievalProfileKind(StrEnum):
    bm25_floor = "bm25_floor"
    bm25_source_quota = "bm25_source_quota"
    joint_evidence = "joint_evidence"
    decomposed_joint_evidence = "decomposed_joint_evidence"
    dense_hash_control = "dense_hash_control"
    hybrid_hash_control = "hybrid_hash_control"
    learned_dense = "learned_dense"
    learned_hybrid = "learned_hybrid"


class EvidenceContribution(StrEnum):
    direct = "direct"
    partial = "partial"
    contradicts = "contradicts"
    relevant_only = "relevant_only"
    none = "none"


class EvidenceSetResolution(StrEnum):
    jointly_sufficient = "jointly_sufficient"
    partial = "partial"
    contradictory = "contradictory"
    unresolved = "unresolved"


class QuerySubqueryProposal(_FrozenModel):
    subquery_id: str = Field(min_length=1, max_length=300)
    query: str = Field(min_length=1, max_length=8_000)
    missing_information: str = Field(min_length=1, max_length=4_000)
    query_anchors: tuple[str, ...] = Field(min_length=1, max_length=20)
    requirement_ids: tuple[str, ...] = Field(min_length=1, max_length=100)
    obligation_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=8)


class QueryDecompositionProposal(_FrozenModel):
    query_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    requirement_ids: tuple[str, ...] = Field(min_length=1, max_length=500)
    subqueries: tuple[QuerySubqueryProposal, ...] = Field(default_factory=tuple, max_length=8)
    proposer_version: str = Field(min_length=1, max_length=200)


class RetrievalQueryLane(_FrozenModel):
    lane_id: str = Field(min_length=1, max_length=300)
    query: str = Field(min_length=1, max_length=8_000)
    original_query: bool
    preserve_candidate_lead: bool = Field(default=False, exclude_if=lambda value: not value)
    requirement_ids: tuple[str, ...] = Field(min_length=1, max_length=500)
    obligation_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=8)
    missing_information: str | None = Field(default=None, max_length=4_000)
    query_anchors: tuple[str, ...] = Field(default_factory=tuple, max_length=20)


class RetrievalQueryPlan(_FrozenModel):
    plan_id: str = Field(min_length=1, max_length=300)
    query_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    lanes: tuple[RetrievalQueryLane, ...] = Field(min_length=1, max_length=9)
    requirement_ids: tuple[str, ...] = Field(min_length=1, max_length=500)
    obligation_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=8)
    unscheduled_obligation_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=8)
    planner_version: str = Field(min_length=1, max_length=200)

    @model_validator(mode="after")
    def _has_one_original_lane(self) -> RetrievalQueryPlan:
        if sum(lane.original_query for lane in self.lanes) != 1:
            raise ValueError("retrieval query plan requires exactly one original-query lane")
        if self.lanes[0].original_query is not True:
            raise ValueError("the original query must remain the first retrieval lane")
        lane_ids = [lane.lane_id for lane in self.lanes]
        if len(lane_ids) != len(set(lane_ids)):
            raise ValueError("retrieval query plan contains duplicate lane identities")
        if set(self.unscheduled_obligation_ids) - set(self.obligation_ids):
            raise ValueError("query plan lists an unknown unscheduled obligation")
        scheduled = {
            obligation_id for lane in self.lanes for obligation_id in lane.obligation_ids
        }
        if scheduled & set(self.unscheduled_obligation_ids):
            raise ValueError("an obligation cannot be scheduled and unscheduled")
        if scheduled | set(self.unscheduled_obligation_ids) != set(self.obligation_ids):
            raise ValueError("query plan must account for every retrieval obligation")
        return self


class RetrievalPoolCandidate(_FrozenModel):
    candidate_id: str = Field(min_length=1, max_length=300)
    leaf_id: str = Field(min_length=1, max_length=500)
    document_id: str = Field(min_length=1, max_length=500)
    canonical_source_id: str = Field(min_length=1, max_length=500)
    content_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    lexical_rank: int = Field(ge=1)
    lane_ranks: Mapping[str, int] = Field(default_factory=dict, max_length=20)

    @model_validator(mode="after")
    def _lane_ranks_are_positive(self) -> RetrievalPoolCandidate:
        if any(not lane.strip() or rank < 1 for lane, rank in self.lane_ranks.items()):
            raise ValueError("candidate lane ranks require names and positive ranks")
        return self


class CandidateRequirementAssessment(_FrozenModel):
    candidate_id: str = Field(min_length=1, max_length=300)
    requirement_id: str = Field(min_length=1, max_length=300)
    contribution: EvidenceContribution


class JointEvidenceSetProposal(_FrozenModel):
    set_id: str = Field(min_length=1, max_length=300)
    candidate_ids: tuple[str, ...] = Field(min_length=1, max_length=8)
    requirement_ids: tuple[str, ...] = Field(min_length=1, max_length=100)
    resolution: EvidenceSetResolution

    @model_validator(mode="after")
    def _members_are_unique(self) -> JointEvidenceSetProposal:
        if len(self.candidate_ids) != len(set(self.candidate_ids)):
            raise ValueError("joint evidence set repeats a candidate")
        if len(self.requirement_ids) != len(set(self.requirement_ids)):
            raise ValueError("joint evidence set repeats a requirement")
        return self


class EvidenceRecoveryProposal(_FrozenModel):
    query_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    query_plan_id: str = Field(min_length=1, max_length=300)
    candidate_pool_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    assessments: tuple[CandidateRequirementAssessment, ...] = Field(
        default_factory=tuple, max_length=10_000
    )
    evidence_sets: tuple[JointEvidenceSetProposal, ...] = Field(
        default_factory=tuple, max_length=1_000
    )
    proposer_version: str = Field(min_length=1, max_length=200)


class EvidenceRecoverySelection(_FrozenModel):
    selection_id: str = Field(min_length=1, max_length=300)
    profile: RetrievalProfileKind
    proposer_version: str = Field(default="unspecified", min_length=1, max_length=200)
    candidate_pool_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    final_candidate_ids: tuple[str, ...]
    protected_candidate_ids: tuple[str, ...]
    direct_candidate_ids: tuple[str, ...] = ()
    selected_set_ids: tuple[str, ...]
    covered_requirement_ids: tuple[str, ...]
    unresolved_requirement_ids: tuple[str, ...]
    final_evidence_depth: int = Field(ge=1, le=1_000)

    @model_validator(mode="after")
    def _selection_is_closed(self) -> EvidenceRecoverySelection:
        if len(self.final_candidate_ids) > self.final_evidence_depth:
            raise ValueError("evidence recovery exceeds its final evidence depth")
        if len(self.final_candidate_ids) != len(set(self.final_candidate_ids)):
            raise ValueError("evidence recovery repeats a candidate")
        if not set(self.protected_candidate_ids) <= set(self.final_candidate_ids):
            raise ValueError("evidence recovery displaced a protected lexical candidate")
        if not set(self.direct_candidate_ids) <= set(self.final_candidate_ids):
            raise ValueError("direct evidence candidate lies outside the final selection")
        if set(self.covered_requirement_ids) & set(self.unresolved_requirement_ids):
            raise ValueError("a requirement cannot be both covered and unresolved")
        return self


def compile_query_decomposition(
    *, query: str, proposal: QueryDecompositionProposal
) -> RetrievalQueryPlan:
    """Bind semantic subqueries to exact query anchors and retain the original query."""

    query_digest = text_digest(query)
    if proposal.query_digest != query_digest:
        raise ValueError("query decomposition is bound to another query")
    requirement_ids = tuple(dict.fromkeys(proposal.requirement_ids))
    if requirement_ids != proposal.requirement_ids:
        raise ValueError("query decomposition repeats requirement identities")
    folded = query.casefold()
    lanes = [
        RetrievalQueryLane(
            lane_id="retrieval-lane:original",
            query=query,
            original_query=True,
            requirement_ids=requirement_ids,
        )
    ]
    for subquery in proposal.subqueries:
        if not set(subquery.requirement_ids) <= set(requirement_ids):
            raise ValueError("subquery references an unknown requirement")
        if any(anchor.casefold() not in folded for anchor in subquery.query_anchors):
            raise ValueError("subquery anchor is not an exact original-query span")
        lanes.append(
            RetrievalQueryLane(
                lane_id=subquery.subquery_id,
                query=subquery.query,
                original_query=False,
                requirement_ids=subquery.requirement_ids,
                obligation_ids=subquery.obligation_ids,
                missing_information=subquery.missing_information,
                query_anchors=subquery.query_anchors,
            )
        )
    identity = canonical_digest(
        {
            "version": EVIDENCE_RECOVERY_VERSION,
            "query_digest": query_digest,
            "proposer_version": proposal.proposer_version,
            "lanes": [lane.model_dump(mode="json") for lane in lanes],
        }
    ).removeprefix("sha256:")[:32]
    return RetrievalQueryPlan(
        plan_id=f"retrieval-query-plan:{identity}",
        query_digest=query_digest,
        lanes=tuple(lanes),
        requirement_ids=requirement_ids,
        obligation_ids=tuple(
            dict.fromkeys(
                obligation_id
                for subquery in proposal.subqueries
                for obligation_id in subquery.obligation_ids
            )
        ),
        planner_version=EVIDENCE_RECOVERY_VERSION,
    )


def canonical_candidate_pool(
    candidates: Sequence[RetrievalPoolCandidate],
) -> tuple[RetrievalPoolCandidate, ...]:
    """Keep the best-ranked occurrence of each authenticated source identity."""

    ordered = sorted(candidates, key=lambda item: (item.lexical_rank, item.candidate_id))
    candidate_ids = [item.candidate_id for item in ordered]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("retrieval pool contains duplicate candidate identities")
    selected: list[RetrievalPoolCandidate] = []
    seen_sources: set[str] = set()
    seen_content: set[str] = set()
    for item in ordered:
        if item.canonical_source_id in seen_sources or item.content_digest in seen_content:
            continue
        selected.append(item)
        seen_sources.add(item.canonical_source_id)
        seen_content.add(item.content_digest)
    return tuple(selected)


def candidate_pool_digest(candidates: Sequence[RetrievalPoolCandidate]) -> str:
    return canonical_digest(
        [item.model_dump(mode="json") for item in canonical_candidate_pool(candidates)]
    )


def fuse_retrieval_query_lanes(
    *,
    query_plan: RetrievalQueryPlan,
    lane_candidates: Mapping[str, Sequence[RetrievalPoolCandidate]],
    pool_depth: int,
    protected_lexical_count: int,
) -> tuple[RetrievalPoolCandidate, ...]:
    """Fuse validated query lanes while retaining a fixed original-query floor."""

    if pool_depth < 1:
        raise ValueError("retrieval lane pool depth must be positive")
    if not 0 <= protected_lexical_count <= pool_depth:
        raise ValueError("protected lexical count must fit the retrieval lane pool")
    expected_lane_ids = tuple(lane.lane_id for lane in query_plan.lanes)
    if set(lane_candidates) != set(expected_lane_ids):
        raise ValueError("retrieval lane results do not cover the validated query plan")

    canonical_lanes = {
        lane_id: canonical_candidate_pool(candidates)
        for lane_id, candidates in lane_candidates.items()
    }
    original_lane_id = query_plan.lanes[0].lane_id
    candidate_by_id: dict[str, RetrievalPoolCandidate] = {}
    ranks_by_candidate_id: dict[str, dict[str, int]] = {}
    representative_by_source: dict[str, str] = {}
    representative_by_content: dict[str, str] = {}
    lane_representative_ids: dict[str, list[str]] = {}
    for lane_id in expected_lane_ids:
        lane_representative_ids[lane_id] = []
        for rank, candidate in enumerate(canonical_lanes[lane_id], start=1):
            source_representative = representative_by_source.get(
                candidate.canonical_source_id
            )
            content_representative = representative_by_content.get(
                candidate.content_digest
            )
            if (
                source_representative is not None
                and content_representative is not None
                and source_representative != content_representative
            ):
                raise ValueError("retrieval aliases create an ambiguous source/content identity")
            representative_id = (
                source_representative
                or content_representative
                or candidate.candidate_id
            )
            if representative_id in candidate_by_id:
                previous = candidate_by_id[representative_id]
                if (
                    candidate.candidate_id == representative_id
                    and (previous.leaf_id, previous.document_id)
                    != (candidate.leaf_id, candidate.document_id)
                ):
                    raise ValueError("retrieval lanes disagree about a candidate identity")
            else:
                candidate_by_id[representative_id] = candidate.model_copy(
                    update={"candidate_id": representative_id}
                )
            representative_by_source[candidate.canonical_source_id] = representative_id
            representative_by_content[candidate.content_digest] = representative_id
            if representative_id not in lane_representative_ids[lane_id]:
                lane_representative_ids[lane_id].append(representative_id)
            lane_rank = candidate.lane_ranks.get(lane_id, rank)
            if lane_rank < 1:
                raise ValueError("retrieval lane rank must be positive")
            prior_rank = ranks_by_candidate_id.setdefault(representative_id, {}).get(
                lane_id
            )
            ranks_by_candidate_id[representative_id][lane_id] = (
                lane_rank if prior_rank is None else min(prior_rank, lane_rank)
            )

    protected_ids = tuple(
        lane_representative_ids[original_lane_id][:protected_lexical_count]
    )

    def reciprocal_rank_score(candidate_id: str) -> float:
        return sum(
            1.0 / (60 + rank)
            for rank in ranks_by_candidate_id[candidate_id].values()
        )

    remaining_ids = sorted(
        set(candidate_by_id) - set(protected_ids),
        key=lambda candidate_id: (
            -reciprocal_rank_score(candidate_id),
            min(ranks_by_candidate_id[candidate_id].values()),
            candidate_id,
        ),
    )
    selected_ids = tuple((*protected_ids, *remaining_ids)[:pool_depth])
    return tuple(
        candidate_by_id[candidate_id].model_copy(
            update={
                "lexical_rank": rank,
                "lane_ranks": ranks_by_candidate_id[candidate_id],
            }
        )
        for rank, candidate_id in enumerate(selected_ids, start=1)
    )


def select_joint_evidence_set(
    *,
    query_plan: RetrievalQueryPlan,
    candidates: Sequence[RetrievalPoolCandidate],
    proposal: EvidenceRecoveryProposal,
    final_evidence_depth: int,
    protected_lexical_count: int,
    profile: RetrievalProfileKind = RetrievalProfileKind.joint_evidence,
) -> EvidenceRecoverySelection:
    """Select complete premise groups without admitting or inventing new candidates."""

    pool = canonical_candidate_pool(candidates)
    if not pool:
        raise ValueError("joint evidence recovery requires a candidate pool")
    if not 1 <= final_evidence_depth <= len(pool):
        raise ValueError("final evidence depth must fit the canonical candidate pool")
    if not 0 <= protected_lexical_count <= final_evidence_depth:
        raise ValueError("protected lexical count must fit the final evidence depth")
    digest = candidate_pool_digest(pool)
    if proposal.query_digest != query_plan.query_digest:
        raise ValueError("evidence proposal is bound to another query")
    if proposal.query_plan_id != query_plan.plan_id:
        raise ValueError("evidence proposal is bound to another query plan")
    if proposal.candidate_pool_digest != digest:
        raise ValueError("evidence proposal is bound to another candidate pool")

    by_id = {item.candidate_id: item for item in pool}
    requirements = set(query_plan.requirement_ids)
    observed_assessments: set[tuple[str, str]] = set()
    contribution: dict[tuple[str, str], EvidenceContribution] = {}
    for item in proposal.assessments:
        key = (item.candidate_id, item.requirement_id)
        if key in observed_assessments:
            raise ValueError("evidence proposal repeats a candidate-requirement assessment")
        observed_assessments.add(key)
        if item.candidate_id not in by_id or item.requirement_id not in requirements:
            raise ValueError("evidence assessment escapes the candidate or requirement scope")
        contribution[key] = item.contribution

    lexical_rank = {item.candidate_id: item.lexical_rank for item in pool}
    valid_sets: list[JointEvidenceSetProposal] = []
    seen_set_ids: set[str] = set()
    for evidence_set in proposal.evidence_sets:
        if evidence_set.set_id in seen_set_ids:
            raise ValueError("evidence proposal repeats an evidence-set identity")
        seen_set_ids.add(evidence_set.set_id)
        if not set(evidence_set.candidate_ids) <= set(by_id):
            raise ValueError("evidence set introduces a candidate outside the pool")
        if not set(evidence_set.requirement_ids) <= requirements:
            raise ValueError("evidence set introduces an unknown requirement")
        source_ids = {
            by_id[candidate_id].canonical_source_id
            for candidate_id in evidence_set.candidate_ids
        }
        if len(source_ids) != len(evidence_set.candidate_ids):
            raise ValueError("joint evidence set repeats a canonical source")
        if evidence_set.resolution == EvidenceSetResolution.jointly_sufficient:
            if len(evidence_set.candidate_ids) < 2:
                raise ValueError("jointly sufficient evidence requires multiple candidates")
            for requirement_id in evidence_set.requirement_ids:
                member_contributions = [
                    contribution.get((candidate_id, requirement_id), EvidenceContribution.none)
                    for candidate_id in evidence_set.candidate_ids
                ]
                if any(
                    value in {EvidenceContribution.direct, EvidenceContribution.contradicts}
                    for value in member_contributions
                ):
                    raise ValueError(
                        "joint evidence cannot contain direct or contradictory support"
                    )
                if sum(
                    value == EvidenceContribution.partial
                    for value in member_contributions
                ) < 2:
                    raise ValueError(
                        "jointly sufficient evidence requires complementary partial premises"
                    )
            valid_sets.append(evidence_set)

    protected = [item.candidate_id for item in pool[:protected_lexical_count]]
    selected = list(protected)
    selected_set = set(selected)
    direct_requirements = {
        candidate_id: {
            requirement_id
            for requirement_id in requirements
            if contribution.get((candidate_id, requirement_id))
            == EvidenceContribution.direct
        }
        for candidate_id in by_id
    }
    covered: set[str] = {
        requirement_id
        for candidate_id in protected
        for requirement_id in direct_requirements[candidate_id]
    }
    selected_direct = [
        candidate_id for candidate_id in protected if direct_requirements[candidate_id]
    ]
    selected_sets: list[str] = []
    remaining_sets = list(valid_sets)
    remaining_direct = [
        candidate_id
        for candidate_id in by_id
        if direct_requirements[candidate_id] and candidate_id not in selected_set
    ]
    while remaining_sets or remaining_direct:
        options: list[tuple[str, str, tuple[str, ...], set[str]]] = []
        options.extend(
            (
                "set",
                item.set_id,
                item.candidate_ids,
                set(item.requirement_ids),
            )
            for item in remaining_sets
        )
        options.extend(
            (
                "direct",
                candidate_id,
                (candidate_id,),
                direct_requirements[candidate_id],
            )
            for candidate_id in remaining_direct
        )
        feasible = [
            option
            for option in options
            if len(selected_set | set(option[2])) <= final_evidence_depth
            and bool(option[3] - covered)
        ]
        if not feasible:
            break

        def objective(
            option: tuple[str, str, tuple[str, ...], set[str]],
        ) -> tuple[int, int, int, int, str]:
            option_kind, option_id, candidate_ids, option_requirements = option
            new_requirements = len(option_requirements - covered)
            new_candidates = len(set(candidate_ids) - selected_set)
            best_rank = min(lexical_rank[value] for value in candidate_ids)
            direct_preference = int(option_kind == "direct")
            return (
                new_requirements,
                -new_candidates,
                direct_preference,
                -best_rank,
                option_id,
            )

        chosen = max(feasible, key=objective)
        chosen_kind, chosen_id, chosen_candidates, chosen_requirements = chosen
        if chosen_kind == "set":
            selected_sets.append(chosen_id)
            remaining_sets = [item for item in remaining_sets if item.set_id != chosen_id]
        else:
            selected_direct.append(chosen_id)
            remaining_direct.remove(chosen_id)
        covered.update(chosen_requirements)
        for candidate_id in sorted(chosen_candidates, key=lexical_rank.__getitem__):
            if candidate_id not in selected_set:
                selected.append(candidate_id)
                selected_set.add(candidate_id)

    for pool_candidate in pool:
        if len(selected) == final_evidence_depth:
            break
        if pool_candidate.candidate_id not in selected_set:
            selected.append(pool_candidate.candidate_id)
            selected_set.add(pool_candidate.candidate_id)

    unresolved = tuple(sorted(requirements - covered))
    selection_material = {
        "version": EVIDENCE_RECOVERY_VERSION,
        "proposer_version": proposal.proposer_version,
        "query_plan": query_plan.plan_id,
        "pool": digest,
        "final": selected,
        "direct": selected_direct,
        "sets": selected_sets,
        "covered": sorted(covered),
    }
    identity = canonical_digest(selection_material).removeprefix("sha256:")[:32]
    return EvidenceRecoverySelection(
        selection_id=f"evidence-recovery:{identity}",
        profile=profile,
        proposer_version=proposal.proposer_version,
        candidate_pool_digest=digest,
        final_candidate_ids=tuple(selected),
        protected_candidate_ids=tuple(protected),
        direct_candidate_ids=tuple(dict.fromkeys(selected_direct)),
        selected_set_ids=tuple(selected_sets),
        covered_requirement_ids=tuple(sorted(covered)),
        unresolved_requirement_ids=unresolved,
        final_evidence_depth=final_evidence_depth,
    )


__all__ = [
    "EVIDENCE_RECOVERY_VERSION",
    "CandidateRequirementAssessment",
    "EvidenceContribution",
    "EvidenceRecoveryProposal",
    "EvidenceRecoverySelection",
    "EvidenceSetResolution",
    "JointEvidenceSetProposal",
    "QueryDecompositionProposal",
    "QuerySubqueryProposal",
    "RetrievalPoolCandidate",
    "RetrievalProfileKind",
    "RetrievalQueryLane",
    "RetrievalQueryPlan",
    "candidate_pool_digest",
    "canonical_candidate_pool",
    "compile_query_decomposition",
    "fuse_retrieval_query_lanes",
    "select_joint_evidence_set",
]
