"""Reversible corpus graph, reasoning lane, and composite-claim validation."""

from __future__ import annotations

import re
from collections import deque
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.contracts import (
    ClaimGraphEdgeType,
    ClaimSupportStatus,
    RetrievalLane,
    VerifiedClaimGraph,
    canonical_digest,
    text_digest,
)
from super_rag.retrieval.representations import LaneHit


class CorpusNodeType(StrEnum):
    document = "document"
    section = "section"
    source_leaf = "source_leaf"
    entity = "entity"
    variable = "variable"
    routing_proposition = "routing_proposition"
    representation = "representation"
    document_anchor = "document_anchor"


class CorpusEdgeType(StrEnum):
    containment = "containment"
    adjacency = "adjacency"
    citation = "citation"
    cross_reference = "cross_reference"
    entity_mention = "entity_mention"
    source_family = "source_family"
    supersession = "supersession"
    inferred_relatedness = "inferred_relatedness"


class CorpusGraphNode(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    node_id: str = Field(min_length=1, max_length=300)
    generation_id: str = Field(min_length=1, max_length=200)
    node_type: CorpusNodeType
    label: str = Field(min_length=1, max_length=20_000)
    source_leaf_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=100_000)
    evidential: bool = False

    @model_validator(mode="after")
    def _evidence_nodes_are_source_bound(self) -> CorpusGraphNode:
        if self.evidential and not self.source_leaf_ids:
            raise ValueError("evidential graph nodes require exact source leaves")
        if self.node_type == CorpusNodeType.routing_proposition and self.evidential:
            raise ValueError("derived routing propositions cannot become evidence")
        return self


class CorpusGraphEdge(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    edge_id: str = Field(min_length=1, max_length=300)
    generation_id: str = Field(min_length=1, max_length=200)
    edge_type: CorpusEdgeType
    source_node_id: str = Field(min_length=1, max_length=300)
    target_node_id: str = Field(min_length=1, max_length=300)
    generator: str = Field(min_length=1, max_length=300)
    confidence: float = Field(ge=0, le=1)
    evidence_leaf_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=500)
    reversible: bool

    @model_validator(mode="after")
    def _edge_has_reversible_lineage(self) -> CorpusGraphEdge:
        if self.source_node_id == self.target_node_id:
            raise ValueError("corpus graph edges cannot be self-referential")
        if self.edge_type == CorpusEdgeType.inferred_relatedness and not self.evidence_leaf_ids:
            raise ValueError("inferred relatedness requires evidence-leaf lineage")
        if not self.reversible:
            raise ValueError("non-reversible edges cannot enter the retrieval graph")
        return self


class CorpusRetrievalGraph(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    generation_id: str = Field(min_length=1, max_length=200)
    nodes: tuple[CorpusGraphNode, ...]
    edges: tuple[CorpusGraphEdge, ...]
    available_source_leaf_ids: tuple[str, ...]

    @model_validator(mode="after")
    def _graph_is_closed(self) -> CorpusRetrievalGraph:
        node_ids = [node.node_id for node in self.nodes]
        edge_ids = [edge.edge_id for edge in self.edges]
        if len(node_ids) != len(set(node_ids)) or len(edge_ids) != len(set(edge_ids)):
            raise ValueError("corpus graph contains duplicate node or edge IDs")
        known_nodes = set(node_ids)
        available = set(self.available_source_leaf_ids)
        for node in self.nodes:
            if node.generation_id != self.generation_id:
                raise ValueError("corpus graph node belongs to another generation")
            if not set(node.source_leaf_ids).issubset(available):
                raise ValueError("corpus graph node references unknown source leaves")
        for edge in self.edges:
            if edge.generation_id != self.generation_id:
                raise ValueError("corpus graph edge belongs to another generation")
            if edge.source_node_id not in known_nodes or edge.target_node_id not in known_nodes:
                raise ValueError("corpus graph edge references an unknown node")
            if not set(edge.evidence_leaf_ids).issubset(available):
                raise ValueError("corpus graph edge references unknown source leaves")
        return self


class EntityResolutionStatus(StrEnum):
    resolved = "resolved"
    ambiguous = "ambiguous"
    rejected = "rejected"


class EntityResolution(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    mention: str = Field(min_length=1, max_length=2_000)
    status: EntityResolutionStatus
    candidate_entity_ids: tuple[str, ...]
    selected_entity_id: str | None = None
    negative_entity_pairs: tuple[tuple[str, str], ...] = ()
    reasons: tuple[str, ...] = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def _resolution_is_explicit(self) -> EntityResolution:
        if self.status == EntityResolutionStatus.resolved:
            if self.selected_entity_id is None:
                raise ValueError("resolved entities require one selected identity")
            if self.selected_entity_id not in self.candidate_entity_ids:
                raise ValueError("selected entity must be one of the candidates")
        elif self.selected_entity_id is not None:
            raise ValueError("ambiguous or rejected entities cannot select an identity")
        for left, right in self.negative_entity_pairs:
            if left == right:
                raise ValueError("negative entity pairs must name distinct entities")
        return self


class GraphExpansionResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    seed_node_ids: tuple[str, ...]
    visited_node_ids: tuple[str, ...]
    traversed_edge_ids: tuple[str, ...]
    source_leaf_ids: tuple[str, ...]


class CompositeValidation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    claim_id: str = Field(min_length=1, max_length=300)
    accepted: bool
    premise_claim_ids: tuple[str, ...]
    independent_source_family_ids: tuple[str, ...]
    reasons: tuple[str, ...]


class VerifiedFinding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    finding_id: str = Field(min_length=1, max_length=300)
    claim_ids: tuple[str, ...] = Field(min_length=1, max_length=100)
    evidence_ids: tuple[str, ...] = Field(min_length=1, max_length=500)
    statement: str = Field(min_length=1, max_length=20_000)
    graph_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


def expand_corpus_graph(
    graph: CorpusRetrievalGraph,
    *,
    seed_node_ids: tuple[str, ...],
    permitted_edge_types: frozenset[CorpusEdgeType],
    max_depth: int = 2,
) -> GraphExpansionResult:
    if max_depth < 0 or max_depth > 8:
        raise ValueError("graph expansion depth must be between zero and eight")
    nodes = {node.node_id: node for node in graph.nodes}
    missing = sorted(set(seed_node_ids) - set(nodes))
    if missing:
        raise ValueError(f"graph seeds are unknown: {missing}")
    adjacency: dict[str, list[CorpusGraphEdge]] = {}
    for edge in graph.edges:
        if edge.edge_type in permitted_edge_types:
            adjacency.setdefault(edge.source_node_id, []).append(edge)
            adjacency.setdefault(edge.target_node_id, []).append(edge)
    queue = deque((seed, 0) for seed in seed_node_ids)
    visited = set(seed_node_ids)
    traversed: set[str] = set()
    while queue:
        node_id, depth = queue.popleft()
        if depth >= max_depth:
            continue
        for edge in sorted(adjacency.get(node_id, []), key=lambda item: item.edge_id):
            other = edge.target_node_id if edge.source_node_id == node_id else edge.source_node_id
            traversed.add(edge.edge_id)
            if other not in visited:
                visited.add(other)
                queue.append((other, depth + 1))
    leaf_ids = sorted(
        {leaf_id for node_id in visited for leaf_id in nodes[node_id].source_leaf_ids}
    )
    return GraphExpansionResult(
        seed_node_ids=seed_node_ids,
        visited_node_ids=tuple(sorted(visited)),
        traversed_edge_ids=tuple(sorted(traversed)),
        source_leaf_ids=tuple(leaf_ids),
    )


def reasoning_lane_hits(
    *,
    query: str,
    graph: CorpusRetrievalGraph,
    permitted_question_class: bool,
    access_scope: tuple[str, ...],
    depth: int = 10,
) -> tuple[LaneHit, ...]:
    if not permitted_question_class:
        return ()
    query_terms = set(_terms(query))
    scored: list[tuple[int, CorpusGraphNode]] = []
    for node in graph.nodes:
        if not node.source_leaf_ids:
            continue
        overlap = len(query_terms & set(_terms(node.label)))
        if overlap:
            scored.append((overlap, node))
    ranked = sorted(scored, key=lambda item: (-item[0], item[1].node_id))[:depth]
    return tuple(
        LaneHit(
            hit_id=(
                "reasoning-hit:"
                + canonical_digest(
                    {
                        "query_digest": text_digest(query.casefold().strip()),
                        "node_id": node.node_id,
                        "rank": rank,
                    }
                ).removeprefix("sha256:")[:24]
            ),
            generation_id=graph.generation_id,
            lane=RetrievalLane.reasoning,
            representation_id=f"graph-node:{node.node_id}",
            source_leaf_ids=node.source_leaf_ids,
            rank=rank,
            raw_score=float(score),
            source_access_scope=access_scope,
        )
        for rank, (score, node) in enumerate(ranked, start=1)
    )


def validate_composite_claim(
    *,
    claim_id: str,
    graph: VerifiedClaimGraph,
    source_family_by_evidence_id: dict[str, str],
    minimum_independent_families: int = 1,
) -> CompositeValidation:
    claims = {claim.claim_id: claim for claim in graph.claims}
    decisions = {decision.claim_id: decision for decision in graph.support_decisions}
    claim = claims.get(claim_id)
    if claim is None:
        raise ValueError("composite validation references an unknown claim")
    reasons: list[str] = []
    accepted_ids = {
        decision_id
        for decision_id, decision in decisions.items()
        if decision.status == ClaimSupportStatus.accepted
    }
    missing_premises = sorted(set(claim.premise_claim_ids) - accepted_ids)
    if missing_premises:
        reasons.append(f"premises_not_accepted:{missing_premises}")
    contradiction_pairs = {
        frozenset((edge.source_claim_id, edge.target_claim_id))
        for edge in graph.edges
        if edge.edge_type == ClaimGraphEdgeType.contradiction
    }
    for premise_id in claim.premise_claim_ids:
        for other_id in claim.premise_claim_ids:
            if frozenset((premise_id, other_id)) in contradiction_pairs:
                reasons.append(f"contradictory_premises:{premise_id}:{other_id}")
    qualifier_conflicts = _qualifier_conflicts(
        [claims[premise_id] for premise_id in claim.premise_claim_ids if premise_id in claims]
    )
    reasons.extend(qualifier_conflicts)
    evidence_ids = {
        evidence_id
        for premise_id in claim.premise_claim_ids
        for evidence_id in claims[premise_id].source_evidence_ids
        if premise_id in claims
    }
    families = {
        source_family_by_evidence_id[evidence_id]
        for evidence_id in evidence_ids
        if evidence_id in source_family_by_evidence_id
    }
    unknown_families = sorted(evidence_ids - set(source_family_by_evidence_id))
    if unknown_families:
        reasons.append(f"unknown_source_families:{unknown_families}")
    if len(families) < minimum_independent_families:
        reasons.append("insufficient_independent_source_families")
    return CompositeValidation(
        claim_id=claim_id,
        accepted=not reasons,
        premise_claim_ids=tuple(claim.premise_claim_ids),
        independent_source_family_ids=tuple(sorted(families)),
        reasons=tuple(reasons),
    )


def verified_finding(
    *,
    finding_id: str,
    claim_ids: tuple[str, ...],
    graph: VerifiedClaimGraph,
) -> VerifiedFinding:
    accepted = set(graph.verified_claim_ids)
    if not set(claim_ids).issubset(accepted):
        raise ValueError("dependent searches require accepted claim IDs")
    claims = {claim.claim_id: claim for claim in graph.claims}
    evidence_ids = tuple(
        sorted(
            {
                evidence_id
                for claim_id in claim_ids
                for evidence_id in claims[claim_id].source_evidence_ids
            }
        )
    )
    statement = " ".join(claims[claim_id].text for claim_id in claim_ids)
    return VerifiedFinding(
        finding_id=finding_id,
        claim_ids=claim_ids,
        evidence_ids=evidence_ids,
        statement=statement,
        graph_digest=canonical_digest(graph),
    )


def _qualifier_conflicts(claims: list) -> list[str]:
    fields = (
        "population",
        "intervention_or_exposure",
        "comparator",
        "outcome",
        "time",
        "jurisdiction",
    )
    conflicts: list[str] = []
    for field in fields:
        values = {
            getattr(claim.qualifiers, field).casefold()
            for claim in claims
            if getattr(claim.qualifiers, field) is not None
        }
        if len(values) > 1:
            conflicts.append(f"incompatible_qualifier:{field}:{sorted(values)}")
    return conflicts


def _terms(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[\w'-]+", text.casefold()))


__all__ = [
    "CompositeValidation",
    "CorpusEdgeType",
    "CorpusGraphEdge",
    "CorpusGraphNode",
    "CorpusNodeType",
    "CorpusRetrievalGraph",
    "EntityResolution",
    "EntityResolutionStatus",
    "GraphExpansionResult",
    "VerifiedFinding",
    "expand_corpus_graph",
    "reasoning_lane_hits",
    "validate_composite_claim",
    "verified_finding",
]
