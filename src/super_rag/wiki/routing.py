"""Deterministic scoped seed selection and raw-source graph traversal."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime
from typing import Protocol, cast

from super_rag.retrieval.contracts import GenerationRef
from super_rag.wiki.admission import normalize_query
from super_rag.wiki.retrieval import CurrentSourceState
from super_rag.wiki.routing_contracts import (
    QUESTION_ROUTING_POLICY_VERSION,
    EvidenceLaneProfile,
    QuestionRoutingEdge,
    QuestionRoutingNode,
    QuestionRoutingSnapshot,
    QuestionSeedCandidate,
    QuestionSeedChannel,
    QuestionSeedShadowDiagnostics,
    QuestionTraversalResult,
    RankedQuestionTraversalResult,
    RoutingSafetyScope,
    routing_scope_compatibility_reasons,
)

SEMANTIC_SEED_RELEVANCE_FLOOR = 0.55


class QuestionSeedCandidateProvider(Protocol):
    """Return content-safe candidates from one replaceable discovery channel."""

    channel: QuestionSeedChannel

    def candidates(
        self,
        *,
        snapshot: QuestionRoutingSnapshot,
        query: str,
        semantic_scores: Mapping[str, float],
    ) -> tuple[QuestionSeedCandidate, ...]: ...


class ExactQuestionSeedCandidateProvider:
    channel = QuestionSeedChannel.exact

    def candidates(
        self,
        *,
        snapshot: QuestionRoutingSnapshot,
        query: str,
        semantic_scores: Mapping[str, float],
    ) -> tuple[QuestionSeedCandidate, ...]:
        del semantic_scores
        normalized = normalize_query(query)
        nodes = sorted(
            (node for node in snapshot.nodes if node.normalized_query == normalized),
            key=lambda node: node.question_id,
        )
        return tuple(
            _single_channel_candidate(node, self.channel, 1.0, rank)
            for rank, node in enumerate(nodes, start=1)
        )


class LexicalQuestionSeedCandidateProvider:
    channel = QuestionSeedChannel.lexical

    def candidates(
        self,
        *,
        snapshot: QuestionRoutingSnapshot,
        query: str,
        semantic_scores: Mapping[str, float],
    ) -> tuple[QuestionSeedCandidate, ...]:
        del semantic_scores
        query_terms = _terms(normalize_query(query))
        scored: list[tuple[float, QuestionRoutingNode]] = []
        for node in snapshot.nodes:
            node_terms = _terms(node.normalized_query)
            union = query_terms | node_terms
            score = len(query_terms & node_terms) / len(union) if union else 1.0
            if score > 0:
                scored.append((score, node))
        scored.sort(key=lambda item: (-item[0], item[1].question_id))
        return tuple(
            _single_channel_candidate(node, self.channel, score, rank)
            for rank, (score, node) in enumerate(scored, start=1)
        )


class SemanticQuestionSeedCandidateProvider:
    channel = QuestionSeedChannel.semantic

    def __init__(self, *, relevance_floor: float = SEMANTIC_SEED_RELEVANCE_FLOOR) -> None:
        if relevance_floor < 0.0 or relevance_floor > 1.0:
            raise ValueError("semantic seed relevance floor must be bounded")
        self.relevance_floor = relevance_floor

    def candidates(
        self,
        *,
        snapshot: QuestionRoutingSnapshot,
        query: str,
        semantic_scores: Mapping[str, float],
    ) -> tuple[QuestionSeedCandidate, ...]:
        del query
        scored = sorted(
            (
                (float(semantic_scores[node.active_revision_id]), node)
                for node in snapshot.nodes
                if node.active_revision_id in semantic_scores
                and float(semantic_scores[node.active_revision_id]) >= self.relevance_floor
            ),
            key=lambda item: (-item[0], item[1].question_id),
        )
        return tuple(
            _single_channel_candidate(node, self.channel, score, rank)
            for rank, (score, node) in enumerate(scored, start=1)
        )


def select_question_seed_candidates(
    *,
    snapshot: QuestionRoutingSnapshot,
    query: str,
    current_scope: RoutingSafetyScope,
    now: str,
    limit: int,
    semantic_scores: Mapping[str, float],
    semantic_fallback: str | None = None,
    live_seeds: tuple[QuestionRoutingNode, ...] = (),
    providers: tuple[QuestionSeedCandidateProvider, ...] | None = None,
) -> tuple[tuple[QuestionRoutingNode, ...], QuestionSeedShadowDiagnostics]:
    """Build a bounded compatible union while leaving activation to the caller."""

    selected_providers = (
        providers
        if providers is not None
        else (
            ExactQuestionSeedCandidateProvider(),
            LexicalQuestionSeedCandidateProvider(),
            SemanticQuestionSeedCandidateProvider(),
        )
    )
    nodes_by_id = {node.question_id: node for node in snapshot.nodes}
    merged: dict[str, dict[str, object]] = {}
    exclusions: dict[str, int] = {}
    if snapshot.policy_version != QUESTION_ROUTING_POLICY_VERSION:
        exclusions["question_graph_policy_unsupported"] = 1
    else:
        for provider in selected_providers:
            for candidate in provider.candidates(
                snapshot=snapshot,
                query=query,
                semantic_scores=semantic_scores,
            ):
                node = nodes_by_id.get(candidate.question_id)
                if node is None or node.active_revision_id != candidate.active_revision_id:
                    exclusions["stale_mapping"] = exclusions.get("stale_mapping", 0) + 1
                    continue
                reasons = routing_scope_compatibility_reasons(
                    node.routing_safety_scope, current_scope
                )
                if reasons:
                    for reason in reasons:
                        key = f"scope:{reason.value}"
                        exclusions[key] = exclusions.get(key, 0) + 1
                    continue
                try:
                    if _parse_time(now) >= _parse_time(node.expires_at):
                        exclusions["expired"] = exclusions.get("expired", 0) + 1
                        continue
                except ValueError:
                    exclusions["timestamp_invalid"] = exclusions.get("timestamp_invalid", 0) + 1
                    continue
                row = merged.setdefault(
                    node.question_id,
                    {
                        "node": node,
                        "scores": {},
                        "ranks": {},
                    },
                )
                scores = row["scores"]
                ranks = row["ranks"]
                assert isinstance(scores, dict) and isinstance(ranks, dict)
                scores.update(candidate.channel_scores)
                ranks.update(candidate.channel_ranks)
        mapped_revision_ids = {node.active_revision_id for node in snapshot.nodes}
        unmapped = sum(1 for revision_id in semantic_scores if revision_id not in mapped_revision_ids)
        if unmapped:
            exclusions["semantic_revision_unmapped"] = unmapped

    combined: list[QuestionSeedCandidate] = []
    for question_id, row in merged.items():
        row_node = cast(QuestionRoutingNode, row["node"])
        scores = cast(dict[QuestionSeedChannel, float], row["scores"])
        ranks = cast(dict[QuestionSeedChannel, int], row["ranks"])
        channels = tuple(sorted(scores, key=lambda channel: channel.value))
        combined.append(
            QuestionSeedCandidate(
                question_id=question_id,
                active_revision_id=row_node.active_revision_id,
                channels=channels,
                channel_scores=scores,
                channel_ranks=ranks,
            )
        )
    combined.sort(key=_candidate_sort_key)
    selected_candidates = tuple(combined[:limit])
    selected_nodes = tuple(nodes_by_id[item.question_id] for item in selected_candidates)
    diagnostics = QuestionSeedShadowDiagnostics(
        graph_generation_id=snapshot.generation_id,
        live_seed_question_ids=tuple(node.question_id for node in live_seeds),
        proposed_seed_question_ids=tuple(node.question_id for node in selected_nodes),
        # Keep the complete compatible candidate pool in content-safe diagnostics.
        # Utility evaluation needs to see candidates immediately beyond the
        # semantic cut-off so it can preserve one unproven route without
        # widening the eventual seed budget.
        candidates=tuple(combined),
        exclusion_counts=exclusions,
        truncated=len(combined) > limit,
        semantic_fallback=semantic_fallback,
    )
    return selected_nodes, diagnostics


def _single_channel_candidate(
    node: QuestionRoutingNode,
    channel: QuestionSeedChannel,
    score: float,
    rank: int,
) -> QuestionSeedCandidate:
    return QuestionSeedCandidate(
        question_id=node.question_id,
        active_revision_id=node.active_revision_id,
        channels=(channel,),
        channel_scores={channel: max(0.0, min(1.0, score))},
        channel_ranks={channel: rank},
    )


def _candidate_sort_key(candidate: QuestionSeedCandidate) -> tuple[int, float, float, str]:
    exact = QuestionSeedChannel.exact in candidate.channels
    semantic = candidate.channel_scores.get(QuestionSeedChannel.semantic, 0.0)
    lexical = candidate.channel_scores.get(QuestionSeedChannel.lexical, 0.0)
    return (-int(exact), -max(semantic, lexical), -lexical, candidate.question_id)


def select_question_seeds(
    *,
    snapshot: QuestionRoutingSnapshot,
    query: str,
    current_scope: RoutingSafetyScope,
    now: str,
    limit: int,
    diagnostics: list[str] | None = None,
) -> tuple[QuestionRoutingNode, ...]:
    """Select compatible question nodes with exact identity first."""

    if snapshot.policy_version != QUESTION_ROUTING_POLICY_VERSION:
        if diagnostics is not None:
            diagnostics.append("question_graph_policy_unsupported")
        return ()
    normalized = normalize_query(query)
    query_terms = _terms(normalized)
    compatible: list[tuple[bool, float, QuestionRoutingNode]] = []
    for node in snapshot.nodes:
        scope_reasons = routing_scope_compatibility_reasons(
            node.routing_safety_scope, current_scope
        )
        if scope_reasons:
            if diagnostics is not None:
                diagnostics.extend(
                    f"question_seed_excluded:{reason.value}" for reason in scope_reasons
                )
            continue
        try:
            expired = _parse_time(now) >= _parse_time(node.expires_at)
        except ValueError:
            if diagnostics is not None:
                diagnostics.append("question_seed_timestamp_invalid")
            continue
        if expired:
            if diagnostics is not None:
                diagnostics.append("question_seed_expired")
            continue
        exact = node.normalized_query == normalized
        node_terms = _terms(node.normalized_query)
        union = query_terms | node_terms
        similarity = len(query_terms & node_terms) / len(union) if union else 1.0
        if exact or similarity > 0:
            compatible.append((exact, similarity, node))
    compatible.sort(key=lambda item: (-int(item[0]), -item[1], item[2].question_id))
    if diagnostics is not None:
        diagnostics[:] = list(dict.fromkeys(diagnostics))
    return tuple(item[2] for item in compatible[:limit])


def traverse_question_graph(
    *,
    snapshot: QuestionRoutingSnapshot,
    seeds: Iterable[QuestionRoutingNode],
    current_source_states: dict[str, CurrentSourceState],
    generation: GenerationRef,
    current_scope: RoutingSafetyScope,
    now: str,
    profile: EvidenceLaneProfile,
    cancellation_requested: Callable[[], bool] | None = None,
    preserve_seed_order: bool = False,
) -> QuestionTraversalResult:
    """Traverse one pinned graph and return only exact current permitted leaves."""

    if snapshot.policy_version != QUESTION_ROUTING_POLICY_VERSION:
        return QuestionTraversalResult(
            graph_generation_id=snapshot.generation_id,
            seed_question_ids=(),
            visited_question_ids=(),
            candidate_source_leaf_ids=(),
            surviving_source_leaf_ids=(),
            source_leaf_ids=(),
            contributing_seed_ids_by_leaf={},
            questions_visited=0,
            edges_inspected=0,
            maximum_depth_reached=0,
            excluded_leaf_count=0,
            diagnostics=("question_graph_policy_unsupported",),
        )
    if (
        generation.generation_id != current_scope.corpus_generation_id
        or generation.manifest_digest != current_scope.corpus_manifest_digest
    ):
        return QuestionTraversalResult(
            graph_generation_id=snapshot.generation_id,
            seed_question_ids=(),
            visited_question_ids=(),
            candidate_source_leaf_ids=(),
            surviving_source_leaf_ids=(),
            source_leaf_ids=(),
            contributing_seed_ids_by_leaf={},
            questions_visited=0,
            edges_inspected=0,
            maximum_depth_reached=0,
            excluded_leaf_count=0,
            diagnostics=("routing_scope_generation_mismatch",),
        )
    nodes = {node.question_id: node for node in snapshot.nodes}
    adjacency: dict[str, list[QuestionRoutingEdge]] = {node_id: [] for node_id in nodes}
    for edge in snapshot.edges:
        adjacency.setdefault(edge.source_question_id, []).append(edge)
    for edges in adjacency.values():
        edges.sort(key=lambda edge: edge.edge_id)

    visited: set[str] = set()
    completed: set[str] = set()
    closure_by_question: dict[str, frozenset[str]] = {}
    accepted_states: dict[str, CurrentSourceState] = {}
    discovery_order: list[str] = []
    candidate_leaf_ids: set[str] = set()
    diagnostics: list[str] = []
    excluded = 0
    edges_inspected = 0
    maximum_depth = 0
    cycle_detected = False
    truncated = False

    def walk(question_id: str, depth: int, active_path: frozenset[str]) -> frozenset[str]:
        nonlocal cycle_detected, edges_inspected, excluded, maximum_depth, truncated
        if cancellation_requested is not None and cancellation_requested():
            truncated = True
            diagnostics.append("graph_traversal_cancelled")
            return frozenset()
        maximum_depth = max(maximum_depth, depth)
        if question_id in active_path:
            cycle_detected = True
            diagnostics.append("cycle_detected")
            return frozenset()
        if question_id in completed:
            return closure_by_question[question_id]
        if depth > profile.max_traversal_depth:
            truncated = True
            diagnostics.append("max_traversal_depth_reached")
            return frozenset()
        if len(visited) >= profile.max_questions_visited:
            truncated = True
            diagnostics.append("max_questions_visited_reached")
            return frozenset()
        node = nodes.get(question_id)
        exclusion = (
            "question_missing"
            if node is None
            else _node_exclusion_diagnostic(
                node,
                current_scope=current_scope,
                now=now,
            )
        )
        if exclusion is not None:
            diagnostics.append(exclusion)
            return frozenset()
        assert node is not None
        visited.add(question_id)
        leaves: set[str] = set()
        next_path = active_path | {question_id}
        for edge in adjacency.get(question_id, ()):
            if edges_inspected >= profile.max_edges_inspected:
                truncated = True
                diagnostics.append("max_edges_inspected_reached")
                break
            edges_inspected += 1
            if cancellation_requested is not None and cancellation_requested():
                truncated = True
                diagnostics.append("graph_traversal_cancelled")
                break
            if not set(edge.access_scope).issubset(current_scope.allowed_access_scope):
                diagnostics.append("edge_scope_excluded")
                continue
            if edge.target_question_id is not None:
                leaves.update(walk(edge.target_question_id, depth + 1, next_path))
                continue
            leaf_ref = edge.source_leaf
            assert leaf_ref is not None
            candidate_leaf_ids.add(leaf_ref.evidence_id)
            if leaf_ref.evidence_id in accepted_states:
                leaves.add(leaf_ref.evidence_id)
                continue
            if len(accepted_states) >= profile.max_graph_leaves:
                truncated = True
                diagnostics.append("max_graph_leaves_reached")
                break
            state = current_source_states.get(leaf_ref.evidence_id)
            if not _source_is_current(
                stored=leaf_ref,
                state=state,
                generation=generation,
                current_scope=current_scope,
            ):
                excluded += 1
                diagnostics.append("source_leaf_excluded")
                continue
            assert state is not None
            accepted_states[leaf_ref.evidence_id] = state
            discovery_order.append(leaf_ref.evidence_id)
            leaves.add(leaf_ref.evidence_id)
        completed.add(question_id)
        closure_by_question[question_id] = frozenset(leaves)
        return closure_by_question[question_id]

    ordered_seeds = tuple(dict.fromkeys(seed.question_id for seed in seeds))
    contributing: dict[str, list[str]] = {}
    for seed_id in ordered_seeds:
        for leaf_id in sorted(walk(seed_id, 0, frozenset())):
            contributing.setdefault(leaf_id, []).append(seed_id)

    source_ids = tuple(discovery_order if preserve_seed_order else sorted(accepted_states))
    return QuestionTraversalResult(
        graph_generation_id=snapshot.generation_id,
        seed_question_ids=ordered_seeds,
        visited_question_ids=tuple(sorted(visited)),
        candidate_source_leaf_ids=tuple(sorted(candidate_leaf_ids)),
        surviving_source_leaf_ids=source_ids,
        source_leaf_ids=source_ids,
        contributing_seed_ids_by_leaf={
            leaf_id: tuple(sorted(set(contributing.get(leaf_id, ())))) for leaf_id in source_ids
        },
        questions_visited=len(visited),
        edges_inspected=edges_inspected,
        maximum_depth_reached=maximum_depth,
        excluded_leaf_count=excluded,
        cycle_detected=cycle_detected,
        truncated=truncated,
        diagnostics=tuple(dict.fromkeys(diagnostics)),
    )


def resolved_traversal_states(
    result: QuestionTraversalResult,
    *,
    current_source_states: dict[str, CurrentSourceState],
) -> tuple[CurrentSourceState, ...]:
    return tuple(current_source_states[leaf_id] for leaf_id in result.source_leaf_ids)


def ranked_question_traversal_result(
    result: QuestionTraversalResult,
) -> RankedQuestionTraversalResult:
    return RankedQuestionTraversalResult(
        traversal=result,
        ranked_source_leaf_ids=result.source_leaf_ids,
        rank_by_source_leaf_id={
            evidence_id: rank for rank, evidence_id in enumerate(result.source_leaf_ids, start=1)
        },
    )


def _node_exclusion_diagnostic(
    node: QuestionRoutingNode,
    *,
    current_scope: RoutingSafetyScope,
    now: str,
) -> str | None:
    reasons = routing_scope_compatibility_reasons(node.routing_safety_scope, current_scope)
    if reasons:
        return f"question_scope_excluded:{reasons[0].value}"
    try:
        if _parse_time(now) >= _parse_time(node.expires_at):
            return "question_expired"
    except ValueError:
        return "question_timestamp_invalid"
    return None


def _source_is_current(
    *,
    stored: object,
    state: CurrentSourceState | None,
    generation: GenerationRef,
    current_scope: RoutingSafetyScope,
) -> bool:
    from super_rag.retrieval.contracts import SourceLeafRef

    if not isinstance(stored, SourceLeafRef) or state is None:
        return False
    current = state.source_leaf
    if stored != current or current.generation_id != generation.generation_id:
        return False
    if state.tenant_scope != current_scope.tenant_scope or not set(
        state.access_scope
    ).issubset(
        current_scope.allowed_access_scope
    ):
        return False
    policy = state.source_policy
    if policy.document_id != current.document_id:
        return False
    if (
        current_scope.allowed_document_ids
        and current.document_id not in current_scope.allowed_document_ids
    ):
        return False
    if policy.access_class.value not in current_scope.allowed_access_classes:
        return False
    if int(policy.source_authority) < current_scope.minimum_source_authority:
        return False
    if (
        current.extraction_assurance.value == "unverified"
        and not current_scope.allow_unverified_extraction
    ):
        return False
    if policy.document_status.value != "active":
        return False
    return not any(
        (
            state.withdrawn,
            state.licence_expired,
            state.legal_deletion,
            state.superseded,
            state.conflicting,
            state.quarantined,
        )
    )


def _terms(text: str) -> frozenset[str]:
    return frozenset(normalize_query(text).split())


def _parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("question routing timestamps require an explicit timezone")
    return parsed.astimezone(UTC)


__all__ = [
    "ExactQuestionSeedCandidateProvider",
    "LexicalQuestionSeedCandidateProvider",
    "QuestionSeedCandidateProvider",
    "SemanticQuestionSeedCandidateProvider",
    "ranked_question_traversal_result",
    "resolved_traversal_states",
    "select_question_seed_candidates",
    "select_question_seeds",
    "traverse_question_graph",
]
