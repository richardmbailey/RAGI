"""Contracts for verified-answer memory and live question-to-source routing."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

from super_rag.retrieval.contracts import SourceLeafRef, canonical_digest, text_digest
from super_rag.retrieval.contracts.base import SHA256_PATTERN, CanonicalContract
from super_rag.wiki.admission import normalize_query

QUESTION_ROUTING_POLICY_VERSION = "question-routing.v4"
LANE_FUSION_POLICY_VERSION: Final[Literal["lane-reciprocal-rank-fusion.v2"]] = (
    "lane-reciprocal-rank-fusion.v2"
)
ROUTING_SAFETY_SCOPE_SCHEMA_VERSION: Final[Literal["ragi-routing-safety-scope.v1"]] = (
    "ragi-routing-safety-scope.v1"
)
ROUTING_SAFETY_SCOPE_POLICY_VERSION: Final[Literal["wiki-routing-safety-scope.v1"]] = (
    "wiki-routing-safety-scope.v1"
)


class RoutingSafetyScopeReason(StrEnum):
    compatible = "compatible"
    scope_missing = "scope_missing"
    unsupported_version = "unsupported_version"
    logical_body_changed = "logical_body_changed"
    tenant_changed = "tenant_changed"
    library_changed = "library_changed"
    corpus_changed = "corpus_changed"
    access_changed = "access_changed"
    document_scope_changed = "document_scope_changed"
    source_policy_changed = "source_policy_changed"
    temporal_policy_changed = "temporal_policy_changed"
    conflict_policy_changed = "conflict_policy_changed"
    answer_shape_changed = "answer_shape_changed"
    disclosure_capability_changed = "disclosure_capability_changed"


class QuestionSeedChannel(StrEnum):
    """A content-safe origin for one proposed question-graph seed."""

    exact = "exact"
    lexical = "lexical"
    semantic = "semantic"


class QuestionSeedCandidate(CanonicalContract):
    """One graph question proposed by one or more bounded discovery channels."""

    question_id: str = Field(min_length=1, max_length=300)
    active_revision_id: str = Field(min_length=1, max_length=300)
    channels: tuple[QuestionSeedChannel, ...] = Field(min_length=1, max_length=3)
    channel_scores: dict[QuestionSeedChannel, float]
    channel_ranks: dict[QuestionSeedChannel, int]

    @model_validator(mode="after")
    def _channels_are_closed(self) -> QuestionSeedCandidate:
        expected = tuple(sorted(set(self.channels), key=lambda channel: channel.value))
        if self.channels != expected:
            raise ValueError("question seed channels must be sorted and unique")
        if set(self.channel_scores) != set(self.channels):
            raise ValueError("question seed scores must cover exactly its channels")
        if set(self.channel_ranks) != set(self.channels):
            raise ValueError("question seed ranks must cover exactly its channels")
        if any(score < 0.0 or score > 1.0 for score in self.channel_scores.values()):
            raise ValueError("question seed scores must be bounded")
        if any(rank < 1 for rank in self.channel_ranks.values()):
            raise ValueError("question seed ranks must be positive")
        return self


class QuestionSeedShadowDiagnostics(CanonicalContract):
    """Content-safe comparison between live v0.2 seeds and a proposed seed union."""

    policy_version: Literal["question-seed-shadow.v1"] = "question-seed-shadow.v1"
    graph_generation_id: str = Field(min_length=1, max_length=300)
    live_seed_question_ids: tuple[str, ...]
    proposed_seed_question_ids: tuple[str, ...]
    candidates: tuple[QuestionSeedCandidate, ...]
    exclusion_counts: dict[str, int] = Field(default_factory=dict)
    truncated: bool = False
    semantic_fallback: str | None = Field(default=None, max_length=100)


class RoutingSafetyScope(BaseModel):
    """Stable source-eligibility boundary for related-question discovery."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["ragi-routing-safety-scope.v1"] = ROUTING_SAFETY_SCOPE_SCHEMA_VERSION
    policy_version: Literal["wiki-routing-safety-scope.v1"] = ROUTING_SAFETY_SCOPE_POLICY_VERSION
    logical_body_id: str = Field(min_length=1, max_length=300)
    tenant_scope: str = Field(min_length=1, max_length=300)
    library_namespace: str = Field(min_length=1, max_length=300)
    corpus_generation_id: str = Field(min_length=1, max_length=300)
    corpus_manifest_digest: str = Field(pattern=SHA256_PATTERN)
    allowed_access_scope: tuple[str, ...] = Field(min_length=1, max_length=100)
    allowed_access_classes: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    allowed_document_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=10_000)
    minimum_source_authority: int = Field(ge=0, le=10)
    allow_unverified_extraction: bool
    temporal_policy_digest: str = Field(pattern=SHA256_PATTERN)
    conflict_policy_digest: str = Field(pattern=SHA256_PATTERN)
    pinned_scope_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    effective_answer_shape: str = Field(min_length=1, max_length=500)
    disclosure_capability_class: str = Field(min_length=1, max_length=300)
    scope_digest: str = Field(pattern=SHA256_PATTERN)

    @classmethod
    def create(cls, **values: object) -> RoutingSafetyScope:
        payload = {
            "schema_version": ROUTING_SAFETY_SCOPE_SCHEMA_VERSION,
            "policy_version": ROUTING_SAFETY_SCOPE_POLICY_VERSION,
            **values,
        }
        payload.pop("scope_digest", None)
        payload.setdefault("allowed_access_classes", ())
        payload.setdefault("allowed_document_ids", ())
        payload.setdefault("pinned_scope_digest", None)
        return cls.model_validate({**payload, "scope_digest": canonical_digest(payload)})

    @model_validator(mode="after")
    def _scope_is_canonical(self) -> RoutingSafetyScope:
        for values, label in (
            (self.allowed_access_scope, "access scope"),
            (self.allowed_access_classes, "access classes"),
            (self.allowed_document_ids, "document IDs"),
        ):
            if values != tuple(sorted(set(values))):
                raise ValueError(f"routing safety {label} must be sorted and unique")
        payload = self.model_dump(mode="json", exclude={"scope_digest"})
        if self.scope_digest != canonical_digest(payload):
            raise ValueError("routing safety scope digest differs")
        return self


def current_routing_safety_scope(
    *,
    logical_body_id: str,
    tenant_scope: str,
    library_namespace: str,
    corpus_generation_id: str,
    corpus_manifest_digest: str,
    allowed_access_scope: tuple[str, ...],
    allowed_access_classes: tuple[str, ...],
    allowed_document_ids: tuple[str, ...],
    minimum_source_authority: int,
    allow_unverified_extraction: bool,
    temporal_policy: dict[str, object],
    conflict_policy: dict[str, object],
    pinned_scope_digest: str | None,
    effective_answer_shape: str,
    disclosure_policy: dict[str, object],
) -> RoutingSafetyScope:
    """Build the stable, content-safe graph eligibility boundary for one request."""

    return RoutingSafetyScope.create(
        logical_body_id=logical_body_id,
        tenant_scope=tenant_scope,
        library_namespace=library_namespace,
        corpus_generation_id=corpus_generation_id,
        corpus_manifest_digest=corpus_manifest_digest,
        allowed_access_scope=tuple(sorted(set(allowed_access_scope))),
        allowed_access_classes=tuple(sorted(set(allowed_access_classes))),
        allowed_document_ids=tuple(sorted(set(allowed_document_ids))),
        minimum_source_authority=minimum_source_authority,
        allow_unverified_extraction=allow_unverified_extraction,
        temporal_policy_digest=canonical_digest(temporal_policy),
        conflict_policy_digest=canonical_digest(conflict_policy),
        pinned_scope_digest=pinned_scope_digest,
        effective_answer_shape=effective_answer_shape,
        disclosure_capability_class=(
            "disclosure-policy:" + canonical_digest(disclosure_policy).removeprefix("sha256:")
        ),
    )


def routing_scope_compatibility_reasons(
    stored: RoutingSafetyScope | None,
    current: RoutingSafetyScope,
) -> tuple[RoutingSafetyScopeReason, ...]:
    """Return ordered reasons why a stored question cannot route for this request."""

    if stored is None:
        return (RoutingSafetyScopeReason.scope_missing,)
    if (
        stored.schema_version != ROUTING_SAFETY_SCOPE_SCHEMA_VERSION
        or stored.policy_version != ROUTING_SAFETY_SCOPE_POLICY_VERSION
    ):
        return (RoutingSafetyScopeReason.unsupported_version,)
    reasons: list[RoutingSafetyScopeReason] = []
    comparisons = (
        (
            stored.logical_body_id != current.logical_body_id,
            RoutingSafetyScopeReason.logical_body_changed,
        ),
        (stored.tenant_scope != current.tenant_scope, RoutingSafetyScopeReason.tenant_changed),
        (
            stored.library_namespace != current.library_namespace,
            RoutingSafetyScopeReason.library_changed,
        ),
        (
            stored.corpus_generation_id != current.corpus_generation_id
            or stored.corpus_manifest_digest != current.corpus_manifest_digest,
            RoutingSafetyScopeReason.corpus_changed,
        ),
        (
            stored.allowed_access_scope != current.allowed_access_scope
            or stored.allowed_access_classes != current.allowed_access_classes,
            RoutingSafetyScopeReason.access_changed,
        ),
        (
            stored.allowed_document_ids != current.allowed_document_ids,
            RoutingSafetyScopeReason.document_scope_changed,
        ),
        (
            stored.minimum_source_authority != current.minimum_source_authority
            or stored.allow_unverified_extraction != current.allow_unverified_extraction
            or stored.pinned_scope_digest != current.pinned_scope_digest,
            RoutingSafetyScopeReason.source_policy_changed,
        ),
        (
            stored.temporal_policy_digest != current.temporal_policy_digest,
            RoutingSafetyScopeReason.temporal_policy_changed,
        ),
        (
            stored.conflict_policy_digest != current.conflict_policy_digest,
            RoutingSafetyScopeReason.conflict_policy_changed,
        ),
        (
            stored.effective_answer_shape != current.effective_answer_shape,
            RoutingSafetyScopeReason.answer_shape_changed,
        ),
        (
            stored.disclosure_capability_class != current.disclosure_capability_class,
            RoutingSafetyScopeReason.disclosure_capability_changed,
        ),
    )
    for changed, reason in comparisons:
        if changed:
            reasons.append(reason)
    return tuple(reasons)


class MemoryMutationMode(StrEnum):
    off = "off"
    read_only = "read_only"
    read_write = "read_write"


class SemanticSeedMode(StrEnum):
    off = "off"
    shadow = "shadow"
    evaluation = "evaluation"
    active = "active"


class UtilitySeedMode(StrEnum):
    off = "off"
    shadow = "shadow"
    evaluation = "evaluation"
    active = "active"


class AnswerMemoryLanePolicy(CanonicalContract):
    policy_id: Literal["answer-memory-source-lane.v1"] = "answer-memory-source-lane.v1"
    fusion_policy_version: Literal["lane-reciprocal-rank-fusion.v2"] = LANE_FUSION_POLICY_VERSION
    max_revisions: int = Field(default=10, ge=1, le=1_000)
    max_source_leaves: int = Field(default=50, ge=1, le=10_000)


PRODUCTION_ANSWER_MEMORY_LANE_POLICY = AnswerMemoryLanePolicy()


class EvidenceLaneProfile(CanonicalContract):
    profile_id: str = Field(min_length=1, max_length=200)
    answer_memory_enabled: bool
    graph_routing_enabled: bool
    fresh_retrieval_enabled: bool
    exact_memory_shortcut_enabled: bool
    answer_memory_mutation: MemoryMutationMode
    graph_mutation: MemoryMutationMode
    semantic_seed_mode: SemanticSeedMode = Field(
        default=SemanticSeedMode.off,
        exclude_if=lambda value: value == SemanticSeedMode.off,
    )
    utility_seed_mode: UtilitySeedMode = Field(
        default=UtilitySeedMode.off,
        exclude_if=lambda value: value == UtilitySeedMode.off,
    )
    max_question_seeds: int = Field(default=5, ge=1, le=100)
    max_questions_visited: int = Field(default=100, ge=1, le=10_000)
    max_edges_inspected: int = Field(default=500, ge=1, le=100_000)
    max_traversal_depth: int = Field(default=8, ge=0, le=100)
    max_graph_leaves: int = Field(default=50, ge=1, le=10_000)
    max_total_candidates: int = Field(default=50, ge=1, le=10_000)
    final_evidence_limit: int = Field(default=8, ge=1, le=100)

    @model_validator(mode="after")
    def _switches_and_mutation_are_coherent(self) -> EvidenceLaneProfile:
        if self.exact_memory_shortcut_enabled and not self.answer_memory_enabled:
            raise ValueError("exact memory shortcut requires answer memory")
        if not self.answer_memory_enabled and self.answer_memory_mutation != MemoryMutationMode.off:
            raise ValueError("disabled answer memory must have mutation off")
        if not self.graph_routing_enabled and self.graph_mutation != MemoryMutationMode.off:
            raise ValueError("disabled graph routing must have mutation off")
        if self.semantic_seed_mode != SemanticSeedMode.off and (
            not self.answer_memory_enabled or not self.graph_routing_enabled
        ):
            raise ValueError("semantic seed discovery requires answer memory and graph routing")
        compatible_semantic_mode = {
            UtilitySeedMode.shadow: SemanticSeedMode.evaluation,
            UtilitySeedMode.evaluation: SemanticSeedMode.evaluation,
            UtilitySeedMode.active: SemanticSeedMode.active,
        }.get(self.utility_seed_mode)
        if (
            compatible_semantic_mode is not None
            and self.semantic_seed_mode != compatible_semantic_mode
        ):
            raise ValueError("utility seed ranking requires a compatible semantic seed mode")
        if (
            self.graph_mutation == MemoryMutationMode.read_write
            and self.answer_memory_mutation != MemoryMutationMode.read_write
        ):
            raise ValueError("graph writes require answer-memory writes")
        if self.max_total_candidates < self.final_evidence_limit:
            raise ValueError("total candidate budget cannot be below final evidence budget")
        return self


PRODUCTION_EVIDENCE_LANES = EvidenceLaneProfile(
    profile_id="ragi-evidence-lanes-production.v1",
    answer_memory_enabled=True,
    graph_routing_enabled=True,
    fresh_retrieval_enabled=True,
    exact_memory_shortcut_enabled=True,
    answer_memory_mutation=MemoryMutationMode.read_write,
    graph_mutation=MemoryMutationMode.read_write,
)

SEMANTIC_SEED_PRODUCTION_EVIDENCE_LANES = EvidenceLaneProfile.model_validate(
    {
        **PRODUCTION_EVIDENCE_LANES.model_dump(mode="python"),
        "profile_id": "ragi-evidence-lanes-semantic-seed-production.v1",
        "semantic_seed_mode": SemanticSeedMode.active,
    }
)

UTILITY_SEED_PRODUCTION_EVIDENCE_LANES = EvidenceLaneProfile.model_validate(
    {
        **SEMANTIC_SEED_PRODUCTION_EVIDENCE_LANES.model_dump(mode="python"),
        "profile_id": "ragi-evidence-lanes-utility-seed-production.v1",
        "utility_seed_mode": UtilitySeedMode.active,
    }
)

SEMANTIC_SEED_SHADOW_EVIDENCE_LANES = EvidenceLaneProfile.model_validate(
    {
        **PRODUCTION_EVIDENCE_LANES.model_dump(mode="python"),
        "profile_id": "ragi-evidence-lanes-semantic-seed-shadow.v1",
        "semantic_seed_mode": SemanticSeedMode.shadow,
    }
)

SEMANTIC_SEED_EVALUATION_EVIDENCE_LANES = EvidenceLaneProfile.model_validate(
    {
        **PRODUCTION_EVIDENCE_LANES.model_dump(mode="python"),
        "profile_id": "ragi-evidence-lanes-semantic-seed-evaluation.v1",
        "semantic_seed_mode": SemanticSeedMode.evaluation,
        "answer_memory_mutation": MemoryMutationMode.read_only,
        "graph_mutation": MemoryMutationMode.read_only,
    }
)

UTILITY_SEED_SHADOW_EVIDENCE_LANES = EvidenceLaneProfile.model_validate(
    {
        **SEMANTIC_SEED_EVALUATION_EVIDENCE_LANES.model_dump(mode="python"),
        "profile_id": "ragi-evidence-lanes-utility-seed-shadow.v1",
        "utility_seed_mode": UtilitySeedMode.shadow,
    }
)

UTILITY_SEED_EVALUATION_EVIDENCE_LANES = EvidenceLaneProfile.model_validate(
    {
        **SEMANTIC_SEED_EVALUATION_EVIDENCE_LANES.model_dump(mode="python"),
        "profile_id": "ragi-evidence-lanes-utility-seed-evaluation.v1",
        "utility_seed_mode": UtilitySeedMode.evaluation,
    }
)

COMPATIBILITY_EVIDENCE_LANES = EvidenceLaneProfile(
    profile_id="ragi-evidence-lanes-compatibility.v1",
    answer_memory_enabled=True,
    graph_routing_enabled=False,
    fresh_retrieval_enabled=True,
    exact_memory_shortcut_enabled=True,
    answer_memory_mutation=MemoryMutationMode.read_write,
    graph_mutation=MemoryMutationMode.off,
)

QUERY_PLANNED_EVIDENCE_LANES = EvidenceLaneProfile(
    profile_id="ragi-evidence-lanes-query-planned.v1",
    answer_memory_enabled=True,
    graph_routing_enabled=True,
    fresh_retrieval_enabled=True,
    exact_memory_shortcut_enabled=False,
    answer_memory_mutation=MemoryMutationMode.read_write,
    graph_mutation=MemoryMutationMode.read_write,
    max_total_candidates=50,
    final_evidence_limit=15,
)

ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES = EvidenceLaneProfile(
    profile_id="ragi-evidence-lanes-adaptive-answer-contract.v2",
    answer_memory_enabled=True,
    graph_routing_enabled=True,
    fresh_retrieval_enabled=True,
    exact_memory_shortcut_enabled=True,
    answer_memory_mutation=MemoryMutationMode.read_write,
    graph_mutation=MemoryMutationMode.read_write,
    max_total_candidates=80,
    final_evidence_limit=24,
)

FULL_PIPELINE_ABLATION_EVIDENCE_LANES = EvidenceLaneProfile(
    profile_id="ragi-evidence-lanes-full-pipeline-ablation.v1",
    answer_memory_enabled=False,
    graph_routing_enabled=False,
    fresh_retrieval_enabled=True,
    exact_memory_shortcut_enabled=False,
    answer_memory_mutation=MemoryMutationMode.off,
    graph_mutation=MemoryMutationMode.off,
    max_total_candidates=80,
    final_evidence_limit=24,
)


def evaluation_lane_profile(
    *,
    answer_memory_enabled: bool,
    graph_routing_enabled: bool,
    fresh_retrieval_enabled: bool,
    exact_memory_shortcut_enabled: bool | None = None,
) -> EvidenceLaneProfile:
    shortcut = (
        answer_memory_enabled
        if exact_memory_shortcut_enabled is None
        else exact_memory_shortcut_enabled
    )
    lane_bits = "".join(
        "1" if enabled else "0"
        for enabled in (
            answer_memory_enabled,
            graph_routing_enabled,
            fresh_retrieval_enabled,
        )
    )
    return EvidenceLaneProfile(
        profile_id=(f"ragi-evidence-lanes-evaluation-{lane_bits}-shortcut-{int(shortcut)}.v1"),
        answer_memory_enabled=answer_memory_enabled,
        graph_routing_enabled=graph_routing_enabled,
        fresh_retrieval_enabled=fresh_retrieval_enabled,
        exact_memory_shortcut_enabled=shortcut,
        answer_memory_mutation=(
            MemoryMutationMode.read_only if answer_memory_enabled else MemoryMutationMode.off
        ),
        graph_mutation=(
            MemoryMutationMode.read_only if graph_routing_enabled else MemoryMutationMode.off
        ),
    )


def named_evidence_lane_profiles() -> dict[str, EvidenceLaneProfile]:
    profiles = {
        PRODUCTION_EVIDENCE_LANES.profile_id: PRODUCTION_EVIDENCE_LANES,
        COMPATIBILITY_EVIDENCE_LANES.profile_id: COMPATIBILITY_EVIDENCE_LANES,
        QUERY_PLANNED_EVIDENCE_LANES.profile_id: QUERY_PLANNED_EVIDENCE_LANES,
        ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES.profile_id: (
            ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES
        ),
        FULL_PIPELINE_ABLATION_EVIDENCE_LANES.profile_id: (
            FULL_PIPELINE_ABLATION_EVIDENCE_LANES
        ),
        SEMANTIC_SEED_PRODUCTION_EVIDENCE_LANES.profile_id: (
            SEMANTIC_SEED_PRODUCTION_EVIDENCE_LANES
        ),
        SEMANTIC_SEED_SHADOW_EVIDENCE_LANES.profile_id: (
            SEMANTIC_SEED_SHADOW_EVIDENCE_LANES
        ),
        SEMANTIC_SEED_EVALUATION_EVIDENCE_LANES.profile_id: (
            SEMANTIC_SEED_EVALUATION_EVIDENCE_LANES
        ),
        UTILITY_SEED_SHADOW_EVIDENCE_LANES.profile_id: UTILITY_SEED_SHADOW_EVIDENCE_LANES,
        UTILITY_SEED_EVALUATION_EVIDENCE_LANES.profile_id: (
            UTILITY_SEED_EVALUATION_EVIDENCE_LANES
        ),
        UTILITY_SEED_PRODUCTION_EVIDENCE_LANES.profile_id: (
            UTILITY_SEED_PRODUCTION_EVIDENCE_LANES
        ),
    }
    for answer_memory in (False, True):
        for graph_routing in (False, True):
            for fresh_retrieval in (False, True):
                profile = evaluation_lane_profile(
                    answer_memory_enabled=answer_memory,
                    graph_routing_enabled=graph_routing,
                    fresh_retrieval_enabled=fresh_retrieval,
                )
                profiles[profile.profile_id] = profile
    no_shortcut = evaluation_lane_profile(
        answer_memory_enabled=True,
        graph_routing_enabled=True,
        fresh_retrieval_enabled=True,
        exact_memory_shortcut_enabled=False,
    )
    profiles[no_shortcut.profile_id] = no_shortcut
    return dict(sorted(profiles.items()))


def evidence_lane_profile_by_id(profile_id: str) -> EvidenceLaneProfile:
    profile = named_evidence_lane_profiles().get(profile_id)
    if profile is None:
        raise ValueError(f"unknown evidence lane profile: {profile_id}")
    return profile


class QuestionRoutingNode(CanonicalContract):
    question_id: str = Field(min_length=1, max_length=300)
    normalized_query: str = Field(min_length=1, max_length=20_000)
    query_digest: str = Field(pattern=SHA256_PATTERN)
    tenant_scope: str = Field(min_length=1, max_length=300)
    library_namespace: str = Field(min_length=1, max_length=300)
    access_scope: tuple[str, ...] = Field(min_length=1, max_length=100)
    request_constraints_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    answer_shape: str = Field(min_length=1, max_length=500)
    entry_id: str = Field(min_length=1, max_length=300)
    active_revision_id: str = Field(min_length=1, max_length=300)
    expires_at: str = Field(min_length=1, max_length=100)
    routing_safety_scope: RoutingSafetyScope | None = None

    @model_validator(mode="after")
    def _identity_matches_scope(self) -> QuestionRoutingNode:
        if self.normalized_query != normalize_query(self.normalized_query):
            raise ValueError("question node query must already be normalized")
        if self.query_digest != text_digest(self.normalized_query):
            raise ValueError("question node query digest does not match")
        expected = question_node_id(
            normalized_query=self.normalized_query,
            routing_safety_scope_digest=(
                self.routing_safety_scope.scope_digest
                if self.routing_safety_scope is not None
                else None
            ),
            tenant_scope=self.tenant_scope,
            library_namespace=self.library_namespace,
            access_scope=self.access_scope,
            request_constraints_digest=self.request_constraints_digest,
            answer_shape=self.answer_shape,
        )
        if self.question_id != expected:
            raise ValueError("question node content identity does not match")
        if self.routing_safety_scope is not None:
            scope = self.routing_safety_scope
            if (
                scope.tenant_scope != self.tenant_scope
                or scope.library_namespace != self.library_namespace
                or scope.allowed_access_scope != self.access_scope
                or scope.effective_answer_shape != self.answer_shape
            ):
                raise ValueError("question node routing safety scope is inconsistent")
        return self


class QuestionRoutingEdge(CanonicalContract):
    edge_id: str = Field(min_length=1, max_length=300)
    source_question_id: str = Field(min_length=1, max_length=300)
    target_kind: Literal["question", "source_leaf"]
    target_question_id: str | None = Field(default=None, max_length=300)
    source_leaf: SourceLeafRef | None = None
    access_scope: tuple[str, ...] = Field(min_length=1, max_length=100)
    admitted_from_revision_id: str = Field(min_length=1, max_length=300)

    @model_serializer(mode="wrap")
    def _preserve_historical_source_leaf_shape(self, handler: Any) -> Any:
        """Keep absent modality fields absent in authenticated saved graphs."""

        payload = handler(self)
        if (
            self.source_leaf is not None
            and self.source_leaf.source_modality is None
            and "source_modality" not in self.source_leaf.model_fields_set
            and isinstance(payload.get("source_leaf"), dict)
        ):
            payload["source_leaf"].pop("source_modality", None)
        return payload

    @model_validator(mode="after")
    def _one_typed_target(self) -> QuestionRoutingEdge:
        if self.target_kind == "question":
            if self.target_question_id is None or self.source_leaf is not None:
                raise ValueError("question route requires exactly one question target")
            target_identity = self.target_question_id
        else:
            if self.source_leaf is None or self.target_question_id is not None:
                raise ValueError("source route requires exactly one source-leaf target")
            target_identity = self.source_leaf.evidence_id
        expected = question_edge_id(
            source_question_id=self.source_question_id,
            target_kind=self.target_kind,
            target_identity=target_identity,
            access_scope=self.access_scope,
        )
        if self.edge_id != expected:
            raise ValueError("question route content identity does not match")
        if self.target_question_id == self.source_question_id:
            raise ValueError("question routing edge cannot be a self-link")
        return self


class QuestionRoutingAnswerAudit(CanonicalContract):
    revision_id: str = Field(min_length=1, max_length=300)
    question_id: str = Field(min_length=1, max_length=300)
    evidence_lane_profile_id: str = Field(min_length=1, max_length=200)
    pinned_graph_generation_id: str | None = Field(default=None, max_length=300)
    published_graph_sequence: int = Field(ge=1)
    final_used_source_leaf_ids: tuple[str, ...] = Field(min_length=1, max_length=1_000)
    graph_seed_question_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    graph_read: bool
    graph_written: bool


class QuestionRoutingSnapshot(CanonicalContract):
    generation_id: str = Field(min_length=1, max_length=300)
    sequence: int = Field(ge=1)
    predecessor_generation_id: str | None = Field(default=None, max_length=300)
    created_at: str = Field(min_length=1, max_length=100)
    nodes: tuple[QuestionRoutingNode, ...]
    edges: tuple[QuestionRoutingEdge, ...]
    answer_audits: tuple[QuestionRoutingAnswerAudit, ...] = ()
    policy_version: str = Field(min_length=1, max_length=200)

    @model_validator(mode="after")
    def _closed_and_acyclic(self) -> QuestionRoutingSnapshot:
        node_ids = [node.question_id for node in self.nodes]
        edge_ids = [edge.edge_id for edge in self.edges]
        audit_ids = [audit.revision_id for audit in self.answer_audits]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("question routing snapshot contains duplicate nodes")
        if len(edge_ids) != len(set(edge_ids)):
            raise ValueError("question routing snapshot contains duplicate edges")
        if len(audit_ids) != len(set(audit_ids)):
            raise ValueError("question routing snapshot contains duplicate answer audits")
        known = set(node_ids)
        nodes_by_id = {node.question_id: node for node in self.nodes}
        if self.policy_version == QUESTION_ROUTING_POLICY_VERSION and any(
            node.routing_safety_scope is None for node in self.nodes
        ):
            raise ValueError("current question routing nodes require a safety scope")
        for audit in self.answer_audits:
            if audit.question_id not in known:
                raise ValueError("question routing audit has an unknown question")
        for edge in self.edges:
            if edge.source_question_id not in known:
                raise ValueError("routing edge has an unknown source question")
            if edge.target_question_id is not None and edge.target_question_id not in known:
                raise ValueError("routing edge has an unknown target question")
            source = nodes_by_id[edge.source_question_id]
            if set(edge.access_scope) != set(source.access_scope):
                raise ValueError("question routing edge access scope differs from its node")
            if (
                self.policy_version == QUESTION_ROUTING_POLICY_VERSION
                and edge.admitted_from_revision_id != source.active_revision_id
            ):
                raise ValueError("question routing edge is not from the active revision")
            if edge.target_question_id is not None:
                target = nodes_by_id[edge.target_question_id]
                if not question_nodes_share_routing_scope(source, target):
                    raise ValueError("question routing edge crosses durable question scope")
            elif source.routing_safety_scope is not None:
                assert edge.source_leaf is not None
                scope = source.routing_safety_scope
                if edge.source_leaf.generation_id != scope.corpus_generation_id:
                    raise ValueError("question routing leaf crosses corpus generation")
                if (
                    scope.allowed_document_ids
                    and edge.source_leaf.document_id not in scope.allowed_document_ids
                ):
                    raise ValueError("question routing leaf crosses document scope")
        _reject_question_cycles(known, self.edges)
        expected = question_graph_generation_id(
            sequence=self.sequence,
            predecessor_generation_id=self.predecessor_generation_id,
            created_at=self.created_at,
            nodes=self.nodes,
            edges=self.edges,
            answer_audits=self.answer_audits,
            policy_version=self.policy_version,
        )
        if self.generation_id != expected:
            raise ValueError("question routing generation identity does not match")
        return self


class QuestionTraversalResult(CanonicalContract):
    graph_generation_id: str = Field(min_length=1, max_length=300)
    seed_question_ids: tuple[str, ...]
    visited_question_ids: tuple[str, ...]
    candidate_source_leaf_ids: tuple[str, ...] = ()
    surviving_source_leaf_ids: tuple[str, ...] = ()
    source_leaf_ids: tuple[str, ...]
    contributing_seed_ids_by_leaf: dict[str, tuple[str, ...]]
    questions_visited: int = Field(ge=0)
    edges_inspected: int = Field(ge=0)
    maximum_depth_reached: int = Field(ge=0)
    excluded_leaf_count: int = Field(ge=0)
    cycle_detected: bool = False
    truncated: bool = False
    diagnostics: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _candidate_survivor_and_path_sets_are_closed(self) -> QuestionTraversalResult:
        for values, label in (
            (self.seed_question_ids, "seed questions"),
            (self.visited_question_ids, "visited questions"),
            (self.candidate_source_leaf_ids, "candidate source leaves"),
            (self.surviving_source_leaf_ids, "surviving source leaves"),
            (self.source_leaf_ids, "source leaves"),
            (self.diagnostics, "diagnostics"),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"question traversal contains duplicate {label}")
        if self.source_leaf_ids != self.surviving_source_leaf_ids:
            raise ValueError("question traversal source leaves must be the surviving leaves")
        if not set(self.surviving_source_leaf_ids).issubset(self.candidate_source_leaf_ids):
            raise ValueError("question traversal survivors must be graph candidates")
        if set(self.contributing_seed_ids_by_leaf) != set(self.surviving_source_leaf_ids):
            raise ValueError("every surviving graph leaf requires a seed path")
        seed_ids = set(self.seed_question_ids)
        if any(
            not paths or not set(paths).issubset(seed_ids)
            for paths in self.contributing_seed_ids_by_leaf.values()
        ):
            raise ValueError("question traversal paths must reference selected seeds")
        return self


class RankedQuestionTraversalResult(CanonicalContract):
    """Companion ordering view over an unchanged canonical traversal result."""

    traversal: QuestionTraversalResult
    ranked_source_leaf_ids: tuple[str, ...]
    rank_by_source_leaf_id: dict[str, int]

    @model_validator(mode="after")
    def _ranking_covers_exactly_the_surviving_leaves(self) -> RankedQuestionTraversalResult:
        if self.ranked_source_leaf_ids != self.traversal.source_leaf_ids:
            raise ValueError("ranked traversal order differs from traversal source order")
        if set(self.rank_by_source_leaf_id) != set(self.ranked_source_leaf_ids):
            raise ValueError("ranked traversal map differs from surviving leaves")
        if tuple(self.rank_by_source_leaf_id[item] for item in self.ranked_source_leaf_ids) != tuple(
            range(1, len(self.ranked_source_leaf_ids) + 1)
        ):
            raise ValueError("ranked traversal positions are not contiguous")
        return self


def question_nodes_share_routing_scope(
    left: QuestionRoutingNode,
    right: QuestionRoutingNode,
) -> bool:
    """Return whether two questions inhabit the same durable routing boundary."""

    if left.routing_safety_scope is None or right.routing_safety_scope is None:
        return False
    return not routing_scope_compatibility_reasons(
        left.routing_safety_scope,
        right.routing_safety_scope,
    )


def question_node_id(
    *,
    normalized_query: str,
    routing_safety_scope_digest: str | None = None,
    tenant_scope: str | None = None,
    library_namespace: str | None = None,
    access_scope: tuple[str, ...] = (),
    request_constraints_digest: str | None = None,
    answer_shape: str | None = None,
) -> str:
    if routing_safety_scope_digest is not None:
        identity: dict[str, object] = {
            "normalized_query": normalize_query(normalized_query),
            "routing_safety_scope_digest": routing_safety_scope_digest,
        }
    else:
        identity = {
            "normalized_query": normalize_query(normalized_query),
            "tenant_scope": tenant_scope,
            "library_namespace": library_namespace,
            "access_scope": sorted(set(access_scope)),
            "request_constraints_digest": request_constraints_digest,
            "answer_shape": answer_shape,
        }
    digest = canonical_digest(identity).removeprefix("sha256:")[:48]
    return f"routing-question:{digest}"


def question_edge_id(
    *,
    source_question_id: str,
    target_kind: str,
    target_identity: str,
    access_scope: tuple[str, ...],
) -> str:
    digest = canonical_digest(
        {
            "source_question_id": source_question_id,
            "target_kind": target_kind,
            "target_identity": target_identity,
            "access_scope": sorted(set(access_scope)),
        }
    ).removeprefix("sha256:")[:48]
    return f"routing-edge:{digest}"


def question_graph_generation_id(
    *,
    sequence: int,
    predecessor_generation_id: str | None,
    created_at: str,
    nodes: tuple[QuestionRoutingNode, ...],
    edges: tuple[QuestionRoutingEdge, ...],
    answer_audits: tuple[QuestionRoutingAnswerAudit, ...],
    policy_version: str,
) -> str:
    digest = canonical_digest(
        {
            "sequence": sequence,
            "predecessor_generation_id": predecessor_generation_id,
            "created_at": created_at,
            "nodes": [item.model_dump(mode="json") for item in nodes],
            "edges": [item.model_dump(mode="json") for item in edges],
            "answer_audits": [item.model_dump(mode="json") for item in answer_audits],
            "policy_version": policy_version,
        }
    ).removeprefix("sha256:")[:48]
    return f"routing-generation:{digest}"


def _reject_question_cycles(node_ids: set[str], edges: tuple[QuestionRoutingEdge, ...]) -> None:
    adjacency: dict[str, list[str]] = {node_id: [] for node_id in node_ids}
    for edge in edges:
        if edge.target_question_id is not None:
            adjacency[edge.source_question_id].append(edge.target_question_id)
    colours: dict[str, Literal["active", "complete"]] = {}

    def visit(node_id: str) -> None:
        if colours.get(node_id) == "active":
            raise ValueError("question routing graph contains a cycle")
        if colours.get(node_id) == "complete":
            return
        colours[node_id] = "active"
        for target in sorted(adjacency[node_id]):
            visit(target)
        colours[node_id] = "complete"

    for node_id in sorted(node_ids):
        visit(node_id)


__all__ = [
    "ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES",
    "COMPATIBILITY_EVIDENCE_LANES",
    "FULL_PIPELINE_ABLATION_EVIDENCE_LANES",
    "LANE_FUSION_POLICY_VERSION",
    "PRODUCTION_ANSWER_MEMORY_LANE_POLICY",
    "PRODUCTION_EVIDENCE_LANES",
    "QUERY_PLANNED_EVIDENCE_LANES",
    "QUESTION_ROUTING_POLICY_VERSION",
    "ROUTING_SAFETY_SCOPE_POLICY_VERSION",
    "ROUTING_SAFETY_SCOPE_SCHEMA_VERSION",
    "SEMANTIC_SEED_EVALUATION_EVIDENCE_LANES",
    "SEMANTIC_SEED_PRODUCTION_EVIDENCE_LANES",
    "SEMANTIC_SEED_SHADOW_EVIDENCE_LANES",
    "UTILITY_SEED_EVALUATION_EVIDENCE_LANES",
    "UTILITY_SEED_PRODUCTION_EVIDENCE_LANES",
    "UTILITY_SEED_SHADOW_EVIDENCE_LANES",
    "AnswerMemoryLanePolicy",
    "EvidenceLaneProfile",
    "MemoryMutationMode",
    "QuestionRoutingAnswerAudit",
    "QuestionRoutingEdge",
    "QuestionRoutingNode",
    "QuestionRoutingSnapshot",
    "QuestionSeedCandidate",
    "QuestionSeedChannel",
    "QuestionSeedShadowDiagnostics",
    "QuestionTraversalResult",
    "RankedQuestionTraversalResult",
    "RoutingSafetyScope",
    "RoutingSafetyScopeReason",
    "SemanticSeedMode",
    "UtilitySeedMode",
    "current_routing_safety_scope",
    "evaluation_lane_profile",
    "evidence_lane_profile_by_id",
    "named_evidence_lane_profiles",
    "question_edge_id",
    "question_graph_generation_id",
    "question_node_id",
    "question_nodes_share_routing_scope",
    "routing_scope_compatibility_reasons",
]
