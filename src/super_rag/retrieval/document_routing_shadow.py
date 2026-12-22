"""Explicit-only multi-lane document routing that cannot change baseline retrieval."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.contracts import canonical_digest, text_digest
from super_rag.retrieval.document_routing import (
    RAGI_DOCUMENT_ROUTING_PROVIDER_FREE_PHASE1,
    DocumentRoutingIndexPartition,
)
from super_rag.retrieval.evidence_recovery import RetrievalQueryPlan
from super_rag.retrieval.learned_dense import (
    DenseQueryLane,
    InMemoryLearnedDenseIndex,
    create_dense_query_vector_scope,
    prepare_dense_query_vector_batch,
)
from super_rag.retrieval.learned_fusion import fuse_learned_retrieval_wave
from super_rag.retrieval.learned_retrieval_contracts import (
    DenseQueryVectorBatch,
    DenseQueryVectorScope,
    DenseQueryVectorUseObservation,
    EmbeddingProvider,
    EmbeddingRepresentationKind,
    FusedRetrievalHit,
    FusionKind,
    FusionMethodWeight,
    FusionProfile,
    RetrievalMethod,
    project_embedding_passage,
)
from super_rag.retrieval.local_index import LocalIndexDocumentLexicalIndex
from super_rag.runner import RetrievalObservation


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DocumentRoutingShadowAvailability(StrEnum):
    ready = "ready"
    missing = "missing"
    indexing = "indexing"
    stale = "stale"
    corrupt = "corrupt"
    deactivated = "deactivated"
    unauthenticated = "unauthenticated"
    access_mismatch = "access_mismatch"
    cancelled = "cancelled"


class DocumentRoutingShadowFailureCode(StrEnum):
    routing_index_missing = "routing_index_missing"
    routing_index_indexing = "routing_index_indexing"
    routing_index_stale = "routing_index_stale"
    routing_index_corrupt = "routing_index_corrupt"
    routing_index_deactivated = "routing_index_deactivated"
    routing_index_unauthenticated = "routing_index_unauthenticated"
    routing_index_access_mismatch = "routing_index_access_mismatch"
    routing_profile_mismatch = "routing_profile_mismatch"
    routing_query_plan_invalid = "routing_query_plan_invalid"
    routing_generation_mismatch = "routing_generation_mismatch"
    routing_corpus_mismatch = "routing_corpus_mismatch"
    routing_projection_mismatch = "routing_projection_mismatch"
    routing_lexical_index_mismatch = "routing_lexical_index_mismatch"
    routing_learned_index_mismatch = "routing_learned_index_mismatch"
    routing_allowlist_invalid = "routing_allowlist_invalid"
    routing_cancelled = "routing_cancelled"


DOCUMENT_ROUTING_SHADOW_FUSION = FusionProfile(
    profile_id="ragi-document-routing-shadow-protected-rrf60.v1",
    kind=FusionKind.protected_rrf,
    rrf_constant=60,
    method_weights=(
        FusionMethodWeight(method=RetrievalMethod.bm25, weight=1.0),
        FusionMethodWeight(method=RetrievalMethod.learned_dense, weight=1.0),
    ),
    protected_lexical_depth=1,
    candidate_depth=8,
    result_depth=8,
)


class DocumentRoutingShadowProfile(_FrozenModel):
    schema_version: Literal["ragi-document-routing-shadow-profile.v1"] = (
        "ragi-document-routing-shadow-profile.v1"
    )
    profile_id: str = Field(min_length=1, max_length=300)
    activation: Literal["explicit_development_only"] = "explicit_development_only"
    base_route_profile_id: str = Field(min_length=1, max_length=300)
    base_route_profile_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    fusion_profile: FusionProfile
    maximum_query_lanes: int = Field(ge=1, le=7)
    candidates_per_lane_per_method: int = Field(ge=1, le=8)
    allowlist_depth: int = Field(ge=1, le=8)

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))

    @model_validator(mode="after")
    def _budgets_match_the_frozen_protocol(self) -> DocumentRoutingShadowProfile:
        if self.fusion_profile.candidate_depth != self.candidates_per_lane_per_method:
            raise ValueError("shadow fusion candidate depth differs from the lane quota")
        if self.fusion_profile.result_depth != self.allowlist_depth:
            raise ValueError("shadow fusion result depth differs from the allowlist")
        return self


RAGI_DOCUMENT_ROUTING_SHADOW_PHASE3 = DocumentRoutingShadowProfile(
    profile_id="ragi-document-routing-shadow-phase3.v1",
    base_route_profile_id=RAGI_DOCUMENT_ROUTING_PROVIDER_FREE_PHASE1.profile_id,
    base_route_profile_digest=RAGI_DOCUMENT_ROUTING_PROVIDER_FREE_PHASE1.profile_digest,
    fusion_profile=DOCUMENT_ROUTING_SHADOW_FUSION,
    maximum_query_lanes=7,
    candidates_per_lane_per_method=8,
    allowlist_depth=8,
)


class DocumentRoutingShadowLaneObservation(_FrozenModel):
    lane_id: str = Field(min_length=1, max_length=300)
    query_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    original_query: bool
    obligation_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=8)
    lexical_candidate_ids: tuple[str, ...] = Field(max_length=8)
    learned_candidate_ids: tuple[str, ...] = Field(max_length=8)


class DocumentRoutingShadowAllowlistDecision(_FrozenModel):
    index_document_id: str = Field(min_length=1, max_length=500)
    document_id: str = Field(min_length=1, max_length=500)
    fused_rank: int = Field(ge=1, le=112)
    disposition: Literal["allowed", "below_allowlist_depth"]


class DocumentRoutingShadowAllowlist(_FrozenModel):
    generation_id: str = Field(min_length=1, max_length=500)
    access_scope_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    hits: tuple[FusedRetrievalHit, ...] = Field(max_length=8)
    decisions: tuple[DocumentRoutingShadowAllowlistDecision, ...] = Field(
        max_length=112
    )
    allowed_document_ids: tuple[str, ...] = Field(max_length=8)
    covered_lane_ids: tuple[str, ...] = Field(max_length=7)

    @model_validator(mode="after")
    def _allowlist_is_a_unique_fused_prefix(self) -> DocumentRoutingShadowAllowlist:
        if len(self.allowed_document_ids) != len(set(self.allowed_document_ids)):
            raise ValueError("shadow allowlist repeats a document")
        if tuple(hit.fused_rank for hit in self.hits) != tuple(
            range(1, len(self.hits) + 1)
        ):
            raise ValueError("shadow fused ranks are not contiguous")
        if tuple(hit.document_id for hit in self.hits) != self.allowed_document_ids:
            raise ValueError("shadow allowlist differs from its fused hits")
        if tuple(decision.fused_rank for decision in self.decisions) != tuple(
            range(1, len(self.decisions) + 1)
        ):
            raise ValueError("shadow allowlist decisions are not contiguous")
        if len({decision.index_document_id for decision in self.decisions}) != len(
            self.decisions
        ):
            raise ValueError("shadow allowlist decisions repeat a candidate")
        allowed_decisions = tuple(
            decision.document_id
            for decision in self.decisions
            if decision.disposition == "allowed"
        )
        if allowed_decisions != self.allowed_document_ids:
            raise ValueError("shadow allowlist decisions differ from the selected prefix")
        contributed_lanes = {
            contribution.lane_id
            for hit in self.hits
            for contribution in hit.contributions
        }
        if self.covered_lane_ids != tuple(sorted(contributed_lanes)):
            raise ValueError("shadow allowlist lane coverage differs from its contributions")
        return self


class DocumentRoutingShadowWork(_FrozenModel):
    lane_count: int = Field(ge=0, le=7)
    lexical_candidate_count: int = Field(ge=0, le=56)
    learned_candidate_count: int = Field(ge=0, le=56)
    fused_candidate_count: int = Field(ge=0, le=112)
    allowed_document_count: int = Field(ge=0, le=8)
    contributing_lane_count: int = Field(ge=0, le=7)
    contributing_method_count: int = Field(ge=0, le=2)
    protected_lexical_count: int = Field(ge=0, le=8)


class DocumentRoutingShadowObservation(_FrozenModel):
    schema_version: Literal["ragi-document-routing-shadow-observation.v1"] = (
        "ragi-document-routing-shadow-observation.v1"
    )
    observation_id: str = Field(min_length=1, max_length=500)
    request_id: str = Field(min_length=1, max_length=500)
    shadow_profile_id: str = Field(min_length=1, max_length=300)
    shadow_profile_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    route_manifest_id: str | None = Field(
        default=None, min_length=1, max_length=500, exclude_if=lambda value: value is None
    )
    route_manifest_digest: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
        exclude_if=lambda value: value is None,
    )
    lexical_index_id: str | None = Field(
        default=None, min_length=1, max_length=500, exclude_if=lambda value: value is None
    )
    learned_index_id: str | None = Field(
        default=None, min_length=1, max_length=500, exclude_if=lambda value: value is None
    )
    learned_index_profile_digest: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
        exclude_if=lambda value: value is None,
    )
    query_plan_id: str = Field(min_length=1, max_length=300)
    query_plan_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    availability: DocumentRoutingShadowAvailability
    outcome: Literal["shadow_ready", "global_only"]
    lanes: tuple[DocumentRoutingShadowLaneObservation, ...] = Field(max_length=7)
    allowlist: DocumentRoutingShadowAllowlist
    query_vector_dispatch: DenseQueryVectorUseObservation | None = None
    query_vector_reuse: DenseQueryVectorUseObservation | None = None
    work: DocumentRoutingShadowWork
    failure_code: DocumentRoutingShadowFailureCode | None = None

    @model_validator(mode="after")
    def _outcome_is_closed(self) -> DocumentRoutingShadowObservation:
        if self.outcome == "shadow_ready":
            if (
                self.availability != DocumentRoutingShadowAvailability.ready
                or self.route_manifest_id is None
                or self.route_manifest_digest is None
                or self.lexical_index_id is None
                or self.learned_index_id is None
                or self.learned_index_profile_digest is None
                or self.query_vector_dispatch is None
                or self.query_vector_reuse is None
                or self.failure_code is not None
                or not self.lanes
            ):
                raise ValueError("ready shadow observation lacks successful route work")
        elif (
            self.availability
            not in {
                DocumentRoutingShadowAvailability.missing,
                DocumentRoutingShadowAvailability.indexing,
            }
            or self.query_vector_dispatch is not None
            or self.query_vector_reuse is not None
            or self.failure_code is None
            or self.route_manifest_id is not None
            or self.route_manifest_digest is not None
            or self.lexical_index_id is not None
            or self.learned_index_id is not None
            or self.learned_index_profile_digest is not None
            or self.lanes
            or self.allowlist.allowed_document_ids
        ):
            raise ValueError("global-only shadow observation contains route work")
        return self


@dataclass(frozen=True, slots=True)
class DocumentRoutingShadowExecution:
    baseline_observation: RetrievalObservation
    observation: DocumentRoutingShadowObservation
    query_vector_batch: DenseQueryVectorBatch | None = None
    query_vector_scope: DenseQueryVectorScope | None = None
    required_access_scope: frozenset[str] | None = None


@dataclass(frozen=True, slots=True)
class _ShadowLane:
    lane_id: str
    query: str
    query_digest: str
    original_query: bool
    obligation_ids: tuple[str, ...]


class DocumentRoutingShadowError(ValueError):
    def __init__(self, failure_code: DocumentRoutingShadowFailureCode) -> None:
        super().__init__(failure_code.value)
        self.failure_code = failure_code


_FAILURE_BY_AVAILABILITY = {
    DocumentRoutingShadowAvailability.missing: (
        DocumentRoutingShadowFailureCode.routing_index_missing
    ),
    DocumentRoutingShadowAvailability.indexing: (
        DocumentRoutingShadowFailureCode.routing_index_indexing
    ),
    DocumentRoutingShadowAvailability.stale: (
        DocumentRoutingShadowFailureCode.routing_index_stale
    ),
    DocumentRoutingShadowAvailability.corrupt: (
        DocumentRoutingShadowFailureCode.routing_index_corrupt
    ),
    DocumentRoutingShadowAvailability.deactivated: (
        DocumentRoutingShadowFailureCode.routing_index_deactivated
    ),
    DocumentRoutingShadowAvailability.unauthenticated: (
        DocumentRoutingShadowFailureCode.routing_index_unauthenticated
    ),
    DocumentRoutingShadowAvailability.access_mismatch: (
        DocumentRoutingShadowFailureCode.routing_index_access_mismatch
    ),
    DocumentRoutingShadowAvailability.cancelled: (
        DocumentRoutingShadowFailureCode.routing_cancelled
    ),
}


def execute_document_routing_shadow(
    *,
    baseline_observation: RetrievalObservation,
    request_id: str,
    query_plan: RetrievalQueryPlan,
    partition: DocumentRoutingIndexPartition | None,
    dense_index: InMemoryLearnedDenseIndex | None,
    provider: EmbeddingProvider | None,
    required_access_scope: frozenset[str],
    cancellation_domain_id: str,
    cancellation: threading.Event,
    generation_id: str | None = None,
    availability: DocumentRoutingShadowAvailability = (
        DocumentRoutingShadowAvailability.ready
    ),
    profile: DocumentRoutingShadowProfile = RAGI_DOCUMENT_ROUTING_SHADOW_PHASE3,
) -> DocumentRoutingShadowExecution:
    """Run route observations beside, and never through, the baseline result."""

    validated_query_plan = _validated_query_plan(query_plan)
    if availability != DocumentRoutingShadowAvailability.ready:
        failure = _FAILURE_BY_AVAILABILITY[availability]
        if availability not in {
            DocumentRoutingShadowAvailability.missing,
            DocumentRoutingShadowAvailability.indexing,
        }:
            raise DocumentRoutingShadowError(failure)
        resolved_generation_id = (
            partition.manifest.generation_id if partition is not None else generation_id
        )
        if resolved_generation_id is None or not resolved_generation_id.strip():
            raise DocumentRoutingShadowError(
                DocumentRoutingShadowFailureCode.routing_generation_mismatch
            )
        return DocumentRoutingShadowExecution(
            baseline_observation=baseline_observation,
            observation=_global_only_observation(
                request_id=request_id,
                query_plan=validated_query_plan,
                generation_id=resolved_generation_id,
                required_access_scope=required_access_scope,
                availability=availability,
                failure=failure,
                profile=profile,
            ),
            required_access_scope=required_access_scope,
        )
    if partition is None or dense_index is None or provider is None:
        raise DocumentRoutingShadowError(
            DocumentRoutingShadowFailureCode.routing_index_missing
        )
    shadow_lanes = _validate_static_inputs(
        query_plan=validated_query_plan,
        partition=partition,
        dense_index=dense_index,
        required_access_scope=required_access_scope,
        profile=profile,
    )
    if cancellation.is_set():
        raise DocumentRoutingShadowError(
            DocumentRoutingShadowFailureCode.routing_cancelled
        )

    dense_lanes = tuple(
        DenseQueryLane(lane_id=lane.lane_id, query=lane.query) for lane in shadow_lanes
    )
    scope = create_dense_query_vector_scope(
        request_id=request_id,
        generation_id=partition.manifest.generation_id,
        access_domain_digest=partition.manifest.access_domain_digest,
        access_scope=required_access_scope,
        cancellation_domain_id=cancellation_domain_id,
    )
    query_batch, dispatch = prepare_dense_query_vector_batch(
        queries=dense_lanes,
        scope=scope,
        model_profile=dense_index.model_profile,
        provider=provider,
        cancellation=cancellation,
    )
    if cancellation.is_set():
        raise DocumentRoutingShadowError(
            DocumentRoutingShadowFailureCode.routing_cancelled
        )
    all_document_ids = frozenset(
        document.document_id for document in partition.lexical_index.documents
    )
    dense_wave = dense_index.search_many_reusing_query_vectors(
        queries=dense_lanes,
        query_vector_batch=query_batch,
        query_vector_scope=scope,
        allowed_document_ids=all_document_ids,
        required_access_scope=required_access_scope,
        top_k=profile.candidates_per_lane_per_method,
        cancellation=cancellation,
    )
    if cancellation.is_set():
        raise DocumentRoutingShadowError(
            DocumentRoutingShadowFailureCode.routing_cancelled
        )
    lexical_hits = {
        lane.lane_id: partition.lexical_index.search(
            lane.query,
            top_k=profile.candidates_per_lane_per_method,
        )
        for lane in shadow_lanes
    }
    documents = {
        document.index_document_id: document
        for document in partition.lexical_index.documents
    }
    fused = fuse_learned_retrieval_wave(
        lexical_hits_by_lane=lexical_hits,
        dense_observations=dense_wave.lanes,
        documents_by_index_id=documents,
        profile=profile.fusion_profile,
        original_lane_id=shadow_lanes[0].lane_id,
    )
    if cancellation.is_set():
        raise DocumentRoutingShadowError(
            DocumentRoutingShadowFailureCode.routing_cancelled
        )
    lanes = tuple(
        DocumentRoutingShadowLaneObservation(
            lane_id=lane.lane_id,
            query_digest=lane.query_digest,
            original_query=lane.original_query,
            obligation_ids=lane.obligation_ids,
            lexical_candidate_ids=fused.lexical_candidate_ids_by_lane[lane.lane_id],
            learned_candidate_ids=fused.dense_candidate_ids_by_lane[lane.lane_id],
        )
        for lane in shadow_lanes
    )
    allowlist = _allowlist(
        partition=partition,
        required_access_scope=required_access_scope,
        hits=fused.hits,
        ranked_candidate_ids=fused.ranked_candidate_ids,
        authorized_lane_ids=frozenset(lane.lane_id for lane in shadow_lanes),
        profile=profile,
    )
    observation = _observation(
        request_id=request_id,
        query_plan=query_plan,
        partition=partition,
        dense_index=dense_index,
        availability=availability,
        outcome="shadow_ready",
        lanes=lanes,
        allowlist=allowlist,
        dispatch=dispatch,
        reuse=dense_wave.query_vector_use,
        failure=None,
        profile=profile,
    )
    return DocumentRoutingShadowExecution(
        baseline_observation=baseline_observation,
        observation=observation,
        query_vector_batch=query_batch,
        query_vector_scope=scope,
        required_access_scope=required_access_scope,
    )


def _validate_static_inputs(
    *,
    query_plan: RetrievalQueryPlan,
    partition: DocumentRoutingIndexPartition,
    dense_index: InMemoryLearnedDenseIndex,
    required_access_scope: frozenset[str],
    profile: DocumentRoutingShadowProfile,
) -> tuple[_ShadowLane, ...]:
    manifest = partition.manifest
    if (
        manifest.route_profile_id != profile.base_route_profile_id
        or manifest.route_profile_digest != profile.base_route_profile_digest
    ):
        raise DocumentRoutingShadowError(
            DocumentRoutingShadowFailureCode.routing_profile_mismatch
        )
    if (
        not query_plan.lanes
        or len(query_plan.lanes) > profile.maximum_query_lanes
    ):
        raise DocumentRoutingShadowError(
            DocumentRoutingShadowFailureCode.routing_query_plan_invalid
        )
    if query_plan.query_digest != text_digest(query_plan.lanes[0].query):
        raise DocumentRoutingShadowError(
            DocumentRoutingShadowFailureCode.routing_query_plan_invalid
        )
    if manifest.access_scope != tuple(sorted(required_access_scope)):
        raise DocumentRoutingShadowError(
            DocumentRoutingShadowFailureCode.routing_index_access_mismatch
        )
    if dense_index.row_map.generation_id != manifest.generation_id:
        raise DocumentRoutingShadowError(
            DocumentRoutingShadowFailureCode.routing_generation_mismatch
        )
    if (
        dense_index.corpus_manifest_digest != manifest.corpus_manifest_digest
        or dense_index.access_domain_digest != manifest.access_domain_digest
    ):
        raise DocumentRoutingShadowError(
            DocumentRoutingShadowFailureCode.routing_corpus_mismatch
        )
    if dense_index.projection_profile.digest != manifest.learned_projection_profile_digest:
        raise DocumentRoutingShadowError(
            DocumentRoutingShadowFailureCode.routing_projection_mismatch
        )
    if tuple(row.index_document_id for row in dense_index.row_map.rows) != (
        manifest.ordered_index_document_ids
    ) or any(
        row.representation_kind != EmbeddingRepresentationKind.document_routing
        for row in dense_index.row_map.rows
    ):
        raise DocumentRoutingShadowError(
            DocumentRoutingShadowFailureCode.routing_learned_index_mismatch
        )
    if (
        tuple(item.representation_id for item in partition.embedding_inputs)
        != manifest.ordered_representation_ids
        or canonical_digest(
            [item.model_dump(mode="json") for item in partition.embedding_inputs]
        )
        != manifest.embedding_input_records_digest
        or canonical_digest(
            [item.source_leaf_ids for item in partition.embedding_inputs]
        )
        != manifest.source_leaf_closure_digest
    ):
        raise DocumentRoutingShadowError(
            DocumentRoutingShadowFailureCode.routing_projection_mismatch
        )
    if (
        dense_index.index_profile.model_profile_digest
        != dense_index.model_profile.digest
        or dense_index.index_profile.projection_profile_digest
        != dense_index.projection_profile.digest
        or dense_index.index_profile.matrix_profile_digest
        != dense_index.matrix_profile.digest
        or dense_index.row_map.index_profile_digest != dense_index.index_profile.digest
    ):
        raise DocumentRoutingShadowError(
            DocumentRoutingShadowFailureCode.routing_learned_index_mismatch
        )
    expected_index_id = "learned-dense-index:" + canonical_digest(
        {
            "generation_id": dense_index.row_map.generation_id,
            "corpus_manifest_digest": dense_index.corpus_manifest_digest,
            "access_domain_digest": dense_index.access_domain_digest,
            "index_profile_digest": dense_index.index_profile.digest,
            "row_map_digest": dense_index.row_map.digest,
        }
    ).removeprefix("sha256:")
    if dense_index.index_id != expected_index_id:
        raise DocumentRoutingShadowError(
            DocumentRoutingShadowFailureCode.routing_learned_index_mismatch
        )
    rebuilt_lexical = LocalIndexDocumentLexicalIndex(
        partition.lexical_index.documents,
        configuration=partition.lexical_index.configuration,
    )
    if not partition.lexical_index.has_same_search_state(rebuilt_lexical):
        raise DocumentRoutingShadowError(
            DocumentRoutingShadowFailureCode.routing_lexical_index_mismatch
        )
    if tuple(
        document.index_document_id for document in partition.lexical_index.documents
    ) != manifest.ordered_index_document_ids:
        raise DocumentRoutingShadowError(
            DocumentRoutingShadowFailureCode.routing_lexical_index_mismatch
        )
    lexical_by_id = {
        document.index_document_id: document
        for document in partition.lexical_index.documents
    }
    rows_by_id = {row.index_document_id: row for row in dense_index.row_map.rows}
    for item in partition.embedding_inputs:
        lexical = lexical_by_id.get(item.input_id)
        row = rows_by_id.get(item.input_id)
        if lexical is None or (
            lexical.generation_id != item.generation_id
            or lexical.document_id != item.document_id
            or lexical.representation_id != item.representation_id
            or lexical.source_leaf_ids != item.source_leaf_ids
            or lexical.source_order != item.source_order
        ):
            raise DocumentRoutingShadowError(
                DocumentRoutingShadowFailureCode.routing_lexical_index_mismatch
            )
        if row is None or (
            row.generation_id != item.generation_id
            or row.document_id != item.document_id
            or row.representation_id != item.representation_id
            or row.source_leaf_ids != item.source_leaf_ids
            or row.access_scope != item.access_scope
            or row.source_order != item.source_order
            or row.projection_text_digest
            != project_embedding_passage(
                source=item,
                projection_profile=dense_index.projection_profile,
                model_profile=dense_index.model_profile,
            ).text_digest
        ):
            raise DocumentRoutingShadowError(
                DocumentRoutingShadowFailureCode.routing_learned_index_mismatch
            )
    return _compile_shadow_lanes(query_plan)


def _validated_query_plan(query_plan: RetrievalQueryPlan) -> RetrievalQueryPlan:
    try:
        return RetrievalQueryPlan.model_validate(query_plan.model_dump(mode="python"))
    except ValueError as exc:
        raise DocumentRoutingShadowError(
            DocumentRoutingShadowFailureCode.routing_query_plan_invalid
        ) from exc


def _compile_shadow_lanes(query_plan: RetrievalQueryPlan) -> tuple[_ShadowLane, ...]:
    lanes = []
    for position, lane in enumerate(query_plan.lanes):
        query_digest = text_digest(lane.query)
        identity = canonical_digest(
            {
                "query_plan_id": query_plan.plan_id,
                "source_lane_id_digest": canonical_digest({"lane_id": lane.lane_id}),
                "position": position,
                "query_digest": query_digest,
                "original_query": lane.original_query,
                "obligation_ids": lane.obligation_ids,
            }
        ).removeprefix("sha256:")[:32]
        lanes.append(
            _ShadowLane(
                lane_id=f"document-routing-shadow-lane:{position}:{identity}",
                query=lane.query,
                query_digest=query_digest,
                original_query=lane.original_query,
                obligation_ids=lane.obligation_ids,
            )
        )
    return tuple(lanes)


def _allowlist(
    *,
    partition: DocumentRoutingIndexPartition,
    required_access_scope: frozenset[str],
    hits: tuple[FusedRetrievalHit, ...],
    ranked_candidate_ids: tuple[str, ...],
    authorized_lane_ids: frozenset[str],
    profile: DocumentRoutingShadowProfile,
) -> DocumentRoutingShadowAllowlist:
    if len(hits) > profile.allowlist_depth:
        raise DocumentRoutingShadowError(
            DocumentRoutingShadowFailureCode.routing_allowlist_invalid
        )
    catalogue = {
        document.representation_id: document
        for document in partition.lexical_index.documents
    }
    rows = {row.representation_id: row for row in partition.embedding_inputs}
    catalogue_by_index_id = {
        document.index_document_id: document
        for document in partition.lexical_index.documents
    }
    if (
        len(ranked_candidate_ids) != len(set(ranked_candidate_ids))
        or any(identity not in catalogue_by_index_id for identity in ranked_candidate_ids)
        or tuple(
            catalogue_by_index_id[identity].document_id
            for identity in ranked_candidate_ids[: len(hits)]
        )
        != tuple(hit.document_id for hit in hits)
    ):
        raise DocumentRoutingShadowError(
            DocumentRoutingShadowFailureCode.routing_allowlist_invalid
        )
    for hit in hits:
        document = catalogue.get(hit.representation_id)
        row = rows.get(hit.representation_id)
        contributed_lanes = {
            contribution.lane_id for contribution in hit.contributions
        }
        if (
            document is None
            or row is None
            or hit.document_id != document.document_id
            or hit.document_id != row.document_id
            or hit.source_leaf_ids != document.source_leaf_ids
            or hit.source_leaf_ids != row.source_leaf_ids
            or hit.source_order != document.source_order
            or hit.source_order != row.source_order
            or frozenset(row.access_scope) != required_access_scope
            or not contributed_lanes
            or not contributed_lanes <= authorized_lane_ids
        ):
            raise DocumentRoutingShadowError(
                DocumentRoutingShadowFailureCode.routing_allowlist_invalid
            )
    return DocumentRoutingShadowAllowlist(
        generation_id=partition.manifest.generation_id,
        access_scope_digest=canonical_digest(
            {"access_scope": tuple(sorted(required_access_scope))}
        ),
        hits=hits,
        decisions=tuple(
            DocumentRoutingShadowAllowlistDecision(
                index_document_id=identity,
                document_id=catalogue_by_index_id[identity].document_id,
                fused_rank=rank,
                disposition=(
                    "allowed" if rank <= len(hits) else "below_allowlist_depth"
                ),
            )
            for rank, identity in enumerate(ranked_candidate_ids, start=1)
        ),
        allowed_document_ids=tuple(hit.document_id for hit in hits),
        covered_lane_ids=tuple(
            sorted(
                {
                    contribution.lane_id
                    for hit in hits
                    for contribution in hit.contributions
                }
            )
        ),
    )


def _global_only_observation(
    *,
    request_id: str,
    query_plan: RetrievalQueryPlan,
    generation_id: str,
    required_access_scope: frozenset[str],
    availability: DocumentRoutingShadowAvailability,
    failure: DocumentRoutingShadowFailureCode,
    profile: DocumentRoutingShadowProfile,
) -> DocumentRoutingShadowObservation:
    allowlist = DocumentRoutingShadowAllowlist(
        generation_id=generation_id,
        access_scope_digest=canonical_digest(
            {"access_scope": tuple(sorted(required_access_scope))}
        ),
        hits=(),
        decisions=(),
        allowed_document_ids=(),
        covered_lane_ids=(),
    )
    work = DocumentRoutingShadowWork(
        lane_count=0,
        lexical_candidate_count=0,
        learned_candidate_count=0,
        fused_candidate_count=0,
        allowed_document_count=0,
        contributing_lane_count=0,
        contributing_method_count=0,
        protected_lexical_count=0,
    )
    query_plan_digest = canonical_digest(query_plan.model_dump(mode="json"))
    data = {
        "request_id": request_id,
        "shadow_profile_id": profile.profile_id,
        "shadow_profile_digest": profile.digest,
        "route_manifest_id": None,
        "route_manifest_digest": None,
        "lexical_index_id": None,
        "learned_index_id": None,
        "learned_index_profile_digest": None,
        "query_plan_id": query_plan.plan_id,
        "query_plan_digest": query_plan_digest,
        "availability": availability.value,
        "outcome": "global_only",
        "lanes": (),
        "allowlist": allowlist.model_dump(mode="json"),
        "query_vector_dispatch": None,
        "query_vector_reuse": None,
        "work": work.model_dump(mode="json"),
        "failure_code": failure.value,
    }
    digest = canonical_digest(
        {
            "schema_version": "ragi-document-routing-shadow-observation.v1",
            **data,
        }
    )
    return DocumentRoutingShadowObservation(
        observation_id="document-routing-shadow:" + digest.removeprefix("sha256:"),
        request_id=request_id,
        shadow_profile_id=profile.profile_id,
        shadow_profile_digest=profile.digest,
        query_plan_id=query_plan.plan_id,
        query_plan_digest=query_plan_digest,
        availability=availability,
        outcome="global_only",
        lanes=(),
        allowlist=allowlist,
        query_vector_dispatch=None,
        query_vector_reuse=None,
        work=work,
        failure_code=failure,
    )


def _observation(
    *,
    request_id: str,
    query_plan: RetrievalQueryPlan,
    partition: DocumentRoutingIndexPartition,
    dense_index: InMemoryLearnedDenseIndex,
    availability: DocumentRoutingShadowAvailability,
    outcome: Literal["shadow_ready", "global_only"],
    lanes: tuple[DocumentRoutingShadowLaneObservation, ...],
    allowlist: DocumentRoutingShadowAllowlist,
    dispatch: DenseQueryVectorUseObservation | None,
    reuse: DenseQueryVectorUseObservation | None,
    failure: DocumentRoutingShadowFailureCode | None,
    profile: DocumentRoutingShadowProfile,
) -> DocumentRoutingShadowObservation:
    work = DocumentRoutingShadowWork(
        lane_count=len(lanes),
        lexical_candidate_count=sum(len(lane.lexical_candidate_ids) for lane in lanes),
        learned_candidate_count=sum(len(lane.learned_candidate_ids) for lane in lanes),
        fused_candidate_count=len(allowlist.decisions),
        allowed_document_count=len(allowlist.allowed_document_ids),
        contributing_lane_count=len(allowlist.covered_lane_ids),
        contributing_method_count=len(
            {
                contribution.method
                for hit in allowlist.hits
                for contribution in hit.contributions
            }
        ),
        protected_lexical_count=sum(
            hit.protected_lexical for hit in allowlist.hits
        ),
    )
    data = {
        "request_id": request_id,
        "shadow_profile_id": profile.profile_id,
        "shadow_profile_digest": profile.digest,
        "route_manifest_id": partition.manifest.manifest_id,
        "route_manifest_digest": partition.manifest.manifest_digest,
        "lexical_index_id": partition.lexical_index.receipt.receipt_id,
        "learned_index_id": dense_index.index_id,
        "learned_index_profile_digest": dense_index.index_profile.digest,
        "query_plan_id": query_plan.plan_id,
        "query_plan_digest": canonical_digest(query_plan.model_dump(mode="json")),
        "availability": availability,
        "outcome": outcome,
        "lanes": lanes,
        "allowlist": allowlist,
        "query_vector_dispatch": dispatch,
        "query_vector_reuse": reuse,
        "work": work,
        "failure_code": failure,
    }
    digest = canonical_digest(
        {
            "schema_version": "ragi-document-routing-shadow-observation.v1",
            **{
                **data,
                "availability": availability.value,
                "lanes": tuple(lane.model_dump(mode="json") for lane in lanes),
                "allowlist": allowlist.model_dump(mode="json"),
                "query_vector_dispatch": (
                    dispatch.model_dump(mode="json") if dispatch is not None else None
                ),
                "query_vector_reuse": (
                    reuse.model_dump(mode="json") if reuse is not None else None
                ),
                "work": work.model_dump(mode="json"),
                "failure_code": failure.value if failure is not None else None,
            },
        }
    )
    return DocumentRoutingShadowObservation(
        observation_id="document-routing-shadow:" + digest.removeprefix("sha256:"),
        request_id=request_id,
        shadow_profile_id=profile.profile_id,
        shadow_profile_digest=profile.digest,
        route_manifest_id=partition.manifest.manifest_id,
        route_manifest_digest=partition.manifest.manifest_digest,
        lexical_index_id=partition.lexical_index.receipt.receipt_id,
        learned_index_id=dense_index.index_id,
        learned_index_profile_digest=dense_index.index_profile.digest,
        query_plan_id=query_plan.plan_id,
        query_plan_digest=canonical_digest(query_plan.model_dump(mode="json")),
        availability=availability,
        outcome=outcome,
        lanes=lanes,
        allowlist=allowlist,
        query_vector_dispatch=dispatch,
        query_vector_reuse=reuse,
        work=work,
        failure_code=failure,
    )


__all__ = [
    "DOCUMENT_ROUTING_SHADOW_FUSION",
    "RAGI_DOCUMENT_ROUTING_SHADOW_PHASE3",
    "DocumentRoutingShadowAvailability",
    "DocumentRoutingShadowError",
    "DocumentRoutingShadowExecution",
    "DocumentRoutingShadowFailureCode",
    "DocumentRoutingShadowObservation",
    "DocumentRoutingShadowProfile",
    "execute_document_routing_shadow",
]
