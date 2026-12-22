"""Provider-independent in-memory learned dense retrieval walking skeleton."""

from __future__ import annotations

import math
import threading
import time
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Literal

import numpy as np

from super_rag.retrieval.contracts import canonical_digest, text_digest
from super_rag.retrieval.dense_matrix_validation import validate_normalized_dense_matrix
from super_rag.retrieval.learned_retrieval_contracts import (
    DenseIndexMatrixProfile,
    DenseIndexProfile,
    DenseIndexRow,
    DenseIndexRowMap,
    DenseLaneObservation,
    DenseQueryVector,
    DenseQueryVectorBatch,
    DenseQueryVectorNonReuseReason,
    DenseQueryVectorScope,
    DenseQueryVectorSearchWave,
    DenseQueryVectorUseObservation,
    DenseSearchHit,
    EmbeddingBatchItem,
    EmbeddingBatchRequest,
    EmbeddingBatchResult,
    EmbeddingModelProfile,
    EmbeddingNormalization,
    EmbeddingProjectedText,
    EmbeddingProjectionInput,
    EmbeddingProjectionProfile,
    EmbeddingProvider,
    EmbeddingProviderReadiness,
    EmbeddingReadinessState,
    EmbeddingVector,
    LearnedRetrievalFailureCode,
    LocalEmbeddingCallReceipt,
    LocalSourceDisclosure,
    project_embedding_passage,
    project_embedding_query,
)

_DENSE_SEARCH_BATCH_BYTES = 32 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class DenseQueryLane:
    """One already-planned query lane; this component does no semantic rewriting."""

    lane_id: str
    query: str

    def __post_init__(self) -> None:
        if not self.lane_id or not self.query or self.query != self.query.strip():
            raise ValueError("dense query lane requires a non-empty identity and trimmed query")


class DenseQueryVectorReuseError(ValueError):
    """Fail-closed rejection carrying only the content-safe reuse observation."""

    def __init__(self, observation: DenseQueryVectorUseObservation) -> None:
        self.observation = observation
        super().__init__(
            "query-vector reuse rejected: "
            f"{observation.non_reuse_reason.value if observation.non_reuse_reason else 'unknown'}"
        )


def create_dense_query_vector_scope(
    *,
    request_id: str,
    generation_id: str,
    access_domain_digest: str,
    access_scope: frozenset[str],
    cancellation_domain_id: str,
) -> DenseQueryVectorScope:
    """Close reusable vectors over one exact request authorization domain."""

    if not access_scope:
        raise ValueError("dense query-vector scope requires a non-empty access scope")
    return DenseQueryVectorScope(
        request_id=request_id,
        generation_id=generation_id,
        access_domain_digest=access_domain_digest,
        access_scope_digest=_access_scope_digest(access_scope),
        cancellation_domain_id=cancellation_domain_id,
    )


def prepare_dense_query_vector_batch(
    *,
    queries: tuple[DenseQueryLane, ...],
    scope: DenseQueryVectorScope,
    model_profile: EmbeddingModelProfile,
    provider: EmbeddingProvider,
    cancellation: threading.Event,
) -> tuple[DenseQueryVectorBatch, DenseQueryVectorUseObservation]:
    """Dispatch one deduplicated request and return request-bound reusable vectors."""

    _validate_query_lanes(queries)
    if cancellation.is_set():
        raise ValueError("dense query-vector preparation was cancelled before dispatch")
    unique: dict[str, DenseQueryLane] = {}
    for lane in queries:
        unique.setdefault(_query_digest(lane.query), lane)
    projected = tuple(
        project_embedding_query(
            query=lane.query,
            lane_id=lane.lane_id,
            model_profile=model_profile,
        ).model_copy(
            update={
                "input_id": f"query-vector:{query_digest}",
                "lane_id": f"query-vector:{query_digest}",
            }
        )
        for query_digest, lane in unique.items()
    )
    request = EmbeddingBatchRequest(
        request_id="query-embedding:"
        + canonical_digest(
            {
                "scope_digest": scope.digest,
                "query_digests": tuple(unique),
                "model_profile_digest": model_profile.digest,
                "query_instruction_digest": text_digest(model_profile.query_instruction),
            }
        ).removeprefix("sha256:"),
        purpose="query",
        model_profile_digest=model_profile.digest,
        items=tuple(
            EmbeddingBatchItem(
                input_id=item.input_id,
                text=item.text,
                text_digest=item.text_digest,
            )
            for item in projected
        ),
    )
    result = provider.embed(request, profile=model_profile, cancellation=cancellation)
    _validate_embedding_result(result, request=request, profile=model_profile)
    by_input_id = {item.input_id: item for item in result.vectors}
    vectors = tuple(
        DenseQueryVector(
            query_digest=query_digest,
            projected_text_digest=text.text_digest,
            vector=by_input_id[text.input_id],
        )
        for query_digest, text in zip(unique, projected, strict=True)
    )
    payload = {
        "schema_version": "ragi-dense-query-vector-batch.v1",
        "scope": scope.model_dump(mode="json"),
        "model_profile_digest": model_profile.digest,
        "query_instruction_digest": text_digest(model_profile.query_instruction),
        "dimensions": model_profile.output_dimensions,
        "normalization": model_profile.normalization.value,
        "vectors": tuple(item.model_dump(mode="json") for item in vectors),
        "provider_result_digest": result.digest,
    }
    batch = DenseQueryVectorBatch(
        batch_id="dense-query-vector-batch:"
        + canonical_digest(payload).removeprefix("sha256:"),
        scope=scope,
        model_profile_digest=model_profile.digest,
        query_instruction_digest=text_digest(model_profile.query_instruction),
        dimensions=model_profile.output_dimensions,
        normalization=model_profile.normalization,
        vectors=vectors,
        provider_result_digest=result.digest,
    )
    observation = _query_vector_use_observation(
        batch=batch,
        request_id=scope.request_id,
        index_id=None,
        query_digests=tuple(unique),
        outcome="provider_dispatch",
        reason=None,
    )
    return batch, observation


def assess_dense_query_vector_reuse(
    *,
    batch: DenseQueryVectorBatch,
    scope: DenseQueryVectorScope,
    queries: tuple[DenseQueryLane, ...],
    model_profile: EmbeddingModelProfile,
    index_id: str,
    cancellation: threading.Event,
    model_profile_digest: str | None = None,
    query_instruction_digest: str | None = None,
    dimensions: int | None = None,
    normalization: str | None = None,
    generation_id: str | None = None,
    access_domain_digest: str | None = None,
    access_scope_digest: str | None = None,
) -> DenseQueryVectorUseObservation:
    """Classify compatibility without provider work or raw-content telemetry."""

    _validate_query_lanes(queries)
    expected_model = model_profile_digest or model_profile.digest
    expected_instruction = query_instruction_digest or text_digest(
        model_profile.query_instruction
    )
    expected_dimensions = dimensions or model_profile.output_dimensions
    expected_normalization = normalization or model_profile.normalization.value
    expected_generation = generation_id or scope.generation_id
    expected_access_domain = access_domain_digest or scope.access_domain_digest
    expected_access_scope = access_scope_digest or scope.access_scope_digest
    reason: DenseQueryVectorNonReuseReason | None = None
    if batch.scope.request_id != scope.request_id:
        reason = DenseQueryVectorNonReuseReason.request_mismatch
    elif (
        batch.scope.generation_id != scope.generation_id
        or scope.generation_id != expected_generation
    ):
        reason = DenseQueryVectorNonReuseReason.generation_mismatch
    elif (
        batch.scope.access_domain_digest != scope.access_domain_digest
        or scope.access_domain_digest != expected_access_domain
    ):
        reason = DenseQueryVectorNonReuseReason.access_domain_mismatch
    elif (
        batch.scope.access_scope_digest != scope.access_scope_digest
        or scope.access_scope_digest != expected_access_scope
    ):
        reason = DenseQueryVectorNonReuseReason.access_scope_mismatch
    elif batch.model_profile_digest != expected_model:
        reason = DenseQueryVectorNonReuseReason.model_profile_mismatch
    elif batch.query_instruction_digest != expected_instruction:
        reason = DenseQueryVectorNonReuseReason.query_instruction_mismatch
    elif batch.dimensions != expected_dimensions:
        reason = DenseQueryVectorNonReuseReason.dimensions_mismatch
    elif batch.normalization.value != expected_normalization:
        reason = DenseQueryVectorNonReuseReason.normalization_mismatch
    elif batch.scope.cancellation_domain_id != scope.cancellation_domain_id:
        reason = DenseQueryVectorNonReuseReason.cancellation_domain_mismatch
    elif cancellation.is_set():
        reason = DenseQueryVectorNonReuseReason.cancelled
    requested_query_digests = tuple(dict.fromkeys(_query_digest(item.query) for item in queries))
    available_query_digests = {item.query_digest for item in batch.vectors}
    if reason is None and set(requested_query_digests) - available_query_digests:
        reason = DenseQueryVectorNonReuseReason.query_not_present
    return _query_vector_use_observation(
        batch=batch,
        request_id=scope.request_id,
        index_id=index_id,
        query_digests=requested_query_digests,
        outcome="rejected" if reason is not None else "reused",
        reason=reason,
    )


class RecordedEmbeddingProvider:
    """Deterministic provider double that still emits production-shaped receipts."""

    def __init__(
        self,
        profile: EmbeddingModelProfile,
        *,
        vectors_by_text_digest: Mapping[str, tuple[float, ...]],
    ) -> None:
        self.profile = profile
        self.vectors_by_text_digest = MappingProxyType(dict(vectors_by_text_digest))
        self._call_receipts: list[LocalEmbeddingCallReceipt] = []

    @property
    def call_receipts(self) -> tuple[LocalEmbeddingCallReceipt, ...]:
        return tuple(self._call_receipts)

    def readiness(self, profile: EmbeddingModelProfile) -> EmbeddingProviderReadiness:
        if profile.digest != self.profile.digest:
            return EmbeddingProviderReadiness(
                provider=profile.provider,
                state=EmbeddingReadinessState.not_ready,
                model_profile_digest=profile.digest,
                reason_code=LearnedRetrievalFailureCode.model_manifest_mismatch,
            )
        return EmbeddingProviderReadiness(
            provider=profile.provider,
            state=EmbeddingReadinessState.ready,
            model_profile_digest=profile.digest,
            observed_provider_runtime_version=profile.admitted_provider_runtime_version,
            admitted_model_manifest_digest=profile.model_manifest_digest,
            dimensions=profile.output_dimensions,
        )

    def embed(
        self,
        request: EmbeddingBatchRequest,
        *,
        profile: EmbeddingModelProfile,
        cancellation: threading.Event,
    ) -> EmbeddingBatchResult:
        if profile.digest != self.profile.digest or request.model_profile_digest != profile.digest:
            raise ValueError("recorded embedding provider profile differs")
        if cancellation.is_set():
            raise RuntimeError("recorded embedding request cancelled")
        started_at = datetime.now(UTC)
        vectors: list[EmbeddingVector] = []
        for item in request.items:
            values = self.vectors_by_text_digest.get(item.text_digest)
            if values is None:
                raise ValueError("recorded embedding vector is missing")
            array = np.asarray(values, dtype=np.float64)
            if array.shape != (profile.output_dimensions,) or not bool(np.isfinite(array).all()):
                raise ValueError("recorded embedding vector has an invalid shape or value")
            norm = float(np.linalg.vector_norm(array))
            if norm <= 0.0:
                raise ValueError("recorded embedding vector has zero norm")
            normalized = np.asarray(array / norm, dtype="<f4")
            final_norm = float(np.linalg.vector_norm(normalized.astype(np.float64)))
            normalized = np.asarray(normalized / final_norm, dtype="<f4")
            values_tuple = tuple(float(value) for value in normalized)
            vectors.append(
                EmbeddingVector(
                    input_id=item.input_id,
                    values=values_tuple,
                    dimensions=profile.output_dimensions,
                    norm=math.sqrt(math.fsum(value * value for value in values_tuple)),
                    normalization=EmbeddingNormalization.l2,
                )
            )
        material = {
            "request_id": request.request_id,
            "model_profile_digest": profile.digest,
            "vectors": [item.model_dump(mode="json") for item in vectors],
        }
        result = EmbeddingBatchResult(
            request_id=request.request_id,
            model_profile_digest=profile.digest,
            vectors=tuple(vectors),
            provider_result_digest=canonical_digest(material),
        )
        disclosures = (
            ()
            if request.purpose == "query"
            else tuple(
                LocalSourceDisclosure(
                    input_id=item.input_id,
                    document_ids=item.source_document_ids,
                    source_artifact_ids=item.source_artifact_ids,
                    source_character_count=len(item.text),
                    transmitted_character_count=len(item.text),
                    source_text_digest=item.text_digest,
                    transmitted_text_digest=item.text_digest,
                )
                for item in request.items
            )
        )
        self._call_receipts.append(
            LocalEmbeddingCallReceipt(
                call_id=f"recorded-embedding-call:{len(self._call_receipts) + 1}",
                request_id=request.request_id,
                purpose=request.purpose,
                provider=profile.provider,
                model_profile_digest=profile.digest,
                provider_dispatch_state="completed",
                input_ids=tuple(item.input_id for item in request.items),
                input_digest=request.digest,
                output_digest=result.digest,
                disclosures=disclosures,
                started_at=started_at,
                completed_at=datetime.now(UTC),
            )
        )
        return result


class InMemoryLearnedDenseIndex:
    """Immutable exhaustive cosine index used to qualify learned retrieval behavior."""

    def __init__(
        self,
        *,
        index_id: str,
        model_profile: EmbeddingModelProfile,
        projection_profile: EmbeddingProjectionProfile,
        matrix_profile: DenseIndexMatrixProfile,
        index_profile: DenseIndexProfile,
        corpus_manifest_digest: str,
        access_domain_digest: str,
        row_map: DenseIndexRowMap,
        matrix: np.ndarray,
    ) -> None:
        self.index_id = index_id
        self.model_profile = model_profile
        self.projection_profile = projection_profile
        self.matrix_profile = matrix_profile
        self.index_profile = index_profile
        self.corpus_manifest_digest = corpus_manifest_digest
        self.access_domain_digest = access_domain_digest
        self.row_map = row_map
        matrix.setflags(write=False)
        self.matrix = matrix

    @classmethod
    def build(
        cls,
        *,
        inputs: tuple[EmbeddingProjectionInput, ...],
        model_profile: EmbeddingModelProfile,
        projection_profile: EmbeddingProjectionProfile,
        matrix_profile: DenseIndexMatrixProfile,
        index_profile: DenseIndexProfile,
        corpus_manifest_digest: str,
        access_domain_digest: str,
        provider: EmbeddingProvider,
        cancellation: threading.Event,
    ) -> InMemoryLearnedDenseIndex:
        _validate_profiles(model_profile, projection_profile, matrix_profile, index_profile)
        if not inputs:
            raise ValueError("learned dense index requires at least one input")
        if len(inputs) > matrix_profile.maximum_rows:
            raise ValueError("learned dense index exceeds its row ceiling")
        generations = {item.generation_id for item in inputs}
        input_ids = tuple(item.input_id for item in inputs)
        if len(generations) != 1 or len(input_ids) != len(set(input_ids)):
            raise ValueError("learned dense inputs must form one unique generation partition")
        projected = tuple(
            project_embedding_passage(
                source=item,
                projection_profile=projection_profile,
                model_profile=model_profile,
            )
            for item in inputs
        )
        batches: list[EmbeddingVector] = []
        for offset in range(0, len(inputs), index_profile.build_batch_size):
            source_batch = inputs[offset : offset + index_profile.build_batch_size]
            text_batch = projected[offset : offset + index_profile.build_batch_size]
            request = EmbeddingBatchRequest(
                request_id=f"passage-embedding:{offset // index_profile.build_batch_size + 1}",
                purpose="passage",
                model_profile_digest=model_profile.digest,
                items=tuple(
                    EmbeddingBatchItem(
                        input_id=text.input_id,
                        text=text.text,
                        text_digest=text.text_digest,
                        source_document_ids=(source.document_id,),
                        source_artifact_ids=source.source_leaf_ids,
                    )
                    for source, text in zip(source_batch, text_batch, strict=True)
                ),
            )
            result = provider.embed(request, profile=model_profile, cancellation=cancellation)
            _validate_embedding_result(result, request=request, profile=model_profile)
            batches.extend(result.vectors)
        by_id = {item.input_id: item for item in batches}
        if set(by_id) != set(input_ids):
            raise ValueError("embedding result does not close the dense input partition")
        matrix = np.asarray([by_id[item].values for item in input_ids], dtype="<f4")
        validate_normalized_dense_matrix(
            matrix,
            dimensions=matrix_profile.dimensions,
            maximum_matrix_bytes=matrix_profile.maximum_matrix_bytes,
            norm_tolerance=matrix_profile.norm_tolerance,
        )
        rows = tuple(
            DenseIndexRow(
                row_index=index,
                index_document_id=source.input_id,
                generation_id=source.generation_id,
                document_id=source.document_id,
                representation_id=source.representation_id,
                representation_kind=source.representation_kind,
                projection_text_digest=text.text_digest,
                source_leaf_ids=source.source_leaf_ids,
                access_scope=source.access_scope,
                source_order=source.source_order,
            )
            for index, (source, text) in enumerate(zip(inputs, projected, strict=True))
        )
        row_map = DenseIndexRowMap(
            generation_id=next(iter(generations)),
            index_profile_digest=index_profile.digest,
            rows=rows,
        )
        index_id = "learned-dense-index:" + canonical_digest(
            {
                "generation_id": row_map.generation_id,
                "corpus_manifest_digest": corpus_manifest_digest,
                "access_domain_digest": access_domain_digest,
                "index_profile_digest": index_profile.digest,
                "row_map_digest": row_map.digest,
            }
        ).removeprefix("sha256:")
        return cls(
            index_id=index_id,
            model_profile=model_profile,
            projection_profile=projection_profile,
            matrix_profile=matrix_profile,
            index_profile=index_profile,
            corpus_manifest_digest=corpus_manifest_digest,
            access_domain_digest=access_domain_digest,
            row_map=row_map,
            matrix=matrix,
        )

    def search_many(
        self,
        *,
        queries: tuple[DenseQueryLane, ...],
        allowed_document_ids: frozenset[str],
        allowed_document_ids_by_lane: Mapping[str, frozenset[str]] | None = None,
        required_access_scope: frozenset[str],
        top_k: int,
        provider: EmbeddingProvider,
        cancellation: threading.Event,
    ) -> tuple[DenseLaneObservation, ...]:
        _validate_search_request(queries, top_k=top_k)
        lane_ids = tuple(item.lane_id for item in queries)
        projected = tuple(
            project_embedding_query(
                query=item.query,
                lane_id=item.lane_id,
                model_profile=self.model_profile,
            )
            for item in queries
        )
        request = EmbeddingBatchRequest(
            request_id="query-embedding:"
            + canonical_digest(
                {"lanes": lane_ids, "queries": [item.query for item in queries]}
            ).removeprefix("sha256:"),
            purpose="query",
            model_profile_digest=self.model_profile.digest,
            items=tuple(
                EmbeddingBatchItem(
                    input_id=item.input_id,
                    text=item.text,
                    text_digest=item.text_digest,
                )
                for item in projected
            ),
        )
        result = provider.embed(request, profile=self.model_profile, cancellation=cancellation)
        _validate_embedding_result(result, request=request, profile=self.model_profile)
        vectors = {item.input_id: item for item in result.vectors}
        return self._search_many_with_vectors(
            queries=queries,
            projected=projected,
            vectors=vectors,
            allowed_document_ids=allowed_document_ids,
            allowed_document_ids_by_lane=allowed_document_ids_by_lane,
            required_access_scope=required_access_scope,
            top_k=top_k,
        )

    def search_many_reusing_query_vectors(
        self,
        *,
        queries: tuple[DenseQueryLane, ...],
        query_vector_batch: DenseQueryVectorBatch,
        query_vector_scope: DenseQueryVectorScope,
        allowed_document_ids: frozenset[str],
        allowed_document_ids_by_lane: Mapping[str, frozenset[str]] | None = None,
        required_access_scope: frozenset[str],
        top_k: int,
        cancellation: threading.Event,
    ) -> DenseQueryVectorSearchWave:
        """Search with an authenticated batch and never silently dispatch another one."""

        _validate_search_request(queries, top_k=top_k)
        use = assess_dense_query_vector_reuse(
            batch=query_vector_batch,
            scope=query_vector_scope,
            queries=queries,
            model_profile=self.model_profile,
            index_id=self.index_id,
            cancellation=cancellation,
            generation_id=self.row_map.generation_id,
            access_domain_digest=self.access_domain_digest,
            access_scope_digest=_access_scope_digest(required_access_scope),
        )
        if use.outcome == "rejected":
            raise DenseQueryVectorReuseError(use)
        by_query_digest = {item.query_digest: item.vector for item in query_vector_batch.vectors}
        projected = tuple(
            project_embedding_query(
                query=item.query,
                lane_id=item.lane_id,
                model_profile=self.model_profile,
            )
            for item in queries
        )
        vectors = {
            text.input_id: by_query_digest[_query_digest(lane.query)]
            for lane, text in zip(queries, projected, strict=True)
        }
        lanes = self._search_many_with_vectors(
            queries=queries,
            projected=projected,
            vectors=vectors,
            allowed_document_ids=allowed_document_ids,
            allowed_document_ids_by_lane=allowed_document_ids_by_lane,
            required_access_scope=required_access_scope,
            top_k=top_k,
        )
        return DenseQueryVectorSearchWave(lanes=lanes, query_vector_use=use)

    def _search_many_with_vectors(
        self,
        *,
        queries: tuple[DenseQueryLane, ...],
        projected: tuple[EmbeddingProjectedText, ...],
        vectors: Mapping[str, EmbeddingVector],
        allowed_document_ids: frozenset[str],
        allowed_document_ids_by_lane: Mapping[str, frozenset[str]] | None,
        required_access_scope: frozenset[str],
        top_k: int,
    ) -> tuple[DenseLaneObservation, ...]:
        lane_ids = tuple(item.lane_id for item in queries)
        if allowed_document_ids_by_lane is not None and set(allowed_document_ids_by_lane) != set(
            lane_ids
        ):
            raise ValueError("dense lane authorization map differs from the query wave")
        # Adjacent lanes often search exactly the same documents. Reuse only
        # this wave's last selection. The index and required access scope are
        # fixed here. Different lanes still get independent scores and receipts.
        previous_documents: frozenset[str] | None = None
        eligible_indexes: tuple[int, ...]
        eligible_index_array: np.ndarray
        eligibility_digest: str
        observations: list[DenseLaneObservation] = []
        for lane, text in zip(queries, projected, strict=True):
            started = time.perf_counter()
            lane_documents = (
                allowed_document_ids_by_lane[lane.lane_id]
                if allowed_document_ids_by_lane is not None
                else allowed_document_ids
            )
            if lane_documents - allowed_document_ids:
                raise ValueError("dense lane scope exceeds the authorized request domain")
            if previous_documents != lane_documents:
                eligible_indexes = tuple(
                    row.row_index
                    for row in self.row_map.rows
                    if row.document_id in lane_documents
                    and frozenset(row.access_scope) == required_access_scope
                )
                eligible_index_array = np.fromiter(eligible_indexes, dtype=np.intp)
                eligibility_digest = canonical_digest(
                    {
                        "index_id": self.index_id,
                        "allowed_document_ids": sorted(lane_documents),
                        "required_access_scope": sorted(required_access_scope),
                        "eligible_index_document_ids": [
                            self.row_map.rows[index].index_document_id for index in eligible_indexes
                        ],
                    }
                )
                previous_documents = lane_documents
            query_vector = np.asarray(vectors[text.input_id].values, dtype="<f4")
            score_values = _score_eligible_rows(
                matrix=self.matrix,
                eligible_indexes=eligible_index_array,
                all_rows_eligible=len(eligible_indexes) == len(self.row_map.rows),
                query_vector=query_vector,
            )
            result_depth = min(top_k, len(eligible_indexes))
            if result_depth == len(eligible_indexes):
                candidate_positions = np.arange(len(eligible_indexes), dtype=np.intp)
            else:
                threshold_position = len(eligible_indexes) - result_depth
                threshold = np.partition(score_values, threshold_position)[threshold_position]
                # Retain the complete boundary tie before applying the stable source-order
                # tiebreak. This preserves the exhaustive scorer's deterministic ranking.
                candidate_positions = np.flatnonzero(score_values >= threshold)
            scored = sorted(
                (
                    (
                        float(score_values[position]),
                        self.row_map.rows[eligible_indexes[int(position)]],
                    )
                    for position in candidate_positions
                ),
                key=lambda item: (-item[0], item[1].source_order, item[1].index_document_id),
            )
            duration_ms = max(0.0, (time.perf_counter() - started) * 1_000.0)
            query_digest = canonical_digest({"lane_id": lane.lane_id, "query": lane.query})
            hits = tuple(
                DenseSearchHit(
                    candidate_id="learned-dense-candidate:"
                    + canonical_digest(
                        {
                            "index_id": self.index_id,
                            "lane_id": lane.lane_id,
                            "index_document_id": row.index_document_id,
                        }
                    ).removeprefix("sha256:"),
                    lane_id=lane.lane_id,
                    query_digest=query_digest,
                    native_score=score,
                    native_rank=rank,
                    index_id=self.index_id,
                    model_profile_digest=self.model_profile.digest,
                    index_document_id=row.index_document_id,
                    document_id=row.document_id,
                    representation_id=row.representation_id,
                    source_leaf_ids=row.source_leaf_ids,
                    access_scope=row.access_scope,
                    duration_ms=duration_ms,
                )
                for rank, (score, row) in enumerate(scored[:top_k], start=1)
            )
            search_cache_key = canonical_digest(
                {
                    "index_id": self.index_id,
                    "query_digest": query_digest,
                    "eligibility_digest": eligibility_digest,
                    "requested_depth": top_k,
                }
            )
            observations.append(
                DenseLaneObservation(
                    observation_id="dense-observation:" + search_cache_key.removeprefix("sha256:"),
                    lane_id=lane.lane_id,
                    query_digest=query_digest,
                    index_id=self.index_id,
                    model_profile_digest=self.model_profile.digest,
                    eligibility_digest=eligibility_digest,
                    search_cache_key=search_cache_key,
                    requested_depth=top_k,
                    eligible_row_count=len(eligible_indexes),
                    hits=hits,
                    duration_ms=duration_ms,
                )
            )
        return tuple(observations)


def _validate_query_lanes(queries: tuple[DenseQueryLane, ...]) -> None:
    if not queries:
        raise ValueError("dense query-vector work requires at least one query lane")
    lane_ids = tuple(item.lane_id for item in queries)
    if len(lane_ids) != len(set(lane_ids)):
        raise ValueError("dense query-vector work repeats a query lane")


def _score_eligible_rows(
    *,
    matrix: np.ndarray,
    eligible_indexes: np.ndarray,
    all_rows_eligible: bool,
    query_vector: np.ndarray,
) -> np.ndarray:
    if all_rows_eligible:
        return np.asarray(matrix @ query_vector, dtype="<f4")
    scores = np.empty(len(eligible_indexes), dtype="<f4")
    row_bytes = matrix.shape[1] * matrix.dtype.itemsize
    batch_rows = max(1, _DENSE_SEARCH_BATCH_BYTES // row_bytes)
    for offset in range(0, len(eligible_indexes), batch_rows):
        batch_indexes = eligible_indexes[offset : offset + batch_rows]
        scores[offset : offset + len(batch_indexes)] = matrix[batch_indexes] @ query_vector
    return scores


def _validate_search_request(queries: tuple[DenseQueryLane, ...], *, top_k: int) -> None:
    _validate_query_lanes(queries)
    if top_k < 1 or top_k > 10_000:
        raise ValueError("dense search requires bounded query lanes and depth")


def _query_digest(query: str) -> str:
    return canonical_digest({"query": unicodedata.normalize("NFC", query)})


def _access_scope_digest(access_scope: frozenset[str]) -> str:
    return canonical_digest({"access_scope": sorted(access_scope)})


def _query_vector_use_observation(
    *,
    batch: DenseQueryVectorBatch,
    request_id: str,
    index_id: str | None,
    query_digests: tuple[str, ...],
    outcome: Literal["provider_dispatch", "reused", "rejected"],
    reason: DenseQueryVectorNonReuseReason | None,
) -> DenseQueryVectorUseObservation:
    material = {
        "batch_digest": batch.digest,
        "request_id": request_id,
        "index_id": index_id,
        "query_digests": query_digests,
        "outcome": outcome,
        "non_reuse_reason": reason.value if reason is not None else None,
    }
    return DenseQueryVectorUseObservation(
        observation_id="dense-query-vector-use:"
        + canonical_digest(material).removeprefix("sha256:"),
        batch_id=batch.batch_id,
        batch_digest=batch.digest,
        request_id=request_id,
        index_id=index_id,
        query_digests=query_digests,
        outcome=outcome,
        non_reuse_reason=reason,
        provider_dispatch_count=1 if outcome == "provider_dispatch" else 0,
        reuse_count=1 if outcome == "reused" else 0,
    )


def _validate_profiles(
    model: EmbeddingModelProfile,
    projection: EmbeddingProjectionProfile,
    matrix: DenseIndexMatrixProfile,
    index: DenseIndexProfile,
) -> None:
    if index.model_profile_digest != model.digest:
        raise ValueError("dense index profile does not bind the embedding model")
    if index.projection_profile_digest != projection.digest:
        raise ValueError("dense index profile does not bind the projection profile")
    if index.matrix_profile_digest != matrix.digest:
        raise ValueError("dense index profile does not bind the matrix profile")
    if model.output_dimensions != matrix.dimensions:
        raise ValueError("embedding and dense matrix dimensions differ")
    if model.normalization != matrix.normalization:
        raise ValueError("embedding and dense matrix normalization differ")


def _validate_embedding_result(
    result: EmbeddingBatchResult,
    *,
    request: EmbeddingBatchRequest,
    profile: EmbeddingModelProfile,
) -> None:
    if result.request_id != request.request_id:
        raise ValueError("embedding result belongs to another request")
    if result.model_profile_digest != profile.digest:
        raise ValueError("embedding result belongs to another model profile")
    if tuple(item.input_id for item in result.vectors) != tuple(
        item.input_id for item in request.items
    ):
        raise ValueError("embedding result order or identity differs from its request")
    if any(
        item.dimensions != profile.output_dimensions or item.normalization != profile.normalization
        for item in result.vectors
    ):
        raise ValueError("embedding result shape or normalization differs from its profile")


__all__ = [
    "DenseQueryLane",
    "DenseQueryVectorReuseError",
    "InMemoryLearnedDenseIndex",
    "RecordedEmbeddingProvider",
    "assess_dense_query_vector_reuse",
    "create_dense_query_vector_scope",
    "prepare_dense_query_vector_batch",
]
