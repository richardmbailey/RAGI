"""Typed contracts for local learned retrieval, fusion, and optional reranking.

These records carry identities, bounds, scores, and source closures. They do not admit
evidence and they do not grant a provider permission to access text.
"""

from __future__ import annotations

import ipaddress
import math
import threading
import unicodedata
from datetime import datetime
from enum import StrEnum
from typing import Literal, Protocol
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.contracts import canonical_digest, text_digest
from super_rag.retrieval.contracts.base import SHA256_PATTERN


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class EmbeddingProviderKind(StrEnum):
    ollama = "ollama"


class EmbeddingNormalization(StrEnum):
    l2 = "l2"


class EmbeddingMatrixDType(StrEnum):
    float32_le = "float32_le"


class EmbeddingRepresentationKind(StrEnum):
    document_routing = "document_routing"
    paragraph_child = "paragraph_child"
    paragraph_parent = "paragraph_parent"
    child_and_parent = "child_and_parent"
    structured_table = "structured_table"


class EmbeddingReadinessState(StrEnum):
    unavailable = "unavailable"
    not_ready = "not_ready"
    indexing = "indexing"
    ready = "ready"
    stale = "stale"
    failed = "failed"
    deactivated = "deactivated"


class LearnedRetrievalFailureCode(StrEnum):
    provider_unavailable = "provider_unavailable"
    runtime_version_unaccepted = "runtime_version_unaccepted"
    runtime_behavior_mismatch = "runtime_behavior_mismatch"
    model_unavailable = "model_unavailable"
    model_manifest_mismatch = "model_manifest_mismatch"
    dimensions_mismatch = "dimensions_mismatch"
    malformed_vector = "malformed_vector"
    index_not_ready = "index_not_ready"
    index_stale = "index_stale"
    index_corrupt = "index_corrupt"
    access_scope_mismatch = "access_scope_mismatch"
    timeout = "timeout"
    cancelled = "cancelled"
    budget_exceeded = "budget_exceeded"
    provider_failed = "provider_failed"


class DenseQueryVectorNonReuseReason(StrEnum):
    """Content-safe reason why a prepared query vector cannot serve a search."""

    request_mismatch = "request_mismatch"
    generation_mismatch = "generation_mismatch"
    access_domain_mismatch = "access_domain_mismatch"
    access_scope_mismatch = "access_scope_mismatch"
    model_profile_mismatch = "model_profile_mismatch"
    query_instruction_mismatch = "query_instruction_mismatch"
    dimensions_mismatch = "dimensions_mismatch"
    normalization_mismatch = "normalization_mismatch"
    cancellation_domain_mismatch = "cancellation_domain_mismatch"
    cancelled = "cancelled"
    query_not_present = "query_not_present"


class RetrievalMethod(StrEnum):
    bm25 = "bm25"
    learned_dense = "learned_dense"


class FusionKind(StrEnum):
    none = "none"
    union = "union"
    protected_rrf = "protected_rrf"
    protected_ranked_rrf = "protected_ranked_rrf"
    equal_rrf = "equal_rrf"
    weighted_rrf = "weighted_rrf"


class RerankerKind(StrEnum):
    none = "none"
    provider_backed = "provider_backed"


def _validate_loopback_endpoint(endpoint: str) -> None:
    parsed = urlparse(endpoint)
    if (
        parsed.scheme != "http"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path not in {"", "/"}
        or parsed.hostname is None
    ):
        raise ValueError("embedding endpoint must be a plain loopback HTTP origin")
    host = "127.0.0.1" if parsed.hostname.casefold() == "localhost" else parsed.hostname
    try:
        address = ipaddress.ip_address(host)
        _ = parsed.port
    except ValueError as exc:
        raise ValueError("embedding endpoint must use a valid loopback host and port") from exc
    if not address.is_loopback:
        raise ValueError("embedding endpoint must be loopback-only")


class EmbeddingProjectionProfile(_FrozenModel):
    """Exact source-mapped text projection used before embedding."""

    profile_id: str = Field(min_length=1, max_length=300)
    representation_kinds: tuple[EmbeddingRepresentationKind, ...] = Field(
        min_length=1, max_length=4
    )
    include_document_title: bool
    include_heading_path: bool
    include_routing_context: bool
    table_format: Literal[
        "markdown_with_caption_and_footnotes",
        "plain_text_with_caption_and_footnotes",
    ]
    field_separator: Literal["\n", "\n\n"]
    maximum_projected_characters: int = Field(ge=1, le=1_000_000)

    @model_validator(mode="after")
    def _kinds_are_unique(self) -> EmbeddingProjectionProfile:
        if len(self.representation_kinds) != len(set(self.representation_kinds)):
            raise ValueError("embedding projection representation kinds must be unique")
        return self

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


class EmbeddingProjectionInput(_FrozenModel):
    input_id: str = Field(min_length=1, max_length=500)
    generation_id: str = Field(min_length=1, max_length=500)
    document_id: str = Field(min_length=1, max_length=500)
    representation_id: str = Field(min_length=1, max_length=500)
    representation_kind: EmbeddingRepresentationKind
    document_title: str = Field(min_length=1, max_length=2_000)
    heading_path: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    routing_context: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    content: str = Field(min_length=1, max_length=1_000_000)
    content_digest: str = Field(pattern=SHA256_PATTERN)
    source_leaf_ids: tuple[str, ...] = Field(min_length=1, max_length=100_000)
    access_scope: tuple[str, ...] = Field(min_length=1, max_length=100)
    source_order: int = Field(ge=0)

    @model_validator(mode="after")
    def _content_and_sources_are_exact(self) -> EmbeddingProjectionInput:
        if text_digest(self.content) != self.content_digest:
            raise ValueError("embedding projection input content digest differs")
        if len(self.source_leaf_ids) != len(set(self.source_leaf_ids)):
            raise ValueError("embedding projection input repeats a source leaf")
        if len(self.access_scope) != len(set(self.access_scope)):
            raise ValueError("embedding projection input repeats an access-scope value")
        return self


class EmbeddingProjectedText(_FrozenModel):
    input_id: str = Field(min_length=1, max_length=500)
    purpose: Literal["query", "passage"]
    text: str = Field(min_length=1, max_length=1_000_000)
    text_digest: str = Field(pattern=SHA256_PATTERN)
    model_profile_digest: str = Field(pattern=SHA256_PATTERN)
    projection_profile_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    source_leaf_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=100_000)
    lane_id: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def _projection_is_exact_and_purpose_bound(self) -> EmbeddingProjectedText:
        if text_digest(self.text) != self.text_digest:
            raise ValueError("projected embedding text digest differs")
        if self.purpose == "query":
            if self.projection_profile_digest is not None or self.source_leaf_ids:
                raise ValueError("query projection cannot claim passage source closure")
            if self.lane_id is None:
                raise ValueError("query projection requires a retrieval lane")
        else:
            if self.projection_profile_digest is None or not self.source_leaf_ids:
                raise ValueError("passage projection requires profile and source closure")
            if self.lane_id is not None:
                raise ValueError("passage projection cannot claim a query lane")
        return self


class EmbeddingModelProfile(_FrozenModel):
    """Immutable local model and request policy identity."""

    profile_id: str = Field(min_length=1, max_length=300)
    provider: EmbeddingProviderKind
    endpoint: str = Field(min_length=1, max_length=2_000)
    endpoint_policy: Literal["plain_http_loopback_no_proxy_no_redirect"]
    admitted_provider_runtime_version: str = Field(min_length=1, max_length=200)
    install_name: str = Field(min_length=1, max_length=500)
    model_manifest_digest: str = Field(pattern=SHA256_PATTERN)
    quantization: str = Field(min_length=1, max_length=100)
    licence_id: str = Field(min_length=1, max_length=200)
    trained_dimensions: int = Field(ge=1, le=65_536)
    output_dimensions: int = Field(ge=1, le=65_536)
    maximum_context_tokens: int = Field(ge=1, le=1_000_000)
    normalization: EmbeddingNormalization
    query_instruction: str = Field(min_length=1, max_length=4_000)
    passage_instruction: str = Field(max_length=4_000)
    batch_size: int = Field(ge=1, le=1_024)
    maximum_input_characters: int = Field(ge=1, le=10_000_000)
    maximum_input_tokens: int = Field(ge=1, le=1_000_000)
    timeout_seconds: int = Field(ge=1, le=3_600)
    maximum_provider_concurrency: int = Field(ge=1, le=16)
    model_residency_policy: Literal["bounded_keep_alive"]
    keep_alive_seconds: int = Field(ge=0, le=86_400)
    truncate: Literal[False] = False

    @model_validator(mode="after")
    def _dimensions_and_truncation_are_safe(self) -> EmbeddingModelProfile:
        _validate_loopback_endpoint(self.endpoint)
        if self.output_dimensions > self.trained_dimensions:
            raise ValueError("embedding output dimensions exceed trained dimensions")
        if self.truncate is not False:
            raise ValueError("embedding model profile must set truncate=false")
        return self

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


class DenseIndexMatrixProfile(_FrozenModel):
    """Canonical matrix encoding and hard resource bounds."""

    profile_id: str = Field(min_length=1, max_length=300)
    dtype: EmbeddingMatrixDType
    layout: Literal["row_major"] = "row_major"
    dimensions: int = Field(ge=1, le=65_536)
    normalization: EmbeddingNormalization
    norm_tolerance: float = Field(gt=0.0, le=0.1, allow_inf_nan=False)
    near_tie_tolerance: float = Field(ge=0.0, le=0.01, allow_inf_nan=False)
    maximum_rows: int = Field(ge=1, le=10_000_000)
    maximum_matrix_bytes: int = Field(ge=4, le=1_000_000_000_000)
    private_file_mode: int = Field(ge=0, le=0o777)
    maximum_cache_generations: int = Field(ge=1, le=100)

    @model_validator(mode="after")
    def _encoding_is_bounded_and_private(self) -> DenseIndexMatrixProfile:
        if self.private_file_mode != 0o600:
            raise ValueError("dense index private file mode must be 0600")
        required = self.maximum_rows * self.dimensions * 4
        if required > self.maximum_matrix_bytes:
            raise ValueError("dense matrix byte ceiling cannot hold its maximum shape")
        return self

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


class DenseIndexProfile(_FrozenModel):
    profile_id: str = Field(min_length=1, max_length=300)
    model_profile_digest: str = Field(pattern=SHA256_PATTERN)
    projection_profile_digest: str = Field(pattern=SHA256_PATTERN)
    matrix_profile_digest: str = Field(pattern=SHA256_PATTERN)
    row_map_schema_version: Literal["ragi-dense-row-map.v1"] = "ragi-dense-row-map.v1"
    access_partition_policy: Literal[
        "exact_library_tenant_and_access_scope"
    ] = "exact_library_tenant_and_access_scope"
    build_batch_size: int = Field(ge=1, le=1_024)
    maximum_build_seconds: int = Field(ge=1, le=604_800)

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


class EmbeddingProviderReadiness(_FrozenModel):
    provider: EmbeddingProviderKind
    state: EmbeddingReadinessState
    model_profile_digest: str = Field(pattern=SHA256_PATTERN)
    observed_provider_runtime_version: str | None = Field(default=None, max_length=200)
    admitted_model_manifest_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    dimensions: int | None = Field(default=None, ge=1, le=65_536)
    reason_code: LearnedRetrievalFailureCode | None = None

    @model_validator(mode="after")
    def _ready_provider_has_admitted_model(self) -> EmbeddingProviderReadiness:
        if self.state == EmbeddingReadinessState.ready:
            if (
                self.observed_provider_runtime_version is None
                or self.admitted_model_manifest_digest is None
                or self.dimensions is None
            ):
                raise ValueError("ready embedding provider requires an admitted model")
            if self.reason_code is not None:
                raise ValueError("ready embedding provider cannot report a failure reason")
        elif self.reason_code is None:
            raise ValueError("non-ready embedding provider requires a reason code")
        return self


class EmbeddingBatchItem(_FrozenModel):
    input_id: str = Field(min_length=1, max_length=500)
    text: str = Field(min_length=1, max_length=1_000_000)
    text_digest: str = Field(pattern=SHA256_PATTERN)
    source_document_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    source_artifact_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=100_000)

    @model_validator(mode="after")
    def _text_and_sources_are_closed(self) -> EmbeddingBatchItem:
        if text_digest(self.text) != self.text_digest:
            raise ValueError("embedding input text digest differs from its text")
        for label, values in (
            ("document", self.source_document_ids),
            ("source artifact", self.source_artifact_ids),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"embedding input repeats a {label} identity")
        return self


class EmbeddingBatchRequest(_FrozenModel):
    request_id: str = Field(min_length=1, max_length=500)
    purpose: Literal["query", "passage"]
    model_profile_digest: str = Field(pattern=SHA256_PATTERN)
    items: tuple[EmbeddingBatchItem, ...] = Field(min_length=1, max_length=1_024)

    @model_validator(mode="after")
    def _inputs_are_unique(self) -> EmbeddingBatchRequest:
        identities = tuple(item.input_id for item in self.items)
        if len(identities) != len(set(identities)):
            raise ValueError("embedding batch contains a duplicate input identity")
        return self

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


class EmbeddingVector(_FrozenModel):
    input_id: str = Field(min_length=1, max_length=500)
    values: tuple[float, ...] = Field(min_length=1, max_length=65_536)
    dimensions: int = Field(ge=1, le=65_536)
    norm: float = Field(gt=0.0, allow_inf_nan=False)
    normalization: EmbeddingNormalization

    @model_validator(mode="after")
    def _vector_shape_and_values_are_valid(self) -> EmbeddingVector:
        if len(self.values) != self.dimensions:
            raise ValueError("embedding vector values differ from declared dimensions")
        if any(not math.isfinite(value) for value in self.values):
            raise ValueError("embedding vector values must be finite")
        observed_norm = math.sqrt(sum(value * value for value in self.values))
        if not math.isclose(observed_norm, self.norm, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError("embedding vector norm differs from its values")
        if self.normalization == EmbeddingNormalization.l2 and not math.isclose(
            observed_norm,
            1.0,
            rel_tol=0.0,
            abs_tol=1e-4,
        ):
            raise ValueError("embedding vector must be L2-normalized")
        return self


class EmbeddingBatchResult(_FrozenModel):
    request_id: str = Field(min_length=1, max_length=500)
    model_profile_digest: str = Field(pattern=SHA256_PATTERN)
    vectors: tuple[EmbeddingVector, ...] = Field(min_length=1, max_length=1_024)
    provider_result_digest: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _vectors_are_partitioned_once(self) -> EmbeddingBatchResult:
        identities = tuple(vector.input_id for vector in self.vectors)
        if len(identities) != len(set(identities)):
            raise ValueError("embedding result repeats an input identity")
        return self

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


class DenseQueryVectorScope(_FrozenModel):
    """One request-local authorization and cancellation boundary for query vectors."""

    request_id: str = Field(min_length=1, max_length=500)
    generation_id: str = Field(min_length=1, max_length=500)
    access_domain_digest: str = Field(pattern=SHA256_PATTERN)
    access_scope_digest: str = Field(pattern=SHA256_PATTERN)
    cancellation_domain_id: str = Field(min_length=1, max_length=500)

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


class DenseQueryVector(_FrozenModel):
    """One vector keyed by query meaning rather than a consuming lane identity."""

    query_digest: str = Field(pattern=SHA256_PATTERN)
    projected_text_digest: str = Field(pattern=SHA256_PATTERN)
    vector: EmbeddingVector


class DenseQueryVectorBatch(_FrozenModel):
    """Immutable request-bound vectors that may be reused by compatible indexes."""

    schema_version: Literal["ragi-dense-query-vector-batch.v1"] = (
        "ragi-dense-query-vector-batch.v1"
    )
    batch_id: str = Field(min_length=1, max_length=500)
    scope: DenseQueryVectorScope
    model_profile_digest: str = Field(pattern=SHA256_PATTERN)
    query_instruction_digest: str = Field(pattern=SHA256_PATTERN)
    dimensions: int = Field(ge=1, le=65_536)
    normalization: EmbeddingNormalization
    vectors: tuple[DenseQueryVector, ...] = Field(min_length=1, max_length=1_024)
    provider_result_digest: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _batch_is_unique_and_authenticated(self) -> DenseQueryVectorBatch:
        query_digests = tuple(item.query_digest for item in self.vectors)
        if len(query_digests) != len(set(query_digests)):
            raise ValueError("dense query-vector batch repeats a query identity")
        if any(
            item.vector.dimensions != self.dimensions
            or item.vector.normalization != self.normalization
            for item in self.vectors
        ):
            raise ValueError("dense query-vector batch contains an incompatible vector")
        expected = "dense-query-vector-batch:" + canonical_digest(
            self.model_dump(mode="json", exclude={"batch_id"})
        ).removeprefix("sha256:")
        if self.batch_id != expected:
            raise ValueError("dense query-vector batch identity differs from its contents")
        return self

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


class DenseQueryVectorUseObservation(_FrozenModel):
    """Content-free account of one dispatch, reuse, or rejected reuse decision."""

    observation_id: str = Field(min_length=1, max_length=500)
    batch_id: str = Field(min_length=1, max_length=500)
    batch_digest: str = Field(pattern=SHA256_PATTERN)
    request_id: str = Field(min_length=1, max_length=500)
    index_id: str | None = Field(default=None, max_length=500)
    query_digests: tuple[str, ...] = Field(min_length=1, max_length=1_024)
    outcome: Literal["provider_dispatch", "reused", "rejected"]
    non_reuse_reason: DenseQueryVectorNonReuseReason | None = None
    provider_dispatch_count: int = Field(ge=0, le=1)
    reuse_count: int = Field(ge=0, le=1)

    @model_validator(mode="after")
    def _use_counts_match_outcome(self) -> DenseQueryVectorUseObservation:
        if len(self.query_digests) != len(set(self.query_digests)):
            raise ValueError("query-vector use observation repeats a query identity")
        if self.outcome == "provider_dispatch":
            if (
                self.index_id is not None
                or self.non_reuse_reason is not None
                or self.provider_dispatch_count != 1
                or self.reuse_count != 0
            ):
                raise ValueError("query-vector dispatch observation is inconsistent")
        elif self.outcome == "reused":
            if (
                self.index_id is None
                or self.non_reuse_reason is not None
                or self.provider_dispatch_count != 0
                or self.reuse_count != 1
            ):
                raise ValueError("query-vector reuse observation is inconsistent")
        elif (
            self.index_id is None
            or self.non_reuse_reason is None
            or self.provider_dispatch_count != 0
            or self.reuse_count != 0
        ):
            raise ValueError("query-vector rejection observation is inconsistent")
        return self


class EmbeddingProvider(Protocol):
    """One admitted local embedding capability."""

    def readiness(self, profile: EmbeddingModelProfile) -> EmbeddingProviderReadiness: ...

    def embed(
        self,
        request: EmbeddingBatchRequest,
        *,
        profile: EmbeddingModelProfile,
        cancellation: threading.Event,
    ) -> EmbeddingBatchResult: ...


class LocalSourceDisclosure(_FrozenModel):
    """Content-free account of source text sent to the local provider."""

    input_id: str = Field(min_length=1, max_length=500)
    document_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    source_artifact_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=100_000)
    source_character_count: int = Field(ge=0)
    transmitted_character_count: int = Field(ge=0)
    source_text_digest: str = Field(pattern=SHA256_PATTERN)
    transmitted_text_digest: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _identities_are_unique(self) -> LocalSourceDisclosure:
        if len(self.document_ids) != len(set(self.document_ids)):
            raise ValueError("local disclosure repeats a document identity")
        if len(self.source_artifact_ids) != len(set(self.source_artifact_ids)):
            raise ValueError("local disclosure repeats a source artifact identity")
        return self


class LocalEmbeddingCallReceipt(_FrozenModel):
    call_id: str = Field(min_length=1, max_length=500)
    request_id: str = Field(min_length=1, max_length=500)
    purpose: Literal["query", "passage"]
    provider: EmbeddingProviderKind
    model_profile_digest: str = Field(pattern=SHA256_PATTERN)
    provider_dispatch_state: Literal[
        "not_dispatched", "dispatched", "completed", "failed", "cancelled", "indeterminate"
    ]
    input_ids: tuple[str, ...] = Field(min_length=1, max_length=1_024)
    input_digest: str = Field(pattern=SHA256_PATTERN)
    output_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    disclosures: tuple[LocalSourceDisclosure, ...] = Field(default_factory=tuple, max_length=1_024)
    started_at: datetime | None = None
    completed_at: datetime | None = None

    @model_validator(mode="after")
    def _receipt_is_consistent(self) -> LocalEmbeddingCallReceipt:
        if len(self.input_ids) != len(set(self.input_ids)):
            raise ValueError("local embedding receipt repeats an input identity")
        disclosure_ids = tuple(item.input_id for item in self.disclosures)
        if len(disclosure_ids) != len(set(disclosure_ids)):
            raise ValueError("local embedding receipt repeats a disclosure identity")
        if set(disclosure_ids) - set(self.input_ids):
            raise ValueError("local embedding receipt discloses an unknown input")
        if (
            self.purpose == "passage"
            and self.provider_dispatch_state != "not_dispatched"
            and set(disclosure_ids) != set(self.input_ids)
        ):
            raise ValueError("passage embedding receipt requires disclosure for every input")
        if self.purpose == "query" and self.disclosures:
            raise ValueError("query embedding receipt cannot claim source disclosure")
        if self.provider_dispatch_state == "not_dispatched":
            if self.started_at is not None or self.completed_at is not None:
                raise ValueError("non-dispatched embedding call cannot claim provider timestamps")
            if self.disclosures:
                raise ValueError("non-dispatched embedding call cannot claim source disclosure")
        elif self.started_at is None:
            raise ValueError("dispatched embedding call requires a provider start timestamp")
        if self.provider_dispatch_state != "completed" and self.output_digest is not None:
            raise ValueError("non-completed local embedding call cannot claim output")
        if self.provider_dispatch_state == "completed":
            if self.output_digest is None or self.started_at is None or self.completed_at is None:
                raise ValueError("completed local embedding call requires closed timestamps and output")
            if self.completed_at < self.started_at:
                raise ValueError("local embedding completion precedes its start")
        elif self.provider_dispatch_state in {"failed", "cancelled"}:
            if self.completed_at is None:
                raise ValueError("settled embedding call requires a completion timestamp")
            if self.started_at is None or self.completed_at < self.started_at:
                raise ValueError("local embedding completion precedes its start")
        elif self.provider_dispatch_state == "dispatched" and self.completed_at is not None:
            raise ValueError("in-progress embedding call cannot claim completion")
        return self

    @property
    def disclosed_source_character_count(self) -> int:
        return sum(item.source_character_count for item in self.disclosures)


class LocalRerankerCallReceipt(_FrozenModel):
    """Content-free account of one bounded local reranker call."""

    call_id: str = Field(min_length=1, max_length=500)
    request_id: str = Field(min_length=1, max_length=500)
    provider_id: str = Field(min_length=1, max_length=300)
    model_profile_digest: str = Field(pattern=SHA256_PATTERN)
    provider_dispatch_state: Literal[
        "not_dispatched", "dispatched", "completed", "failed", "cancelled", "indeterminate"
    ]
    input_ids: tuple[str, ...] = Field(min_length=1, max_length=1_000)
    input_digest: str = Field(pattern=SHA256_PATTERN)
    output_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    disclosures: tuple[LocalSourceDisclosure, ...] = Field(min_length=1, max_length=1_000)
    started_at: datetime | None = None
    completed_at: datetime | None = None

    @model_validator(mode="after")
    def _receipt_is_consistent(self) -> LocalRerankerCallReceipt:
        if len(self.input_ids) != len(set(self.input_ids)):
            raise ValueError("local reranker receipt repeats an input identity")
        disclosure_ids = tuple(item.input_id for item in self.disclosures)
        if len(disclosure_ids) != len(set(disclosure_ids)):
            raise ValueError("local reranker receipt repeats a disclosure identity")
        if set(disclosure_ids) != set(self.input_ids):
            raise ValueError("local reranker receipt must disclose every bounded passage")
        if self.provider_dispatch_state == "not_dispatched":
            if self.started_at is not None or self.completed_at is not None:
                raise ValueError("non-dispatched reranker call cannot claim provider timestamps")
            if self.output_digest is not None:
                raise ValueError("non-dispatched reranker call cannot claim output")
        elif self.started_at is None:
            raise ValueError("dispatched reranker call requires a provider start timestamp")
        if self.provider_dispatch_state == "completed":
            if self.output_digest is None or self.completed_at is None:
                raise ValueError("completed reranker call requires closed timestamps and output")
        elif self.output_digest is not None:
            raise ValueError("non-completed reranker call cannot claim output")
        if self.provider_dispatch_state in {"failed", "cancelled"} and self.completed_at is None:
            raise ValueError("settled reranker call requires a completion timestamp")
        if (
            self.started_at is not None
            and self.completed_at is not None
            and self.completed_at < self.started_at
        ):
            raise ValueError("local reranker completion precedes its start")
        return self

    @property
    def disclosed_source_character_count(self) -> int:
        return sum(item.source_character_count for item in self.disclosures)


class DenseIndexRow(_FrozenModel):
    row_index: int = Field(ge=0)
    index_document_id: str = Field(min_length=1, max_length=500)
    generation_id: str = Field(min_length=1, max_length=500)
    document_id: str = Field(min_length=1, max_length=500)
    representation_id: str = Field(min_length=1, max_length=500)
    representation_kind: EmbeddingRepresentationKind
    projection_text_digest: str = Field(pattern=SHA256_PATTERN)
    source_leaf_ids: tuple[str, ...] = Field(min_length=1, max_length=100_000)
    access_scope: tuple[str, ...] = Field(min_length=1, max_length=100)
    source_order: int = Field(ge=0)

    @model_validator(mode="after")
    def _row_is_source_closed(self) -> DenseIndexRow:
        if len(self.source_leaf_ids) != len(set(self.source_leaf_ids)):
            raise ValueError("dense index row repeats a source leaf")
        if len(self.access_scope) != len(set(self.access_scope)):
            raise ValueError("dense index row repeats an access-scope value")
        return self


class DenseIndexRowMap(_FrozenModel):
    schema_version: Literal["ragi-dense-row-map.v1"] = "ragi-dense-row-map.v1"
    generation_id: str = Field(min_length=1, max_length=500)
    index_profile_digest: str = Field(pattern=SHA256_PATTERN)
    rows: tuple[DenseIndexRow, ...] = Field(min_length=1, max_length=10_000_000)

    @model_validator(mode="after")
    def _rows_are_a_closed_partition(self) -> DenseIndexRowMap:
        row_indexes = tuple(row.row_index for row in self.rows)
        if row_indexes != tuple(range(len(self.rows))):
            raise ValueError("dense row-map indexes must be consecutive from zero")
        document_ids = tuple(row.index_document_id for row in self.rows)
        if len(document_ids) != len(set(document_ids)):
            raise ValueError("dense row map contains a duplicate index document")
        if any(row.generation_id != self.generation_id for row in self.rows):
            raise ValueError("dense row map contains a row from another generation")
        return self

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


class DenseIndexManifest(_FrozenModel):
    schema_version: Literal["ragi-learned-dense-index-manifest.v1"] = (
        "ragi-learned-dense-index-manifest.v1"
    )
    index_id: str = Field(min_length=1, max_length=500)
    generation_id: str = Field(min_length=1, max_length=500)
    corpus_manifest_digest: str = Field(pattern=SHA256_PATTERN)
    model_profile_digest: str = Field(pattern=SHA256_PATTERN)
    projection_profile_digest: str = Field(pattern=SHA256_PATTERN)
    matrix_profile_digest: str = Field(pattern=SHA256_PATTERN)
    index_profile_digest: str = Field(pattern=SHA256_PATTERN)
    access_domain_digest: str = Field(pattern=SHA256_PATTERN)
    embedding_input_records_digest: str = Field(pattern=SHA256_PATTERN)
    embedding_specification_record_digest: str = Field(pattern=SHA256_PATTERN)
    row_count: int = Field(ge=1, le=10_000_000)
    dimensions: int = Field(ge=1, le=65_536)
    matrix_byte_count: int = Field(ge=4, le=1_000_000_000_000)
    matrix_digest: str = Field(pattern=SHA256_PATTERN)
    row_map_digest: str = Field(pattern=SHA256_PATTERN)
    ordered_row_ids_digest: str = Field(pattern=SHA256_PATTERN)
    created_at: datetime
    manifest_digest: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _manifest_is_exact(self) -> DenseIndexManifest:
        expected_bytes = self.row_count * self.dimensions * 4
        if self.matrix_byte_count != expected_bytes:
            raise ValueError("dense index matrix byte count differs from its shape")
        expected = canonical_digest(
            self.model_dump(mode="json", exclude={"manifest_digest"})
        )
        if self.manifest_digest != expected:
            raise ValueError("dense index manifest digest differs")
        return self


class LearnedRetrievalFailure(_FrozenModel):
    code: LearnedRetrievalFailureCode
    component: str = Field(min_length=1, max_length=200)
    retryable: bool
    public_message: str = Field(min_length=1, max_length=1_000)
    technical_detail: str = Field(min_length=1, max_length=2_000)


class DenseIndexBuildReceipt(_FrozenModel):
    schema_version: Literal["ragi-learned-dense-index-build-receipt.v1"] = (
        "ragi-learned-dense-index-build-receipt.v1"
    )
    build_id: str = Field(min_length=1, max_length=500)
    index_id: str = Field(min_length=1, max_length=500)
    generation_id: str = Field(min_length=1, max_length=500)
    index_profile_digest: str = Field(pattern=SHA256_PATTERN)
    manifest_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    row_count: int = Field(ge=0, le=10_000_000)
    batch_count: int = Field(ge=0, le=10_000_000)
    reused_vector_count: int = Field(ge=0, le=10_000_000)
    computed_vector_count: int = Field(ge=0, le=10_000_000)
    state: Literal["staged", "published", "failed", "cancelled", "indeterminate"]
    failure: LearnedRetrievalFailure | None = None
    receipt_digest: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _receipt_is_exact(self) -> DenseIndexBuildReceipt:
        if self.reused_vector_count + self.computed_vector_count != self.row_count:
            raise ValueError("dense index build vector counts differ from its row count")
        if self.state == "published":
            if self.manifest_digest is None or self.failure is not None:
                raise ValueError("published dense index requires one manifest and no failure")
        elif self.state == "failed" and self.failure is None:
            raise ValueError("failed dense index build requires a typed failure")
        elif self.state != "failed" and self.failure is not None:
            raise ValueError("non-failed dense index build cannot carry a failure")
        expected = canonical_digest(self.model_dump(mode="json", exclude={"receipt_digest"}))
        if self.receipt_digest != expected:
            raise ValueError("dense index build receipt digest differs")
        return self


class DenseSearchHit(_FrozenModel):
    candidate_id: str = Field(min_length=1, max_length=500)
    lane_id: str = Field(min_length=1, max_length=500)
    query_digest: str = Field(pattern=SHA256_PATTERN)
    method: Literal[RetrievalMethod.learned_dense] = RetrievalMethod.learned_dense
    native_score: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)
    native_rank: int = Field(ge=1)
    index_id: str = Field(min_length=1, max_length=500)
    model_profile_digest: str = Field(pattern=SHA256_PATTERN)
    index_document_id: str = Field(min_length=1, max_length=500)
    document_id: str = Field(min_length=1, max_length=500)
    representation_id: str = Field(min_length=1, max_length=500)
    source_leaf_ids: tuple[str, ...] = Field(min_length=1, max_length=100_000)
    access_scope: tuple[str, ...] = Field(min_length=1, max_length=100)
    duration_ms: float = Field(ge=0.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _hit_has_unique_source_and_access_closure(self) -> DenseSearchHit:
        if len(self.source_leaf_ids) != len(set(self.source_leaf_ids)):
            raise ValueError("dense search hit repeats a source leaf")
        if len(self.access_scope) != len(set(self.access_scope)):
            raise ValueError("dense search hit repeats an access-scope value")
        return self


class DenseLaneObservation(_FrozenModel):
    observation_id: str = Field(min_length=1, max_length=500)
    lane_id: str = Field(min_length=1, max_length=500)
    query_digest: str = Field(pattern=SHA256_PATTERN)
    index_id: str = Field(min_length=1, max_length=500)
    model_profile_digest: str = Field(pattern=SHA256_PATTERN)
    eligibility_digest: str = Field(pattern=SHA256_PATTERN)
    search_cache_key: str = Field(pattern=SHA256_PATTERN)
    timing_class: Literal["exhaustive_authorized_rows"] = "exhaustive_authorized_rows"
    requested_depth: int = Field(ge=1, le=10_000)
    eligible_row_count: int = Field(ge=0, le=10_000_000)
    hits: tuple[DenseSearchHit, ...] = Field(default_factory=tuple, max_length=10_000)
    duration_ms: float = Field(ge=0.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _hits_match_lane_and_rank(self) -> DenseLaneObservation:
        if len(self.hits) > self.requested_depth:
            raise ValueError("dense lane observation exceeds requested depth")
        if len(self.hits) > self.eligible_row_count:
            raise ValueError("dense lane observation exceeds eligible rows")
        if any(hit.lane_id != self.lane_id for hit in self.hits):
            raise ValueError("dense lane observation contains a hit from another lane")
        if any(hit.query_digest != self.query_digest for hit in self.hits):
            raise ValueError("dense lane observation contains a hit for another query")
        if any(
            hit.index_id != self.index_id
            or hit.model_profile_digest != self.model_profile_digest
            for hit in self.hits
        ):
            raise ValueError("dense lane observation contains a hit from another index")
        ranks = tuple(hit.native_rank for hit in self.hits)
        if ranks != tuple(range(1, len(ranks) + 1)):
            raise ValueError("dense lane hit ranks must be consecutive")
        candidate_ids = tuple(hit.candidate_id for hit in self.hits)
        index_document_ids = tuple(hit.index_document_id for hit in self.hits)
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("dense lane observation repeats a candidate")
        if len(index_document_ids) != len(set(index_document_ids)):
            raise ValueError("dense lane observation repeats an index document")
        return self


class DenseQueryVectorSearchWave(_FrozenModel):
    """Dense lane observations plus the content-safe vector-reuse decision."""

    lanes: tuple[DenseLaneObservation, ...] = Field(min_length=1, max_length=1_024)
    query_vector_use: DenseQueryVectorUseObservation

    @model_validator(mode="after")
    def _wave_uses_one_index(self) -> DenseQueryVectorSearchWave:
        index_ids = {lane.index_id for lane in self.lanes}
        if index_ids != {self.query_vector_use.index_id}:
            raise ValueError("dense query-vector wave spans incompatible indexes")
        return self


class FusionMethodWeight(_FrozenModel):
    method: RetrievalMethod
    weight: float = Field(gt=0.0, allow_inf_nan=False)


class FusionProfile(_FrozenModel):
    profile_id: str = Field(min_length=1, max_length=300)
    kind: FusionKind
    rrf_constant: int | None = Field(default=None, ge=1, le=10_000)
    method_weights: tuple[FusionMethodWeight, ...] = Field(min_length=1, max_length=2)
    protected_lexical_depth: int = Field(ge=0, le=1_000)
    protected_original_dense_depth: int = Field(
        default=0,
        ge=0,
        le=1_000,
        exclude_if=lambda value: value == 0,
    )
    candidate_depth: int = Field(ge=1, le=10_000)
    result_depth: int = Field(ge=1, le=1_000)
    deduplicate_within_method_and_lane: Literal[True] = True
    tie_breaker: Literal[
        "fused_score_then_best_native_rank_then_source_order_then_candidate_id"
    ] = "fused_score_then_best_native_rank_then_source_order_then_candidate_id"

    @model_validator(mode="after")
    def _fusion_policy_is_complete(self) -> FusionProfile:
        methods = {item.method for item in self.method_weights}
        if len(methods) != len(self.method_weights):
            raise ValueError("fusion profile repeats a method weight")
        if self.kind in {
            FusionKind.protected_rrf,
            FusionKind.protected_ranked_rrf,
            FusionKind.equal_rrf,
            FusionKind.weighted_rrf,
        }:
            if self.rrf_constant is None:
                raise ValueError("RRF fusion requires an RRF constant")
        elif self.rrf_constant is not None:
            raise ValueError("non-RRF fusion cannot claim an RRF constant")
        if self.kind in {FusionKind.protected_rrf, FusionKind.protected_ranked_rrf}:
            if self.protected_lexical_depth < 1:
                raise ValueError("protected RRF requires a protected lexical depth")
            if methods != {RetrievalMethod.bm25, RetrievalMethod.learned_dense}:
                raise ValueError("protected RRF requires lexical and learned methods")
            if self.protected_original_dense_depth > self.result_depth:
                raise ValueError("protected original-dense depth exceeds the result depth")
            if (
                self.protected_original_dense_depth > 0
                and self.protected_lexical_depth + self.protected_original_dense_depth
                > self.result_depth
            ):
                raise ValueError("protected lexical and original-dense floors exceed the result depth")
        elif self.protected_lexical_depth != 0:
            raise ValueError("only protected RRF may reserve a lexical floor")
        if (
            self.protected_original_dense_depth > 0
            and self.kind not in {FusionKind.protected_rrf, FusionKind.protected_ranked_rrf}
        ):
            raise ValueError("only protected RRF may reserve an original-dense floor")
        if self.kind == FusionKind.none and len(methods) != 1:
            raise ValueError("no-fusion profile must select exactly one retrieval method")
        if self.kind in {FusionKind.union, FusionKind.equal_rrf, FusionKind.weighted_rrf} and (
            methods != {RetrievalMethod.bm25, RetrievalMethod.learned_dense}
        ):
            raise ValueError("hybrid fusion controls require lexical and learned methods")
        if self.kind == FusionKind.equal_rrf and {item.weight for item in self.method_weights} != {
            1.0
        }:
            raise ValueError("equal RRF requires unit method weights")
        if self.result_depth > self.candidate_depth:
            raise ValueError("fusion result depth exceeds candidate depth")
        return self

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


class FusionContribution(_FrozenModel):
    method: RetrievalMethod
    lane_id: str = Field(min_length=1, max_length=500)
    native_rank: int = Field(ge=1)
    native_score: float = Field(allow_inf_nan=False)
    method_weight: float = Field(gt=0.0, allow_inf_nan=False)
    rrf_contribution: float = Field(ge=0.0, allow_inf_nan=False)


class FusedRetrievalHit(_FrozenModel):
    candidate_id: str = Field(min_length=1, max_length=500)
    document_id: str = Field(min_length=1, max_length=500)
    representation_id: str = Field(min_length=1, max_length=500)
    source_leaf_ids: tuple[str, ...] = Field(min_length=1, max_length=100_000)
    source_order: int = Field(ge=0)
    fused_score: float = Field(ge=0.0, allow_inf_nan=False)
    fused_rank: int = Field(ge=1)
    protected_lexical: bool
    contributions: tuple[FusionContribution, ...] = Field(min_length=1, max_length=1_000)

    @model_validator(mode="after")
    def _contributions_are_independent(self) -> FusedRetrievalHit:
        if len(self.source_leaf_ids) != len(set(self.source_leaf_ids)):
            raise ValueError("fused retrieval hit repeats a source leaf")
        keys = tuple((item.method, item.lane_id) for item in self.contributions)
        if len(keys) != len(set(keys)):
            raise ValueError("fused hit contains a duplicate method and lane contribution")
        if self.protected_lexical and not any(
            item.method == RetrievalMethod.bm25 for item in self.contributions
        ):
            raise ValueError("protected lexical hit requires a BM25 contribution")
        expected_score = sum(item.rrf_contribution for item in self.contributions)
        if not math.isclose(self.fused_score, expected_score, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("fused hit score differs from its recorded contributions")
        return self


class RerankerProfile(_FrozenModel):
    profile_id: str = Field(min_length=1, max_length=300)
    kind: RerankerKind
    provider_id: str | None = Field(default=None, max_length=300)
    model_manifest_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    input_depth: int = Field(ge=1, le=1_000)
    output_depth: int = Field(ge=1, le=1_000)
    timeout_seconds: int = Field(ge=0, le=3_600)
    maximum_input_characters: int = Field(ge=0, le=10_000_000)

    @model_validator(mode="after")
    def _backend_binding_matches_kind(self) -> RerankerProfile:
        if self.output_depth > self.input_depth:
            raise ValueError("reranker output depth exceeds input depth")
        if self.kind == RerankerKind.none:
            if self.provider_id is not None or self.model_manifest_digest is not None:
                raise ValueError("disabled reranker cannot bind a provider")
            if self.timeout_seconds != 0 or self.maximum_input_characters != 0:
                raise ValueError("disabled reranker cannot reserve provider resources")
        elif self.provider_id is None or self.model_manifest_digest is None:
            raise ValueError("provider-backed reranker requires provider and model identity")
        elif self.timeout_seconds < 1 or self.maximum_input_characters < 1:
            raise ValueError("provider-backed reranker requires bounded resources")
        return self

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


class RerankerInput(_FrozenModel):
    candidate_alias: str = Field(min_length=1, max_length=100)
    candidate_id: str = Field(min_length=1, max_length=500)
    query_digest: str = Field(pattern=SHA256_PATTERN)
    passage_digest: str = Field(pattern=SHA256_PATTERN)
    source_leaf_ids: tuple[str, ...] = Field(min_length=1, max_length=100_000)

    @model_validator(mode="after")
    def _source_closure_is_unique(self) -> RerankerInput:
        if len(self.source_leaf_ids) != len(set(self.source_leaf_ids)):
            raise ValueError("reranker input repeats a source leaf")
        return self


class RerankerScore(_FrozenModel):
    candidate_alias: str = Field(min_length=1, max_length=100)
    score: float = Field(allow_inf_nan=False)


class RerankerObservation(_FrozenModel):
    observation_id: str = Field(min_length=1, max_length=500)
    profile_digest: str = Field(pattern=SHA256_PATTERN)
    model_profile_digest: str = Field(pattern=SHA256_PATTERN)
    provider_id: str = Field(min_length=1, max_length=300)
    model_manifest_digest: str = Field(pattern=SHA256_PATTERN)
    inputs: tuple[RerankerInput, ...] = Field(min_length=1, max_length=1_000)
    ranked_candidate_aliases: tuple[str, ...] = Field(min_length=1, max_length=1_000)
    scores: tuple[RerankerScore, ...] = Field(min_length=1, max_length=1_000)
    call_receipt: LocalRerankerCallReceipt
    duration_ms: float = Field(ge=0.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _ranking_is_a_complete_alias_partition(self) -> RerankerObservation:
        aliases = tuple(item.candidate_alias for item in self.inputs)
        if len(aliases) != len(set(aliases)):
            raise ValueError("reranker inputs repeat a candidate alias")
        candidate_ids = tuple(item.candidate_id for item in self.inputs)
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("reranker inputs repeat a candidate identity")
        if len(self.ranked_candidate_aliases) != len(set(self.ranked_candidate_aliases)):
            raise ValueError("reranker ranking repeats a candidate alias")
        score_aliases = tuple(item.candidate_alias for item in self.scores)
        if len(score_aliases) != len(set(score_aliases)):
            raise ValueError("reranker scores repeat a candidate alias")
        if set(self.ranked_candidate_aliases) != set(aliases) or set(score_aliases) != set(
            aliases
        ):
            raise ValueError("reranker output aliases differ from its runner-owned inputs")
        if self.call_receipt.provider_id != self.provider_id:
            raise ValueError("reranker receipt provider differs from its observation")
        if self.call_receipt.model_profile_digest != self.model_profile_digest:
            raise ValueError("reranker receipt profile differs from its observation")
        if self.call_receipt.input_ids != candidate_ids:
            raise ValueError("reranker receipt inputs differ from its observation")
        return self


class LearnedRetrievalReadiness(_FrozenModel):
    component: Literal["embedding_provider", "dense_index", "fusion", "reranker"]
    state: EmbeddingReadinessState
    profile_id: str = Field(min_length=1, max_length=300)
    profile_digest: str = Field(pattern=SHA256_PATTERN)
    generation_id: str | None = Field(default=None, max_length=500)
    reason_code: LearnedRetrievalFailureCode | None = None
    setup_action: str | None = Field(default=None, max_length=1_000)

    @model_validator(mode="after")
    def _ready_state_has_no_failure(self) -> LearnedRetrievalReadiness:
        if self.state == EmbeddingReadinessState.ready:
            if self.reason_code is not None or self.setup_action is not None:
                raise ValueError("ready learned retrieval component cannot report setup failure")
        elif self.reason_code is None:
            raise ValueError("non-ready learned retrieval component requires a reason code")
        return self


class LearnedRetrievalEvent(_FrozenModel):
    event_id: str = Field(min_length=1, max_length=500)
    stage: Literal[
        "embedding_authenticating",
        "embedding",
        "dense_indexing",
        "query_embedding",
        "dense_searching",
        "fusion",
        "reference_assessing",
        "reference_resolving",
        "reference_context_attached",
        "reranking",
    ]
    state: Literal["started", "completed", "failed", "skipped"]
    component: str = Field(min_length=1, max_length=200)
    profile_digest: str = Field(pattern=SHA256_PATTERN)
    generation_id: str | None = Field(default=None, max_length=500)
    content_safe_detail: str = Field(min_length=1, max_length=1_000)


def project_embedding_query(
    *,
    query: str,
    lane_id: str,
    model_profile: EmbeddingModelProfile,
) -> EmbeddingProjectedText:
    """Apply the exact versioned query instruction without semantic rewriting."""

    if not query.strip() or query != query.strip():
        raise ValueError("embedding query must be non-empty and trimmed")
    text = unicodedata.normalize("NFC", f"{model_profile.query_instruction}\n{query}")
    if len(text) > model_profile.maximum_input_characters:
        raise ValueError("embedding query exceeds the model character bound")
    return EmbeddingProjectedText(
        input_id=f"query-embedding:{canonical_digest({'lane_id': lane_id, 'query': query})}",
        purpose="query",
        text=text,
        text_digest=text_digest(text),
        model_profile_digest=model_profile.digest,
        lane_id=lane_id,
    )


def project_embedding_passage(
    *,
    source: EmbeddingProjectionInput,
    projection_profile: EmbeddingProjectionProfile,
    model_profile: EmbeddingModelProfile,
) -> EmbeddingProjectedText:
    """Format authenticated representation fields exactly; never summarize or truncate."""

    if source.representation_kind not in projection_profile.representation_kinds:
        raise ValueError("embedding representation kind is not admitted by the projection profile")
    fields: list[str] = []
    if projection_profile.include_document_title:
        fields.append(source.document_title)
    if projection_profile.include_heading_path and source.heading_path:
        fields.append(" > ".join(source.heading_path))
    if projection_profile.include_routing_context and source.routing_context:
        fields.append(" | ".join(source.routing_context))
    fields.append(f"Representation: {source.representation_kind.value}")
    fields.append(source.content)
    body = projection_profile.field_separator.join(fields)
    text = unicodedata.normalize(
        "NFC",
        f"{model_profile.passage_instruction}\n{body}"
        if model_profile.passage_instruction
        else body,
    )
    if len(text) > projection_profile.maximum_projected_characters:
        raise ValueError("embedding passage exceeds maximum projected characters")
    if len(text) > model_profile.maximum_input_characters:
        raise ValueError("embedding passage exceeds the model character bound")
    return EmbeddingProjectedText(
        input_id=source.input_id,
        purpose="passage",
        text=text,
        text_digest=text_digest(text),
        model_profile_digest=model_profile.digest,
        projection_profile_digest=projection_profile.digest,
        source_leaf_ids=source.source_leaf_ids,
    )


def validate_dense_index_compatibility(
    manifest: DenseIndexManifest,
    *,
    generation_id: str,
    corpus_manifest_digest: str,
    index_profile: DenseIndexProfile,
    model_profile: EmbeddingModelProfile,
    projection_profile: EmbeddingProjectionProfile,
    matrix_profile: DenseIndexMatrixProfile,
    access_domain_digest: str,
) -> None:
    """Reject reuse whenever any component of the vector space or source scope changes."""

    if manifest.generation_id != generation_id:
        raise ValueError("dense index belongs to another corpus generation")
    if manifest.corpus_manifest_digest != corpus_manifest_digest:
        raise ValueError("dense index corpus manifest differs")
    if manifest.index_profile_digest != index_profile.digest:
        raise ValueError("dense index profile differs")
    if manifest.model_profile_digest != model_profile.digest:
        raise ValueError("dense index model profile differs")
    if manifest.projection_profile_digest != projection_profile.digest:
        raise ValueError("dense index projection profile differs")
    if manifest.matrix_profile_digest != matrix_profile.digest:
        raise ValueError("dense index matrix profile differs")
    if manifest.access_domain_digest != access_domain_digest:
        raise ValueError("dense index access domain differs")
    if index_profile.model_profile_digest != model_profile.digest:
        raise ValueError("index profile does not bind the selected model profile")
    if index_profile.projection_profile_digest != projection_profile.digest:
        raise ValueError("index profile does not bind the selected projection profile")
    if index_profile.matrix_profile_digest != matrix_profile.digest:
        raise ValueError("index profile does not bind the selected matrix profile")
    if model_profile.output_dimensions != matrix_profile.dimensions:
        raise ValueError("model and matrix dimensions differ")
    if model_profile.normalization != matrix_profile.normalization:
        raise ValueError("model and matrix normalization differ")


__all__ = [
    "DenseIndexBuildReceipt",
    "DenseIndexManifest",
    "DenseIndexMatrixProfile",
    "DenseIndexProfile",
    "DenseIndexRow",
    "DenseIndexRowMap",
    "DenseLaneObservation",
    "DenseQueryVector",
    "DenseQueryVectorBatch",
    "DenseQueryVectorNonReuseReason",
    "DenseQueryVectorScope",
    "DenseQueryVectorSearchWave",
    "DenseQueryVectorUseObservation",
    "DenseSearchHit",
    "EmbeddingBatchItem",
    "EmbeddingBatchRequest",
    "EmbeddingBatchResult",
    "EmbeddingMatrixDType",
    "EmbeddingModelProfile",
    "EmbeddingNormalization",
    "EmbeddingProjectedText",
    "EmbeddingProjectionInput",
    "EmbeddingProjectionProfile",
    "EmbeddingProvider",
    "EmbeddingProviderKind",
    "EmbeddingProviderReadiness",
    "EmbeddingReadinessState",
    "EmbeddingRepresentationKind",
    "EmbeddingVector",
    "FusedRetrievalHit",
    "FusionContribution",
    "FusionKind",
    "FusionMethodWeight",
    "FusionProfile",
    "LearnedRetrievalEvent",
    "LearnedRetrievalFailure",
    "LearnedRetrievalFailureCode",
    "LearnedRetrievalReadiness",
    "LocalEmbeddingCallReceipt",
    "LocalRerankerCallReceipt",
    "LocalSourceDisclosure",
    "RerankerInput",
    "RerankerKind",
    "RerankerObservation",
    "RerankerProfile",
    "RerankerScore",
    "RetrievalMethod",
    "project_embedding_passage",
    "project_embedding_query",
    "validate_dense_index_compatibility",
]
