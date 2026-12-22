"""Evidence-preserving compression and efficient-serving equivalence gates."""

from __future__ import annotations

import math
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.contracts import (
    ClaimSupportStatus,
    VerifiedClaimGraph,
    canonical_digest,
    text_digest,
)
from super_rag.retrieval.optimization_statistics import (
    OptimizationDirection,
    PairedOptimizationInterval,
    paired_optimization_interval,
)
from super_rag.runtime.executor import DeterministicRunResult


class ServingTechnique(StrEnum):
    extractive_compression = "extractive_compression"
    generated_compression = "generated_compression"
    sparse_attention = "sparse_attention"
    prompt_caching = "prompt_caching"
    speculative_decoding = "speculative_decoding"
    batched_verification = "batched_verification"


class ServingMode(StrEnum):
    shadow = "shadow"
    thorough = "thorough"


class ServingLane(StrEnum):
    exact_memory = "exact-memory"
    graph_only = "graph-only"
    fresh = "fresh"
    combined = "combined"


class ServingPerformanceObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    lane: ServingLane
    grounded_success: bool | None = None
    total_latency_ms: float = Field(ge=0, allow_inf_nan=False)
    queue_latency_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    time_to_first_evidence_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    time_to_first_token_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    stage_latency_ms: dict[str, float] = Field(default_factory=dict)
    retrieval_calls: int = Field(ge=0)
    model_calls: int | None = Field(default=None, ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    peak_rss_bytes: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _stage_latency_is_valid(self) -> ServingPerformanceObservation:
        if any(not math.isfinite(value) or value < 0 for value in self.stage_latency_ms.values()):
            raise ValueError("serving stage latencies must be finite and non-negative")
        return self


class DistributionSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    p50: float = Field(ge=0, allow_inf_nan=False)
    p95: float = Field(ge=0, allow_inf_nan=False)
    maximum: float = Field(ge=0, allow_inf_nan=False)


class ServingPerformanceSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    lanes: tuple[ServingLane, ...]
    case_count: int = Field(ge=1)
    grounded_success_observed_count: int = Field(ge=0)
    grounded_success_count: int = Field(ge=0)
    total_latency_ms: DistributionSummary
    queue_latency_ms: DistributionSummary | None
    time_to_first_evidence_ms: DistributionSummary | None
    time_to_first_token_ms: DistributionSummary | None
    stage_latency_ms: dict[str, DistributionSummary]
    mean_retrieval_calls: float = Field(ge=0, allow_inf_nan=False)
    mean_model_calls: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    mean_input_tokens: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    mean_output_tokens: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    peak_rss_bytes: int | None = Field(default=None, ge=0)
    work_per_grounded_success: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class EvidenceSpan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    span_id: str = Field(min_length=1, max_length=300)
    evidence_id: str = Field(min_length=1, max_length=300)
    text: str = Field(min_length=1, max_length=100_000)
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    claim_ids: tuple[str, ...] = ()
    qualifier_keys: tuple[str, ...] = ()
    conflict_ids: tuple[str, ...] = ()
    citation_labels: tuple[str, ...] = ()
    mandatory: bool = False

    @model_validator(mode="after")
    def _offsets_match_text(self) -> EvidenceSpan:
        if self.end_char - self.start_char != len(self.text):
            raise ValueError("evidence span offsets must match its exact text length")
        return self


class ExtractiveCompression(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    compression_id: str = Field(min_length=1, max_length=300)
    selected_spans: tuple[EvidenceSpan, ...]
    omitted_span_ids: tuple[str, ...]
    original_char_count: int = Field(ge=0)
    compressed_char_count: int = Field(ge=0)
    lossless_mandatory_fields: bool


class GeneratedSpanBinding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    generated_span_id: str = Field(min_length=1, max_length=300)
    generated_text: str = Field(min_length=1, max_length=100_000)
    source_span_ids: tuple[str, ...] = Field(min_length=1)
    claim_ids: tuple[str, ...] = Field(min_length=1)
    verifier_versions: tuple[str, ...] = Field(min_length=1)
    verification_passed: bool


class GeneratedCompression(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    compression_id: str = Field(min_length=1, max_length=300)
    generated_spans: tuple[GeneratedSpanBinding, ...] = Field(min_length=1)
    available_source_span_ids: tuple[str, ...] = Field(min_length=1)
    original_evidence_retained: bool

    @model_validator(mode="after")
    def _bindings_are_closed_and_verified(self) -> GeneratedCompression:
        available = set(self.available_source_span_ids)
        unknown = sorted(
            {
                source_id
                for span in self.generated_spans
                for source_id in span.source_span_ids
                if source_id not in available
            }
        )
        if unknown:
            raise ValueError(f"generated compression references unknown spans: {unknown}")
        if not self.original_evidence_retained:
            raise ValueError("generated compression must retain original evidence")
        if any(not span.verification_passed for span in self.generated_spans):
            raise ValueError("every generated compression span must pass verification")
        return self


class ServingCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    candidate_id: str = Field(min_length=1, max_length=300)
    technique: ServingTechnique
    mode: ServingMode
    backend_id: str = Field(min_length=1, max_length=300)
    corpus_generation_id: str = Field(min_length=1, max_length=300)
    implementation_version: str = Field(min_length=1, max_length=300)
    enabled_for_answers: bool = False

    @model_validator(mode="after")
    def _candidate_is_not_answer_active(self) -> ServingCandidate:
        if self.enabled_for_answers:
            raise ValueError("Phase 13 serving candidates are shadow or thorough only")
        return self


class ServingEquivalenceReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    report_id: str = Field(min_length=1, max_length=300)
    equivalent: bool
    changed_fields: tuple[str, ...]
    baseline_semantic_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    candidate_semantic_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


class ServingBenchmarkReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    candidate_id: str = Field(min_length=1, max_length=300)
    case_count: int = Field(ge=1)
    equivalence_reports: tuple[ServingEquivalenceReport, ...]
    latency_interval: PairedOptimizationInterval
    resource_interval: PairedOptimizationInterval
    all_semantic_outputs_equivalent: bool
    supports_promotion_review: bool


def compress_extractive(
    spans: tuple[EvidenceSpan, ...],
    *,
    maximum_chars: int,
) -> ExtractiveCompression:
    if maximum_chars <= 0:
        raise ValueError("compression budget must be positive")
    mandatory = tuple(span for span in spans if span.mandatory)
    mandatory_chars = sum(len(span.text) for span in mandatory)
    if mandatory_chars > maximum_chars:
        raise ValueError("mandatory claim, qualifier, conflict, or citation spans do not fit")
    selected = list(mandatory)
    selected_ids = {span.span_id for span in selected}
    used = mandatory_chars
    for span in spans:
        if span.span_id in selected_ids:
            continue
        if used + len(span.text) <= maximum_chars:
            selected.append(span)
            selected_ids.add(span.span_id)
            used += len(span.text)
    selected.sort(key=lambda span: (span.evidence_id, span.start_char, span.span_id))
    mandatory_fields_retained = all(
        span.span_id in selected_ids
        for span in spans
        if span.mandatory
        or span.claim_ids
        or span.qualifier_keys
        or span.conflict_ids
        or span.citation_labels
    )
    if not mandatory_fields_retained:
        raise ValueError("compression would lose a claim, qualifier, conflict, or citation")
    omitted_span_ids = tuple(span.span_id for span in spans if span.span_id not in selected_ids)
    payload = {
        "selected": [span.span_id for span in selected],
        "omitted": omitted_span_ids,
        "maximum_chars": maximum_chars,
    }
    return ExtractiveCompression(
        compression_id="extractive-compression:"
        + canonical_digest(payload).removeprefix("sha256:")[:40],
        selected_spans=tuple(selected),
        omitted_span_ids=omitted_span_ids,
        original_char_count=sum(len(span.text) for span in spans),
        compressed_char_count=used,
        lossless_mandatory_fields=True,
    )


def verify_generated_compression(
    *,
    bindings: tuple[GeneratedSpanBinding, ...],
    source_spans: tuple[EvidenceSpan, ...],
    verified_graph: VerifiedClaimGraph,
) -> GeneratedCompression:
    source_ids = {span.span_id for span in source_spans}
    accepted_claims = {
        decision.claim_id
        for decision in verified_graph.support_decisions
        if decision.status == ClaimSupportStatus.accepted
    }
    for binding in bindings:
        if not set(binding.source_span_ids).issubset(source_ids):
            raise ValueError("generated span references unavailable original evidence")
        if not set(binding.claim_ids).issubset(accepted_claims):
            raise ValueError("generated span references a claim that was not accepted")
    identity = canonical_digest(
        {
            "bindings": [binding.model_dump(mode="json") for binding in bindings],
            "source_span_ids": sorted(source_ids),
            "claim_graph": canonical_digest(verified_graph),
        }
    ).removeprefix("sha256:")[:40]
    return GeneratedCompression(
        compression_id=f"generated-compression:{identity}",
        generated_spans=bindings,
        available_source_span_ids=tuple(sorted(source_ids)),
        original_evidence_retained=True,
    )


def compare_serving_results(
    baseline: DeterministicRunResult,
    candidate: DeterministicRunResult,
) -> ServingEquivalenceReport:
    baseline_payload = _semantic_payload(baseline)
    candidate_payload = _semantic_payload(candidate)
    changed = tuple(
        field_name
        for field_name in baseline_payload
        if baseline_payload[field_name] != candidate_payload[field_name]
    )
    baseline_digest = canonical_digest(baseline_payload)
    candidate_digest = canonical_digest(candidate_payload)
    report_id = (
        "serving-equivalence:"
        + canonical_digest(
            {
                "baseline": baseline_digest,
                "candidate": candidate_digest,
                "changed": changed,
            }
        ).removeprefix("sha256:")[:40]
    )
    return ServingEquivalenceReport(
        report_id=report_id,
        equivalent=not changed,
        changed_fields=changed,
        baseline_semantic_digest=baseline_digest,
        candidate_semantic_digest=candidate_digest,
    )


def verification_batches(
    graph: VerifiedClaimGraph,
    *,
    batch_size: int,
) -> tuple[tuple[str, ...], ...]:
    if batch_size <= 0:
        raise ValueError("verification batch size must be positive")
    claim_ids = tuple(claim.claim_id for claim in graph.claims)
    return tuple(
        claim_ids[index : index + batch_size] for index in range(0, len(claim_ids), batch_size)
    )


def evaluate_serving_trials(
    *,
    candidate: ServingCandidate,
    baseline_results: tuple[DeterministicRunResult, ...],
    candidate_results: tuple[DeterministicRunResult, ...],
    baseline_latency_ms: tuple[float, ...],
    candidate_latency_ms: tuple[float, ...],
    baseline_resource_units: tuple[float, ...],
    candidate_resource_units: tuple[float, ...],
    iterations: int = 2_000,
    minimum_sample_size: int = 20,
) -> ServingBenchmarkReport:
    lengths = {
        len(baseline_results),
        len(candidate_results),
        len(baseline_latency_ms),
        len(candidate_latency_ms),
        len(baseline_resource_units),
        len(candidate_resource_units),
    }
    if len(lengths) != 1 or not baseline_results:
        raise ValueError("serving trials require equally sized non-empty paired observations")
    equivalence = tuple(
        compare_serving_results(before, after)
        for before, after in zip(baseline_results, candidate_results, strict=True)
    )
    latency_interval = paired_optimization_interval(
        list(baseline_latency_ms),
        list(candidate_latency_ms),
        iterations=iterations,
        minimum_sample_size=minimum_sample_size,
        direction=OptimizationDirection.lower_is_better,
    )
    resource_interval = paired_optimization_interval(
        list(baseline_resource_units),
        list(candidate_resource_units),
        iterations=iterations,
        minimum_sample_size=minimum_sample_size,
        direction=OptimizationDirection.lower_is_better,
    )
    all_equivalent = all(report.equivalent for report in equivalence)
    return ServingBenchmarkReport(
        candidate_id=candidate.candidate_id,
        case_count=len(equivalence),
        equivalence_reports=equivalence,
        latency_interval=latency_interval,
        resource_interval=resource_interval,
        all_semantic_outputs_equivalent=all_equivalent,
        supports_promotion_review=(
            all_equivalent
            and (latency_interval.supports_improvement or resource_interval.supports_improvement)
        ),
    )


def summarize_serving_performance(
    observations: tuple[ServingPerformanceObservation, ...],
) -> ServingPerformanceSummary:
    if not observations:
        raise ValueError("serving performance summary requires observations")
    stage_names = sorted(
        {stage for observation in observations for stage in observation.stage_latency_ms}
    )
    observed_success: list[bool] = [
        bool(observation.grounded_success)
        for observation in observations
        if observation.grounded_success is not None
    ]
    successes = sum(1 for value in observed_success if value)
    total_work = _complete_work(observations)
    count = len(observations)
    return ServingPerformanceSummary(
        lanes=tuple(sorted({item.lane for item in observations}, key=lambda lane: lane.value)),
        case_count=count,
        grounded_success_observed_count=len(observed_success),
        grounded_success_count=successes,
        total_latency_ms=_distribution([item.total_latency_ms for item in observations]),
        queue_latency_ms=_optional_distribution(
            [item.queue_latency_ms for item in observations]
        ),
        time_to_first_evidence_ms=_optional_distribution(
            [item.time_to_first_evidence_ms for item in observations]
        ),
        time_to_first_token_ms=_optional_distribution(
            [item.time_to_first_token_ms for item in observations]
        ),
        stage_latency_ms={
            stage: _distribution(
                [item.stage_latency_ms.get(stage, 0.0) for item in observations]
            )
            for stage in stage_names
        },
        mean_retrieval_calls=sum(item.retrieval_calls for item in observations) / count,
        mean_model_calls=_complete_optional_mean(
            [item.model_calls for item in observations]
        ),
        mean_input_tokens=_complete_optional_mean(
            [item.input_tokens for item in observations]
        ),
        mean_output_tokens=_complete_optional_mean(
            [item.output_tokens for item in observations]
        ),
        peak_rss_bytes=_complete_optional_max(
            [item.peak_rss_bytes for item in observations]
        ),
        work_per_grounded_success=(
            total_work / successes
            if total_work is not None
            and successes
            and len(observed_success) == len(observations)
            else None
        ),
    )


def _complete_optional_mean(values: list[int | None]) -> float | None:
    if any(value is None for value in values):
        return None
    observed = [value for value in values if value is not None]
    return sum(observed) / len(observed)


def _complete_optional_max(values: list[int | None]) -> int | None:
    if any(value is None for value in values):
        return None
    observed = [value for value in values if value is not None]
    return max(observed)


def _complete_work(
    observations: tuple[ServingPerformanceObservation, ...],
) -> float | None:
    total = 0.0
    for observation in observations:
        if (
            observation.model_calls is None
            or observation.input_tokens is None
            or observation.output_tokens is None
        ):
            return None
        total += (
            observation.retrieval_calls
            + observation.model_calls
            + (observation.input_tokens + observation.output_tokens) / 1_000
        )
    return total


def _optional_distribution(values: list[float | None]) -> DistributionSummary | None:
    observed = [value for value in values if value is not None]
    return _distribution(observed) if observed else None


def _distribution(values: list[float]) -> DistributionSummary:
    if not values:
        raise ValueError("distribution summary requires observations")
    ordered = sorted(values)
    return DistributionSummary(
        p50=_nearest_rank(ordered, 0.50),
        p95=_nearest_rank(ordered, 0.95),
        maximum=ordered[-1],
    )


def _nearest_rank(ordered: list[float], quantile: float) -> float:
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return ordered[index]


def _semantic_payload(result: DeterministicRunResult) -> dict[str, object]:
    graph = result.verified_claim_graph
    artifacts = result.final_answer_artifacts
    claims = (
        []
        if graph is None
        else [
            {
                "claim_id": claim.claim_id,
                "text_digest": text_digest(claim.text),
                "qualifiers": claim.qualifiers.model_dump(mode="json"),
            }
            for claim in graph.claims
        ]
    )
    support = (
        []
        if graph is None
        else [
            {
                "claim_id": decision.claim_id,
                "status": decision.status.value,
                "source_evidence_ids": decision.source_evidence_ids,
                "source_leaf_ids": decision.source_leaf_ids,
            }
            for decision in graph.support_decisions
        ]
    )
    return {
        "terminal_kind": result.terminal_outcome.kind.value,
        "terminal_status": result.terminal_outcome.status.value,
        "claims": claims,
        "support": support,
        "conflicts": []
        if graph is None
        else [
            edge.model_dump(mode="json")
            for edge in graph.edges
            if edge.edge_type.value == "conflicts_with"
        ],
        "answer_binding": None if artifacts is None else artifacts.binding.model_dump(mode="json"),
        "citations": []
        if artifacts is None
        else sorted(
            {
                evidence_id
                for sentence in artifacts.binding.sentences
                for evidence_id in sentence.evidence_ids
            }
        ),
        "audit_passed": None if artifacts is None else artifacts.audit.passed,
        "disclosure": None if artifacts is None else artifacts.disclosure.model_dump(mode="json"),
    }


__all__ = [
    "DistributionSummary",
    "EvidenceSpan",
    "ExtractiveCompression",
    "GeneratedCompression",
    "GeneratedSpanBinding",
    "ServingBenchmarkReport",
    "ServingCandidate",
    "ServingEquivalenceReport",
    "ServingLane",
    "ServingMode",
    "ServingPerformanceObservation",
    "ServingPerformanceSummary",
    "ServingTechnique",
    "compare_serving_results",
    "compress_extractive",
    "evaluate_serving_trials",
    "summarize_serving_performance",
    "verification_batches",
    "verify_generated_compression",
]
