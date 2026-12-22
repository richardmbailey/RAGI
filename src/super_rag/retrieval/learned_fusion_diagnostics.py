"""Opt-in, bounded diagnostics for pre-reranker hybrid retrieval waves.

The diagnostic records candidate identities, ranks, numeric scores, and fusion
contributions. It does not record query text, passage text, or answer material.
Callers should create one collector for one question and share it across that
question's retrieval providers.
"""

from __future__ import annotations

from threading import Lock
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.contracts.base import SHA256_PATTERN
from super_rag.retrieval.learned_retrieval_contracts import FusionContribution, RetrievalMethod

MAX_DIAGNOSTIC_LANES_PER_METHOD = 7
MAX_DIAGNOSTIC_HITS_PER_LANE = 200
MAX_DIAGNOSTIC_CANDIDATES_PER_WAVE = (
    2 * MAX_DIAGNOSTIC_LANES_PER_METHOD * MAX_DIAGNOSTIC_HITS_PER_LANE
)
MAX_DIAGNOSTIC_WAVES_PER_QUESTION = 32
MAX_DIAGNOSTIC_CANDIDATES_PER_QUESTION = 10_000
MAX_DIAGNOSTIC_LANE_HITS_PER_QUESTION = 20_000


class _FrozenDiagnostic(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RetrievalLaneHitDiagnostic(_FrozenDiagnostic):
    method: RetrievalMethod
    lane_id: str = Field(min_length=1, max_length=500)
    index_document_id: str = Field(min_length=1, max_length=500)
    native_rank: int = Field(ge=1)
    native_score: float = Field(allow_inf_nan=False)


class RetrievalLanePoolDiagnostic(_FrozenDiagnostic):
    method: RetrievalMethod
    lane_id: str = Field(min_length=1, max_length=500)
    hits: tuple[RetrievalLaneHitDiagnostic, ...] = Field(
        default_factory=tuple,
        max_length=MAX_DIAGNOSTIC_HITS_PER_LANE,
    )
    omitted_hit_count: int = Field(default=0, ge=0)


class RetrievalLaneQueryDigest(_FrozenDiagnostic):
    """One retrieval lane identity linked to a query digest, without query text."""

    lane_id: str = Field(min_length=1, max_length=500)
    query_digest: str = Field(pattern=SHA256_PATTERN)


class FusedCandidateDiagnostic(_FrozenDiagnostic):
    index_document_id: str = Field(min_length=1, max_length=500)
    lane_hits: tuple[RetrievalLaneHitDiagnostic, ...] = Field(
        default_factory=tuple,
        max_length=2 * MAX_DIAGNOSTIC_LANES_PER_METHOD,
    )
    contributions: tuple[FusionContribution, ...] = Field(
        min_length=1,
        max_length=2 * MAX_DIAGNOSTIC_LANES_PER_METHOD,
    )
    total_score: float = Field(ge=0.0, allow_inf_nan=False)
    selection_rank: int = Field(ge=1)
    fused_rank: int = Field(ge=1)
    selection_status: Literal["selected", "below_result_depth"]
    details_truncated: bool = False

    @model_validator(mode="after")
    def _score_matches_contributions_when_complete(self) -> FusedCandidateDiagnostic:
        if not self.details_truncated:
            expected = sum(item.rrf_contribution for item in self.contributions)
            if abs(self.total_score - expected) > 1e-12:
                raise ValueError("candidate diagnostic score differs from its contributions")
        if any(item.index_document_id != self.index_document_id for item in self.lane_hits):
            raise ValueError("candidate diagnostic lane hit identifies another candidate")
        return self


class RetrievalFusionWaveDiagnostic(_FrozenDiagnostic):
    """One content-safe, pre-reranker trace for a single retrieval wave."""

    capture_ordinal: int = Field(default=0, ge=0)
    wave_id: str = Field(pattern=SHA256_PATTERN)
    generation_id: str = Field(min_length=1, max_length=200)
    paragraph_index_digest: str = Field(pattern=SHA256_PATTERN)
    dense_index_id: str = Field(min_length=1, max_length=500)
    dense_index_profile_id: str = Field(min_length=1, max_length=300)
    dense_model_profile_digest: str = Field(pattern=SHA256_PATTERN)
    retrieval_profile_id: str = Field(min_length=1, max_length=200)
    retrieval_profile_digest: str = Field(pattern=SHA256_PATTERN)
    fusion_profile_id: str = Field(min_length=1, max_length=300)
    fusion_profile_digest: str = Field(pattern=SHA256_PATTERN)
    reranker_profile_id: str | None = Field(default=None, max_length=300)
    reranker_profile_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    candidate_depth: int = Field(ge=1, le=10_000)
    result_depth: int = Field(ge=1, le=1_000)
    lane_query_digests: tuple[RetrievalLaneQueryDigest, ...] = Field(
        default_factory=tuple,
        max_length=2 * MAX_DIAGNOSTIC_LANES_PER_METHOD,
    )
    lane_pools: tuple[RetrievalLanePoolDiagnostic, ...] = Field(
        default_factory=tuple,
        max_length=2 * MAX_DIAGNOSTIC_LANES_PER_METHOD,
    )
    candidates: tuple[FusedCandidateDiagnostic, ...] = Field(
        default_factory=tuple,
        max_length=MAX_DIAGNOSTIC_CANDIDATES_PER_WAVE,
    )
    omitted_lane_pool_count: int = Field(default=0, ge=0)
    omitted_candidate_count: int = Field(default=0, ge=0)
    truncated: bool = False

    @model_validator(mode="after")
    def _reranker_identity_is_paired(self) -> RetrievalFusionWaveDiagnostic:
        if (self.reranker_profile_id is None) != (self.reranker_profile_digest is None):
            raise ValueError("retrieval diagnostic reranker identity is incomplete")
        if self.result_depth > self.candidate_depth:
            raise ValueError("retrieval diagnostic result depth exceeds candidate depth")
        lane_ids = tuple(item.lane_id for item in self.lane_query_digests)
        if len(lane_ids) != len(set(lane_ids)):
            raise ValueError("retrieval diagnostic repeats a lane query digest")
        return self


class RetrievalFusionDiagnosticSnapshot(_FrozenDiagnostic):
    waves: tuple[RetrievalFusionWaveDiagnostic, ...] = Field(
        default_factory=tuple,
        max_length=MAX_DIAGNOSTIC_WAVES_PER_QUESTION,
    )
    omitted_wave_count: int = Field(default=0, ge=0)
    omitted_candidate_count: int = Field(default=0, ge=0)
    omitted_lane_hit_count: int = Field(default=0, ge=0)
    truncated: bool = False


class RetrievalFusionDiagnosticCollector:
    """Collect opt-in fusion traces under fixed per-question resource limits."""

    def __init__(
        self,
        *,
        maximum_waves: int = MAX_DIAGNOSTIC_WAVES_PER_QUESTION,
        maximum_candidates: int = MAX_DIAGNOSTIC_CANDIDATES_PER_QUESTION,
        maximum_lane_hits: int = MAX_DIAGNOSTIC_LANE_HITS_PER_QUESTION,
    ) -> None:
        if not 1 <= maximum_waves <= MAX_DIAGNOSTIC_WAVES_PER_QUESTION:
            raise ValueError("retrieval diagnostic wave limit is outside its supported bound")
        if not 1 <= maximum_candidates <= MAX_DIAGNOSTIC_CANDIDATES_PER_QUESTION:
            raise ValueError("retrieval diagnostic candidate limit is outside its supported bound")
        if not 1 <= maximum_lane_hits <= MAX_DIAGNOSTIC_LANE_HITS_PER_QUESTION:
            raise ValueError("retrieval diagnostic lane-hit limit is outside its supported bound")
        self._maximum_waves = maximum_waves
        self._maximum_candidates = maximum_candidates
        self._maximum_lane_hits = maximum_lane_hits
        self._waves: list[RetrievalFusionWaveDiagnostic] = []
        self._candidate_count = 0
        self._lane_hit_count = 0
        self._omitted_wave_count = 0
        self._omitted_candidate_count = 0
        self._omitted_lane_hit_count = 0
        self._truncated = False
        self._lock = Lock()

    def record(self, trace: RetrievalFusionWaveDiagnostic) -> None:
        """Add one wave, clipping the capture rather than changing retrieval."""

        with self._lock:
            if len(self._waves) >= self._maximum_waves:
                self._omitted_wave_count += 1
                self._truncated = True
                return

            remaining_candidates = self._maximum_candidates - self._candidate_count
            candidates = trace.candidates[:remaining_candidates]
            omitted_candidates = (
                trace.omitted_candidate_count + len(trace.candidates) - len(candidates)
            )
            remaining_lane_hits = self._maximum_lane_hits - self._lane_hit_count
            lane_pools: list[RetrievalLanePoolDiagnostic] = []
            omitted_lane_hits = 0
            for pool in trace.lane_pools:
                hits = pool.hits[:remaining_lane_hits]
                remaining_lane_hits -= len(hits)
                omitted = pool.omitted_hit_count + len(pool.hits) - len(hits)
                omitted_lane_hits += omitted
                lane_pools.append(
                    pool.model_copy(update={"hits": hits, "omitted_hit_count": omitted})
                )
            is_truncated = trace.truncated or omitted_candidates > 0 or omitted_lane_hits > 0
            captured = RetrievalFusionWaveDiagnostic.model_validate(
                {
                    **trace.model_dump(mode="python"),
                    "capture_ordinal": len(self._waves) + 1,
                    "lane_pools": tuple(lane_pools),
                    "candidates": candidates,
                    "omitted_candidate_count": omitted_candidates,
                    "omitted_lane_pool_count": trace.omitted_lane_pool_count,
                    "truncated": is_truncated,
                }
            )
            self._waves.append(captured)
            self._candidate_count += len(candidates)
            self._lane_hit_count += sum(len(item.hits) for item in lane_pools)
            self._omitted_candidate_count += omitted_candidates
            self._omitted_lane_hit_count += omitted_lane_hits
            self._truncated = self._truncated or is_truncated

    def snapshot(self) -> RetrievalFusionDiagnosticSnapshot:
        """Return the bounded diagnostic captured for this question so far."""

        with self._lock:
            return RetrievalFusionDiagnosticSnapshot(
                waves=tuple(self._waves),
                omitted_wave_count=self._omitted_wave_count,
                omitted_candidate_count=self._omitted_candidate_count,
                omitted_lane_hit_count=self._omitted_lane_hit_count,
                truncated=self._truncated,
            )


__all__ = [
    "MAX_DIAGNOSTIC_CANDIDATES_PER_WAVE",
    "MAX_DIAGNOSTIC_HITS_PER_LANE",
    "MAX_DIAGNOSTIC_LANES_PER_METHOD",
    "MAX_DIAGNOSTIC_LANE_HITS_PER_QUESTION",
    "MAX_DIAGNOSTIC_WAVES_PER_QUESTION",
    "FusedCandidateDiagnostic",
    "RetrievalFusionDiagnosticCollector",
    "RetrievalFusionDiagnosticSnapshot",
    "RetrievalFusionWaveDiagnostic",
    "RetrievalLaneHitDiagnostic",
    "RetrievalLanePoolDiagnostic",
    "RetrievalLaneQueryDigest",
]
