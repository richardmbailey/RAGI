"""Content-safe bounded concurrency for independent semantic work.

The runner remains responsible for deciding what work is legal.  This module only
validates an already-authorized wave, admits bounded provider capacity, executes each
branch, and returns results in the original stable order.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from enum import StrEnum
from typing import TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.answer_detail import (
    SourceScopeEvidenceDossier,
    SourceScopeWorkItem,
)
from super_rag.retrieval.contracts import canonical_digest

ResultT = TypeVar("ResultT")


class _FrozenContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SemanticConcurrencyPolicy(_FrozenContract):
    """Immutable maximums for one semantic scope wave."""

    schema_version: str = "ragi-semantic-concurrency-policy.v1"
    policy_id: str = Field(min_length=1, max_length=300)
    maximum_scope_work_items: int = Field(default=4, ge=1, le=8)
    maximum_wave_evidence_aliases: int = Field(default=500, ge=1, le=4_000)
    maximum_wave_context_characters: int = Field(default=500_000, ge=1, le=2_000_000)
    maximum_request_width: int = Field(default=1, ge=1, le=2)
    process_provider_capacity: int = Field(default=1, ge=1, le=2)
    governor_class: str = "cancellable-fifo.v1"
    lease_estimate_policy: str = "binding-initial-estimates.v1"
    progress_schema: str = "scope-wave-progress.v1"

    @model_validator(mode="after")
    def _capacity_can_support_request_width(self) -> SemanticConcurrencyPolicy:
        if self.process_provider_capacity < self.maximum_request_width:
            raise ValueError("provider capacity cannot be lower than the profile width")
        return self

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


SERIAL_SCOPE_CONCURRENCY_POLICY = SemanticConcurrencyPolicy(
    policy_id="ragi-scope-concurrency-serial.v1",
)

PARALLEL_SCOPE_CONCURRENCY_POLICY = SemanticConcurrencyPolicy(
    policy_id="ragi-scope-concurrency-codex-width-two.v1",
    maximum_request_width=2,
    process_provider_capacity=2,
)


class SemanticWaveStage(StrEnum):
    source_scope_evidence_assessment = "source_scope_evidence_assessment"


class SemanticBranchStatus(StrEnum):
    queued = "queued"
    running = "running"
    completed = "completed"
    failed = "failed"
    cancelled = "cancelled"
    discarded = "discarded"


class SemanticWaveDisposition(StrEnum):
    joined = "joined"
    fallback_combined = "fallback_combined"
    cancelled = "cancelled"


class SemanticWaveLeaseState(StrEnum):
    reserved = "reserved"
    committed = "committed"
    released = "released"
    expired = "expired"


class SemanticWaveBudgetLease(_FrozenContract):
    """Content-safe snapshot of one atomic request-budget reservation."""

    schema_version: str = "ragi-semantic-wave-budget-lease.v1"
    lease_id: str = Field(min_length=1, max_length=300)
    request_id: str = Field(min_length=1, max_length=300)
    state: SemanticWaveLeaseState
    reserved_attempts: int = Field(ge=0, le=100)
    reserved_completed_calls: int = Field(ge=0, le=100)
    reserved_input_tokens: int = Field(ge=0)
    reserved_output_tokens: int = Field(ge=0)
    reserved_wall_seconds: float = Field(ge=0)
    consumed_attempts: int = Field(default=0, ge=0, le=100)
    committed_calls: int = Field(default=0, ge=0, le=100)
    committed_input_tokens: int = Field(default=0, ge=0)
    committed_output_tokens: int = Field(default=0, ge=0)


class SemanticScopeWave(_FrozenContract):
    schema_version: str = "ragi-semantic-scope-wave.v1"
    wave_id: str = Field(min_length=1, max_length=300)
    request_id: str = Field(min_length=1, max_length=300)
    semantic_profile_id: str = Field(min_length=1, max_length=300)
    corpus_generation_id: str = Field(min_length=1, max_length=300)
    access_scope_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    disclosure_policy_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    provider_identity_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    stage: SemanticWaveStage = SemanticWaveStage.source_scope_evidence_assessment
    work_item_ids: tuple[str, ...] = Field(min_length=1, max_length=8)
    maximum_width: int = Field(ge=1, le=2)
    policy_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


class SemanticBranchTiming(_FrozenContract):
    schema_version: str = "ragi-semantic-branch-timing.v1"
    work_item_id: str = Field(min_length=1, max_length=300)
    stable_ordinal: int = Field(ge=1, le=8)
    status: SemanticBranchStatus
    queued_ns: int = Field(ge=0)
    started_ns: int | None = Field(default=None, ge=0)
    completed_ns: int | None = Field(default=None, ge=0)
    failure_code: str | None = Field(default=None, max_length=200)

    @model_validator(mode="after")
    def _timestamps_are_ordered(self) -> SemanticBranchTiming:
        if self.started_ns is not None and self.started_ns < self.queued_ns:
            raise ValueError("branch started before it was queued")
        if self.completed_ns is not None:
            if self.started_ns is None or self.completed_ns < self.started_ns:
                raise ValueError("branch completion timestamp is invalid")
        return self


class SemanticWaveMetrics(_FrozenContract):
    schema_version: str = "ragi-semantic-wave-metrics.v1"
    configured_width: int = Field(ge=1, le=2)
    effective_width: int = Field(ge=1, le=2)
    work_item_count: int = Field(ge=1, le=8)
    elapsed_ms: float = Field(ge=0)
    summed_branch_ms: float = Field(ge=0)
    overlap_ms: float = Field(ge=0)
    maximum_active_branches: int = Field(ge=0, le=2)
    contention_limited: bool = False


class SemanticScopeWaveResult(_FrozenContract):
    schema_version: str = "ragi-semantic-scope-wave-result.v1"
    wave_id: str = Field(min_length=1, max_length=300)
    wave_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    disposition: SemanticWaveDisposition
    dossiers: tuple[SourceScopeEvidenceDossier, ...] = Field(default_factory=tuple)
    branch_timings: tuple[SemanticBranchTiming, ...] = Field(min_length=1, max_length=8)
    metrics: SemanticWaveMetrics
    failure_code: str | None = Field(default=None, max_length=200)


class ProviderGovernorSnapshot(_FrozenContract):
    schema_version: str = "ragi-provider-governor-snapshot.v1"
    capacity: int = Field(ge=1, le=64)
    active: int = Field(ge=0, le=64)
    queued: int = Field(ge=0)
    high_water_mark: int = Field(ge=0, le=64)
    admitted_total: int = Field(ge=0)
    cancelled_waiters: int = Field(ge=0)


class ProviderCapacityLease:
    """One exactly-once capacity grant returned by a FIFO governor."""

    def __init__(self, governor: ProviderConcurrencyGovernor, ticket: int) -> None:
        self._governor = governor
        self.ticket = ticket
        self._released = False
        self._lock = threading.Lock()

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
        self._governor._release()

    def __enter__(self) -> ProviderCapacityLease:
        return self

    def __exit__(self, *_args: object) -> None:
        self.release()


class ProviderConcurrencyGovernor:
    """A cancellable FIFO capacity gate shared by every request in one application."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1 or capacity > 64:
            raise ValueError("provider governor capacity must be between 1 and 64")
        self.capacity = capacity
        self._condition = threading.Condition()
        self._queue: deque[int] = deque()
        self._next_ticket = 1
        self._active = 0
        self._high_water = 0
        self._admitted_total = 0
        self._cancelled_waiters = 0

    def acquire(
        self,
        *,
        cancellation: threading.Event,
        timeout_seconds: float | None = None,
    ) -> ProviderCapacityLease:
        deadline = None if timeout_seconds is None else time.monotonic() + timeout_seconds
        with self._condition:
            ticket = self._next_ticket
            self._next_ticket += 1
            self._queue.append(ticket)
            while True:
                if cancellation.is_set():
                    self._remove_waiter(ticket)
                    self._cancelled_waiters += 1
                    self._condition.notify_all()
                    raise InterruptedError("provider_capacity_wait_cancelled")
                is_front = bool(self._queue) and self._queue[0] == ticket
                if is_front and self._active < self.capacity:
                    self._queue.popleft()
                    self._active += 1
                    self._admitted_total += 1
                    self._high_water = max(self._high_water, self._active)
                    return ProviderCapacityLease(self, ticket)
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    self._remove_waiter(ticket)
                    self._condition.notify_all()
                    raise TimeoutError("provider_capacity_wait_timeout")
                self._condition.wait(timeout=min(0.05, remaining) if remaining else 0.05)

    def _remove_waiter(self, ticket: int) -> None:
        try:
            self._queue.remove(ticket)
        except ValueError:
            pass

    def _release(self) -> None:
        with self._condition:
            if self._active <= 0:
                raise RuntimeError("provider capacity released without an active lease")
            self._active -= 1
            self._condition.notify_all()

    def snapshot(self) -> ProviderGovernorSnapshot:
        with self._condition:
            return ProviderGovernorSnapshot(
                capacity=self.capacity,
                active=self._active,
                queued=len(self._queue),
                high_water_mark=self._high_water,
                admitted_total=self._admitted_total,
                cancelled_waiters=self._cancelled_waiters,
            )


def build_scope_wave(
    *,
    work_items: tuple[SourceScopeWorkItem, ...],
    policy: SemanticConcurrencyPolicy,
    effective_width: int | None = None,
) -> SemanticScopeWave:
    """Validate a closed work set and compile its content-safe wave identity."""

    if not work_items:
        raise ValueError("a semantic scope wave requires at least one work item")
    if len(work_items) > policy.maximum_scope_work_items:
        raise ValueError("semantic scope wave exceeds its work-item ceiling")
    ordered = sorted(work_items, key=lambda item: item.stable_ordinal)
    if [item.stable_ordinal for item in ordered] != list(range(1, len(ordered) + 1)):
        raise ValueError("scope wave ordinals must be contiguous")
    first = ordered[0]
    for item in ordered:
        for field_name in (
            "request_id",
            "semantic_profile_id",
            "corpus_generation_id",
            "access_scope_digest",
            "disclosure_policy_digest",
            "provider_identity_digest",
        ):
            if getattr(item, field_name) != getattr(first, field_name):
                raise ValueError(f"scope wave has mixed {field_name}")
    if len({item.work_item_id for item in ordered}) != len(ordered):
        raise ValueError("scope wave work identities must be unique")
    if len({item.document_id for item in ordered}) != len(ordered):
        raise ValueError("scope wave document scopes must be disjoint")
    seen_evidence: set[str] = set()
    total_context_characters = 0
    for item in ordered:
        overlap = seen_evidence.intersection(item.evidence_aliases)
        if overlap:
            raise ValueError("scope wave evidence scopes must be disjoint")
        seen_evidence.update(item.evidence_aliases)
        total_context_characters += item.estimated_context_characters
    if len(seen_evidence) > policy.maximum_wave_evidence_aliases:
        raise ValueError("semantic scope wave exceeds its evidence ceiling")
    if total_context_characters > policy.maximum_wave_context_characters:
        raise ValueError("semantic scope wave exceeds its context ceiling")
    selected_width = min(
        effective_width or policy.maximum_request_width,
        policy.maximum_request_width,
        len(ordered),
    )
    wave_material = {
        "request_id": first.request_id,
        "semantic_profile_id": first.semantic_profile_id,
        "work_item_ids": [item.work_item_id for item in ordered],
        "policy_digest": policy.digest,
    }
    return SemanticScopeWave(
        wave_id=f"scope-wave:{canonical_digest(wave_material)[-24:]}",
        request_id=first.request_id,
        semantic_profile_id=first.semantic_profile_id,
        corpus_generation_id=first.corpus_generation_id,
        access_scope_digest=first.access_scope_digest,
        disclosure_policy_digest=first.disclosure_policy_digest,
        provider_identity_digest=first.provider_identity_digest,
        work_item_ids=tuple(item.work_item_id for item in ordered),
        maximum_width=selected_width,
        policy_digest=policy.digest,
    )


def _overlap_ms(intervals: list[tuple[int, int]]) -> float:
    points = sorted(
        [(start, 1) for start, _end in intervals]
        + [(end, -1) for _start, end in intervals],
        key=lambda item: (item[0], item[1]),
    )
    active = 0
    previous: int | None = None
    overlap = 0
    for timestamp, delta in points:
        if previous is not None and active > 1:
            overlap += timestamp - previous
        active += delta
        previous = timestamp
    return overlap / 1_000_000


def execute_scope_wave(
    *,
    wave: SemanticScopeWave,
    work_items: tuple[SourceScopeWorkItem, ...],
    execute_branch: Callable[[SourceScopeWorkItem, threading.Event], SourceScopeEvidenceDossier],
    request_cancellation: threading.Event,
) -> SemanticScopeWaveResult:
    """Execute every admitted branch, reap all children, and retain stable order."""

    expected = {item.work_item_id: item for item in work_items}
    if tuple(item.work_item_id for item in work_items) != wave.work_item_ids:
        raise ValueError("scope wave execution work set differs from admission")
    wave_started = time.perf_counter_ns()
    queued_at = {item.work_item_id: time.perf_counter_ns() for item in work_items}
    child_cancellations = {item.work_item_id: threading.Event() for item in work_items}
    active_lock = threading.Lock()
    active = 0
    maximum_active = 0
    timings: dict[str, SemanticBranchTiming] = {}
    dossiers: dict[str, SourceScopeEvidenceDossier] = {}
    failures: dict[str, BaseException] = {}
    interrupts: list[BaseException] = []

    def run(item: SourceScopeWorkItem) -> SourceScopeEvidenceDossier:
        nonlocal active, maximum_active
        started = time.perf_counter_ns()
        with active_lock:
            active += 1
            maximum_active = max(maximum_active, active)
        try:
            if request_cancellation.is_set():
                child_cancellations[item.work_item_id].set()
            dossier = execute_branch(item, child_cancellations[item.work_item_id])
            if dossier.work_item != item:
                raise ValueError("scope branch returned a foreign work identity")
            completed = time.perf_counter_ns()
            timings[item.work_item_id] = SemanticBranchTiming(
                work_item_id=item.work_item_id,
                stable_ordinal=item.stable_ordinal,
                status=SemanticBranchStatus.completed,
                queued_ns=queued_at[item.work_item_id],
                started_ns=started,
                completed_ns=completed,
            )
            return dossier
        except BaseException as exc:
            completed = time.perf_counter_ns()
            request_cancelled = request_cancellation.is_set()
            sibling_aborted = (
                not request_cancelled
                and child_cancellations[item.work_item_id].is_set()
            )
            timings[item.work_item_id] = SemanticBranchTiming(
                work_item_id=item.work_item_id,
                stable_ordinal=item.stable_ordinal,
                status=(
                    SemanticBranchStatus.cancelled
                    if request_cancelled
                    else SemanticBranchStatus.discarded
                    if sibling_aborted
                    else SemanticBranchStatus.failed
                ),
                queued_ns=queued_at[item.work_item_id],
                started_ns=started,
                completed_ns=completed,
                failure_code=(
                    "request_cancelled"
                    if request_cancelled
                    else "internal_sibling_abort"
                    if sibling_aborted
                    else type(exc).__name__
                ),
            )
            raise
        finally:
            with active_lock:
                active -= 1

    futures: dict[Future[SourceScopeEvidenceDossier], SourceScopeWorkItem] = {}
    with ThreadPoolExecutor(
        max_workers=wave.maximum_width,
        thread_name_prefix="ragi-scope-wave",
    ) as pool:
        for item in work_items:
            futures[pool.submit(run, item)] = item
        pending = set(futures)
        while pending:
            if request_cancellation.is_set():
                for event in child_cancellations.values():
                    event.set()
            done, pending = wait(pending, timeout=0.02)
            for future in done:
                item = futures[future]
                try:
                    dossiers[item.work_item_id] = future.result()
                except BaseException as exc:
                    failures[item.work_item_id] = exc
                    if not isinstance(exc, Exception):
                        interrupts.append(exc)
                    for pending_future in pending:
                        child_cancellations[futures[pending_future].work_item_id].set()

    if interrupts:
        raise interrupts[0]
    completed_at = time.perf_counter_ns()
    ordered_timings = tuple(timings[item.work_item_id] for item in work_items)
    intervals = [
        (item.started_ns, item.completed_ns)
        for item in ordered_timings
        if item.started_ns is not None and item.completed_ns is not None
    ]
    elapsed_ms = (completed_at - wave_started) / 1_000_000
    summed_ms = sum((end - start) / 1_000_000 for start, end in intervals)
    metrics = SemanticWaveMetrics(
        configured_width=wave.maximum_width,
        effective_width=min(wave.maximum_width, maximum_active or 1),
        work_item_count=len(work_items),
        elapsed_ms=elapsed_ms,
        summed_branch_ms=summed_ms,
        overlap_ms=_overlap_ms(intervals),
        maximum_active_branches=maximum_active,
        contention_limited=wave.maximum_width > 1 and maximum_active < 2,
    )
    if request_cancellation.is_set():
        disposition = SemanticWaveDisposition.cancelled
        failure_code = "request_cancelled"
        ordered_dossiers: tuple[SourceScopeEvidenceDossier, ...] = ()
    elif failures:
        disposition = SemanticWaveDisposition.fallback_combined
        failure_code = "scope_reader_failure"
        ordered_dossiers = ()
    else:
        ordered_dossiers = tuple(dossiers[item.work_item_id] for item in work_items)
        if set(dossiers) != set(expected):
            raise ValueError("scope wave did not settle its exact admitted work set")
        disposition = SemanticWaveDisposition.joined
        failure_code = None
    return SemanticScopeWaveResult(
        wave_id=wave.wave_id,
        wave_digest=wave.digest,
        disposition=disposition,
        dossiers=ordered_dossiers,
        branch_timings=ordered_timings,
        metrics=metrics,
        failure_code=failure_code,
    )


__all__ = [
    "PARALLEL_SCOPE_CONCURRENCY_POLICY",
    "SERIAL_SCOPE_CONCURRENCY_POLICY",
    "ProviderConcurrencyGovernor",
    "ProviderGovernorSnapshot",
    "SemanticBranchStatus",
    "SemanticConcurrencyPolicy",
    "SemanticScopeWave",
    "SemanticScopeWaveResult",
    "SemanticWaveBudgetLease",
    "SemanticWaveDisposition",
    "SemanticWaveLeaseState",
    "SemanticWaveMetrics",
    "build_scope_wave",
    "execute_scope_wave",
]
