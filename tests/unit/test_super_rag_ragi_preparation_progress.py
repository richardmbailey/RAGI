"""Non-blocking preparation-progress relay tests."""

from __future__ import annotations

from threading import Event

from super_rag.ragi.contracts import (
    JobKind,
    JobProgressSnapshot,
    JobRecord,
    JobState,
    LearnedArtifactKind,
    LearnedComponentReadinessView,
    LearnedProviderReadinessView,
    PreparationProgressStage,
    PreparationProgressStatus,
    PreparationProgressUnit,
)
from super_rag.ragi.preparation_progress import (
    LatestValueProgressRelay,
    present_corpus_preparation,
)

_DIGEST = "sha256:" + "1" * 64
_GENERATION = "generation:active"


def _component(
    kind: LearnedArtifactKind,
    *,
    state: str,
    percent: int | None = None,
    required: bool = True,
) -> LearnedComponentReadinessView:
    job_kind = (
        JobKind.dense_index
        if kind == LearnedArtifactKind.dense
        else JobKind.internal_reference_projection
    )
    active_job = None
    progress = None
    if state == "indexing":
        active_job = JobRecord(
            job_id=f"job:{kind.value}",
            kind=job_kind,
            state=JobState.running,
            created_at="2026-08-28T10:00:00Z",
            updated_at="2026-08-28T10:00:00Z",
            attempt_count=1,
            generation_id=_GENERATION,
            component_profile_digest=_DIGEST,
            idempotency_key=f"test:{kind.value}",
            lease_owner="test",
            lease_expires_at="2026-08-28T10:05:00Z",
        )
        if percent is not None:
            stage = (
                PreparationProgressStage.embedding_passages
                if kind == LearnedArtifactKind.dense
                else PreparationProgressStage.mapping_references
            )
            completed = 0 if percent == 0 else percent
            progress = JobProgressSnapshot(
                job_id=active_job.job_id,
                job_kind=job_kind,
                attempt_number=1,
                stage=stage,
                status=PreparationProgressStatus.running,
                completed_units=completed,
                total_units=100,
                unit=PreparationProgressUnit.passages,
                percent=(
                    5 + 90 * completed // 100
                    if kind == LearnedArtifactKind.dense
                    else 95 * completed // 100
                ),
                revision=percent + 1,
                updated_at="2026-08-28T10:00:00Z",
            )
    return LearnedComponentReadinessView(
        kind=kind,
        required=required,
        state=state,
        generation_id=_GENERATION if required else None,
        component_profile_digest=_DIGEST if required else None,
        manifest_digest=_DIGEST if state in {"ready", "deactivated"} else None,
        active_job=active_job,
        progress=progress,
    )


def test_latest_value_relay_does_not_block_producer_and_coalesces_pending_updates() -> None:
    entered_sink = Event()
    release_sink = Event()
    recorded: list[int] = []

    def slow_sink(value: int) -> None:
        recorded.append(value)
        if value == 1:
            entered_sink.set()
            assert release_sink.wait(timeout=2)

    relay = LatestValueProgressRelay(slow_sink, thread_name="test-progress-relay")
    assert relay.publish(1) is True
    assert entered_sink.wait(timeout=2)

    assert relay.publish(2) is True
    assert relay.publish(3) is True
    release_sink.set()
    relay.close(timeout=2)

    assert recorded == [1, 3]
    assert relay.coalesced_count == 1


def test_latest_value_relay_contains_recorder_errors_and_closes_cleanly() -> None:
    def failing_sink(_value: int) -> None:
        raise RuntimeError("database unavailable")

    relay = LatestValueProgressRelay(failing_sink, thread_name="test-failing-relay")
    assert relay.publish(1) is True
    relay.close(timeout=2)

    assert isinstance(relay.last_error, RuntimeError)
    assert relay.publish(2) is False


def test_corpus_progress_weights_required_components_and_reserves_final_validation() -> None:
    view = present_corpus_preparation(
        generation_id=_GENERATION,
        overall_state="indexing",
        provider=LearnedProviderReadinessView(required=True, state="ready"),
        components=(
            _component(LearnedArtifactKind.dense, state="indexing", percent=50),
            _component(LearnedArtifactKind.internal_references, state="ready"),
        ),
        revision=12,
    )

    # The dense job-local progress is 50% through its embedding stage, or 50% overall.
    # 15 completed reference points plus half of 80 dense points maps to 55 of 95.
    assert view.percent == 55
    assert view.state == "indexing"
    assert view.generation_id == _GENERATION


def test_corpus_progress_renormalizes_when_references_are_disabled() -> None:
    view = present_corpus_preparation(
        generation_id=_GENERATION,
        overall_state="indexing",
        provider=LearnedProviderReadinessView(required=True, state="ready"),
        components=(
            _component(LearnedArtifactKind.dense, state="indexing", percent=50),
            _component(
                LearnedArtifactKind.internal_references,
                state="disabled",
                required=False,
            ),
        ),
        revision=4,
    )

    assert view.percent == 47
    assert len(view.components) == 1


def test_corpus_progress_is_indeterminate_for_unknown_active_total_or_provider_block() -> None:
    unknown = present_corpus_preparation(
        generation_id=_GENERATION,
        overall_state="indexing",
        provider=LearnedProviderReadinessView(required=True, state="ready"),
        components=(
            _component(LearnedArtifactKind.dense, state="indexing"),
            _component(LearnedArtifactKind.internal_references, state="ready"),
        ),
        revision=2,
    )
    blocked = present_corpus_preparation(
        generation_id=_GENERATION,
        overall_state="not_ready",
        provider=LearnedProviderReadinessView(required=True, state="not_ready"),
        components=(
            _component(LearnedArtifactKind.dense, state="not_ready"),
            _component(LearnedArtifactKind.internal_references, state="ready"),
        ),
        revision=3,
    )

    assert unknown.state == "indexing"
    assert unknown.percent is None
    assert blocked.state == "blocked"
    assert blocked.percent is None


def test_corpus_progress_is_monotonic_for_monotonic_component_units() -> None:
    percentages = []
    for completed in range(0, 101):
        view = present_corpus_preparation(
            generation_id=_GENERATION,
            overall_state="indexing",
            provider=LearnedProviderReadinessView(required=True, state="ready"),
            components=(
                _component(
                    LearnedArtifactKind.dense,
                    state="indexing",
                    percent=completed,
                ),
                _component(LearnedArtifactKind.internal_references, state="ready"),
            ),
            revision=completed,
        )
        percentages.append(view.percent)

    assert percentages == sorted(percentages)
    assert percentages[-1] == 91
    ready = present_corpus_preparation(
        generation_id=_GENERATION,
        overall_state="ready",
        provider=LearnedProviderReadinessView(required=True, state="ready"),
        components=(
            _component(LearnedArtifactKind.dense, state="ready"),
            _component(LearnedArtifactKind.internal_references, state="ready"),
        ),
        revision=102,
    )
    assert ready.percent == 100
