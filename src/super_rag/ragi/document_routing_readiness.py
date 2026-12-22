"""Content-safe readiness projection for explicit document-routing indexes."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from super_rag.ragi.contracts import (
    JobKind,
    JobRecord,
    JobState,
    LearnedArtifactKind,
    LearnedComponentReadinessView,
)
from super_rag.ragi.database import RagiDatabase
from super_rag.retrieval.artifact_io import _safe_read
from super_rag.retrieval.learned_index_store import PersistentLearnedDenseIndexStore
from super_rag.retrieval.learned_profiles import LearnedIndexProfileBundle
from super_rag.retrieval.learned_retrieval_contracts import (
    DenseIndexManifest,
    EmbeddingReadinessState,
    EmbeddingRepresentationKind,
)


def validate_document_routing_profiles(bundle: LearnedIndexProfileBundle) -> None:
    """Reject a passage bundle passed through the explicit routing-only boundary."""

    if bundle.projection.representation_kinds != (
        EmbeddingRepresentationKind.document_routing,
    ):
        raise ValueError("document-routing readiness requires one routing-only projection")
    if (
        bundle.index.model_profile_digest != bundle.model.digest
        or bundle.index.projection_profile_digest != bundle.projection.digest
        or bundle.index.matrix_profile_digest != bundle.matrix.digest
    ):
        raise ValueError("document-routing profile bundle identities are inconsistent")


def document_routing_readiness(
    *,
    library_root: Path,
    database: RagiDatabase,
    generation_id: str | None,
    profiles: LearnedIndexProfileBundle,
) -> LearnedComponentReadinessView:
    """Classify one exact routing profile without exposing content or opening it for search."""

    validate_document_routing_profiles(profiles)
    profile_digest = profiles.index.digest
    if generation_id is None:
        return LearnedComponentReadinessView(
            kind=LearnedArtifactKind.dense,
            required=True,
            state="corpus_not_ready",
            component_profile_digest=profile_digest,
            reason_code="document_routing_corpus_not_ready",
        )

    jobs = tuple(
        job
        for job in database.list_jobs(kind=JobKind.dense_index)
        if job.generation_id == generation_id
        and job.component_profile_digest == profile_digest
    )
    active_jobs = tuple(
        job
        for job in jobs
        if job.state in {JobState.queued, JobState.leased, JobState.running}
    )
    latest = jobs[0] if jobs else None
    retryable = (
        latest if latest is not None and latest.state == JobState.retryable_failure else None
    )
    terminal = (
        latest if latest is not None and latest.state == JobState.terminal_failure else None
    )
    if len(active_jobs) > 1:
        return _view(
            generation_id=generation_id,
            profile_digest=profile_digest,
            state="failed",
            reason_code="document_routing_duplicate_active_jobs",
        )
    active = active_jobs[0] if active_jobs else None
    if active is not None:
        return _view(
            generation_id=generation_id,
            profile_digest=profile_digest,
            state="indexing",
            active_job=active,
            reason_code="document_routing_indexing",
        )
    if retryable is not None or terminal is not None:
        return _view(
            generation_id=generation_id,
            profile_digest=profile_digest,
            state="failed",
            retryable_job=retryable,
            terminal_job=terminal if retryable is None else None,
            reason_code="document_routing_build_failed",
        )

    store = PersistentLearnedDenseIndexStore(library_root)
    status = store.status(generation_id, profile_digest)
    if status.state in {
        EmbeddingReadinessState.ready,
        EmbeddingReadinessState.deactivated,
    }:
        try:
            manifest = store.validate_stored_files(generation_id, profile_digest)
        except (OSError, ValueError):
            return _view(
                generation_id=generation_id,
                profile_digest=profile_digest,
                state="failed",
                reason_code="document_routing_artifact_invalid",
            )
        state: Literal["ready", "deactivated"] = (
            "deactivated"
            if status.state == EmbeddingReadinessState.deactivated
            else "ready"
        )
        return _view(
            generation_id=generation_id,
            profile_digest=profile_digest,
            state=state,
            manifest_digest=manifest.manifest_digest,
            reason_code=(
                "document_routing_deactivated" if state == "deactivated" else None
            ),
        )
    if status.state == EmbeddingReadinessState.failed:
        return _view(
            generation_id=generation_id,
            profile_digest=profile_digest,
            state="failed",
            reason_code="document_routing_artifact_invalid",
        )
    if _has_valid_predecessor(store, generation_id, profile_digest):
        return _view(
            generation_id=generation_id,
            profile_digest=profile_digest,
            state="not_ready",
            reason_code="document_routing_index_stale",
        )
    return _view(
        generation_id=generation_id,
        profile_digest=profile_digest,
        state="not_ready",
        reason_code="document_routing_index_missing",
    )


def _view(
    *,
    generation_id: str,
    profile_digest: str,
    state: Literal["not_ready", "indexing", "ready", "deactivated", "failed"],
    manifest_digest: str | None = None,
    active_job: JobRecord | None = None,
    retryable_job: JobRecord | None = None,
    terminal_job: JobRecord | None = None,
    reason_code: str | None = None,
) -> LearnedComponentReadinessView:
    return LearnedComponentReadinessView(
        kind=LearnedArtifactKind.dense,
        required=True,
        state=state,
        generation_id=generation_id,
        component_profile_digest=profile_digest,
        manifest_digest=manifest_digest,
        active_job=active_job,
        retryable_job=retryable_job,
        terminal_job=terminal_job,
        reason_code=reason_code,
    )


def _has_valid_predecessor(
    store: PersistentLearnedDenseIndexStore,
    generation_id: str,
    profile_digest: str,
) -> bool:
    profile_component = profile_digest.removeprefix("sha256:")
    for path in sorted(store.indexes.glob(f"*/{profile_component}/manifest.json")):
        try:
            manifest = DenseIndexManifest.model_validate_json(_safe_read(path, 256 * 1024))
        except (OSError, ValueError):
            continue
        if (
            manifest.index_profile_digest == profile_digest
            and manifest.generation_id != generation_id
        ):
            try:
                store.validate_stored_files(
                    manifest.generation_id,
                    manifest.index_profile_digest,
                )
            except (OSError, ValueError):
                continue
            return True
    return False


__all__ = [
    "document_routing_readiness",
    "validate_document_routing_profiles",
]
