"""Preparation progress relays and generation-bound corpus presentation."""

from __future__ import annotations

from collections.abc import Sequence

from super_rag.ingestion.progress import LatestValueProgressRelay
from super_rag.ragi.contracts import (
    CorpusPreparationProgressView,
    LearnedArtifactKind,
    LearnedComponentReadinessView,
    LearnedProviderReadinessView,
)

_COMPONENT_WEIGHTS = {
    LearnedArtifactKind.lexical: 5,
    LearnedArtifactKind.internal_references: 15,
    LearnedArtifactKind.dense: 75,
}


def present_corpus_preparation(
    *,
    generation_id: str,
    overall_state: str,
    provider: LearnedProviderReadinessView,
    components: Sequence[LearnedComponentReadinessView],
    revision: int,
) -> CorpusPreparationProgressView:
    """Combine independently durable component work without merging job identities."""
    required = tuple(component for component in components if component.required)
    if not required:
        raise ValueError("corpus preparation requires a component")
    if any(component.generation_id != generation_id for component in required):
        raise ValueError("corpus preparation component generation differs")

    if overall_state == "ready":
        return CorpusPreparationProgressView(
            generation_id=generation_id,
            state="ready",
            percent=100,
            components=required,
            revision=revision,
        )

    failed = any(component.state == "failed" for component in required)
    dense_required = next(
        (component for component in required if component.kind == LearnedArtifactKind.dense),
        None,
    )
    provider_blocked = (
        dense_required is not None
        and dense_required.state != "ready"
        and provider.state == "not_ready"
    )
    deactivated = any(component.state == "deactivated" for component in required)
    if provider_blocked or deactivated:
        return CorpusPreparationProgressView(
            generation_id=generation_id,
            state="blocked",
            components=required,
            revision=revision,
        )
    if failed:
        return CorpusPreparationProgressView(
            generation_id=generation_id,
            state="failed",
            percent=_aggregate_percent(required),
            components=required,
            revision=revision,
        )

    active = tuple(component for component in required if component.state == "indexing")
    if active:
        determinate = all(
            component.progress is not None and component.progress.total_units is not None
            for component in active
        )
        return CorpusPreparationProgressView(
            generation_id=generation_id,
            state="indexing",
            percent=_aggregate_percent(required) if determinate else None,
            active_stage=(active[0].progress.stage if active[0].progress is not None else None),
            components=required,
            revision=revision,
        )

    return CorpusPreparationProgressView(
        generation_id=generation_id,
        state="waiting",
        percent=_aggregate_percent(required),
        components=required,
        revision=revision,
    )


def _aggregate_percent(components: Sequence[LearnedComponentReadinessView]) -> int:
    total_weight = sum(_COMPONENT_WEIGHTS[component.kind] for component in components)
    weighted_completion = 0
    for component in components:
        if component.state == "ready":
            completion = 100
        elif component.progress is not None and component.progress.percent is not None:
            completion = component.progress.percent
        else:
            completion = 0
        weighted_completion += _COMPONENT_WEIGHTS[component.kind] * completion
    return (95 * weighted_completion) // (total_weight * 100)

__all__ = ["LatestValueProgressRelay", "present_corpus_preparation"]
