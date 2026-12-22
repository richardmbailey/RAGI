"""Versioned RAGI application profiles and matched component-knockout analysis."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.contracts import canonical_digest


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class IntegratedComponent(StrEnum):
    reconstruction = "reconstruction"
    retrieval = "retrieval"
    evidence_selection = "evidence_selection"
    synthesis = "synthesis"
    factuality = "factuality"
    memory = "memory"
    efficiency = "efficiency"


class ComponentDisposition(StrEnum):
    experimental = "experimental"
    promoted = "promoted"
    retained_baseline = "retained_baseline"


class ComponentBinding(_FrozenModel):
    component: IntegratedComponent
    active_profile_id: str = Field(min_length=1, max_length=500)
    knockout_profile_id: str = Field(min_length=1, max_length=500)
    disposition: ComponentDisposition
    reader_facing: bool
    decision_evidence_id: str = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def _knockout_is_distinct(self) -> ComponentBinding:
        if self.active_profile_id == self.knockout_profile_id:
            raise ValueError("component knockout must identify a distinct control")
        return self


class IntegratedRagiProfile(_FrozenModel):
    schema_version: Literal["ragi-integrated-profile.v1"] = "ragi-integrated-profile.v1"
    profile_id: str = Field(min_length=1, max_length=300)
    profile_version: int = Field(ge=1)
    bindings: tuple[ComponentBinding, ...]
    reader_family_agnostic: bool = True
    profile_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _complete_and_authentic(self) -> IntegratedRagiProfile:
        components = [binding.component for binding in self.bindings]
        if len(components) != len(set(components)):
            raise ValueError("integrated profile contains a duplicate component")
        if set(components) != set(IntegratedComponent):
            missing = sorted(item.value for item in set(IntegratedComponent) - set(components))
            raise ValueError(f"integrated profile is missing components: {missing}")
        if tuple(components) != tuple(IntegratedComponent):
            raise ValueError("integrated profile components must use canonical order")
        expected = integrated_profile_digest(
            profile_id=self.profile_id,
            profile_version=self.profile_version,
            bindings=self.bindings,
            reader_family_agnostic=self.reader_family_agnostic,
        )
        if self.profile_digest != expected:
            raise ValueError("integrated profile digest does not match its component bindings")
        return self

    def binding(self, component: IntegratedComponent) -> ComponentBinding:
        return next(item for item in self.bindings if item.component == component)


def integrated_profile_digest(
    *,
    profile_id: str,
    profile_version: int,
    bindings: tuple[ComponentBinding, ...],
    reader_family_agnostic: bool,
) -> str:
    return canonical_digest(
        {
            "profile_id": profile_id,
            "profile_version": profile_version,
            "bindings": [item.model_dump(mode="json") for item in bindings],
            "reader_family_agnostic": reader_family_agnostic,
        }
    )


def build_integrated_profile(
    *,
    profile_id: str,
    profile_version: int,
    bindings: tuple[ComponentBinding, ...],
    reader_family_agnostic: bool = True,
) -> IntegratedRagiProfile:
    return IntegratedRagiProfile(
        profile_id=profile_id,
        profile_version=profile_version,
        bindings=bindings,
        reader_family_agnostic=reader_family_agnostic,
        profile_digest=integrated_profile_digest(
            profile_id=profile_id,
            profile_version=profile_version,
            bindings=bindings,
            reader_family_agnostic=reader_family_agnostic,
        ),
    )


PRODUCTION_INTEGRATED_PROFILE = build_integrated_profile(
    profile_id="ragi-performance-first-integrated.v1",
    profile_version=1,
    bindings=(
        ComponentBinding(
            component=IntegratedComponent.reconstruction,
            active_profile_id="ragi-contained-reconstruction-cross-check.v1",
            knockout_profile_id="ragi-contained-reconstruction-reference.v1",
            disposition=ComponentDisposition.promoted,
            reader_facing=False,
            decision_evidence_id="phase-05-pdf-reconstruction",
        ),
        ComponentBinding(
            component=IntegratedComponent.retrieval,
            active_profile_id="ragi-bm25-table-routing.v1",
            knockout_profile_id="local-library-bm25-reference.v1",
            disposition=ComponentDisposition.promoted,
            reader_facing=False,
            decision_evidence_id="phase-03-and-phase-05-retrieval",
        ),
        ComponentBinding(
            component=IntegratedComponent.evidence_selection,
            active_profile_id="ragi-closed-source-bound-evidence-selection.v1",
            knockout_profile_id="ragi-ranked-prefix-selection-control.v1",
            disposition=ComponentDisposition.retained_baseline,
            reader_facing=False,
            decision_evidence_id="phase-03-evidence-set-recovery",
        ),
        ComponentBinding(
            component=IntegratedComponent.synthesis,
            active_profile_id="ragi-claim-aligned-extractive-synthesis.v1",
            knockout_profile_id="ragi-direct-evidence-render-control.v1",
            disposition=ComponentDisposition.retained_baseline,
            reader_facing=True,
            decision_evidence_id="phase-02-citation-and-synthesis",
        ),
        ComponentBinding(
            component=IntegratedComponent.factuality,
            active_profile_id="ragi-deterministic-source-bound-answerability.v1",
            knockout_profile_id="ragi-coverage-only-answerability-control.v1",
            disposition=ComponentDisposition.retained_baseline,
            reader_facing=True,
            decision_evidence_id="phase-04-factual-answerability",
        ),
        ComponentBinding(
            component=IntegratedComponent.memory,
            active_profile_id="ragi-evidence-lanes-production.v1",
            knockout_profile_id="ragi-evidence-lanes-evaluation-001-shortcut-0.v1",
            disposition=ComponentDisposition.promoted,
            reader_facing=False,
            decision_evidence_id="phase-06-question-graph-memory",
        ),
        ComponentBinding(
            component=IntegratedComponent.efficiency,
            active_profile_id="ragi-library-efficiency-production.v1",
            knockout_profile_id="ragi-library-efficiency-thorough-control.v1",
            disposition=ComponentDisposition.promoted,
            reader_facing=False,
            decision_evidence_id="phase-07-efficient-serving",
        ),
    ),
)


SEMANTIC_READER_CANDIDATE_PROFILE = build_integrated_profile(
    profile_id="ragi-semantic-reader-candidate.v1",
    profile_version=1,
    bindings=tuple(
        ComponentBinding(
            component=binding.component,
            active_profile_id=(
                "ragi-semantic-requirement-claim-plan.v1"
                if binding.component == IntegratedComponent.synthesis
                else binding.active_profile_id
            ),
            knockout_profile_id=(
                binding.active_profile_id
                if binding.component == IntegratedComponent.synthesis
                else binding.knockout_profile_id
            ),
            disposition=(
                ComponentDisposition.experimental
                if binding.component == IntegratedComponent.synthesis
                else binding.disposition
            ),
            reader_facing=binding.reader_facing,
            decision_evidence_id=(
                "phase-02-semantic-reader-candidate"
                if binding.component == IntegratedComponent.synthesis
                else binding.decision_evidence_id
            ),
        )
        for binding in PRODUCTION_INTEGRATED_PROFILE.bindings
    ),
)


POST_DRAFT_VERIFICATION_CANDIDATE_PROFILE = build_integrated_profile(
    profile_id="ragi-post-draft-verification-candidate.v1",
    profile_version=1,
    bindings=tuple(
        ComponentBinding(
            component=binding.component,
            active_profile_id=(
                "ragi-post-draft-source-verification.v1"
                if binding.component == IntegratedComponent.factuality
                else binding.active_profile_id
            ),
            knockout_profile_id=(
                PRODUCTION_INTEGRATED_PROFILE.binding(
                    IntegratedComponent.factuality
                ).active_profile_id
                if binding.component == IntegratedComponent.factuality
                else binding.knockout_profile_id
            ),
            disposition=(
                ComponentDisposition.experimental
                if binding.component == IntegratedComponent.factuality
                else binding.disposition
            ),
            reader_facing=binding.reader_facing,
            decision_evidence_id=(
                "phase-04c-post-draft-claim-verification"
                if binding.component == IntegratedComponent.factuality
                else binding.decision_evidence_id
            ),
        )
        for binding in SEMANTIC_READER_CANDIDATE_PROFILE.bindings
    ),
)


POST_DRAFT_VERIFICATION_CANDIDATE_PROFILE_V2 = build_integrated_profile(
    profile_id="ragi-post-draft-verification-candidate.v2",
    profile_version=2,
    bindings=tuple(
        ComponentBinding(
            component=binding.component,
            active_profile_id=(
                "ragi-post-draft-source-verification.v2"
                if binding.component == IntegratedComponent.factuality
                else binding.active_profile_id
            ),
            knockout_profile_id=(
                PRODUCTION_INTEGRATED_PROFILE.binding(
                    IntegratedComponent.factuality
                ).active_profile_id
                if binding.component == IntegratedComponent.factuality
                else binding.knockout_profile_id
            ),
            disposition=(
                ComponentDisposition.experimental
                if binding.component == IntegratedComponent.factuality
                else binding.disposition
            ),
            reader_facing=binding.reader_facing,
            decision_evidence_id=(
                "phase-04d-post-draft-closure-repairs"
                if binding.component == IntegratedComponent.factuality
                else binding.decision_evidence_id
            ),
        )
        for binding in SEMANTIC_READER_CANDIDATE_PROFILE.bindings
    ),
)


POST_DRAFT_VERIFICATION_CANDIDATE_PROFILE_V3 = build_integrated_profile(
    profile_id="ragi-post-draft-verification-candidate.v3",
    profile_version=3,
    bindings=tuple(
        ComponentBinding(
            component=binding.component,
            active_profile_id=(
                "ragi-post-draft-source-batched-verification.v1"
                if binding.component == IntegratedComponent.factuality
                else binding.active_profile_id
            ),
            knockout_profile_id=(
                PRODUCTION_INTEGRATED_PROFILE.binding(
                    IntegratedComponent.factuality
                ).active_profile_id
                if binding.component == IntegratedComponent.factuality
                else binding.knockout_profile_id
            ),
            disposition=(
                ComponentDisposition.experimental
                if binding.component == IntegratedComponent.factuality
                else binding.disposition
            ),
            reader_facing=binding.reader_facing,
            decision_evidence_id=(
                "phase-04e-post-draft-source-batching"
                if binding.component == IntegratedComponent.factuality
                else binding.decision_evidence_id
            ),
        )
        for binding in SEMANTIC_READER_CANDIDATE_PROFILE.bindings
    ),
)


POST_DRAFT_VERIFICATION_CANDIDATE_PROFILE_V4 = build_integrated_profile(
    profile_id="ragi-post-draft-verification-candidate.v4",
    profile_version=4,
    bindings=tuple(
        ComponentBinding(
            component=binding.component,
            active_profile_id=(
                "ragi-post-draft-source-batched-verification.v2"
                if binding.component == IntegratedComponent.factuality
                else binding.active_profile_id
            ),
            knockout_profile_id=(
                PRODUCTION_INTEGRATED_PROFILE.binding(
                    IntegratedComponent.factuality
                ).active_profile_id
                if binding.component == IntegratedComponent.factuality
                else binding.knockout_profile_id
            ),
            disposition=(
                ComponentDisposition.experimental
                if binding.component == IntegratedComponent.factuality
                else binding.disposition
            ),
            reader_facing=binding.reader_facing,
            decision_evidence_id=(
                "phase-04f-post-draft-source-batch-throughput"
                if binding.component == IntegratedComponent.factuality
                else binding.decision_evidence_id
            ),
        )
        for binding in SEMANTIC_READER_CANDIDATE_PROFILE.bindings
    ),
)


PARAGRAPH_CHILD_PARENT_SEMANTIC_READER_PROFILE = build_integrated_profile(
    profile_id="ragi-paragraph-child-parent-semantic-reader.v1",
    profile_version=1,
    bindings=tuple(
        ComponentBinding(
            component=binding.component,
            active_profile_id=(
                "ragi-bm25-paragraph-child-parent.v1"
                if binding.component == IntegratedComponent.retrieval
                else binding.active_profile_id
            ),
            knockout_profile_id=(
                "ragi-bm25-table-routing.v1"
                if binding.component == IntegratedComponent.retrieval
                else binding.knockout_profile_id
            ),
            disposition=(
                ComponentDisposition.promoted
                if binding.component == IntegratedComponent.retrieval
                else binding.disposition
            ),
            reader_facing=binding.reader_facing,
            decision_evidence_id=(
                "ragi-paragraph-chunking-phase-05-promotion"
                if binding.component == IntegratedComponent.retrieval
                else binding.decision_evidence_id
            ),
        )
        for binding in SEMANTIC_READER_CANDIDATE_PROFILE.bindings
    ),
)


QUERY_PLANNED_WALKING_SKELETON_PROFILE = build_integrated_profile(
    profile_id="ragi-query-planned-walking-skeleton.v1",
    profile_version=1,
    bindings=tuple(
        ComponentBinding(
            component=binding.component,
            active_profile_id=(
                "ragi-query-planned-semantic-claim-plan.v1"
                if binding.component == IntegratedComponent.synthesis
                else "ragi-evidence-lanes-query-planned.v1"
                if binding.component == IntegratedComponent.memory
                else binding.active_profile_id
            ),
            knockout_profile_id=(
                binding.active_profile_id
                if binding.component
                in {
                    IntegratedComponent.synthesis,
                    IntegratedComponent.memory,
                }
                else binding.knockout_profile_id
            ),
            disposition=(
                ComponentDisposition.experimental
                if binding.component
                in {
                    IntegratedComponent.synthesis,
                    IntegratedComponent.memory,
                }
                else binding.disposition
            ),
            reader_facing=binding.reader_facing,
            decision_evidence_id=(
                "ragi-query-decomposition-phase-01"
                if binding.component
                in {
                    IntegratedComponent.synthesis,
                    IntegratedComponent.memory,
                }
                else binding.decision_evidence_id
            ),
        )
        for binding in PARAGRAPH_CHILD_PARENT_SEMANTIC_READER_PROFILE.bindings
    ),
)


QUERY_PLANNED_REQUIREMENT_WAVE_PROFILE = build_integrated_profile(
    profile_id="ragi-query-planned-requirement-wave.v1",
    profile_version=1,
    bindings=tuple(
        ComponentBinding(
            component=binding.component,
            active_profile_id=(
                "ragi-bm25-paragraph-requirement-wave.v1"
                if binding.component == IntegratedComponent.retrieval
                else binding.active_profile_id
            ),
            knockout_profile_id=(
                "ragi-bm25-paragraph-child-parent.v1"
                if binding.component == IntegratedComponent.retrieval
                else binding.knockout_profile_id
            ),
            disposition=(
                ComponentDisposition.experimental
                if binding.component == IntegratedComponent.retrieval
                else binding.disposition
            ),
            reader_facing=binding.reader_facing,
            decision_evidence_id=(
                "ragi-query-decomposition-phase-03"
                if binding.component == IntegratedComponent.retrieval
                else binding.decision_evidence_id
            ),
        )
        for binding in QUERY_PLANNED_WALKING_SKELETON_PROFILE.bindings
    ),
)


def semantic_pipeline_integrated_profile(semantic_profile_id: str) -> IntegratedRagiProfile:
    """Bind one coherent semantic profile to every answer-facing component."""

    adaptive_memory_profile_id = (
        "ragi-evidence-lanes-adaptive-answer-contract.v2"
        if semantic_profile_id.endswith(
            (
                "semantic-pipeline.v2",
                "semantic-pipeline.v3",
                "semantic-pipeline.v4",
                "semantic-pipeline.v5",
            )
        )
        else None
    )

    return build_integrated_profile(
        profile_id=f"integrated:{semantic_profile_id}",
        profile_version=1,
        bindings=tuple(
            ComponentBinding(
                component=binding.component,
                active_profile_id=(
                    semantic_profile_id
                    if binding.component
                    in {
                        IntegratedComponent.evidence_selection,
                        IntegratedComponent.synthesis,
                        IntegratedComponent.factuality,
                    }
                    else adaptive_memory_profile_id
                    if binding.component == IntegratedComponent.memory
                    and adaptive_memory_profile_id is not None
                    else binding.active_profile_id
                ),
                knockout_profile_id=(
                    binding.active_profile_id
                    if binding.component
                    in {
                        IntegratedComponent.evidence_selection,
                        IntegratedComponent.synthesis,
                        IntegratedComponent.factuality,
                    }
                    else binding.knockout_profile_id
                ),
                disposition=ComponentDisposition.promoted,
                reader_facing=binding.reader_facing,
                decision_evidence_id="ragi-codex-semantic-pipeline-phase-09",
            )
            for binding in QUERY_PLANNED_REQUIREMENT_WAVE_PROFILE.bindings
        ),
        reader_family_agnostic=False,
    )


def named_integrated_profiles() -> dict[str, IntegratedRagiProfile]:
    return {
        profile.profile_id: profile
        for profile in (
            PRODUCTION_INTEGRATED_PROFILE,
            SEMANTIC_READER_CANDIDATE_PROFILE,
            POST_DRAFT_VERIFICATION_CANDIDATE_PROFILE,
            POST_DRAFT_VERIFICATION_CANDIDATE_PROFILE_V2,
            POST_DRAFT_VERIFICATION_CANDIDATE_PROFILE_V3,
            POST_DRAFT_VERIFICATION_CANDIDATE_PROFILE_V4,
            PARAGRAPH_CHILD_PARENT_SEMANTIC_READER_PROFILE,
            QUERY_PLANNED_WALKING_SKELETON_PROFILE,
            QUERY_PLANNED_REQUIREMENT_WAVE_PROFILE,
        )
    }


def integrated_profile_by_id(profile_id: str) -> IntegratedRagiProfile:
    try:
        return named_integrated_profiles()[profile_id]
    except KeyError as exc:
        raise ValueError(f"unknown integrated RAGI profile: {profile_id}") from exc


class MatchedRunConditions(_FrozenModel):
    source_set_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    source_group_ids: tuple[str, ...] = Field(min_length=1)
    reader_id: str = Field(min_length=1, max_length=300)
    reader_depth: int = Field(ge=1, le=500)
    context_budget: int = Field(ge=1)
    output_budget: int = Field(ge=1)
    hardware_id: str = Field(min_length=1, max_length=500)
    starting_wiki_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    starting_graph_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _unique_source_groups(self) -> MatchedRunConditions:
        if len(self.source_group_ids) != len(set(self.source_group_ids)):
            raise ValueError("matched run contains duplicate source groups")
        return self


class SurfaceScore(_FrozenModel):
    surface_id: str = Field(min_length=1, max_length=300)
    successes: int = Field(ge=0)
    case_count: int = Field(ge=1)

    @model_validator(mode="after")
    def _successes_fit(self) -> SurfaceScore:
        if self.successes > self.case_count:
            raise ValueError("surface successes cannot exceed case count")
        return self


class IntegratedAblationObservation(_FrozenModel):
    observation_id: str = Field(min_length=1, max_length=300)
    profile_id: str = Field(min_length=1, max_length=300)
    omitted_component: IntegratedComponent | None
    conditions: MatchedRunConditions
    scores: tuple[SurfaceScore, ...] = Field(min_length=1)
    p95_latency_ms: float = Field(ge=0)
    model_calls: int = Field(ge=0)
    retrieval_calls: int = Field(ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    critical_failure_count: int = Field(default=0, ge=0)
    artifact_digests: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _surfaces_and_digests_are_unique(self) -> IntegratedAblationObservation:
        surfaces = [item.surface_id for item in self.scores]
        if len(surfaces) != len(set(surfaces)):
            raise ValueError("ablation observation contains duplicate surfaces")
        if len(self.artifact_digests) != len(set(self.artifact_digests)):
            raise ValueError("ablation observation contains duplicate artifacts")
        if any(not item.startswith("sha256:") or len(item) != 71 for item in self.artifact_digests):
            raise ValueError("ablation artifacts require SHA-256 digests")
        return self

    @property
    def grounded_success_rate(self) -> float:
        successes = sum(item.successes for item in self.scores)
        cases = sum(item.case_count for item in self.scores)
        return successes / cases


class ComponentEffect(_FrozenModel):
    component: IntegratedComponent
    active_success_rate: float = Field(ge=0, le=1)
    knockout_success_rate: float = Field(ge=0, le=1)
    quality_delta: float = Field(ge=-1, le=1)
    p95_latency_delta_ms: float
    model_call_delta: int
    retrieval_call_delta: int
    unique_value_demonstrated: bool
    blocking_regression: bool


class IntegratedAblationReport(_FrozenModel):
    schema_version: Literal["ragi-integrated-ablation-report.v1"] = (
        "ragi-integrated-ablation-report.v1"
    )
    profile_id: str
    profile_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    effects: tuple[ComponentEffect, ...]
    retained_components: tuple[IntegratedComponent, ...]
    interaction_regressions: tuple[str, ...]
    passes_gate: bool


def analyze_sequential_ablation(
    *,
    profile: IntegratedRagiProfile,
    observations: tuple[IntegratedAblationObservation, ...],
) -> IntegratedAblationReport:
    baselines = [item for item in observations if item.omitted_component is None]
    if len(baselines) != 1:
        raise ValueError("integrated ablation requires exactly one complete-profile run")
    active = baselines[0]
    if active.profile_id != profile.profile_id:
        raise ValueError("complete-profile observation does not match the frozen profile")
    knockouts = {item.omitted_component: item for item in observations if item.omitted_component}
    if set(knockouts) != set(IntegratedComponent):
        missing = sorted(item.value for item in set(IntegratedComponent) - set(knockouts))
        raise ValueError(f"integrated ablation is missing component knockouts: {missing}")
    active_surfaces = tuple(item.surface_id for item in active.scores)
    effects: list[ComponentEffect] = []
    regressions: list[str] = []
    for component in IntegratedComponent:
        control = knockouts[component]
        if control.conditions != active.conditions:
            raise ValueError(f"{component.value} knockout changes matched run conditions")
        if tuple(item.surface_id for item in control.scores) != active_surfaces:
            raise ValueError(f"{component.value} knockout changes evaluated surfaces")
        quality_delta = active.grounded_success_rate - control.grounded_success_rate
        latency_delta = active.p95_latency_ms - control.p95_latency_ms
        model_delta = active.model_calls - control.model_calls
        retrieval_delta = active.retrieval_calls - control.retrieval_calls
        blocking = active.critical_failure_count > control.critical_failure_count
        resource_value = latency_delta < 0 or model_delta < 0 or retrieval_delta < 0
        unique = not blocking and (quality_delta > 0 or (quality_delta == 0 and resource_value))
        if blocking:
            regressions.append(f"{component.value}:critical_failure_regression")
        effects.append(
            ComponentEffect(
                component=component,
                active_success_rate=active.grounded_success_rate,
                knockout_success_rate=control.grounded_success_rate,
                quality_delta=quality_delta,
                p95_latency_delta_ms=latency_delta,
                model_call_delta=model_delta,
                retrieval_call_delta=retrieval_delta,
                unique_value_demonstrated=unique,
                blocking_regression=blocking,
            )
        )
    retained = tuple(item.component for item in effects if item.unique_value_demonstrated)
    return IntegratedAblationReport(
        profile_id=profile.profile_id,
        profile_digest=profile.profile_digest,
        effects=tuple(effects),
        retained_components=retained,
        interaction_regressions=tuple(regressions),
        passes_gate=(not regressions and set(retained) == set(IntegratedComponent)),
    )


__all__ = [
    "PARAGRAPH_CHILD_PARENT_SEMANTIC_READER_PROFILE",
    "POST_DRAFT_VERIFICATION_CANDIDATE_PROFILE",
    "POST_DRAFT_VERIFICATION_CANDIDATE_PROFILE_V2",
    "POST_DRAFT_VERIFICATION_CANDIDATE_PROFILE_V3",
    "POST_DRAFT_VERIFICATION_CANDIDATE_PROFILE_V4",
    "PRODUCTION_INTEGRATED_PROFILE",
    "QUERY_PLANNED_REQUIREMENT_WAVE_PROFILE",
    "QUERY_PLANNED_WALKING_SKELETON_PROFILE",
    "SEMANTIC_READER_CANDIDATE_PROFILE",
    "ComponentBinding",
    "ComponentDisposition",
    "ComponentEffect",
    "IntegratedAblationObservation",
    "IntegratedAblationReport",
    "IntegratedComponent",
    "IntegratedRagiProfile",
    "MatchedRunConditions",
    "SurfaceScore",
    "analyze_sequential_ablation",
    "build_integrated_profile",
    "integrated_profile_by_id",
    "integrated_profile_digest",
    "named_integrated_profiles",
    "semantic_pipeline_integrated_profile",
]
