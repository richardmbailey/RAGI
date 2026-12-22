"""Canonical, versioned configuration for one complete RAGI application runtime."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.library.provider import (
    LOCAL_RETRIEVAL_STUDY_BM25_PROFILE,
    LOCAL_RETRIEVAL_STUDY_DENSE_PROFILE,
    PRODUCTION_LIBRARY_EFFICIENCY,
    RAGI_ADAPTIVE_CONTEXT_PROFILE,
    RAGI_HYBRID_PROTECTED_RRF_PROFILE,
    RAGI_HYBRID_QWEN3_4B_CAPTION_DISCOVERY_PILOT_PROFILE,
    RAGI_HYBRID_QWEN3_4B_CLEAN_RERANKER_PARAGRAPH_V4_PROFILE,
    RAGI_HYBRID_QWEN3_4B_PROFILE,
    RAGI_HYBRID_QWEN3_4B_RANKED_PROFILE,
    RAGI_HYBRID_QWEN3_4B_RERANKER_PROFILE,
    RAGI_HYBRID_QWEN3_RERANKER_4B_PROFILE,
    RAGI_OPTIONAL_RERANKER_PROFILE,
    RAGI_PARAGRAPH_REQUIREMENT_WAVE_PROFILE,
    RAGI_PARAGRAPH_STRUCTURAL_RECOVERY_PROFILE,
    LibraryEfficiencyProfile,
    LibraryRetrievalProfile,
    library_efficiency_profile_by_id,
    library_retrieval_profile_by_id,
)
from super_rag.retrieval.contracts import canonical_digest
from super_rag.runtime.budget import RequestBudget
from super_rag.runtime.integrated_profile import (
    ComponentBinding,
    IntegratedComponent,
    IntegratedRagiProfile,
    build_integrated_profile,
    semantic_pipeline_integrated_profile,
)
from super_rag.semantic.contracts import (
    ModelExecutionIdentity,
    SemanticTaskKind,
    SemanticWorkloadLimits,
)
from super_rag.semantic.profiles import (
    CODEX_SEMANTIC_PROFILE_ID,
    CODEX_SEMANTIC_PROFILE_V2_ID,
    CODEX_SEMANTIC_PROFILE_V4_ID,
    CODEX_SEMANTIC_PROFILE_V5_ID,
    CODEX_SEMANTIC_PROFILE_V6_ID,
    CODEX_SEMANTIC_PROFILE_V7_ID,
    CODEX_SEMANTIC_PROFILE_V8_ID,
    CODEX_SEMANTIC_PROFILE_V9_ID,
    CODEX_SEMANTIC_PROFILE_V10_ID,
    CODEX_SEMANTIC_PROFILE_V11_ID,
    CODEX_SEMANTIC_PROFILE_V12_ID,
    CODEX_SEMANTIC_PROFILE_V13_ID,
    CODEX_SEMANTIC_PROFILE_V14_ID,
    CODEX_SEMANTIC_PROFILE_V15_ID,
    CODEX_SEMANTIC_PROFILE_V16_ID,
    CODEX_SEMANTIC_PROFILE_V17_ID,
    CODEX_SEMANTIC_PROFILE_V18_ID,
    CODEX_SEMANTIC_PROFILE_V19_ID,
    CODEX_SEMANTIC_PROFILE_V20_ID,
    CODEX_SEMANTIC_PROFILE_V21_ID,
    CODEX_SEMANTIC_PROFILE_V22_ID,
    CODEX_SEMANTIC_PROFILE_V23_ID,
    CODEX_SEMANTIC_PROFILE_V24_ID,
    CODEX_SEMANTIC_PROFILE_V25_ID,
    CODEX_SEMANTIC_PROFILE_V26_ID,
    CODEX_SEMANTIC_PROFILE_V27_ID,
    CODEX_SEMANTIC_PROFILE_V28_ID,
    CODEX_SEMANTIC_PROFILE_V29_ID,
    CODEX_SEMANTIC_PROFILE_V30_ID,
    CODEX_SEMANTIC_PROFILE_V31_ID,
    CODEX_SEMANTIC_PROFILE_V32_ID,
    CODEX_SEMANTIC_PROFILE_V34_ID,
    CODEX_SEMANTIC_PROFILE_V35_ID,
    CODEX_SEMANTIC_PROFILE_V36_ID,
    CODEX_SEMANTIC_PROFILE_V37_ID,
    CODEX_SEMANTIC_PROFILE_V38_ID,
    CODEX_SEMANTIC_PROFILE_V39_ID,
    CODEX_SEMANTIC_PROFILE_V40_ID,
    CODEX_SEMANTIC_PROFILE_V41_ID,
    CODEX_SEMANTIC_PROFILE_V42_ID,
    CODEX_SEMANTIC_PROFILE_V43_ID,
    CODEX_SEMANTIC_PROFILE_V44_ID,
    CODEX_SEMANTIC_PROFILE_V45_ID,
    CODEX_SEMANTIC_PROFILE_V46_ID,
    CODEX_SEMANTIC_PROFILE_V47_ID,
    CODEX_SEMANTIC_PROFILE_V50_ID,
    CODEX_SEMANTIC_PROFILE_V51_ID,
    CODEX_SEMANTIC_PROFILE_V52_ID,
    CODEX_SEMANTIC_PROFILE_V53_ID,
    CODEX_SEMANTIC_PROFILE_V54_ID,
    CODEX_SEMANTIC_PROFILE_V55_ID,
    CODEX_SEMANTIC_PROFILE_V56_ID,
    CODEX_SEMANTIC_PROFILE_V57_ID,
    CODEX_SEMANTIC_PROFILE_V58_ID,
    CODEX_SEMANTIC_PROFILE_V59_ID,
    CODEX_SEMANTIC_PROFILE_V60_ID,
    CODEX_SEMANTIC_PROFILE_V61_ID,
    CODEX_SEMANTIC_PROFILE_V62_ID,
    CODEX_SEMANTIC_PROFILE_V63_ID,
    CODEX_SEMANTIC_PROFILE_V80_ID,
    CODEX_SEMANTIC_PROFILE_V81_ID,
    CODEX_SEMANTIC_PROFILE_V82_ID,
    CODEX_SEMANTIC_PROFILE_V83_ID,
    CODEX_SEMANTIC_PROFILE_V84_ID,
    CODEX_SEMANTIC_PROFILE_V85_ID,
    CODEX_SEMANTIC_PROFILE_V86_ID,
    CODEX_SEMANTIC_PROFILE_V87_ID,
    OLLAMA_SEMANTIC_PROFILE_V2_ID,
    SemanticPipelineProfile,
    WriterInputPolicy,
    semantic_pipeline_profile_by_id,
    semantic_task_registrations,
)
from super_rag.version import RAGI_RELEASE_ID
from super_rag.wiki.routing_contracts import (
    ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
    FULL_PIPELINE_ABLATION_EVIDENCE_LANES,
    QUERY_PLANNED_EVIDENCE_LANES,
    EvidenceLaneProfile,
    evidence_lane_profile_by_id,
)

DEFAULT_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v3"
PREDECESSOR_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v2"
DEVELOPMENT_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v4"
INITIAL_SUCCESSOR_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v5"
FAIL_SOFT_SUCCESSOR_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v6"
SEMANTIC_CLOSURE_SUCCESSOR_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v7"
MINIMAL_DRAFT_SUCCESSOR_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v8"
INDEPENDENT_REVIEW_SUCCESSOR_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v9"
COMPOSITIONAL_INFERENCE_SUCCESSOR_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v10"
PROPORTIONATE_MATERIALITY_SUCCESSOR_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v11"
PREDICATE_MATERIALITY_SUCCESSOR_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v12"
CHECKPOINT_PRESERVATION_SUCCESSOR_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v13"
QUALIFIED_GAP_SUCCESSOR_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v14"
PREMISE_SELECTION_SUCCESSOR_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v15"
BOUNDED_HANDOFF_SUCCESSOR_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v16"
SPLIT_CLAIM_SUCCESSOR_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v17"
CLAIM_ACCUMULATION_SUCCESSOR_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v18"
RANKED_RECOVERY_SUCCESSOR_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v19"
INITIAL_RANKED_SUCCESSOR_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v20"
SAME_EVIDENCE_RECOVERY_SUCCESSOR_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v21"
CLAIM_AUDIT_SUCCESSOR_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v22"
RANKED_CLAIM_HANDOFF_SUCCESSOR_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v23"
DIVERSIFIED_QUERY_SUCCESSOR_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v24"
FOUR_LANE_SUCCESSOR_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v25"
CONCISE_TWO_ROUND_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v26"
CONCISE_THREE_ROUND_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v27"
COMPACT_REVIEW_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v28"
LOW_REASONING_REVIEW_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v29"
MATERIAL_CONTRACT_REVIEW_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v30"
MEDIUM_REASONING_CLAIM_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v31"
BOUNDED_CLAIM_EXPANSION_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v32"
TARGETED_CLAIM_EXPANSION_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v33"
SUCCESSOR_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v34"
OBLIGATION_ONLY_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v35"
CLAIM_CEILING_ABLATION_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v36"
EVIDENCE_CLOSURE_SUCCESSOR_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v37"
OBLIGATION_IDENTITY_SUCCESSOR_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v38"
SINGLE_PASS_CONTRACT_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v39"
TWO_COMPOSITION_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v40"
LOW_REASONING_BOUNDED_TASKS_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v41"
SOURCE_DISCIPLINED_DRAFT_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v42"
ADAPTIVE_CONTEXT_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v43"
PARALLEL_ADAPTIVE_CONTEXT_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v44"
LEARNED_HYBRID_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v45"
LEARNED_HYBRID_RERANKER_4B_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v46"
SELECTED_LEARNED_HYBRID_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v47"
SELECTED_LEARNED_HYBRID_RERANKER_APPLICATION_PROFILE_ID = "ragi-application-codex-semantic-v48"
HIERARCHICAL_DOCUMENT_CANDIDATE_APPLICATION_PROFILE_ID = "ragi-application-v0.1"
CONVERSATIONAL_MEMORY_APPLICATION_PROFILE_ID = "ragi-application-v0.1-conversation.v1"
CLAIM_BOUND_DRAFT_APPLICATION_PROFILE_ID = "ragi-application-v0.21-claim-bound-draft.v1"
CHECKPOINT_FIRST_APPLICATION_PROFILE_ID = "ragi-application-v0.21-checkpoint-first.v1"
LUNA_MEDIUM_APPLICATION_PROFILE_ID = "ragi-application-v0.21-luna-medium.v1"
CLAIM_CLOSURE_RELIABILITY_APPLICATION_PROFILE_ID = (
    "ragi-application-v0.21-claim-closure-reliability.v1"
)
VERBATIM_CLAIM_APPLICATION_PROFILE_ID = "ragi-application-v0.21-verbatim-claim.v1"
SOURCE_SPAN_CLAIM_APPLICATION_PROFILE_ID = "ragi-application-v0.21-source-span-claim.v1"
RAGI_V03_APPLICATION_PROFILE_ID = "ragi-application-v0.3"
INDEPENDENT_CONTRACT_REVIEW_APPLICATION_PROFILE_ID = (
    "ragi-application-v0.3-contract-review.v1"
)
PROPORTIONATE_USEFULNESS_APPLICATION_PROFILE_ID = (
    "ragi-application-v0.3-proportionate-usefulness.v1"
)
LONG_FORM_EXPANDED_APPLICATION_PROFILE_ID = "ragi-application-v0.4"
PLANNING_REPAIR_APPLICATION_PROFILE_ID = "ragi-application-v0.3-planning-repair.v1"
LONG_FORM_PLANNING_REPAIR_APPLICATION_PROFILE_ID = (
    "ragi-application-v0.4-planning-repair.v1"
)
RAGI_V041_APPLICATION_PROFILE_ID = "ragi-application-v0.41"
RAGI_V042_APPLICATION_PROFILE_ID = "ragi-application-v0.42"
RAGI_V043_APPLICATION_PROFILE_ID = "ragi-application-v0.43"
RAGI_V044_APPLICATION_PROFILE_ID = "ragi-application-v0.44"
RAGI_V045_APPLICATION_PROFILE_ID = "ragi-application-v0.45"
RAGI_V046_APPLICATION_PROFILE_ID = "ragi-application-v0.46"
RAGI_V047_APPLICATION_PROFILE_ID = "ragi-application-v0.47"
RAGI_V048_APPLICATION_PROFILE_ID = "ragi-application-v0.48"
RAGI_V049_APPLICATION_PROFILE_ID = "ragi-application-v0.49"
RAGI_V050_APPLICATION_PROFILE_ID = "ragi-application-v0.50"
RANKED_FUSION_APPLICATION_PROFILE_ID = "ragi-application-v0.42-ranked-fusion.v1"
LOCAL_ONLY_OLLAMA_APPLICATION_PROFILE_ID = "ragi-application-local-ollama-v1"
CURRENT_PRODUCT_VERSION = RAGI_RELEASE_ID
# The launcher and construction profiles have separate defaults.
CURRENT_LAUNCHER_APPLICATION_PROFILE_ID = RAGI_V042_APPLICATION_PROFILE_ID
CURRENT_DEVELOPMENT_APPLICATION_PROFILE_ID = CURRENT_LAUNCHER_APPLICATION_PROFILE_ID
CURRENT_ORDINARY_ROLLBACK_APPLICATION_PROFILE_ID = LONG_FORM_EXPANDED_APPLICATION_PROFILE_ID
LOCAL_RETRIEVAL_STUDY_BM25_APPLICATION_PROFILE_ID = "ragi-application-local-retrieval-study-bm25-v1"
LOCAL_RETRIEVAL_STUDY_DENSE_APPLICATION_PROFILE_ID = (
    "ragi-application-local-retrieval-study-dense-v1"
)
LOCAL_RETRIEVAL_STUDY_HYBRID_APPLICATION_PROFILE_ID = (
    "ragi-application-local-retrieval-study-hybrid-v1"
)
LOCAL_RETRIEVAL_STUDY_RERANKED_APPLICATION_PROFILE_ID = (
    "ragi-application-local-retrieval-study-reranked-v1"
)
FULL_PIPELINE_ABLATION_COSINE_APPLICATION_PROFILE_ID = (
    "ragi-application-full-pipeline-ablation-cosine-v1"
)
FULL_PIPELINE_ABLATION_BM25_APPLICATION_PROFILE_ID = (
    "ragi-application-full-pipeline-ablation-bm25-v1"
)
FULL_PIPELINE_ABLATION_HYBRID_APPLICATION_PROFILE_ID = (
    "ragi-application-full-pipeline-ablation-hybrid-v1"
)


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PromptVersionBinding(_FrozenModel):
    task_kind: SemanticTaskKind
    task_contract_version: str = Field(min_length=1, max_length=300)
    prompt_version: str = Field(min_length=1, max_length=300)
    output_schema_version: str = Field(min_length=1, max_length=300)


class ApplicationRuntimeProfile(_FrozenModel):
    """A complete application identity shared by launchers and benchmark runners."""

    schema_version: Literal["ragi-application-runtime-profile.v1"] = (
        "ragi-application-runtime-profile.v1"
    )
    profile_id: str = Field(min_length=1, max_length=500)
    base_profile_id: str = Field(min_length=1, max_length=300)
    reader_variant: Literal["claim-plan"] = "claim-plan"
    semantic_pipeline_profile_id: str
    semantic_pipeline_profile_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    retrieval_profile_id: str
    retrieval_profile_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    evidence_lane_profile_id: str
    evidence_lane_profile_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    efficiency_profile_id: str
    efficiency_profile_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    integrated_profile_id: str
    integrated_profile_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    semantic_provider_identity: ModelExecutionIdentity
    semantic_workload_limits: SemanticWorkloadLimits
    prompt_versions: tuple[PromptVersionBinding, ...]
    request_budget: RequestBudget
    request_budget_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    deviations: tuple[str, ...] = ()
    writer_input_policy: WriterInputPolicy | None = Field(default=None, exclude_if=lambda value: value is None)

    @property
    def profile_digest(self) -> str:
        return canonical_digest(self)

    @model_validator(mode="after")
    def _bindings_are_authentic(self) -> ApplicationRuntimeProfile:
        semantic = semantic_pipeline_profile_by_id(self.semantic_pipeline_profile_id)
        retrieval = library_retrieval_profile_by_id(self.retrieval_profile_id)
        evidence = evidence_lane_profile_by_id(self.evidence_lane_profile_id)
        efficiency = library_efficiency_profile_by_id(self.efficiency_profile_id)
        integrated = _integrated_profile(
            semantic=semantic,
            retrieval=retrieval,
            evidence=evidence,
            efficiency=efficiency,
        )
        expected = {
            "semantic_pipeline_profile_digest": semantic.profile_digest,
            "retrieval_profile_digest": canonical_digest(retrieval),
            "evidence_lane_profile_digest": canonical_digest(evidence),
            "efficiency_profile_digest": canonical_digest(efficiency),
            "integrated_profile_id": integrated.profile_id,
            "integrated_profile_digest": integrated.profile_digest,
            "request_budget_digest": canonical_digest(self.request_budget),
        }
        for field_name, expected_value in expected.items():
            if getattr(self, field_name) != expected_value:
                raise ValueError(f"application profile {field_name} is not authentic")
        if self.semantic_provider_identity != semantic.execution_identity:
            raise ValueError("application semantic provider identity does not match its profile")
        if self.semantic_workload_limits != semantic.workload_limits:
            raise ValueError("application semantic workload limits do not match its profile")
        if self.writer_input_policy is not None and (
            self.base_profile_id != RAGI_V042_APPLICATION_PROFILE_ID
            or not self.profile_id.startswith(RAGI_V042_APPLICATION_PROFILE_ID + "+resolved-")
            or semantic.profile_id != CODEX_SEMANTIC_PROFILE_V62_ID
        ):
            raise ValueError("writer input policy requires a resolved ordinary v0.42 application")
        expected_prompts = _prompt_versions(semantic, writer_input_policy=self.writer_input_policy)
        if self.prompt_versions != expected_prompts:
            raise ValueError("application prompt bindings do not match its semantic profile")
        return self


class HierarchicalDocumentCandidateApplicationProfile(_FrozenModel):
    """Resolved component identities for hierarchical document reading."""

    schema_version: Literal["ragi-hierarchical-document-application-candidate.v1"] = (
        "ragi-hierarchical-document-application-candidate.v1"
    )
    profile_id: Literal["ragi-application-v0.1"] = "ragi-application-v0.1"
    product_version: Literal["v0.1"] = "v0.1"
    release_status: Literal["active_guarded"] = "active_guarded"
    base_application_profile_id: Literal["ragi-application-codex-semantic-v47"] = (
        "ragi-application-codex-semantic-v47"
    )
    base_application_profile_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    base_semantic_profile_id: Literal["ragi-codex-semantic-pipeline.v46"] = (
        "ragi-codex-semantic-pipeline.v46"
    )
    base_semantic_profile_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    base_retrieval_profile_id: Literal["ragi-learned-hybrid-qwen3-4b-protected-rrf.v1"] = (
        "ragi-learned-hybrid-qwen3-4b-protected-rrf.v1"
    )
    base_retrieval_profile_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    hybrid_retrieval_inherited: Literal[True] = True
    scope_semantic_profile_id: Literal["ragi-semantic-pipeline-v0.1"] = (
        "ragi-semantic-pipeline-v0.1"
    )
    scope_semantic_profile_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    scope_semantic_provider_identity: ModelExecutionIdentity
    feature_profile_id: Literal["ragi-hierarchical-document-candidate-feature.v2"] = (
        "ragi-hierarchical-document-candidate-feature.v2"
    )
    feature_profile_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    context_inventory_schema: Literal["ragi-context-inventory.v2"] = "ragi-context-inventory.v2"
    production_executor: Literal[
        "super_rag.retrieval.hierarchical_document_runtime.execute_hierarchical_document_candidate"
    ] = "super_rag.retrieval.hierarchical_document_runtime.execute_hierarchical_document_candidate"
    selected_for_ordinary_questions: Literal[True] = True
    registered_in_ordinary_profile_registry: Literal[True] = True

    @property
    def profile_digest(self) -> str:
        return canonical_digest(self)

    @model_validator(mode="after")
    def _candidate_bindings_are_authentic(
        self,
    ) -> HierarchicalDocumentCandidateApplicationProfile:
        from super_rag.retrieval.complete_document_reading import (
            INACTIVE_HIERARCHICAL_DOCUMENT_CANDIDATE_FEATURE_V2,
        )

        base = application_runtime_profile_by_id(SELECTED_LEARNED_HYBRID_APPLICATION_PROFILE_ID)
        scope_provider_profile = semantic_pipeline_profile_by_id(base.semantic_pipeline_profile_id)
        feature = INACTIVE_HIERARCHICAL_DOCUMENT_CANDIDATE_FEATURE_V2
        expected = {
            "base_application_profile_id": base.profile_id,
            "base_application_profile_digest": base.profile_digest,
            "base_semantic_profile_id": base.semantic_pipeline_profile_id,
            "base_semantic_profile_digest": base.semantic_pipeline_profile_digest,
            "base_retrieval_profile_id": base.retrieval_profile_id,
            "base_retrieval_profile_digest": base.retrieval_profile_digest,
            "scope_semantic_profile_id": feature.semantic_profile_id,
            "feature_profile_id": feature.profile_id,
            "feature_profile_digest": feature.digest,
            "scope_semantic_profile_digest": canonical_digest(
                {
                    "schema_version": "ragi-hierarchical-document-scope-semantic-profile.v1",
                    "profile_id": feature.semantic_profile_id,
                    "base_semantic_profile_id": base.semantic_pipeline_profile_id,
                    "base_semantic_profile_digest": base.semantic_pipeline_profile_digest,
                    "feature_profile_id": feature.profile_id,
                    "feature_profile_digest": feature.digest,
                    "task_kind": "source-scope-reading",
                    "prompt_version": feature.prompt_version,
                    "provider_identity": scope_provider_profile.execution_identity.model_dump(
                        mode="json"
                    ),
                }
            ),
            "scope_semantic_provider_identity": scope_provider_profile.execution_identity,
        }
        for field_name, expected_value in expected.items():
            if getattr(self, field_name) != expected_value:
                raise ValueError(f"v0.1 profile {field_name} is not authentic")
        return self


def _prompt_versions(
    profile: SemanticPipelineProfile, *, writer_input_policy: WriterInputPolicy | None = None,
) -> tuple[PromptVersionBinding, ...]:
    return tuple(
        PromptVersionBinding(
            task_kind=registration.binding.task_kind,
            task_contract_version=registration.binding.task_contract_version,
            prompt_version=registration.binding.prompt_version,
            output_schema_version=registration.binding.output_schema_version,
        )
        for registration in semantic_task_registrations(profile, writer_input_policy=writer_input_policy)
    )


def _integrated_profile(
    *,
    semantic: SemanticPipelineProfile,
    retrieval: LibraryRetrievalProfile,
    evidence: EvidenceLaneProfile,
    efficiency: LibraryEfficiencyProfile,
) -> IntegratedRagiProfile:
    base = semantic_pipeline_integrated_profile(semantic.profile_id)
    requested = {
        IntegratedComponent.retrieval: retrieval.profile_id,
        IntegratedComponent.memory: evidence.profile_id,
        IntegratedComponent.efficiency: efficiency.profile_id,
    }
    components_already_match = all(
        base.binding(component).active_profile_id == value for component, value in requested.items()
    )
    # The application identity includes all resolved components. A matching
    # memory setting alone does not make two semantic profiles interchangeable.
    if components_already_match and semantic.profile_id != CODEX_SEMANTIC_PROFILE_ID:
        return base
    bindings = tuple(
        ComponentBinding(
            component=binding.component,
            active_profile_id=requested.get(binding.component, binding.active_profile_id),
            knockout_profile_id=binding.knockout_profile_id,
            disposition=binding.disposition,
            reader_facing=binding.reader_facing,
            decision_evidence_id=binding.decision_evidence_id,
        )
        for binding in base.bindings
    )
    identity_digest = canonical_digest(
        {
            "semantic": semantic.profile_id,
            "retrieval": retrieval.profile_id,
            "evidence": evidence.profile_id,
            "efficiency": efficiency.profile_id,
        }
    ).split(":", 1)[1][:16]
    return build_integrated_profile(
        profile_id=f"integrated:resolved:{identity_digest}",
        profile_version=1,
        bindings=bindings,
        reader_family_agnostic=False,
    )


def _build_profile(
    *,
    profile_id: str,
    base_profile_id: str,
    semantic: SemanticPipelineProfile,
    retrieval: LibraryRetrievalProfile,
    evidence: EvidenceLaneProfile,
    efficiency: LibraryEfficiencyProfile,
    request_budget: RequestBudget,
    deviations: tuple[str, ...],
    writer_input_policy: WriterInputPolicy | None = None,
) -> ApplicationRuntimeProfile:
    # The ordinary writer accepts the same reranker scoring contract with the
    # authenticated clean weight layout. Preserve its frozen semantic digest.
    ordinary_switch = (
        base_profile_id == RAGI_V042_APPLICATION_PROFILE_ID
        and semantic.profile_id == CODEX_SEMANTIC_PROFILE_V62_ID
        and retrieval == RAGI_OPTIONAL_RERANKER_PROFILE
    )
    if not ordinary_switch and retrieval.profile_id not in semantic.compatible_retrieval_profile_ids:
        raise ValueError(
            "semantic and retrieval profiles are incompatible: "
            f"{semantic.profile_id} / {retrieval.profile_id}"
        )
    integrated = _integrated_profile(
        semantic=semantic,
        retrieval=retrieval,
        evidence=evidence,
        efficiency=efficiency,
    )
    return ApplicationRuntimeProfile(
        profile_id=profile_id,
        base_profile_id=base_profile_id,
        semantic_pipeline_profile_id=semantic.profile_id,
        semantic_pipeline_profile_digest=semantic.profile_digest,
        retrieval_profile_id=retrieval.profile_id,
        retrieval_profile_digest=canonical_digest(retrieval),
        evidence_lane_profile_id=evidence.profile_id,
        evidence_lane_profile_digest=canonical_digest(evidence),
        efficiency_profile_id=efficiency.profile_id,
        efficiency_profile_digest=canonical_digest(efficiency),
        integrated_profile_id=integrated.profile_id,
        integrated_profile_digest=integrated.profile_digest,
        semantic_provider_identity=semantic.execution_identity,
        semantic_workload_limits=semantic.workload_limits,
        prompt_versions=_prompt_versions(semantic, writer_input_policy=writer_input_policy),
        writer_input_policy=writer_input_policy,
        request_budget=request_budget,
        request_budget_digest=canonical_digest(request_budget),
        deviations=deviations,
    )


def named_application_runtime_profiles() -> dict[str, ApplicationRuntimeProfile]:
    request_budget = RequestBudget(total_ms=900_000, synthesis_reserve_ms=600_000)
    profiles = tuple(
        _build_profile(
            profile_id=application_profile_id,
            base_profile_id=application_profile_id,
            semantic=semantic_pipeline_profile_by_id(semantic_profile_id),
            retrieval=RAGI_PARAGRAPH_REQUIREMENT_WAVE_PROFILE,
            evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
            efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
            request_budget=request_budget,
            deviations=(),
        )
        for application_profile_id, semantic_profile_id in (
            (DEVELOPMENT_APPLICATION_PROFILE_ID, CODEX_SEMANTIC_PROFILE_V4_ID),
            (DEFAULT_APPLICATION_PROFILE_ID, CODEX_SEMANTIC_PROFILE_ID),
            (PREDECESSOR_APPLICATION_PROFILE_ID, CODEX_SEMANTIC_PROFILE_V2_ID),
        )
    )
    successors = tuple(
        _build_profile(
            profile_id=profile_id,
            base_profile_id=profile_id,
            semantic=semantic_pipeline_profile_by_id(semantic_profile_id),
            retrieval=RAGI_PARAGRAPH_STRUCTURAL_RECOVERY_PROFILE,
            evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
            efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
            request_budget=request_budget,
            deviations=deviations,
        )
        for profile_id, semantic_profile_id, deviations in (
            (
                INITIAL_SUCCESSOR_APPLICATION_PROFILE_ID,
                CODEX_SEMANTIC_PROFILE_V5_ID,
                (
                    "paragraph-reconstruction=super-rag-logical-paragraphs.v3",
                    "structural-recovery=super-rag-structural-context-recovery.v1",
                ),
            ),
            (
                FAIL_SOFT_SUCCESSOR_APPLICATION_PROFILE_ID,
                CODEX_SEMANTIC_PROFILE_V5_ID,
                (
                    "paragraph-reconstruction=super-rag-logical-paragraphs.v3",
                    "structural-recovery=super-rag-structural-context-recovery.v1",
                    "runtime-fix=structural-recovery-pre-request-fail-soft.v2",
                ),
            ),
            (
                SEMANTIC_CLOSURE_SUCCESSOR_APPLICATION_PROFILE_ID,
                CODEX_SEMANTIC_PROFILE_V5_ID,
                (
                    "paragraph-reconstruction=super-rag-logical-paragraphs.v3",
                    "structural-recovery=super-rag-structural-context-recovery.v1",
                    "runtime-fix=structural-recovery-pre-request-fail-soft.v2",
                    "runtime-fix=final-semantic-closure-preserve-initial-qualified.v1",
                ),
            ),
            (
                MINIMAL_DRAFT_SUCCESSOR_APPLICATION_PROFILE_ID,
                CODEX_SEMANTIC_PROFILE_V6_ID,
                (
                    "paragraph-reconstruction=super-rag-logical-paragraphs.v3",
                    "structural-recovery=super-rag-structural-context-recovery.v1",
                    "runtime-fix=structural-recovery-pre-request-fail-soft.v2",
                    "runtime-fix=final-semantic-closure-preserve-initial-qualified.v1",
                    "answer-release=final-minimal-source-bound-draft.v1",
                ),
            ),
            (
                INDEPENDENT_REVIEW_SUCCESSOR_APPLICATION_PROFILE_ID,
                CODEX_SEMANTIC_PROFILE_V7_ID,
                (
                    "paragraph-reconstruction=super-rag-logical-paragraphs.v3",
                    "structural-recovery=super-rag-structural-context-recovery.v1",
                    "runtime-fix=structural-recovery-pre-request-fail-soft.v2",
                    "runtime-fix=final-semantic-closure-preserve-initial-qualified.v1",
                    "answer-release=final-minimal-source-bound-draft.v1",
                    "runtime-fix=unexpected-structural-recovery-terminalization.v1",
                    "evidence-assessment=conservative-structured-closure.v1",
                    "answer-review=independent-claim-requirement-audit.v1",
                    "answer-rendering=preserve-reviewed-layout.v1",
                ),
            ),
            (
                COMPOSITIONAL_INFERENCE_SUCCESSOR_APPLICATION_PROFILE_ID,
                CODEX_SEMANTIC_PROFILE_V8_ID,
                (
                    "paragraph-reconstruction=super-rag-logical-paragraphs.v3",
                    "structural-recovery=super-rag-structural-context-recovery.v1",
                    "runtime-fix=structural-recovery-pre-request-fail-soft.v2",
                    "runtime-fix=final-semantic-closure-preserve-initial-qualified.v1",
                    "answer-release=final-minimal-source-bound-draft.v1",
                    "runtime-fix=unexpected-structural-recovery-terminalization.v2",
                    "evidence-assessment=conservative-structured-closure.v1",
                    "answer-review=independent-claim-requirement-audit.v1",
                    "answer-rendering=preserve-reviewed-layout.v1",
                    "answer-synthesis=joint-source-bound-inference.v1",
                    "semantic-call-timeout=180-seconds.v1",
                ),
            ),
            (
                PROPORTIONATE_MATERIALITY_SUCCESSOR_APPLICATION_PROFILE_ID,
                CODEX_SEMANTIC_PROFILE_V9_ID,
                (
                    "paragraph-reconstruction=super-rag-logical-paragraphs.v3",
                    "structural-recovery=super-rag-structural-context-recovery.v1",
                    "runtime-fix=structural-recovery-pre-request-fail-soft.v2",
                    "runtime-fix=final-semantic-closure-preserve-initial-qualified.v1",
                    "answer-release=final-minimal-source-bound-draft.v1",
                    "runtime-fix=unexpected-structural-recovery-terminalization.v2",
                    "evidence-assessment=conservative-structured-closure.v1",
                    "answer-review=independent-claim-requirement-audit.v1",
                    "answer-rendering=preserve-reviewed-layout.v1",
                    "answer-synthesis=joint-source-bound-inference.v1",
                    "semantic-call-timeout=180-seconds.v1",
                    "answer-contract=proportionate-materiality.v1",
                ),
            ),
            (
                PREDICATE_MATERIALITY_SUCCESSOR_APPLICATION_PROFILE_ID,
                CODEX_SEMANTIC_PROFILE_V10_ID,
                (
                    "paragraph-reconstruction=super-rag-logical-paragraphs.v3",
                    "structural-recovery=super-rag-structural-context-recovery.v1",
                    "runtime-fix=structural-recovery-pre-request-fail-soft.v2",
                    "runtime-fix=final-semantic-closure-preserve-initial-qualified.v1",
                    "answer-release=final-minimal-source-bound-draft.v1",
                    "runtime-fix=unexpected-structural-recovery-terminalization.v2",
                    "evidence-assessment=conservative-structured-closure.v1",
                    "answer-review=independent-claim-requirement-audit.v1",
                    "answer-rendering=preserve-reviewed-layout.v1",
                    "answer-synthesis=joint-source-bound-inference.v1",
                    "semantic-call-timeout=180-seconds.v1",
                    "answer-contract=proportionate-materiality.v1",
                    "answer-contract=predicate-focused-materiality.v1",
                ),
            ),
            (
                CHECKPOINT_PRESERVATION_SUCCESSOR_APPLICATION_PROFILE_ID,
                CODEX_SEMANTIC_PROFILE_V11_ID,
                (
                    "paragraph-reconstruction=super-rag-logical-paragraphs.v3",
                    "structural-recovery=super-rag-structural-context-recovery.v1",
                    "runtime-fix=structural-recovery-pre-request-fail-soft.v2",
                    "runtime-fix=final-semantic-closure-preserve-initial-qualified.v1",
                    "answer-release=final-minimal-source-bound-draft.v1",
                    "runtime-fix=unexpected-structural-recovery-terminalization.v2",
                    "evidence-assessment=conservative-structured-closure.v1",
                    "answer-review=independent-claim-requirement-audit.v1",
                    "answer-rendering=preserve-reviewed-layout.v1",
                    "answer-synthesis=joint-source-bound-inference.v1",
                    "semantic-call-timeout=180-seconds.v1",
                    "answer-contract=proportionate-materiality.v1",
                    "answer-contract=predicate-focused-materiality.v1",
                    "answer-release=preserve-checkpoint-on-rebuild-failure.v1",
                ),
            ),
            (
                QUALIFIED_GAP_SUCCESSOR_APPLICATION_PROFILE_ID,
                CODEX_SEMANTIC_PROFILE_V12_ID,
                (
                    "paragraph-reconstruction=super-rag-logical-paragraphs.v3",
                    "structural-recovery=super-rag-structural-context-recovery.v1",
                    "runtime-fix=structural-recovery-pre-request-fail-soft.v2",
                    "runtime-fix=final-semantic-closure-preserve-initial-qualified.v1",
                    "answer-release=final-minimal-source-bound-draft.v1",
                    "runtime-fix=unexpected-structural-recovery-terminalization.v2",
                    "evidence-assessment=conservative-structured-closure.v1",
                    "answer-review=independent-claim-requirement-audit.v1",
                    "answer-rendering=preserve-reviewed-layout.v1",
                    "answer-synthesis=joint-source-bound-inference.v1",
                    "semantic-call-timeout=180-seconds.v1",
                    "answer-contract=proportionate-materiality.v1",
                    "answer-contract=predicate-focused-materiality.v1",
                    "answer-release=preserve-checkpoint-on-rebuild-failure.v1",
                    "retrieval=pre-draft-qualified-named-gap-recovery.v1",
                ),
            ),
            (
                PREMISE_SELECTION_SUCCESSOR_APPLICATION_PROFILE_ID,
                CODEX_SEMANTIC_PROFILE_V13_ID,
                (
                    "paragraph-reconstruction=super-rag-logical-paragraphs.v3",
                    "structural-recovery=super-rag-structural-context-recovery.v1",
                    "runtime-fix=structural-recovery-pre-request-fail-soft.v2",
                    "runtime-fix=final-semantic-closure-preserve-initial-qualified.v1",
                    "answer-release=final-minimal-source-bound-draft.v1",
                    "runtime-fix=unexpected-structural-recovery-terminalization.v2",
                    "evidence-assessment=conservative-structured-closure.v1",
                    "answer-review=independent-claim-requirement-audit.v1",
                    "answer-rendering=preserve-reviewed-layout.v1",
                    "answer-synthesis=joint-source-bound-inference.v1",
                    "semantic-call-timeout=180-seconds.v1",
                    "answer-contract=proportionate-materiality.v1",
                    "answer-contract=predicate-focused-materiality.v1",
                    "answer-release=preserve-checkpoint-on-rebuild-failure.v1",
                    "retrieval=pre-draft-qualified-named-gap-recovery.v1",
                    "evidence-selection=premise-complete-compositional-support.v1",
                ),
            ),
            (
                BOUNDED_HANDOFF_SUCCESSOR_APPLICATION_PROFILE_ID,
                CODEX_SEMANTIC_PROFILE_V14_ID,
                (
                    "paragraph-reconstruction=super-rag-logical-paragraphs.v3",
                    "structural-recovery=super-rag-structural-context-recovery.v1",
                    "runtime-fix=structural-recovery-pre-request-fail-soft.v2",
                    "runtime-fix=final-semantic-closure-preserve-initial-qualified.v1",
                    "answer-release=final-minimal-source-bound-draft.v1",
                    "runtime-fix=unexpected-structural-recovery-terminalization.v2",
                    "evidence-assessment=conservative-structured-closure.v1",
                    "answer-review=independent-claim-requirement-audit.v1",
                    "answer-rendering=preserve-reviewed-layout.v1",
                    "answer-synthesis=joint-source-bound-inference.v1",
                    "semantic-call-timeout=180-seconds.v1",
                    "answer-contract=proportionate-materiality.v1",
                    "answer-contract=predicate-focused-materiality.v1",
                    "answer-release=preserve-checkpoint-on-rebuild-failure.v1",
                    "retrieval=pre-draft-qualified-named-gap-recovery.v1",
                    "evidence-selection=premise-complete-compositional-support.v1",
                    "evidence-handoff=retain-bounded-candidates-for-claims.v1",
                ),
            ),
            (
                SPLIT_CLAIM_SUCCESSOR_APPLICATION_PROFILE_ID,
                CODEX_SEMANTIC_PROFILE_V15_ID,
                (
                    "paragraph-reconstruction=super-rag-logical-paragraphs.v3",
                    "structural-recovery=super-rag-structural-context-recovery.v1",
                    "runtime-fix=structural-recovery-pre-request-fail-soft.v2",
                    "runtime-fix=final-semantic-closure-preserve-initial-qualified.v1",
                    "answer-release=final-minimal-source-bound-draft.v1",
                    "runtime-fix=unexpected-structural-recovery-terminalization.v2",
                    "evidence-assessment=conservative-structured-closure.v1",
                    "answer-review=independent-claim-requirement-audit.v1",
                    "answer-rendering=preserve-reviewed-layout.v1",
                    "answer-synthesis=joint-source-bound-inference.v1",
                    "semantic-call-timeout=180-seconds.v1",
                    "answer-contract=proportionate-materiality.v1",
                    "answer-contract=predicate-focused-materiality.v1",
                    "answer-release=preserve-checkpoint-on-rebuild-failure.v1",
                    "retrieval=pre-draft-qualified-named-gap-recovery.v1",
                    "evidence-selection=premise-complete-compositional-support.v1",
                    "evidence-handoff=retain-bounded-candidates-for-claims.v1",
                    "answer-synthesis=separate-claim-inventory-and-draft.v1",
                ),
            ),
            (
                CLAIM_ACCUMULATION_SUCCESSOR_APPLICATION_PROFILE_ID,
                CODEX_SEMANTIC_PROFILE_V16_ID,
                (
                    "paragraph-reconstruction=super-rag-logical-paragraphs.v3",
                    "structural-recovery=super-rag-structural-context-recovery.v1",
                    "runtime-fix=structural-recovery-pre-request-fail-soft.v2",
                    "runtime-fix=final-semantic-closure-preserve-initial-qualified.v1",
                    "answer-release=final-minimal-source-bound-draft.v1",
                    "runtime-fix=unexpected-structural-recovery-terminalization.v2",
                    "evidence-assessment=conservative-structured-closure.v1",
                    "answer-review=independent-claim-requirement-audit.v1",
                    "answer-rendering=preserve-reviewed-layout.v1",
                    "answer-synthesis=joint-source-bound-inference.v1",
                    "semantic-call-timeout=180-seconds.v1",
                    "answer-contract=proportionate-materiality.v1",
                    "answer-contract=predicate-focused-materiality.v1",
                    "answer-release=preserve-checkpoint-on-rebuild-failure.v1",
                    "retrieval=pre-draft-qualified-named-gap-recovery.v1",
                    "evidence-selection=premise-complete-compositional-support.v1",
                    "evidence-handoff=retain-bounded-candidates-for-claims.v1",
                    "answer-synthesis=separate-claim-inventory-and-draft.v1",
                    "claim-repair=accumulate-source-closed-subsets.v1",
                ),
            ),
            (
                RANKED_RECOVERY_SUCCESSOR_APPLICATION_PROFILE_ID,
                CODEX_SEMANTIC_PROFILE_V17_ID,
                (
                    "paragraph-reconstruction=super-rag-logical-paragraphs.v3",
                    "structural-recovery=super-rag-structural-context-recovery.v1",
                    "runtime-fix=structural-recovery-pre-request-fail-soft.v2",
                    "runtime-fix=final-semantic-closure-preserve-initial-qualified.v1",
                    "answer-release=final-minimal-source-bound-draft.v1",
                    "runtime-fix=unexpected-structural-recovery-terminalization.v2",
                    "evidence-assessment=conservative-structured-closure.v1",
                    "answer-review=independent-claim-requirement-audit.v1",
                    "answer-rendering=preserve-reviewed-layout.v1",
                    "answer-synthesis=joint-source-bound-inference.v1",
                    "semantic-call-timeout=180-seconds.v1",
                    "answer-contract=proportionate-materiality.v1",
                    "answer-contract=predicate-focused-materiality.v1",
                    "answer-release=preserve-checkpoint-on-rebuild-failure.v1",
                    "retrieval=pre-draft-qualified-named-gap-recovery.v1",
                    "evidence-selection=premise-complete-compositional-support.v1",
                    "evidence-handoff=retain-bounded-candidates-for-claims.v1",
                    "answer-synthesis=separate-claim-inventory-and-draft.v1",
                    "claim-repair=accumulate-source-closed-subsets.v1",
                    "evidence-handoff=balance-continuity-and-corrective-waves.v1",
                ),
            ),
            (
                INITIAL_RANKED_SUCCESSOR_APPLICATION_PROFILE_ID,
                CODEX_SEMANTIC_PROFILE_V18_ID,
                (
                    "paragraph-reconstruction=super-rag-logical-paragraphs.v3",
                    "structural-recovery=super-rag-structural-context-recovery.v1",
                    "runtime-fix=structural-recovery-pre-request-fail-soft.v2",
                    "runtime-fix=final-semantic-closure-preserve-initial-qualified.v1",
                    "answer-release=final-minimal-source-bound-draft.v1",
                    "runtime-fix=unexpected-structural-recovery-terminalization.v2",
                    "evidence-assessment=conservative-structured-closure.v1",
                    "answer-review=independent-claim-requirement-audit.v1",
                    "answer-rendering=preserve-reviewed-layout.v1",
                    "answer-synthesis=joint-source-bound-inference.v1",
                    "semantic-call-timeout=180-seconds.v1",
                    "answer-contract=proportionate-materiality.v1",
                    "answer-contract=predicate-focused-materiality.v1",
                    "answer-release=preserve-checkpoint-on-rebuild-failure.v1",
                    "retrieval=pre-draft-qualified-named-gap-recovery.v1",
                    "evidence-selection=premise-complete-compositional-support.v1",
                    "evidence-handoff=retain-bounded-candidates-for-claims.v1",
                    "answer-synthesis=separate-claim-inventory-and-draft.v1",
                    "claim-repair=accumulate-source-closed-subsets.v1",
                    "evidence-handoff=balance-continuity-and-corrective-waves.v1",
                    "evidence-assessment=preserve-initial-retrieval-rank.v1",
                ),
            ),
            (
                SAME_EVIDENCE_RECOVERY_SUCCESSOR_APPLICATION_PROFILE_ID,
                CODEX_SEMANTIC_PROFILE_V19_ID,
                (
                    "paragraph-reconstruction=super-rag-logical-paragraphs.v3",
                    "structural-recovery=super-rag-structural-context-recovery.v1",
                    "runtime-fix=structural-recovery-pre-request-fail-soft.v2",
                    "runtime-fix=final-semantic-closure-preserve-initial-qualified.v1",
                    "answer-release=final-minimal-source-bound-draft.v1",
                    "runtime-fix=unexpected-structural-recovery-terminalization.v2",
                    "evidence-assessment=conservative-structured-closure.v1",
                    "answer-review=independent-claim-requirement-audit.v1",
                    "answer-rendering=preserve-reviewed-layout.v1",
                    "answer-synthesis=joint-source-bound-inference.v1",
                    "semantic-call-timeout=180-seconds.v1",
                    "answer-contract=proportionate-materiality.v1",
                    "answer-contract=predicate-focused-materiality.v1",
                    "answer-release=preserve-checkpoint-on-rebuild-failure.v1",
                    "retrieval=pre-draft-qualified-named-gap-recovery.v1",
                    "evidence-selection=premise-complete-compositional-support.v1",
                    "evidence-handoff=retain-bounded-candidates-for-claims.v1",
                    "answer-synthesis=separate-claim-inventory-and-draft.v1",
                    "claim-repair=accumulate-source-closed-subsets.v1",
                    "evidence-handoff=balance-continuity-and-corrective-waves.v1",
                    "evidence-assessment=preserve-initial-retrieval-rank.v1",
                    "answer-recovery=expand-omitted-claims-from-admitted-evidence.v1",
                ),
            ),
            (
                CLAIM_AUDIT_SUCCESSOR_APPLICATION_PROFILE_ID,
                CODEX_SEMANTIC_PROFILE_V20_ID,
                (
                    "paragraph-reconstruction=super-rag-logical-paragraphs.v3",
                    "structural-recovery=super-rag-structural-context-recovery.v1",
                    "runtime-fix=structural-recovery-pre-request-fail-soft.v2",
                    "runtime-fix=final-semantic-closure-preserve-initial-qualified.v1",
                    "answer-release=final-minimal-source-bound-draft.v1",
                    "runtime-fix=unexpected-structural-recovery-terminalization.v2",
                    "evidence-assessment=conservative-structured-closure.v1",
                    "answer-review=independent-claim-requirement-audit.v1",
                    "answer-rendering=preserve-reviewed-layout.v1",
                    "answer-synthesis=joint-source-bound-inference.v1",
                    "semantic-call-timeout=180-seconds.v1",
                    "answer-contract=proportionate-materiality.v1",
                    "answer-contract=predicate-focused-materiality.v1",
                    "answer-release=preserve-checkpoint-on-rebuild-failure.v1",
                    "retrieval=pre-draft-qualified-named-gap-recovery.v1",
                    "evidence-selection=premise-complete-compositional-support.v1",
                    "evidence-handoff=retain-bounded-candidates-for-claims.v1",
                    "answer-synthesis=separate-claim-inventory-and-draft.v1",
                    "claim-repair=accumulate-source-closed-subsets.v1",
                    "evidence-handoff=balance-continuity-and-corrective-waves.v1",
                    "evidence-assessment=preserve-initial-retrieval-rank.v1",
                    "answer-recovery=expand-omitted-claims-from-admitted-evidence.v1",
                    "claim-inventory=contract-level-premise-completeness-audit.v1",
                ),
            ),
            (
                RANKED_CLAIM_HANDOFF_SUCCESSOR_APPLICATION_PROFILE_ID,
                CODEX_SEMANTIC_PROFILE_V21_ID,
                (
                    "paragraph-reconstruction=super-rag-logical-paragraphs.v3",
                    "structural-recovery=super-rag-structural-context-recovery.v1",
                    "runtime-fix=structural-recovery-pre-request-fail-soft.v2",
                    "runtime-fix=final-semantic-closure-preserve-initial-qualified.v1",
                    "answer-release=final-minimal-source-bound-draft.v1",
                    "runtime-fix=unexpected-structural-recovery-terminalization.v2",
                    "evidence-assessment=conservative-structured-closure.v1",
                    "answer-review=independent-claim-requirement-audit.v1",
                    "answer-rendering=preserve-reviewed-layout.v1",
                    "answer-synthesis=joint-source-bound-inference.v1",
                    "semantic-call-timeout=180-seconds.v1",
                    "answer-contract=proportionate-materiality.v1",
                    "answer-contract=predicate-focused-materiality.v1",
                    "answer-release=preserve-checkpoint-on-rebuild-failure.v1",
                    "retrieval=pre-draft-qualified-named-gap-recovery.v1",
                    "evidence-selection=premise-complete-compositional-support.v1",
                    "evidence-handoff=retain-bounded-candidates-for-claims.v1",
                    "answer-synthesis=separate-claim-inventory-and-draft.v1",
                    "claim-repair=accumulate-source-closed-subsets.v1",
                    "evidence-handoff=balance-continuity-and-corrective-waves.v1",
                    "evidence-assessment=preserve-initial-retrieval-rank.v1",
                    "answer-recovery=expand-omitted-claims-from-admitted-evidence.v1",
                    "claim-inventory=contract-level-premise-completeness-audit.v1",
                    "evidence-handoff=semantic-selection-then-retrieval-rank.v1",
                ),
            ),
            (
                DIVERSIFIED_QUERY_SUCCESSOR_APPLICATION_PROFILE_ID,
                CODEX_SEMANTIC_PROFILE_V22_ID,
                (
                    "paragraph-reconstruction=super-rag-logical-paragraphs.v3",
                    "structural-recovery=super-rag-structural-context-recovery.v1",
                    "runtime-fix=structural-recovery-pre-request-fail-soft.v2",
                    "runtime-fix=final-semantic-closure-preserve-initial-qualified.v1",
                    "answer-release=final-minimal-source-bound-draft.v1",
                    "runtime-fix=unexpected-structural-recovery-terminalization.v2",
                    "evidence-assessment=conservative-structured-closure.v1",
                    "answer-review=independent-claim-requirement-audit.v1",
                    "answer-rendering=preserve-reviewed-layout.v1",
                    "answer-synthesis=joint-source-bound-inference.v1",
                    "semantic-call-timeout=180-seconds.v1",
                    "answer-contract=proportionate-materiality.v1",
                    "answer-contract=predicate-focused-materiality.v1",
                    "answer-release=preserve-checkpoint-on-rebuild-failure.v1",
                    "retrieval=pre-draft-qualified-named-gap-recovery.v1",
                    "evidence-selection=premise-complete-compositional-support.v1",
                    "evidence-handoff=retain-bounded-candidates-for-claims.v1",
                    "answer-synthesis=separate-claim-inventory-and-draft.v1",
                    "claim-repair=accumulate-source-closed-subsets.v1",
                    "evidence-handoff=balance-continuity-and-corrective-waves.v1",
                    "evidence-assessment=preserve-initial-retrieval-rank.v1",
                    "answer-recovery=expand-omitted-claims-from-admitted-evidence.v1",
                    "claim-inventory=contract-level-premise-completeness-audit.v1",
                    "evidence-handoff=semantic-selection-then-retrieval-rank.v1",
                    "query-planning=diversified-semantic-expansion-lanes.v2",
                ),
            ),
            (
                FOUR_LANE_SUCCESSOR_APPLICATION_PROFILE_ID,
                CODEX_SEMANTIC_PROFILE_V23_ID,
                (
                    "paragraph-reconstruction=super-rag-logical-paragraphs.v3",
                    "structural-recovery=super-rag-structural-context-recovery.v1",
                    "runtime-fix=structural-recovery-pre-request-fail-soft.v2",
                    "runtime-fix=final-semantic-closure-preserve-initial-qualified.v1",
                    "answer-release=final-minimal-source-bound-draft.v1",
                    "runtime-fix=unexpected-structural-recovery-terminalization.v2",
                    "evidence-assessment=conservative-structured-closure.v1",
                    "answer-review=independent-claim-requirement-audit.v1",
                    "answer-rendering=preserve-reviewed-layout.v1",
                    "answer-synthesis=joint-source-bound-inference.v1",
                    "semantic-call-timeout=180-seconds.v1",
                    "answer-contract=proportionate-materiality.v1",
                    "answer-contract=predicate-focused-materiality.v1",
                    "answer-release=preserve-checkpoint-on-rebuild-failure.v1",
                    "retrieval=pre-draft-qualified-named-gap-recovery.v1",
                    "evidence-selection=premise-complete-compositional-support.v1",
                    "evidence-handoff=retain-bounded-candidates-for-claims.v1",
                    "answer-synthesis=separate-claim-inventory-and-draft.v1",
                    "claim-repair=accumulate-source-closed-subsets.v1",
                    "evidence-handoff=balance-continuity-and-corrective-waves.v1",
                    "evidence-assessment=preserve-initial-retrieval-rank.v1",
                    "answer-recovery=expand-omitted-claims-from-admitted-evidence.v1",
                    "claim-inventory=contract-level-premise-completeness-audit.v1",
                    "evidence-handoff=semantic-selection-then-retrieval-rank.v1",
                    "query-planning=diversified-semantic-expansion-lanes.v2",
                    "query-planning=bounded-four-lane-compound-requirements.v3",
                ),
            ),
            (
                CONCISE_TWO_ROUND_APPLICATION_PROFILE_ID,
                CODEX_SEMANTIC_PROFILE_V24_ID,
                (
                    "paragraph-reconstruction=super-rag-logical-paragraphs.v3",
                    "structural-recovery=super-rag-structural-context-recovery.v1",
                    "runtime-fix=structural-recovery-pre-request-fail-soft.v2",
                    "runtime-fix=final-semantic-closure-preserve-initial-qualified.v1",
                    "answer-release=final-minimal-source-bound-draft.v1",
                    "runtime-fix=unexpected-structural-recovery-terminalization.v2",
                    "evidence-assessment=conservative-structured-closure.v1",
                    "answer-review=independent-claim-requirement-audit.v1",
                    "answer-rendering=preserve-reviewed-layout.v1",
                    "answer-synthesis=joint-source-bound-inference.v1",
                    "semantic-call-timeout=180-seconds.v1",
                    "answer-contract=proportionate-materiality.v1",
                    "answer-contract=predicate-focused-materiality.v1",
                    "answer-release=preserve-checkpoint-on-rebuild-failure.v1",
                    "retrieval=pre-draft-qualified-named-gap-recovery.v1",
                    "evidence-selection=premise-complete-compositional-support.v1",
                    "evidence-handoff=retain-bounded-candidates-for-claims.v1",
                    "answer-synthesis=separate-claim-inventory-and-draft.v1",
                    "claim-repair=accumulate-source-closed-subsets.v1",
                    "evidence-handoff=balance-continuity-and-corrective-waves.v1",
                    "evidence-assessment=preserve-initial-retrieval-rank.v1",
                    "answer-recovery=expand-omitted-claims-from-admitted-evidence.v1",
                    "claim-inventory=contract-level-premise-completeness-audit.v1",
                    "evidence-handoff=semantic-selection-then-retrieval-rank.v1",
                    "query-planning=diversified-semantic-expansion-lanes.v2",
                    "query-planning=bounded-four-lane-compound-requirements.v3",
                    "answer-contract=concise-planning-fields.v1",
                    "answer-review=two-composition-ceiling.v1",
                ),
            ),
            (
                CONCISE_THREE_ROUND_APPLICATION_PROFILE_ID,
                CODEX_SEMANTIC_PROFILE_V25_ID,
                (
                    "paragraph-reconstruction=super-rag-logical-paragraphs.v3",
                    "structural-recovery=super-rag-structural-context-recovery.v1",
                    "runtime-fix=structural-recovery-pre-request-fail-soft.v2",
                    "runtime-fix=final-semantic-closure-preserve-initial-qualified.v1",
                    "answer-release=final-minimal-source-bound-draft.v1",
                    "runtime-fix=unexpected-structural-recovery-terminalization.v2",
                    "evidence-assessment=conservative-structured-closure.v1",
                    "answer-review=independent-claim-requirement-audit.v1",
                    "answer-rendering=preserve-reviewed-layout.v1",
                    "answer-synthesis=joint-source-bound-inference.v1",
                    "semantic-call-timeout=180-seconds.v1",
                    "answer-contract=proportionate-materiality.v1",
                    "answer-contract=predicate-focused-materiality.v1",
                    "answer-release=preserve-checkpoint-on-rebuild-failure.v1",
                    "retrieval=pre-draft-qualified-named-gap-recovery.v1",
                    "evidence-selection=premise-complete-compositional-support.v1",
                    "evidence-handoff=retain-bounded-candidates-for-claims.v1",
                    "answer-synthesis=separate-claim-inventory-and-draft.v1",
                    "claim-repair=accumulate-source-closed-subsets.v1",
                    "evidence-handoff=balance-continuity-and-corrective-waves.v1",
                    "evidence-assessment=preserve-initial-retrieval-rank.v1",
                    "answer-recovery=expand-omitted-claims-from-admitted-evidence.v1",
                    "claim-inventory=contract-level-premise-completeness-audit.v1",
                    "evidence-handoff=semantic-selection-then-retrieval-rank.v1",
                    "query-planning=diversified-semantic-expansion-lanes.v2",
                    "query-planning=bounded-four-lane-compound-requirements.v3",
                    "answer-contract=concise-planning-fields.v1",
                    "answer-review=bounded-three-composition-repair.v1",
                ),
            ),
            (
                COMPACT_REVIEW_APPLICATION_PROFILE_ID,
                CODEX_SEMANTIC_PROFILE_V26_ID,
                (
                    "paragraph-reconstruction=super-rag-logical-paragraphs.v3",
                    "structural-recovery=super-rag-structural-context-recovery.v1",
                    "runtime-fix=structural-recovery-pre-request-fail-soft.v2",
                    "runtime-fix=final-semantic-closure-preserve-initial-qualified.v1",
                    "answer-release=final-minimal-source-bound-draft.v1",
                    "runtime-fix=unexpected-structural-recovery-terminalization.v2",
                    "evidence-assessment=conservative-structured-closure.v1",
                    "answer-review=independent-claim-requirement-audit.v1",
                    "answer-rendering=preserve-reviewed-layout.v1",
                    "answer-synthesis=joint-source-bound-inference.v1",
                    "semantic-call-timeout=180-seconds.v1",
                    "answer-contract=proportionate-materiality.v1",
                    "answer-contract=predicate-focused-materiality.v1",
                    "answer-release=preserve-checkpoint-on-rebuild-failure.v1",
                    "retrieval=pre-draft-qualified-named-gap-recovery.v1",
                    "evidence-selection=premise-complete-compositional-support.v1",
                    "evidence-handoff=retain-bounded-candidates-for-claims.v1",
                    "answer-synthesis=separate-claim-inventory-and-draft.v1",
                    "claim-repair=accumulate-source-closed-subsets.v1",
                    "evidence-handoff=balance-continuity-and-corrective-waves.v1",
                    "evidence-assessment=preserve-initial-retrieval-rank.v1",
                    "answer-recovery=expand-omitted-claims-from-admitted-evidence.v1",
                    "claim-inventory=contract-level-premise-completeness-audit.v1",
                    "evidence-handoff=semantic-selection-then-retrieval-rank.v1",
                    "query-planning=diversified-semantic-expansion-lanes.v2",
                    "query-planning=bounded-four-lane-compound-requirements.v3",
                    "answer-contract=concise-planning-fields.v1",
                    "answer-review=bounded-three-composition-repair.v1",
                    "answer-contract=provider-enforced-compact-schema.v1",
                    "answer-revision=preserve-supported-units.v1",
                ),
            ),
            (
                LOW_REASONING_REVIEW_APPLICATION_PROFILE_ID,
                CODEX_SEMANTIC_PROFILE_V27_ID,
                (
                    "paragraph-reconstruction=super-rag-logical-paragraphs.v3",
                    "structural-recovery=super-rag-structural-context-recovery.v1",
                    "runtime-fix=structural-recovery-pre-request-fail-soft.v2",
                    "runtime-fix=final-semantic-closure-preserve-initial-qualified.v1",
                    "answer-release=final-minimal-source-bound-draft.v1",
                    "runtime-fix=unexpected-structural-recovery-terminalization.v2",
                    "evidence-assessment=conservative-structured-closure.v1",
                    "answer-review=independent-claim-requirement-audit.v1",
                    "answer-rendering=preserve-reviewed-layout.v1",
                    "answer-synthesis=joint-source-bound-inference.v1",
                    "semantic-call-timeout=180-seconds.v1",
                    "answer-contract=proportionate-materiality.v1",
                    "answer-contract=predicate-focused-materiality.v1",
                    "answer-release=preserve-checkpoint-on-rebuild-failure.v1",
                    "retrieval=pre-draft-qualified-named-gap-recovery.v1",
                    "evidence-selection=premise-complete-compositional-support.v1",
                    "evidence-handoff=retain-bounded-candidates-for-claims.v1",
                    "answer-synthesis=separate-claim-inventory-and-draft.v1",
                    "claim-repair=accumulate-source-closed-subsets.v1",
                    "evidence-handoff=balance-continuity-and-corrective-waves.v1",
                    "evidence-assessment=preserve-initial-retrieval-rank.v1",
                    "answer-recovery=expand-omitted-claims-from-admitted-evidence.v1",
                    "claim-inventory=contract-level-premise-completeness-audit.v1",
                    "evidence-handoff=semantic-selection-then-retrieval-rank.v1",
                    "query-planning=diversified-semantic-expansion-lanes.v2",
                    "query-planning=bounded-four-lane-compound-requirements.v3",
                    "answer-contract=concise-planning-fields.v1",
                    "answer-review=bounded-three-composition-repair.v1",
                    "answer-contract=provider-enforced-compact-schema.v1",
                    "answer-revision=preserve-supported-units.v1",
                    "claim-inventory=bounded-sixteen-claims.v1",
                    "answer-review=concise-low-reasoning-record.v1",
                ),
            ),
            (
                MATERIAL_CONTRACT_REVIEW_APPLICATION_PROFILE_ID,
                CODEX_SEMANTIC_PROFILE_V28_ID,
                (
                    "paragraph-reconstruction=super-rag-logical-paragraphs.v3",
                    "structural-recovery=super-rag-structural-context-recovery.v1",
                    "runtime-fix=structural-recovery-pre-request-fail-soft.v2",
                    "runtime-fix=final-semantic-closure-preserve-initial-qualified.v1",
                    "answer-release=final-minimal-source-bound-draft.v1",
                    "runtime-fix=unexpected-structural-recovery-terminalization.v2",
                    "evidence-assessment=conservative-structured-closure.v1",
                    "answer-review=independent-claim-requirement-audit.v1",
                    "answer-rendering=preserve-reviewed-layout.v1",
                    "answer-synthesis=joint-source-bound-inference.v1",
                    "semantic-call-timeout=180-seconds.v1",
                    "answer-contract=proportionate-materiality.v1",
                    "answer-contract=predicate-focused-materiality.v1",
                    "answer-release=preserve-checkpoint-on-rebuild-failure.v1",
                    "retrieval=pre-draft-qualified-named-gap-recovery.v1",
                    "evidence-selection=premise-complete-compositional-support.v1",
                    "evidence-handoff=retain-bounded-candidates-for-claims.v1",
                    "answer-synthesis=separate-claim-inventory-and-draft.v1",
                    "claim-repair=accumulate-source-closed-subsets.v1",
                    "evidence-handoff=balance-continuity-and-corrective-waves.v1",
                    "evidence-assessment=preserve-initial-retrieval-rank.v1",
                    "answer-recovery=expand-omitted-claims-from-admitted-evidence.v1",
                    "claim-inventory=contract-level-premise-completeness-audit.v1",
                    "evidence-handoff=semantic-selection-then-retrieval-rank.v1",
                    "query-planning=diversified-semantic-expansion-lanes.v2",
                    "query-planning=bounded-four-lane-compound-requirements.v3",
                    "answer-contract=concise-planning-fields.v1",
                    "answer-review=bounded-three-composition-repair.v1",
                    "answer-contract=provider-enforced-compact-schema.v1",
                    "answer-revision=preserve-supported-units.v1",
                    "claim-inventory=bounded-sixteen-claims.v1",
                    "answer-review=concise-low-reasoning-record.v1",
                    "answer-contract-review=material-defects-only.v1",
                ),
            ),
            (
                MEDIUM_REASONING_CLAIM_APPLICATION_PROFILE_ID,
                CODEX_SEMANTIC_PROFILE_V29_ID,
                (
                    "paragraph-reconstruction=super-rag-logical-paragraphs.v3",
                    "structural-recovery=super-rag-structural-context-recovery.v1",
                    "runtime-fix=structural-recovery-pre-request-fail-soft.v2",
                    "runtime-fix=final-semantic-closure-preserve-initial-qualified.v1",
                    "answer-release=final-minimal-source-bound-draft.v1",
                    "runtime-fix=unexpected-structural-recovery-terminalization.v2",
                    "evidence-assessment=conservative-structured-closure.v1",
                    "answer-review=independent-claim-requirement-audit.v1",
                    "answer-rendering=preserve-reviewed-layout.v1",
                    "answer-synthesis=joint-source-bound-inference.v1",
                    "semantic-call-timeout=180-seconds.v1",
                    "answer-contract=proportionate-materiality.v1",
                    "answer-contract=predicate-focused-materiality.v1",
                    "answer-release=preserve-checkpoint-on-rebuild-failure.v1",
                    "retrieval=pre-draft-qualified-named-gap-recovery.v1",
                    "evidence-selection=premise-complete-compositional-support.v1",
                    "evidence-handoff=retain-bounded-candidates-for-claims.v1",
                    "answer-synthesis=separate-claim-inventory-and-draft.v1",
                    "claim-repair=accumulate-source-closed-subsets.v1",
                    "evidence-handoff=balance-continuity-and-corrective-waves.v1",
                    "evidence-assessment=preserve-initial-retrieval-rank.v1",
                    "answer-recovery=expand-omitted-claims-from-admitted-evidence.v1",
                    "claim-inventory=contract-level-premise-completeness-audit.v1",
                    "evidence-handoff=semantic-selection-then-retrieval-rank.v1",
                    "query-planning=diversified-semantic-expansion-lanes.v2",
                    "query-planning=bounded-four-lane-compound-requirements.v3",
                    "answer-contract=concise-planning-fields.v1",
                    "answer-review=bounded-three-composition-repair.v1",
                    "answer-contract=provider-enforced-compact-schema.v1",
                    "answer-revision=preserve-supported-units.v1",
                    "claim-inventory=bounded-sixteen-claims.v1",
                    "answer-review=concise-low-reasoning-record.v1",
                    "answer-contract-review=material-defects-only.v1",
                    "claim-extraction=medium-reasoning-source-closure.v1",
                ),
            ),
            (
                BOUNDED_CLAIM_EXPANSION_APPLICATION_PROFILE_ID,
                CODEX_SEMANTIC_PROFILE_V30_ID,
                (
                    "paragraph-reconstruction=super-rag-logical-paragraphs.v3",
                    "structural-recovery=super-rag-structural-context-recovery.v1",
                    "runtime-fix=structural-recovery-pre-request-fail-soft.v2",
                    "runtime-fix=final-semantic-closure-preserve-initial-qualified.v1",
                    "answer-release=final-minimal-source-bound-draft.v1",
                    "runtime-fix=unexpected-structural-recovery-terminalization.v2",
                    "evidence-assessment=conservative-structured-closure.v1",
                    "answer-review=independent-claim-requirement-audit.v1",
                    "answer-rendering=preserve-reviewed-layout.v1",
                    "answer-synthesis=joint-source-bound-inference.v1",
                    "semantic-call-timeout=180-seconds.v1",
                    "answer-contract=proportionate-materiality.v1",
                    "answer-contract=predicate-focused-materiality.v1",
                    "answer-release=preserve-checkpoint-on-rebuild-failure.v1",
                    "retrieval=pre-draft-qualified-named-gap-recovery.v1",
                    "evidence-selection=premise-complete-compositional-support.v1",
                    "evidence-handoff=retain-bounded-candidates-for-claims.v1",
                    "answer-synthesis=separate-claim-inventory-and-draft.v1",
                    "claim-repair=accumulate-source-closed-subsets.v1",
                    "evidence-handoff=balance-continuity-and-corrective-waves.v1",
                    "evidence-assessment=preserve-initial-retrieval-rank.v1",
                    "answer-recovery=expand-omitted-claims-from-admitted-evidence.v1",
                    "claim-inventory=contract-level-premise-completeness-audit.v1",
                    "evidence-handoff=semantic-selection-then-retrieval-rank.v1",
                    "query-planning=diversified-semantic-expansion-lanes.v2",
                    "query-planning=bounded-four-lane-compound-requirements.v3",
                    "answer-contract=concise-planning-fields.v1",
                    "answer-review=bounded-three-composition-repair.v1",
                    "answer-contract=provider-enforced-compact-schema.v1",
                    "answer-revision=preserve-supported-units.v1",
                    "claim-inventory=bounded-sixteen-claims.v1",
                    "answer-review=concise-low-reasoning-record.v1",
                    "answer-contract-review=material-defects-only.v1",
                    "claim-extraction=medium-reasoning-source-closure.v1",
                    "claim-expansion=two-bounded-source-closure-repairs.v1",
                ),
            ),
            (
                TARGETED_CLAIM_EXPANSION_APPLICATION_PROFILE_ID,
                CODEX_SEMANTIC_PROFILE_V31_ID,
                (
                    "paragraph-reconstruction=super-rag-logical-paragraphs.v3",
                    "structural-recovery=super-rag-structural-context-recovery.v1",
                    "runtime-fix=structural-recovery-pre-request-fail-soft.v2",
                    "runtime-fix=final-semantic-closure-preserve-initial-qualified.v1",
                    "answer-release=final-minimal-source-bound-draft.v1",
                    "runtime-fix=unexpected-structural-recovery-terminalization.v2",
                    "evidence-assessment=conservative-structured-closure.v1",
                    "answer-review=independent-claim-requirement-audit.v1",
                    "answer-rendering=preserve-reviewed-layout.v1",
                    "answer-synthesis=joint-source-bound-inference.v1",
                    "semantic-call-timeout=180-seconds.v1",
                    "answer-contract=proportionate-materiality.v1",
                    "answer-contract=predicate-focused-materiality.v1",
                    "answer-release=preserve-checkpoint-on-rebuild-failure.v1",
                    "retrieval=pre-draft-qualified-named-gap-recovery.v1",
                    "evidence-selection=premise-complete-compositional-support.v1",
                    "evidence-handoff=retain-bounded-candidates-for-claims.v1",
                    "answer-synthesis=separate-claim-inventory-and-draft.v1",
                    "claim-repair=accumulate-source-closed-subsets.v1",
                    "evidence-handoff=balance-continuity-and-corrective-waves.v1",
                    "evidence-assessment=preserve-initial-retrieval-rank.v1",
                    "answer-recovery=expand-omitted-claims-from-admitted-evidence.v1",
                    "claim-inventory=contract-level-premise-completeness-audit.v1",
                    "evidence-handoff=semantic-selection-then-retrieval-rank.v1",
                    "query-planning=diversified-semantic-expansion-lanes.v2",
                    "query-planning=bounded-four-lane-compound-requirements.v3",
                    "answer-contract=concise-planning-fields.v1",
                    "answer-review=bounded-three-composition-repair.v1",
                    "answer-contract=provider-enforced-compact-schema.v1",
                    "answer-revision=preserve-supported-units.v1",
                    "claim-inventory=bounded-sixteen-claims.v1",
                    "answer-review=concise-low-reasoning-record.v1",
                    "answer-contract-review=material-defects-only.v1",
                    "claim-extraction=medium-reasoning-source-closure.v1",
                    "claim-expansion=two-bounded-source-closure-repairs.v1",
                    "claim-expansion=reviewer-targeted-evidence-handoff.v1",
                ),
            ),
        )
    )
    targeted_claim_expansion = next(
        profile
        for profile in successors
        if profile.profile_id == TARGETED_CLAIM_EXPANSION_APPLICATION_PROFILE_ID
    )
    successor = _build_profile(
        profile_id=SUCCESSOR_APPLICATION_PROFILE_ID,
        base_profile_id=SUCCESSOR_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V32_ID),
        retrieval=RAGI_PARAGRAPH_STRUCTURAL_RECOVERY_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=request_budget,
        deviations=(
            *targeted_claim_expansion.deviations,
            "query-planning=independent-named-comparison-obligations.v1",
            "claim-inventory=bounded-twelve-nonredundant-claims.v1",
        ),
    )
    obligation_only = _build_profile(
        profile_id=OBLIGATION_ONLY_APPLICATION_PROFILE_ID,
        base_profile_id=OBLIGATION_ONLY_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V34_ID),
        retrieval=RAGI_PARAGRAPH_STRUCTURAL_RECOVERY_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=request_budget,
        deviations=(
            *targeted_claim_expansion.deviations,
            "query-planning=typed-retrieval-obligations.v1",
        ),
    )
    claim_ceiling_ablation = _build_profile(
        profile_id=CLAIM_CEILING_ABLATION_APPLICATION_PROFILE_ID,
        base_profile_id=CLAIM_CEILING_ABLATION_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V35_ID),
        retrieval=RAGI_PARAGRAPH_STRUCTURAL_RECOVERY_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=request_budget,
        deviations=(
            *obligation_only.deviations,
            "claim-inventory=bounded-twelve-nonredundant-claims.v1",
        ),
    )
    evidence_closure_successor = _build_profile(
        profile_id=EVIDENCE_CLOSURE_SUCCESSOR_APPLICATION_PROFILE_ID,
        base_profile_id=EVIDENCE_CLOSURE_SUCCESSOR_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V36_ID),
        retrieval=RAGI_PARAGRAPH_STRUCTURAL_RECOVERY_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=request_budget,
        deviations=(
            *obligation_only.deviations,
            "evidence-assessment=immediate-conservative-typed-closure.v1",
        ),
    )
    obligation_identity_successor = _build_profile(
        profile_id=OBLIGATION_IDENTITY_SUCCESSOR_APPLICATION_PROFILE_ID,
        base_profile_id=OBLIGATION_IDENTITY_SUCCESSOR_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V37_ID),
        retrieval=RAGI_PARAGRAPH_STRUCTURAL_RECOVERY_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=request_budget,
        deviations=(
            *evidence_closure_successor.deviations,
            "query-planning=typed-obligations-in-authenticated-plan-identity.v1",
        ),
    )
    single_pass_contract = _build_profile(
        profile_id=SINGLE_PASS_CONTRACT_APPLICATION_PROFILE_ID,
        base_profile_id=SINGLE_PASS_CONTRACT_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V38_ID),
        retrieval=RAGI_PARAGRAPH_STRUCTURAL_RECOVERY_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=request_budget,
        deviations=(
            *obligation_identity_successor.deviations,
            "answer-contract=self-reviewed-single-pass-planning.v1",
        ),
    )
    two_composition = _build_profile(
        profile_id=TWO_COMPOSITION_APPLICATION_PROFILE_ID,
        base_profile_id=TWO_COMPOSITION_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V39_ID),
        retrieval=RAGI_PARAGRAPH_STRUCTURAL_RECOVERY_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=request_budget,
        deviations=(
            *single_pass_contract.deviations,
            "answer-synthesis=two-composition-reviewed-checkpoint.v1",
        ),
    )
    low_reasoning_bounded_tasks = _build_profile(
        profile_id=LOW_REASONING_BOUNDED_TASKS_APPLICATION_PROFILE_ID,
        base_profile_id=LOW_REASONING_BOUNDED_TASKS_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V40_ID),
        retrieval=RAGI_PARAGRAPH_STRUCTURAL_RECOVERY_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=request_budget,
        deviations=(
            *single_pass_contract.deviations,
            "semantic-reasoning=low-bounded-tasks-medium-claims.v1",
        ),
    )
    source_disciplined_draft = _build_profile(
        profile_id=SOURCE_DISCIPLINED_DRAFT_APPLICATION_PROFILE_ID,
        base_profile_id=SOURCE_DISCIPLINED_DRAFT_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V41_ID),
        retrieval=RAGI_PARAGRAPH_STRUCTURAL_RECOVERY_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=request_budget,
        deviations=(
            *single_pass_contract.deviations,
            "answer-synthesis=sentence-level-source-closure-preflight.v1",
        ),
    )
    adaptive_context = _build_profile(
        profile_id=ADAPTIVE_CONTEXT_APPLICATION_PROFILE_ID,
        base_profile_id=ADAPTIVE_CONTEXT_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V42_ID),
        retrieval=RAGI_ADAPTIVE_CONTEXT_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=request_budget,
        deviations=(
            *single_pass_contract.deviations,
            "answer-detail=adaptive-brief-standard-expanded.v1",
            "context-scope=semantic-proposal-deterministic-admission.v1",
        ),
    )
    parallel_adaptive_context = _build_profile(
        profile_id=PARALLEL_ADAPTIVE_CONTEXT_APPLICATION_PROFILE_ID,
        base_profile_id=PARALLEL_ADAPTIVE_CONTEXT_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V43_ID),
        retrieval=RAGI_ADAPTIVE_CONTEXT_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=request_budget,
        deviations=(
            *adaptive_context.deviations,
            "semantic-execution=bounded-source-scope-width-two.v1",
        ),
    )
    learned_hybrid = _build_profile(
        profile_id=LEARNED_HYBRID_APPLICATION_PROFILE_ID,
        base_profile_id=LEARNED_HYBRID_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V44_ID),
        retrieval=RAGI_HYBRID_PROTECTED_RRF_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=request_budget,
        deviations=(
            *adaptive_context.deviations,
            "retrieval=independent-bm25-qwen3-embedding-protected-rrf.v1",
            "reference-expansion=bounded-internal-document.v1",
        ),
    )
    learned_hybrid_reranker_4b = _build_profile(
        profile_id=LEARNED_HYBRID_RERANKER_4B_APPLICATION_PROFILE_ID,
        base_profile_id=LEARNED_HYBRID_RERANKER_4B_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V45_ID),
        retrieval=RAGI_HYBRID_QWEN3_RERANKER_4B_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=request_budget,
        deviations=(
            *learned_hybrid.deviations,
            "reranking=qwen3-reranker-4b-fused-pool-protected.v1",
        ),
    )
    selected_learned_hybrid = _build_profile(
        profile_id=SELECTED_LEARNED_HYBRID_APPLICATION_PROFILE_ID,
        base_profile_id=SELECTED_LEARNED_HYBRID_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V46_ID),
        retrieval=RAGI_HYBRID_QWEN3_4B_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=request_budget,
        deviations=(
            *learned_hybrid.deviations,
            "embedding=qwen3-4b-q8-2560-development-selected.v1",
            "semantic-call-timeout=300-seconds.v1",
        ),
    )
    v01 = _build_profile(
        profile_id=HIERARCHICAL_DOCUMENT_CANDIDATE_APPLICATION_PROFILE_ID,
        base_profile_id=SELECTED_LEARNED_HYBRID_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V46_ID),
        retrieval=RAGI_HYBRID_QWEN3_4B_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=request_budget,
        deviations=(
            *selected_learned_hybrid.deviations,
            "product-version=v0.1",
            "hierarchical-reading=guarded-adaptive-complete-or-serial.v2",
            "hierarchical-fallback=ragi-application-codex-semantic-v47",
        ),
    )
    conversational_budget = RequestBudget(
        total_ms=1_200_000,
        synthesis_reserve_ms=600_000,
    )
    conversational_v01 = _build_profile(
        profile_id=CONVERSATIONAL_MEMORY_APPLICATION_PROFILE_ID,
        base_profile_id=HIERARCHICAL_DOCUMENT_CANDIDATE_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V50_ID),
        retrieval=RAGI_HYBRID_QWEN3_4B_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=conversational_budget,
        deviations=(
            *v01.deviations,
            "conversation-resolution=bounded-same-session.v1",
            "semantic-wall-time=1200-seconds.v1",
        ),
    )
    claim_bound_draft = _build_profile(
        profile_id=CLAIM_BOUND_DRAFT_APPLICATION_PROFILE_ID,
        base_profile_id=CONVERSATIONAL_MEMORY_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V51_ID),
        retrieval=RAGI_HYBRID_QWEN3_4B_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=conversational_budget,
        deviations=(
            *conversational_v01.deviations,
            "answer-draft-input=approved-claim-bound-evidence.v1",
        ),
    )
    checkpoint_first = _build_profile(
        profile_id=CHECKPOINT_FIRST_APPLICATION_PROFILE_ID,
        base_profile_id=CONVERSATIONAL_MEMORY_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V52_ID),
        retrieval=RAGI_HYBRID_QWEN3_4B_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=conversational_budget,
        deviations=(
            *conversational_v01.deviations,
            "answer-recovery=complete-sequence-reserve-before-optional-rebuild.v1",
        ),
    )
    luna_medium = _build_profile(
        profile_id=LUNA_MEDIUM_APPLICATION_PROFILE_ID,
        base_profile_id=CONVERSATIONAL_MEMORY_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V53_ID),
        retrieval=RAGI_HYBRID_QWEN3_4B_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=conversational_budget,
        deviations=(
            *conversational_v01.deviations,
            "semantic-model=gpt-5.6-luna-medium-priority.v1",
        ),
    )
    claim_closure_reliability = _build_profile(
        profile_id=CLAIM_CLOSURE_RELIABILITY_APPLICATION_PROFILE_ID,
        base_profile_id=CONVERSATIONAL_MEMORY_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V54_ID),
        retrieval=RAGI_HYBRID_QWEN3_4B_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=conversational_budget,
        deviations=(
            *conversational_v01.deviations,
            "claim-closure=deterministic-verbatim-recovery-and-binding-safe-subset.v1",
        ),
    )
    verbatim_claim = _build_profile(
        profile_id=VERBATIM_CLAIM_APPLICATION_PROFILE_ID,
        base_profile_id=CONVERSATIONAL_MEMORY_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V55_ID),
        retrieval=RAGI_HYBRID_QWEN3_4B_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=conversational_budget,
        deviations=(
            *conversational_v01.deviations,
            "claim-output=single-verbatim-source-string.v1",
        ),
    )
    source_span_claim = _build_profile(
        profile_id=SOURCE_SPAN_CLAIM_APPLICATION_PROFILE_ID,
        base_profile_id=CONVERSATIONAL_MEMORY_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V56_ID),
        retrieval=RAGI_HYBRID_QWEN3_4B_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=conversational_budget,
        deviations=(
            *conversational_v01.deviations,
            "claim-output=authenticated-source-span-selection.v1",
        ),
    )
    ragi_v03 = _build_profile(
        profile_id=RAGI_V03_APPLICATION_PROFILE_ID,
        base_profile_id=CONVERSATIONAL_MEMORY_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V56_ID),
        retrieval=RAGI_HYBRID_QWEN3_4B_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=conversational_budget,
        deviations=(
            *conversational_v01.deviations,
            "claim-output=authenticated-source-span-selection.v1",
        ),
    )
    independent_contract_review = _build_profile(
        profile_id=INDEPENDENT_CONTRACT_REVIEW_APPLICATION_PROFILE_ID,
        base_profile_id=RAGI_V03_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V58_ID),
        retrieval=RAGI_HYBRID_QWEN3_4B_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=conversational_budget,
        deviations=(
            *ragi_v03.deviations,
            "answer-contract=independent-proportionate-review.v1",
        ),
    )
    proportionate_usefulness = _build_profile(
        profile_id=PROPORTIONATE_USEFULNESS_APPLICATION_PROFILE_ID,
        base_profile_id=INDEPENDENT_CONTRACT_REVIEW_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V59_ID),
        retrieval=RAGI_HYBRID_QWEN3_4B_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=conversational_budget,
        deviations=(
            *independent_contract_review.deviations,
            "answer-review=proportionate-qualified-completion.v1",
        ),
    )
    long_form_expanded = _build_profile(
        profile_id=LONG_FORM_EXPANDED_APPLICATION_PROFILE_ID,
        base_profile_id=RAGI_V03_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V57_ID),
        retrieval=RAGI_HYBRID_QWEN3_4B_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=conversational_budget,
        deviations=(
            *ragi_v03.deviations,
            "expanded-answer=long-form-structured-analysis.v1",
        ),
    )
    planning_repair = _build_profile(
        profile_id=PLANNING_REPAIR_APPLICATION_PROFILE_ID,
        base_profile_id=PROPORTIONATE_USEFULNESS_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V60_ID),
        retrieval=RAGI_HYBRID_QWEN3_4B_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=conversational_budget,
        deviations=(
            *proportionate_usefulness.deviations,
            "question-planning=field-specific-bounded-repair.v1",
        ),
    )
    long_form_planning_repair = _build_profile(
        profile_id=LONG_FORM_PLANNING_REPAIR_APPLICATION_PROFILE_ID,
        base_profile_id=LONG_FORM_EXPANDED_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V61_ID),
        retrieval=RAGI_HYBRID_QWEN3_4B_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=conversational_budget,
        deviations=(
            *long_form_expanded.deviations,
            "question-planning=field-specific-bounded-repair.v1",
        ),
    )
    ragi_v041 = _build_profile(
        profile_id=RAGI_V041_APPLICATION_PROFILE_ID,
        base_profile_id=LONG_FORM_PLANNING_REPAIR_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V62_ID),
        retrieval=RAGI_HYBRID_QWEN3_4B_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=conversational_budget,
        deviations=(
            *proportionate_usefulness.deviations,
            "expanded-answer=long-form-structured-analysis.v1",
            "question-planning=field-specific-bounded-repair.v1",
        ),
    )
    ragi_v042 = _build_profile(
        profile_id=RAGI_V042_APPLICATION_PROFILE_ID,
        base_profile_id=RAGI_V041_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V62_ID),
        retrieval=RAGI_HYBRID_QWEN3_4B_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=conversational_budget,
        deviations=(
            *ragi_v041.deviations,
            "operations=compact-incremental-save-and-ollama-acceptance.v1",
        ),
    )
    ragi_v043 = _build_profile(
        profile_id=RAGI_V043_APPLICATION_PROFILE_ID,
        base_profile_id=RAGI_V042_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V80_ID),
        retrieval=RAGI_HYBRID_QWEN3_4B_CLEAN_RERANKER_PARAGRAPH_V4_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=conversational_budget,
        deviations=(
            *ragi_v042.deviations,
            "retrieval=ragi-learned-hybrid-qwen3-4b-reranker-clean.v2",
            "referenced-figure-selection=text-only-semantic-shortlist.v1",
        ),
    )
    ragi_v044 = _build_profile(
        profile_id=RAGI_V044_APPLICATION_PROFILE_ID,
        base_profile_id=RAGI_V043_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V81_ID),
        retrieval=RAGI_HYBRID_QWEN3_4B_CLEAN_RERANKER_PARAGRAPH_V4_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=conversational_budget,
        deviations=(
            *ragi_v043.deviations,
            "referenced-figure-reading=authenticated-pre-sufficiency-v2-image-dispatch.v1",
        ),
    )
    ragi_v045 = _build_profile(
        profile_id=RAGI_V045_APPLICATION_PROFILE_ID,
        base_profile_id=RAGI_V044_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V82_ID),
        retrieval=RAGI_HYBRID_QWEN3_4B_CAPTION_DISCOVERY_PILOT_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=conversational_budget,
        deviations=(
            *ragi_v044.deviations,
            "retrieval=depth32-qwen-with-public-caption-discovery.v1",
            "referenced-figure-selection=caption-aware-v2.v1",
        ),
    )
    ragi_v046 = _build_profile(
        profile_id=RAGI_V046_APPLICATION_PROFILE_ID,
        base_profile_id=RAGI_V045_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V83_ID),
        retrieval=RAGI_HYBRID_QWEN3_4B_CAPTION_DISCOVERY_PILOT_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=conversational_budget,
        deviations=(
            *ragi_v045.deviations,
            "codex-client=0.159.0-exact-digest.v1",
        ),
    )
    ragi_v047 = _build_profile(
        profile_id=RAGI_V047_APPLICATION_PROFILE_ID,
        base_profile_id=RAGI_V046_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V84_ID),
        retrieval=RAGI_HYBRID_QWEN3_4B_CAPTION_DISCOVERY_PILOT_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=conversational_budget,
        deviations=(
            *ragi_v046.deviations,
            "codex-client=0.159.2-exact-digest.v1",
        ),
    )
    ragi_v048 = _build_profile(
        profile_id=RAGI_V048_APPLICATION_PROFILE_ID,
        base_profile_id=RAGI_V047_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V85_ID),
        retrieval=RAGI_HYBRID_QWEN3_4B_CAPTION_DISCOVERY_PILOT_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=conversational_budget,
        deviations=(
            *ragi_v047.deviations,
            "codex-client=0.160.1-exact-digest.v1",
        ),
    )
    ragi_v049 = _build_profile(
        profile_id=RAGI_V049_APPLICATION_PROFILE_ID,
        base_profile_id=RAGI_V048_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V86_ID),
        retrieval=RAGI_HYBRID_QWEN3_4B_CAPTION_DISCOVERY_PILOT_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=conversational_budget,
        deviations=(
            *ragi_v048.deviations,
            "codex-client=0.162.0-alpha.2-exact-digest.v1",
        ),
    )
    ragi_v050 = _build_profile(
        profile_id=RAGI_V050_APPLICATION_PROFILE_ID,
        base_profile_id=RAGI_V049_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V87_ID),
        retrieval=RAGI_HYBRID_QWEN3_4B_CAPTION_DISCOVERY_PILOT_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=conversational_budget,
        deviations=(
            *ragi_v049.deviations,
            "codex-client=0.162.0-alpha.17.2-exact-digest.v1",
        ),
    )
    ranked_fusion = _build_profile(
        profile_id=RANKED_FUSION_APPLICATION_PROFILE_ID,
        base_profile_id=RAGI_V042_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V63_ID),
        retrieval=RAGI_HYBRID_QWEN3_4B_RANKED_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=conversational_budget,
        deviations=(
            *ragi_v042.deviations,
            "retrieval-fusion=protected-membership-score-order.v1",
        ),
    )
    local_only_ollama = _build_profile(
        profile_id=LOCAL_ONLY_OLLAMA_APPLICATION_PROFILE_ID,
        base_profile_id=LOCAL_ONLY_OLLAMA_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(OLLAMA_SEMANTIC_PROFILE_V2_ID),
        retrieval=RAGI_PARAGRAPH_REQUIREMENT_WAVE_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=request_budget,
        deviations=(
            "provider-disclosure=loopback-local-only.v1",
            "retrieval=bm25-paragraph-requirement-wave.v1",
            "conversation-resolution=not-enabled.v1",
        ),
    )
    selected_learned_hybrid_reranker = _build_profile(
        profile_id=SELECTED_LEARNED_HYBRID_RERANKER_APPLICATION_PROFILE_ID,
        base_profile_id=SELECTED_LEARNED_HYBRID_RERANKER_APPLICATION_PROFILE_ID,
        semantic=semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V46_ID),
        retrieval=RAGI_HYBRID_QWEN3_4B_RERANKER_PROFILE,
        evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
        efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
        request_budget=request_budget,
        deviations=(
            *selected_learned_hybrid.deviations,
            "reranking=qwen3-reranker-4b-fused-pool-protected.v1",
        ),
    )
    study_semantic = semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V47_ID)
    local_retrieval_study_profiles = tuple(
        _build_profile(
            profile_id=profile_id,
            base_profile_id=profile_id,
            semantic=study_semantic,
            retrieval=retrieval,
            evidence=ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES,
            efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
            request_budget=request_budget,
            deviations=(
                "study=ragi-local-retrieval-84-v1",
                f"retrieval-condition={condition}",
                "answer-evidence-depth=12",
                "ranked-trace-depth=50",
                "wiki=disabled",
                "web-search=disabled",
            ),
        )
        for profile_id, retrieval, condition in (
            (
                LOCAL_RETRIEVAL_STUDY_BM25_APPLICATION_PROFILE_ID,
                LOCAL_RETRIEVAL_STUDY_BM25_PROFILE,
                "bm25",
            ),
            (
                LOCAL_RETRIEVAL_STUDY_DENSE_APPLICATION_PROFILE_ID,
                LOCAL_RETRIEVAL_STUDY_DENSE_PROFILE,
                "dense",
            ),
            (
                LOCAL_RETRIEVAL_STUDY_HYBRID_APPLICATION_PROFILE_ID,
                RAGI_HYBRID_QWEN3_4B_PROFILE,
                "hybrid",
            ),
            (
                LOCAL_RETRIEVAL_STUDY_RERANKED_APPLICATION_PROFILE_ID,
                RAGI_HYBRID_QWEN3_4B_RERANKER_PROFILE,
                "reranked",
            ),
        )
    )
    full_pipeline_ablation_profiles = tuple(
        _build_profile(
            profile_id=profile_id,
            base_profile_id=profile_id,
            semantic=study_semantic,
            retrieval=retrieval,
            evidence=FULL_PIPELINE_ABLATION_EVIDENCE_LANES,
            efficiency=PRODUCTION_LIBRARY_EFFICIENCY,
            request_budget=request_budget,
            deviations=(
                "study=ragi-full-pipeline-retrieval-ablation-v1",
                f"initial-retrieval-condition={condition}",
                "answer-detail=standard",
                "wiki=disabled",
                "web-search=disabled",
                "answer-memory=disabled",
                "cross-document-reference-expansion=disabled",
                "reranking=disabled",
            ),
        )
        for profile_id, retrieval, condition in (
            (
                FULL_PIPELINE_ABLATION_COSINE_APPLICATION_PROFILE_ID,
                LOCAL_RETRIEVAL_STUDY_DENSE_PROFILE,
                "cosine",
            ),
            (
                FULL_PIPELINE_ABLATION_BM25_APPLICATION_PROFILE_ID,
                LOCAL_RETRIEVAL_STUDY_BM25_PROFILE,
                "bm25",
            ),
            (
                FULL_PIPELINE_ABLATION_HYBRID_APPLICATION_PROFILE_ID,
                RAGI_HYBRID_QWEN3_4B_PROFILE,
                "hybrid",
            ),
        )
    )
    return {
        profile.profile_id: profile
        for profile in (
            *profiles,
            *successors,
            successor,
            obligation_only,
            claim_ceiling_ablation,
            evidence_closure_successor,
            obligation_identity_successor,
            single_pass_contract,
            two_composition,
            low_reasoning_bounded_tasks,
            source_disciplined_draft,
            adaptive_context,
            parallel_adaptive_context,
            learned_hybrid,
            learned_hybrid_reranker_4b,
            selected_learned_hybrid,
            v01,
            conversational_v01,
            claim_bound_draft,
            checkpoint_first,
            luna_medium,
            claim_closure_reliability,
            verbatim_claim,
            source_span_claim,
            ragi_v03,
            independent_contract_review,
            proportionate_usefulness,
            long_form_expanded,
            planning_repair,
            long_form_planning_repair,
            ragi_v041,
            ragi_v042,
            ragi_v043,
            ragi_v044,
            ragi_v045,
            ragi_v046,
            ragi_v047,
            ragi_v048,
            ragi_v049,
            ragi_v050,
            ranked_fusion,
            local_only_ollama,
            selected_learned_hybrid_reranker,
            *local_retrieval_study_profiles,
            *full_pipeline_ablation_profiles,
        )
    }


def application_runtime_profile_by_id(profile_id: str) -> ApplicationRuntimeProfile:
    try:
        return named_application_runtime_profiles()[profile_id]
    except KeyError as exc:
        raise ValueError(f"unknown application runtime profile: {profile_id}") from exc


def hierarchical_document_candidate_application_profile() -> (
    HierarchicalDocumentCandidateApplicationProfile
):
    """Build the authenticated hierarchical document reader."""

    from super_rag.retrieval.complete_document_reading import (
        INACTIVE_HIERARCHICAL_DOCUMENT_CANDIDATE_FEATURE_V2,
    )

    base = application_runtime_profile_by_id(SELECTED_LEARNED_HYBRID_APPLICATION_PROFILE_ID)
    scope_provider_profile = semantic_pipeline_profile_by_id(base.semantic_pipeline_profile_id)
    feature = INACTIVE_HIERARCHICAL_DOCUMENT_CANDIDATE_FEATURE_V2
    scope_semantic_profile_digest = canonical_digest(
        {
            "schema_version": "ragi-hierarchical-document-scope-semantic-profile.v1",
            "profile_id": feature.semantic_profile_id,
            "base_semantic_profile_id": base.semantic_pipeline_profile_id,
            "base_semantic_profile_digest": base.semantic_pipeline_profile_digest,
            "feature_profile_id": feature.profile_id,
            "feature_profile_digest": feature.digest,
            "task_kind": "source-scope-reading",
            "prompt_version": feature.prompt_version,
            "provider_identity": scope_provider_profile.execution_identity.model_dump(mode="json"),
        }
    )
    return HierarchicalDocumentCandidateApplicationProfile(
        base_application_profile_id="ragi-application-codex-semantic-v47",
        base_application_profile_digest=base.profile_digest,
        base_semantic_profile_id="ragi-codex-semantic-pipeline.v46",
        base_semantic_profile_digest=base.semantic_pipeline_profile_digest,
        base_retrieval_profile_id="ragi-learned-hybrid-qwen3-4b-protected-rrf.v1",
        base_retrieval_profile_digest=base.retrieval_profile_digest,
        scope_semantic_profile_id=feature.semantic_profile_id,
        scope_semantic_profile_digest=scope_semantic_profile_digest,
        scope_semantic_provider_identity=scope_provider_profile.execution_identity,
        feature_profile_id=feature.profile_id,
        feature_profile_digest=feature.digest,
    )


def integrated_profile_for_application(
    profile: ApplicationRuntimeProfile,
) -> IntegratedRagiProfile:
    """Rehydrate the authenticated integrated profile selected by an application profile."""

    integrated = _integrated_profile(
        semantic=semantic_pipeline_profile_by_id(profile.semantic_pipeline_profile_id),
        retrieval=library_retrieval_profile_by_id(profile.retrieval_profile_id),
        evidence=evidence_lane_profile_by_id(profile.evidence_lane_profile_id),
        efficiency=library_efficiency_profile_by_id(profile.efficiency_profile_id),
    )
    if (
        integrated.profile_id != profile.integrated_profile_id
        or integrated.profile_digest != profile.integrated_profile_digest
    ):
        raise ValueError("resolved application integrated-profile binding has drifted")
    return integrated


def resolve_application_runtime_profile(
    profile_id: str = DEFAULT_APPLICATION_PROFILE_ID,
    *,
    semantic_profile_id: str | None = None,
    retrieval_profile_id: str | None = None,
    evidence_lane_profile_id: str | None = None,
    efficiency_profile_id: str | None = None,
    request_budget: RequestBudget | None = None,
    writer_input_policy: WriterInputPolicy | None = None,
) -> ApplicationRuntimeProfile:
    """Resolve declared component deviations into a new complete authenticated profile."""

    base = application_runtime_profile_by_id(profile_id)
    semantic = semantic_pipeline_profile_by_id(
        semantic_profile_id or base.semantic_pipeline_profile_id
    )
    retrieval = library_retrieval_profile_by_id(retrieval_profile_id or base.retrieval_profile_id)
    if evidence_lane_profile_id is not None:
        evidence = evidence_lane_profile_by_id(evidence_lane_profile_id)
    elif semantic_profile_id is not None:
        evidence = (
            ADAPTIVE_ANSWER_CONTRACT_EVIDENCE_LANES
            if SemanticTaskKind.answer_contract_review in semantic.enabled_tasks
            else QUERY_PLANNED_EVIDENCE_LANES
        )
    else:
        evidence = evidence_lane_profile_by_id(base.evidence_lane_profile_id)
    efficiency = library_efficiency_profile_by_id(
        efficiency_profile_id or base.efficiency_profile_id
    )
    if writer_input_policy is not None and (
        profile_id != RAGI_V042_APPLICATION_PROFILE_ID
        or semantic.profile_id != CODEX_SEMANTIC_PROFILE_V62_ID
    ):
        raise ValueError("writer input policy requires the ordinary v0.42 application and v62")
    selected_budget = request_budget or base.request_budget
    deviations = tuple(
        item
        for item, changed in (
            (
                f"semantic={semantic.profile_id}",
                semantic.profile_id != base.semantic_pipeline_profile_id,
            ),
            (
                f"retrieval={retrieval.profile_id}",
                retrieval.profile_id != base.retrieval_profile_id,
            ),
            (
                f"evidence={evidence.profile_id}",
                evidence.profile_id != base.evidence_lane_profile_id,
            ),
            (
                f"efficiency={efficiency.profile_id}",
                efficiency.profile_id != base.efficiency_profile_id,
            ),
            ("request-budget", selected_budget != base.request_budget),
        )
        if changed
    )
    if writer_input_policy is not None:
        deviations += ("writer-input=" + writer_input_policy,)
    if not deviations:
        return base
    identity_payload = {
            "base": base.profile_id,
            "semantic": semantic.profile_id,
            "retrieval": retrieval.profile_id,
            "evidence": evidence.profile_id,
            "efficiency": efficiency.profile_id,
            "request_budget": selected_budget.model_dump(mode="json"),
    }
    if writer_input_policy is not None:
        identity_payload["writer_input_policy"] = writer_input_policy
    identity = canonical_digest(identity_payload).split(":", 1)[1][:16]
    return _build_profile(
        profile_id=f"{base.profile_id}+resolved-{identity}",
        base_profile_id=base.profile_id,
        semantic=semantic,
        retrieval=retrieval,
        evidence=evidence,
        efficiency=efficiency,
        request_budget=selected_budget,
        deviations=deviations,
        writer_input_policy=writer_input_policy,
    )


__all__ = [
    "ADAPTIVE_CONTEXT_APPLICATION_PROFILE_ID",
    "BOUNDED_CLAIM_EXPANSION_APPLICATION_PROFILE_ID",
    "BOUNDED_HANDOFF_SUCCESSOR_APPLICATION_PROFILE_ID",
    "CHECKPOINT_FIRST_APPLICATION_PROFILE_ID",
    "CHECKPOINT_PRESERVATION_SUCCESSOR_APPLICATION_PROFILE_ID",
    "CLAIM_ACCUMULATION_SUCCESSOR_APPLICATION_PROFILE_ID",
    "CLAIM_AUDIT_SUCCESSOR_APPLICATION_PROFILE_ID",
    "CLAIM_BOUND_DRAFT_APPLICATION_PROFILE_ID",
    "CLAIM_CEILING_ABLATION_APPLICATION_PROFILE_ID",
    "CLAIM_CLOSURE_RELIABILITY_APPLICATION_PROFILE_ID",
    "COMPACT_REVIEW_APPLICATION_PROFILE_ID",
    "COMPOSITIONAL_INFERENCE_SUCCESSOR_APPLICATION_PROFILE_ID",
    "CONCISE_THREE_ROUND_APPLICATION_PROFILE_ID",
    "CONCISE_TWO_ROUND_APPLICATION_PROFILE_ID",
    "CONVERSATIONAL_MEMORY_APPLICATION_PROFILE_ID",
    "CURRENT_DEVELOPMENT_APPLICATION_PROFILE_ID",
    "CURRENT_LAUNCHER_APPLICATION_PROFILE_ID",
    "CURRENT_ORDINARY_ROLLBACK_APPLICATION_PROFILE_ID",
    "CURRENT_PRODUCT_VERSION",
    "DEFAULT_APPLICATION_PROFILE_ID",
    "DEVELOPMENT_APPLICATION_PROFILE_ID",
    "DIVERSIFIED_QUERY_SUCCESSOR_APPLICATION_PROFILE_ID",
    "EVIDENCE_CLOSURE_SUCCESSOR_APPLICATION_PROFILE_ID",
    "FAIL_SOFT_SUCCESSOR_APPLICATION_PROFILE_ID",
    "FOUR_LANE_SUCCESSOR_APPLICATION_PROFILE_ID",
    "FULL_PIPELINE_ABLATION_BM25_APPLICATION_PROFILE_ID",
    "FULL_PIPELINE_ABLATION_COSINE_APPLICATION_PROFILE_ID",
    "FULL_PIPELINE_ABLATION_HYBRID_APPLICATION_PROFILE_ID",
    "HIERARCHICAL_DOCUMENT_CANDIDATE_APPLICATION_PROFILE_ID",
    "INDEPENDENT_CONTRACT_REVIEW_APPLICATION_PROFILE_ID",
    "INDEPENDENT_REVIEW_SUCCESSOR_APPLICATION_PROFILE_ID",
    "INITIAL_RANKED_SUCCESSOR_APPLICATION_PROFILE_ID",
    "INITIAL_SUCCESSOR_APPLICATION_PROFILE_ID",
    "LEARNED_HYBRID_APPLICATION_PROFILE_ID",
    "LEARNED_HYBRID_RERANKER_4B_APPLICATION_PROFILE_ID",
    "LOCAL_ONLY_OLLAMA_APPLICATION_PROFILE_ID",
    "LOCAL_RETRIEVAL_STUDY_BM25_APPLICATION_PROFILE_ID",
    "LOCAL_RETRIEVAL_STUDY_DENSE_APPLICATION_PROFILE_ID",
    "LOCAL_RETRIEVAL_STUDY_HYBRID_APPLICATION_PROFILE_ID",
    "LOCAL_RETRIEVAL_STUDY_RERANKED_APPLICATION_PROFILE_ID",
    "LONG_FORM_EXPANDED_APPLICATION_PROFILE_ID",
    "LONG_FORM_PLANNING_REPAIR_APPLICATION_PROFILE_ID",
    "LOW_REASONING_BOUNDED_TASKS_APPLICATION_PROFILE_ID",
    "LOW_REASONING_REVIEW_APPLICATION_PROFILE_ID",
    "LUNA_MEDIUM_APPLICATION_PROFILE_ID",
    "MATERIAL_CONTRACT_REVIEW_APPLICATION_PROFILE_ID",
    "MEDIUM_REASONING_CLAIM_APPLICATION_PROFILE_ID",
    "MINIMAL_DRAFT_SUCCESSOR_APPLICATION_PROFILE_ID",
    "OBLIGATION_IDENTITY_SUCCESSOR_APPLICATION_PROFILE_ID",
    "OBLIGATION_ONLY_APPLICATION_PROFILE_ID",
    "PARALLEL_ADAPTIVE_CONTEXT_APPLICATION_PROFILE_ID",
    "PLANNING_REPAIR_APPLICATION_PROFILE_ID",
    "PREDECESSOR_APPLICATION_PROFILE_ID",
    "PREDICATE_MATERIALITY_SUCCESSOR_APPLICATION_PROFILE_ID",
    "PREMISE_SELECTION_SUCCESSOR_APPLICATION_PROFILE_ID",
    "PROPORTIONATE_MATERIALITY_SUCCESSOR_APPLICATION_PROFILE_ID",
    "PROPORTIONATE_USEFULNESS_APPLICATION_PROFILE_ID",
    "QUALIFIED_GAP_SUCCESSOR_APPLICATION_PROFILE_ID",
    "RAGI_V03_APPLICATION_PROFILE_ID",
    "RAGI_V041_APPLICATION_PROFILE_ID",
    "RAGI_V042_APPLICATION_PROFILE_ID",
    "RAGI_V043_APPLICATION_PROFILE_ID",
    "RAGI_V044_APPLICATION_PROFILE_ID",
    "RAGI_V045_APPLICATION_PROFILE_ID",
    "RAGI_V046_APPLICATION_PROFILE_ID",
    "RAGI_V047_APPLICATION_PROFILE_ID",
    "RAGI_V048_APPLICATION_PROFILE_ID",
    "RAGI_V049_APPLICATION_PROFILE_ID",
    "RAGI_V050_APPLICATION_PROFILE_ID",
    "RANKED_CLAIM_HANDOFF_SUCCESSOR_APPLICATION_PROFILE_ID",
    "RANKED_FUSION_APPLICATION_PROFILE_ID",
    "RANKED_RECOVERY_SUCCESSOR_APPLICATION_PROFILE_ID",
    "SAME_EVIDENCE_RECOVERY_SUCCESSOR_APPLICATION_PROFILE_ID",
    "SELECTED_LEARNED_HYBRID_APPLICATION_PROFILE_ID",
    "SELECTED_LEARNED_HYBRID_RERANKER_APPLICATION_PROFILE_ID",
    "SEMANTIC_CLOSURE_SUCCESSOR_APPLICATION_PROFILE_ID",
    "SINGLE_PASS_CONTRACT_APPLICATION_PROFILE_ID",
    "SOURCE_DISCIPLINED_DRAFT_APPLICATION_PROFILE_ID",
    "SOURCE_SPAN_CLAIM_APPLICATION_PROFILE_ID",
    "SPLIT_CLAIM_SUCCESSOR_APPLICATION_PROFILE_ID",
    "SUCCESSOR_APPLICATION_PROFILE_ID",
    "TARGETED_CLAIM_EXPANSION_APPLICATION_PROFILE_ID",
    "TWO_COMPOSITION_APPLICATION_PROFILE_ID",
    "VERBATIM_CLAIM_APPLICATION_PROFILE_ID",
    "ApplicationRuntimeProfile",
    "HierarchicalDocumentCandidateApplicationProfile",
    "PromptVersionBinding",
    "application_runtime_profile_by_id",
    "hierarchical_document_candidate_application_profile",
    "integrated_profile_for_application",
    "named_application_runtime_profiles",
    "resolve_application_runtime_profile",
]
