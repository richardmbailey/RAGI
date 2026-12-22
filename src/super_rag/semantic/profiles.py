"""Coherent, versioned semantic pipeline profiles for the RAGI application."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, replace
from time import monotonic
from typing import Literal, cast, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.answer_detail import (
    ADAPTIVE_ANSWER_DETAIL_POLICY_V1,
    LONG_FORM_ANSWER_DETAIL_POLICY_V2,
    AnswerDetailPolicyBundle,
)
from super_rag.retrieval.passage_search import (
    BATCH_CHARS,
    PassageSearchProposals,
)
from super_rag.retrieval.passage_search import (
    PROMPT_VERSION as PASSAGE_SEARCH_PROMPT_VERSION,
)
from super_rag.retrieval.passage_search import (
    SEARCH_VERSION as PASSAGE_SEARCH_VERSION,
)
from super_rag.retrieval.referenced_figure_reading import (
    referenced_figure_reading_registration,
)
from super_rag.retrieval.referenced_figure_shortlist import (
    REFERENCED_FIGURE_SHORTLIST_PROMPT_VERSION,
    REFERENCED_FIGURE_SHORTLIST_PROMPT_VERSION_V2,
    REFERENCED_FIGURE_SHORTLIST_SCHEMA_VERSION,
    REFERENCED_FIGURE_SHORTLIST_TASK_CONTRACT_VERSION,
    REFERENCED_FIGURE_SHORTLIST_TASK_CONTRACT_VERSION_V2,
    ReferencedFigureShortlistProposal,
)
from super_rag.retrieval.semantic_answer_slice import semantic_answer_slice_registrations
from super_rag.retrieval.semantic_capabilities import (
    AdaptiveSemanticObligationQuestionPlanProposal,
    ConciseSemanticObligationQuestionPlanProposal,
    ConciseSemanticQuestionPlanProposal,
    MaterialEvidenceAssessmentProposal,
    RecommendationEvidenceAssessment,
    SemanticObligationAnswerContractReviewProposal,
    SemanticObligationEvidenceAssessmentProposal,
    SemanticReferenceEvidenceAssessmentProposal,
    StrictSemanticObligationEvidenceAssessmentProposal,
    semantic_capability_models,
)
from super_rag.semantic.codex_cli import (
    CodexClientAdmissionPolicy,
    CodexCliSemanticProvider,
)
from super_rag.semantic.concurrency import (
    PARALLEL_SCOPE_CONCURRENCY_POLICY,
    ProviderConcurrencyGovernor,
    SemanticConcurrencyPolicy,
)
from super_rag.semantic.contracts import (
    ModelExecutionIdentity,
    SemanticDisclosureClass,
    SemanticLocality,
    SemanticProviderKind,
    SemanticTaskBinding,
    SemanticTaskKind,
    SemanticWorkloadLimits,
)
from super_rag.semantic.ollama import OllamaExecutionOptions, OllamaSemanticProvider
from super_rag.semantic.openai_compatible import CompatibleOptions, CompatibleSemanticProvider
from super_rag.semantic.providers import SemanticProvider
from super_rag.semantic.runtime import (
    DurableSemanticAttemptRunner,
    InMemorySemanticCallRecordSink,
    SemanticCallRecordSink,
    SemanticDisclosureAuthority,
    SemanticInvocationAuditLimits,
    SemanticInvocationAuditSink,
    SemanticRuntime,
    SemanticRuntimeBudget,
    SemanticTaskRegistration,
)

CODEX_SEMANTIC_PROFILE_ID = "ragi-codex-semantic-pipeline.v3"
OLLAMA_SEMANTIC_PROFILE_ID = "ragi-ollama-semantic-pipeline.v3"
CODEX_SEMANTIC_PROFILE_V4_ID = "ragi-codex-semantic-pipeline.v4"
OLLAMA_SEMANTIC_PROFILE_V4_ID = "ragi-ollama-semantic-pipeline.v4"
CODEX_SEMANTIC_PROFILE_V5_ID = "ragi-codex-semantic-pipeline.v5"
CODEX_SEMANTIC_PROFILE_V6_ID = "ragi-codex-semantic-pipeline.v6"
CODEX_SEMANTIC_PROFILE_V7_ID = "ragi-codex-semantic-pipeline.v7"
CODEX_SEMANTIC_PROFILE_V8_ID = "ragi-codex-semantic-pipeline.v8"
CODEX_SEMANTIC_PROFILE_V9_ID = "ragi-codex-semantic-pipeline.v9"
CODEX_SEMANTIC_PROFILE_V10_ID = "ragi-codex-semantic-pipeline.v10"
CODEX_SEMANTIC_PROFILE_V11_ID = "ragi-codex-semantic-pipeline.v11"
CODEX_SEMANTIC_PROFILE_V12_ID = "ragi-codex-semantic-pipeline.v12"
CODEX_SEMANTIC_PROFILE_V13_ID = "ragi-codex-semantic-pipeline.v13"
CODEX_SEMANTIC_PROFILE_V14_ID = "ragi-codex-semantic-pipeline.v14"
CODEX_SEMANTIC_PROFILE_V15_ID = "ragi-codex-semantic-pipeline.v15"
CODEX_SEMANTIC_PROFILE_V16_ID = "ragi-codex-semantic-pipeline.v16"
CODEX_SEMANTIC_PROFILE_V17_ID = "ragi-codex-semantic-pipeline.v17"
CODEX_SEMANTIC_PROFILE_V18_ID = "ragi-codex-semantic-pipeline.v18"
CODEX_SEMANTIC_PROFILE_V19_ID = "ragi-codex-semantic-pipeline.v19"
CODEX_SEMANTIC_PROFILE_V20_ID = "ragi-codex-semantic-pipeline.v20"
CODEX_SEMANTIC_PROFILE_V21_ID = "ragi-codex-semantic-pipeline.v21"
CODEX_SEMANTIC_PROFILE_V22_ID = "ragi-codex-semantic-pipeline.v22"
CODEX_SEMANTIC_PROFILE_V23_ID = "ragi-codex-semantic-pipeline.v23"
CODEX_SEMANTIC_PROFILE_V24_ID = "ragi-codex-semantic-pipeline.v24"
CODEX_SEMANTIC_PROFILE_V25_ID = "ragi-codex-semantic-pipeline.v25"
CODEX_SEMANTIC_PROFILE_V26_ID = "ragi-codex-semantic-pipeline.v26"
CODEX_SEMANTIC_PROFILE_V27_ID = "ragi-codex-semantic-pipeline.v27"
CODEX_SEMANTIC_PROFILE_V28_ID = "ragi-codex-semantic-pipeline.v28"
CODEX_SEMANTIC_PROFILE_V29_ID = "ragi-codex-semantic-pipeline.v29"
CODEX_SEMANTIC_PROFILE_V30_ID = "ragi-codex-semantic-pipeline.v30"
CODEX_SEMANTIC_PROFILE_V31_ID = "ragi-codex-semantic-pipeline.v31"
CODEX_SEMANTIC_PROFILE_V32_ID = "ragi-codex-semantic-pipeline.v32"
CODEX_SEMANTIC_PROFILE_V33_ID = "ragi-codex-semantic-pipeline.v33"
CODEX_SEMANTIC_PROFILE_V34_ID = "ragi-codex-semantic-pipeline.v34"
CODEX_SEMANTIC_PROFILE_V35_ID = "ragi-codex-semantic-pipeline.v35"
CODEX_SEMANTIC_PROFILE_V36_ID = "ragi-codex-semantic-pipeline.v36"
CODEX_SEMANTIC_PROFILE_V37_ID = "ragi-codex-semantic-pipeline.v37"
CODEX_SEMANTIC_PROFILE_V38_ID = "ragi-codex-semantic-pipeline.v38"
CODEX_SEMANTIC_PROFILE_V39_ID = "ragi-codex-semantic-pipeline.v39"
CODEX_SEMANTIC_PROFILE_V40_ID = "ragi-codex-semantic-pipeline.v40"
CODEX_SEMANTIC_PROFILE_V41_ID = "ragi-codex-semantic-pipeline.v41"
CODEX_SEMANTIC_PROFILE_V42_ID = "ragi-codex-semantic-pipeline.v42"
CODEX_SEMANTIC_PROFILE_V43_ID = "ragi-codex-semantic-pipeline.v43"
CODEX_SEMANTIC_PROFILE_V44_ID = "ragi-codex-semantic-pipeline.v44"
CODEX_SEMANTIC_PROFILE_V45_ID = "ragi-codex-semantic-pipeline.v45"
CODEX_SEMANTIC_PROFILE_V46_ID = "ragi-codex-semantic-pipeline.v46"
CODEX_SEMANTIC_PROFILE_V47_ID = "ragi-codex-semantic-pipeline.v47"
CODEX_SEMANTIC_PROFILE_V48_ID = "ragi-codex-semantic-pipeline.v48"
CODEX_SEMANTIC_PROFILE_V50_ID = "ragi-codex-semantic-pipeline.v50"
CODEX_SEMANTIC_PROFILE_V51_ID = "ragi-codex-semantic-pipeline.v51"
CODEX_SEMANTIC_PROFILE_V52_ID = "ragi-codex-semantic-pipeline.v52"
CODEX_SEMANTIC_PROFILE_V53_ID = "ragi-codex-semantic-pipeline.v53"
CODEX_SEMANTIC_PROFILE_V54_ID = "ragi-codex-semantic-pipeline.v54"
CODEX_SEMANTIC_PROFILE_V55_ID = "ragi-codex-semantic-pipeline.v55"
CODEX_SEMANTIC_PROFILE_V56_ID = "ragi-codex-semantic-pipeline.v56"
CODEX_SEMANTIC_PROFILE_V57_ID = "ragi-codex-semantic-pipeline.v57"
CODEX_SEMANTIC_PROFILE_V58_ID = "ragi-codex-semantic-pipeline.v58"
CODEX_SEMANTIC_PROFILE_V59_ID = "ragi-codex-semantic-pipeline.v59"
CODEX_SEMANTIC_PROFILE_V60_ID = "ragi-codex-semantic-pipeline.v60"
CODEX_SEMANTIC_PROFILE_V61_ID = "ragi-codex-semantic-pipeline.v61"
CODEX_SEMANTIC_PROFILE_V62_ID = "ragi-codex-semantic-pipeline.v62"
CODEX_SEMANTIC_PROFILE_V63_ID = "ragi-codex-semantic-pipeline.v63"
CODEX_SEMANTIC_PROFILE_V64_ID = "ragi-codex-semantic-pipeline.v64"
CODEX_SEMANTIC_PROFILE_V65_ID = "ragi-codex-semantic-pipeline.v65"
CODEX_SEMANTIC_PROFILE_V66_ID = "ragi-codex-semantic-pipeline.v66"
CODEX_SEMANTIC_PROFILE_V67_ID = "ragi-codex-semantic-pipeline.v67"
CODEX_SEMANTIC_PROFILE_V68_ID = "ragi-codex-semantic-pipeline.v68"
CODEX_SEMANTIC_PROFILE_V69_ID = "ragi-codex-semantic-pipeline.v69"
CODEX_SEMANTIC_PROFILE_V70_ID = "ragi-codex-semantic-pipeline.v70"
CODEX_SEMANTIC_PROFILE_V71_ID = "ragi-codex-semantic-pipeline.v71"
CODEX_SEMANTIC_PROFILE_V72_ID = "ragi-codex-semantic-pipeline.v72"
CODEX_SEMANTIC_PROFILE_V73_ID = "ragi-codex-semantic-pipeline.v73"
CODEX_SEMANTIC_PROFILE_V74_ID = "ragi-codex-semantic-pipeline.v74"
CODEX_SEMANTIC_PROFILE_V75_ID = "ragi-codex-semantic-pipeline.v75"
CODEX_SEMANTIC_PROFILE_V76_ID = "ragi-codex-semantic-pipeline.v76"
CODEX_SEMANTIC_PROFILE_V77_ID = "ragi-codex-semantic-pipeline.v77"
CODEX_SEMANTIC_PROFILE_V78_ID = "ragi-codex-semantic-pipeline.v78"
CODEX_SEMANTIC_PROFILE_V79_ID = "ragi-codex-semantic-pipeline.v79"
CODEX_SEMANTIC_PROFILE_V80_ID = "ragi-codex-semantic-pipeline.v80"
CODEX_SEMANTIC_PROFILE_V81_ID = "ragi-codex-semantic-pipeline.v81"
CODEX_SEMANTIC_PROFILE_V82_ID = "ragi-codex-semantic-pipeline.v82"
CODEX_SEMANTIC_PROFILE_V83_ID = "ragi-codex-semantic-pipeline.v83"
CODEX_SEMANTIC_PROFILE_V84_ID = "ragi-codex-semantic-pipeline.v84"
CODEX_SEMANTIC_PROFILE_V85_ID = "ragi-codex-semantic-pipeline.v85"
CODEX_SEMANTIC_PROFILE_V86_ID = "ragi-codex-semantic-pipeline.v86"
CODEX_SEMANTIC_PROFILE_V87_ID = "ragi-codex-semantic-pipeline.v87"
CODEX_SEMANTIC_PROFILE_V2_ID = "ragi-codex-semantic-pipeline.v2"
OLLAMA_SEMANTIC_PROFILE_V2_ID = "ragi-ollama-semantic-pipeline.v2"
PREDECESSOR_CODEX_SEMANTIC_PROFILE_ID = "ragi-codex-semantic-pipeline.v1"
PREDECESSOR_OLLAMA_SEMANTIC_PROFILE_ID = "ragi-ollama-semantic-pipeline.v1"
QUESTION_PLAN_PROMPT_VERSION = "ragi-answer-contract-prompt.v8"
QUESTION_PLAN_PROMPT_V4_VERSION = "ragi-answer-contract-prompt.v10"
QUESTION_PLAN_PROMPT_V11_VERSION = "ragi-answer-contract-prompt.v11"
QUESTION_PLAN_PROMPT_V12_VERSION = "ragi-answer-contract-prompt.v12"
QUESTION_PLAN_PROMPT_V13_VERSION = "ragi-answer-contract-prompt.v13"
QUESTION_PLAN_PROMPT_V14_VERSION = "ragi-answer-contract-prompt.v14"
QUESTION_PLAN_PROMPT_V15_VERSION = "ragi-answer-contract-prompt.v15"
QUESTION_PLAN_PROMPT_V16_VERSION = "ragi-answer-contract-prompt.v16"
QUESTION_PLAN_PROMPT_V17_VERSION = "ragi-answer-contract-prompt.v17"
QUESTION_PLAN_PROMPT_V18_VERSION = "ragi-answer-contract-prompt.v18"
QUESTION_PLAN_PROMPT_V19_VERSION = "ragi-answer-contract-prompt.v19"
QUESTION_PLAN_PROMPT_V20_VERSION = "ragi-answer-contract-prompt.v20"
QUESTION_PLAN_PROMPT_V21_VERSION = "ragi-answer-contract-prompt.v21"
QUESTION_PLAN_PROMPT_V22_VERSION = "ragi-answer-contract-prompt.v22"
ANSWER_CONTRACT_REVIEW_PROMPT_VERSION = "ragi-answer-contract-review-prompt.v2"
ANSWER_CONTRACT_REVIEW_PROMPT_V3_VERSION = "ragi-answer-contract-review-prompt.v3"
ANSWER_CONTRACT_REVIEW_PROMPT_V4_VERSION = "ragi-answer-contract-review-prompt.v4"
ANSWER_CONTRACT_REVIEW_PROMPT_V5_VERSION = "ragi-answer-contract-review-prompt.v5"
ANSWER_CONTRACT_REVIEW_PROMPT_V6_VERSION = "ragi-answer-contract-review-prompt.v6"
ANSWER_CONTRACT_REVIEW_PROMPT_V7_VERSION = "ragi-answer-contract-review-prompt.v7"
ANSWER_CONTRACT_REVIEW_PROMPT_V8_VERSION = "ragi-answer-contract-review-prompt.v8"
ANSWER_CONTRACT_REVIEW_PROMPT_V9_VERSION = "ragi-answer-contract-review-prompt.v9"
EVIDENCE_ASSESSMENT_PROMPT_VERSION = "ragi-evidence-assessment-prompt.v8"
EVIDENCE_ASSESSMENT_PROMPT_V9_VERSION = "ragi-evidence-assessment-prompt.v9"
EVIDENCE_ASSESSMENT_PROMPT_V10_VERSION = "ragi-evidence-assessment-prompt.v10"
EVIDENCE_ASSESSMENT_PROMPT_V11_VERSION = "ragi-evidence-assessment-prompt.v11"
EVIDENCE_ASSESSMENT_PROMPT_V12_VERSION = "ragi-evidence-assessment-prompt.v12"
EVIDENCE_ASSESSMENT_PROMPT_V13_VERSION = "ragi-evidence-assessment-prompt.v13"
REFERENCE_RESOLUTION_PROMPT_VERSION = "ragi-reference-resolution-prompt.v1"
CONVERSATION_RESOLUTION_PROMPT_VERSION = "ragi-conversation-resolution-prompt.v1"
WIKI_QUERY_RELATIONSHIP_PROMPT_VERSION = "ragi-wiki-query-relationship-prompt.v1"
_V2_QUESTION_PLAN_PROMPT_VERSION = "ragi-answer-contract-prompt.v1"
_V2_ANSWER_CONTRACT_REVIEW_PROMPT_VERSION = "ragi-answer-contract-review-prompt.v1"
_V2_EVIDENCE_ASSESSMENT_PROMPT_VERSION = "ragi-evidence-assessment-prompt.v3"


def _semantic_profile_revision(profile_id: str) -> int:
    """Return the numeric revision for a canonical Codex or Ollama profile ID."""

    for prefix in (
        "ragi-codex-semantic-pipeline.v",
        "ragi-ollama-semantic-pipeline.v",
    ):
        if profile_id.startswith(prefix):
            revision = profile_id.removeprefix(prefix)
            return int(revision) if revision.isdigit() else 0
    return 0


# These tasks are registered by the writer policy, separately from the pinned base profile.
_WRITER_POLICY_TASKS = {
    SemanticTaskKind.fast_answer_draft,
    SemanticTaskKind.selective_finding_proposal,
    SemanticTaskKind.selective_finding_verification,
    SemanticTaskKind.narrow_credit_review,
    SemanticTaskKind.transfer_origin_review,
    SemanticTaskKind.narrow_identity_review,
    SemanticTaskKind.narrow_amendment_verification,
}


class SemanticPipelineProfile(BaseModel):
    """One all-or-nothing provider and task binding for a complete request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    profile_id: str = Field(min_length=1, max_length=300)
    execution_identity: ModelExecutionIdentity
    task_reasoning_effort_override: Literal["low", "medium", "high", "xhigh"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    disclosure_class: SemanticDisclosureClass
    budget: SemanticRuntimeBudget
    workload_limits: SemanticWorkloadLimits = SemanticWorkloadLimits()
    enabled_tasks: tuple[SemanticTaskKind, ...]
    disabled_tasks: tuple[SemanticTaskKind, ...] = ()
    fallback_profile_ids: tuple[str, ...] = ()
    answer_release_policy_version: str | None = Field(
        default=None,
        min_length=1,
        max_length=300,
    )
    compatible_retrieval_profile_ids: tuple[str, ...] = ("ragi-bm25-paragraph-requirement-wave.v1",)
    answer_detail_policy_bundle: AnswerDetailPolicyBundle | None = None
    concurrency_policy: SemanticConcurrencyPolicy | None = None
    ollama_options: OllamaExecutionOptions | None = Field(default=None, exclude_if=lambda value: value is None)
    compatible_options: CompatibleOptions | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _closed_task_inventory(self) -> SemanticPipelineProfile:
        if not self.task_inventory_is_closed:
            raise ValueError(
                "semantic profile must classify every task exactly once as enabled or disabled"
            )
        required_calls = semantic_completed_call_envelope(self.enabled_tasks)
        if self.budget.maximum_completed_calls < required_calls:
            raise ValueError(
                "semantic profile completed-call budget is lower than its enabled "
                f"transition envelope ({required_calls})"
            )
        return self

    @property
    def task_inventory_is_closed(self) -> bool:
        enabled = set(self.enabled_tasks)
        disabled = set(self.disabled_tasks)
        inventory = set(SemanticTaskKind) - _WRITER_POLICY_TASKS
        if _semantic_profile_revision(self.profile_id) < 49:
            inventory.remove(SemanticTaskKind.source_scope_reading)
        if _semantic_profile_revision(self.profile_id) < 44:
            inventory.remove(SemanticTaskKind.reference_resolution)
        if _semantic_profile_revision(self.profile_id) < 50:
            inventory.remove(SemanticTaskKind.conversation_resolution)
        if _semantic_profile_revision(self.profile_id) < 78:
            inventory.remove(SemanticTaskKind.figure_interpretation)
        if _semantic_profile_revision(self.profile_id) < 80:
            inventory.remove(SemanticTaskKind.referenced_figure_shortlist)
        return (
            not (enabled & disabled)
            and enabled | disabled == inventory
            and len(enabled) == len(self.enabled_tasks)
            and len(disabled) == len(self.disabled_tasks)
        )

    @property
    def profile_digest(self) -> str:
        payload = self.model_dump_json(exclude_none=True)
        return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @property
    def exact_in_run_reuse_enabled(self) -> bool:
        return _semantic_profile_revision(self.profile_id) >= 3

    @property
    def qualified_unresolved_answers_enabled(self) -> bool:
        return _semantic_profile_revision(self.profile_id) >= 3

    @property
    def semantic_follow_up_focus_reuse_enabled(self) -> bool:
        return _semantic_profile_revision(self.profile_id) >= 3

    @property
    def diversified_query_lanes_enabled(self) -> bool:
        return _semantic_profile_revision(self.profile_id) >= 4

    @property
    def minimal_final_draft_enabled(self) -> bool:
        return _semantic_profile_revision(self.profile_id) >= 6

    @property
    def conservative_evidence_closure_enabled(self) -> bool:
        return _semantic_profile_revision(self.profile_id) >= 7

    @property
    def independent_claim_requirement_review_enabled(self) -> bool:
        return _semantic_profile_revision(self.profile_id) >= 7

    @property
    def preserve_answer_layout_enabled(self) -> bool:
        return _semantic_profile_revision(self.profile_id) >= 7

    @property
    def compositional_inference_enabled(self) -> bool:
        return _semantic_profile_revision(self.profile_id) >= 8

    @property
    def proportionate_materiality_enabled(self) -> bool:
        return _semantic_profile_revision(self.profile_id) >= 9

    @property
    def predicate_focused_materiality_enabled(self) -> bool:
        return _semantic_profile_revision(self.profile_id) >= 10

    @property
    def preserve_checkpoint_on_rebuild_failure_enabled(self) -> bool:
        return _semantic_profile_revision(self.profile_id) >= 11

    @property
    def recover_qualified_named_gap_before_draft_enabled(self) -> bool:
        return _semantic_profile_revision(self.profile_id) >= 12

    @property
    def premise_complete_evidence_selection_enabled(self) -> bool:
        return _semantic_profile_revision(self.profile_id) >= 13

    @property
    def retain_bounded_candidate_evidence_enabled(self) -> bool:
        return _semantic_profile_revision(self.profile_id) >= 14

    @property
    def split_claim_and_draft_enabled(self) -> bool:
        return _semantic_profile_revision(self.profile_id) >= 15

    @property
    def accumulate_source_closed_claims_enabled(self) -> bool:
        return _semantic_profile_revision(self.profile_id) >= 16

    @property
    def deterministic_claim_closure_recovery_enabled(self) -> bool:
        return self.profile_id == CODEX_SEMANTIC_PROFILE_V54_ID

    @property
    def verbatim_claim_contract_enabled(self) -> bool:
        return self.profile_id == CODEX_SEMANTIC_PROFILE_V55_ID

    @property
    def source_span_claim_contract_enabled(self) -> bool:
        return self.profile_id in {
            CODEX_SEMANTIC_PROFILE_V56_ID,
            CODEX_SEMANTIC_PROFILE_V57_ID,
            CODEX_SEMANTIC_PROFILE_V58_ID,
            CODEX_SEMANTIC_PROFILE_V59_ID,
            CODEX_SEMANTIC_PROFILE_V60_ID,
            CODEX_SEMANTIC_PROFILE_V61_ID,
            CODEX_SEMANTIC_PROFILE_V62_ID,
            CODEX_SEMANTIC_PROFILE_V63_ID,
            CODEX_SEMANTIC_PROFILE_V64_ID,
            CODEX_SEMANTIC_PROFILE_V65_ID,
            CODEX_SEMANTIC_PROFILE_V66_ID,
            CODEX_SEMANTIC_PROFILE_V67_ID,
            CODEX_SEMANTIC_PROFILE_V68_ID,
            CODEX_SEMANTIC_PROFILE_V69_ID,
            CODEX_SEMANTIC_PROFILE_V70_ID,
            CODEX_SEMANTIC_PROFILE_V71_ID,
            CODEX_SEMANTIC_PROFILE_V72_ID,
            CODEX_SEMANTIC_PROFILE_V73_ID,
            CODEX_SEMANTIC_PROFILE_V74_ID,
            CODEX_SEMANTIC_PROFILE_V75_ID,
            CODEX_SEMANTIC_PROFILE_V76_ID,
            CODEX_SEMANTIC_PROFILE_V77_ID,
            CODEX_SEMANTIC_PROFILE_V78_ID,
            CODEX_SEMANTIC_PROFILE_V79_ID,
            CODEX_SEMANTIC_PROFILE_V80_ID,
            CODEX_SEMANTIC_PROFILE_V81_ID,
            CODEX_SEMANTIC_PROFILE_V82_ID,
            CODEX_SEMANTIC_PROFILE_V83_ID,
            CODEX_SEMANTIC_PROFILE_V84_ID,
            CODEX_SEMANTIC_PROFILE_V85_ID,
            CODEX_SEMANTIC_PROFILE_V86_ID,
            CODEX_SEMANTIC_PROFILE_V87_ID,
        }

    @property
    def long_form_expanded_answers_enabled(self) -> bool:
        return self.profile_id in {
            CODEX_SEMANTIC_PROFILE_V57_ID,
            CODEX_SEMANTIC_PROFILE_V61_ID,
            CODEX_SEMANTIC_PROFILE_V62_ID,
            CODEX_SEMANTIC_PROFILE_V63_ID,
            CODEX_SEMANTIC_PROFILE_V64_ID,
            CODEX_SEMANTIC_PROFILE_V65_ID,
            CODEX_SEMANTIC_PROFILE_V66_ID,
            CODEX_SEMANTIC_PROFILE_V67_ID,
            CODEX_SEMANTIC_PROFILE_V68_ID,
            CODEX_SEMANTIC_PROFILE_V69_ID,
            CODEX_SEMANTIC_PROFILE_V70_ID,
            CODEX_SEMANTIC_PROFILE_V71_ID,
            CODEX_SEMANTIC_PROFILE_V72_ID,
            CODEX_SEMANTIC_PROFILE_V73_ID,
            CODEX_SEMANTIC_PROFILE_V74_ID,
            CODEX_SEMANTIC_PROFILE_V75_ID,
            CODEX_SEMANTIC_PROFILE_V76_ID,
            CODEX_SEMANTIC_PROFILE_V77_ID,
            CODEX_SEMANTIC_PROFILE_V78_ID,
            CODEX_SEMANTIC_PROFILE_V79_ID,
            CODEX_SEMANTIC_PROFILE_V80_ID,
            CODEX_SEMANTIC_PROFILE_V81_ID,
            CODEX_SEMANTIC_PROFILE_V82_ID,
            CODEX_SEMANTIC_PROFILE_V83_ID,
            CODEX_SEMANTIC_PROFILE_V84_ID,
            CODEX_SEMANTIC_PROFILE_V85_ID,
            CODEX_SEMANTIC_PROFILE_V86_ID,
            CODEX_SEMANTIC_PROFILE_V87_ID,
        }

    @property
    def proportionate_usefulness_review_enabled(self) -> bool:
        return self.profile_id in {
            CODEX_SEMANTIC_PROFILE_V59_ID,
            CODEX_SEMANTIC_PROFILE_V60_ID,
            CODEX_SEMANTIC_PROFILE_V62_ID,
            CODEX_SEMANTIC_PROFILE_V63_ID,
            CODEX_SEMANTIC_PROFILE_V64_ID,
            CODEX_SEMANTIC_PROFILE_V65_ID,
            CODEX_SEMANTIC_PROFILE_V66_ID,
            CODEX_SEMANTIC_PROFILE_V67_ID,
            CODEX_SEMANTIC_PROFILE_V68_ID,
            CODEX_SEMANTIC_PROFILE_V69_ID,
            CODEX_SEMANTIC_PROFILE_V70_ID,
            CODEX_SEMANTIC_PROFILE_V71_ID,
            CODEX_SEMANTIC_PROFILE_V72_ID,
            CODEX_SEMANTIC_PROFILE_V73_ID,
            CODEX_SEMANTIC_PROFILE_V74_ID,
            CODEX_SEMANTIC_PROFILE_V75_ID,
            CODEX_SEMANTIC_PROFILE_V76_ID,
            CODEX_SEMANTIC_PROFILE_V77_ID,
            CODEX_SEMANTIC_PROFILE_V78_ID,
            CODEX_SEMANTIC_PROFILE_V79_ID,
            CODEX_SEMANTIC_PROFILE_V80_ID,
            CODEX_SEMANTIC_PROFILE_V81_ID,
            CODEX_SEMANTIC_PROFILE_V82_ID,
            CODEX_SEMANTIC_PROFILE_V83_ID,
            CODEX_SEMANTIC_PROFILE_V84_ID,
            CODEX_SEMANTIC_PROFILE_V85_ID,
            CODEX_SEMANTIC_PROFILE_V86_ID,
            CODEX_SEMANTIC_PROFILE_V87_ID,
        }

    @property
    def concise_standard_answer_enabled(self) -> bool:
        """Select the opt-in Standard composition guidance for v65, v67, v69 and v71."""

        return self.profile_id in {
            CODEX_SEMANTIC_PROFILE_V65_ID,
            CODEX_SEMANTIC_PROFILE_V67_ID,
            CODEX_SEMANTIC_PROFILE_V69_ID,
            CODEX_SEMANTIC_PROFILE_V71_ID,
            CODEX_SEMANTIC_PROFILE_V72_ID,
            CODEX_SEMANTIC_PROFILE_V73_ID,
            CODEX_SEMANTIC_PROFILE_V74_ID,
            CODEX_SEMANTIC_PROFILE_V75_ID,
            CODEX_SEMANTIC_PROFILE_V76_ID,
            CODEX_SEMANTIC_PROFILE_V77_ID,
            CODEX_SEMANTIC_PROFILE_V78_ID,
            CODEX_SEMANTIC_PROFILE_V79_ID,
            CODEX_SEMANTIC_PROFILE_V80_ID,
            CODEX_SEMANTIC_PROFILE_V81_ID,
            CODEX_SEMANTIC_PROFILE_V82_ID,
            CODEX_SEMANTIC_PROFILE_V83_ID,
            CODEX_SEMANTIC_PROFILE_V84_ID,
            CODEX_SEMANTIC_PROFILE_V85_ID,
            CODEX_SEMANTIC_PROFILE_V86_ID,
            CODEX_SEMANTIC_PROFILE_V87_ID,
        }

    @property
    def material_conflict_review_enabled(self) -> bool:
        return self.profile_id in {
            CODEX_SEMANTIC_PROFILE_V72_ID,
            CODEX_SEMANTIC_PROFILE_V73_ID,
            CODEX_SEMANTIC_PROFILE_V74_ID,
            CODEX_SEMANTIC_PROFILE_V75_ID,
            CODEX_SEMANTIC_PROFILE_V76_ID,
            CODEX_SEMANTIC_PROFILE_V77_ID,
            CODEX_SEMANTIC_PROFILE_V78_ID,
            CODEX_SEMANTIC_PROFILE_V79_ID,
            CODEX_SEMANTIC_PROFILE_V80_ID,
            CODEX_SEMANTIC_PROFILE_V81_ID,
            CODEX_SEMANTIC_PROFILE_V82_ID,
            CODEX_SEMANTIC_PROFILE_V83_ID,
            CODEX_SEMANTIC_PROFILE_V84_ID,
            CODEX_SEMANTIC_PROFILE_V85_ID,
            CODEX_SEMANTIC_PROFILE_V86_ID,
            CODEX_SEMANTIC_PROFILE_V87_ID,
        }

    @property
    def metric_binding_review_enabled(self) -> bool:
        return self.profile_id in {
            CODEX_SEMANTIC_PROFILE_V75_ID,
            CODEX_SEMANTIC_PROFILE_V76_ID,
            CODEX_SEMANTIC_PROFILE_V77_ID,
            CODEX_SEMANTIC_PROFILE_V78_ID,
            CODEX_SEMANTIC_PROFILE_V79_ID,
            CODEX_SEMANTIC_PROFILE_V80_ID,
            CODEX_SEMANTIC_PROFILE_V81_ID,
            CODEX_SEMANTIC_PROFILE_V82_ID,
            CODEX_SEMANTIC_PROFILE_V83_ID,
            CODEX_SEMANTIC_PROFILE_V84_ID,
            CODEX_SEMANTIC_PROFILE_V85_ID,
            CODEX_SEMANTIC_PROFILE_V86_ID,
            CODEX_SEMANTIC_PROFILE_V87_ID,
        }

    @property
    def paired_subject_measure_review_enabled(self) -> bool:
        return self.profile_id in {
            CODEX_SEMANTIC_PROFILE_V76_ID,
            CODEX_SEMANTIC_PROFILE_V77_ID,
            CODEX_SEMANTIC_PROFILE_V78_ID,
            CODEX_SEMANTIC_PROFILE_V79_ID,
            CODEX_SEMANTIC_PROFILE_V80_ID,
            CODEX_SEMANTIC_PROFILE_V81_ID,
            CODEX_SEMANTIC_PROFILE_V82_ID,
            CODEX_SEMANTIC_PROFILE_V83_ID,
            CODEX_SEMANTIC_PROFILE_V84_ID,
            CODEX_SEMANTIC_PROFILE_V85_ID,
            CODEX_SEMANTIC_PROFILE_V86_ID,
            CODEX_SEMANTIC_PROFILE_V87_ID,
        }

    @property
    def structured_planning_repair_enabled(self) -> bool:
        return self.profile_id in {
            CODEX_SEMANTIC_PROFILE_V60_ID,
            CODEX_SEMANTIC_PROFILE_V61_ID,
            CODEX_SEMANTIC_PROFILE_V62_ID,
            CODEX_SEMANTIC_PROFILE_V63_ID,
            CODEX_SEMANTIC_PROFILE_V64_ID,
            CODEX_SEMANTIC_PROFILE_V65_ID,
            CODEX_SEMANTIC_PROFILE_V66_ID,
            CODEX_SEMANTIC_PROFILE_V67_ID,
            CODEX_SEMANTIC_PROFILE_V68_ID,
            CODEX_SEMANTIC_PROFILE_V69_ID,
            CODEX_SEMANTIC_PROFILE_V70_ID,
            CODEX_SEMANTIC_PROFILE_V71_ID,
            CODEX_SEMANTIC_PROFILE_V72_ID,
            CODEX_SEMANTIC_PROFILE_V73_ID,
            CODEX_SEMANTIC_PROFILE_V74_ID,
            CODEX_SEMANTIC_PROFILE_V75_ID,
            CODEX_SEMANTIC_PROFILE_V76_ID,
            CODEX_SEMANTIC_PROFILE_V77_ID,
            CODEX_SEMANTIC_PROFILE_V78_ID,
            CODEX_SEMANTIC_PROFILE_V79_ID,
            CODEX_SEMANTIC_PROFILE_V80_ID,
            CODEX_SEMANTIC_PROFILE_V81_ID,
            CODEX_SEMANTIC_PROFILE_V82_ID,
            CODEX_SEMANTIC_PROFILE_V83_ID,
            CODEX_SEMANTIC_PROFILE_V84_ID,
            CODEX_SEMANTIC_PROFILE_V85_ID,
            CODEX_SEMANTIC_PROFILE_V86_ID,
            CODEX_SEMANTIC_PROFILE_V87_ID,
        }

    @property
    def maximum_claim_closure_attempts(self) -> int:
        """Allow one additional typed-closure repair in the adaptive profile."""

        return 3 if _semantic_profile_revision(self.profile_id) >= 42 else 2

    @property
    def balance_evidence_continuity_enabled(self) -> bool:
        return _semantic_profile_revision(self.profile_id) >= 17

    @property
    def recover_omitted_claims_same_evidence_enabled(self) -> bool:
        return _semantic_profile_revision(self.profile_id) >= 19

    @property
    def premise_complete_claim_inventory_enabled(self) -> bool:
        return _semantic_profile_revision(self.profile_id) >= 20

    @property
    def preserve_ranked_claim_handoff_enabled(self) -> bool:
        return _semantic_profile_revision(self.profile_id) >= 21

    @property
    def compact_question_plan_schema_enabled(self) -> bool:
        return _semantic_profile_revision(self.profile_id) >= 26

    @property
    def preserve_supported_units_across_revisions_enabled(self) -> bool:
        return _semantic_profile_revision(self.profile_id) >= 26

    @property
    def concise_semantic_review_enabled(self) -> bool:
        return _semantic_profile_revision(self.profile_id) >= 27

    @property
    def concise_contract_review_enabled(self) -> bool:
        return _semantic_profile_revision(self.profile_id) >= 28

    @property
    def medium_reasoning_claim_extraction_enabled(self) -> bool:
        return _semantic_profile_revision(self.profile_id) >= 29

    @property
    def maximum_claim_expansion_rounds(self) -> int:
        return 2 if _semantic_profile_revision(self.profile_id) >= 30 else 1

    @property
    def targeted_claim_expansion_enabled(self) -> bool:
        return _semantic_profile_revision(self.profile_id) >= 31

    @property
    def named_comparison_retrieval_obligations_enabled(self) -> bool:
        return _semantic_profile_revision(self.profile_id) >= 32

    @property
    def typed_retrieval_obligations_enabled(self) -> bool:
        return _semantic_profile_revision(self.profile_id) >= 33

    @property
    def immediate_typed_evidence_closure_enabled(self) -> bool:
        """Return whether schema-valid typed findings close without another model call."""

        return _semantic_profile_revision(self.profile_id) >= 36

    @property
    def typed_obligation_plan_identity_enabled(self) -> bool:
        return _semantic_profile_revision(self.profile_id) >= 37

    @property
    def single_pass_question_contract_enabled(self) -> bool:
        return _semantic_profile_revision(self.profile_id) >= 38

    @property
    def low_reasoning_bounded_tasks_enabled(self) -> bool:
        """Use low effort for strict-schema tasks while retaining medium claim work."""

        return self.profile_id == CODEX_SEMANTIC_PROFILE_V40_ID

    @property
    def source_disciplined_first_draft_enabled(self) -> bool:
        """Run a sentence-level source-closure preflight before returning a draft."""

        return self.profile_id == CODEX_SEMANTIC_PROFILE_V41_ID

    @property
    def adaptive_context_enabled(self) -> bool:
        return self.answer_detail_policy_bundle is not None

    @property
    def typed_derived_explanations_enabled(self) -> bool:
        return self.answer_detail_policy_bundle is not None

    @property
    def claim_bound_draft_evidence_enabled(self) -> bool:
        """Restrict drafting to source passages named by source-closed claims."""

        return self.profile_id == CODEX_SEMANTIC_PROFILE_V51_ID

    @property
    def complete_post_draft_recovery_reserve_enabled(self) -> bool:
        """Require the complete optional rebuild envelope before recovery starts."""

        return self.profile_id == CODEX_SEMANTIC_PROFILE_V52_ID

    @property
    def semantic_call_timeout_seconds(self) -> float:
        if self.profile_id in {
            CODEX_SEMANTIC_PROFILE_V46_ID,
            CODEX_SEMANTIC_PROFILE_V47_ID,
            CODEX_SEMANTIC_PROFILE_V48_ID,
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
            CODEX_SEMANTIC_PROFILE_V64_ID,
            CODEX_SEMANTIC_PROFILE_V65_ID,
            CODEX_SEMANTIC_PROFILE_V66_ID,
            CODEX_SEMANTIC_PROFILE_V67_ID,
            CODEX_SEMANTIC_PROFILE_V68_ID,
            CODEX_SEMANTIC_PROFILE_V69_ID,
            CODEX_SEMANTIC_PROFILE_V70_ID,
            CODEX_SEMANTIC_PROFILE_V71_ID,
            CODEX_SEMANTIC_PROFILE_V72_ID,
            CODEX_SEMANTIC_PROFILE_V73_ID,
            CODEX_SEMANTIC_PROFILE_V74_ID,
            CODEX_SEMANTIC_PROFILE_V75_ID,
            CODEX_SEMANTIC_PROFILE_V76_ID,
            CODEX_SEMANTIC_PROFILE_V77_ID,
            CODEX_SEMANTIC_PROFILE_V78_ID,
            CODEX_SEMANTIC_PROFILE_V79_ID,
            CODEX_SEMANTIC_PROFILE_V80_ID,
            CODEX_SEMANTIC_PROFILE_V81_ID,
            CODEX_SEMANTIC_PROFILE_V82_ID,
            CODEX_SEMANTIC_PROFILE_V83_ID,
            CODEX_SEMANTIC_PROFILE_V84_ID,
            CODEX_SEMANTIC_PROFILE_V85_ID,
            CODEX_SEMANTIC_PROFILE_V86_ID,
            CODEX_SEMANTIC_PROFILE_V87_ID,
        }:
            return 300.0
        return 180.0 if _semantic_profile_revision(self.profile_id) >= 8 else 300.0

    @property
    def preserve_supported_checkpoint_on_scope_gap(self) -> bool:
        return self.answer_release_policy_version in {
            "ragi-answer-release-policy.v2",
            "ragi-answer-release-policy.v3",
            "ragi-answer-release-policy.v4",
            "ragi-answer-release-policy.v5",
            "ragi-answer-release-policy.v6",
            "ragi-answer-release-policy.v7",
            "ragi-answer-release-policy.v8",
            "ragi-answer-release-policy.v9",
            "ragi-answer-release-policy.v10",
            "ragi-answer-release-policy.v11",
            "ragi-answer-release-policy.v12",
            "ragi-answer-release-policy.v13",
            "ragi-answer-release-policy.v14",
            "ragi-answer-release-policy.v15",
            "ragi-answer-release-policy.v16",
            "ragi-answer-release-policy.v17",
            "ragi-answer-release-policy.v18",
        }


class SemanticPipelineProfileWithAnswerDraftExecutionIdentity(SemanticPipelineProfile):
    """Profile variant that pins a separate model identity for final drafting."""

    answer_draft_execution_identity: ModelExecutionIdentity

    @model_validator(mode="after")
    def _answer_draft_identity_is_compatible(
        self,
    ) -> SemanticPipelineProfileWithAnswerDraftExecutionIdentity:
        primary = self.execution_identity
        alternate = self.answer_draft_execution_identity
        shared_fields = {"requested_model_id", "reasoning_effort"}
        if (
            primary.provider != SemanticProviderKind.codex_cli
            or alternate.provider != SemanticProviderKind.codex_cli
            or primary.model_dump(exclude=shared_fields)
            != alternate.model_dump(exclude=shared_fields)
        ):
            raise ValueError(
                "answer-draft execution must use the same Codex provider and client"
            )
        if (
            primary.requested_model_id == alternate.requested_model_id
            or primary.reasoning_effort == alternate.reasoning_effort
        ):
            raise ValueError(
                "answer-draft execution must change both model and reasoning effort"
            )
        return self


WriterInputPolicy = Literal[
    "approved-claims.v1", "approved-claims.v2", "approved-claims.v3", "approved-claims.v4",
    "approved-claims.v5", "approved-claims.v5-linked", "approved-claims.v6", "approved-claims.v7",
    "approved-claims.v5-conditional", "approved-claims.v5-findings", "approved-claims.v5-selective", "approved-claims.v5-joined",
    "native-fast-answer.v1",
]

CALCULATION_POLICIES = frozenset({"approved-claims.v6", "approved-claims.v7"})
EVERYDAY_POLICIES = frozenset({"approved-claims.v5", "approved-claims.v5-linked"})
EXPLICIT_UNCERTAINTY_POLICIES = CALCULATION_POLICIES | EVERYDAY_POLICIES | {
    "approved-claims.v5-conditional", "approved-claims.v5-findings", "approved-claims.v5-selective", "approved-claims.v5-joined",
    "native-fast-answer.v1",
}
CONDITIONAL_PROCEDURE_POLICIES = EXPLICIT_UNCERTAINTY_POLICIES | {"approved-claims.v4"}
BOUNDED_HANDOFF_POLICIES = CONDITIONAL_PROCEDURE_POLICIES | {"approved-claims.v3"}
DISTRIBUTED_SYNTHESIS_POLICIES = BOUNDED_HANDOFF_POLICIES | {"approved-claims.v2"}


@dataclass(frozen=True)
class SemanticPipelineSession:
    profile: SemanticPipelineProfile
    runtime: SemanticRuntime
    writer_input_policy: WriterInputPolicy | None = None


_ANSWER_ACTIVE_TASKS = (
    SemanticTaskKind.question_plan,
    SemanticTaskKind.answer_contract_review,
    SemanticTaskKind.evidence_assessment,
    SemanticTaskKind.follow_up,
    SemanticTaskKind.claim_extraction,
    SemanticTaskKind.answer_draft,
    SemanticTaskKind.factual_review,
    SemanticTaskKind.usefulness_review,
)
_STRUCTURALLY_DISABLED_TASKS = (
    SemanticTaskKind.evidence_pack_cleanup,
    SemanticTaskKind.reuse_equivalence,
)


def semantic_completed_call_envelope(
    enabled_tasks: tuple[SemanticTaskKind, ...],
) -> int:
    """Return the statically admitted maximum for the enabled answer workflow."""

    enabled = set(enabled_tasks)
    base = 27 if SemanticTaskKind.answer_contract_review in enabled else 14
    return (
        base
        + int(SemanticTaskKind.reference_resolution in enabled)
        + int(SemanticTaskKind.conversation_resolution in enabled)
        + int(SemanticTaskKind.reuse_equivalence in enabled)
        + int(SemanticTaskKind.figure_interpretation in enabled)
        + int(SemanticTaskKind.referenced_figure_shortlist in enabled)
    )


CODEX_SEMANTIC_PROFILE_V2 = SemanticPipelineProfile(
    profile_id=CODEX_SEMANTIC_PROFILE_V2_ID,
    execution_identity=ModelExecutionIdentity(
        provider=SemanticProviderKind.codex_cli,
        requested_model_id="gpt-5.6-sol",
        locality=SemanticLocality.service_backed,
        client_name="codex",
        client_revision="0.147.0-alpha.6.5",
        client_digest=("sha256:e4432c0c085e4a2e5b9cf982e4dd2ebdb44ed33c422827b6e6c64353778e773b"),
        reasoning_effort="high",
        service_tier="priority",
    ),
    disclosure_class=SemanticDisclosureClass.service_source_text,
    budget=SemanticRuntimeBudget(
        maximum_attempts=40,
        maximum_completed_calls=27,
        maximum_failed_attempts=8,
        maximum_wall_seconds=600,
        maximum_input_tokens=600_000,
        maximum_output_tokens=64_000,
    ),
    enabled_tasks=_ANSWER_ACTIVE_TASKS,
    disabled_tasks=_STRUCTURALLY_DISABLED_TASKS,
)

OLLAMA_SEMANTIC_PROFILE_V2 = SemanticPipelineProfile(
    profile_id=OLLAMA_SEMANTIC_PROFILE_V2_ID,
    execution_identity=ModelExecutionIdentity(
        provider=SemanticProviderKind.ollama,
        requested_model_id="qwen3.5:9b",
        locality=SemanticLocality.loopback_local,
        client_name="super-rag-ollama-http",
        client_revision="semantic-ollama.v1",
        client_digest="sha256:" + hashlib.sha256(b"super-rag-ollama-http.v1").hexdigest(),
        local_model_digest=(
            "sha256:6488c96fa5faab64bb65cbd30d4289e20e6130ef535a93ef9a49f42eda893ea7"
        ),
        endpoint="http://127.0.0.1:11434",
    ),
    disclosure_class=SemanticDisclosureClass.local_source_text,
    budget=SemanticRuntimeBudget(
        maximum_attempts=40,
        maximum_completed_calls=27,
        maximum_failed_attempts=8,
        maximum_wall_seconds=600,
        maximum_input_tokens=600_000,
        maximum_output_tokens=64_000,
    ),
    enabled_tasks=_ANSWER_ACTIVE_TASKS,
    disabled_tasks=_STRUCTURALLY_DISABLED_TASKS,
)

CODEX_SEMANTIC_PROFILE = CODEX_SEMANTIC_PROFILE_V2.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_ID,
        "execution_identity": CODEX_SEMANTIC_PROFILE_V2.execution_identity.model_copy(
            update={"reasoning_effort": "medium"}
        ),
    }
)

OLLAMA_SEMANTIC_PROFILE = OLLAMA_SEMANTIC_PROFILE_V2.model_copy(
    update={
        "profile_id": OLLAMA_SEMANTIC_PROFILE_ID,
    }
)

CODEX_SEMANTIC_PROFILE_V4 = CODEX_SEMANTIC_PROFILE.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V4_ID,
        "answer_release_policy_version": "ragi-answer-release-policy.v2",
    }
)

CODEX_SEMANTIC_PROFILE_V5 = CODEX_SEMANTIC_PROFILE_V4.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V5_ID,
        "compatible_retrieval_profile_ids": (
            *CODEX_SEMANTIC_PROFILE_V4.compatible_retrieval_profile_ids,
            "ragi-bm25-paragraph-structural-recovery.v2",
        ),
    }
)

CODEX_SEMANTIC_PROFILE_V6 = CODEX_SEMANTIC_PROFILE_V5.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V6_ID,
        "answer_release_policy_version": "ragi-answer-release-policy.v3",
    }
)

CODEX_SEMANTIC_PROFILE_V7 = CODEX_SEMANTIC_PROFILE_V6.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V7_ID,
        "answer_release_policy_version": "ragi-answer-release-policy.v4",
    }
)

CODEX_SEMANTIC_PROFILE_V8 = CODEX_SEMANTIC_PROFILE_V7.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V8_ID,
        "answer_release_policy_version": "ragi-answer-release-policy.v5",
    }
)

CODEX_SEMANTIC_PROFILE_V9 = CODEX_SEMANTIC_PROFILE_V8.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V9_ID,
        "answer_release_policy_version": "ragi-answer-release-policy.v6",
    }
)

CODEX_SEMANTIC_PROFILE_V10 = CODEX_SEMANTIC_PROFILE_V9.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V10_ID,
        "answer_release_policy_version": "ragi-answer-release-policy.v7",
    }
)

CODEX_SEMANTIC_PROFILE_V11 = CODEX_SEMANTIC_PROFILE_V10.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V11_ID,
        "answer_release_policy_version": "ragi-answer-release-policy.v8",
    }
)

CODEX_SEMANTIC_PROFILE_V12 = CODEX_SEMANTIC_PROFILE_V11.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V12_ID,
        "answer_release_policy_version": "ragi-answer-release-policy.v9",
    }
)

CODEX_SEMANTIC_PROFILE_V13 = CODEX_SEMANTIC_PROFILE_V12.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V13_ID,
        "answer_release_policy_version": "ragi-answer-release-policy.v10",
    }
)

CODEX_SEMANTIC_PROFILE_V14 = CODEX_SEMANTIC_PROFILE_V13.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V14_ID,
        "answer_release_policy_version": "ragi-answer-release-policy.v11",
    }
)

CODEX_SEMANTIC_PROFILE_V15 = CODEX_SEMANTIC_PROFILE_V14.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V15_ID,
        "answer_release_policy_version": "ragi-answer-release-policy.v12",
    }
)

CODEX_SEMANTIC_PROFILE_V16 = CODEX_SEMANTIC_PROFILE_V15.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V16_ID,
        "answer_release_policy_version": "ragi-answer-release-policy.v13",
    }
)

CODEX_SEMANTIC_PROFILE_V17 = CODEX_SEMANTIC_PROFILE_V16.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V17_ID,
        "answer_release_policy_version": "ragi-answer-release-policy.v14",
    }
)

CODEX_SEMANTIC_PROFILE_V18 = CODEX_SEMANTIC_PROFILE_V17.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V18_ID,
        "answer_release_policy_version": "ragi-answer-release-policy.v15",
    }
)

CODEX_SEMANTIC_PROFILE_V19 = CODEX_SEMANTIC_PROFILE_V18.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V19_ID,
        "answer_release_policy_version": "ragi-answer-release-policy.v16",
    }
)

CODEX_SEMANTIC_PROFILE_V20 = CODEX_SEMANTIC_PROFILE_V19.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V20_ID,
        "answer_release_policy_version": "ragi-answer-release-policy.v17",
    }
)

CODEX_SEMANTIC_PROFILE_V21 = CODEX_SEMANTIC_PROFILE_V20.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V21_ID,
        "answer_release_policy_version": "ragi-answer-release-policy.v18",
    }
)

CODEX_SEMANTIC_PROFILE_V22 = CODEX_SEMANTIC_PROFILE_V21.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V22_ID,
        "answer_release_policy_version": "ragi-answer-release-policy.v19",
    }
)

CODEX_SEMANTIC_PROFILE_V23 = CODEX_SEMANTIC_PROFILE_V22.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V23_ID,
    }
)

CODEX_SEMANTIC_PROFILE_V24 = CODEX_SEMANTIC_PROFILE_V23.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V24_ID,
        "workload_limits": CODEX_SEMANTIC_PROFILE_V23.workload_limits.model_copy(
            update={"maximum_answer_compositions": 2}
        ),
    }
)

CODEX_SEMANTIC_PROFILE_V25 = CODEX_SEMANTIC_PROFILE_V23.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V25_ID,
    }
)

CODEX_SEMANTIC_PROFILE_V26 = CODEX_SEMANTIC_PROFILE_V25.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V26_ID,
    }
)

CODEX_SEMANTIC_PROFILE_V27 = CODEX_SEMANTIC_PROFILE_V26.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V27_ID,
        "workload_limits": CODEX_SEMANTIC_PROFILE_V26.workload_limits.model_copy(
            update={"maximum_claims": 16}
        ),
    }
)

CODEX_SEMANTIC_PROFILE_V28 = CODEX_SEMANTIC_PROFILE_V27.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V28_ID,
    }
)

CODEX_SEMANTIC_PROFILE_V29 = CODEX_SEMANTIC_PROFILE_V28.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V29_ID,
    }
)

CODEX_SEMANTIC_PROFILE_V30 = CODEX_SEMANTIC_PROFILE_V29.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V30_ID,
    }
)

CODEX_SEMANTIC_PROFILE_V31 = CODEX_SEMANTIC_PROFILE_V30.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V31_ID,
    }
)

CODEX_SEMANTIC_PROFILE_V32 = CODEX_SEMANTIC_PROFILE_V31.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V32_ID,
        "workload_limits": CODEX_SEMANTIC_PROFILE_V31.workload_limits.model_copy(
            update={"maximum_claims": 12}
        ),
    }
)

CODEX_SEMANTIC_PROFILE_V33 = CODEX_SEMANTIC_PROFILE_V32.model_copy(
    update={"profile_id": CODEX_SEMANTIC_PROFILE_V33_ID}
)

# Typed retrieval requirements and the limit on the number of claims are separate settings.
CODEX_SEMANTIC_PROFILE_V34 = CODEX_SEMANTIC_PROFILE_V31.model_copy(
    update={"profile_id": CODEX_SEMANTIC_PROFILE_V34_ID}
)

CODEX_SEMANTIC_PROFILE_V35 = CODEX_SEMANTIC_PROFILE_V34.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V35_ID,
        "workload_limits": CODEX_SEMANTIC_PROFILE_V34.workload_limits.model_copy(
            update={"maximum_claims": 12}
        ),
    }
)

# This profile applies the conservative evidence closure rule to the sixteen-claim limit.
CODEX_SEMANTIC_PROFILE_V36 = CODEX_SEMANTIC_PROFILE_V34.model_copy(
    update={"profile_id": CODEX_SEMANTIC_PROFILE_V36_ID}
)

CODEX_SEMANTIC_PROFILE_V37 = CODEX_SEMANTIC_PROFILE_V36.model_copy(
    update={"profile_id": CODEX_SEMANTIC_PROFILE_V37_ID}
)

CODEX_SEMANTIC_PROFILE_V38 = CODEX_SEMANTIC_PROFILE_V37.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V38_ID,
        "enabled_tasks": tuple(
            task
            for task in CODEX_SEMANTIC_PROFILE_V37.enabled_tasks
            if task != SemanticTaskKind.answer_contract_review
        ),
        "disabled_tasks": (
            SemanticTaskKind.answer_contract_review,
            *_STRUCTURALLY_DISABLED_TASKS,
        ),
    }
)

CODEX_SEMANTIC_PROFILE_V39 = CODEX_SEMANTIC_PROFILE_V38.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V39_ID,
        "workload_limits": CODEX_SEMANTIC_PROFILE_V38.workload_limits.model_copy(
            update={"maximum_answer_compositions": 2}
        ),
    }
)

# Use three composition attempts for the low-effort profile.
CODEX_SEMANTIC_PROFILE_V40 = CODEX_SEMANTIC_PROFILE_V38.model_copy(
    update={"profile_id": CODEX_SEMANTIC_PROFILE_V40_ID}
)

# Apply the first-draft instructions with the reasoning effort specified by V38.
CODEX_SEMANTIC_PROFILE_V41 = CODEX_SEMANTIC_PROFILE_V38.model_copy(
    update={"profile_id": CODEX_SEMANTIC_PROFILE_V41_ID}
)

# Resolve answer detail and adaptive context together.
CODEX_SEMANTIC_PROFILE_V42 = CODEX_SEMANTIC_PROFILE_V38.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V42_ID,
        "answer_detail_policy_bundle": ADAPTIVE_ANSWER_DETAIL_POLICY_V1,
        "budget": CODEX_SEMANTIC_PROFILE_V38.budget.model_copy(
            update={
                "maximum_attempts": 52,
                "maximum_completed_calls": 39,
                "maximum_wall_seconds": 900,
                "maximum_input_tokens": 1_200_000,
                "maximum_output_tokens": 96_000,
            }
        ),
        "workload_limits": CODEX_SEMANTIC_PROFILE_V38.workload_limits.model_copy(
            update={
                "maximum_evidence_items": 64,
                "maximum_evidence_items_per_requirement": 16,
                "maximum_claims": 64,
                "maximum_evidence_pack_chars": 180_000,
            }
        ),
        "compatible_retrieval_profile_ids": (
            *CODEX_SEMANTIC_PROFILE_V38.compatible_retrieval_profile_ids,
            "ragi-bm25-paragraph-adaptive-context.v1",
        ),
    }
)

# Bound concurrent work within the authorised source scope.
CODEX_SEMANTIC_PROFILE_V43 = CODEX_SEMANTIC_PROFILE_V42.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V43_ID,
        "concurrency_policy": PARALLEL_SCOPE_CONCURRENCY_POLICY,
    }
)

# Resolve internal references using serial execution.
CODEX_SEMANTIC_PROFILE_V44 = CODEX_SEMANTIC_PROFILE_V42.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V44_ID,
        "enabled_tasks": (
            *CODEX_SEMANTIC_PROFILE_V42.enabled_tasks,
            SemanticTaskKind.reference_resolution,
        ),
        "disabled_tasks": tuple(
            task
            for task in CODEX_SEMANTIC_PROFILE_V42.disabled_tasks
            if task != SemanticTaskKind.reference_resolution
        ),
        "budget": CODEX_SEMANTIC_PROFILE_V42.budget.model_copy(
            update={
                "maximum_completed_calls": (
                    CODEX_SEMANTIC_PROFILE_V42.budget.maximum_completed_calls + 1
                )
            }
        ),
        "compatible_retrieval_profile_ids": (
            *CODEX_SEMANTIC_PROFILE_V42.compatible_retrieval_profile_ids,
            "ragi-learned-dense-paragraph-diagnostic.v1",
            "ragi-learned-hybrid-protected-rrf.v1",
        ),
    }
)

CODEX_SEMANTIC_PROFILE_V45 = CODEX_SEMANTIC_PROFILE_V44.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V45_ID,
        "compatible_retrieval_profile_ids": (
            *CODEX_SEMANTIC_PROFILE_V44.compatible_retrieval_profile_ids,
            "ragi-learned-hybrid-qwen3-reranker-4b.v1",
        ),
    }
)

CODEX_SEMANTIC_PROFILE_V46 = CODEX_SEMANTIC_PROFILE_V45.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V46_ID,
        "compatible_retrieval_profile_ids": (
            *CODEX_SEMANTIC_PROFILE_V45.compatible_retrieval_profile_ids,
            "ragi-learned-hybrid-qwen3-4b-protected-rrf.v1",
            "ragi-learned-hybrid-qwen3-4b-reranker-4b.v1",
        ),
    }
)

CODEX_SEMANTIC_PROFILE_V47 = CODEX_SEMANTIC_PROFILE_V46.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V47_ID,
        "compatible_retrieval_profile_ids": (
            *CODEX_SEMANTIC_PROFILE_V46.compatible_retrieval_profile_ids,
            "ragi-local-retrieval-study-bm25.v1",
            "ragi-local-retrieval-study-dense.v1",
        ),
    }
)

# All service-backed tasks in this profile use Luna at extra-high effort.
CODEX_SEMANTIC_PROFILE_V48 = CODEX_SEMANTIC_PROFILE_V47.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V48_ID,
        "execution_identity": CODEX_SEMANTIC_PROFILE_V47.execution_identity.model_copy(
            update={
                "requested_model_id": "gpt-5.6-luna",
                "reasoning_effort": "xhigh",
            }
        ),
    }
)

# Allow one call to resolve a reference to the conversation. Include that call in the budget.
CODEX_SEMANTIC_PROFILE_V50 = CODEX_SEMANTIC_PROFILE_V46.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V50_ID,
        "enabled_tasks": (
            *CODEX_SEMANTIC_PROFILE_V46.enabled_tasks,
            SemanticTaskKind.conversation_resolution,
            SemanticTaskKind.reuse_equivalence,
        ),
        "disabled_tasks": (
            *(
                task
                for task in CODEX_SEMANTIC_PROFILE_V46.disabled_tasks
                if task != SemanticTaskKind.reuse_equivalence
            ),
            SemanticTaskKind.source_scope_reading,
        ),
        "budget": CODEX_SEMANTIC_PROFILE_V46.budget.model_copy(
            update={
                "maximum_completed_calls": (
                    CODEX_SEMANTIC_PROFILE_V46.budget.maximum_completed_calls + 2
                ),
                # A four-document scope wave reserves up to twelve bounded evidence
                # assessments. Live latency around 64 seconds per assessment left the
                # inherited 900-second envelope on a sub-second admission cliff.
                "maximum_wall_seconds": 1_200,
            }
        ),
    }
)

# Extraction and review receive all admitted evidence. The writer receives only the
# passages named in approved claims.
CODEX_SEMANTIC_PROFILE_V51 = CODEX_SEMANTIC_PROFILE_V50.model_copy(
    update={"profile_id": CODEX_SEMANTIC_PROFILE_V51_ID}
)

# After factual approval, start optional work only if the remaining budget covers
# the entire search and reconstruction.
CODEX_SEMANTIC_PROFILE_V52 = CODEX_SEMANTIC_PROFILE_V50.model_copy(
    update={"profile_id": CODEX_SEMANTIC_PROFILE_V52_ID}
)

CODEX_SEMANTIC_PROFILE_V53 = CODEX_SEMANTIC_PROFILE_V50.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V53_ID,
        "execution_identity": CODEX_SEMANTIC_PROFILE_V50.execution_identity.model_copy(
            update={"requested_model_id": "gpt-5.6-luna"}
        ),
    }
)

# A quote can be recovered only from a verbatim match in the bound source. Keeping a
# subset of the claims must preserve every required link between questions and sources.
CODEX_SEMANTIC_PROFILE_V54 = CODEX_SEMANTIC_PROFILE_V50.model_copy(
    update={"profile_id": CODEX_SEMANTIC_PROFILE_V54_ID}
)

# One verbatim string supplies both the claim and its quotation.
CODEX_SEMANTIC_PROFILE_V55 = CODEX_SEMANTIC_PROFILE_V50.model_copy(
    update={"profile_id": CODEX_SEMANTIC_PROFILE_V55_ID}
)

# The model selects a span identifier. Local code resolves the authenticated text.
CODEX_SEMANTIC_PROFILE_V56 = CODEX_SEMANTIC_PROFILE_V50.model_copy(
    update={"profile_id": CODEX_SEMANTIC_PROFILE_V56_ID}
)

# Use long-form planning, writing and review for expanded answers.
CODEX_SEMANTIC_PROFILE_V57 = CODEX_SEMANTIC_PROFILE_V56.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V57_ID,
        "answer_detail_policy_bundle": LONG_FORM_ANSWER_DETAIL_POLICY_V2,
    }
)

# Independent review can narrow the required scope before retrieval. The answer
# still needs factual, citation and usefulness checks.
CODEX_SEMANTIC_PROFILE_V58 = CODEX_SEMANTIC_PROFILE_V56.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V58_ID,
        "enabled_tasks": (
            *CODEX_SEMANTIC_PROFILE_V56.enabled_tasks,
            SemanticTaskKind.answer_contract_review,
        ),
        "disabled_tasks": tuple(
            task
            for task in CODEX_SEMANTIC_PROFILE_V56.disabled_tasks
            if task != SemanticTaskKind.answer_contract_review
        ),
    }
)

# A methodological qualification can answer part of a question. Explicit requests
# for numbers, comparisons and named subjects still require coverage.
CODEX_SEMANTIC_PROFILE_V59 = CODEX_SEMANTIC_PROFILE_V58.model_copy(
    update={"profile_id": CODEX_SEMANTIC_PROFILE_V59_ID}
)

# Restrict question-plan corrections to the affected fields.
CODEX_SEMANTIC_PROFILE_V60 = CODEX_SEMANTIC_PROFILE_V59.model_copy(
    update={"profile_id": CODEX_SEMANTIC_PROFILE_V60_ID}
)

# Apply field-specific corrections to expanded answers.
CODEX_SEMANTIC_PROFILE_V61 = CODEX_SEMANTIC_PROFILE_V57.model_copy(
    update={"profile_id": CODEX_SEMANTIC_PROFILE_V61_ID}
)

# Apply the independent review and field-specific corrections at both detail levels.
CODEX_SEMANTIC_PROFILE_V62 = CODEX_SEMANTIC_PROFILE_V59.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V62_ID,
        "answer_detail_policy_bundle": LONG_FORM_ANSWER_DETAIL_POLICY_V2,
    }
)

# Allow ranked fusion for this profile.
CODEX_SEMANTIC_PROFILE_V63 = CODEX_SEMANTIC_PROFILE_V62.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V63_ID,
        "compatible_retrieval_profile_ids": (
            *CODEX_SEMANTIC_PROFILE_V62.compatible_retrieval_profile_ids,
            "ragi-learned-hybrid-qwen3-4b-protected-ranked-rrf.v1",
        ),
    }
)


# Require the authenticated reranker files for this configuration.
CODEX_SEMANTIC_PROFILE_V64 = CODEX_SEMANTIC_PROFILE_V62.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V64_ID,
        "compatible_retrieval_profile_ids": (
            *CODEX_SEMANTIC_PROFILE_V62.compatible_retrieval_profile_ids,
            "ragi-learned-hybrid-qwen3-4b-reranker-clean.v1",
        ),
    }
)

# Use concise drafting instructions when the effective detail is Standard.
CODEX_SEMANTIC_PROFILE_V65 = CODEX_SEMANTIC_PROFILE_V64.model_copy(
    update={"profile_id": CODEX_SEMANTIC_PROFILE_V65_ID}
)

# The paired profiles use the same Codex client with different Standard drafting instructions.
_CODEX_SEMANTIC_PROFILE_V66_V67_EXECUTION_IDENTITY = (
    CODEX_SEMANTIC_PROFILE_V64.execution_identity.model_copy(
        update={
            "requested_model_id": "gpt-5.6-sol",
            "client_revision": "0.155.0-alpha.16",
            "client_digest": (
                "sha256:2f76d9cb0acab786dbb1cbf1020e8001d0e6d4de7b3c87a5d5769a4d03480f13"
            ),
        }
    )
)
CODEX_SEMANTIC_PROFILE_V66 = CODEX_SEMANTIC_PROFILE_V64.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V66_ID,
        "execution_identity": _CODEX_SEMANTIC_PROFILE_V66_V67_EXECUTION_IDENTITY,
    }
)
CODEX_SEMANTIC_PROFILE_V67 = CODEX_SEMANTIC_PROFILE_V65.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V67_ID,
        "execution_identity": _CODEX_SEMANTIC_PROFILE_V66_V67_EXECUTION_IDENTITY,
    }
)

_CODEX_SEMANTIC_PROFILE_V68_V69_EXECUTION_IDENTITY = (
    CODEX_SEMANTIC_PROFILE_V66.execution_identity.model_copy(
        update={
            "client_revision": "0.155.0-alpha.16.4",
            "client_digest": (
                "sha256:93169e745735930598e867ad837abf3fdc50774a3ad7e7aa89c0d0c51b0189a5"
            ),
        }
    )
)
CODEX_SEMANTIC_PROFILE_V68 = CODEX_SEMANTIC_PROFILE_V66.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V68_ID,
        "execution_identity": _CODEX_SEMANTIC_PROFILE_V68_V69_EXECUTION_IDENTITY,
    }
)
CODEX_SEMANTIC_PROFILE_V69 = CODEX_SEMANTIC_PROFILE_V67.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V69_ID,
        "execution_identity": _CODEX_SEMANTIC_PROFILE_V68_V69_EXECUTION_IDENTITY,
    }
)

_CODEX_SEMANTIC_PROFILE_V70_V71_EXECUTION_IDENTITY = (
    CODEX_SEMANTIC_PROFILE_V68.execution_identity.model_copy(
        update={"requested_model_id": "gpt-6-luna", "reasoning_effort": "xhigh"}
    )
)
CODEX_SEMANTIC_PROFILE_V70 = CODEX_SEMANTIC_PROFILE_V68.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V70_ID,
        "execution_identity": _CODEX_SEMANTIC_PROFILE_V70_V71_EXECUTION_IDENTITY,
    }
)
CODEX_SEMANTIC_PROFILE_V71 = CODEX_SEMANTIC_PROFILE_V69.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V71_ID,
        "execution_identity": _CODEX_SEMANTIC_PROFILE_V70_V71_EXECUTION_IDENTITY,
    }
)
CODEX_SEMANTIC_PROFILE_V72 = CODEX_SEMANTIC_PROFILE_V71.model_copy(
    update={"profile_id": CODEX_SEMANTIC_PROFILE_V72_ID}
)
CODEX_SEMANTIC_PROFILE_V73 = CODEX_SEMANTIC_PROFILE_V72.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V73_ID,
        "compatible_retrieval_profile_ids": (
            *CODEX_SEMANTIC_PROFILE_V72.compatible_retrieval_profile_ids,
            "ragi-learned-hybrid-qwen3-4b-reranker-clean-original-dense-floor.v1",
        ),
    }
)
_CODEX_SEMANTIC_PROFILE_V74_EXECUTION_IDENTITY = (
    CODEX_SEMANTIC_PROFILE_V73.execution_identity.model_copy(
        update={
            "client_revision": "0.158.0-alpha.2.1",
            "client_digest": (
                "sha256:3e11ccc743e8198a5ef84fb57c89941d845b0ea0302485ed1fbac2f0821aca5a"
            ),
        }
    )
)
CODEX_SEMANTIC_PROFILE_V74 = CODEX_SEMANTIC_PROFILE_V73.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V74_ID,
        "execution_identity": _CODEX_SEMANTIC_PROFILE_V74_EXECUTION_IDENTITY,
    }
)
CODEX_SEMANTIC_PROFILE_V75 = CODEX_SEMANTIC_PROFILE_V74.model_copy(
    update={"profile_id": CODEX_SEMANTIC_PROFILE_V75_ID}
)
CODEX_SEMANTIC_PROFILE_V76 = CODEX_SEMANTIC_PROFILE_V75.model_copy(
    update={"profile_id": CODEX_SEMANTIC_PROFILE_V76_ID}
)
CODEX_SEMANTIC_PROFILE_V77 = SemanticPipelineProfileWithAnswerDraftExecutionIdentity.model_validate(
    {
        **CODEX_SEMANTIC_PROFILE_V76.model_dump(mode="python"),
        "profile_id": CODEX_SEMANTIC_PROFILE_V77_ID,
        "answer_draft_execution_identity": (
            CODEX_SEMANTIC_PROFILE_V76.execution_identity.model_copy(
                update={"requested_model_id": "gpt-6-sol", "reasoning_effort": "high"}
            )
        ),
    }
)
CODEX_SEMANTIC_PROFILE_V78 = CODEX_SEMANTIC_PROFILE_V77.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V78_ID,
        "enabled_tasks": (
            *CODEX_SEMANTIC_PROFILE_V77.enabled_tasks,
            SemanticTaskKind.figure_interpretation,
        ),
        "budget": CODEX_SEMANTIC_PROFILE_V77.budget.model_copy(
            update={"maximum_completed_calls": 28}
        ),
    }
)
CODEX_SEMANTIC_PROFILE_V79 = CODEX_SEMANTIC_PROFILE_V78.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V79_ID,
        "compatible_retrieval_profile_ids": (
            *CODEX_SEMANTIC_PROFILE_V78.compatible_retrieval_profile_ids,
            "ragi-learned-hybrid-qwen3-4b-reranker-clean-pilot-depth32.v1",
        ),
    }
)
CODEX_SEMANTIC_PROFILE_V80 = CODEX_SEMANTIC_PROFILE_V79.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V80_ID,
        "enabled_tasks": (
            *CODEX_SEMANTIC_PROFILE_V79.enabled_tasks,
            SemanticTaskKind.referenced_figure_shortlist,
        ),
        "budget": CODEX_SEMANTIC_PROFILE_V79.budget.model_copy(
            update={"maximum_completed_calls": 29}
        ),
        "compatible_retrieval_profile_ids": (
            *CODEX_SEMANTIC_PROFILE_V79.compatible_retrieval_profile_ids,
            "ragi-learned-hybrid-qwen3-4b-reranker-clean.v2",
        ),
    }
)
CODEX_SEMANTIC_PROFILE_V81 = CODEX_SEMANTIC_PROFILE_V80.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V81_ID,
        "budget": CODEX_SEMANTIC_PROFILE_V80.budget.model_copy(
            update={"maximum_completed_calls": 31}
        ),
    }
)
CODEX_SEMANTIC_PROFILE_V82 = CODEX_SEMANTIC_PROFILE_V81.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V82_ID,
        "compatible_retrieval_profile_ids": (
            *CODEX_SEMANTIC_PROFILE_V81.compatible_retrieval_profile_ids,
            "ragi-learned-hybrid-qwen3-4b-reranker-clean-pilot-depth32-caption-discovery.v1",
        ),
    }
)

# Each client version has a separate profile identity for the same task and retrieval rules.
_CODEX_SEMANTIC_PROFILE_V83_CLIENT_PIN = {
    "client_revision": "0.159.0",
    "client_digest": (
        "sha256:ccd1b9441d35ce30102059c78514a125d676e6765ea1d001033e8cbe88718314"
    ),
}
CODEX_SEMANTIC_PROFILE_V83 = CODEX_SEMANTIC_PROFILE_V82.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V83_ID,
        "execution_identity": CODEX_SEMANTIC_PROFILE_V82.execution_identity.model_copy(
            update=_CODEX_SEMANTIC_PROFILE_V83_CLIENT_PIN
        ),
        "answer_draft_execution_identity": (
            CODEX_SEMANTIC_PROFILE_V82.answer_draft_execution_identity.model_copy(
                update=_CODEX_SEMANTIC_PROFILE_V83_CLIENT_PIN
            )
        ),
    }
)

_CODEX_SEMANTIC_PROFILE_V84_CLIENT_PIN = {
    "client_revision": "0.159.2",
    "client_digest": (
        "sha256:50ac633af64851511f9bbc71032cdae7f1ba20b3234c189687d61ba846c354c5"
    ),
}
CODEX_SEMANTIC_PROFILE_V84 = CODEX_SEMANTIC_PROFILE_V83.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V84_ID,
        "execution_identity": CODEX_SEMANTIC_PROFILE_V83.execution_identity.model_copy(
            update=_CODEX_SEMANTIC_PROFILE_V84_CLIENT_PIN
        ),
        "answer_draft_execution_identity": (
            CODEX_SEMANTIC_PROFILE_V83.answer_draft_execution_identity.model_copy(
                update=_CODEX_SEMANTIC_PROFILE_V84_CLIENT_PIN
            )
        ),
    }
)

_CODEX_SEMANTIC_PROFILE_V85_CLIENT_PIN = {
    "client_revision": "0.160.1",
    "client_digest": (
        "sha256:cc0a05e34876414280a79726153d0fe8d55c93f704ef6c292ec409bfe36d5b06"
    ),
}
CODEX_SEMANTIC_PROFILE_V85 = CODEX_SEMANTIC_PROFILE_V84.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V85_ID,
        "execution_identity": CODEX_SEMANTIC_PROFILE_V84.execution_identity.model_copy(
            update=_CODEX_SEMANTIC_PROFILE_V85_CLIENT_PIN
        ),
        "answer_draft_execution_identity": (
            CODEX_SEMANTIC_PROFILE_V84.answer_draft_execution_identity.model_copy(
                update=_CODEX_SEMANTIC_PROFILE_V85_CLIENT_PIN
            )
        ),
    }
)

_CODEX_SEMANTIC_PROFILE_V86_CLIENT_PIN = {
    "client_revision": "0.162.0-alpha.2",
    "client_digest": (
        "sha256:cb4e4994627e770800a940b42969c77855a3fc09a6e60b02aa6319f670d6b6ab"
    ),
}
CODEX_SEMANTIC_PROFILE_V86 = CODEX_SEMANTIC_PROFILE_V85.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V86_ID,
        "execution_identity": CODEX_SEMANTIC_PROFILE_V85.execution_identity.model_copy(
            update=_CODEX_SEMANTIC_PROFILE_V86_CLIENT_PIN
        ),
        "answer_draft_execution_identity": (
            CODEX_SEMANTIC_PROFILE_V85.answer_draft_execution_identity.model_copy(
                update=_CODEX_SEMANTIC_PROFILE_V86_CLIENT_PIN
            )
        ),
    }
)

_CODEX_SEMANTIC_PROFILE_V87_CLIENT_PIN = {
    "client_revision": "0.162.0-alpha.17.2",
    "client_digest": (
        "sha256:0d5ac7aae20c4eda6242428d5e218c55ba96d8763fda2a271088ff37104b9d28"
    ),
}
CODEX_SEMANTIC_PROFILE_V87 = CODEX_SEMANTIC_PROFILE_V86.model_copy(
    update={
        "profile_id": CODEX_SEMANTIC_PROFILE_V87_ID,
        "execution_identity": CODEX_SEMANTIC_PROFILE_V86.execution_identity.model_copy(
            update=_CODEX_SEMANTIC_PROFILE_V87_CLIENT_PIN
        ),
        "answer_draft_execution_identity": (
            CODEX_SEMANTIC_PROFILE_V86.answer_draft_execution_identity.model_copy(
                update=_CODEX_SEMANTIC_PROFILE_V87_CLIENT_PIN
            )
        ),
    }
)

OLLAMA_SEMANTIC_PROFILE_V4 = OLLAMA_SEMANTIC_PROFILE.model_copy(
    update={
        "profile_id": OLLAMA_SEMANTIC_PROFILE_V4_ID,
        "answer_release_policy_version": "ragi-answer-release-policy.v2",
    }
)

PREDECESSOR_CODEX_SEMANTIC_PROFILE = CODEX_SEMANTIC_PROFILE_V2.model_copy(
    update={
        "profile_id": PREDECESSOR_CODEX_SEMANTIC_PROFILE_ID,
        "budget": CODEX_SEMANTIC_PROFILE_V2.budget.model_copy(
            update={
                "maximum_attempts": 20,
                "maximum_completed_calls": 14,
                "maximum_failed_attempts": 4,
            }
        ),
        "enabled_tasks": tuple(
            task for task in _ANSWER_ACTIVE_TASKS if task != SemanticTaskKind.answer_contract_review
        ),
        "disabled_tasks": (
            SemanticTaskKind.answer_contract_review,
            *_STRUCTURALLY_DISABLED_TASKS,
        ),
        "workload_limits": SemanticWorkloadLimits(
            maximum_requirements=6,
            maximum_evidence_items=12,
            maximum_evidence_items_per_requirement=2,
            maximum_claims=12,
            maximum_follow_up_queries_per_wave=1,
            maximum_answer_compositions=2,
        ),
    }
)

PREDECESSOR_OLLAMA_SEMANTIC_PROFILE = OLLAMA_SEMANTIC_PROFILE_V2.model_copy(
    update={
        "profile_id": PREDECESSOR_OLLAMA_SEMANTIC_PROFILE_ID,
        "budget": OLLAMA_SEMANTIC_PROFILE_V2.budget.model_copy(
            update={
                "maximum_attempts": 20,
                "maximum_completed_calls": 14,
                "maximum_failed_attempts": 4,
            }
        ),
        "enabled_tasks": tuple(
            task for task in _ANSWER_ACTIVE_TASKS if task != SemanticTaskKind.answer_contract_review
        ),
        "disabled_tasks": (
            SemanticTaskKind.answer_contract_review,
            *_STRUCTURALLY_DISABLED_TASKS,
        ),
        "workload_limits": SemanticWorkloadLimits(
            maximum_requirements=6,
            maximum_evidence_items=12,
            maximum_evidence_items_per_requirement=2,
            maximum_claims=12,
            maximum_follow_up_queries_per_wave=1,
            maximum_answer_compositions=2,
        ),
    }
)


def named_semantic_pipeline_profiles() -> dict[str, SemanticPipelineProfile]:
    return {
        profile.profile_id: profile
        for profile in (
            CODEX_SEMANTIC_PROFILE_V4,
            CODEX_SEMANTIC_PROFILE_V5,
            CODEX_SEMANTIC_PROFILE_V6,
            CODEX_SEMANTIC_PROFILE_V7,
            CODEX_SEMANTIC_PROFILE_V8,
            CODEX_SEMANTIC_PROFILE_V9,
            CODEX_SEMANTIC_PROFILE_V10,
            CODEX_SEMANTIC_PROFILE_V11,
            CODEX_SEMANTIC_PROFILE_V12,
            CODEX_SEMANTIC_PROFILE_V13,
            CODEX_SEMANTIC_PROFILE_V14,
            CODEX_SEMANTIC_PROFILE_V15,
            CODEX_SEMANTIC_PROFILE_V16,
            CODEX_SEMANTIC_PROFILE_V17,
            CODEX_SEMANTIC_PROFILE_V18,
            CODEX_SEMANTIC_PROFILE_V19,
            CODEX_SEMANTIC_PROFILE_V20,
            CODEX_SEMANTIC_PROFILE_V21,
            CODEX_SEMANTIC_PROFILE_V22,
            CODEX_SEMANTIC_PROFILE_V23,
            CODEX_SEMANTIC_PROFILE_V24,
            CODEX_SEMANTIC_PROFILE_V25,
            CODEX_SEMANTIC_PROFILE_V26,
            CODEX_SEMANTIC_PROFILE_V27,
            CODEX_SEMANTIC_PROFILE_V28,
            CODEX_SEMANTIC_PROFILE_V29,
            CODEX_SEMANTIC_PROFILE_V30,
            CODEX_SEMANTIC_PROFILE_V31,
            CODEX_SEMANTIC_PROFILE_V32,
            CODEX_SEMANTIC_PROFILE_V33,
            CODEX_SEMANTIC_PROFILE_V34,
            CODEX_SEMANTIC_PROFILE_V35,
            CODEX_SEMANTIC_PROFILE_V36,
            CODEX_SEMANTIC_PROFILE_V37,
            CODEX_SEMANTIC_PROFILE_V38,
            CODEX_SEMANTIC_PROFILE_V39,
            CODEX_SEMANTIC_PROFILE_V40,
            CODEX_SEMANTIC_PROFILE_V41,
            CODEX_SEMANTIC_PROFILE_V42,
            CODEX_SEMANTIC_PROFILE_V43,
            CODEX_SEMANTIC_PROFILE_V44,
            CODEX_SEMANTIC_PROFILE_V45,
            CODEX_SEMANTIC_PROFILE_V46,
            CODEX_SEMANTIC_PROFILE_V47,
            CODEX_SEMANTIC_PROFILE_V48,
            CODEX_SEMANTIC_PROFILE_V50,
            CODEX_SEMANTIC_PROFILE_V51,
            CODEX_SEMANTIC_PROFILE_V52,
            CODEX_SEMANTIC_PROFILE_V53,
            CODEX_SEMANTIC_PROFILE_V54,
            CODEX_SEMANTIC_PROFILE_V55,
            CODEX_SEMANTIC_PROFILE_V56,
            CODEX_SEMANTIC_PROFILE_V57,
            CODEX_SEMANTIC_PROFILE_V58,
            CODEX_SEMANTIC_PROFILE_V59,
            CODEX_SEMANTIC_PROFILE_V60,
            CODEX_SEMANTIC_PROFILE_V61,
            CODEX_SEMANTIC_PROFILE_V62,
            CODEX_SEMANTIC_PROFILE_V63,
            CODEX_SEMANTIC_PROFILE_V64,
            CODEX_SEMANTIC_PROFILE_V65,
            CODEX_SEMANTIC_PROFILE_V66,
            CODEX_SEMANTIC_PROFILE_V67,
            CODEX_SEMANTIC_PROFILE_V68,
            CODEX_SEMANTIC_PROFILE_V69,
            CODEX_SEMANTIC_PROFILE_V70,
            CODEX_SEMANTIC_PROFILE_V71,
            CODEX_SEMANTIC_PROFILE_V72,
            CODEX_SEMANTIC_PROFILE_V73,
            CODEX_SEMANTIC_PROFILE_V74,
            CODEX_SEMANTIC_PROFILE_V75,
            CODEX_SEMANTIC_PROFILE_V76,
            CODEX_SEMANTIC_PROFILE_V77,
            CODEX_SEMANTIC_PROFILE_V78,
            CODEX_SEMANTIC_PROFILE_V79,
            CODEX_SEMANTIC_PROFILE_V80,
            CODEX_SEMANTIC_PROFILE_V81,
            CODEX_SEMANTIC_PROFILE_V82,
            CODEX_SEMANTIC_PROFILE_V83,
            CODEX_SEMANTIC_PROFILE_V84,
            CODEX_SEMANTIC_PROFILE_V85,
            CODEX_SEMANTIC_PROFILE_V86,
            CODEX_SEMANTIC_PROFILE_V87,
            OLLAMA_SEMANTIC_PROFILE_V4,
            CODEX_SEMANTIC_PROFILE,
            OLLAMA_SEMANTIC_PROFILE,
            CODEX_SEMANTIC_PROFILE_V2,
            OLLAMA_SEMANTIC_PROFILE_V2,
            PREDECESSOR_CODEX_SEMANTIC_PROFILE,
            PREDECESSOR_OLLAMA_SEMANTIC_PROFILE,
        )
    }


def semantic_pipeline_profile_by_id(profile_id: str) -> SemanticPipelineProfile:
    try:
        return named_semantic_pipeline_profiles()[profile_id]
    except KeyError as exc:
        raise ValueError(f"unknown semantic pipeline profile: {profile_id}") from exc


def semantic_task_registrations(
    profile: SemanticPipelineProfile,
    *,
    writer_input_policy: WriterInputPolicy | None = None,
) -> tuple[SemanticTaskRegistration[BaseModel], ...]:
    if writer_input_policy is not None and (
        writer_input_policy not in get_args(WriterInputPolicy)
        or profile.profile_id != CODEX_SEMANTIC_PROFILE_V62_ID
    ):
        raise ValueError("writer input policy requires the ordinary v62 semantic profile")
    fast_answer = writer_input_policy == "native-fast-answer.v1"
    if fast_answer:
        writer_input_policy = "approved-claims.v5"
    conditional_procedures = writer_input_policy in CONDITIONAL_PROCEDURE_POLICIES
    upgraded_reasoning = profile.qualified_unresolved_answers_enabled
    all_calls_xhigh = profile.profile_id in {
        CODEX_SEMANTIC_PROFILE_V48_ID,
        CODEX_SEMANTIC_PROFILE_V70_ID,
        CODEX_SEMANTIC_PROFILE_V71_ID,
        CODEX_SEMANTIC_PROFILE_V72_ID,
        CODEX_SEMANTIC_PROFILE_V73_ID,
        CODEX_SEMANTIC_PROFILE_V74_ID,
        CODEX_SEMANTIC_PROFILE_V75_ID,
        CODEX_SEMANTIC_PROFILE_V76_ID,
        CODEX_SEMANTIC_PROFILE_V77_ID,
    }
    prompt_versions = {
        SemanticTaskKind.question_plan: (
            QUESTION_PLAN_PROMPT_V22_VERSION
            if conditional_procedures
            else QUESTION_PLAN_PROMPT_V21_VERSION
            if profile.paired_subject_measure_review_enabled
            else QUESTION_PLAN_PROMPT_V20_VERSION
            if profile.structured_planning_repair_enabled
            else QUESTION_PLAN_PROMPT_V19_VERSION
            if profile.long_form_expanded_answers_enabled
            else QUESTION_PLAN_PROMPT_V18_VERSION
            if profile.adaptive_context_enabled
            else QUESTION_PLAN_PROMPT_V17_VERSION
            if profile.single_pass_question_contract_enabled
            else QUESTION_PLAN_PROMPT_V16_VERSION
            if profile.typed_retrieval_obligations_enabled
            else QUESTION_PLAN_PROMPT_V15_VERSION
            if profile.named_comparison_retrieval_obligations_enabled
            else QUESTION_PLAN_PROMPT_V14_VERSION
            if profile.compact_question_plan_schema_enabled
            else QUESTION_PLAN_PROMPT_V13_VERSION
            if _semantic_profile_revision(profile.profile_id) >= 24
            else QUESTION_PLAN_PROMPT_V12_VERSION
            if profile.predicate_focused_materiality_enabled
            else QUESTION_PLAN_PROMPT_V11_VERSION
            if profile.proportionate_materiality_enabled
            else QUESTION_PLAN_PROMPT_V4_VERSION
            if profile.diversified_query_lanes_enabled
            else QUESTION_PLAN_PROMPT_VERSION
            if upgraded_reasoning
            else _V2_QUESTION_PLAN_PROMPT_VERSION
        ),
        SemanticTaskKind.answer_contract_review: (
            ANSWER_CONTRACT_REVIEW_PROMPT_V9_VERSION
            if conditional_procedures
            else ANSWER_CONTRACT_REVIEW_PROMPT_V8_VERSION
            if profile.paired_subject_measure_review_enabled
            else ANSWER_CONTRACT_REVIEW_PROMPT_V7_VERSION
            if profile.typed_retrieval_obligations_enabled
            else ANSWER_CONTRACT_REVIEW_PROMPT_V6_VERSION
            if profile.named_comparison_retrieval_obligations_enabled
            else ANSWER_CONTRACT_REVIEW_PROMPT_V5_VERSION
            if profile.concise_contract_review_enabled
            else ANSWER_CONTRACT_REVIEW_PROMPT_V4_VERSION
            if profile.predicate_focused_materiality_enabled
            else ANSWER_CONTRACT_REVIEW_PROMPT_V3_VERSION
            if profile.proportionate_materiality_enabled
            else ANSWER_CONTRACT_REVIEW_PROMPT_VERSION
            if upgraded_reasoning
            else _V2_ANSWER_CONTRACT_REVIEW_PROMPT_VERSION
        ),
        SemanticTaskKind.evidence_assessment: (
            "ragi-evidence-assessment-prompt.v14"
            if writer_input_policy == "approved-claims.v5-findings"
            else EVIDENCE_ASSESSMENT_PROMPT_V13_VERSION
            if profile.profile_id
            in {
                CODEX_SEMANTIC_PROFILE_V44_ID,
                CODEX_SEMANTIC_PROFILE_V45_ID,
                CODEX_SEMANTIC_PROFILE_V46_ID,
                CODEX_SEMANTIC_PROFILE_V47_ID,
                CODEX_SEMANTIC_PROFILE_V48_ID,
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
                CODEX_SEMANTIC_PROFILE_V64_ID,
                CODEX_SEMANTIC_PROFILE_V65_ID,
                CODEX_SEMANTIC_PROFILE_V66_ID,
                CODEX_SEMANTIC_PROFILE_V67_ID,
                CODEX_SEMANTIC_PROFILE_V68_ID,
                CODEX_SEMANTIC_PROFILE_V69_ID,
                CODEX_SEMANTIC_PROFILE_V70_ID,
                CODEX_SEMANTIC_PROFILE_V71_ID,
                CODEX_SEMANTIC_PROFILE_V72_ID,
                CODEX_SEMANTIC_PROFILE_V73_ID,
                CODEX_SEMANTIC_PROFILE_V74_ID,
                CODEX_SEMANTIC_PROFILE_V75_ID,
                CODEX_SEMANTIC_PROFILE_V76_ID,
                CODEX_SEMANTIC_PROFILE_V77_ID,
                CODEX_SEMANTIC_PROFILE_V78_ID,
                CODEX_SEMANTIC_PROFILE_V79_ID,
                CODEX_SEMANTIC_PROFILE_V80_ID,
                CODEX_SEMANTIC_PROFILE_V81_ID,
                CODEX_SEMANTIC_PROFILE_V82_ID,
                CODEX_SEMANTIC_PROFILE_V83_ID,
                CODEX_SEMANTIC_PROFILE_V84_ID,
                CODEX_SEMANTIC_PROFILE_V85_ID,
                CODEX_SEMANTIC_PROFILE_V86_ID,
                CODEX_SEMANTIC_PROFILE_V87_ID,
        }
            else EVIDENCE_ASSESSMENT_PROMPT_V12_VERSION
            if profile.immediate_typed_evidence_closure_enabled
            else EVIDENCE_ASSESSMENT_PROMPT_V11_VERSION
            if profile.typed_retrieval_obligations_enabled
            else EVIDENCE_ASSESSMENT_PROMPT_V10_VERSION
            if profile.premise_complete_evidence_selection_enabled
            else EVIDENCE_ASSESSMENT_PROMPT_V9_VERSION
            if profile.conservative_evidence_closure_enabled
            else EVIDENCE_ASSESSMENT_PROMPT_VERSION
            if upgraded_reasoning
            else _V2_EVIDENCE_ASSESSMENT_PROMPT_VERSION
        ),
        SemanticTaskKind.reference_resolution: REFERENCE_RESOLUTION_PROMPT_VERSION,
        SemanticTaskKind.conversation_resolution: CONVERSATION_RESOLUTION_PROMPT_VERSION,
        SemanticTaskKind.reuse_equivalence: WIKI_QUERY_RELATIONSHIP_PROMPT_VERSION,
    }
    bindings: list[SemanticTaskRegistration[BaseModel]] = []
    bounded_controller_tasks = {
        SemanticTaskKind.question_plan,
        SemanticTaskKind.answer_contract_review,
        SemanticTaskKind.evidence_assessment,
        SemanticTaskKind.follow_up,
        SemanticTaskKind.reference_resolution,
        SemanticTaskKind.conversation_resolution,
        SemanticTaskKind.reuse_equivalence,
    }
    for task_kind, output_model in semantic_capability_models().items():
        if task_kind not in profile.enabled_tasks:
            continue
        selected_output_model = (
            AdaptiveSemanticObligationQuestionPlanProposal
            if task_kind == SemanticTaskKind.question_plan and profile.adaptive_context_enabled
            else ConciseSemanticObligationQuestionPlanProposal
            if task_kind == SemanticTaskKind.question_plan
            and profile.typed_retrieval_obligations_enabled
            else ConciseSemanticQuestionPlanProposal
            if task_kind == SemanticTaskKind.question_plan
            and profile.compact_question_plan_schema_enabled
            else SemanticObligationAnswerContractReviewProposal
            if task_kind == SemanticTaskKind.answer_contract_review
            and profile.typed_retrieval_obligations_enabled
            else MaterialEvidenceAssessmentProposal
            if task_kind == SemanticTaskKind.evidence_assessment
            and writer_input_policy == "approved-claims.v5-findings"
            else SemanticReferenceEvidenceAssessmentProposal
            if task_kind == SemanticTaskKind.evidence_assessment
            and profile.profile_id
            in {
                CODEX_SEMANTIC_PROFILE_V44_ID,
                CODEX_SEMANTIC_PROFILE_V45_ID,
                CODEX_SEMANTIC_PROFILE_V46_ID,
                CODEX_SEMANTIC_PROFILE_V47_ID,
                CODEX_SEMANTIC_PROFILE_V48_ID,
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
                CODEX_SEMANTIC_PROFILE_V64_ID,
                CODEX_SEMANTIC_PROFILE_V65_ID,
                CODEX_SEMANTIC_PROFILE_V66_ID,
                CODEX_SEMANTIC_PROFILE_V67_ID,
                CODEX_SEMANTIC_PROFILE_V68_ID,
                CODEX_SEMANTIC_PROFILE_V69_ID,
                CODEX_SEMANTIC_PROFILE_V70_ID,
                CODEX_SEMANTIC_PROFILE_V71_ID,
                CODEX_SEMANTIC_PROFILE_V72_ID,
                CODEX_SEMANTIC_PROFILE_V73_ID,
                CODEX_SEMANTIC_PROFILE_V74_ID,
                CODEX_SEMANTIC_PROFILE_V75_ID,
                CODEX_SEMANTIC_PROFILE_V76_ID,
                CODEX_SEMANTIC_PROFILE_V77_ID,
                CODEX_SEMANTIC_PROFILE_V78_ID,
                CODEX_SEMANTIC_PROFILE_V79_ID,
                CODEX_SEMANTIC_PROFILE_V80_ID,
                CODEX_SEMANTIC_PROFILE_V81_ID,
                CODEX_SEMANTIC_PROFILE_V82_ID,
                CODEX_SEMANTIC_PROFILE_V83_ID,
                CODEX_SEMANTIC_PROFILE_V84_ID,
                CODEX_SEMANTIC_PROFILE_V85_ID,
                CODEX_SEMANTIC_PROFILE_V86_ID,
                CODEX_SEMANTIC_PROFILE_V87_ID,
            }
            else SemanticObligationEvidenceAssessmentProposal
            if task_kind == SemanticTaskKind.evidence_assessment
            and profile.immediate_typed_evidence_closure_enabled
            else StrictSemanticObligationEvidenceAssessmentProposal
            if task_kind == SemanticTaskKind.evidence_assessment
            and profile.typed_retrieval_obligations_enabled
            else output_model
        )
        bindings.append(
            SemanticTaskRegistration(
                binding=SemanticTaskBinding(
                    task_kind=task_kind,
                    task_contract_version=f"ragi-{task_kind.value}.v1",
                    prompt_version=prompt_versions.get(
                        task_kind,
                        f"ragi-{task_kind.value}-prompt.v1",
                    ),
                    output_schema_version=(
                        "ragi-question-plan.v5"
                        if task_kind == SemanticTaskKind.question_plan
                        and profile.long_form_expanded_answers_enabled
                        else "ragi-question-plan.v4"
                        if task_kind == SemanticTaskKind.question_plan
                        and profile.adaptive_context_enabled
                        else "ragi-question-plan.v3"
                        if task_kind == SemanticTaskKind.question_plan
                        and profile.typed_retrieval_obligations_enabled
                        else "ragi-question-plan.v2"
                        if task_kind == SemanticTaskKind.question_plan
                        and profile.compact_question_plan_schema_enabled
                        else "ragi-answer-contract-review.v2"
                        if task_kind == SemanticTaskKind.answer_contract_review
                        and profile.typed_retrieval_obligations_enabled
                        else "ragi-evidence-assessment.v3"
                        if selected_output_model is MaterialEvidenceAssessmentProposal
                        else "ragi-evidence-assessment.v2"
                        if task_kind == SemanticTaskKind.evidence_assessment
                        and profile.typed_retrieval_obligations_enabled
                        else f"ragi-{task_kind.value}.v1"
                    ),
                    maximum_input_chars=500_000,
                    maximum_output_chars=100_000,
                    timeout_seconds=(
                        profile.semantic_call_timeout_seconds
                        if _semantic_profile_revision(profile.profile_id) >= 8
                        or SemanticTaskKind.answer_contract_review in profile.enabled_tasks
                        else 120
                    ),
                    maximum_retries=1,
                    reasoning_effort=(
                        "xhigh"
                        if all_calls_xhigh
                        else "low"
                        if profile.low_reasoning_bounded_tasks_enabled
                        else "low"
                        if task_kind == SemanticTaskKind.answer_contract_review
                        and profile.concise_contract_review_enabled
                        else "medium"
                        if task_kind in bounded_controller_tasks
                        else None
                    ),
                    disclosure_class=profile.disclosure_class,
                ),
                output_model=selected_output_model,
            )
        )
    bindings.extend(
        registration
        for registration in semantic_answer_slice_registrations(
            disclosure_class=profile.disclosure_class,
            timeout_seconds=(
                profile.semantic_call_timeout_seconds
                if _semantic_profile_revision(profile.profile_id) >= 8
                or SemanticTaskKind.answer_contract_review in profile.enabled_tasks
                else 150
            ),
            combine_claim_and_draft=(
                profile.qualified_unresolved_answers_enabled
                and not profile.split_claim_and_draft_enabled
            ),
            combine_release_review=profile.qualified_unresolved_answers_enabled,
            original_release_review_contract=profile.profile_id in {
                # These successive pilot releases share the same review format.
                CODEX_SEMANTIC_PROFILE_V82_ID, CODEX_SEMANTIC_PROFILE_V83_ID, CODEX_SEMANTIC_PROFILE_V84_ID,
                CODEX_SEMANTIC_PROFILE_V85_ID, CODEX_SEMANTIC_PROFILE_V86_ID,
                CODEX_SEMANTIC_PROFILE_V87_ID,
            },
            use_minimal_final_draft=profile.minimal_final_draft_enabled,
            independent_claim_requirement_review=(
                profile.independent_claim_requirement_review_enabled
            ),
            explicit_uncertainty_review=writer_input_policy in EXPLICIT_UNCERTAINTY_POLICIES,
            calculation_verification=writer_input_policy in CALCULATION_POLICIES,
            earlier_everyday=writer_input_policy in EVERYDAY_POLICIES,
            linked_answer_review=writer_input_policy == "approved-claims.v5-linked",
            identification_review=writer_input_policy == "approved-claims.v5-joined",
            visible_requirement_review=writer_input_policy == "approved-claims.v7",
            conditional_answer_recovery=writer_input_policy == "approved-claims.v5-conditional",
            claim_selection_recovery=writer_input_policy == "approved-claims.v5-findings",
            preserve_answer_layout=profile.preserve_answer_layout_enabled,
            compositional_inference=profile.compositional_inference_enabled,
            preserve_supported_units_across_revisions=(
                profile.preserve_supported_units_across_revisions_enabled
            ),
            concise_semantic_review=profile.concise_semantic_review_enabled,
            medium_reasoning_claim_extraction=(profile.medium_reasoning_claim_extraction_enabled),
            premise_complete_claim_inventory=(profile.premise_complete_claim_inventory_enabled),
            targeted_claim_expansion=profile.targeted_claim_expansion_enabled,
            source_disciplined_first_draft=(profile.source_disciplined_first_draft_enabled),
            typed_derived_explanations=profile.typed_derived_explanations_enabled,
            claim_bound_draft_evidence=(
                profile.claim_bound_draft_evidence_enabled or writer_input_policy is not None
            ),
            verbatim_claim_contract=profile.verbatim_claim_contract_enabled,
            source_span_claim_contract=profile.source_span_claim_contract_enabled,
            long_form_expanded_answers=profile.long_form_expanded_answers_enabled,
            proportionate_usefulness_review=(
                profile.proportionate_usefulness_review_enabled
            ),
            concise_standard_answer=profile.concise_standard_answer_enabled,
            distributed_narrow_synthesis=writer_input_policy in DISTRIBUTED_SYNTHESIS_POLICIES,
            bounded_material_handoffs=writer_input_policy in BOUNDED_HANDOFF_POLICIES,
            conditional_procedures=conditional_procedures,
            material_conflict_review=profile.material_conflict_review_enabled,
            metric_binding_review=profile.metric_binding_review_enabled,
            paired_subject_measure_review=(
                profile.paired_subject_measure_review_enabled
            ),
            figure_interpretation=(
                SemanticTaskKind.figure_interpretation in profile.enabled_tasks
                and profile.profile_id not in {
                    CODEX_SEMANTIC_PROFILE_V81_ID,
                    CODEX_SEMANTIC_PROFILE_V82_ID,
                    CODEX_SEMANTIC_PROFILE_V83_ID,
                    CODEX_SEMANTIC_PROFILE_V84_ID,
                    CODEX_SEMANTIC_PROFILE_V85_ID,
                    CODEX_SEMANTIC_PROFILE_V86_ID,
                    CODEX_SEMANTIC_PROFILE_V87_ID,
                }
            ),
            referenced_figure_observation_evidence=(
                profile.profile_id in {
                    CODEX_SEMANTIC_PROFILE_V81_ID,
                    CODEX_SEMANTIC_PROFILE_V82_ID,
                    CODEX_SEMANTIC_PROFILE_V83_ID,
                    CODEX_SEMANTIC_PROFILE_V84_ID,
                    CODEX_SEMANTIC_PROFILE_V85_ID,
                    CODEX_SEMANTIC_PROFILE_V86_ID,
                    CODEX_SEMANTIC_PROFILE_V87_ID,
                }
            ),
            reasoning_effort=(
                "xhigh"
                if all_calls_xhigh
                else "low"
                if profile.low_reasoning_bounded_tasks_enabled
                else "medium"
                if profile.qualified_unresolved_answers_enabled
                else None
            ),
        )
        if registration.binding.task_kind in profile.enabled_tasks
    )
    if profile.profile_id in {
        CODEX_SEMANTIC_PROFILE_V81_ID,
        CODEX_SEMANTIC_PROFILE_V82_ID,
        CODEX_SEMANTIC_PROFILE_V83_ID,
        CODEX_SEMANTIC_PROFILE_V84_ID,
        CODEX_SEMANTIC_PROFILE_V85_ID,
        CODEX_SEMANTIC_PROFILE_V86_ID,
        CODEX_SEMANTIC_PROFILE_V87_ID,
    }:
        bindings.append(
            cast(
                SemanticTaskRegistration[BaseModel],
                referenced_figure_reading_registration(
                    disclosure_class=profile.disclosure_class,
                    timeout_seconds=profile.semantic_call_timeout_seconds,
                ),
            )
        )
    if SemanticTaskKind.referenced_figure_shortlist in profile.enabled_tasks:
        bindings.append(
            SemanticTaskRegistration(
                binding=SemanticTaskBinding(
                    task_kind=SemanticTaskKind.referenced_figure_shortlist,
                    task_contract_version=(
                        REFERENCED_FIGURE_SHORTLIST_TASK_CONTRACT_VERSION_V2
                        if profile.profile_id in {
                            CODEX_SEMANTIC_PROFILE_V82_ID,
                            CODEX_SEMANTIC_PROFILE_V83_ID,
                            CODEX_SEMANTIC_PROFILE_V84_ID,
                            CODEX_SEMANTIC_PROFILE_V85_ID,
                            CODEX_SEMANTIC_PROFILE_V86_ID,
                            CODEX_SEMANTIC_PROFILE_V87_ID,
                        }
                        else REFERENCED_FIGURE_SHORTLIST_TASK_CONTRACT_VERSION
                    ),
                    prompt_version=(
                        REFERENCED_FIGURE_SHORTLIST_PROMPT_VERSION_V2
                        if profile.profile_id in {
                            CODEX_SEMANTIC_PROFILE_V82_ID,
                            CODEX_SEMANTIC_PROFILE_V83_ID,
                            CODEX_SEMANTIC_PROFILE_V84_ID,
                            CODEX_SEMANTIC_PROFILE_V85_ID,
                            CODEX_SEMANTIC_PROFILE_V86_ID,
                            CODEX_SEMANTIC_PROFILE_V87_ID,
                        }
                        else REFERENCED_FIGURE_SHORTLIST_PROMPT_VERSION
                    ),
                    output_schema_version=REFERENCED_FIGURE_SHORTLIST_SCHEMA_VERSION,
                    maximum_input_chars=500_000,
                    maximum_output_chars=100_000,
                    timeout_seconds=300,
                    maximum_retries=0,
                    reasoning_effort=profile.execution_identity.reasoning_effort,
                    disclosure_class=profile.disclosure_class,
                ),
                output_model=ReferencedFigureShortlistProposal,
            )
        )
    registered = {item.binding.task_kind for item in bindings}
    if not profile.task_inventory_is_closed or registered != set(profile.enabled_tasks):
        raise ValueError("semantic profile and task registrations are incomplete or mixed")
    if fast_answer:
        from super_rag.retrieval.semantic_answer_slice import (
            SEMANTIC_CLAIM_AND_DRAFT_CONTRACT_VERSION,
            SemanticClaimAndDraftProposal,
        )

        bindings.append(SemanticTaskRegistration(
            binding=SemanticTaskBinding(
                task_kind=SemanticTaskKind.fast_answer_draft,
                task_contract_version="ragi-native-fast-answer.v1",
                prompt_version="ragi-native-fast-answer-prompt.v1",
                output_schema_version=SEMANTIC_CLAIM_AND_DRAFT_CONTRACT_VERSION,
                maximum_input_chars=60_000,
                maximum_output_chars=12_000,
                timeout_seconds=90,
                maximum_retries=0,
                initial_input_tokens=16_000,
                initial_output_tokens=3_000,
                reasoning_effort=profile.execution_identity.reasoning_effort,
                disclosure_class=profile.disclosure_class,
            ),
            output_model=SemanticClaimAndDraftProposal,
        ))
    policy_tasks: tuple[tuple[SemanticTaskKind, type[BaseModel]], ...] = ()
    if writer_input_policy in EVERYDAY_POLICIES:
        from super_rag.retrieval.narrow_amendment import AmendmentVerification
        from super_rag.retrieval.narrow_credit import EditorialCreditDecision
        from super_rag.retrieval.narrow_identity import NarrowIdentityReview
        from super_rag.retrieval.transfer_origin import TransferOriginReview

        policy_tasks = (
            (SemanticTaskKind.narrow_credit_review, EditorialCreditDecision),
            (SemanticTaskKind.transfer_origin_review, TransferOriginReview),
            (SemanticTaskKind.narrow_identity_review, NarrowIdentityReview),
            (SemanticTaskKind.narrow_amendment_verification, AmendmentVerification),
        )
    elif writer_input_policy == "approved-claims.v5-selective":
        from super_rag.retrieval.selective_answer_recovery import (
            SelectiveFindingProposal,
            SelectiveFindingVerification,
        )

        policy_tasks = (
            (SemanticTaskKind.selective_finding_proposal, SelectiveFindingProposal),
            (SemanticTaskKind.selective_finding_verification, SelectiveFindingVerification),
        )
    for kind, model in policy_tasks:
        bindings.append(SemanticTaskRegistration(
            binding=SemanticTaskBinding(
                task_kind=kind,
                task_contract_version=f"ragi-{kind.value}.v1",
                prompt_version=f"ragi-{kind.value}-prompt.v1",
                output_schema_version=f"ragi-{kind.value}.v1",
                maximum_input_chars=500_000,
                maximum_output_chars=8_000,
                timeout_seconds=profile.semantic_call_timeout_seconds,
                maximum_retries=0,
                reasoning_effort=profile.execution_identity.reasoning_effort,
                disclosure_class=profile.disclosure_class,
            ),
            output_model=model,
        ))
    if all_calls_xhigh:
        bindings = [
            SemanticTaskRegistration(
                binding=item.binding.model_copy(update={"reasoning_effort": "xhigh"}),
                output_model=item.output_model,
            )
            for item in bindings
        ]
    answer_draft_execution_identity = getattr(
        profile, "answer_draft_execution_identity", None
    )
    if answer_draft_execution_identity is not None:
        answer_draft_effort = answer_draft_execution_identity.reasoning_effort
        bindings = [
            SemanticTaskRegistration(
                binding=item.binding.model_copy(
                    update={"reasoning_effort": answer_draft_effort}
                ),
                output_model=item.output_model,
            )
            if item.binding.task_kind == SemanticTaskKind.answer_draft
            else item
            for item in bindings
        ]
    if profile.profile_id == CODEX_SEMANTIC_PROFILE_V62_ID and (
        profile.execution_identity.provider != SemanticProviderKind.codex_cli
    ):
        # The workflow has Codex-specific effort hints. Other clients cannot attest to them.
        bindings = [
            replace(item, binding=item.binding.model_copy(update={"reasoning_effort": None}))
            for item in bindings
        ]
    elif profile.task_reasoning_effort_override is not None:
        bindings = [
            SemanticTaskRegistration(
                binding=item.binding.model_copy(
                    update={"reasoning_effort": profile.task_reasoning_effort_override}
                ),
                output_model=item.output_model,
            )
            for item in bindings
        ]
    if profile.profile_id == CODEX_SEMANTIC_PROFILE_V62_ID:
        for index, standard in enumerate(bindings):
            if standard.output_model is SemanticReferenceEvidenceAssessmentProposal:
                bindings[index] = replace(standard, recommendation_assessment=SemanticTaskRegistration(
                    binding=standard.binding.model_copy(update={
                        "prompt_version": "ragi-option-evidence-assessment-prompt.v1",
                        "output_schema_version": "ragi-option-evidence-assessment.v1",
                    }),
                    output_model=RecommendationEvidenceAssessment,
                ))
    # Preserve the selected disclosure class and effort. Discovery has its own
    # schema and one attempt. Ordinary corrective follow-up keeps its contract.
    for index, standard in enumerate(bindings):
        if standard.binding.task_kind == SemanticTaskKind.follow_up:
            bindings[index] = replace(standard, passage_search=SemanticTaskRegistration(
                binding=standard.binding.model_copy(update={
                    "task_contract_version": PASSAGE_SEARCH_VERSION,
                    "prompt_version": PASSAGE_SEARCH_PROMPT_VERSION,
                    "output_schema_version": PASSAGE_SEARCH_VERSION,
                    "maximum_input_chars": min(BATCH_CHARS, standard.binding.maximum_input_chars),
                    "maximum_output_chars": 6_000,
                    "initial_output_tokens": 2_000,
                    "allow_format_fallback": False,
                    "timeout_seconds": min(60.0, standard.binding.timeout_seconds),
                    "maximum_retries": 0,
                }),
                output_model=PassageSearchProposals,
            ))
    return tuple(bindings)


def build_semantic_pipeline_session(
    profile: SemanticPipelineProfile,
    *,
    clock: Callable[[], float] = monotonic,
    writer_input_policy: WriterInputPolicy | None = None,
    call_record_sink: SemanticCallRecordSink | None = None,
    invocation_audit_sink: SemanticInvocationAuditSink | None = None,
    invocation_audit_limits: SemanticInvocationAuditLimits | None = None,
    provider_governor: ProviderConcurrencyGovernor | None = None,
    codex_client_admission_policy: CodexClientAdmissionPolicy = "exact-digest",
    disclosure_authority: SemanticDisclosureAuthority | None = None,
    authorized_figure_document_raw_digests: frozenset[str] = frozenset(),
    maximum_figure_images_per_request: int = 3,
    durable_attempt_runner: DurableSemanticAttemptRunner | None = None,
) -> SemanticPipelineSession:
    if profile.profile_id in {
        CODEX_SEMANTIC_PROFILE_V81_ID,
        CODEX_SEMANTIC_PROFILE_V82_ID,
        CODEX_SEMANTIC_PROFILE_V83_ID,
        CODEX_SEMANTIC_PROFILE_V84_ID,
        CODEX_SEMANTIC_PROFILE_V85_ID,
        CODEX_SEMANTIC_PROFILE_V86_ID,
        CODEX_SEMANTIC_PROFILE_V87_ID,
    } and not (
        1 <= len(authorized_figure_document_raw_digests) <= 5
    ):
        pilot_version = profile.profile_id.rsplit(".", 1)[-1]
        raise ValueError(
            f"semantic {pilot_version} requires one to five authorized figure documents"
        )
    if profile.fallback_profile_ids:
        raise ValueError("automatic semantic provider fallback is not admitted in version one")
    if (profile.compatible_options is not None) != (
        profile.execution_identity.provider == SemanticProviderKind.openai_compatible
    ):
        raise ValueError("model and compatible settings differ")
    if profile.execution_identity.provider == SemanticProviderKind.codex_cli:
        provider: SemanticProvider = CodexCliSemanticProvider(
            profile.execution_identity,
            client_admission_policy=codex_client_admission_policy,
        )
    elif profile.execution_identity.provider == SemanticProviderKind.ollama:
        provider = OllamaSemanticProvider(
            profile.execution_identity,
            **(profile.ollama_options.model_dump() if profile.ollama_options else {}),
        )
    elif profile.compatible_options is not None:
        provider = CompatibleSemanticProvider(profile.execution_identity, profile.compatible_options)
    else:
        raise ValueError("application profiles cannot select a test semantic provider")
    selected_sink = call_record_sink or InMemorySemanticCallRecordSink()
    task_providers: dict[SemanticTaskKind, SemanticProvider] = {}
    answer_draft_execution_identity = getattr(
        profile, "answer_draft_execution_identity", None
    )
    if answer_draft_execution_identity is not None:
        if profile.execution_identity.provider != SemanticProviderKind.codex_cli:
            raise ValueError("local reasoning cannot contain a Codex draft override")
        task_providers[SemanticTaskKind.answer_draft] = CodexCliSemanticProvider(
            answer_draft_execution_identity,
            client_admission_policy=codex_client_admission_policy,
        )
    if SemanticTaskKind.figure_interpretation in profile.enabled_tasks:
        if profile.profile_id not in {
            CODEX_SEMANTIC_PROFILE_V78_ID,
            CODEX_SEMANTIC_PROFILE_V79_ID,
            CODEX_SEMANTIC_PROFILE_V80_ID,
            CODEX_SEMANTIC_PROFILE_V81_ID,
            CODEX_SEMANTIC_PROFILE_V82_ID,
            CODEX_SEMANTIC_PROFILE_V83_ID,
            CODEX_SEMANTIC_PROFILE_V84_ID,
            CODEX_SEMANTIC_PROFILE_V85_ID,
            CODEX_SEMANTIC_PROFILE_V86_ID,
            CODEX_SEMANTIC_PROFILE_V87_ID,
        }:
            raise ValueError("figure interpretation is only admitted in the v78-v87 pilot profiles")
        if profile.execution_identity.provider != SemanticProviderKind.codex_cli:
            raise ValueError("figure interpretation requires the Codex provider")
        task_providers[SemanticTaskKind.figure_interpretation] = CodexCliSemanticProvider(
            profile.execution_identity.model_copy(
                update={"requested_model_id": "gpt-6-sol", "reasoning_effort": "high"}
            ),
            client_admission_policy=codex_client_admission_policy,
        )
    runtime = SemanticRuntime(
        clock=clock,
        semantic_profile_id=profile.profile_id,
        provider=provider,
        task_providers=task_providers or None,
        registrations=semantic_task_registrations(profile, writer_input_policy=writer_input_policy),
        budget=profile.budget,
        call_record_sink=selected_sink,
        invocation_audit_sink=invocation_audit_sink,
        invocation_audit_limits=invocation_audit_limits,
        enable_exact_in_run_reuse=profile.exact_in_run_reuse_enabled,
        provider_governor=provider_governor,
        disclosure_authority=disclosure_authority,
        authorized_figure_document_raw_digests=authorized_figure_document_raw_digests,
        maximum_figure_images_per_request=maximum_figure_images_per_request,
        durable_attempt_runner=durable_attempt_runner,
    )
    return SemanticPipelineSession(profile=profile, runtime=runtime, writer_input_policy=writer_input_policy)


__all__ = [
    "ANSWER_CONTRACT_REVIEW_PROMPT_V3_VERSION",
    "ANSWER_CONTRACT_REVIEW_PROMPT_V4_VERSION",
    "ANSWER_CONTRACT_REVIEW_PROMPT_V5_VERSION",
    "ANSWER_CONTRACT_REVIEW_PROMPT_V6_VERSION",
    "ANSWER_CONTRACT_REVIEW_PROMPT_V7_VERSION",
    "ANSWER_CONTRACT_REVIEW_PROMPT_V8_VERSION",
    "ANSWER_CONTRACT_REVIEW_PROMPT_VERSION",
    "CODEX_SEMANTIC_PROFILE",
    "CODEX_SEMANTIC_PROFILE_ID",
    "CODEX_SEMANTIC_PROFILE_V2",
    "CODEX_SEMANTIC_PROFILE_V2_ID",
    "CODEX_SEMANTIC_PROFILE_V4",
    "CODEX_SEMANTIC_PROFILE_V4_ID",
    "CODEX_SEMANTIC_PROFILE_V5",
    "CODEX_SEMANTIC_PROFILE_V5_ID",
    "CODEX_SEMANTIC_PROFILE_V6",
    "CODEX_SEMANTIC_PROFILE_V6_ID",
    "CODEX_SEMANTIC_PROFILE_V7",
    "CODEX_SEMANTIC_PROFILE_V7_ID",
    "CODEX_SEMANTIC_PROFILE_V8",
    "CODEX_SEMANTIC_PROFILE_V8_ID",
    "CODEX_SEMANTIC_PROFILE_V9",
    "CODEX_SEMANTIC_PROFILE_V9_ID",
    "CODEX_SEMANTIC_PROFILE_V10",
    "CODEX_SEMANTIC_PROFILE_V10_ID",
    "CODEX_SEMANTIC_PROFILE_V11",
    "CODEX_SEMANTIC_PROFILE_V11_ID",
    "CODEX_SEMANTIC_PROFILE_V12",
    "CODEX_SEMANTIC_PROFILE_V12_ID",
    "CODEX_SEMANTIC_PROFILE_V13",
    "CODEX_SEMANTIC_PROFILE_V13_ID",
    "CODEX_SEMANTIC_PROFILE_V14",
    "CODEX_SEMANTIC_PROFILE_V14_ID",
    "CODEX_SEMANTIC_PROFILE_V15",
    "CODEX_SEMANTIC_PROFILE_V15_ID",
    "CODEX_SEMANTIC_PROFILE_V16",
    "CODEX_SEMANTIC_PROFILE_V16_ID",
    "CODEX_SEMANTIC_PROFILE_V17",
    "CODEX_SEMANTIC_PROFILE_V17_ID",
    "CODEX_SEMANTIC_PROFILE_V18",
    "CODEX_SEMANTIC_PROFILE_V18_ID",
    "CODEX_SEMANTIC_PROFILE_V19",
    "CODEX_SEMANTIC_PROFILE_V19_ID",
    "CODEX_SEMANTIC_PROFILE_V20",
    "CODEX_SEMANTIC_PROFILE_V20_ID",
    "CODEX_SEMANTIC_PROFILE_V21",
    "CODEX_SEMANTIC_PROFILE_V21_ID",
    "CODEX_SEMANTIC_PROFILE_V22",
    "CODEX_SEMANTIC_PROFILE_V22_ID",
    "CODEX_SEMANTIC_PROFILE_V23",
    "CODEX_SEMANTIC_PROFILE_V23_ID",
    "CODEX_SEMANTIC_PROFILE_V24",
    "CODEX_SEMANTIC_PROFILE_V24_ID",
    "CODEX_SEMANTIC_PROFILE_V25",
    "CODEX_SEMANTIC_PROFILE_V25_ID",
    "CODEX_SEMANTIC_PROFILE_V26",
    "CODEX_SEMANTIC_PROFILE_V26_ID",
    "CODEX_SEMANTIC_PROFILE_V27",
    "CODEX_SEMANTIC_PROFILE_V27_ID",
    "CODEX_SEMANTIC_PROFILE_V28",
    "CODEX_SEMANTIC_PROFILE_V28_ID",
    "CODEX_SEMANTIC_PROFILE_V29",
    "CODEX_SEMANTIC_PROFILE_V29_ID",
    "CODEX_SEMANTIC_PROFILE_V30",
    "CODEX_SEMANTIC_PROFILE_V30_ID",
    "CODEX_SEMANTIC_PROFILE_V31",
    "CODEX_SEMANTIC_PROFILE_V31_ID",
    "CODEX_SEMANTIC_PROFILE_V32",
    "CODEX_SEMANTIC_PROFILE_V32_ID",
    "CODEX_SEMANTIC_PROFILE_V33",
    "CODEX_SEMANTIC_PROFILE_V33_ID",
    "CODEX_SEMANTIC_PROFILE_V34",
    "CODEX_SEMANTIC_PROFILE_V34_ID",
    "CODEX_SEMANTIC_PROFILE_V35",
    "CODEX_SEMANTIC_PROFILE_V35_ID",
    "CODEX_SEMANTIC_PROFILE_V36",
    "CODEX_SEMANTIC_PROFILE_V36_ID",
    "CODEX_SEMANTIC_PROFILE_V37",
    "CODEX_SEMANTIC_PROFILE_V37_ID",
    "CODEX_SEMANTIC_PROFILE_V38",
    "CODEX_SEMANTIC_PROFILE_V38_ID",
    "CODEX_SEMANTIC_PROFILE_V39",
    "CODEX_SEMANTIC_PROFILE_V39_ID",
    "CODEX_SEMANTIC_PROFILE_V40",
    "CODEX_SEMANTIC_PROFILE_V40_ID",
    "CODEX_SEMANTIC_PROFILE_V41",
    "CODEX_SEMANTIC_PROFILE_V41_ID",
    "CODEX_SEMANTIC_PROFILE_V42",
    "CODEX_SEMANTIC_PROFILE_V42_ID",
    "CODEX_SEMANTIC_PROFILE_V43",
    "CODEX_SEMANTIC_PROFILE_V43_ID",
    "CODEX_SEMANTIC_PROFILE_V44",
    "CODEX_SEMANTIC_PROFILE_V44_ID",
    "CODEX_SEMANTIC_PROFILE_V45",
    "CODEX_SEMANTIC_PROFILE_V45_ID",
    "CODEX_SEMANTIC_PROFILE_V46",
    "CODEX_SEMANTIC_PROFILE_V46_ID",
    "CODEX_SEMANTIC_PROFILE_V47",
    "CODEX_SEMANTIC_PROFILE_V47_ID",
    "CODEX_SEMANTIC_PROFILE_V48",
    "CODEX_SEMANTIC_PROFILE_V48_ID",
    "CODEX_SEMANTIC_PROFILE_V50",
    "CODEX_SEMANTIC_PROFILE_V50_ID",
    "CODEX_SEMANTIC_PROFILE_V51",
    "CODEX_SEMANTIC_PROFILE_V51_ID",
    "CODEX_SEMANTIC_PROFILE_V52",
    "CODEX_SEMANTIC_PROFILE_V52_ID",
    "CODEX_SEMANTIC_PROFILE_V53",
    "CODEX_SEMANTIC_PROFILE_V53_ID",
    "CODEX_SEMANTIC_PROFILE_V54",
    "CODEX_SEMANTIC_PROFILE_V54_ID",
    "CODEX_SEMANTIC_PROFILE_V55",
    "CODEX_SEMANTIC_PROFILE_V55_ID",
    "CODEX_SEMANTIC_PROFILE_V56",
    "CODEX_SEMANTIC_PROFILE_V56_ID",
    "CODEX_SEMANTIC_PROFILE_V57_ID",
    "CODEX_SEMANTIC_PROFILE_V58",
    "CODEX_SEMANTIC_PROFILE_V58_ID",
    "CODEX_SEMANTIC_PROFILE_V59",
    "CODEX_SEMANTIC_PROFILE_V59_ID",
    "CODEX_SEMANTIC_PROFILE_V60",
    "CODEX_SEMANTIC_PROFILE_V60_ID",
    "CODEX_SEMANTIC_PROFILE_V61",
    "CODEX_SEMANTIC_PROFILE_V61_ID",
    "CODEX_SEMANTIC_PROFILE_V62",
    "CODEX_SEMANTIC_PROFILE_V62_ID",
    "CODEX_SEMANTIC_PROFILE_V63",
    "CODEX_SEMANTIC_PROFILE_V63_ID",
    "CODEX_SEMANTIC_PROFILE_V64",
    "CODEX_SEMANTIC_PROFILE_V64_ID",
    "CODEX_SEMANTIC_PROFILE_V65",
    "CODEX_SEMANTIC_PROFILE_V65_ID",
    "CODEX_SEMANTIC_PROFILE_V66",
    "CODEX_SEMANTIC_PROFILE_V66_ID",
    "CODEX_SEMANTIC_PROFILE_V67",
    "CODEX_SEMANTIC_PROFILE_V67_ID",
    "CODEX_SEMANTIC_PROFILE_V68",
    "CODEX_SEMANTIC_PROFILE_V68_ID",
    "CODEX_SEMANTIC_PROFILE_V69",
    "CODEX_SEMANTIC_PROFILE_V69_ID",
    "CODEX_SEMANTIC_PROFILE_V70",
    "CODEX_SEMANTIC_PROFILE_V70_ID",
    "CODEX_SEMANTIC_PROFILE_V71",
    "CODEX_SEMANTIC_PROFILE_V71_ID",
    "CODEX_SEMANTIC_PROFILE_V72",
    "CODEX_SEMANTIC_PROFILE_V72_ID",
    "CODEX_SEMANTIC_PROFILE_V73",
    "CODEX_SEMANTIC_PROFILE_V73_ID",
    "CODEX_SEMANTIC_PROFILE_V74",
    "CODEX_SEMANTIC_PROFILE_V74_ID",
    "CODEX_SEMANTIC_PROFILE_V75",
    "CODEX_SEMANTIC_PROFILE_V75_ID",
    "CODEX_SEMANTIC_PROFILE_V76",
    "CODEX_SEMANTIC_PROFILE_V76_ID",
    "CODEX_SEMANTIC_PROFILE_V77",
    "CODEX_SEMANTIC_PROFILE_V77_ID",
    "CODEX_SEMANTIC_PROFILE_V78",
    "CODEX_SEMANTIC_PROFILE_V78_ID",
    "CODEX_SEMANTIC_PROFILE_V79",
    "CODEX_SEMANTIC_PROFILE_V79_ID",
    "CODEX_SEMANTIC_PROFILE_V80",
    "CODEX_SEMANTIC_PROFILE_V80_ID",
    "CODEX_SEMANTIC_PROFILE_V81",
    "CODEX_SEMANTIC_PROFILE_V81_ID",
    "CODEX_SEMANTIC_PROFILE_V82",
    "CODEX_SEMANTIC_PROFILE_V82_ID",
    "CODEX_SEMANTIC_PROFILE_V83",
    "CODEX_SEMANTIC_PROFILE_V83_ID",
    "CODEX_SEMANTIC_PROFILE_V84",
    "CODEX_SEMANTIC_PROFILE_V84_ID",
    "CODEX_SEMANTIC_PROFILE_V85",
    "CODEX_SEMANTIC_PROFILE_V85_ID",
    "CODEX_SEMANTIC_PROFILE_V86",
    "CODEX_SEMANTIC_PROFILE_V86_ID",
    "CODEX_SEMANTIC_PROFILE_V87",
    "CODEX_SEMANTIC_PROFILE_V87_ID",
    "CONVERSATION_RESOLUTION_PROMPT_VERSION",
    "EVIDENCE_ASSESSMENT_PROMPT_V9_VERSION",
    "EVIDENCE_ASSESSMENT_PROMPT_V10_VERSION",
    "EVIDENCE_ASSESSMENT_PROMPT_V11_VERSION",
    "EVIDENCE_ASSESSMENT_PROMPT_V12_VERSION",
    "EVIDENCE_ASSESSMENT_PROMPT_V13_VERSION",
    "EVIDENCE_ASSESSMENT_PROMPT_VERSION",
    "OLLAMA_SEMANTIC_PROFILE",
    "OLLAMA_SEMANTIC_PROFILE_ID",
    "OLLAMA_SEMANTIC_PROFILE_V2",
    "OLLAMA_SEMANTIC_PROFILE_V2_ID",
    "OLLAMA_SEMANTIC_PROFILE_V4",
    "OLLAMA_SEMANTIC_PROFILE_V4_ID",
    "PREDECESSOR_CODEX_SEMANTIC_PROFILE",
    "PREDECESSOR_CODEX_SEMANTIC_PROFILE_ID",
    "PREDECESSOR_OLLAMA_SEMANTIC_PROFILE",
    "PREDECESSOR_OLLAMA_SEMANTIC_PROFILE_ID",
    "QUESTION_PLAN_PROMPT_V4_VERSION",
    "QUESTION_PLAN_PROMPT_V11_VERSION",
    "QUESTION_PLAN_PROMPT_V12_VERSION",
    "QUESTION_PLAN_PROMPT_V13_VERSION",
    "QUESTION_PLAN_PROMPT_V14_VERSION",
    "QUESTION_PLAN_PROMPT_V15_VERSION",
    "QUESTION_PLAN_PROMPT_V16_VERSION",
    "QUESTION_PLAN_PROMPT_V17_VERSION",
    "QUESTION_PLAN_PROMPT_V18_VERSION",
    "QUESTION_PLAN_PROMPT_V19_VERSION",
    "QUESTION_PLAN_PROMPT_V20_VERSION",
    "QUESTION_PLAN_PROMPT_V21_VERSION",
    "QUESTION_PLAN_PROMPT_VERSION",
    "WIKI_QUERY_RELATIONSHIP_PROMPT_VERSION",
    "SemanticPipelineProfile",
    "SemanticPipelineSession",
    "build_semantic_pipeline_session",
    "named_semantic_pipeline_profiles",
    "semantic_completed_call_envelope",
    "semantic_pipeline_profile_by_id",
    "semantic_task_registrations",
]
