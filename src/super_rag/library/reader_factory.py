"""Explicitly assemble a pinned semantic reader for the library application."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from super_rag.ingestion.components import ReconstructionRegistryProfile
from super_rag.retrieval.answer_pipeline import (
    ReaderVariant,
    SemanticRequirementGrounder,
)
from super_rag.runtime.budget import RequestBudget
from super_rag.runtime.integrated_profile import semantic_pipeline_integrated_profile
from super_rag.semantic.codex_cli import CodexClientAdmissionPolicy
from super_rag.semantic.profiles import (
    SemanticPipelineProfile,
    WriterInputPolicy,
    build_semantic_pipeline_session,
    semantic_pipeline_profile_by_id,
)
from super_rag.semantic.runtime import SemanticDisclosureAuthority

if TYPE_CHECKING:
    from super_rag.benchmarking.execution import CandidateProfile
    from super_rag.retrieval.citation_demand_router import CitationDemandRouter
    from super_rag.retrieval.post_draft_engine import PostDraftVerificationEngine
    from super_rag.retrieval.query_planning import QuestionRequirementPlanner
    from super_rag.retrieval.relation_scope_proof import RelationScopeProofAssessor
    from super_rag.retrieval.sufficiency import FollowUpProposer
    from super_rag.runtime.integrated_profile import IntegratedRagiProfile

ReaderBackend = Literal["codex-cli", "ollama"]
ALL_DIRECT_SUPPORT_PROMPT_VERSION = "ragi-requirement-all-direct-support.v1"
CONSERVATIVE_SOURCE_TRIAGE_PROMPT_VERSION = "ragi-requirement-conservative-source-triage.v1"
INDEPENDENT_SOURCE_ASSESSMENT_PROMPT_VERSION = "ragi-requirement-independent-source-assessment.v1"
CITATION_DEMAND_ROUTER_PROMPT_VERSION = "ragi-citation-demand-router.v1"
RELATION_SCOPE_PROOF_PROMPT_VERSION = "ragi-relation-scope-proof.v1"
POST_DRAFT_CLAIM_VERIFICATION_PROMPT_VERSION = "ragi-post-draft-source-assessment.v1"
POST_DRAFT_SOURCE_BATCH_VERIFICATION_PROMPT_VERSION = "ragi-post-draft-source-batch-assessment.v1"


@dataclass(frozen=True)
class ReaderAssembly:
    """Components and immutable provenance for one selected reader."""

    reader_variant: ReaderVariant
    semantic_requirement_grounder: SemanticRequirementGrounder | None
    integrated_profile: IntegratedRagiProfile
    question_requirement_planner: QuestionRequirementPlanner | None = None
    follow_up_proposer: FollowUpProposer | None = None
    citation_demand_router: CitationDemandRouter | None = None
    relation_scope_proof_assessor: RelationScopeProofAssessor | None = None
    post_draft_verification_engine: PostDraftVerificationEngine | None = None
    evaluation_only: bool = False
    candidate_id: str | None = None
    candidate_profile_digest: str | None = None
    request_budget: RequestBudget = field(default_factory=RequestBudget)
    semantic_pipeline_profile: SemanticPipelineProfile | None = None
    semantic_disclosure_authority: SemanticDisclosureAuthority | None = None
    semantic_provider_ready: bool | None = None
    semantic_provider_failure_code: str | None = None
    semantic_observed_client_digest: str | None = None
    application_runtime_profile_id: str | None = None
    application_runtime_profile_digest: str | None = None
    codex_client_admission_policy: CodexClientAdmissionPolicy = "exact-digest"
    writer_input_policy: WriterInputPolicy | None = None
    reconstruction_registry_profile: ReconstructionRegistryProfile = "reference.v1"
    codex_login_check: Callable[[bool], str | None] | None = field(
        default=None, compare=False, repr=False,
    )

    def provider_status(self, *, refresh: bool = False) -> tuple[bool | None, str | None]:
        """Keep binary admission separate from the current local sign-in state."""
        if self.semantic_provider_ready and self.codex_login_check is not None:
            failure = self.codex_login_check(refresh)
            return failure is None, failure
        return self.semantic_provider_ready, self.semantic_provider_failure_code


def build_reader_assembly(
    *,
    reader_variant: ReaderVariant,
    backend: ReaderBackend | None = None,
    candidate_registry_path: Path | None = None,
    candidate_id: str | None = None,
    evaluation_only: bool = False,
    enable_query_planning: bool = False,
    semantic_profile_id: str | None = None,
    codex_client_admission_policy: CodexClientAdmissionPolicy = "exact-digest",
    disclosure_authority: SemanticDisclosureAuthority | None = None,
    authorized_figure_document_raw_digests: frozenset[str] = frozenset(),
    maximum_figure_images_per_request: int = 3,
    writer_input_policy: WriterInputPolicy | None = None,
    defer_preflight: bool = False,
) -> ReaderAssembly:
    """Build either the deterministic reader or one exact pinned semantic reader."""

    if semantic_profile_id is not None:
        if (
            any(value is not None for value in (backend, candidate_registry_path, candidate_id))
            or enable_query_planning
        ):
            raise ValueError(
                "--semantic-profile cannot be combined with legacy reader component flags"
            )
        profile = semantic_pipeline_profile_by_id(semantic_profile_id)
        session = build_semantic_pipeline_session(
            profile,
            writer_input_policy=writer_input_policy,
            codex_client_admission_policy=codex_client_admission_policy,
            disclosure_authority=disclosure_authority,
            authorized_figure_document_raw_digests=authorized_figure_document_raw_digests,
            maximum_figure_images_per_request=maximum_figure_images_per_request,
        )
        readiness = None if defer_preflight else session.runtime.preflight()
        if readiness is not None and not readiness.ready:
            raise ValueError(
                "selected semantic provider is unavailable: "
                f"{readiness.failure_code or 'unknown_failure'}"
            )
        return ReaderAssembly(
            reader_variant=ReaderVariant.claim_plan,
            semantic_requirement_grounder=None,
            integrated_profile=semantic_pipeline_integrated_profile(profile.profile_id),
            request_budget=RequestBudget(total_ms=900_000, synthesis_reserve_ms=600_000),
            semantic_pipeline_profile=profile,
            semantic_disclosure_authority=disclosure_authority,
            semantic_provider_ready=readiness.ready if readiness is not None else False,
            semantic_observed_client_digest=readiness.observed_client_digest if readiness else None,
            codex_client_admission_policy=codex_client_admission_policy,
            writer_input_policy=writer_input_policy,
        )
    if writer_input_policy is not None:
        raise ValueError("writer input policy requires a semantic profile")
    if authorized_figure_document_raw_digests:
        raise ValueError("figure document authorization requires a semantic profile")
    if reader_variant == ReaderVariant.legacy and all(
        value is None for value in (backend, candidate_registry_path, candidate_id)
    ):
        from super_rag.runtime.integrated_profile import PRODUCTION_INTEGRATED_PROFILE

        return ReaderAssembly(
            reader_variant=reader_variant,
            semantic_requirement_grounder=None,
            integrated_profile=PRODUCTION_INTEGRATED_PROFILE,
        )

    # Load the evaluation and heuristic readers only when no semantic profile handles the request.
    from super_rag.benchmarking.codex_citation_demand_router import (
        CodexCliCitationDemandProposer,
    )
    from super_rag.benchmarking.codex_independent_source_grounder import (
        CodexCliIndependentSourceProposer,
    )
    from super_rag.benchmarking.codex_post_draft_batch_verifier import (
        CodexCliPostDraftBatchAssessor,
    )
    from super_rag.benchmarking.codex_post_draft_verifier import (
        CodexCliPostDraftClaimAssessor,
    )
    from super_rag.benchmarking.codex_relation_scope_proof import (
        CodexCliRelationScopeProofAssessor,
    )
    from super_rag.benchmarking.codex_requirement_grounder import (
        CodexCliRequirementProposer,
    )
    from super_rag.benchmarking.execution import candidate_profile_digest
    from super_rag.benchmarking.ollama_query_planner import OllamaQueryPlanningProposer
    from super_rag.benchmarking.ollama_requirement_grounder import OllamaRequirementProposer
    from super_rag.retrieval.citation_demand_router import CitationDemandRouter
    from super_rag.retrieval.independent_source_grounder import (
        IndependentSourceRequirementGrounder,
    )
    from super_rag.retrieval.post_draft_engine import PostDraftVerificationEngine
    from super_rag.retrieval.query_planning import (
        DeterministicRequirementFollowUpProposer,
        ValidatedQuestionRequirementPlanner,
    )
    from super_rag.retrieval.semantic_requirement_grounder import (
        SemanticRequirementProposer,
        SupportingEvidencePolicy,
        ValidatedSemanticRequirementGrounder,
    )
    from super_rag.runtime.integrated_profile import (
        POST_DRAFT_VERIFICATION_CANDIDATE_PROFILE,
        POST_DRAFT_VERIFICATION_CANDIDATE_PROFILE_V2,
        POST_DRAFT_VERIFICATION_CANDIDATE_PROFILE_V3,
        POST_DRAFT_VERIFICATION_CANDIDATE_PROFILE_V4,
        QUERY_PLANNED_REQUIREMENT_WAVE_PROFILE,
        SEMANTIC_READER_CANDIDATE_PROFILE,
    )

    if reader_variant == ReaderVariant.legacy:
        if any(value is None for value in (backend, candidate_registry_path, candidate_id)):
            raise ValueError("legacy reader cannot accept incomplete router configuration")
        assert backend is not None
        assert candidate_registry_path is not None
        assert candidate_id is not None
        candidate = _load_exact_candidate(candidate_registry_path, candidate_id)
        if candidate.model.provider != backend:
            raise ValueError("selected candidate model provider does not match reader backend")
        if candidate.prompt_version == CITATION_DEMAND_ROUTER_PROMPT_VERSION:
            if not evaluation_only:
                raise ValueError(
                    "citation demand router is evaluation-only until application dispatch is wired"
                )
            if backend != "codex-cli":
                raise ValueError("citation demand routing currently requires Codex CLI")
            return ReaderAssembly(
                reader_variant=reader_variant,
                semantic_requirement_grounder=None,
                citation_demand_router=CitationDemandRouter(
                    CodexCliCitationDemandProposer(candidate.model)
                ),
                evaluation_only=True,
                integrated_profile=SEMANTIC_READER_CANDIDATE_PROFILE,
                candidate_id=candidate.candidate_id,
                candidate_profile_digest=candidate_profile_digest(candidate),
                request_budget=RequestBudget(total_ms=120_000, synthesis_reserve_ms=10_000),
            )
        if candidate.prompt_version == RELATION_SCOPE_PROOF_PROMPT_VERSION:
            if not evaluation_only:
                raise ValueError(
                    "relation-scope proof is evaluation-only until application dispatch is wired"
                )
            if backend != "codex-cli":
                raise ValueError("relation-scope proof currently requires Codex CLI")
            return ReaderAssembly(
                reader_variant=reader_variant,
                semantic_requirement_grounder=None,
                relation_scope_proof_assessor=CodexCliRelationScopeProofAssessor(candidate.model),
                evaluation_only=True,
                integrated_profile=SEMANTIC_READER_CANDIDATE_PROFILE,
                candidate_id=candidate.candidate_id,
                candidate_profile_digest=candidate_profile_digest(candidate),
                request_budget=RequestBudget(total_ms=120_000, synthesis_reserve_ms=10_000),
            )
        raise ValueError("legacy reader candidate has no supported semantic component")
    if reader_variant != ReaderVariant.claim_plan:
        raise ValueError("only legacy and claim-plan readers are available in the application")
    if backend is None or candidate_registry_path is None or candidate_id is None:
        raise ValueError(
            "claim-plan reader requires backend, candidate registry, and candidate identifier"
        )
    candidate = _load_exact_candidate(candidate_registry_path, candidate_id)
    if candidate.model.provider != backend:
        raise ValueError("selected candidate model provider does not match reader backend")
    if enable_query_planning and backend != "ollama":
        raise ValueError("the initial query-planning candidate requires local Ollama")
    if candidate.prompt_version in {
        POST_DRAFT_CLAIM_VERIFICATION_PROMPT_VERSION,
        POST_DRAFT_SOURCE_BATCH_VERIFICATION_PROMPT_VERSION,
    }:
        if not evaluation_only:
            raise ValueError("post-draft claim verification is evaluation-only")
        if backend != "codex-cli":
            raise ValueError("post-draft claim verification currently requires Codex CLI")
        post_draft_assessor: CodexCliPostDraftClaimAssessor | CodexCliPostDraftBatchAssessor
        use_maximum_source_batch = False
        if candidate.prompt_version == POST_DRAFT_SOURCE_BATCH_VERIFICATION_PROMPT_VERSION:
            if candidate.implementation_version == (
                "ragi-post-draft-source-batched-verification.v1"
            ):
                post_draft_assessor = CodexCliPostDraftBatchAssessor(candidate.model)
                integrated_profile = POST_DRAFT_VERIFICATION_CANDIDATE_PROFILE_V3
            elif candidate.implementation_version == (
                "ragi-post-draft-source-batched-verification.v2"
            ):
                post_draft_assessor = CodexCliPostDraftBatchAssessor(
                    candidate.model,
                    maximum_batch_claims=64,
                )
                integrated_profile = POST_DRAFT_VERIFICATION_CANDIDATE_PROFILE_V4
                use_maximum_source_batch = True
            else:
                raise ValueError("post-draft source-batch implementation version is unsupported")
        else:
            if candidate.implementation_version not in {
                "ragi-post-draft-source-verification.v1",
                "ragi-post-draft-source-verification.v2",
            }:
                raise ValueError("post-draft candidate implementation version is unsupported")
            post_draft_assessor = CodexCliPostDraftClaimAssessor(candidate.model)
            integrated_profile = (
                POST_DRAFT_VERIFICATION_CANDIDATE_PROFILE_V2
                if candidate.implementation_version == "ragi-post-draft-source-verification.v2"
                else POST_DRAFT_VERIFICATION_CANDIDATE_PROFILE
            )
        post_draft_engine = (
            PostDraftVerificationEngine(
                post_draft_assessor,
                max_concurrency=candidate.concurrency,
                max_batch_claims=64,
            )
            if use_maximum_source_batch
            else PostDraftVerificationEngine(
                post_draft_assessor,
                max_concurrency=candidate.concurrency,
            )
        )
        return ReaderAssembly(
            reader_variant=reader_variant,
            semantic_requirement_grounder=ValidatedSemanticRequirementGrounder(
                CodexCliRequirementProposer(candidate.model)
            ),
            post_draft_verification_engine=post_draft_engine,
            evaluation_only=True,
            integrated_profile=integrated_profile,
            candidate_id=candidate.candidate_id,
            candidate_profile_digest=candidate_profile_digest(candidate),
            request_budget=RequestBudget(
                total_ms=600_000,
                synthesis_reserve_ms=300_000,
            ),
        )
    if candidate.prompt_version == INDEPENDENT_SOURCE_ASSESSMENT_PROMPT_VERSION:
        if backend != "codex-cli":
            raise ValueError("independent source assessment currently requires Codex CLI")
        independent_proposer = CodexCliIndependentSourceProposer(candidate.model)
        semantic_grounder: SemanticRequirementGrounder = IndependentSourceRequirementGrounder(
            independent_proposer
        )
        return ReaderAssembly(
            reader_variant=reader_variant,
            semantic_requirement_grounder=semantic_grounder,
            integrated_profile=SEMANTIC_READER_CANDIDATE_PROFILE,
            candidate_id=candidate.candidate_id,
            candidate_profile_digest=candidate_profile_digest(candidate),
            request_budget=RequestBudget(total_ms=120_000, synthesis_reserve_ms=10_000),
        )
    if candidate.prompt_version == ALL_DIRECT_SUPPORT_PROMPT_VERSION:
        supporting_evidence_policy = SupportingEvidencePolicy.all_direct_sources
    elif candidate.prompt_version == CONSERVATIVE_SOURCE_TRIAGE_PROMPT_VERSION:
        supporting_evidence_policy = SupportingEvidencePolicy.conservative_source_triage
    else:
        supporting_evidence_policy = SupportingEvidencePolicy.minimum_complete
    proposer: SemanticRequirementProposer
    if backend == "codex-cli":
        proposer = CodexCliRequirementProposer(
            candidate.model,
            supporting_evidence_policy=supporting_evidence_policy,
        )
    else:
        proposer = OllamaRequirementProposer(
            candidate.model,
            supporting_evidence_policy=supporting_evidence_policy,
        )
    return ReaderAssembly(
        reader_variant=reader_variant,
        semantic_requirement_grounder=ValidatedSemanticRequirementGrounder(proposer),
        question_requirement_planner=(
            ValidatedQuestionRequirementPlanner(OllamaQueryPlanningProposer(candidate.model))
            if enable_query_planning
            else None
        ),
        follow_up_proposer=(
            DeterministicRequirementFollowUpProposer() if enable_query_planning else None
        ),
        integrated_profile=(
            QUERY_PLANNED_REQUIREMENT_WAVE_PROFILE
            if enable_query_planning
            else SEMANTIC_READER_CANDIDATE_PROFILE
        ),
        candidate_id=candidate.candidate_id,
        candidate_profile_digest=candidate_profile_digest(candidate),
        request_budget=RequestBudget(total_ms=120_000, synthesis_reserve_ms=10_000),
    )


def _load_exact_candidate(path: Path, candidate_id: str) -> CandidateProfile:
    from super_rag.benchmarking.execution import load_candidate_registry

    registry_path = path.expanduser().absolute()
    if registry_path.is_symlink():
        raise ValueError("candidate registry cannot be a symbolic link")
    resolved = registry_path.resolve(strict=True)
    if not resolved.is_file():
        raise ValueError("candidate registry must be a regular file")
    registry = load_candidate_registry(resolved)
    matches = [item for item in registry.profiles if item.candidate_id == candidate_id]
    if len(matches) != 1:
        raise ValueError(f"candidate registry does not contain exactly one {candidate_id!r}")
    return matches[0]


__all__ = [
    "ALL_DIRECT_SUPPORT_PROMPT_VERSION",
    "CITATION_DEMAND_ROUTER_PROMPT_VERSION",
    "CONSERVATIVE_SOURCE_TRIAGE_PROMPT_VERSION",
    "INDEPENDENT_SOURCE_ASSESSMENT_PROMPT_VERSION",
    "POST_DRAFT_CLAIM_VERIFICATION_PROMPT_VERSION",
    "POST_DRAFT_SOURCE_BATCH_VERIFICATION_PROMPT_VERSION",
    "RELATION_SCOPE_PROOF_PROMPT_VERSION",
    "ReaderAssembly",
    "ReaderBackend",
    "build_reader_assembly",
]
