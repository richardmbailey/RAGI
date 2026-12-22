"""Bounded source-isolated execution of post-draft claim verification."""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from threading import Event, Lock
from typing import Protocol, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.contracts.answer import AnswerBinding
from super_rag.retrieval.contracts.base import SHA256_PATTERN, canonical_digest
from super_rag.retrieval.contracts.requirements import AnswerRequirement
from super_rag.retrieval.post_draft_verification import (
    POST_DRAFT_MAX_BATCH_CLAIMS,
    POST_DRAFT_MAX_CLAIMS,
    ClosedDraftAtomicClaim,
    ClosedSourceLocalDraftClaimAssessment,
    DraftClaimExtraction,
    PostDraftClaimResolutionReport,
    PostDraftPrunedAnswer,
    PostDraftSurvivalPolicy,
    SourceLocalDraftClaimAssessmentBatchProposal,
    SourceLocalDraftClaimAssessmentProposal,
    close_source_local_draft_assessment,
    close_source_local_draft_assessment_batch,
    draft_requirements_digest,
    extract_binding_sentence_claims,
    material_claim_text,
    prune_post_draft_answer,
    reduce_source_local_draft_assessments,
)
from super_rag.retrieval.semantic_control import SemanticGroundingControl
from super_rag.retrieval.source_bound_spans import SourceBoundEvidenceSpan, segment_source_text

POST_DRAFT_VERIFICATION_ENGINE_VERSION = "post-draft-verification-engine.v1"
POST_DRAFT_VERIFICATION_ENGINE_VERSION_V2 = "post-draft-verification-engine.v2"
_SUPPORTED_ENGINE_VERSIONS = {
    POST_DRAFT_VERIFICATION_ENGINE_VERSION,
    POST_DRAFT_VERIFICATION_ENGINE_VERSION_V2,
}


class SourceLocalDraftClaimAssessor(Protocol):
    """Reentrant assessor with no semantic memory between source-local calls."""

    source_isolated_reentrant: bool

    def assess_source(
        self,
        *,
        claim: ClosedDraftAtomicClaim,
        assessment_text: str,
        requirements: tuple[AnswerRequirement, ...],
        evidence_id: str,
        source_text: str,
        spans: tuple[SourceBoundEvidenceSpan, ...],
        control: SemanticGroundingControl,
    ) -> SourceLocalDraftClaimAssessmentProposal: ...


class SourceLocalDraftClaimBatchAssessor(Protocol):
    """Reentrant assessor that evaluates an ordered claim batch against one source."""

    source_isolated_reentrant: bool
    source_batch_isolated_reentrant: bool

    def assess_source_batch(
        self,
        *,
        claims: tuple[ClosedDraftAtomicClaim, ...],
        assessment_texts: tuple[str, ...],
        requirements_by_claim: tuple[tuple[AnswerRequirement, ...], ...],
        evidence_id: str,
        source_text: str,
        spans: tuple[SourceBoundEvidenceSpan, ...],
        control: SemanticGroundingControl,
    ) -> (
        SourceLocalDraftClaimAssessmentBatchProposal
        | SourceLocalDraftClaimBatchExecutionResult
    ): ...


class SourceLocalDraftClaimBatchExecutionResult(BaseModel):
    """Immutable request-local provider accounting for one source batch."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    proposal: SourceLocalDraftClaimAssessmentBatchProposal
    provider_model_call_count: int = Field(ge=1, le=1_000)
    provider_attempt_count: int = Field(ge=1, le=2_000)

    @model_validator(mode="after")
    def _attempts_cover_calls(self) -> SourceLocalDraftClaimBatchExecutionResult:
        if self.provider_attempt_count < self.provider_model_call_count:
            raise ValueError("provider attempts cannot be fewer than provider model calls")
        return self


class PostDraftVerificationArtifacts(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    engine_version: str = Field(min_length=1, max_length=200)
    assessor_identity: str = Field(min_length=1, max_length=300)
    requirements: tuple[AnswerRequirement, ...] = Field(min_length=1, max_length=500)
    policy: PostDraftSurvivalPolicy
    extraction: DraftClaimExtraction
    assessments: tuple[ClosedSourceLocalDraftClaimAssessment, ...] = Field(
        min_length=1,
        max_length=500_000,
    )
    resolution_report: PostDraftClaimResolutionReport
    pruned_answer: PostDraftPrunedAnswer
    artifact_digest: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _artifact_is_closed(self) -> PostDraftVerificationArtifacts:
        if self.engine_version not in _SUPPORTED_ENGINE_VERSIONS:
            raise ValueError("unsupported post-draft verification engine version")
        requirement_ids = [item.requirement_id for item in self.requirements]
        if len(requirement_ids) != len(set(requirement_ids)):
            raise ValueError("post-draft artifact requirements contain duplicates")
        material_ids = {item.requirement_id for item in self.requirements if item.material}
        policy_ids = set(
            self.policy.mandatory_requirement_ids + self.policy.optional_requirement_ids
        )
        if policy_ids != material_ids:
            raise ValueError("post-draft policy must partition every material requirement")
        requirements_by_id = {item.requirement_id: item for item in self.requirements}
        claim_ids = [item.claim_id for item in self.extraction.claims]
        if len(claim_ids) != len(set(claim_ids)):
            raise ValueError("post-draft artifact extraction contains duplicate claims")
        if any(
            not set(claim.requirement_ids).issubset(requirements_by_id)
            for claim in self.extraction.claims
        ):
            raise ValueError("post-draft artifact claim references an unknown requirement")
        if self.resolution_report.extraction_digest != self.extraction.extraction_digest:
            raise ValueError("post-draft resolution is bound to another extraction")
        if (
            self.pruned_answer.decision.resolution_report_digest
            != self.resolution_report.report_digest
        ):
            raise ValueError("post-draft pruning is bound to another resolution report")
        expected_pairs = {
            (claim.claim_id, evidence_id)
            for claim in self.extraction.claims
            for evidence_id in self.resolution_report.expected_evidence_ids
        }
        actual_pairs = {
            (item.proposal.claim_id, item.proposal.evidence_id)
            for item in self.assessments
        }
        if len(actual_pairs) != len(self.assessments) or actual_pairs != expected_pairs:
            raise ValueError("post-draft artifact assessments do not close its claim-source matrix")
        if self.engine_version == POST_DRAFT_VERIFICATION_ENGINE_VERSION_V2:
            expected_order = tuple(
                (claim.claim_id, evidence_id)
                for claim in self.extraction.claims
                for evidence_id in self.resolution_report.expected_evidence_ids
            )
            actual_order = tuple(
                (item.proposal.claim_id, item.proposal.evidence_id)
                for item in self.assessments
            )
            if actual_order != expected_order:
                raise ValueError(
                    "post-draft v2 assessments are not in canonical claim-source order"
                )
        claims_by_id = {item.claim_id: item for item in self.extraction.claims}
        assessment_by_pair = {
            (item.proposal.claim_id, item.proposal.evidence_id): item
            for item in self.assessments
        }
        for assessment in self.assessments:
            claim = claims_by_id[assessment.proposal.claim_id]
            bound_requirements = tuple(
                requirements_by_id[requirement_id]
                for requirement_id in claim.requirement_ids
            )
            if assessment.proposal.requirements_digest != draft_requirements_digest(
                bound_requirements
            ):
                raise ValueError("post-draft artifact assessment requirements differ")
        resolutions_by_id = {
            item.claim_id: item for item in self.resolution_report.resolutions
        }
        if set(resolutions_by_id) != set(claim_ids):
            raise ValueError("post-draft artifact resolutions do not cover every claim")
        for claim in self.extraction.claims:
            expected_assessment_digests = tuple(
                assessment_by_pair[(claim.claim_id, evidence_id)].assessment_digest
                for evidence_id in self.resolution_report.expected_evidence_ids
            )
            if resolutions_by_id[claim.claim_id].assessment_digests != (
                expected_assessment_digests
            ):
                raise ValueError("post-draft artifact resolution assessments differ")
        if self.pruned_answer.decision.policy_digest != canonical_digest(
            self.policy.model_dump(mode="json")
        ):
            raise ValueError("post-draft pruning is bound to another survival policy")
        if self.artifact_digest != _verification_artifact_digest(self):
            raise ValueError("post-draft verification artifact digest differs")
        return self


class PostDraftVerificationEngine:
    """Execute every claim-source assessment and deterministically close the result."""

    def __init__(
        self,
        assessor: SourceLocalDraftClaimAssessor | SourceLocalDraftClaimBatchAssessor,
        *,
        max_claims: int = POST_DRAFT_MAX_CLAIMS,
        max_sources: int = 100,
        max_concurrency: int = 4,
        max_batch_claims: int = POST_DRAFT_MAX_BATCH_CLAIMS,
    ) -> None:
        if not 1 <= max_claims <= POST_DRAFT_MAX_CLAIMS:
            raise ValueError("post-draft claim budget must fit the artifact contract")
        if max_sources < 1:
            raise ValueError("post-draft source budget must be positive")
        if max_concurrency < 1 or max_concurrency > 8:
            raise ValueError("post-draft concurrency must be between one and eight")
        if not 1 <= max_batch_claims <= POST_DRAFT_MAX_BATCH_CLAIMS:
            raise ValueError("post-draft batch claim budget must be between one and 64")
        if getattr(assessor, "source_isolated_reentrant", False) is not True:
            raise ValueError("post-draft assessor must attest stateless reentrant isolation")
        has_pairwise = callable(getattr(assessor, "assess_source", None))
        batch_method_present = callable(getattr(assessor, "assess_source_batch", None))
        has_batch = (
            batch_method_present
            and getattr(assessor, "source_batch_isolated_reentrant", False) is True
        )
        if not has_pairwise and not has_batch:
            if batch_method_present:
                raise ValueError(
                    "post-draft batch assessor must attest batch-isolated reentrant execution"
                )
            raise ValueError("post-draft assessor must provide a source assessment method")
        assessor_identity = getattr(assessor, "assessor_identity", "")
        if not isinstance(assessor_identity, str) or not assessor_identity.strip():
            assessor_identity = (
                f"fixture-or-local:{type(assessor).__module__}.{type(assessor).__qualname__}"
            )
        if len(assessor_identity) > 300:
            raise ValueError("post-draft assessor identity is too long")
        self.assessor = assessor
        self.assessor_identity = assessor_identity
        self.max_claims = max_claims
        self.max_sources = max_sources
        self.max_concurrency = max_concurrency
        self.max_batch_claims = max_batch_claims
        self.batch_mode = has_batch
        self.call_count = 0
        self.last_diagnostics: dict[str, object] = {}
        self._call_count_lock = Lock()

    def verify(
        self,
        *,
        binding: AnswerBinding,
        requirements: tuple[AnswerRequirement, ...],
        source_text_by_evidence_id: Mapping[str, str],
        citation_label_by_evidence_id: Mapping[str, str],
        policy: PostDraftSurvivalPolicy,
        control: SemanticGroundingControl,
    ) -> PostDraftVerificationArtifacts:
        control.raise_if_stopped()
        requirement_ids = tuple(item.requirement_id for item in requirements)
        if not requirement_ids or len(requirement_ids) != len(set(requirement_ids)):
            raise ValueError("post-draft requirements must be non-empty and unique")
        material_ids = {item.requirement_id for item in requirements if item.material}
        policy_ids = set(
            policy.mandatory_requirement_ids + policy.optional_requirement_ids
        )
        if policy_ids != material_ids:
            raise ValueError("post-draft policy must partition every material requirement")
        extraction = extract_binding_sentence_claims(
            binding=binding,
            available_requirement_ids=requirement_ids,
        )
        if len(extraction.claims) > self.max_claims:
            raise ValueError("post-draft verification exceeds its claim budget")
        sources = tuple(sorted(source_text_by_evidence_id.items()))
        if not sources:
            raise ValueError("post-draft verification requires source evidence")
        if len(sources) > self.max_sources:
            raise ValueError("post-draft verification exceeds its source budget")
        if set(citation_label_by_evidence_id) != {item[0] for item in sources}:
            raise ValueError("citation labels must cover exactly the assessed evidence sources")
        citation_labels = tuple(
            citation_label_by_evidence_id[evidence_id] for evidence_id, _text in sources
        )
        assessment_text_by_claim_id = {
            claim.claim_id: material_claim_text(
                claim.text,
                citation_labels=citation_labels,
            )
            for claim in extraction.claims
        }
        requirements_by_claim_id = {
            claim.claim_id: tuple(
                item for item in requirements if item.requirement_id in claim.requirement_ids
            )
            for claim in extraction.claims
        }
        batch_count_per_source = (
            (len(extraction.claims) + self.max_batch_claims - 1)
            // self.max_batch_claims
        )
        expected_source_batches = (
            batch_count_per_source * len(sources)
            if self.batch_mode
            else len(extraction.claims) * len(sources)
        )
        expected_pairs = len(extraction.claims) * len(sources)
        engine_version = (
            POST_DRAFT_VERIFICATION_ENGINE_VERSION_V2
            if self.batch_mode
            else POST_DRAFT_VERIFICATION_ENGINE_VERSION
        )
        calls_before = self.call_count
        provider_model_call_count: int | None = None
        provider_attempt_count: int | None = None
        try:
            if self.batch_mode:
                (
                    assessments,
                    provider_model_call_count,
                    provider_attempt_count,
                ) = self._assess_all_batched(
                    extraction=extraction,
                    sources=sources,
                    assessment_text_by_claim_id=assessment_text_by_claim_id,
                    requirements_by_claim_id=requirements_by_claim_id,
                    control=control,
                )
            else:
                assessments = self._assess_all_pairwise(
                    extraction=extraction,
                    sources=sources,
                    assessment_text_by_claim_id=assessment_text_by_claim_id,
                    requirements_by_claim_id=requirements_by_claim_id,
                    control=control,
                )
                provider_model_call_count = self.call_count - calls_before
                provider_attempt_count = provider_model_call_count
            report = reduce_source_local_draft_assessments(
                extraction=extraction,
                assessments=assessments,
                expected_evidence_ids=tuple(item[0] for item in sources),
            )
            pruned = prune_post_draft_answer(
                binding=binding,
                extraction=extraction,
                resolution_report=report,
                policy=policy,
                citation_label_by_evidence_id=citation_label_by_evidence_id,
            )
        except Exception as exc:
            if not self.batch_mode and provider_model_call_count is None:
                provider_model_call_count = self.call_count - calls_before
                provider_attempt_count = provider_model_call_count
            self.last_diagnostics = {
                "engine_version": engine_version,
                "status": "failed",
                "failure_type": type(exc).__name__,
                "execution_mode": "source_batch" if self.batch_mode else "claim_source",
                "source_batch_count": None if self.batch_mode else 0,
                "expected_source_batch_count": (
                    expected_source_batches if self.batch_mode else 0
                ),
                "source_batch_counts_complete": not self.batch_mode,
                "provider_model_call_count": provider_model_call_count,
                "provider_attempt_count": provider_attempt_count,
                "model_call_count": provider_model_call_count,
                "expected_model_call_count": (
                    expected_source_batches if not self.batch_mode else None
                ),
                "provider_counts_complete": False,
                "assessment_pair_count": 0,
                "expected_assessment_pair_count": expected_pairs,
            }
            raise
        payload = {
            "engine_version": engine_version,
            "assessor_identity": self.assessor_identity,
            "requirements": [item.model_dump(mode="json") for item in requirements],
            "policy": policy.model_dump(mode="json"),
            "extraction": extraction.model_dump(mode="json"),
            "assessments": [item.model_dump(mode="json") for item in assessments],
            "resolution_report": report.model_dump(mode="json"),
            "pruned_answer": pruned.model_dump(mode="json"),
        }
        artifact = PostDraftVerificationArtifacts(
            engine_version=engine_version,
            assessor_identity=self.assessor_identity,
            requirements=requirements,
            policy=policy,
            extraction=extraction,
            assessments=assessments,
            resolution_report=report,
            pruned_answer=pruned,
            artifact_digest=canonical_digest(payload),
        )
        self.last_diagnostics = {
            "engine_version": engine_version,
            "status": "completed",
            "execution_mode": "source_batch" if self.batch_mode else "claim_source",
            "claim_count": len(extraction.claims),
            "source_count": len(sources),
            "source_batch_count": expected_source_batches if self.batch_mode else 0,
            "expected_source_batch_count": (
                expected_source_batches if self.batch_mode else 0
            ),
            "batch_claim_limit": self.max_batch_claims if self.batch_mode else 1,
            "source_batch_counts_complete": True,
            "model_call_count": provider_model_call_count,
            "expected_model_call_count": (
                expected_source_batches if not self.batch_mode else None
            ),
            "provider_model_call_count": provider_model_call_count,
            "provider_attempt_count": provider_attempt_count,
            "provider_counts_complete": True,
            "assessment_pair_count": expected_pairs,
            "maximum_concurrency": min(self.max_concurrency, expected_source_batches),
            "outcome": pruned.decision.outcome.value,
        }
        return artifact

    def _assess_all_pairwise(
        self,
        *,
        extraction: DraftClaimExtraction,
        sources: tuple[tuple[str, str], ...],
        assessment_text_by_claim_id: Mapping[str, str],
        requirements_by_claim_id: Mapping[str, tuple[AnswerRequirement, ...]],
        control: SemanticGroundingControl,
    ) -> tuple[ClosedSourceLocalDraftClaimAssessment, ...]:
        work = tuple(
            (claim, evidence_id, source_text)
            for claim in extraction.claims
            for evidence_id, source_text in sources
        )
        internal_cancel = Event()

        def assess(
            item: tuple[ClosedDraftAtomicClaim, str, str],
        ) -> ClosedSourceLocalDraftClaimAssessment:
            claim, evidence_id, source_text = item
            assessment_text = assessment_text_by_claim_id[claim.claim_id]
            requirements = requirements_by_claim_id[claim.claim_id]
            child_control = SemanticGroundingControl(
                deadline_ns=control.deadline_ns,
                cancel_requested=lambda: (
                    internal_cancel.is_set() or control.cancel_requested()
                ),
            )
            child_control.raise_if_stopped()
            spans = segment_source_text(evidence_id=evidence_id, source_text=source_text)
            with self._call_count_lock:
                self.call_count += 1
            assessor = cast(SourceLocalDraftClaimAssessor, self.assessor)
            proposal = assessor.assess_source(
                claim=claim,
                assessment_text=assessment_text,
                requirements=requirements,
                evidence_id=evidence_id,
                source_text=source_text,
                spans=spans,
                control=child_control,
            )
            child_control.raise_if_stopped()
            return close_source_local_draft_assessment(
                claim=claim,
                evidence_id=evidence_id,
                source_text=source_text,
                proposal=proposal,
                requirements=requirements,
                assessment_text=assessment_text,
            )

        results: list[ClosedSourceLocalDraftClaimAssessment | None] = [None] * len(work)
        executor = ThreadPoolExecutor(
            max_workers=min(self.max_concurrency, len(work)),
            thread_name_prefix="ragi-post-draft",
        )
        futures: dict[Future[ClosedSourceLocalDraftClaimAssessment], int] = {
            executor.submit(assess, item): index for index, item in enumerate(work)
        }
        pending = set(futures)
        try:
            while pending:
                control.raise_if_stopped()
                completed, pending = wait(
                    pending,
                    timeout=min(0.05, control.remaining_seconds()),
                    return_when=FIRST_COMPLETED,
                )
                if not completed:
                    control.raise_if_stopped()
                    continue
                for future in completed:
                    results[futures[future]] = future.result()
        except Exception:
            internal_cancel.set()
            for future in futures:
                future.cancel()
            executor.shutdown(wait=False, cancel_futures=True)
            raise
        executor.shutdown(wait=True)
        if any(item is None for item in results):
            raise RuntimeError("post-draft assessment ended without every claim-source result")
        return tuple(item for item in results if item is not None)

    def _assess_all_batched(
        self,
        *,
        extraction: DraftClaimExtraction,
        sources: tuple[tuple[str, str], ...],
        assessment_text_by_claim_id: Mapping[str, str],
        requirements_by_claim_id: Mapping[str, tuple[AnswerRequirement, ...]],
        control: SemanticGroundingControl,
    ) -> tuple[tuple[ClosedSourceLocalDraftClaimAssessment, ...], int, int]:
        claim_batches = tuple(
            extraction.claims[start : start + self.max_batch_claims]
            for start in range(0, len(extraction.claims), self.max_batch_claims)
        )
        work = tuple(
            (claims, evidence_id, source_text)
            for evidence_id, source_text in sources
            for claims in claim_batches
        )
        internal_cancel = Event()

        def assess_batch(
            item: tuple[tuple[ClosedDraftAtomicClaim, ...], str, str],
        ) -> tuple[tuple[ClosedSourceLocalDraftClaimAssessment, ...], int, int]:
            claims, evidence_id, source_text = item
            assessment_texts = tuple(
                assessment_text_by_claim_id[claim.claim_id] for claim in claims
            )
            requirements_by_claim = tuple(
                requirements_by_claim_id[claim.claim_id] for claim in claims
            )
            child_control = SemanticGroundingControl(
                deadline_ns=control.deadline_ns,
                cancel_requested=lambda: (
                    internal_cancel.is_set() or control.cancel_requested()
                ),
            )
            child_control.raise_if_stopped()
            spans = segment_source_text(evidence_id=evidence_id, source_text=source_text)
            with self._call_count_lock:
                self.call_count += 1
            assessor = cast(SourceLocalDraftClaimBatchAssessor, self.assessor)
            result = assessor.assess_source_batch(
                claims=claims,
                assessment_texts=assessment_texts,
                requirements_by_claim=requirements_by_claim,
                evidence_id=evidence_id,
                source_text=source_text,
                spans=spans,
                control=child_control,
            )
            if isinstance(result, SourceLocalDraftClaimBatchExecutionResult):
                proposal = result.proposal
                provider_model_calls = result.provider_model_call_count
                provider_attempts = result.provider_attempt_count
            else:
                proposal = result
                provider_model_calls = 1
                provider_attempts = 1
            child_control.raise_if_stopped()
            closed = close_source_local_draft_assessment_batch(
                claims=claims,
                assessment_texts=assessment_texts,
                requirements_by_claim=requirements_by_claim,
                evidence_id=evidence_id,
                source_text=source_text,
                proposal=proposal,
            )
            return closed.assessments, provider_model_calls, provider_attempts

        results: list[
            tuple[tuple[ClosedSourceLocalDraftClaimAssessment, ...], int, int] | None
        ] = [None] * len(work)
        executor = ThreadPoolExecutor(
            max_workers=min(self.max_concurrency, len(work)),
            thread_name_prefix="ragi-post-draft-batch",
        )
        futures: dict[
            Future[
                tuple[tuple[ClosedSourceLocalDraftClaimAssessment, ...], int, int]
            ],
            int,
        ] = {
            executor.submit(assess_batch, item): index
            for index, item in enumerate(work)
        }
        pending = set(futures)
        try:
            while pending:
                control.raise_if_stopped()
                completed, pending = wait(
                    pending,
                    timeout=min(0.05, control.remaining_seconds()),
                    return_when=FIRST_COMPLETED,
                )
                if not completed:
                    control.raise_if_stopped()
                    continue
                for future in completed:
                    results[futures[future]] = future.result()
        except Exception:
            internal_cancel.set()
            for future in futures:
                future.cancel()
            executor.shutdown(wait=False, cancel_futures=True)
            raise
        executor.shutdown(wait=True)
        if any(item is None for item in results):
            raise RuntimeError("post-draft batch assessment ended without every source result")

        assessment_by_pair: dict[
            tuple[str, str], ClosedSourceLocalDraftClaimAssessment
        ] = {}
        provider_model_call_count = 0
        provider_attempt_count = 0
        for result in results:
            if result is None:
                continue
            batch, batch_model_calls, batch_attempts = result
            provider_model_call_count += batch_model_calls
            provider_attempt_count += batch_attempts
            for assessment in batch:
                pair = (
                    assessment.proposal.claim_id,
                    assessment.proposal.evidence_id,
                )
                if pair in assessment_by_pair:
                    raise RuntimeError("post-draft batch returned a duplicate claim-source pair")
                assessment_by_pair[pair] = assessment
        expected_order = tuple(
            (claim.claim_id, evidence_id)
            for claim in extraction.claims
            for evidence_id, _source_text in sources
        )
        if set(assessment_by_pair) != set(expected_order):
            raise RuntimeError("post-draft batches did not close every claim-source pair")
        return (
            tuple(assessment_by_pair[pair] for pair in expected_order),
            provider_model_call_count,
            provider_attempt_count,
        )


def _verification_artifact_digest(artifact: PostDraftVerificationArtifacts) -> str:
    return canonical_digest(artifact.model_dump(mode="json", exclude={"artifact_digest"}))


__all__ = [
    "POST_DRAFT_VERIFICATION_ENGINE_VERSION",
    "POST_DRAFT_VERIFICATION_ENGINE_VERSION_V2",
    "PostDraftVerificationArtifacts",
    "PostDraftVerificationEngine",
    "SourceLocalDraftClaimAssessor",
    "SourceLocalDraftClaimBatchAssessor",
    "SourceLocalDraftClaimBatchExecutionResult",
]
