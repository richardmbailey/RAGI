from __future__ import annotations

import json
import re
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from super_rag.library.workflow import DocumentLibraryApplication
from super_rag.retrieval.admission import SourcePolicyRecord
from super_rag.retrieval.answer_detail import AdaptiveContextMode, AnswerDetailPreference
from super_rag.retrieval.answer_pipeline import ReaderVariant
from super_rag.retrieval.contracts import (
    AnswerRequirement,
    CitationDecision,
    DocumentRetrievalScope,
    ExtractionAssurance,
    GenerationRef,
    PlanHop,
    QuestionRequirementPlan,
    ReasoningPlan,
    RequirementKind,
    RetrievalObligation,
    RetrievalObligationMateriality,
    SourceLeafRef,
    TerminalOutcomeKind,
    canonical_digest,
    text_digest,
)
from super_rag.retrieval.contracts.requirements import (
    AnswerRequirementPlanning,
    RequirementOrigin,
    RequirementTaskRole,
)
from super_rag.retrieval.query_planning import (
    SEMANTIC_QUESTION_PLANNING_COMPILER_V4_VERSION,
    StructureDiscoveryRecord,
    StructureRecordKind,
    retrieval_query_plan_from_requirements,
)
from super_rag.retrieval.semantic_answer_slice import (
    CheckpointRecoveryAction,
    CheckpointRecoveryFailureCategory,
    CheckpointRecoveryStage,
    SemanticAnswerDraftUnit,
    SemanticAnswerRequirement,
    SemanticAnswerSlice,
    SemanticAnswerSliceEvidence,
    SemanticClaimAndDraftProposal,
    SemanticClaimExtractionProposal,
    SemanticClaimProposal,
    SemanticUsefulnessRequirementFinding,
    SemanticUsefulnessReviewProposal,
    _merge_source_closed_claims,
)
from super_rag.retrieval.semantic_capabilities import (
    AdaptiveSemanticObligationQuestionPlanProposal,
    ConciseSemanticQuestionPlanProposal,
    ConciseSemanticQuestionRequirementProposal,
    ConciseSemanticRetrievalObligationProposal,
    SemanticEvidenceAssessor,
    SemanticFollowUpProposal,
    SemanticFollowUpProposer,
    SemanticObligationEvidenceAssessmentProposal,
    SemanticQuestionPlanner,
    SemanticQuestionPlanProposal,
    SemanticQuestionRequirementProposal,
    _question_plan_prompt,
)
from super_rag.retrieval.sufficiency import (
    AnswerabilityIssue,
    AnswerDisposition,
    CoverageReport,
    EvidenceRequirement,
    FollowUpProposal,
    RequirementCoverage,
    RequirementCoverageState,
    SemanticObligationCoverageFinding,
    SemanticRequirementCoverageFinding,
    SemanticRequirementCoverageState,
    SemanticSufficiencyProposal,
    SufficiencyDecision,
    SufficiencyStatus,
)
from super_rag.runner import RetrievalObservation
from super_rag.runtime.budget import BudgetLedger, RequestBudget
from super_rag.runtime.executor import (
    CancellationToken,
    DeterministicRequestRunner,
    RunnerRequest,
    _coverage_with_semantic_retrieval_gaps,
)
from super_rag.runtime.progress import (
    QuestionProgressStage,
    QuestionProgressStatus,
    QuestionProgressUpdate,
)
from super_rag.semantic.contracts import (
    ModelExecutionIdentity,
    SemanticLocality,
    SemanticProviderKind,
    SemanticTaskBinding,
    SemanticTaskKind,
    SemanticWorkloadLimits,
)
from super_rag.semantic.profiles import (
    CODEX_SEMANTIC_PROFILE,
    CODEX_SEMANTIC_PROFILE_V2,
    CODEX_SEMANTIC_PROFILE_V4,
    CODEX_SEMANTIC_PROFILE_V9,
    CODEX_SEMANTIC_PROFILE_V13,
    CODEX_SEMANTIC_PROFILE_V22,
    CODEX_SEMANTIC_PROFILE_V23,
    CODEX_SEMANTIC_PROFILE_V24,
    CODEX_SEMANTIC_PROFILE_V25,
    CODEX_SEMANTIC_PROFILE_V26,
    CODEX_SEMANTIC_PROFILE_V27,
    CODEX_SEMANTIC_PROFILE_V28,
    CODEX_SEMANTIC_PROFILE_V29,
    CODEX_SEMANTIC_PROFILE_V32,
    CODEX_SEMANTIC_PROFILE_V56,
    CODEX_SEMANTIC_PROFILE_V58,
    CODEX_SEMANTIC_PROFILE_V59,
    CODEX_SEMANTIC_PROFILE_V60,
    CODEX_SEMANTIC_PROFILE_V62,
    CODEX_SEMANTIC_PROFILE_V62_ID,
    CODEX_SEMANTIC_PROFILE_V76_ID,
    PREDECESSOR_CODEX_SEMANTIC_PROFILE,
    SemanticPipelineProfile,
    SemanticPipelineSession,
    semantic_pipeline_profile_by_id,
    semantic_task_registrations,
)
from super_rag.semantic.providers import (
    SemanticProviderReadiness,
    SemanticProviderResponse,
    SemanticProviderTimeoutError,
    SemanticProviderUnavailableError,
    SemanticProviderUsage,
)
from super_rag.semantic.runtime import (
    InMemorySemanticCallRecordSink,
    SemanticBudgetReserveDecision,
    SemanticInvalidOutputError,
    SemanticInvocation,
    SemanticRuntime,
    SemanticRuntimeBudget,
    SemanticTaskRegistration,
)
from super_rag.semantic.testing import StubSemanticProvider, StubSemanticResponse
from super_rag.wiki.admission import WikiRetentionPolicy, admit_verified_answer
from super_rag.wiki.contracts import WikiAdmissionStatus


class _RuntimeAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    answer: str


class _UnavailableAfterResponsesProvider(StubSemanticProvider):
    def __init__(self, *, failure_after: int, **kwargs):  # type: ignore[no-untyped-def]
        super().__init__(**kwargs)
        self.failure_after = failure_after

    def invoke(self, **kwargs):  # type: ignore[no-untyped-def]
        if self.invocation_count >= self.failure_after:
            raise SemanticProviderUnavailableError(
                "phase-0 fixture provider became unavailable"
            )
        return super().invoke(**kwargs)


def test_source_closed_claim_repairs_are_unioned_and_realiased_without_semantics() -> None:
    first = SemanticClaimProposal(
        claim_alias="C1",
        text="The first subject cannot move.",
        exact_quote="The first subject cannot move.",
        evidence_aliases=("E1",),
        requirement_aliases=("R1",),
        claim_type="fact",
    )
    second = SemanticClaimProposal(
        claim_alias="C1",
        text="The second subject may relocate.",
        exact_quote="The second subject may relocate.",
        evidence_aliases=("E2",),
        requirement_aliases=("R1",),
        claim_type="fact",
    )

    merged = _merge_source_closed_claims(
        (first,),
        (first, second),
        maximum_claims=8,
    )

    assert [item.claim_alias for item in merged] == ["C1", "C2"]
    assert [item.exact_quote for item in merged] == [
        "The first subject cannot move.",
        "The second subject may relocate.",
    ]


def test_claim_output_contracts_accept_the_profile_maximum_of_sixty_four() -> None:
    claims = tuple(
        SemanticClaimProposal(
            claim_alias=f"C{index}",
            text=f"Supported claim {index}.",
            exact_quote=f"Supported quotation {index}.",
            evidence_aliases=("E1",),
            requirement_aliases=("R1",),
            claim_type="fact",
        )
        for index in range(1, 65)
    )

    extracted = SemanticClaimExtractionProposal(claims=claims)
    combined = SemanticClaimAndDraftProposal(
        claims=claims,
        units=(
            SemanticAnswerDraftUnit(
                text="A supported direct answer.",
                claim_aliases=("C1",),
                requirement_aliases=("R1",),
                unit_kind="direct_answer",
            ),
        ),
    )
    claim_aliases = tuple(item.claim_alias for item in claims)
    finding = SemanticUsefulnessRequirementFinding(
        requirement_alias="R1",
        decision="fulfilled",
        used_claim_aliases=claim_aliases,
        supported_but_unused_claim_aliases=claim_aliases,
        reasons=("Every admitted claim was reviewed.",),
    )
    usefulness = SemanticUsefulnessReviewProposal(
        action="accept",
        requirement_findings=(finding,),
        supported_but_unused_claim_aliases=claim_aliases,
        reasons=("The answer was reviewed against every admitted claim.",),
    )

    assert len(extracted.claims) == 64
    assert len(combined.claims) == 64
    assert len(finding.used_claim_aliases) == 64
    assert len(finding.supported_but_unused_claim_aliases) == 64
    assert len(usefulness.supported_but_unused_claim_aliases) == 64


def test_claim_output_contracts_reject_more_than_the_profile_maximum() -> None:
    claims = tuple(
        SemanticClaimProposal(
            claim_alias=f"C{index}",
            text=f"Supported claim {index}.",
            exact_quote=f"Supported quotation {index}.",
            evidence_aliases=("E1",),
            requirement_aliases=("R1",),
            claim_type="fact",
        )
        for index in range(1, 66)
    )

    with pytest.raises(ValidationError, match="at most 64 items"):
        SemanticClaimExtractionProposal(claims=claims)
    with pytest.raises(ValidationError, match="at most 64 items"):
        SemanticClaimAndDraftProposal(
            claims=claims,
            units=(
                SemanticAnswerDraftUnit(
                    text="A supported direct answer.",
                    claim_aliases=("C1",),
                    requirement_aliases=("R1",),
                    unit_kind="direct_answer",
                ),
            ),
        )
    claim_aliases = tuple(item.claim_alias for item in claims)
    with pytest.raises(ValidationError, match="at most 64 items"):
        SemanticUsefulnessRequirementFinding(
            requirement_alias="R1",
            decision="fulfilled",
            used_claim_aliases=claim_aliases,
            reasons=("Every admitted claim was reviewed.",),
        )
    with pytest.raises(ValidationError, match="at most 64 items"):
        SemanticUsefulnessReviewProposal(
            action="accept",
            supported_but_unused_claim_aliases=claim_aliases,
            reasons=("The answer was reviewed against every admitted claim.",),
        )


class _TimeoutThenSuccessProvider:
    def __init__(self, *, always_timeout: bool = False) -> None:
        self.identity = ModelExecutionIdentity(
            provider=SemanticProviderKind.test_stub,
            requested_model_id="timeout-stub",
            locality=SemanticLocality.in_process_test,
            client_name="timeout-stub",
            client_revision="1",
            client_digest="sha256:" + "8" * 64,
        )
        self.always_timeout = always_timeout
        self.bindings: list[SemanticTaskBinding] = []

    def preflight(self) -> SemanticProviderReadiness:
        return SemanticProviderReadiness(
            ready=True,
            execution_identity=self.identity,
            observed_client_revision="1",
        )

    def invoke(self, *, prompt, output_schema, binding, cancellation):
        del prompt, output_schema, cancellation
        self.bindings.append(binding)
        if self.always_timeout or len(self.bindings) == 1:
            raise SemanticProviderTimeoutError("invented transient timeout")
        return SemanticProviderResponse(
            output_json='{"answer":"recovered"}',
            usage=SemanticProviderUsage(input_tokens=4, output_tokens=2),
            observed_provider_revision="timeout-stub.v1",
        )


def _timeout_runtime(
    provider: _TimeoutThenSuccessProvider, *, clock=time.monotonic, maximum_wall_seconds=60,
):
    sink = InMemorySemanticCallRecordSink()
    binding = SemanticTaskBinding(
        task_kind=SemanticTaskKind.evidence_assessment,
        task_contract_version="timeout-test.v1",
        prompt_version="timeout-test-prompt.v1",
        output_schema_version="timeout-test-schema.v1",
        maximum_input_chars=1_000,
        maximum_output_chars=1_000,
        timeout_seconds=30,
        maximum_retries=1,
        disclosure_class=CODEX_SEMANTIC_PROFILE.disclosure_class,
        reasoning_effort="medium",
    )
    runtime = SemanticRuntime(
        semantic_profile_id="timeout-test.v1",
        provider=provider,
        registrations=(SemanticTaskRegistration(binding=binding, output_model=_RuntimeAnswer),),
        budget=SemanticRuntimeBudget(
            maximum_attempts=2,
            maximum_completed_calls=1,
            maximum_failed_attempts=2,
            maximum_wall_seconds=maximum_wall_seconds,
        ),
        call_record_sink=sink,
        clock=clock,
    )
    return runtime, sink


def test_semantic_runtime_retries_only_the_timed_out_task_and_preserves_records() -> None:
    provider = _TimeoutThenSuccessProvider()
    runtime, sink = _timeout_runtime(provider)

    result = runtime.invoke(
        SemanticInvocation(
            request_id="request:timeout-retry",
            task_id="task:timeout-retry",
            task_kind=SemanticTaskKind.evidence_assessment,
            prompt="Assess this bounded evidence.",
        )
    )

    assert result.proposal.answer == "recovered"
    assert result.attempt_count == 2
    assert [record.failure_code for record in sink.records] == ["timeout", None]
    assert [record.completed for record in sink.records] == [False, True]
    assert provider.bindings[0].reasoning_effort == "medium"
    # Each attempt gets its own limit; dispatch preparation can consume different
    # fractions of that allowance, so real-clock remainders need not be ordered.
    assert all(0 < binding.timeout_seconds <= 30 for binding in provider.bindings)



def test_semantic_retry_timeout_is_capped_by_remaining_global_deadline() -> None:
    elapsed = [0.0]

    class DelayedTimeoutProvider(_TimeoutThenSuccessProvider):
        def invoke(self, **kwargs):
            if not self.bindings:
                elapsed[0] += 20.0
            return super().invoke(**kwargs)

    provider = DelayedTimeoutProvider()
    runtime, sink = _timeout_runtime(
        provider, clock=lambda: elapsed[0], maximum_wall_seconds=45,
    )
    result = runtime.invoke(SemanticInvocation(
        request_id="request:global-deadline",
        task_id="task:global-deadline",
        task_kind=SemanticTaskKind.evidence_assessment,
        prompt="Assess this bounded evidence.",
    ))
    assert result.proposal.answer == "recovered"
    assert [binding.timeout_seconds for binding in provider.bindings] == [30, 25]
    assert [record.failure_code for record in sink.records] == ["timeout", None]
    assert [record.completed for record in sink.records] == [False, True]


def test_semantic_runtime_exhausts_one_bounded_timeout_retry() -> None:
    provider = _TimeoutThenSuccessProvider(always_timeout=True)
    runtime, sink = _timeout_runtime(provider)

    with pytest.raises(TimeoutError, match="timed out after 2 attempts"):
        runtime.invoke(
            SemanticInvocation(
                request_id="request:timeout-exhausted",
                task_id="task:timeout-exhausted",
                task_kind=SemanticTaskKind.evidence_assessment,
                prompt="Assess this bounded evidence.",
            )
        )

    assert len(provider.bindings) == 2
    assert [record.failure_code for record in sink.records] == ["timeout", "timeout"]


class _Provider:
    name = "semantic-fixture-corpus"

    def retrieve(self, query: str, *, generation: GenerationRef) -> RetrievalObservation:
        del query
        text = "The calibrated valve opens at 80 degrees Celsius."
        leaf = SourceLeafRef(
            evidence_id="source-leaf:semantic",
            generation_id=generation.generation_id,
            document_id="document:semantic",
            leaf_id="leaf:semantic",
            citation_label="[Synthetic manual, page 1, paragraph]",
            content_digest=text_digest(text),
            extraction_assurance=ExtractionAssurance.verified,
            element_ids=["element:semantic"],
            region_ids=["region:semantic"],
        )
        return RetrievalObservation(
            provider_name=self.name,
            source_leaves=(leaf,),
            answer_text="",
            returned_text_by_evidence_id={leaf.evidence_id: text},
            source_policy_records=(
                SourcePolicyRecord(
                    evidence_id=leaf.evidence_id,
                    generation_id=leaf.generation_id,
                    document_id=leaf.document_id,
                    content_digest=leaf.content_digest,
                ),
            ),
        )


@pytest.mark.parametrize(
    "case", [
        "covered", "wrong_quote", "invalid_schema", "no_reserve", "last_failed_attempt_reserved",
        "comparison", "review_rejects",
    ],
)
def test_fast_draft_uses_normal_release_and_falls_back_on_the_same_request(case: str) -> None:
    question = "When does the calibrated valve open?"
    quote = "The calibrated valve opens at 80 degrees Celsius."
    requirement_id = "requirement:valve"
    plan = QuestionRequirementPlan(
        plan_id="plan:fast-draft",
        query_digest=text_digest(question),
        answer_shape="Give the stated threshold with its units.",
        requirements=[AnswerRequirement(
            requirement_id=requirement_id, kind=RequirementKind.requested_item,
            query_anchor=question, requested_value="Opening temperature", slot=1,
            planning=AnswerRequirementPlanning(
                origin=RequirementOrigin.explicit_query,
                task_role=RequirementTaskRole.comparison if case == "comparison" else RequirementTaskRole.direct,
                expected_contribution="The opening threshold.",
                completion_criterion="The stated threshold and units.",
            ),
        )],
        adaptive_context_modes=(AdaptiveContextMode.focused_passages, AdaptiveContextMode.structural_neighborhood),
        retrieval_obligations=[
            RetrievalObligation(
                obligation_id=f"obligation:{slot}", proposal_alias=f"O{slot}",
                parent_requirement_ids=[requirement_id], materiality=RetrievalObligationMateriality.material,
                evidence_need=need, completion_criterion=f"Establish {need} from the manual.",
                query_expansions=[need], explicit_question_subject=False, slot=slot,
            )
            for slot, need in enumerate(("the opening threshold", "the temperature units"), start=1)
        ],
        planner_version="semantic-question-planner.v1",
        proposal_version="semantic-question-plan.v2",
    )

    class LookupAssessor:
        last_referenced_evidence_ids = ("source-leaf:semantic",)

        def assess(self, **_arguments: object) -> SemanticSufficiencyProposal:
            return SemanticSufficiencyProposal(
                status=SufficiencyStatus.sufficient, disposition=AnswerDisposition.answer,
                assessed_requirement_ids=(requirement_id,),
                referenced_evidence_ids=self.last_referenced_evidence_ids,
                referenced_document_ids=("document:semantic",),
                issue=AnswerabilityIssue.none, reasons=("The source states the threshold.",),
                requirement_findings=(SemanticRequirementCoverageFinding(
                    requirement_id=requirement_id, state=SemanticRequirementCoverageState.covered,
                    evidence_ids=self.last_referenced_evidence_ids,
                ),),
                obligation_findings=tuple(
                    SemanticObligationCoverageFinding(
                        obligation_id=item.obligation_id, state=SemanticRequirementCoverageState.covered,
                        evidence_ids=self.last_referenced_evidence_ids,
                    )
                    for item in plan.retrieval_obligations
                ),
            )

    claims = {"claims": [{
        "claim_alias": "C1", "text": quote, "exact_quote": quote,
        "evidence_aliases": ["E1"], "requirement_aliases": ["R1"], "qualifiers": [],
    }]}
    draft = {"units": [{
        "text": quote, "claim_aliases": ["C1"], "requirement_aliases": ["R1"],
        "unit_kind": "direct_answer",
    }], "limitations": []}
    fast_proposal = {**claims, **draft}
    if case == "wrong_quote":
        wrong_quote = quote.replace("80", "70")
        fast_proposal["claims"] = [
            {**claims["claims"][0], "text": wrong_quote, "exact_quote": wrong_quote}
        ]
    elif case == "review_rejects":
        fast_proposal["units"] = [{**draft["units"][0], "text": quote.replace("80", "70")}]
    factual = {
        "accepted": True, "unsupported_unit_indexes": [], "finding_codes": [],
        "reasons": ["The source states the opening threshold."],
        "unit_reviews": [
            {"unit_index": 0, "decision": "supported", "claim_aliases": ["C1"], "reasons": ["C1 supports the unit."]},
        ],
    }
    usefulness = {
        "action": "accept", "missing_requirement_aliases": [], "reasons": ["Answered the lookup."],
        "requirement_findings": [{
            "requirement_alias": "R1", "decision": "fulfilled", "used_claim_aliases": ["C1"],
            "supported_but_unused_claim_aliases": [], "reasons": ["The answer gives the threshold."],
        }],
    }
    responses = []
    expected_kinds = []
    if case not in {"comparison", "no_reserve", "last_failed_attempt_reserved"}:
        responses.append("malformed" if case == "invalid_schema" else json.dumps(fast_proposal))
        expected_kinds.append(SemanticTaskKind.fast_answer_draft)
    if case == "review_rejects":
        rejected = {
            "factual_review": {
                **factual, "accepted": False, "unsupported_unit_indexes": [0],
                "finding_codes": ["invented_numeric_value"], "reasons": ["The source gives 80 °C."],
                "unit_reviews": [{
                    "unit_index": 0, "decision": "unsupported", "claim_aliases": ["C1"],
                    "reasons": ["70 °C does not match the bound claim."],
                }],
            },
            "usefulness_review": {
                **usefulness, "action": "recompose_same_evidence", "missing_requirement_aliases": ["R1"],
                "gap_classification": "same_evidence", "repair_instructions": ["Restore 80 °C from C1."],
                "requirement_findings": [{
                    "requirement_alias": "R1", "decision": "unsupported", "used_claim_aliases": ["C1"],
                    "supported_but_unused_claim_aliases": [], "reasons": ["The value does not match C1."],
                }],
            },
        }
        responses.extend([json.dumps(rejected), json.dumps(draft)])
        expected_kinds.extend([SemanticTaskKind.factual_review, SemanticTaskKind.answer_draft])
    elif case != "covered":
        resolved_claim = {
            "claim_alias": "C1", "source_span_id": "E1S1", "evidence_aliases": ["E1"],
            "requirement_aliases": ["R1"], "qualifiers": [], "claim_type": "fact",
        }
        responses.extend([json.dumps({"claims": [resolved_claim]}), json.dumps(draft)])
        expected_kinds.extend([SemanticTaskKind.claim_extraction, SemanticTaskKind.answer_draft])
    responses.append(json.dumps({"factual_review": factual, "usefulness_review": usefulness}))
    expected_kinds.append(SemanticTaskKind.factual_review)
    identity = ModelExecutionIdentity(
        provider=SemanticProviderKind.test_stub, requested_model_id="stub",
        locality=SemanticLocality.in_process_test, client_name="stub", client_revision="1",
        client_digest="sha256:" + "1" * 64,
    )
    provider = StubSemanticProvider(
        identity=identity, responses=tuple(StubSemanticResponse(output_json=item) for item in responses),
    )
    sink = InMemorySemanticCallRecordSink()
    budget_limits = {
        "no_reserve": {"maximum_completed_calls": 3},
        "last_failed_attempt_reserved": {"maximum_failed_attempts": 1},
    }
    runtime = SemanticRuntime(
        semantic_profile_id=CODEX_SEMANTIC_PROFILE_V62_ID, provider=provider,
        registrations=semantic_task_registrations(CODEX_SEMANTIC_PROFILE_V62, writer_input_policy="native-fast-answer.v1"),
        budget=CODEX_SEMANTIC_PROFILE_V62.budget.model_copy(update=budget_limits.get(case, {})),
        call_record_sink=sink,
    )
    cancellation = CancellationToken()
    application = DocumentLibraryApplication.__new__(DocumentLibraryApplication)
    session = SemanticPipelineSession(CODEX_SEMANTIC_PROFILE_V62, runtime, "native-fast-answer.v1")
    answer_slice = application.question_answer_slice(session, progress=None, cancellation=cancellation, allow_figures=False)
    request_id = "request:fast-draft"
    result = DeterministicRequestRunner(
        providers=(_Provider(),), reader_variant=ReaderVariant.claim_plan,
        semantic_sufficiency_assessor=LookupAssessor(),
        semantic_answer_slice=answer_slice,
    ).run(RunnerRequest(
        request_id=request_id, user_query=question,
        generation=GenerationRef(
            generation_id="generation:semantic", manifest_digest="sha256:" + "1" * 64,
            corpus_root_digest="sha256:" + "2" * 64, activation_sequence=1,
        ),
        question_requirement_plan=plan, reader_profile_id=CODEX_SEMANTIC_PROFILE_V62_ID,
        semantic_pipeline_profile_id=CODEX_SEMANTIC_PROFILE_V62_ID, semantic_authoritative=True,
        minimum_query_term_overlap=0, cancellation=cancellation,
    ))

    assert result.terminal_outcome.kind == TerminalOutcomeKind.completed, result.provider_diagnostics
    assert result.terminal_outcome.answer_text == quote + " [Synthetic manual, page 1, paragraph]"
    assert result.terminal_outcome.evidence_ids == ["source-leaf:semantic"]
    assert result.snapshot.retrieval_rounds == 1
    assert [binding.task_kind for binding in provider.bindings] == expected_kinds
    assert {record.request_id for record in sink.records} == {request_id}
    if case == "invalid_schema":
        assert any(record.task_kind == SemanticTaskKind.fast_answer_draft and record.failure_code for record in sink.records)


class _PostDraftRecoveryProvider:
    name = "post-draft-recovery-corpus"

    def __init__(
        self,
        *,
        fail_corrective: bool = False,
        corrective_cancellation: CancellationToken | None = None,
        repeat_initial_evidence: bool = False,
        expire_corrective: bool = False,
        include_both_initial_sources: bool = False,
    ) -> None:
        self.fail_corrective = fail_corrective
        self.corrective_cancellation = corrective_cancellation
        self.repeat_initial_evidence = repeat_initial_evidence
        self.expire_corrective = expire_corrective
        self.include_both_initial_sources = include_both_initial_sources
        self.queries: list[str] = []
        self.query_scopes: list[frozenset[str]] = []

    def retrieve_corrective_scoped(
        self, query: str, *, generation: GenerationRef, allowed_document_ids: frozenset[str],
    ) -> RetrievalObservation:
        self.query_scopes.append(allowed_document_ids)
        return self.retrieve(query, generation=generation)

    def retrieve(self, query: str, *, generation: GenerationRef) -> RetrievalObservation:
        self.queries.append(query)
        corrective = query == "parameter variation repeated simulations aggregate patterns"
        if corrective and not self.repeat_initial_evidence:
            if self.corrective_cancellation is not None:
                if self.expire_corrective:
                    self.corrective_cancellation.expire()
                else:
                    self.corrective_cancellation.cancel()
                raise TimeoutError("fixture corrective retrieval stopped")
            if self.fail_corrective:
                raise RuntimeError("fixture corrective provider unavailable")
            return self._observation(generation, investigation=True)
        method = self._observation(generation, investigation=False)
        if self.include_both_initial_sources:
            investigation = self._observation(generation, investigation=True)
            return replace(
                method, source_leaves=method.source_leaves + investigation.source_leaves,
                returned_text_by_evidence_id=method.returned_text_by_evidence_id | investigation.returned_text_by_evidence_id,
                source_policy_records=method.source_policy_records + investigation.source_policy_records,
            )
        return method

    def _observation(self, generation: GenerationRef, *, investigation: bool) -> RetrievalObservation:
        if investigation:
            evidence_id = "source-leaf:testing"
            document_id = "document:testing"
            text = (
                "Repeated simulations with varied parameters reveal which conditions "
                "produce the aggregate pattern."
            )
            citation = "[Synthetic methods guide, page 2, paragraph]"
        else:
            evidence_id = "source-leaf:method"
            document_id = "document:method"
            text = "The method represents individuals as agents with explicit interaction rules."
            citation = "[Synthetic methods guide, page 1, paragraph]"
        leaf = SourceLeafRef(
            evidence_id=evidence_id,
            generation_id=generation.generation_id,
            document_id=document_id,
            leaf_id=evidence_id.replace("source-leaf:", "leaf:"),
            citation_label=citation,
            content_digest=text_digest(text),
            extraction_assurance=ExtractionAssurance.verified,
            element_ids=[f"element:{evidence_id}"],
            region_ids=[f"region:{evidence_id}"],
        )
        return RetrievalObservation(
            provider_name=self.name,
            source_leaves=(leaf,),
            answer_text="",
            returned_text_by_evidence_id={leaf.evidence_id: text},
            source_policy_records=(
                SourcePolicyRecord(
                    evidence_id=leaf.evidence_id,
                    generation_id=leaf.generation_id,
                    document_id=leaf.document_id,
                    content_digest=leaf.content_digest,
                ),
            ),
        )


def _runtime() -> SemanticRuntime:
    sufficient = """{"status":"sufficient","disposition":"answer","assessed_requirement_ids":["requirement:source-hop-1"],"relevant_evidence_aliases":["E1"],"missing_requirement_ids":[],"issue":"none","reasons":["The passage directly answers the requirement."]}"""
    responses = (
        """{"status":"sufficient","disposition":"answer","assessed_requirement_ids":["requirement:not-in-plan"],"relevant_evidence_aliases":["E1"],"missing_requirement_ids":[],"issue":"none","reasons":["The passage appears relevant."]}""",
        sufficient,
        sufficient,
        """{"claims":[{"claim_alias":"C1","text":"The calibrated valve opens at 80 degrees Celsius.","exact_quote":"The calibrated valve opens at 80 degrees Celsius.","evidence_aliases":["E1"],"requirement_aliases":["R1"],"qualifiers":["calibrated","80 degrees Celsius"]}]}""",
        """{"units":[{"text":"The calibrated valve opens at 80 degrees Celsius.","claim_aliases":["C1"],"requirement_aliases":["R1"],"unit_kind":"direct_answer"}],"limitations":[]}""",
        """{"accepted":true,"unsupported_unit_indexes":[],"finding_codes":[],"reasons":["The unit is supported without qualifier loss."],"unit_reviews":[{"unit_index":0,"decision":"supported","claim_aliases":["C1"],"reasons":["C1 and E1 support the unit."]}]}""",
        """{"action":"accept","missing_requirement_aliases":[],"reasons":["The answer is direct and complete."]}""",
    )
    identity = ModelExecutionIdentity(
        provider=SemanticProviderKind.test_stub,
        requested_model_id="stub",
        locality=SemanticLocality.in_process_test,
        client_name="stub",
        client_revision="1",
        client_digest="sha256:" + "7" * 64,
    )
    return SemanticRuntime(
        semantic_profile_id="semantic-pipeline-test.v1",
        provider=StubSemanticProvider(
            identity=identity,
            responses=tuple(StubSemanticResponse(output_json=item) for item in responses),
        ),
        registrations=semantic_task_registrations(CODEX_SEMANTIC_PROFILE_V2),
        budget=CODEX_SEMANTIC_PROFILE_V2.budget,
        enable_exact_in_run_reuse=(CODEX_SEMANTIC_PROFILE.exact_in_run_reuse_enabled),
    )


def test_promoted_semantic_route_uses_reviews_and_releases_source_closed_answer() -> None:
    runtime = _runtime()
    progress: list[QuestionProgressUpdate] = []
    answer_slice = SemanticAnswerSlice(
        runtime,
        progress=lambda stage, status, message: progress.append(
            QuestionProgressUpdate(
                stage=QuestionProgressStage(stage),
                status=QuestionProgressStatus(status),
                safe_message=message,
            )
        ),
    )
    result = DeterministicRequestRunner(
        providers=(_Provider(),),
        reader_variant=ReaderVariant.claim_plan,
        semantic_sufficiency_assessor=SemanticEvidenceAssessor(runtime),
        semantic_answer_slice=answer_slice,
        progress=progress.append,
    ).run(
        RunnerRequest(
            request_id="request:semantic-pipeline",
            user_query="When does the calibrated valve open?",
            generation=GenerationRef(
                generation_id="generation:semantic",
                manifest_digest="sha256:" + "1" * 64,
                corpus_root_digest="sha256:" + "2" * 64,
                activation_sequence=1,
            ),
            reader_profile_id="semantic-pipeline-test.v1",
            semantic_pipeline_profile_id="semantic-pipeline-test.v1",
            semantic_authoritative=True,
            minimum_query_term_overlap=0,
        )
    )

    assert result.terminal_outcome.kind == TerminalOutcomeKind.completed, (
        result.terminal_outcome.diagnostics,
        result.provider_diagnostics.get("semantic_sufficiency_error"),
        result.provider_diagnostics.get("semantic_answer"),
    )
    assert result.terminal_outcome.answer_text == (
        "The calibrated valve opens at 80 degrees Celsius. "
        "[Synthetic manual, page 1, paragraph]"
    )
    assert result.terminal_outcome.evidence_ids == ["source-leaf:semantic"]
    assert result.provider_diagnostics["semantic_answer"]["factual_review"] is True
    assert result.provider_diagnostics["semantic_answer"]["usefulness_action"] == "accept"
    assert result.provider_diagnostics["semantic_answer"]["decision_records"] == [
        {
            "schema_version": "ragi-semantic-decision.v1",
            "sequence": 1,
            "stage": "factual_review",
            "round_number": 1,
            "proposed_action": "accept",
            "selected_action": "accept",
            "reason_codes": [],
            "requirement_aliases": [],
            "answer_unit_indexes": [],
            "release_checkpoint_available": False,
        },
        {
            "schema_version": "ragi-semantic-decision.v1",
            "sequence": 2,
            "stage": "usefulness_review",
            "round_number": 1,
            "proposed_action": "accept",
            "selected_action": "accept",
            "reason_codes": ["none"],
            "requirement_aliases": [],
            "answer_unit_indexes": [],
            "release_checkpoint_available": False,
        },
    ]
    assert runtime.completed_call_count == 6
    provider = runtime.provider
    assert isinstance(provider, StubSemanticProvider)
    assert "CLOSURE CORRECTION" in provider.prompts[1]
    assert "must assess every requirement" in provider.prompts[1]
    assert "REQUIRED ANSWER SHAPE" in provider.prompts[0]
    assert "complete\ndocument summary or inventory" in provider.prompts[0]
    answer_progress = [
        (update.stage, update.status)
        for update in progress
        if update.stage
        in {
            QuestionProgressStage.producing_answer,
            QuestionProgressStage.extracting_claims,
            QuestionProgressStage.composing_answer,
            QuestionProgressStage.checking_factual_support,
        }
    ]
    assert answer_progress == [
        (
            QuestionProgressStage.extracting_claims,
            QuestionProgressStatus.started,
        ),
        (
            QuestionProgressStage.extracting_claims,
            QuestionProgressStatus.completed,
        ),
        (
            QuestionProgressStage.composing_answer,
            QuestionProgressStatus.started,
        ),
        (
            QuestionProgressStage.composing_answer,
            QuestionProgressStatus.completed,
        ),
        (
            QuestionProgressStage.checking_factual_support,
            QuestionProgressStatus.started,
        ),
        (
            QuestionProgressStage.checking_factual_support,
            QuestionProgressStatus.completed,
        ),
    ]

    bundle = admit_verified_answer(
        result=result,
        title="Calibrated valve",
        tenant_scope="public",
        access_scope=("public",),
        verified_at="2026-08-05T12:00:00Z",
        expires_at="2027-08-05T12:00:00Z",
        retention_policy=WikiRetentionPolicy(),
        answer_shape="source-grounded answer",
    )
    assert bundle.decision.status == WikiAdmissionStatus.accepted
    assert bundle.revision is not None
    assert bundle.revision.answer_text == result.terminal_outcome.answer_text
    assert bundle.revision.citation_bindings[0].evidence_id == "source-leaf:semantic"


def test_claim_expansion_provider_failure_returns_the_verified_checkpoint() -> None:
    """A failed optional expansion must not discard already verified answer material."""

    source_text = (
        "The calibrated valve opens at 80 degrees Celsius. "
        "The valve was validated in repeated pressure-cycle tests."
    )
    responses = (
        {
            "claims": [
                {
                    "claim_alias": "C1",
                    "text": "The calibrated valve opens at 80 degrees Celsius.",
                    "exact_quote": "The calibrated valve opens at 80 degrees Celsius.",
                    "evidence_aliases": ["E1"],
                    "requirement_aliases": ["R1"],
                    "qualifiers": [],
                    "claim_type": "fact",
                }
            ]
        },
        {
            "units": [
                {
                    "text": "The calibrated valve opens at 80 degrees Celsius.",
                    "claim_aliases": ["C1"],
                    "requirement_aliases": ["R1"],
                    "unit_kind": "direct_answer",
                }
            ],
            "limitations": [],
        },
        {
            "accepted": True,
            "unsupported_unit_indexes": [],
            "finding_codes": [],
            "reasons": ["The answer unit is directly supported."],
            "unit_reviews": [
                {
                    "unit_index": 0,
                    "decision": "supported",
                    "claim_aliases": ["C1"],
                    "reasons": ["C1 and E1 support the answer unit."],
                }
            ],
        },
        {
            "action": "expand_claims_same_evidence",
            "missing_requirement_aliases": ["R2"],
            "requirement_findings": [
                {
                    "requirement_alias": "R1",
                    "decision": "fulfilled",
                    "used_claim_aliases": ["C1"],
                    "supported_but_unused_claim_aliases": [],
                    "reasons": ["R1 is fulfilled."],
                },
                {
                    "requirement_alias": "R2",
                    "decision": "omitted",
                    "used_claim_aliases": [],
                    "supported_but_unused_claim_aliases": [],
                    "reasons": ["The evidence contains validation detail omitted from claims."],
                },
            ],
            "supported_but_unused_claim_aliases": [],
            "omitted_evidence_aliases": ["E1"],
            "gap_classification": "same_evidence",
            "repair_instructions": ["Recover the source-bound validation claim."],
            "reasons": ["The admitted evidence can support R2."],
        },
    )
    identity = ModelExecutionIdentity(
        provider=SemanticProviderKind.test_stub,
        requested_model_id="phase-0-unavailable-stub",
        locality=SemanticLocality.in_process_test,
        client_name="phase-0-unavailable-stub",
        client_revision="1",
        client_digest="sha256:" + "4" * 64,
    )
    runtime = SemanticRuntime(
        semantic_profile_id="phase-0-checkpoint-baseline.v1",
        provider=_UnavailableAfterResponsesProvider(
            failure_after=4,
            identity=identity,
            responses=tuple(
                StubSemanticResponse(output_json=json.dumps(item)) for item in responses
            ),
        ),
        registrations=semantic_task_registrations(CODEX_SEMANTIC_PROFILE_V2),
        budget=CODEX_SEMANTIC_PROFILE_V2.budget,
    )
    answer_slice = SemanticAnswerSlice(
        runtime,
        recover_omitted_claims_same_evidence=True,
        targeted_claim_expansion=True,
    )

    answer = answer_slice.answer(
        request_id="request:phase-0-checkpoint-loss",
        question="When does the valve open and how was it validated?",
        evidence=(
            SemanticAnswerSliceEvidence(
                evidence_alias="E1",
                source_text=source_text,
                citation_label="[Synthetic manual, page 1]",
                source_digest=text_digest(source_text),
            ),
        ),
        requirements=(
            SemanticAnswerRequirement(
                requirement_alias="R1",
                description="State when the valve opens.",
                completion_criterion="Give the supported threshold.",
            ),
            SemanticAnswerRequirement(
                requirement_alias="R2",
                description="State how the valve was validated.",
                completion_criterion="Give the supported validation method.",
            ),
        ),
    )

    decision = answer.checkpoint_recovery_decision
    assert answer.terminal_outcome == "partial_answer"
    assert "80 degrees Celsius" in answer.answer_text
    assert decision is not None
    assert decision.failing_stage == CheckpointRecoveryStage.claim_expansion
    assert decision.failure_category == CheckpointRecoveryFailureCategory.provider_unavailable
    assert decision.action == CheckpointRecoveryAction.return_supported_partial
    assert decision.missing_requirement_aliases == ("R2",)
    assert answer.evidence_limitations == (
        "The available sources did not establish enough to answer: "
        "State how the valve was validated.",
    )
    assert answer_slice.last_release_checkpoint is not None
    assert "80 degrees Celsius" in answer_slice.last_release_checkpoint.answer_text
    assert answer_slice.decision_records[-1].selected_action == "expand_claims_same_evidence"
    assert runtime.completed_call_count == 4
    assert runtime.failed_attempt_count == 1


def test_v3_combines_generation_and_independent_release_review() -> None:
    text = "The calibrated valve opens at 80 degrees Celsius."
    identity = ModelExecutionIdentity(
        provider=SemanticProviderKind.test_stub,
        requested_model_id="stub",
        locality=SemanticLocality.in_process_test,
        client_name="stub",
        client_revision="1",
        client_digest="sha256:" + "3" * 64,
    )
    combined = json.dumps(
        {
            "claims": [
                {
                    "claim_alias": "C1",
                    "text": text,
                    "exact_quote": text,
                    "evidence_aliases": ["E1"],
                    "requirement_aliases": ["R1"],
                    "qualifiers": ["calibrated"],
                    "claim_type": "fact",
                }
            ],
            "units": [
                {
                    "text": text,
                    "claim_aliases": ["C1"],
                    "requirement_aliases": ["R1"],
                    "unit_kind": "direct_answer",
                }
            ],
            "limitations": [],
        }
    )
    factual = """{"accepted":true,"unsupported_unit_indexes":[],"finding_codes":[],"reasons":["The unit is supported."],"unit_reviews":[{"unit_index":0,"decision":"supported","claim_aliases":["C1"],"reasons":["C1 supports the unit."]}]}"""
    usefulness = """{"action":"accept","missing_requirement_aliases":[],"requirement_findings":[{"requirement_alias":"R1","decision":"fulfilled","used_claim_aliases":["C1"],"supported_but_unused_claim_aliases":[],"reasons":["R1 is fulfilled."]}],"supported_but_unused_claim_aliases":[],"gap_classification":"none","repair_instructions":[],"reasons":["The answer is complete."]}"""
    release_review = json.dumps(
        {
            "factual_review": json.loads(factual),
            "usefulness_review": json.loads(usefulness),
        }
    )
    provider = StubSemanticProvider(
        identity=identity,
        responses=tuple(
            StubSemanticResponse(output_json=item)
            for item in (combined, release_review)
        ),
    )
    runtime = SemanticRuntime(
        semantic_profile_id=CODEX_SEMANTIC_PROFILE.profile_id,
        provider=provider,
        registrations=semantic_task_registrations(CODEX_SEMANTIC_PROFILE),
        budget=CODEX_SEMANTIC_PROFILE.budget,
        enable_exact_in_run_reuse=True,
    )

    answer = SemanticAnswerSlice(runtime).answer(
        request_id="request:combined-claim-draft",
        question="When does the calibrated valve open?",
        evidence=(
            SemanticAnswerSliceEvidence(
                evidence_alias="E1",
                source_text=text,
                citation_label="[Synthetic manual, page 1, paragraph]",
                source_digest=text_digest(text),
            ),
        ),
        requirements=(
            SemanticAnswerRequirement(
                requirement_alias="R1",
                description="State when the valve opens.",
                completion_criterion="Give the supported threshold.",
            ),
        ),
    )

    assert answer.answer_text == (
        "The calibrated valve opens at 80 degrees Celsius. "
        "[Synthetic manual, page 1, paragraph]"
    )
    assert runtime.completed_call_count == 2
    assert [binding.task_kind for binding in provider.bindings] == [
        SemanticTaskKind.claim_extraction,
        SemanticTaskKind.factual_review,
    ]


def test_evidence_assessment_repairs_two_consecutive_closure_errors() -> None:
    invalid_status = {
        "status": "partial",
        "disposition": "answer",
        "assessed_requirement_ids": ["requirement:one", "requirement:two"],
        "relevant_evidence_aliases": ["E1"],
        "missing_requirement_ids": [],
        "issue": "reasoning_uncertainty",
        "reasons": ["The detail records should determine the result."],
        "requirement_coverage": [],
    }
    inconsistent_summary = {
        **invalid_status,
        "status": "sufficient",
        "disposition": "answer",
        "requirement_coverage": [
            {
                "requirement_id": requirement_id,
                "state": "covered",
                "evidence_aliases": ["E1"],
                "support_summary": "E1 supports this requirement.",
                "gap_description": "",
                "adjacent_context_needed": False,
                "follow_up_focus": "",
            }
            for requirement_id in ("requirement:one", "requirement:two")
        ],
        "missing_requirement_ids": ["requirement:two"],
    }
    valid = {**inconsistent_summary, "missing_requirement_ids": []}
    identity = ModelExecutionIdentity(
        provider=SemanticProviderKind.test_stub,
        requested_model_id="stub",
        locality=SemanticLocality.in_process_test,
        client_name="stub",
        client_revision="1",
        client_digest="sha256:" + "6" * 64,
    )
    provider = StubSemanticProvider(
        identity=identity,
        responses=tuple(
            StubSemanticResponse(output_json=json.dumps(item))
            for item in (invalid_status, inconsistent_summary, valid)
        ),
    )
    runtime = SemanticRuntime(
        semantic_profile_id="semantic-pipeline-test.v2",
        provider=provider,
        registrations=semantic_task_registrations(CODEX_SEMANTIC_PROFILE),
        budget=CODEX_SEMANTIC_PROFILE.budget,
    )
    generation = GenerationRef(
        generation_id="generation:closure",
        manifest_digest="sha256:" + "1" * 64,
        corpus_root_digest="sha256:" + "2" * 64,
        activation_sequence=1,
    )
    plan = ReasoningPlan(
        request_id="request:closure",
        generation=generation,
        hops=[PlanHop(hop_id="hop:one", question="Explain both requirements.")],
        rationale="Retrieve evidence for both requirements.",
        required_answer_shape="A complete explanation of both requirements.",
    )
    requirements = tuple(
        EvidenceRequirement(requirement_id=requirement_id, hop_id="hop:one")
        for requirement_id in ("requirement:one", "requirement:two")
    )
    coverage = CoverageReport(
        request_id="request:closure",
        generation_id="generation:closure",
        requirements=tuple(
            RequirementCoverage(
                requirement_id=requirement.requirement_id,
                state=RequirementCoverageState.covered,
                evidence_ids=("evidence:one",),
                document_ids=("document:one",),
            )
            for requirement in requirements
        ),
        overall="complete",
    )

    result = SemanticEvidenceAssessor(runtime).assess(
        plan=plan,
        requirements=requirements,
        coverage=coverage,
        admitted_evidence_ids=("evidence:one",),
        source_text_by_evidence_id={"evidence:one": "One source supports both."},
        source_document_id_by_evidence_id={"evidence:one": "document:one"},
    )

    assert result.status == SufficiencyStatus.sufficient
    assert len(result.requirement_findings) == 2
    assert runtime.completed_call_count == 3
    assert "materially different source-supported referents" in provider.prompts[0]
    assert "still applies if the proposed requirements mention only one reading" in (
        provider.prompts[0]
    )
    assert '"E1": "document:one"' in provider.prompts[0]
    assert "not the citation" in provider.prompts[0]
    assert "Genuine content gaps" in provider.prompts[0]
    assert "omitted per-requirement coverage" in provider.prompts[1]
    assert "disagree with coverage findings" in provider.prompts[2]


def test_evidence_reassessment_uses_a_distinct_durable_task_identity() -> None:
    proposal = {
        "status": "sufficient",
        "disposition": "answer",
        "assessed_requirement_ids": ["requirement:one"],
        "relevant_evidence_aliases": ["E1"],
        "missing_requirement_ids": [],
        "issue": "none",
        "reasons": ["The evidence covers the requirement."],
        "requirement_coverage": [
            {
                "requirement_id": "requirement:one",
                "state": "covered",
                "evidence_aliases": ["E1"],
                "support_summary": "E1 supports the requirement.",
                "gap_description": "",
                "adjacent_context_needed": False,
                "follow_up_focus": "",
            }
        ],
    }
    identity = ModelExecutionIdentity(
        provider=SemanticProviderKind.test_stub,
        requested_model_id="stub",
        locality=SemanticLocality.in_process_test,
        client_name="stub",
        client_revision="1",
        client_digest="sha256:" + "7" * 64,
    )
    provider = StubSemanticProvider(
        identity=identity,
        responses=(
            StubSemanticResponse(output_json=json.dumps(proposal)),
            StubSemanticResponse(output_json=json.dumps(proposal)),
        ),
    )
    sink = InMemorySemanticCallRecordSink()
    runtime = SemanticRuntime(
        semantic_profile_id=CODEX_SEMANTIC_PROFILE.profile_id,
        provider=provider,
        registrations=semantic_task_registrations(CODEX_SEMANTIC_PROFILE),
        budget=CODEX_SEMANTIC_PROFILE.budget,
        call_record_sink=sink,
    )
    generation = GenerationRef(
        generation_id="generation:reassessment",
        manifest_digest="sha256:" + "1" * 64,
        corpus_root_digest="sha256:" + "2" * 64,
        activation_sequence=1,
    )
    plan = ReasoningPlan(
        request_id="request:reassessment",
        generation=generation,
        hops=[PlanHop(hop_id="hop:one", question="Explain the result.")],
        rationale="Retrieve and reassess the result.",
        required_answer_shape="A source-grounded explanation.",
    )
    requirements = (
        EvidenceRequirement(requirement_id="requirement:one", hop_id="hop:one"),
    )
    coverage = CoverageReport(
        request_id="request:reassessment",
        generation_id="generation:reassessment",
        requirements=(
            RequirementCoverage(
                requirement_id="requirement:one",
                state=RequirementCoverageState.covered,
                evidence_ids=("evidence:one",),
                document_ids=("document:one",),
            ),
        ),
        overall="complete",
    )
    assessor = SemanticEvidenceAssessor(runtime)

    assessor.assess(
        plan=plan,
        requirements=requirements,
        coverage=coverage,
        admitted_evidence_ids=("evidence:one",),
        source_text_by_evidence_id={"evidence:one": "Initial source text."},
        source_document_id_by_evidence_id={"evidence:one": "document:one"},
    )
    assessor.assess(
        plan=plan,
        requirements=requirements,
        coverage=coverage,
        admitted_evidence_ids=("evidence:one",),
        source_text_by_evidence_id={"evidence:one": "Corrected source text."},
        source_document_id_by_evidence_id={"evidence:one": "document:one"},
    )

    assert len(sink.records) == 2
    assert sink.records[0].task_id != sink.records[1].task_id
    assert all(":evidence-assessment:" in record.task_id for record in sink.records)


def test_complete_document_evidence_closure_uses_the_canonical_plan_contract() -> None:
    generation = GenerationRef(
        generation_id="generation:complete-document-closure",
        manifest_digest="sha256:" + "1" * 64,
        corpus_root_digest="sha256:" + "2" * 64,
        activation_sequence=1,
    )
    plan = ReasoningPlan(
        request_id="request:complete-document-closure",
        generation=generation,
        hops=[PlanHop(hop_id="hop:one", question="Summarise the document.")],
        rationale="Read the safely bounded complete document.",
        required_answer_shape="A concise source-grounded summary.",
        retrieval_scope=DocumentRetrievalScope.document_complete,
    )
    requirement = EvidenceRequirement(requirement_id="requirement:one", hop_id="hop:one")
    coverage = CoverageReport(
        request_id=plan.request_id,
        generation_id=generation.generation_id,
        requirements=(
            RequirementCoverage(
                requirement_id=requirement.requirement_id,
                state=RequirementCoverageState.covered,
                evidence_ids=("evidence:one", "evidence:two"),
                document_ids=("document:one",),
            ),
        ),
        overall="complete",
    )
    proposal = {
        "status": "sufficient",
        "disposition": "answer",
        "assessed_requirement_ids": [requirement.requirement_id],
        "relevant_evidence_aliases": ["E1"],
        "missing_requirement_ids": [],
        "issue": "none",
        "reasons": ["The selected passage supports the summary."],
        "requirement_coverage": [
            {
                "requirement_id": requirement.requirement_id,
                "state": "covered",
                "evidence_aliases": ["E1"],
                "support_summary": "The selected passage supports the summary.",
            }
        ],
    }

    class RecordingRuntime:
        registrations: ClassVar[dict[SemanticTaskKind, object]] = {
            SemanticTaskKind.evidence_assessment: SimpleNamespace(
                binding=SimpleNamespace(
                    prompt_version="ragi-evidence-assessment-prompt.v10"
                )
            )
        }

        def invoke(self, _invocation):
            return SimpleNamespace(proposal=proposal)

    result = SemanticEvidenceAssessor(
        RecordingRuntime(),  # type: ignore[arg-type]
        conservative_structured_closure=True,
        immediate_structured_closure=True,
    ).assess(
        plan=plan,
        requirements=(requirement,),
        coverage=coverage,
        admitted_evidence_ids=("evidence:one", "evidence:two"),
        source_text_by_evidence_id={
            "evidence:one": "The first bounded passage.",
            "evidence:two": "The second bounded passage.",
        },
    )

    assert result.status == SufficiencyStatus.sufficient
    assert result.referenced_evidence_ids == ("evidence:one", "evidence:two")


def test_evidence_assessment_retries_after_runtime_schema_failure() -> None:
    generation = GenerationRef(
        generation_id="generation:schema-recovery",
        manifest_digest="sha256:" + "1" * 64,
        corpus_root_digest="sha256:" + "2" * 64,
        activation_sequence=1,
    )
    plan = ReasoningPlan(
        request_id="request:schema-recovery",
        generation=generation,
        hops=[PlanHop(hop_id="hop:one", question="Explain the supported fact.")],
        rationale="Retrieve the supporting evidence.",
        required_answer_shape="A concise supported explanation.",
    )
    requirements = (
        EvidenceRequirement(requirement_id="requirement:one", hop_id="hop:one"),
    )
    coverage = CoverageReport(
        request_id=plan.request_id,
        generation_id=generation.generation_id,
        requirements=(
            RequirementCoverage(
                requirement_id="requirement:one",
                state=RequirementCoverageState.covered,
                evidence_ids=("evidence:one",),
                document_ids=("document:one",),
            ),
        ),
        overall="complete",
    )
    valid = {
        "status": "sufficient",
        "disposition": "answer",
        "assessed_requirement_ids": ["requirement:one"],
        "relevant_evidence_aliases": ["E1"],
        "missing_requirement_ids": [],
        "issue": "none",
        "reasons": ["The admitted evidence supports the requirement."],
        "requirement_coverage": [
            {
                "requirement_id": "requirement:one",
                "state": "covered",
                "evidence_aliases": ["E1"],
                "support_summary": "E1 supports the requested fact.",
            }
        ],
    }

    class RecoveringRuntime:
        registrations: ClassVar[dict[SemanticTaskKind, object]] = {
            SemanticTaskKind.evidence_assessment: object(),
        }

        def __init__(self) -> None:
            self.calls = 0
            self.prompts: list[str] = []

        def invoke(self, invocation):
            self.calls += 1
            self.prompts.append(invocation.prompt)
            if self.calls == 1:
                raise SemanticInvalidOutputError(
                    "schema-invalid output after local repair"
                )
            return SimpleNamespace(proposal=valid)

    runtime = RecoveringRuntime()
    assessor = SemanticEvidenceAssessor(runtime)  # type: ignore[arg-type]

    result = assessor.assess(
        plan=plan,
        requirements=requirements,
        coverage=coverage,
        admitted_evidence_ids=("evidence:one",),
        source_text_by_evidence_id={"evidence:one": "The supported fact is present."},
    )

    assert result.status == SufficiencyStatus.sufficient
    assert runtime.calls == 2
    assert assessor.last_closure_error_codes == ("invalid_output",)
    assert "SCHEMA RECOVERY" in runtime.prompts[1]


def test_evidence_assessment_immediately_closes_a_schema_valid_mismatch() -> None:
    inconsistent = {
        "status": "sufficient",
        "disposition": "answer",
        "assessed_requirement_ids": ["requirement:one", "requirement:two"],
        "relevant_evidence_aliases": ["E1"],
        "missing_requirement_ids": ["requirement:two"],
        "issue": "reasoning_uncertainty",
        "reasons": ["The source supports both requirements."],
        "requirement_coverage": [
            {
                "requirement_id": requirement_id,
                "state": "covered",
                "evidence_aliases": ["E1"],
                "support_summary": "E1 supports this requirement.",
                "gap_description": "",
                "adjacent_context_needed": False,
                "follow_up_focus": "",
            }
            for requirement_id in ("requirement:one", "requirement:two")
        ],
        "assessed_obligation_ids": ["obligation:one"],
        "missing_obligation_ids": [],
        "obligation_coverage": [
            {
                "obligation_id": "obligation:one",
                "state": "covered",
                "evidence_aliases": ["E1"],
                "support_summary": "E1 supports the obligation.",
                "gap_description": "",
                "follow_up_focus": "",
            }
        ],
    }
    identity = ModelExecutionIdentity(
        provider=SemanticProviderKind.test_stub,
        requested_model_id="stub",
        locality=SemanticLocality.in_process_test,
        client_name="stub",
        client_revision="1",
        client_digest="sha256:" + "7" * 64,
    )
    provider = StubSemanticProvider(
        identity=identity,
        responses=(StubSemanticResponse(output_json=json.dumps(inconsistent)),),
    )
    registrations = tuple(
        SemanticTaskRegistration(
            binding=item.binding.model_copy(
                update={"prompt_version": "ragi-evidence-assessment-prompt.v12"}
            ),
            output_model=SemanticObligationEvidenceAssessmentProposal,
        )
        if item.binding.task_kind == SemanticTaskKind.evidence_assessment
        else item
        for item in semantic_task_registrations(CODEX_SEMANTIC_PROFILE)
    )
    runtime = SemanticRuntime(
        semantic_profile_id="semantic-pipeline-test.v3",
        provider=provider,
        registrations=registrations,
        budget=CODEX_SEMANTIC_PROFILE.budget,
    )
    generation = GenerationRef(
        generation_id="generation:closure-normalization",
        manifest_digest="sha256:" + "1" * 64,
        corpus_root_digest="sha256:" + "2" * 64,
        activation_sequence=1,
    )
    plan = ReasoningPlan(
        request_id="request:closure-normalization",
        generation=generation,
        hops=[PlanHop(hop_id="hop:one", question="Explain both requirements.")],
        rationale="Retrieve evidence for both requirements.",
        required_answer_shape="A complete explanation of both requirements.",
        retrieval_obligations=[
            RetrievalObligation(
                obligation_id="obligation:one",
                proposal_alias="O1",
                parent_requirement_ids=["requirement:one", "requirement:two"],
                evidence_need="Evidence supporting both requirements.",
                completion_criterion="Both requirements are supported.",
                query_expansions=["both requirements"],
                materiality=RetrievalObligationMateriality.material,
                explicit_question_subject=False,
                slot=1,
            )
        ],
    )
    requirements = tuple(
        EvidenceRequirement(requirement_id=requirement_id, hop_id="hop:one")
        for requirement_id in ("requirement:one", "requirement:two")
    )
    coverage = CoverageReport(
        request_id="request:closure-normalization",
        generation_id="generation:closure-normalization",
        requirements=tuple(
            RequirementCoverage(
                requirement_id=requirement.requirement_id,
                state=RequirementCoverageState.covered,
                evidence_ids=("evidence:one",),
                document_ids=("document:one",),
            )
            for requirement in requirements
        ),
        overall="complete",
    )
    assessor = SemanticEvidenceAssessor(
        runtime,
        conservative_structured_closure=True,
        immediate_structured_closure=True,
    )

    result = assessor.assess(
        plan=plan,
        requirements=requirements,
        coverage=coverage,
        admitted_evidence_ids=("evidence:one",),
        source_text_by_evidence_id={"evidence:one": "One source supports both."},
    )

    assert result.status == SufficiencyStatus.sufficient
    assert result.disposition == AnswerDisposition.answer
    assert result.assessed_requirement_ids == (
        "requirement:one",
        "requirement:two",
    )
    assert assessor.last_closure_normalized is True
    assert assessor.last_closure_error_codes == ("missing_coverage_mismatch",)


def test_v13_evidence_assessment_requires_every_premise_for_a_comparison() -> None:
    generation = GenerationRef(
        generation_id="generation:premise-complete",
        manifest_digest="sha256:" + "1" * 64,
        corpus_root_digest="sha256:" + "2" * 64,
        activation_sequence=1,
    )
    plan = ReasoningPlan(
        request_id="request:premise-complete",
        generation=generation,
        hops=[
            PlanHop(
                hop_id="hop:comparison",
                question="Explain the difference between the two documented responses.",
                search_queries=("documented response difference",),
            )
        ],
        rationale="Retrieve both premises needed for the comparison.",
        required_answer_shape="A source-grounded comparison.",
    )
    requirement = EvidenceRequirement(
        requirement_id="requirement:comparison",
        hop_id="hop:comparison",
    )
    coverage = CoverageReport(
        request_id=plan.request_id,
        generation_id=generation.generation_id,
        requirements=(
            RequirementCoverage(
                requirement_id=requirement.requirement_id,
                state=RequirementCoverageState.covered,
                evidence_ids=("evidence:left", "evidence:right"),
                document_ids=("document:one",),
            ),
        ),
        overall="complete",
    )
    proposal = {
        "status": "sufficient",
        "disposition": "answer",
        "assessed_requirement_ids": [requirement.requirement_id],
        "relevant_evidence_aliases": ["E1", "E2"],
        "missing_requirement_ids": [],
        "issue": "none",
        "reasons": ["The two passages jointly support the comparison."],
        "requirement_coverage": [
            {
                "requirement_id": requirement.requirement_id,
                "state": "covered",
                "evidence_aliases": ["E1", "E2"],
                "support_summary": "Both distinct premises are present.",
                "gap_description": "",
                "adjacent_context_needed": False,
                "follow_up_focus": "",
            }
        ],
    }

    class RecordingRuntime:
        def __init__(self) -> None:
            self.registrations = {
                item.binding.task_kind: item
                for item in semantic_task_registrations(CODEX_SEMANTIC_PROFILE_V13)
            }
            self.prompts: list[str] = []

        def invoke(self, invocation):
            self.prompts.append(invocation.prompt)
            return SimpleNamespace(proposal=proposal)

    runtime = RecordingRuntime()
    result = SemanticEvidenceAssessor(runtime).assess(  # type: ignore[arg-type]
        plan=plan,
        requirements=(requirement,),
        coverage=coverage,
        admitted_evidence_ids=("evidence:left", "evidence:right"),
        source_text_by_evidence_id={
            "evidence:left": "The first subject cannot move.",
            "evidence:right": "The second subject may relocate.",
        },
    )

    assert result.status == SufficiencyStatus.sufficient
    assert result.referenced_evidence_ids == ("evidence:left", "evidence:right")
    assert "retain every\nnon-redundant passage needed to establish both sides" in (
        runtime.prompts[0]
    )
    assert "One passage that establishes only one side is not complete coverage" in (
        runtime.prompts[0]
    )


def test_semantic_rejection_preserves_content_free_model_call_diagnostics() -> None:
    sufficient = """{"status":"sufficient","disposition":"answer","assessed_requirement_ids":["requirement:source-hop-1"],"relevant_evidence_aliases":["E1"],"missing_requirement_ids":[],"issue":"none","reasons":["The passage answers the requirement."]}"""
    responses = (
        sufficient,
        sufficient,
        """{"claims":[{"claim_alias":"C1","text":"The calibrated valve opens at 80 degrees Celsius.","exact_quote":"The calibrated valve opens at 80 degrees Celsius.","evidence_aliases":["E1"],"requirement_aliases":["R1"],"qualifiers":["calibrated"]}]}""",
        """{"units":[{"text":"Every valve opens at 80 degrees Celsius.","claim_aliases":["C1"],"requirement_aliases":["R1"],"unit_kind":"direct_answer"}],"limitations":[]}""",
        """{"accepted":false,"unsupported_unit_indexes":[0],"finding_codes":["unsupported_generalization"],"reasons":["The answer is broader than C1."],"unit_reviews":[{"unit_index":0,"decision":"unsupported","claim_aliases":["C1"],"reasons":["C1 applies only to the calibrated valve."]}]}""",
        """{"units":[{"text":"All calibrated valves open at 80 degrees Celsius.","claim_aliases":["C1"],"requirement_aliases":["R1"],"unit_kind":"direct_answer"}],"limitations":[]}""",
        """{"accepted":false,"unsupported_unit_indexes":[0],"finding_codes":["unsupported_generalization"],"reasons":["The revision is still broader than C1."],"unit_reviews":[{"unit_index":0,"decision":"unsupported","claim_aliases":["C1"],"reasons":["C1 supports one valve, not all calibrated valves."]}]}""",
        """{"units":[{"text":"Calibrated valves open at 80 degrees Celsius.","claim_aliases":["C1"],"requirement_aliases":["R1"],"unit_kind":"direct_answer"}],"limitations":[]}""",
        """{"accepted":false,"unsupported_unit_indexes":[0],"finding_codes":["unsupported_generalization"],"reasons":["The final revision is still broader than C1."],"unit_reviews":[{"unit_index":0,"decision":"unsupported","claim_aliases":["C1"],"reasons":["C1 supports one calibrated valve, not calibrated valves generally."]}]}""",
    )
    identity = ModelExecutionIdentity(
        provider=SemanticProviderKind.test_stub,
        requested_model_id="stub",
        locality=SemanticLocality.in_process_test,
        client_name="stub",
        client_revision="1",
        client_digest="sha256:" + "9" * 64,
    )
    runtime = SemanticRuntime(
        semantic_profile_id="semantic-rejection-test.v1",
        provider=StubSemanticProvider(
            identity=identity,
            responses=tuple(StubSemanticResponse(output_json=item) for item in responses),
        ),
        registrations=semantic_task_registrations(CODEX_SEMANTIC_PROFILE_V2),
        budget=CODEX_SEMANTIC_PROFILE_V2.budget,
        call_record_sink=InMemorySemanticCallRecordSink(),
        enable_exact_in_run_reuse=True,
    )

    result = DeterministicRequestRunner(
        providers=(_Provider(),),
        reader_variant=ReaderVariant.claim_plan,
        semantic_sufficiency_assessor=SemanticEvidenceAssessor(runtime),
        semantic_answer_slice=SemanticAnswerSlice(runtime),
    ).run(
        RunnerRequest(
            request_id="request:semantic-rejection",
            user_query="When does the calibrated valve open?",
            generation=GenerationRef(
                generation_id="generation:semantic-rejection",
                manifest_digest="sha256:" + "3" * 64,
                corpus_root_digest="sha256:" + "4" * 64,
                activation_sequence=1,
            ),
            reader_profile_id="semantic-rejection-test.v1",
            semantic_pipeline_profile_id="semantic-rejection-test.v1",
            semantic_authoritative=True,
            minimum_query_term_overlap=0,
        )
    )

    assert result.terminal_outcome.kind == TerminalOutcomeKind.insufficient_evidence
    diagnostics = result.provider_diagnostics["semantic_answer"]
    assert diagnostics["completed_call_count"] == 8
    assert len(diagnostics["call_records"]) == 10
    assert sum(not record["provider_call"] for record in diagnostics["call_records"]) == 1
    assert all("prompt" not in record for record in diagnostics["call_records"])
    assert all(
        set(record)
        == {
            "schema_version",
            "sequence",
            "stage",
            "round_number",
            "proposed_action",
            "selected_action",
            "reason_codes",
            "requirement_aliases",
            "answer_unit_indexes",
            "release_checkpoint_available",
        }
        for record in diagnostics["decision_records"]
    )


@pytest.mark.parametrize(
    ("authorized_status", "paper_result"),
    [(SufficiencyStatus.partial, None), (SufficiencyStatus.conflicting, None),
     (SufficiencyStatus.partial, "empty"), (SufficiencyStatus.partial, "offline"),
     (SufficiencyStatus.partial, "outside")],
)
def test_promoted_semantic_route_preserves_authorized_qualified_answer(
    authorized_status: SufficiencyStatus, paper_result: str | None,
) -> None:
    question = "How does the valve operate, and how was it experimentally validated?"
    plan = QuestionRequirementPlan(
        plan_id="question-requirement-plan:qualified-partial-fixture",
        query_digest=text_digest(question),
        answer_shape="Explain the supported method and identify any material evidence gap.",
        requirements=[
            AnswerRequirement(
                requirement_id="requirement:valve:r1",
                kind=RequirementKind.requested_item,
                query_anchor=question,
                requested_value="When the calibrated valve opens",
                slot=1,
                citation_decision=CitationDecision.required,
            ),
            AnswerRequirement(
                requirement_id="requirement:valve:r2",
                kind=RequirementKind.requested_item,
                query_anchor="How the valve was experimentally validated",
                requested_value="How the valve was experimentally validated",
                slot=2,
                citation_decision=CitationDecision.required,
            ),
        ],
        planner_version="semantic-question-planner.v1",
        proposal_version="semantic-question-plan-proposal.v1",
    )

    class _PartialAssessor:
        last_proposal: SimpleNamespace | None = None
        last_referenced_evidence_ids = ("source-leaf:semantic",)

        def assess(self, **_kwargs: object) -> SemanticSufficiencyProposal:
            self.last_proposal = SimpleNamespace(
                missing_requirement_ids=("requirement:valve:r2",)
            )
            return SemanticSufficiencyProposal(
                status=authorized_status,
                disposition=AnswerDisposition.qualified_answer,
                assessed_requirement_ids=("requirement:valve:r1", "requirement:valve:r2"),
                referenced_evidence_ids=("source-leaf:semantic",),
                referenced_document_ids=("document:semantic",),
                reasons=(
                    "The source supports the operating threshold but not the "
                    "experimental validation method.",
                ),
            )

    responses = (
        """{"claims":[{"claim_alias":"C1","text":"The calibrated valve opens at 80 degrees Celsius.","exact_quote":"The calibrated valve opens at 80 degrees Celsius.","evidence_aliases":["E1"],"requirement_aliases":["R1"],"qualifiers":[]}]}""",
        """{"units":[{"text":"The calibrated valve opens at 80 degrees Celsius.","claim_aliases":["C1"],"requirement_aliases":["R1"],"unit_kind":"direct_answer"}],"limitations":["The supplied evidence does not establish the experimental validation method requested by R2."]}""",
        """{"accepted":true,"unsupported_unit_indexes":[],"finding_codes":[],"reasons":["The answer unit is directly supported."],"unit_reviews":[{"unit_index":0,"decision":"supported","claim_aliases":["C1"],"reasons":["C1 and E1 support the answer unit."]}]}""",
        """{"action":"publish_partial","missing_requirement_aliases":["R2"],"reasons":["The answer cannot complete R2 from the supplied evidence."]}""",
    )
    identity = ModelExecutionIdentity(
        provider=SemanticProviderKind.test_stub,
        requested_model_id="stub",
        locality=SemanticLocality.in_process_test,
        client_name="stub",
        client_revision="1",
        client_digest="sha256:" + "6" * 64,
    )
    runtime = SemanticRuntime(
        semantic_profile_id="semantic-qualified-partial-test.v1",
        provider=StubSemanticProvider(
            identity=identity,
            responses=tuple(StubSemanticResponse(output_json=item) for item in responses),
        ),
        registrations=semantic_task_registrations(CODEX_SEMANTIC_PROFILE_V2),
        budget=CODEX_SEMANTIC_PROFILE_V2.budget,
    )

    class MissingPaperProvider(_Provider):
        def retrieve_corrective_scoped(self, query, *, generation, allowed_document_ids):
            assert allowed_document_ids == {"document:missing"}
            if paper_result == "empty":
                return RetrievalObservation(provider_name=self.name, source_leaves=(), answer_text="")
            if paper_result == "offline":
                raise OSError("Paper search unavailable")
            return self.retrieve(query, generation=generation)

    if paper_result:
        plan = plan.model_copy(update={
            "adaptive_context_modes": (AdaptiveContextMode.multi_scope,),
            "adaptive_context_document_ids": ("document:semantic", "document:missing"),
        })

    result = DeterministicRequestRunner(
        providers=(MissingPaperProvider() if paper_result else _Provider(),),
        follow_up_proposer=SimpleNamespace(propose=lambda **_: None) if paper_result else None,
        reader_variant=ReaderVariant.claim_plan,
        semantic_sufficiency_assessor=_PartialAssessor(),
        semantic_answer_slice=SemanticAnswerSlice(runtime),
    ).run(
        RunnerRequest(
            request_id="request:semantic-qualified-partial",
            user_query=question,
            generation=GenerationRef(
                generation_id="generation:semantic-qualified-partial",
                manifest_digest="sha256:" + "5" * 64,
                corpus_root_digest="sha256:" + "4" * 64,
                activation_sequence=1,
            ),
            reader_profile_id="semantic-qualified-partial-test.v1",
            semantic_pipeline_profile_id="semantic-qualified-partial-test.v1",
            semantic_authoritative=True,
            allow_qualified_unresolved_answers=True,
            question_requirement_plan=plan,
            authenticated_navigation_document_ids=frozenset(plan.adaptive_context_document_ids),
            navigation_generation_id="generation:semantic-qualified-partial",
            budget=RequestBudget(retry_limit=0),
            minimum_query_term_overlap=0,
        )
    )

    if paper_result == "outside":
        assert result.terminal_outcome.kind == TerminalOutcomeKind.security_blocked
        return
    if paper_result:
        assert result.snapshot.retrieval_rounds == 2
        assert result.provider_diagnostics["missing_required_documents_at_writer"] == ("document:missing",)
        assert any("do not cover every document" in prompt for prompt in runtime.provider.prompts)
    assert result.terminal_outcome.kind == TerminalOutcomeKind.partial_answer
    assert result.terminal_outcome.answer_text
    assert result.terminal_outcome.user_message == (
        "The answer covers the supported parts of the question. The evidence "
        "limitations below identify what the supplied sources did not establish."
    )
    assert result.provider_diagnostics["sufficiency_decision"]["disposition"] == (
        "qualified_answer"
    )
    assert result.provider_diagnostics["semantic_answer"]["usefulness_action"] == (
        "publish_partial"
    )
    provider = runtime.provider
    assert isinstance(provider, StubSemanticProvider)
    assert any("AUTHORIZED ANSWER DISPOSITION\nqualified_answer" in item for item in provider.prompts)
    assert any(
        'KNOWN UNRESOLVED REQUIREMENTS\n["R2"]' in item
        for item in provider.prompts
    )

    if paper_result:
        return

    rejecting_runtime = SemanticRuntime(
        semantic_profile_id="semantic-qualified-partial-rejection-test.v1",
        provider=StubSemanticProvider(
            identity=identity,
            responses=tuple(
                StubSemanticResponse(output_json=item)
                for item in (
                    *responses[:-1],
                    """{"action":"reject_invalid","missing_requirement_aliases":["R2"],"reasons":["The supported text is not a usable answer."]}""",
                )
            ),
        ),
        registrations=semantic_task_registrations(CODEX_SEMANTIC_PROFILE_V2),
        budget=CODEX_SEMANTIC_PROFILE_V2.budget,
    )
    rejected = DeterministicRequestRunner(
        providers=(_Provider(),),
        reader_variant=ReaderVariant.claim_plan,
        semantic_sufficiency_assessor=_PartialAssessor(),
        semantic_answer_slice=SemanticAnswerSlice(rejecting_runtime),
    ).run(
        RunnerRequest(
            request_id="request:semantic-qualified-partial-rejected",
            user_query=question,
            generation=GenerationRef(
                generation_id="generation:semantic-qualified-partial-rejected",
                manifest_digest="sha256:" + "3" * 64,
                corpus_root_digest="sha256:" + "2" * 64,
                activation_sequence=1,
            ),
            reader_profile_id="semantic-qualified-partial-rejection-test.v1",
            semantic_pipeline_profile_id=(
                "semantic-qualified-partial-rejection-test.v1"
            ),
            semantic_authoritative=True,
            allow_qualified_unresolved_answers=True,
            question_requirement_plan=plan,
            minimum_query_term_overlap=0,
        )
    )

    assert rejected.terminal_outcome.kind == TerminalOutcomeKind.partial_answer
    assert rejected.terminal_outcome.answer_text
    assert rejected.semantic_answer is not None
    assert rejected.semantic_answer.processing_notes


@pytest.mark.parametrize("navigation_binding", ["absent", "current", "stale", "required_pair"])
def test_semantic_gap_after_corrective_retrieval_is_recovered_before_drafting(navigation_binding: str) -> None:
    question = "What retention period applies, and what review process governs it?"
    period_id = "requirement:retention:r1"
    review_id = "requirement:retention:r2"
    plan = QuestionRequirementPlan(
        plan_id="question-requirement-plan:semantic-corrective-recheck",
        query_digest=text_digest(question),
        answer_shape="State the period and the review process.",
        requirements=[
            AnswerRequirement(
                requirement_id=period_id,
                kind=RequirementKind.requested_item,
                query_anchor="retention period",
                requested_value="The applicable retention period",
                slot=1,
                citation_decision=CitationDecision.required,
            ),
            AnswerRequirement(
                requirement_id=review_id,
                kind=RequirementKind.requested_item,
                query_anchor="review process",
                requested_value="The process that reviews the retention policy",
                slot=2,
                citation_decision=CitationDecision.required,
            ),
        ],
        planner_version="semantic-question-planner.v1",
        proposal_version="semantic-question-plan-proposal.v1",
        adaptive_context_modes=[AdaptiveContextMode.multi_scope],
        decomposed_scope_reading_required=True,
        adaptive_context_document_ids=("document:period",),
    )

    required_pair = navigation_binding == "required_pair"
    if required_pair:
        plan = plan.model_copy(update={
            "adaptive_context_modes": (AdaptiveContextMode.multi_scope, AdaptiveContextMode.document_complete),
            "adaptive_context_document_ids": ("document:period", "document:review"),
            "retrieval_scope": DocumentRetrievalScope.document_complete,
            "decomposed_scope_reading_required": False,
        })

    class CorrectiveProvider:
        name = "semantic-corrective-recheck-corpus"

        def __init__(self) -> None:
            self.queries: list[str] = []
            self.novel_queries: list[tuple[str, frozenset[str]]] = []

        def retrieve(self, query: str, *, generation: GenerationRef) -> RetrievalObservation:
            self.queries.append(query)
            if query == "policy governance oversight":
                suffix = "decoy"
                text = "The policy applies to all departments and is published centrally."
            elif query in {"retention committee annual review procedure", "Find the retention policy review procedure."}:
                suffix = "review"
                text = "The records committee reviews the retention policy every year."
            else:
                suffix = "period"
                text = "Records must be retained for seven years."
            leaf = SourceLeafRef(
                evidence_id=f"source-leaf:{suffix}",
                generation_id=generation.generation_id,
                document_id="document:period" if navigation_binding == "current" else f"document:{suffix}",
                leaf_id=f"leaf:{suffix}",
                citation_label=f"[Synthetic policy {suffix}]",
                content_digest=text_digest(text),
                extraction_assurance=ExtractionAssurance.verified,
                element_ids=[f"element:{suffix}"],
                region_ids=[f"region:{suffix}"],
            )
            return RetrievalObservation(
                provider_name=self.name,
                source_leaves=(leaf,),
                answer_text="",
                returned_text_by_evidence_id={leaf.evidence_id: text},
                source_policy_records=(
                    SourcePolicyRecord(
                        evidence_id=leaf.evidence_id,
                        generation_id=leaf.generation_id,
                        document_id=leaf.document_id,
                        content_digest=leaf.content_digest,
                    ),
                ),
            )

        def retrieve_corrective_scoped(self, query, *, generation, allowed_document_ids):
            assert required_pair
            assert allowed_document_ids == {"document:review"}
            assert query == "Find the retention policy review procedure."
            return self.retrieve(query, generation=generation)

        def retrieve_excluding(
            self,
            query: str,
            *,
            generation: GenerationRef,
            excluded_document_ids: frozenset[str],
        ) -> RetrievalObservation:
            self.novel_queries.append((query, excluded_document_ids))
            observation = self.retrieve(query, generation=generation)
            assert all(leaf.document_id not in excluded_document_ids for leaf in observation.source_leaves)
            return observation

    class RequirementAwareAssessor:
        last_proposal: SimpleNamespace | None = None
        last_referenced_evidence_ids: tuple[str, ...] = ()

        def assess(self, **kwargs: object) -> SemanticSufficiencyProposal:
            source_text = kwargs["source_text_by_evidence_id"]
            source_documents = kwargs["source_document_id_by_evidence_id"]
            assert isinstance(source_text, dict)
            assert isinstance(source_documents, dict)
            self.last_referenced_evidence_ids = tuple(source_text)
            period_evidence = next(
                evidence_id
                for evidence_id, text in source_text.items()
                if "seven years" in text
            )
            review_evidence = next(
                (
                    evidence_id
                    for evidence_id, text in source_text.items()
                    if "committee reviews" in text
                ),
                None,
            )
            if review_evidence is None:
                self.last_proposal = SimpleNamespace(missing_requirement_ids=(review_id,))
                return SemanticSufficiencyProposal(
                    status=SufficiencyStatus.partial,
                    disposition=AnswerDisposition.qualified_answer,
                    assessed_requirement_ids=(period_id, review_id),
                    referenced_evidence_ids=(period_evidence,),
                    referenced_document_ids=tuple(dict.fromkeys(source_documents.values())),
                    issue=AnswerabilityIssue.retrieval_absence,
                    reasons=("The review procedure remains unsupported.",),
                    requirement_findings=(
                        SemanticRequirementCoverageFinding(
                            requirement_id=period_id,
                            state=SemanticRequirementCoverageState.covered,
                            evidence_ids=(period_evidence,),
                            support_summary="The period is stated directly.",
                        ),
                        SemanticRequirementCoverageFinding(
                            requirement_id=review_id,
                            state=SemanticRequirementCoverageState.missing_recoverable,
                            gap_description="The admitted text does not describe a review.",
                            follow_up_focus="Find the retention policy review procedure.",
                        ),
                    ),
                )
            self.last_proposal = SimpleNamespace(missing_requirement_ids=())
            return SemanticSufficiencyProposal(
                status=SufficiencyStatus.sufficient,
                disposition=AnswerDisposition.answer,
                assessed_requirement_ids=(period_id, review_id),
                referenced_evidence_ids=(period_evidence, review_evidence),
                referenced_document_ids=tuple(dict.fromkeys(source_documents.values())),
                issue=AnswerabilityIssue.none,
                reasons=("Both requested facts are directly supported.",),
                requirement_findings=(
                    SemanticRequirementCoverageFinding(
                        requirement_id=period_id,
                        state=SemanticRequirementCoverageState.covered,
                        evidence_ids=(period_evidence,),
                        support_summary="The period is stated directly.",
                    ),
                    SemanticRequirementCoverageFinding(
                        requirement_id=review_id,
                        state=SemanticRequirementCoverageState.covered,
                        evidence_ids=(review_evidence,),
                        support_summary="The annual committee review is stated directly.",
                    ),
                ),
            )

    class TwoRoundFollowUp:
        def propose(
            self,
            *,
            plan: ReasoningPlan,
            coverage: CoverageReport,
            round_number: int,
        ) -> FollowUpProposal | None:
            del plan
            missing_ids = tuple(
                item.requirement_id
                for item in coverage.requirements
                if item.state != RequirementCoverageState.covered
            )
            if not missing_ids:
                return None
            query = (
                "policy governance oversight"
                if round_number == 1
                else "retention committee annual review procedure"
            )
            return FollowUpProposal(
                proposal_id=f"follow-up:{round_number}",
                query=query,
                requirement_ids=missing_ids,
            )

    responses = (
        json.dumps(
            {
                "claims": [
                    {
                        "claim_alias": "C1",
                        "text": "Records must be retained for seven years.",
                        "exact_quote": "Records must be retained for seven years.",
                        "requirement_aliases": ["R1"],
                        "qualifiers": [],
                    },
                    {
                        "claim_alias": "C2",
                        "text": "The records committee reviews the retention policy every year.",
                        "exact_quote": "The records committee reviews the retention policy every year.",
                        "requirement_aliases": ["R2"],
                        "qualifiers": [],
                    },
                ]
            }
        ),
        json.dumps(
            {
                "units": [
                    {
                        "text": "Records must be retained for seven years.",
                        "claim_aliases": ["C1"],
                        "requirement_aliases": ["R1"],
                        "unit_kind": "direct_answer",
                    },
                    {
                        "text": "The records committee reviews the retention policy every year.",
                        "claim_aliases": ["C2"],
                        "requirement_aliases": ["R2"],
                        "unit_kind": "direct_answer",
                    },
                ],
                "limitations": [],
            }
        ),
        json.dumps(
            {
                "accepted": True,
                "unsupported_unit_indexes": [],
                "finding_codes": [],
                "reasons": ["Both units are directly supported."],
                "unit_reviews": [
                    {
                        "unit_index": 0,
                        "decision": "supported",
                        "claim_aliases": ["C1"],
                        "reasons": ["C1 supports this unit."],
                    },
                    {
                        "unit_index": 1,
                        "decision": "supported",
                        "claim_aliases": ["C2"],
                        "reasons": ["C2 supports this unit."],
                    },
                ],
            }
        ),
        json.dumps(
            {
                "action": "accept",
                "missing_requirement_aliases": [],
                "reasons": ["Both material requirements are fulfilled."],
            }
        ),
    )
    identity = ModelExecutionIdentity(
        provider=SemanticProviderKind.test_stub,
        requested_model_id="stub",
        locality=SemanticLocality.in_process_test,
        client_name="stub",
        client_revision="1",
        client_digest="sha256:" + "8" * 64,
    )
    class QuoteBoundProvider(StubSemanticProvider):
        def invoke(self, *, prompt, binding, **kwargs):
            response = super().invoke(prompt=prompt, binding=binding, **kwargs)
            if binding.task_kind != SemanticTaskKind.claim_extraction:
                return response
            sources = re.findall(r'<source alias="(E\d+)">\n(.*?)\n</source>', prompt, re.DOTALL)
            payload = json.loads(response.output_json)
            for claim in payload["claims"]:
                alias, = [alias for alias, text in sources if text == claim["exact_quote"]]
                claim["evidence_aliases"] = [alias]
            return response.model_copy(update={"output_json": json.dumps(payload)})

    runtime = SemanticRuntime(
        semantic_profile_id="semantic-corrective-recheck-test.v1",
        provider=QuoteBoundProvider(
            identity=identity,
            responses=tuple(StubSemanticResponse(output_json=item) for item in responses),
        ),
        registrations=semantic_task_registrations(CODEX_SEMANTIC_PROFILE_V2),
        budget=CODEX_SEMANTIC_PROFILE_V2.budget,
    )
    provider = CorrectiveProvider()
    result = DeterministicRequestRunner(
        providers=(provider,),
        reader_variant=ReaderVariant.claim_plan,
        follow_up_proposer=TwoRoundFollowUp(),
        semantic_sufficiency_assessor=RequirementAwareAssessor(),
        semantic_answer_slice=SemanticAnswerSlice(
            runtime,
            recover_qualified_named_gap_before_draft=True,
        ),
    ).run(
        RunnerRequest(
            request_id="request:semantic-corrective-recheck",
            user_query=question,
            generation=GenerationRef(
                generation_id="generation:semantic-corrective-recheck",
                manifest_digest="sha256:" + "1" * 64,
                corpus_root_digest="sha256:" + "2" * 64,
                activation_sequence=1,
            ),
            reader_profile_id="semantic-corrective-recheck-test.v1",
            semantic_pipeline_profile_id="semantic-corrective-recheck-test.v1",
            semantic_authoritative=True,
            allow_qualified_unresolved_answers=True,
            question_requirement_plan=plan,
            authenticated_navigation_document_ids=(frozenset() if navigation_binding == "absent" else frozenset(plan.adaptive_context_document_ids)),
            navigation_generation_id=("generation:semantic-corrective-recheck" if navigation_binding in {"current", "required_pair"} else "generation:stale"),
            minimum_query_term_overlap=0,
            budget=RequestBudget(max_retrieval_rounds=3),
        )
    )

    assert result.terminal_outcome.kind == TerminalOutcomeKind.completed
    assert set(result.terminal_outcome.evidence_ids) == {"source-leaf:period", "source-leaf:review"}
    assert result.semantic_answer is not None
    assert result.semantic_answer.factual_review.accepted
    if required_pair:
        assert result.snapshot.retrieval_rounds == 2
        assert provider.queries == [question, "Find the retention policy review procedure."]
        assert result.provider_diagnostics["corrective_retrieval"][0]["document_ids"] == ("document:review",)
        return
    assert result.snapshot.retrieval_rounds == 3
    assert "policy governance oversight" in provider.queries
    assert "retention committee annual review procedure" in provider.queries
    assert provider.novel_queries == ([] if navigation_binding == "current" else [
        ("policy governance oversight", frozenset({"document:period"})),
        (
            "retention committee annual review procedure",
            frozenset({"document:period"}),
        ),
    ])
    assert result.provider_diagnostics["sufficiency_decision"]["status"] == "sufficient"


def test_semantic_question_planner_preserves_model_requirements_without_rule_rewrite(tmp_path) -> None:
    question = "How should a team model, validate, and communicate a complex system?"
    proposal_payload = {
        "question_digest": text_digest(question),
        "user_goal": "Help a team carry out and explain a defensible modelling process.",
        "scope_and_depth": "Cover construction, validation, and communication with practical reasoning.",
        "answer_shape": "A structured explanation covering modelling, validation, and communication.",
        "organization_guidance": "Connect the three activities as one iterative process.",
        "retrieval_scope": "focused",
        "clarification_required": False,
        "clarification_reason": "The requested scope is broad but clear.",
        "requirements": [
            {
                "alias": "R1",
                "requested_value": "How to construct a useful model of a complex system",
                "materiality_reason": "Construction establishes what is being represented.",
                "evidence_needed": "Source material describing model construction.",
                "expected_contribution": "Explain model construction.",
                "completion_criterion": "Describe a defensible construction process.",
                "task_role": "method",
                "query_expansions": ["model construction", "complex systems modelling"],
                "dependency_aliases": [],
                "material": True,
            },
            {
                "alias": "R2",
                "requested_value": "How to validate the model against evidence",
                "materiality_reason": "Validation tests whether the model is useful.",
                "evidence_needed": "Source material about validation and limitations.",
                "expected_contribution": "Explain validation.",
                "completion_criterion": "Describe validation methods and limitations.",
                "task_role": "method",
                "query_expansions": ["model validation", "empirical validation"],
                "dependency_aliases": ["R1"],
                "material": True,
            },
            {
                "alias": "R3",
                "requested_value": "How to communicate results and uncertainty",
                "materiality_reason": "The user asks how to communicate the analysis.",
                "evidence_needed": "Source material about results and uncertainty.",
                "expected_contribution": "Explain communication of findings.",
                "completion_criterion": "Describe communication of uncertainty and limits.",
                "task_role": "interpretation",
                "query_expansions": ["communicating uncertainty", "model results"],
                "dependency_aliases": ["R1", "R2"],
                "material": True,
            },
        ],
    }
    response = json.dumps(proposal_payload)
    proposal_digest = canonical_digest(
        SemanticQuestionPlanProposal.model_validate(proposal_payload)
    )
    review_response = json.dumps(
        {
            "question_digest": text_digest(question),
            "proposed_contract_digest": proposal_digest,
            "action": "accept",
            "missing_or_under_specified_aliases": [],
            "unnecessary_or_overreaching_aliases": [],
            "inconsistencies": [],
            "reasons": ["The contract is complete and proportionate."],
            "revision_instructions": [],
        }
    )
    identity = ModelExecutionIdentity(
        provider=SemanticProviderKind.test_stub,
        requested_model_id="stub",
        locality=SemanticLocality.in_process_test,
        client_name="stub",
        client_revision="1",
        client_digest="sha256:" + "8" * 64,
    )
    provider = StubSemanticProvider(
        identity=identity,
        responses=(
            StubSemanticResponse(output_json=response),
            StubSemanticResponse(output_json=review_response),
        ),
    )
    from super_rag.semantic.invocation_audit import SemanticInvocationAuditLimits
    from tests.unit.test_super_rag_pilot_invocation_audit import capture

    owner = capture(
        tmp_path,
        semantic_profile_id="semantic-question-plan-test.v1",
        audit_limits=SemanticInvocationAuditLimits(),
    )
    audit_sink = owner.sink_factory()
    call_records = InMemorySemanticCallRecordSink()
    runtime = SemanticRuntime(
        semantic_profile_id="semantic-question-plan-test.v1",
        provider=provider,
        registrations=semantic_task_registrations(CODEX_SEMANTIC_PROFILE),
        budget=CODEX_SEMANTIC_PROFILE.budget,
        call_record_sink=call_records,
        invocation_audit_sink=audit_sink,
        invocation_audit_limits=owner.audit_limits,
    )

    structure = StructureDiscoveryRecord(
        record_id="structure-record:one",
        generation_id="generation:one",
        document_id="document:one",
        source_leaf_id="leaf:heading:one",
        kind=StructureRecordKind.heading,
        label="Modelling and validation",
        label_digest=text_digest("Modelling and validation"),
        access_scope=("public",),
    )
    plan = SemanticQuestionPlanner(runtime).plan(
        user_query=question,
        request_id="request:invented",
        structure_records=(structure,),
        corpus_document_names=("systems.pdf",),
        corpus_document_ids=("document:one",),
    )

    started = [
        event for event in audit_sink.snapshot()
        if event["event_kind"] == "invocation_started"
    ]
    assert len(started) == 2
    assert [event["request_id"] for event in started] == [
        "request:invented", "request:invented",
    ]
    assert [event["task_id"] for event in started] == [
        f"planning:{text_digest(question)[-24:]}:answer-contract:1",
        f"planning:{text_digest(question)[-24:]}:contract-review:1:closure:1",
    ]
    assert [record.request_id for record in call_records.records] == [
        "request:invented", "request:invented",
    ]

    assert len(plan.requirements) == 3
    assert plan.retrieval_scope == "focused"
    assert [item.requested_value for item in plan.requirements] == [
        "How to construct a useful model of a complex system",
        "How to validate the model against evidence",
        "How to communicate results and uncertainty",
    ]
    assert plan.requirements[2].planning is not None
    assert plan.requirements[2].planning.dependency_requirement_ids == [
        plan.requirements[0].requirement_id,
        plan.requirements[1].requirement_id,
    ]
    assert "Modelling and validation" in provider.prompts[0]
    assert "navigation metadata, not answer evidence" in provider.prompts[0]
    assert "materially different readings" in provider.prompts[0]
    assert "silently collapses such readings" in provider.prompts[1]
    assert "retrieval_scope to document_complete" in provider.prompts[0]
    assert "taxonomy of question\nphrases" in provider.prompts[0]
    assert "minimally literal" in provider.prompts[0]
    assert "each independently retrievable subject available in the first search wave" in (
        provider.prompts[0]
    )
    planning_disclosure = call_records.records[0].disclosure
    assert planning_disclosure is not None
    assert [entry.document_id for entry in planning_disclosure.entries] == [
        "document:one",
        "document:one",
    ]
    assert [entry.source_kind for entry in planning_disclosure.entries] == [
        "document_name",
        "structure_label",
    ]
    assert all(
        entry.transformation == "json_string_encoded"
        for entry in planning_disclosure.entries
    )
    assert "retains its exact name from the\nquestion" in provider.prompts[0]
    assert "presentation guidance, not as a request\nfor every possible combination" in (
        provider.prompts[0]
    )
    assert "presentation groups into a cross-product" in provider.prompts[1]
    assert "does not require every section to\ncontain a member of every category" in (
        provider.prompts[0]
    )
    assert "several independent\nanswer dimensions" in provider.prompts[0]
    assert "ordinary lexical paraphrases" in provider.prompts[0]
    assert "dependencies that delay an explicitly requested" in provider.prompts[1]
    assert "how-can" not in provider.prompts[0]
    assert "What is X?" not in provider.prompts[0]
    assert plan.answer_contract_digest == proposal_digest
    assert plan.answer_contract_review_digest is not None


def test_semantic_question_planner_can_retain_benchmark_clarification_as_note() -> None:
    question = "What was the billing amount?"
    proposal = SemanticQuestionPlanProposal.model_validate(
        {
            "question_digest": text_digest(question),
            "scope_and_depth": "Answer the billing question from the source.",
            "answer_shape": "A source-grounded billing amount.",
            "retrieval_scope": "focused",
            "clarification_required": True,
            "clarification_reason": "The billing country or region is not specified.",
            "requirements": [
                {
                    "alias": "R1",
                    "requested_value": "The billing amount stated in the source",
                    "expected_contribution": "State the source's billing amount.",
                    "completion_criterion": "Identify the stated billing amount.",
                    "task_role": "direct",
                    "query_expansions": ["billing amount", "amount billed"],
                }
            ],
        }
    )
    retained = proposal.model_copy(
        update={
            "clarification_required": False,
            "clarification_reason": "",
            "scope_and_depth": (
                "Answer the billing question from the source.\n\n"
                "Planner clarification note: The billing country or region is not specified."
            ),
        }
    )
    review = {
        "question_digest": text_digest(question),
        "proposed_contract_digest": canonical_digest(retained),
        "action": "accept",
        "missing_or_under_specified_aliases": [],
        "unnecessary_or_overreaching_aliases": [],
        "inconsistencies": [],
        "reasons": ["The ambiguity is retained for downstream qualification."],
        "revision_instructions": [],
    }
    identity = ModelExecutionIdentity(
        provider=SemanticProviderKind.test_stub,
        requested_model_id="stub",
        locality=SemanticLocality.in_process_test,
        client_name="stub",
        client_revision="1",
        client_digest="sha256:" + "6" * 64,
    )
    provider = StubSemanticProvider(
        identity=identity,
        responses=(
            StubSemanticResponse(output_json=proposal.model_dump_json()),
            StubSemanticResponse(output_json=json.dumps(review)),
        ),
    )
    call_records = InMemorySemanticCallRecordSink()
    runtime = SemanticRuntime(
        semantic_profile_id=CODEX_SEMANTIC_PROFILE_V9.profile_id,
        provider=provider,
        registrations=semantic_task_registrations(CODEX_SEMANTIC_PROFILE_V9),
        budget=CODEX_SEMANTIC_PROFILE_V9.budget,
        call_record_sink=call_records,
    )

    plan = SemanticQuestionPlanner(runtime, allow_clarification=True).plan(
        user_query=question
    )

    assert len(call_records.records) == 2
    assert all(
        record.request_id == f"planning:{text_digest(question)[-24:]}"
        for record in call_records.records
    )

    assert "Planner clarification note: The billing country or region is not specified." in (
        plan.scope_and_depth
    )
    assert plan.requirements[0].requested_value == "The billing amount stated in the source"


@pytest.mark.parametrize(
    ("profile", "expected_compiler"),
    (
        (CODEX_SEMANTIC_PROFILE_V4, "semantic-question-planner.v2"),
        (CODEX_SEMANTIC_PROFILE_V22, "semantic-question-planner.v2"),
        (CODEX_SEMANTIC_PROFILE_V23, "semantic-question-planner.v3"),
        (CODEX_SEMANTIC_PROFILE_V24, "semantic-question-planner.v3"),
        (CODEX_SEMANTIC_PROFILE_V25, "semantic-question-planner.v3"),
        (CODEX_SEMANTIC_PROFILE_V26, "semantic-question-planner.v3"),
        (CODEX_SEMANTIC_PROFILE_V27, "semantic-question-planner.v3"),
        (CODEX_SEMANTIC_PROFILE_V28, "semantic-question-planner.v3"),
        (CODEX_SEMANTIC_PROFILE_V29, "semantic-question-planner.v3"),
    ),
)
def test_diversified_profiles_bind_standalone_query_lane_compiler(
    profile: SemanticPipelineProfile,
    expected_compiler: str,
) -> None:
    question = "Summarise the incident recovery and prevention measures."
    proposal = {
        "question_digest": text_digest(question),
        "answer_shape": "A source-grounded incident summary.",
        "retrieval_scope": "focused",
        "clarification_required": False,
        "clarification_reason": "The requested dimensions are clear.",
        "requirements": [
            {
                "alias": "R1",
                "requested_value": "How the incident ended",
                "expected_contribution": "Explain immediate recovery.",
                "completion_criterion": "State the recovery actions.",
                "task_role": "direct",
                "query_expansions": ["ended the outage", "restored service"],
            },
            {
                "alias": "R2",
                "requested_value": "Measures planned to prevent recurrence",
                "expected_contribution": "Explain planned prevention.",
                "completion_criterion": "State the planned prevention measures.",
                "task_role": "direct",
                "query_expansions": ["will prevent recurrence", "planned follow-up"],
            },
        ],
    }
    proposed = SemanticQuestionPlanProposal.model_validate(proposal)
    review = {
        "question_digest": proposed.question_digest,
        "proposed_contract_digest": canonical_digest(proposed),
        "action": "accept",
        "missing_or_under_specified_aliases": [],
        "unnecessary_or_overreaching_aliases": [],
        "inconsistencies": [],
        "reasons": ["The contract covers both requested dimensions."],
        "revision_instructions": [],
    }
    identity = ModelExecutionIdentity(
        provider=SemanticProviderKind.test_stub,
        requested_model_id="stub",
        locality=SemanticLocality.in_process_test,
        client_name="stub",
        client_revision="1",
        client_digest="sha256:" + "4" * 64,
    )
    provider = StubSemanticProvider(
        identity=identity,
        responses=(
            StubSemanticResponse(output_json=json.dumps(proposal)),
            StubSemanticResponse(output_json=json.dumps(review)),
        ),
    )
    runtime = SemanticRuntime(
        semantic_profile_id=profile.profile_id,
        provider=provider,
        registrations=semantic_task_registrations(profile),
        budget=profile.budget,
    )

    plan = SemanticQuestionPlanner(runtime).plan(user_query=question)

    assert plan.planner_version == expected_compiler
    assert "standalone lexical search" in provider.prompts[0]


def test_current_profile_schedules_every_material_retrieval_obligation() -> None:
    question = "What retention period applies, and how is the policy reviewed?"
    proposal = AdaptiveSemanticObligationQuestionPlanProposal(
        question_digest=text_digest(question),
        user_goal="Establish the retention period and its review process.",
        scope_and_depth="Answer both requested policy dimensions.",
        answer_shape="State the period and review process.",
        organization_guidance="State each requested fact with its evidence.",
        retrieval_scope=DocumentRetrievalScope.focused,
        clarification_required=False,
        requirements=(
            ConciseSemanticQuestionRequirementProposal(
                alias="R1",
                requested_value="The applicable retention period",
                expected_contribution="Establish the duration.",
                completion_criterion="The period is stated directly.",
                task_role="direct",
                query_expansions=("retention duration",),
            ),
            ConciseSemanticQuestionRequirementProposal(
                alias="R2",
                requested_value="The policy review process",
                expected_contribution="Establish how the policy is reviewed.",
                completion_criterion="The review process is stated directly.",
                task_role="direct",
                query_expansions=("policy review procedure",),
                dependency_aliases=("R1",),
            ),
        ),
        retrieval_obligations=(
            ConciseSemanticRetrievalObligationProposal(
                alias="O1",
                parent_requirement_aliases=("R1",),
                evidence_need="A direct statement of the retention period.",
                completion_criterion="The duration is retrieved.",
                query_expansions=("records retention duration",),
                materiality=RetrievalObligationMateriality.material,
                explicit_question_subject=True,
                question_anchor="retention period",
            ),
            ConciseSemanticRetrievalObligationProposal(
                alias="O2",
                parent_requirement_aliases=("R2",),
                evidence_need="A direct statement of the policy review process.",
                completion_criterion="The review process is retrieved.",
                query_expansions=("retention policy review procedure",),
                materiality=RetrievalObligationMateriality.material,
                explicit_question_subject=True,
                question_anchor="policy reviewed",
            ),
        ),
        effective_answer_detail=AnswerDetailPreference.standard,
        adaptive_context_modes=(AdaptiveContextMode.focused_passages,),
    )
    identity = ModelExecutionIdentity(
        provider=SemanticProviderKind.test_stub,
        requested_model_id="stub",
        locality=SemanticLocality.in_process_test,
        client_name="stub",
        client_revision="1",
        client_digest="sha256:" + "5" * 64,
    )
    runtime = SemanticRuntime(
        semantic_profile_id=CODEX_SEMANTIC_PROFILE_V56.profile_id,
        provider=StubSemanticProvider(
            identity=identity,
            responses=(StubSemanticResponse(output_json=proposal.model_dump_json()),),
        ),
        registrations=semantic_task_registrations(CODEX_SEMANTIC_PROFILE_V56),
        budget=CODEX_SEMANTIC_PROFILE_V56.budget,
    )

    plan = SemanticQuestionPlanner(runtime).plan(user_query=question)
    retrieval_plan = retrieval_query_plan_from_requirements(
        user_query=question,
        requirement_plan=plan,
    )

    assert plan.planner_version == SEMANTIC_QUESTION_PLANNING_COMPILER_V4_VERSION
    scheduled_obligations = {
        obligation_id
        for lane in retrieval_plan.lanes
        for obligation_id in lane.obligation_ids
    }
    assert scheduled_obligations == {
        obligation.obligation_id for obligation in plan.retrieval_obligations
    }


@pytest.mark.parametrize(
    ("profile", "field_specific_repair"),
    (
        (CODEX_SEMANTIC_PROFILE_V59, False),
        (CODEX_SEMANTIC_PROFILE_V60, True),
        (semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V76_ID), True),
    ),
    ids=("v59-rollback", "v60", "v76"),
)
def test_question_plan_retry_names_the_failed_model_invariant_without_rejected_text(
    profile: SemanticPipelineProfile,
    field_specific_repair: bool,
) -> None:
    question = "How do transit pricing and service frequency affect access?"
    invalid = {
        "question_digest": text_digest(question),
        "user_goal": "Explain how the two transport choices affect access.",
        "scope_and_depth": "Give a supported comparison of both choices.",
        "answer_shape": "A direct comparison with qualified implications.",
        "organization_guidance": "Explain each choice before comparing them.",
        "retrieval_scope": "focused",
        "clarification_required": False,
        "clarification_reason": "",
        "requirements": [
            {
                "alias": "R1",
                "requested_value": "The effect of transit pricing on access.",
                "materiality_reason": "The question explicitly asks about pricing.",
                "evidence_needed": "Evidence connecting pricing and access.",
                "expected_contribution": "Explain the pricing relationship.",
                "completion_criterion": "The relationship is supported.",
                "task_role": "comparison",
                "query_expansions": ["transit pricing access"],
                "dependency_aliases": [],
                "material": True,
            },
            {
                "alias": "R2",
                "requested_value": "The effect of service frequency on access.",
                "materiality_reason": "The question explicitly asks about frequency.",
                "evidence_needed": "Evidence connecting frequency and access.",
                "expected_contribution": "Explain the frequency relationship.",
                "completion_criterion": "The relationship is supported.",
                "task_role": "comparison",
                "query_expansions": ["service frequency access"],
                "dependency_aliases": [],
                "material": True,
            },
        ],
        "retrieval_obligations": [
            {
                "alias": "O1",
                "parent_requirement_aliases": ["R1"],
                "evidence_need": "Evidence about pricing and access.",
                "completion_criterion": "The pricing relationship is represented.",
                "query_expansions": ["urban access"],
                "materiality": "material",
                "explicit_question_subject": True,
                "question_anchor": "transit pricing",
            },
            {
                "alias": "O2",
                "parent_requirement_aliases": ["R2"],
                "evidence_need": "Evidence about frequency and access.",
                "completion_criterion": "The frequency relationship is represented.",
                "query_expansions": ["urban access"],
                "materiality": "material",
                "explicit_question_subject": True,
                "question_anchor": "service frequency",
            },
        ],
        "effective_answer_detail": "expanded",
        "answer_detail_resolution_reason": "",
        "adaptive_context_modes": ["focused_passages"],
        "adaptive_context_document_ids": [],
        "adaptive_context_section_labels": [],
        "decomposed_scope_reading_required": False,
        "long_form_architecture": None,
    }
    provider = StubSemanticProvider(
        identity=ModelExecutionIdentity(
            provider=SemanticProviderKind.test_stub,
            requested_model_id="stub",
            locality=SemanticLocality.in_process_test,
            client_name="stub",
            client_revision="1",
            client_digest="sha256:" + "6" * 64,
        ),
        responses=(
            StubSemanticResponse(output_json=json.dumps(invalid)),
            StubSemanticResponse(output_json=json.dumps(invalid)),
        ),
    )
    call_records = InMemorySemanticCallRecordSink()
    runtime = SemanticRuntime(
        semantic_profile_id=profile.profile_id,
        provider=provider,
        registrations=semantic_task_registrations(profile),
        budget=profile.budget,
        call_record_sink=call_records,
    )

    with pytest.raises(SemanticInvalidOutputError):
        SemanticQuestionPlanner(runtime).plan(
            user_query=question,
            requested_answer_detail=AnswerDetailPreference.expanded,
        )

    assert len(provider.prompts) == 2
    retry_instructions = provider.prompts[1].split(
        "The previous response did not match the required JSON schema.", 1
    )[1]
    assert "urban access" not in retry_instructions
    if field_specific_repair:
        assert "$:retrieval_obligation_query_expansions_not_unique" in retry_instructions
        assert "Make query_expansions unique across retrieval obligations." in retry_instructions
    else:
        assert "Correct these schema locations: $:value_error." in retry_instructions
        assert "retrieval_obligation_query_expansions_not_unique" not in provider.prompts[1]
    assert [record.validation_failure_codes for record in call_records.records] == [
        ("$:retrieval_obligation_query_expansions_not_unique",),
        ("$:retrieval_obligation_query_expansions_not_unique",),
    ]


def test_v58_independent_review_revises_an_inflated_answer_contract() -> None:
    question = "Why is the new facility costly, and which measures reduce the cost?"
    first = AdaptiveSemanticObligationQuestionPlanProposal.model_validate(
        {
            "question_digest": text_digest(question),
            "user_goal": "Explain the cost challenge and the measures that address it.",
            "scope_and_depth": "Give a proportionate explanation.",
            "answer_shape": "Explain the challenge, then group the measures.",
            "organization_guidance": "Lead with the reason and then the measures.",
            "retrieval_scope": "focused",
            "clarification_required": False,
            "clarification_reason": "",
            "requirements": [
                {
                    "alias": "R1",
                    "requested_value": "Why the facility is costly",
                    "materiality_reason": "The user explicitly asks why it is costly.",
                    "evidence_needed": "Evidence explaining the principal cost drivers.",
                    "expected_contribution": "Explains the central challenge.",
                    "completion_criterion": "The principal cost drivers are explained.",
                    "task_role": "direct",
                    "query_expansions": ["facility principal cost drivers"],
                    "dependency_aliases": [],
                    "material": True,
                },
                {
                    "alias": "R2",
                    "requested_value": "Measures that reduce the cost",
                    "materiality_reason": "The user explicitly asks for measures.",
                    "evidence_needed": (
                        "Evidence for design, procurement, staffing, financing, maintenance, "
                        "decommissioning, and every implementation-stage measure."
                    ),
                    "expected_contribution": "Identifies useful cost-reduction measures.",
                    "completion_criterion": (
                        "Measures from every listed implementation stage are explained."
                    ),
                    "task_role": "direct",
                    "query_expansions": [
                        "facility cost reduction measures",
                        "facility maintenance decommissioning cost measures",
                    ],
                    "dependency_aliases": ["R1"],
                    "material": True,
                },
            ],
            "retrieval_obligations": [
                {
                    "alias": "O1",
                    "parent_requirement_aliases": ["R1"],
                    "evidence_need": "Evidence for the principal cost drivers.",
                    "completion_criterion": "The principal drivers are retrieved.",
                    "query_expansions": ["new facility cost challenge"],
                    "materiality": "material",
                    "explicit_question_subject": True,
                    "question_anchor": "costly",
                },
                {
                    "alias": "O2",
                    "parent_requirement_aliases": ["R2"],
                    "evidence_need": "Evidence for measures across every implementation stage.",
                    "completion_criterion": "Every implementation stage is represented.",
                    "query_expansions": ["new facility measures reduce cost"],
                    "materiality": "material",
                    "explicit_question_subject": True,
                    "question_anchor": "measures",
                },
            ],
            "effective_answer_detail": "standard",
            "answer_detail_resolution_reason": "",
            "adaptive_context_modes": ["focused_passages"],
            "adaptive_context_document_ids": [],
            "adaptive_context_section_labels": [],
            "decomposed_scope_reading_required": False,
        }
    )
    revised = first.model_copy(
        update={
            "requirements": (
                first.requirements[0],
                first.requirements[1].model_copy(
                    update={
                        "evidence_needed": (
                            "Evidence for the main supported groups of cost-reduction measures."
                        ),
                        "completion_criterion": (
                            "The main supported measure groups and how they reduce cost are "
                            "explained without requiring every possible implementation stage."
                        ),
                    }
                ),
            ),
            "retrieval_obligations": (
                first.retrieval_obligations[0],
                first.retrieval_obligations[1].model_copy(
                    update={
                        "evidence_need": (
                            "Evidence for the main supported groups of cost-reduction measures."
                        ),
                        "completion_criterion": (
                            "Enough supported measure groups are retrieved to answer usefully."
                        ),
                    }
                ),
            ),
        }
    )

    def review_payload(
        contract: AdaptiveSemanticObligationQuestionPlanProposal,
        *,
        action: str,
    ) -> str:
        revising = action == "revise"
        return json.dumps(
            {
                "question_digest": contract.question_digest,
                "proposed_contract_digest": canonical_digest(contract),
                "action": action,
                "missing_or_under_specified_aliases": [],
                "unnecessary_or_overreaching_aliases": ["R2"] if revising else [],
                "inconsistencies": [],
                "reasons": [
                    (
                        "R2 turns optional breadth into a mandatory completion floor."
                        if revising
                        else "The revised contract answers both requested contributions."
                    )
                ],
                "revision_instructions": (
                    [
                        "Require the main supported intervention groups, without demanding "
                        "coverage of every possible implementation stage."
                    ]
                    if revising
                    else []
                ),
                "obligation_defects": (
                    [
                        {
                            "kind": "other",
                            "obligation_aliases": ["O2"],
                            "requirement_aliases": ["R2"],
                            "description": (
                                "O2 makes an exhaustive stage inventory mandatory even though "
                                "the question asks which measures address the problem."
                            ),
                            "revision_instruction": (
                                "Search for the main supported groups without using exhaustive "
                                "stage coverage as the completion floor."
                            ),
                        }
                    ]
                    if revising
                    else []
                ),
            }
        )

    identity = ModelExecutionIdentity(
        provider=SemanticProviderKind.test_stub,
        requested_model_id="stub",
        locality=SemanticLocality.in_process_test,
        client_name="stub",
        client_revision="1",
        client_digest="sha256:" + "9" * 64,
    )
    provider = StubSemanticProvider(
        identity=identity,
        responses=(
            StubSemanticResponse(output_json=first.model_dump_json()),
            StubSemanticResponse(output_json=review_payload(first, action="revise")),
            StubSemanticResponse(output_json=revised.model_dump_json()),
            StubSemanticResponse(output_json=review_payload(revised, action="accept")),
        ),
    )
    runtime = SemanticRuntime(
        semantic_profile_id=CODEX_SEMANTIC_PROFILE_V58.profile_id,
        provider=provider,
        registrations=semantic_task_registrations(CODEX_SEMANTIC_PROFILE_V58),
        budget=CODEX_SEMANTIC_PROFILE_V58.budget,
    )

    plan = SemanticQuestionPlanner(
        runtime,
        limits=CODEX_SEMANTIC_PROFILE_V58.workload_limits,
        answer_detail_policy_bundle=CODEX_SEMANTIC_PROFILE_V58.answer_detail_policy_bundle,
    ).plan(user_query=question)

    assert runtime.completed_call_count == 4
    assert plan.answer_contract_review_digest is not None
    assert "every possible implementation stage" in (
        plan.requirements[1].planning.completion_criterion
    )
    assert "every listed implementation stage" not in (
        plan.requirements[1].planning.completion_criterion
    )
    assert "Independently apply a necessity test" in provider.prompts[1]
    assert "materially different corpus-supported readings" in provider.prompts[1]
    assert "Apply a deletion test" in provider.prompts[1]
    assert "Use revise only for a material defect" in provider.prompts[1]
    assert "distinct account of several named subjects" in provider.prompts[1]
    assert "answer requirements and retrieval obligations as different contracts" in (
        provider.prompts[1]
    )
    assert "BOUNDED REVIEW INSTRUCTIONS" in provider.prompts[2]


def test_compact_question_plan_schema_bounds_provider_prose() -> None:
    schema = ConciseSemanticQuestionPlanProposal.model_json_schema()
    requirement_schema = schema["$defs"]["ConciseSemanticQuestionRequirementProposal"]

    assert schema["properties"]["user_goal"]["maxLength"] == 600
    assert schema["properties"]["answer_shape"]["maxLength"] == 600
    assert requirement_schema["properties"]["requested_value"]["maxLength"] == 500
    assert requirement_schema["properties"]["query_expansions"]["items"]["maxLength"] == 240


def test_v9_question_planner_distinguishes_required_content_from_enrichment() -> None:
    registrations = semantic_task_registrations(CODEX_SEMANTIC_PROFILE_V9)
    prompts = {
        item.binding.task_kind: item.binding.prompt_version for item in registrations
    }

    assert prompts[SemanticTaskKind.question_plan] == "ragi-answer-contract-prompt.v11"
    assert prompts[SemanticTaskKind.answer_contract_review] == (
        "ragi-answer-contract-review-prompt.v3"
    )

    question = "Why is the documented response more difficult for one group?"
    proposal = {
        "question_digest": text_digest(question),
        "answer_shape": "A concise source-grounded explanation.",
        "retrieval_scope": "focused",
        "clarification_required": False,
        "clarification_reason": "The requested comparison is clear.",
        "requirements": [
            {
                "alias": "R1",
                "requested_value": "The source-supported reason for the difference",
                "expected_contribution": "Answer the central why question.",
                "completion_criterion": "Explain the supported difference.",
                "task_role": "interpretation",
                "query_expansions": ["reason for the different response"],
                "material": True,
            }
        ],
    }
    proposed = SemanticQuestionPlanProposal.model_validate(proposal)
    review = {
        "question_digest": proposed.question_digest,
        "proposed_contract_digest": canonical_digest(proposed),
        "action": "accept",
        "missing_or_under_specified_aliases": [],
        "unnecessary_or_overreaching_aliases": [],
        "inconsistencies": [],
        "reasons": ["The central question is covered without optional background."],
        "revision_instructions": [],
    }
    provider = StubSemanticProvider(
        identity=ModelExecutionIdentity(
            provider=SemanticProviderKind.test_stub,
            requested_model_id="stub",
            locality=SemanticLocality.in_process_test,
            client_name="stub",
            client_revision="1",
            client_digest="sha256:" + "9" * 64,
        ),
        responses=(
            StubSemanticResponse(output_json=json.dumps(proposal)),
            StubSemanticResponse(output_json=json.dumps(review)),
        ),
    )
    runtime = SemanticRuntime(
        semantic_profile_id=CODEX_SEMANTIC_PROFILE_V9.profile_id,
        provider=provider,
        registrations=registrations,
        budget=CODEX_SEMANTIC_PROFILE_V9.budget,
    )

    SemanticQuestionPlanner(runtime).plan(user_query=question)

    assert "strictly necessary to answer the user's actual" in provider.prompts[0]
    assert "optional enrichment" in provider.prompts[0]
    assert "central question can already be answered" in provider.prompts[1].replace(
        "\n", " "
    )


def test_question_planner_does_not_make_every_plausible_reading_a_completion_floor() -> None:
    prompt = _question_plan_prompt(
        user_query="How have solar and wind costs changed?",
        query_digest="sha256:" + "a" * 64,
        preserve_material_ambiguity=True,
        proportionate_materiality=True,
        predicate_focused_materiality=True,
        typed_retrieval_obligations=True,
        self_reviewed_single_pass=True,
    )

    assert "separate material requirements only when the user explicitly asks" in prompt
    assert "A plausible but unrequested alternative must not" in prompt
    assert "create an additional completion floor" in prompt


@pytest.mark.parametrize(
    ("question", "pairings"),
    (
        (
            "For each named subject, give both Measure A and Measure B: "
            "Subject One and Subject Two.",
            (
                ("Subject One", "Measure A"),
                ("Subject One", "Measure B"),
                ("Subject Two", "Measure A"),
                ("Subject Two", "Measure B"),
            ),
        ),
        (
            "For Subject One, give Measure A and Measure B; for Subject Two, "
            "give only Measure B.",
            (
                ("Subject One", "Measure A"),
                ("Subject One", "Measure B"),
                ("Subject Two", "Measure B"),
            ),
        ),
        (
            "Which subject had the largest Measure A, and which subject or subjects "
            "had the highest Measure B? Give Measure A for each subject in the first "
            "result group and Measure B for each subject in the second result group.",
            (
                ("subject(s) in the largest-Measure-A result group", "Measure A"),
                ("subject(s) in the highest-Measure-B result group", "Measure B"),
            ),
        ),
    ),
)
def test_v76_question_plan_preserves_only_explicit_subject_measure_pairs(
    question: str,
    pairings: tuple[tuple[str, str], ...],
) -> None:
    profile = semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V76_ID)
    question_registration = next(
        item
        for item in semantic_task_registrations(profile)
        if item.binding.task_kind == SemanticTaskKind.question_plan
    )
    review_registration = next(
        item
        for item in semantic_task_registrations(profile)
        if item.binding.task_kind == SemanticTaskKind.answer_contract_review
    )
    proposal = {
        "question_digest": text_digest(question),
        "answer_shape": "A source-grounded paired comparison.",
        "effective_answer_detail": "standard",
        "adaptive_context_modes": ["focused_passages"],
        "retrieval_scope": "focused",
        "clarification_required": False,
        "clarification_reason": "The requested pairings are explicit.",
        "requirements": [
            {
                "alias": f"R{index}",
                "requested_value": f"{measure} for {subject}",
                "expected_contribution": f"Report {measure} for {subject}.",
                "completion_criterion": f"State {measure} specifically for {subject}.",
                "task_role": "direct",
                "query_expansions": [f"{subject} {measure}"],
            }
            for index, (subject, measure) in enumerate(pairings, start=1)
        ],
        "retrieval_obligations": [
            {
                "alias": f"O{index}",
                "parent_requirement_aliases": [f"R{index}"],
                "evidence_need": f"Evidence for {measure} for {subject}.",
                "completion_criterion": f"Find the value of {measure} for {subject}.",
                "query_expansions": [f"{subject} {measure}"],
                "materiality": "material",
                "explicit_question_subject": False,
                "question_anchor": None,
            }
            for index, (subject, measure) in enumerate(pairings, start=1)
        ],
    }
    identity = ModelExecutionIdentity(
        provider=SemanticProviderKind.test_stub,
        requested_model_id="stub",
        locality=SemanticLocality.in_process_test,
        client_name="stub",
        client_revision="1",
        client_digest="sha256:" + "6" * 64,
    )
    proposal_model = question_registration.output_model.model_validate(proposal)
    review = {
        "question_digest": text_digest(question),
        "proposed_contract_digest": canonical_digest(proposal_model),
        "action": "accept",
        "missing_or_under_specified_aliases": [],
        "unnecessary_or_overreaching_aliases": [],
        "inconsistencies": [],
        "reasons": ["The explicit pairings each have a bounded evidence route."],
        "revision_instructions": [],
        "obligation_defects": [],
    }
    provider = StubSemanticProvider(
        identity=identity,
        responses=(
            StubSemanticResponse(output_json=json.dumps(proposal)),
            StubSemanticResponse(output_json=json.dumps(review)),
        ),
    )
    runtime = SemanticRuntime(
        semantic_profile_id=profile.profile_id,
        provider=provider,
        registrations=(question_registration, review_registration),
        budget=profile.budget,
    )

    plan = SemanticQuestionPlanner(runtime).plan(user_query=question)

    assert [item.query_anchor for item in plan.requirements] == [
        f"{measure} for {subject}" for subject, measure in pairings
    ]
    assert len(plan.requirements) == len(pairings)
    normalized_prompt = " ".join(provider.prompts[0].split())
    assert (
        "preserve each requested subject-and-measure pairing even when the subject "
        "names will come from the evidence rather than from the question"
        in normalized_prompt
    )
    assert "Do not create cross-group combinations the user did not request" in (
        normalized_prompt
    )
    normalized_review_prompt = " ".join(provider.prompts[1].split())
    assert "Subjects may be selected by a ranking or other result" in normalized_review_prompt
    assert "If the question assigns different measures to different result groups" in (
        normalized_review_prompt
    )
    assert "Do not add cross-group combinations" in normalized_review_prompt


def test_v32_question_planner_protects_explicit_named_comparison_subjects() -> None:
    registrations = semantic_task_registrations(CODEX_SEMANTIC_PROFILE_V32)
    prompts = {
        item.binding.task_kind: item.binding.prompt_version for item in registrations
    }

    assert prompts[SemanticTaskKind.question_plan] == "ragi-answer-contract-prompt.v15"
    assert prompts[SemanticTaskKind.answer_contract_review] == (
        "ragi-answer-contract-review-prompt.v6"
    )

    question = "How do Alpha, Beta, and Gamma differ, and what links them?"
    proposal = {
        "question_digest": text_digest(question),
        "answer_shape": "A concise source-grounded comparison.",
        "retrieval_scope": "focused",
        "clarification_required": False,
        "clarification_reason": "The requested comparison is clear.",
        "requirements": [
            {
                "alias": "R1",
                "requested_value": "The distinct role of Alpha, Beta, and Gamma",
                "expected_contribution": "Provide the requested distinctions.",
                "completion_criterion": "Distinguish all three named subjects.",
                "task_role": "comparison",
                "query_expansions": ["Alpha", "Beta", "Gamma"],
                "material": True,
            }
        ],
    }
    proposed = SemanticQuestionPlanProposal.model_validate(proposal)
    review = {
        "question_digest": proposed.question_digest,
        "proposed_contract_digest": canonical_digest(proposed),
        "action": "accept",
        "missing_or_under_specified_aliases": [],
        "unnecessary_or_overreaching_aliases": [],
        "inconsistencies": [],
        "reasons": ["The contract has bounded search routes."],
        "revision_instructions": [],
    }
    provider = StubSemanticProvider(
        identity=ModelExecutionIdentity(
            provider=SemanticProviderKind.test_stub,
            requested_model_id="stub",
            locality=SemanticLocality.in_process_test,
            client_name="stub",
            client_revision="1",
            client_digest="sha256:" + "3" * 64,
        ),
        responses=(
            StubSemanticResponse(output_json=json.dumps(proposal)),
            StubSemanticResponse(output_json=json.dumps(review)),
        ),
    )
    runtime = SemanticRuntime(
        semantic_profile_id=CODEX_SEMANTIC_PROFILE_V32.profile_id,
        provider=provider,
        registrations=registrations,
        budget=CODEX_SEMANTIC_PROFILE_V32.budget,
    )

    SemanticQuestionPlanner(runtime).plan(user_query=question)

    assert "independent\nfirst-wave retrieval obligation" in provider.prompts[0]
    assert "one material requirement per named\nsubject" in provider.prompts[0]
    assert "lack an independent\nfirst-wave retrieval requirement" in provider.prompts[1]


def test_answer_contract_review_recovers_once_after_runtime_schema_exhaustion() -> None:
    question = "What is this document about?"
    proposal = SemanticQuestionPlanProposal.model_validate(
        {
            "question_digest": text_digest(question),
            "answer_shape": "A concise source-grounded overview.",
            "retrieval_scope": "document_complete",
            "clarification_required": False,
            "clarification_reason": "The question is clear.",
            "requirements": [
                {
                    "alias": "R1",
                    "requested_value": "The document's main subject and scope",
                    "expected_contribution": "Summarise the main subject and scope.",
                    "completion_criterion": "Identify the main subject and scope.",
                    "task_role": "direct",
                    "query_expansions": ["document subject", "document scope"],
                }
            ],
        }
    )
    review = {
        "question_digest": proposal.question_digest,
        "proposed_contract_digest": canonical_digest(proposal),
        "action": "accept",
        "missing_or_under_specified_aliases": [],
        "unnecessary_or_overreaching_aliases": [],
        "inconsistencies": [],
        "reasons": ["The contract is proportionate and complete."],
        "revision_instructions": [],
    }

    class RecoveringRuntime:
        registrations: ClassVar[dict[SemanticTaskKind, object]] = {
            SemanticTaskKind.question_plan: object(),
            SemanticTaskKind.answer_contract_review: object(),
        }

        def __init__(self) -> None:
            self.review_calls = 0
            self.prompts: list[str] = []

        def invoke(self, invocation):
            self.prompts.append(invocation.prompt)
            if invocation.task_kind == SemanticTaskKind.question_plan:
                return SimpleNamespace(proposal=proposal)
            self.review_calls += 1
            if self.review_calls == 1:
                raise SemanticInvalidOutputError("schema-invalid output after local retry")
            return SimpleNamespace(proposal=review)

    runtime = RecoveringRuntime()
    plan = SemanticQuestionPlanner(runtime).plan(user_query=question)  # type: ignore[arg-type]

    assert plan.answer_contract_review_digest is not None
    assert runtime.review_calls == 2
    assert "SCHEMA RECOVERY" in runtime.prompts[-1]


def test_answer_contract_transport_identities_are_bound_without_repeating_review() -> None:
    question = "What is this document about?"
    proposal = SemanticQuestionPlanProposal.model_validate(
        {
            "question_digest": "sha256:" + "0" * 64,
            "answer_shape": "A concise source-grounded overview.",
            "retrieval_scope": "document_complete",
            "clarification_required": False,
            "clarification_reason": "",
            "requirements": [
                {
                    "alias": "R1",
                    "requested_value": "The document's subject and scope",
                    "expected_contribution": "Explain the subject and scope.",
                    "completion_criterion": "Identify both subject and scope.",
                    "task_role": "direct",
                    "query_expansions": ["document subject", "document scope"],
                }
            ],
        }
    )

    class IdentityNormalizingRuntime:
        registrations: ClassVar[dict[SemanticTaskKind, object]] = {
            SemanticTaskKind.question_plan: object(),
            SemanticTaskKind.answer_contract_review: object(),
        }

        def __init__(self) -> None:
            self.review_calls = 0

        def invoke(self, invocation):
            if invocation.task_kind == SemanticTaskKind.question_plan:
                return SimpleNamespace(proposal=proposal)
            self.review_calls += 1
            return SimpleNamespace(
                proposal={
                    "question_digest": "sha256:" + "1" * 64,
                    "proposed_contract_digest": "sha256:" + "2" * 64,
                    "action": "accept",
                    "missing_or_under_specified_aliases": ["R2"],
                    "unnecessary_or_overreaching_aliases": [],
                    "inconsistencies": ["A missing dimension has no existing alias."],
                    "reasons": ["The available contract remains usable."],
                    "revision_instructions": [],
                }
            )

    runtime = IdentityNormalizingRuntime()
    planner = SemanticQuestionPlanner(runtime)  # type: ignore[arg-type]
    plan = planner.plan(user_query=question)

    assert plan.query_digest == text_digest(question)
    assert runtime.review_calls == 1
    assert planner.last_review is not None
    assert planner.last_review.question_digest == text_digest(question)
    assert planner.last_review.missing_or_under_specified_aliases == ()


def test_final_bounded_contract_revision_does_not_suppress_retrieval_plan() -> None:
    question = "Explain the method and its limitations."
    first = SemanticQuestionPlanProposal.model_validate(
        {
            "question_digest": text_digest(question),
            "answer_shape": "Explain the method.",
            "retrieval_scope": "focused",
            "clarification_required": False,
            "clarification_reason": "",
            "requirements": [
                {
                    "alias": "R1",
                    "requested_value": "How the method works",
                    "expected_contribution": "Explain the method.",
                    "completion_criterion": "Explain its operation.",
                    "task_role": "method",
                    "query_expansions": ["method operation"],
                }
            ],
        }
    )
    revised = first.model_copy(
        update={
            "answer_shape": "Explain the method and available limitations.",
            "requirements": (
                *first.requirements,
                SemanticQuestionRequirementProposal.model_validate(
                    {
                        "alias": "R2",
                        "requested_value": "Material limitations",
                        "expected_contribution": "Explain supported limitations.",
                        "completion_criterion": "State available limitations.",
                        "task_role": "limitation",
                        "query_expansions": ["method limitations"],
                    }
                ),
            ),
        }
    )

    class FinalRevisionRuntime:
        registrations: ClassVar[dict[SemanticTaskKind, object]] = {
            SemanticTaskKind.question_plan: object(),
            SemanticTaskKind.answer_contract_review: object(),
        }

        def __init__(self) -> None:
            self.proposal_calls = 0
            self.review_calls = 0

        def invoke(self, invocation):
            if invocation.task_kind == SemanticTaskKind.question_plan:
                self.proposal_calls += 1
                return SimpleNamespace(
                    proposal=first if self.proposal_calls == 1 else revised
                )
            self.review_calls += 1
            active = first if self.review_calls == 1 else revised
            return SimpleNamespace(
                proposal={
                    "question_digest": text_digest(question),
                    "proposed_contract_digest": canonical_digest(active),
                    "action": "revise",
                    "missing_or_under_specified_aliases": ["R1"],
                    "unnecessary_or_overreaching_aliases": [],
                    "inconsistencies": [],
                    "reasons": ["The answer scope could still be improved."],
                    "revision_instructions": [
                        "Improve the supported scope without adding answer facts."
                    ],
                }
            )

    runtime = FinalRevisionRuntime()
    plan = SemanticQuestionPlanner(runtime).plan(user_query=question)  # type: ignore[arg-type]

    assert len(plan.requirements) == 2
    assert runtime.proposal_calls == 2
    assert runtime.review_calls == 2
    assert plan.answer_contract_review_digest is not None


def test_answer_contract_review_allows_one_bounded_replanning_round() -> None:
    question = "Explain the method and its limitations."

    def proposal(requirements: list[dict[str, object]]) -> dict[str, object]:
        return {
            "question_digest": text_digest(question),
            "user_goal": "Understand the method and where it does not apply.",
            "scope_and_depth": "Explain both operation and material limitations.",
            "answer_shape": "A connected explanation with limitations.",
            "organization_guidance": "Explain the method before its limitations.",
            "retrieval_scope": "focused",
            "clarification_required": False,
            "clarification_reason": "",
            "requirements": requirements,
        }

    method = {
        "alias": "R1",
        "requested_value": "How the method works",
        "materiality_reason": "The question asks for the method.",
        "evidence_needed": "A source explanation of the method.",
        "expected_contribution": "Explain the operation.",
        "completion_criterion": "The method is explained, not merely named.",
        "task_role": "method",
        "query_expansions": ["method operation"],
        "dependency_aliases": [],
        "material": True,
    }
    limitation = {
        "alias": "R2",
        "requested_value": "The method's material limitations",
        "materiality_reason": "The question explicitly asks for limitations.",
        "evidence_needed": "Source statements defining limits or conditions.",
        "expected_contribution": "Bound the method's applicability.",
        "completion_criterion": "Material limits and conditions are explained.",
        "task_role": "limitation",
        "query_expansions": ["method limitations"],
        "dependency_aliases": ["R1"],
        "material": True,
    }
    first = SemanticQuestionPlanProposal.model_validate(proposal([method]))
    revised = SemanticQuestionPlanProposal.model_validate(proposal([method, limitation]))

    def review_payload(
        contract: SemanticQuestionPlanProposal,
        *,
        action: str,
    ) -> str:
        return json.dumps(
            {
                "question_digest": text_digest(question),
                "proposed_contract_digest": canonical_digest(contract),
                "action": action,
                "missing_or_under_specified_aliases": (
                    ["R1"] if action == "revise" else []
                ),
                "unnecessary_or_overreaching_aliases": [],
                "inconsistencies": [],
                "reasons": [
                    "The limitations are missing."
                    if action == "revise"
                    else "The contract now covers the requested method and limitations."
                ],
                "revision_instructions": (
                    ["Add a distinct material requirement for the requested limitations."]
                    if action == "revise"
                    else []
                ),
            }
        )

    identity = ModelExecutionIdentity(
        provider=SemanticProviderKind.test_stub,
        requested_model_id="stub",
        locality=SemanticLocality.in_process_test,
        client_name="stub",
        client_revision="1",
        client_digest="sha256:" + "4" * 64,
    )
    provider = StubSemanticProvider(
        identity=identity,
        responses=(
            StubSemanticResponse(output_json=first.model_dump_json()),
            StubSemanticResponse(output_json=review_payload(first, action="revise")),
            StubSemanticResponse(output_json=revised.model_dump_json()),
            StubSemanticResponse(output_json=review_payload(revised, action="accept")),
        ),
    )
    runtime = SemanticRuntime(
        semantic_profile_id="semantic-contract-revision-test.v1",
        provider=provider,
        registrations=semantic_task_registrations(CODEX_SEMANTIC_PROFILE),
        budget=CODEX_SEMANTIC_PROFILE.budget,
    )

    plan = SemanticQuestionPlanner(runtime).plan(user_query=question)

    assert len(plan.requirements) == 2
    assert runtime.completed_call_count == 4
    assert "BOUNDED REVIEW INSTRUCTIONS" in provider.prompts[2]
    assert "requested limitations" in provider.prompts[2]


def test_semantic_profile_rejects_a_call_budget_below_enabled_envelope() -> None:
    payload = CODEX_SEMANTIC_PROFILE.model_dump(mode="json")
    payload["budget"]["maximum_completed_calls"] = 26

    with pytest.raises(ValueError, match="transition envelope"):
        SemanticPipelineProfile.model_validate(payload)

    assert CODEX_SEMANTIC_PROFILE.budget.maximum_completed_calls == 27
    assert PREDECESSOR_CODEX_SEMANTIC_PROFILE.budget.maximum_completed_calls == 14


def test_candidate_answer_calls_have_a_longer_timeout_without_changing_predecessor() -> None:
    candidate = {
        registration.binding.task_kind: registration.binding.timeout_seconds
        for registration in semantic_task_registrations(CODEX_SEMANTIC_PROFILE)
    }
    predecessor = {
        registration.binding.task_kind: registration.binding.timeout_seconds
        for registration in semantic_task_registrations(
            PREDECESSOR_CODEX_SEMANTIC_PROFILE
        )
    }
    candidate_reasoning = {
        registration.binding.task_kind: registration.binding.reasoning_effort
        for registration in semantic_task_registrations(CODEX_SEMANTIC_PROFILE)
    }

    assert candidate[SemanticTaskKind.question_plan] == 300
    assert candidate[SemanticTaskKind.answer_contract_review] == 300
    assert candidate[SemanticTaskKind.claim_extraction] == 300
    assert candidate[SemanticTaskKind.answer_draft] == 300
    assert candidate_reasoning[SemanticTaskKind.question_plan] == "medium"
    assert candidate_reasoning[SemanticTaskKind.answer_contract_review] == "medium"
    assert candidate_reasoning[SemanticTaskKind.evidence_assessment] == "medium"
    assert candidate_reasoning[SemanticTaskKind.claim_extraction] == "medium"
    assert candidate_reasoning[SemanticTaskKind.answer_draft] == "medium"
    assert candidate_reasoning[SemanticTaskKind.factual_review] == "medium"
    assert candidate_reasoning[SemanticTaskKind.usefulness_review] == "medium"
    assert predecessor[SemanticTaskKind.question_plan] == 120
    assert predecessor[SemanticTaskKind.claim_extraction] == 150
    assert predecessor[SemanticTaskKind.answer_draft] == 150
    assert CODEX_SEMANTIC_PROFILE.workload_limits.maximum_answer_compositions == 3
    assert (
        PREDECESSOR_CODEX_SEMANTIC_PROFILE.workload_limits.maximum_answer_compositions
        == 2
    )


def test_follow_up_wave_is_profile_bounded_deduplicated_and_executable() -> None:
    proposer = SemanticFollowUpProposer(_runtime())
    proposal = SemanticFollowUpProposal.model_validate(
        {
            "action": "search",
            "query": None,
            "requirement_ids": [],
            "queries": [
                {
                    "query": "agent interaction rules",
                    "requirement_ids": ["requirement:method"],
                },
                {
                    "query": "parameter sweeps aggregate patterns",
                    "requirement_ids": ["requirement:investigation"],
                },
            ],
            "reasons": ["The two independent gaps need distinct searches."],
        }
    )
    wave = proposer._compile_wave(
        proposal=proposal,
        allowed_requirement_ids=(
            "requirement:method",
            "requirement:investigation",
        ),
    )

    assert [item.query for item in wave] == [
        "agent interaction rules",
        "parameter sweeps aggregate patterns",
    ]
    runner = DeterministicRequestRunner(providers=(_PostDraftRecoveryProvider(),))
    budget = RequestBudget(
        total_ms=10_000,
        synthesis_reserve_ms=1_000,
        retrieval_concurrency=2,
    )
    results, diagnostics = runner._retrieve_wave(
        RunnerRequest(
            request_id="request:wave",
            user_query="How is the method investigated?",
            generation=GenerationRef(
                generation_id="generation:wave",
                manifest_digest="sha256:" + "1" * 64,
                corpus_root_digest="sha256:" + "2" * 64,
                activation_sequence=1,
            ),
            budget=budget,
        ),
        BudgetLedger(budget),
        proposals=wave,
    )

    assert len(results) == 2
    assert diagnostics["query_count"] == 2

    duplicate = proposal.model_copy(
        update={"queries": (proposal.queries[0], proposal.queries[0])}
    )
    with pytest.raises(ValueError, match="repeated a query"):
        proposer._compile_wave(
            proposal=duplicate,
            allowed_requirement_ids=("requirement:method",),
        )

    narrow_proposer = SemanticFollowUpProposer(
        _runtime(),
        limits=SemanticWorkloadLimits(maximum_follow_up_queries_per_wave=1),
    )
    with pytest.raises(ValueError, match="profile limit"):
        narrow_proposer._compile_wave(
            proposal=proposal,
            allowed_requirement_ids=(
                "requirement:method",
                "requirement:investigation",
            ),
        )


def test_follow_up_wave_gets_one_semantic_contract_correction() -> None:
    identity = ModelExecutionIdentity(
        provider=SemanticProviderKind.test_stub,
        requested_model_id="stub",
        locality=SemanticLocality.in_process_test,
        client_name="stub",
        client_revision="1",
        client_digest="sha256:" + "7" * 64,
    )
    provider = StubSemanticProvider(
        identity=identity,
        responses=(
            StubSemanticResponse(
                output_json=json.dumps(
                    {
                        "action": "search",
                        "queries": [
                            {
                                "query": "unrelated widened search",
                                "requirement_ids": ["requirement:not-allowed"],
                            }
                        ],
                        "reasons": ["The search might find more context."],
                    }
                )
            ),
            StubSemanticResponse(
                output_json=json.dumps(
                    {
                        "action": "search",
                        "queries": [
                            {
                                "query": "cellular automata kinds classifications",
                                "requirement_ids": ["requirement:kinds"],
                            }
                        ],
                        "reasons": ["This remains within the named evidence gap."],
                    }
                )
            ),
        ),
    )
    runtime = SemanticRuntime(
        semantic_profile_id="semantic-follow-up-correction-test.v1",
        provider=provider,
        registrations=semantic_task_registrations(CODEX_SEMANTIC_PROFILE),
        budget=CODEX_SEMANTIC_PROFILE.budget,
    )
    generation = GenerationRef(
        generation_id="generation:follow-up-correction",
        manifest_digest="sha256:" + "1" * 64,
        corpus_root_digest="sha256:" + "2" * 64,
        activation_sequence=1,
    )
    plan = ReasoningPlan(
        request_id="request:follow-up-correction",
        generation=generation,
        hops=[
            PlanHop(
                hop_id="hop:kinds",
                question="What kinds of cellular automata are described?",
            )
        ],
        rationale="Recover the named classification gap.",
        required_answer_shape="A source-grounded classification.",
    )
    coverage = CoverageReport(
        request_id=plan.request_id,
        generation_id=generation.generation_id,
        requirements=(
            RequirementCoverage(
                requirement_id="requirement:kinds",
                state=RequirementCoverageState.missing,
                reasons=("semantic_follow_up_focus:classification kinds",),
            ),
        ),
        overall="missing",
    )

    wave = SemanticFollowUpProposer(runtime).propose_wave(
        plan=plan,
        coverage=coverage,
        round_number=1,
    )

    assert [item.query for item in wave] == [
        "cellular automata kinds classifications"
    ]
    assert runtime.completed_call_count == 2
    assert "CLOSURE CORRECTION" in provider.prompts[1]
    assert "semantic follow-up widened the named gap" in provider.prompts[1]
    assert "do not replace names with\npronouns" in provider.prompts[0]


def test_v3_follow_up_reuses_the_assessor_authored_search_focus() -> None:
    runtime = _runtime()
    generation = GenerationRef(
        generation_id="generation:follow-up-reuse",
        manifest_digest="sha256:" + "1" * 64,
        corpus_root_digest="sha256:" + "2" * 64,
        activation_sequence=1,
    )
    plan = ReasoningPlan(
        request_id="request:follow-up-reuse",
        generation=generation,
        hops=[PlanHop(hop_id="hop:kinds", question="What kinds are described?")],
        rationale="Recover the named gap.",
        required_answer_shape="A source-grounded classification.",
    )
    coverage = CoverageReport(
        request_id=plan.request_id,
        generation_id=generation.generation_id,
        requirements=(
            RequirementCoverage(
                requirement_id="requirement:kinds",
                state=RequirementCoverageState.missing,
                reasons=("semantic_follow_up_focus:classification kinds",),
            ),
        ),
        overall="missing",
    )

    wave = SemanticFollowUpProposer(
        runtime,
        reuse_semantic_follow_up_focus=True,
    ).propose_wave(plan=plan, coverage=coverage, round_number=1)

    assert [item.query for item in wave] == ["classification kinds"]
    assert wave[0].requirement_ids == ("requirement:kinds",)
    assert runtime.completed_call_count == 0


@pytest.mark.parametrize("changed_source_scope", [False, True])
def test_corrective_search_retains_the_missing_obligation_search_plan(
    changed_source_scope: bool,
) -> None:
    runtime = _runtime()
    generation = GenerationRef(
        generation_id="generation:obligation-follow-up-reuse",
        manifest_digest="sha256:" + "1" * 64,
        corpus_root_digest="sha256:" + "2" * 64,
        activation_sequence=1,
    )
    requirement_id = "requirement:comparison"
    obligation_id = "retrieval-obligation:opposing-pathway"
    plan = ReasoningPlan(
        request_id="request:obligation-follow-up-reuse",
        generation=generation,
        hops=[
            PlanHop(
                hop_id="hop:comparison",
                question="Compare centralized and distributed approaches.",
            )
        ],
        rationale="Retrieve evidence for both sides of the comparison.",
        required_answer_shape="A source-grounded comparison.",
        retrieval_obligations=[
            RetrievalObligation(
                obligation_id=obligation_id,
                proposal_alias="O1",
                parent_requirement_ids=[requirement_id],
                evidence_need="An explicit pathway that avoids a central coordinator.",
                completion_criterion=(
                    "A source describes a viable distributed alternative."
                ),
                query_expansions=[
                    "peer-to-peer alternatives without centralized service",
                    "distributed pathways no central coordinator",
                    "coordination succeeds without a central authority",
                    "autonomous peers provide the shared service",
                ],
                materiality=RetrievalObligationMateriality.material,
                explicit_question_subject=True,
                question_anchor=(
                    "Which options avoid a required centralized service?"
                ),
                slot=1,
            )
        ],
    )
    coverage = CoverageReport(
        request_id=plan.request_id,
        generation_id=generation.generation_id,
        requirements=(
            RequirementCoverage(
                requirement_id=requirement_id,
                state=RequirementCoverageState.covered,
                evidence_ids=("evidence:centralized",),
            ),
        ),
        overall="complete",
    )
    decision = SufficiencyDecision(
        request_id=plan.request_id,
        generation_id=generation.generation_id,
        status=SufficiencyStatus.partial,
        disposition=AnswerDisposition.qualified_answer,
        coverage=coverage,
        answerability_issue=AnswerabilityIssue.retrieval_absence,
        reasons=("The opposing pathway is not supported.",),
        obligation_findings=(
            SemanticObligationCoverageFinding(
                obligation_id=obligation_id,
                state=SemanticRequirementCoverageState.missing_recoverable,
                evidence_ids=("evidence:partially-supporting",),
                gap_description="No contrasting pathway is admitted.",
                follow_up_focus="Find an explicit contrasting pathway.",
            ),
        ),
    )

    corrective_coverage = _coverage_with_semantic_retrieval_gaps(
        coverage=coverage,
        decision=decision,
        plan=plan,
        source_document_id_by_evidence_id={
            "evidence:partially-supporting": "document:relevant-report",
        },
        recover_qualified_named_gap=False,
    )
    baseline_proposer = SemanticFollowUpProposer(
        runtime,
        reuse_semantic_follow_up_focus=True,
    )
    wave = baseline_proposer.propose_wave(
        plan=plan,
        coverage=corrective_coverage,
        round_number=1,
    )
    second_wave = baseline_proposer.propose_wave(
        plan=plan,
        coverage=corrective_coverage,
        round_number=2,
    )

    assert [item.query for item in wave] == [
        "Find an explicit contrasting pathway.",
        "peer-to-peer alternatives without centralized service",
        "distributed pathways no central coordinator",
    ]
    assert [item.document_ids for item in wave] == [
        ("document:relevant-report",),
        (),
        (),
    ]
    assert [item.query for item in second_wave] == [
        "coordination succeeds without a central authority",
        "autonomous peers provide the shared service",
    ]
    assert all(not item.document_ids for item in second_wave)
    assert all(item.requirement_ids == (requirement_id,) for item in wave)
    assert all(item.requirement_ids == (requirement_id,) for item in second_wave)
    proposer = SemanticFollowUpProposer(runtime, reuse_semantic_follow_up_focus=True)
    assert proposer.propose_wave(
        plan=plan, coverage=corrective_coverage, round_number=1
    ) == wave
    next_coverage = corrective_coverage
    if changed_source_scope:
        next_coverage = _coverage_with_semantic_retrieval_gaps(
            coverage=coverage,
            decision=decision,
            plan=plan,
            source_document_id_by_evidence_id={
                "evidence:partially-supporting": "document:new-target-report",
            },
            recover_qualified_named_gap=False,
        )
    next_wave = proposer.propose_wave(
        plan=plan, coverage=next_coverage, round_number=2
    )
    if changed_source_scope:
        assert [item.query for item in next_wave] == [
            "Find an explicit contrasting pathway.",
            "coordination succeeds without a central authority",
            "autonomous peers provide the shared service",
        ]
        assert [item.document_ids for item in next_wave] == [
            ("document:new-target-report",), (), (),
        ]
    else:
        assert next_wave == second_wave
    new_request_id = "request:another-obligation-follow-up"
    isolated_wave = proposer.propose_wave(
        plan=plan.model_copy(update={"request_id": new_request_id}),
        coverage=corrective_coverage.model_copy(update={"request_id": new_request_id}),
        round_number=1,
    )
    assert [item.query for item in isolated_wave] == [item.query for item in wave]
    assert [item.document_ids for item in isolated_wave] == [item.document_ids for item in wave]
    assert runtime.completed_call_count == 0


@pytest.mark.parametrize(
    "recovery_case",
    (
        "fresh", "provider_failure", "cancelled", "no_reserve", "duplicate_query",
        "no_fresh_evidence", "widened_requirements", "widened_documents", "proposal_provider_failure",
        "scoped_request", "outside_request_scope", "out_of_scope_return", "multiple_queries", "deadline",
        "same_evidence", "post_draft_limit",
    ),
)
def test_post_draft_named_gap_runs_one_real_retrieval_and_rebuilds_answer(
    recovery_case: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    question = "How can the method be used to investigate an aggregate pattern?"
    plan = QuestionRequirementPlan(
        plan_id="question-requirement-plan:post-draft-recovery",
        query_digest=text_digest(question),
        answer_shape="Explain the method and how investigation identifies conditions.",
        requirements=[
            AnswerRequirement(
                requirement_id="requirement:method",
                kind=RequirementKind.requested_item,
                query_anchor="agent rules and interactions",
                requested_value="How the method represents the system",
                slot=1,
                citation_decision=CitationDecision.required,
            ),
            AnswerRequirement(
                requirement_id="requirement:investigation",
                kind=RequirementKind.requested_item,
                query_anchor="investigate aggregate patterns",
                requested_value="How repeated experiments identify conditions",
                slot=2,
                citation_decision=CitationDecision.required,
            ),
        ],
        planner_version="semantic-question-planner.v1",
        proposal_version="semantic-question-plan.v2",
        answer_contract_version="semantic-answer-contract.v1",
        answer_contract_digest="sha256:" + "a" * 64,
        answer_contract_review_digest="sha256:" + "b" * 64,
        user_goal="Understand how the method supports investigation.",
        scope_and_depth="Explain representation and experimental use.",
        organization_guidance="Connect model construction to repeated experiments.",
    )
    initial_assessment = {
        "status": "sufficient",
        "disposition": "answer",
        "assessed_requirement_ids": ["requirement:method", "requirement:investigation"],
        "relevant_evidence_aliases": ["E1"],
        "missing_requirement_ids": [],
        "issue": "none",
        "reasons": ["The initial source supports a bounded draft."],
        "requirement_coverage": [
            {
                "requirement_id": "requirement:method",
                "state": "covered",
                "evidence_aliases": ["E1"],
                "support_summary": "The source explains agents and rules.",
                "gap_description": "",
                "adjacent_context_needed": False,
                "follow_up_focus": "",
            },
            {
                "requirement_id": "requirement:investigation",
                "state": "covered",
                "evidence_aliases": ["E1"],
                "support_summary": "The source establishes the model representation.",
                "gap_description": "Experimental investigation is not explained.",
                "adjacent_context_needed": False,
                "follow_up_focus": "parameter variation repeated simulations aggregate patterns",
            },
        ],
    }
    recovered_assessment = {
        "status": "sufficient",
        "disposition": "answer",
        "assessed_requirement_ids": ["requirement:method", "requirement:investigation"],
        "relevant_evidence_aliases": ["E1", "E2"],
        "missing_requirement_ids": [],
        "issue": "none",
        "reasons": ["Both requirements now have direct source support."],
        "requirement_coverage": [
            {
                "requirement_id": "requirement:method",
                "state": "covered",
                "evidence_aliases": ["E1"],
                "support_summary": "The source explains agents and rules.",
                "gap_description": "",
                "adjacent_context_needed": False,
                "follow_up_focus": "",
            },
            {
                "requirement_id": "requirement:investigation",
                "state": "covered",
                "evidence_aliases": ["E2"],
                "support_summary": "The source explains varied repeated simulations.",
                "gap_description": "",
                "adjacent_context_needed": False,
                "follow_up_focus": "",
            },
        ],
    }
    corrective_query = "parameter variation repeated simulations aggregate patterns"
    proposed_queries = (
        (question.upper(), corrective_query, "Find another passage")
        if recovery_case == "multiple_queries"
        else ((question.upper(),) if recovery_case == "duplicate_query" else (corrective_query,))
    )
    responses = (
        json.dumps(initial_assessment),
        json.dumps(initial_assessment),
        json.dumps(
            {
                "claims": [
                    {
                        "claim_alias": "C1",
                        "text": "The method represents individuals as agents with explicit interaction rules.",
                        "exact_quote": "The method represents individuals as agents with explicit interaction rules.",
                        "evidence_aliases": ["E1"],
                        "requirement_aliases": ["R1"],
                        "qualifiers": [],
                    }
                ]
            }
        ),
        json.dumps(
            {
                "units": [
                    {
                        "text": "The method represents individuals as agents with explicit interaction rules.",
                        "claim_aliases": ["C1"],
                        "requirement_aliases": ["R1"],
                        "unit_kind": "direct_answer",
                    }
                ],
                "limitations": [],
            }
        ),
        json.dumps(
            {
                "accepted": True,
                "unsupported_unit_indexes": [],
                "finding_codes": [],
                "reasons": ["The unit is supported."],
                "unit_reviews": [
                    {
                        "unit_index": 0,
                        "decision": "supported",
                        "claim_aliases": ["C1"],
                        "reasons": ["C1 supports the unit."],
                    }
                ],
            }
        ),
        json.dumps(
            {
                "action": "retrieve_named_gap",
                "missing_requirement_aliases": ["R2"],
                "requirement_findings": [
                    {
                        "requirement_alias": "R1",
                        "decision": "fulfilled",
                        "used_claim_aliases": ["C1"],
                        "supported_but_unused_claim_aliases": [],
                        "reasons": ["R1 is fulfilled."],
                    },
                    {
                        "requirement_alias": "R2",
                        "decision": "omitted",
                        "used_claim_aliases": [],
                        "supported_but_unused_claim_aliases": [],
                        "reasons": ["R2 needs evidence about investigation."],
                    },
                ],
                "supported_but_unused_claim_aliases": [],
                "gap_classification": "new_retrieval",
                "repair_instructions": ["Find evidence about repeated experimental runs."],
                "reasons": ["A named material requirement needs more evidence."],
            }
        ),
        json.dumps(
            {
                "action": "search",
                "queries": [
                    {"query": query, "requirement_ids": ["requirement:investigation"]}
                    for query in proposed_queries
                ],
                "reasons": ["The query targets the named experimental gap."],
            }
        ),
        json.dumps(recovered_assessment),
        json.dumps(
            {
                "claims": [
                    {
                        "claim_alias": "C1",
                        "text": "The method represents individuals as agents with explicit interaction rules.",
                        "exact_quote": "The method represents individuals as agents with explicit interaction rules.",
                        "evidence_aliases": ["E1"],
                        "requirement_aliases": ["R1"],
                        "qualifiers": [],
                    },
                    {
                        "claim_alias": "C2",
                        "text": "Repeated simulations with varied parameters reveal which conditions produce the aggregate pattern.",
                        "exact_quote": "Repeated simulations with varied parameters reveal which conditions produce the aggregate pattern.",
                        "evidence_aliases": ["E2"],
                        "requirement_aliases": ["R2"],
                        "qualifiers": [],
                    },
                ]
            }
        ),
        json.dumps(
            {
                "units": [
                    {
                        "text": "The method represents individuals as agents with explicit interaction rules.",
                        "claim_aliases": ["C1"],
                        "requirement_aliases": ["R1"],
                        "unit_kind": "direct_answer",
                    },
                    {
                        "text": "Repeated simulations with varied parameters reveal which conditions produce the aggregate pattern.",
                        "claim_aliases": ["C2"],
                        "requirement_aliases": ["R2"],
                        "unit_kind": "explanation",
                    },
                ],
                "limitations": [],
            }
        ),
        json.dumps(
            {
                "accepted": True,
                "unsupported_unit_indexes": [],
                "finding_codes": [],
                "reasons": ["Both units are supported."],
                "unit_reviews": [
                    {
                        "unit_index": 0,
                        "decision": "supported",
                        "claim_aliases": ["C1"],
                        "reasons": ["C1 supports the unit."],
                    },
                    {
                        "unit_index": 1,
                        "decision": "supported",
                        "claim_aliases": ["C2"],
                        "reasons": ["C2 supports the unit."],
                    },
                ],
            }
        ),
        json.dumps(
            {
                "action": "accept",
                "missing_requirement_aliases": [],
                "requirement_findings": [
                    {
                        "requirement_alias": "R1",
                        "decision": "fulfilled",
                        "used_claim_aliases": ["C1"],
                        "supported_but_unused_claim_aliases": [],
                        "reasons": ["R1 is fulfilled."],
                    },
                    {
                        "requirement_alias": "R2",
                        "decision": "fulfilled",
                        "used_claim_aliases": ["C2"],
                        "supported_but_unused_claim_aliases": [],
                        "reasons": ["R2 is fulfilled."],
                    },
                ],
                "supported_but_unused_claim_aliases": [],
                "gap_classification": "none",
                "repair_instructions": [],
                "reasons": ["The rebuilt answer fulfils both requirements."],
            }
        ),
    )
    if recovery_case == "same_evidence":
        (
            _initial, _final, _first_claims, first_draft, first_fact_review, first_usefulness,
            _follow_up, _reassessment, all_claims, repaired_draft, repaired_fact_review, repaired_usefulness,
        ) = responses
        omitted = json.loads(first_usefulness)
        omitted.update(
            action="recompose_same_evidence",
            gap_classification="same_evidence",
            supported_but_unused_claim_aliases=["C2"],
            repair_instructions=["Use C2 to explain how experiments identify conditions."],
            reasons=["The evidence already supplied supports the missing explanation."],
        )
        omitted["requirement_findings"][1].update(
            supported_but_unused_claim_aliases=["C2"],
            reasons=["The approved claim C2 answers the part omitted from the draft."],
        )
        responses = (
            json.dumps(recovered_assessment), json.dumps(recovered_assessment), all_claims,
            first_draft, first_fact_review, json.dumps(omitted),
            repaired_draft, repaired_fact_review, repaired_usefulness,
        )
    identity = ModelExecutionIdentity(
        provider=SemanticProviderKind.test_stub,
        requested_model_id="stub",
        locality=SemanticLocality.in_process_test,
        client_name="stub",
        client_revision="1",
        client_digest="sha256:" + "5" * 64,
    )
    call_records = InMemorySemanticCallRecordSink()
    stub_responses = tuple(StubSemanticResponse(output_json=response) for response in responses)
    provider = StubSemanticProvider(identity=identity, responses=stub_responses)
    if recovery_case == "proposal_provider_failure":
        original_invoke = provider.invoke

        def fail_follow_up_provider(**arguments):
            if arguments["binding"].task_kind == SemanticTaskKind.follow_up:
                raise SemanticProviderUnavailableError("fixture follow-up provider became unavailable")
            return original_invoke(**arguments)

        monkeypatch.setattr(provider, "invoke", fail_follow_up_provider)
    runtime = SemanticRuntime(
        semantic_profile_id="semantic-post-draft-recovery-test.v1",
        provider=provider,
        registrations=semantic_task_registrations(CODEX_SEMANTIC_PROFILE_V2),
        budget=CODEX_SEMANTIC_PROFILE_V2.budget,
        call_record_sink=call_records,
        enable_exact_in_run_reuse=True,
    )
    reserve_recovery = recovery_case == "no_reserve"
    if reserve_recovery:
        original_optional_work_decision = runtime.optional_work_decision

        def reject_complete_recovery(
            task_kind: SemanticTaskKind,
            *,
            protected_task_kinds: tuple[SemanticTaskKind, ...] = (),
        ) -> SemanticBudgetReserveDecision:
            decision = original_optional_work_decision(
                task_kind,
                protected_task_kinds=protected_task_kinds,
            )
            if (
                task_kind == SemanticTaskKind.follow_up
                and SemanticTaskKind.evidence_assessment in protected_task_kinds
            ):
                return decision.model_copy(
                    update={
                        "admitted": False,
                        "reason": "semantic wall-time reserve is too small",
                    }
                )
            return decision

        monkeypatch.setattr(runtime, "optional_work_decision", reject_complete_recovery)

    cancellation = CancellationToken()
    retrieval = _PostDraftRecoveryProvider(
        fail_corrective=(recovery_case == "provider_failure"),
        corrective_cancellation=(cancellation if recovery_case in {"cancelled", "deadline"} else None),
        repeat_initial_evidence=(recovery_case == "no_fresh_evidence"),
        expire_corrective=(recovery_case == "deadline"),
        include_both_initial_sources=(recovery_case == "same_evidence"),
    )
    follow_up_proposer = SemanticFollowUpProposer(runtime)
    proposal_overrides = {
        "widened_requirements": ("requirement:method", (), corrective_query),
        "widened_documents": ("requirement:investigation", ("document:unknown",), corrective_query),
        "outside_request_scope": ("requirement:investigation", ("document:testing",), corrective_query),
        "out_of_scope_return": ("requirement:investigation", ("document:method",), corrective_query),
    }
    if recovery_case in proposal_overrides:
        requirement_id, document_ids, query = proposal_overrides[recovery_case]
        proposal = FollowUpProposal(
            proposal_id="follow-up:fixture", query=query,
            requirement_ids=(requirement_id,), document_ids=document_ids,
        )
        monkeypatch.setattr(
            follow_up_proposer, "propose_named_gap_wave", lambda **_: (proposal,),
        )
    selected_documents = frozenset({"document:method", "document:testing"})
    allowed_documents = {
        "scoped_request": selected_documents,
        "post_draft_limit": selected_documents,
        "out_of_scope_return": selected_documents,
        "outside_request_scope": frozenset({"document:method"}),
    }.get(recovery_case, frozenset())
    assessor = SemanticEvidenceAssessor(runtime)
    if recovery_case == "post_draft_limit":
        original_assess = assessor.assess
        checks = 0

        def stop_reassessment(**arguments):
            nonlocal checks
            checks += 1
            if checks == 3:
                raise SemanticProviderUnavailableError("ollama_output_limit_reached")
            return original_assess(**arguments)

        monkeypatch.setattr(assessor, "assess", stop_reassessment)

    runner = DeterministicRequestRunner(
        providers=(retrieval,),
        reader_variant=ReaderVariant.claim_plan,
        follow_up_proposer=follow_up_proposer,
        semantic_sufficiency_assessor=assessor,
        semantic_answer_slice=SemanticAnswerSlice(
            runtime,
            require_complete_post_draft_recovery_reserve=reserve_recovery,
        ),
    )
    request = RunnerRequest(
        request_id="request:post-draft-recovery",
        user_query=question,
        generation=GenerationRef(
            generation_id="generation:post-draft-recovery",
            manifest_digest="sha256:" + "1" * 64,
            corpus_root_digest="sha256:" + "2" * 64,
            activation_sequence=1,
        ),
        question_requirement_plan=plan,
        reader_profile_id="semantic-post-draft-recovery-test.v1",
        semantic_pipeline_profile_id="semantic-post-draft-recovery-test.v1",
        semantic_authoritative=True,
        minimum_query_term_overlap=0,
        cancellation=cancellation,
        allowed_document_ids=allowed_documents,
    )
    if recovery_case in {"fresh", "same_evidence"}:
        from super_rag.answer_trace import AnswerTrace, bind_trace, unbind_trace

        with AnswerTrace.create(tmp_path / "traces", question) as trace:
            bind_trace(request.request_id, trace)
            try:
                result = runner.run(request)
            finally:
                unbind_trace(request.request_id)
        assessment_text = (trace.directory / "8_evidence_assessment.txt").read_text()
        handoffs = [
            json.JSONDecoder().raw_decode(section)[0]
            for section in assessment_text.split("Material evidence entering answer construction\n")[1:]
        ]
        draft_rows = []
        for filename in ("13_first_draft.txt", "15_revisions.txt"):
            path = trace.directory / filename
            if path.is_file():
                draft_rows.extend(
                    json.JSONDecoder().raw_decode(section)[0]
                    for section in path.read_text().split("Material evidence used by the draft\n")[1:]
                )
        assert len(draft_rows) == 2
        assert len(handoffs) == (2 if recovery_case == "fresh" else 1)
        initial_ids = set(handoffs[0]["candidate_evidence_ids"])
        initial_writer_sources = set(draft_rows[0]["source_id_by_alias"].values())
        if recovery_case == "fresh":
            assert initial_ids == initial_writer_sources == {"source-leaf:method"}
        else:
            assert initial_ids == initial_writer_sources == {"source-leaf:method", "source-leaf:testing"}
            assert draft_rows[0]["requirements"]["R2"]["approved_claim_aliases"] == ["C2"]
        assert set(handoffs[-1]["candidate_evidence_ids"]) == {"source-leaf:method", "source-leaf:testing"}
        assert handoffs[-1]["requirements"]["R2"]["requirement_id"] == "requirement:investigation"
        assert handoffs[-1]["requirements"]["R2"]["assessed_evidence_ids"] == ["source-leaf:testing"]
        assert draft_rows[0]["requirements"]["R2"]["used_claim_aliases"] == []
        assert draft_rows[1]["requirements"]["R2"]["used_claim_aliases"] == ["C2"]
        assert [
            draft_rows[1]["source_id_by_alias"][alias]
            for alias in draft_rows[1]["evidence_aliases_by_claim"]["C2"]
        ] == ["source-leaf:testing"]
        for draft in draft_rows:
            assert draft["result_origin_task_id"] == draft["requested_task_id"]
            matching_call = next(
                call for call in call_records.records
                if call.task_id == draft["result_origin_task_id"] and call.output_digest == draft["output_digest"]
            )
            assert matching_call.disclosure is not None and matching_call.disclosure.provider_invocation_started
            assert {entry.source_artifact_id for entry in matching_call.disclosure.entries} == set(
                draft["source_id_by_alias"].values()
            )
    else:
        result = runner.run(request)

    if recovery_case == "post_draft_limit":
        assert checks == 3
        assert retrieval.queries == [question, corrective_query]
        assert result.terminal_outcome.kind == TerminalOutcomeKind.internal_error
        assert result.terminal_outcome.answer_text is None and result.semantic_answer is None
        assert result.terminal_outcome.user_message == (
            "The local model reached its output limit before finishing. No incomplete response was accepted."
        )
        return
    if recovery_case == "same_evidence":
        assert result.terminal_outcome.kind == TerminalOutcomeKind.completed
        assert "Repeated simulations" in (result.terminal_outcome.answer_text or "")
        assert retrieval.queries == [question]
        assert result.snapshot.retrieval_rounds == 1
        assert not any(call.task_kind == SemanticTaskKind.follow_up for call in call_records.records)
    elif reserve_recovery:
        assert result.terminal_outcome.kind == TerminalOutcomeKind.partial_answer
        assert "agents with explicit interaction rules" in (
            result.terminal_outcome.answer_text or ""
        )
        assert result.semantic_answer is not None
        decision = result.semantic_answer.checkpoint_recovery_decision
        assert decision is not None
        assert decision.failure_category == (
            CheckpointRecoveryFailureCategory.budget_exhausted
        )
        assert result.provider_diagnostics["post_draft_recovery"] == (
            "complete_recovery_reserve_unavailable"
        )
        assert runtime.completed_call_count == 5
        assert result.snapshot.retrieval_rounds == 1
    elif recovery_case == "proposal_provider_failure":
        assert result.terminal_outcome.kind == TerminalOutcomeKind.partial_answer
        assert "agents with explicit interaction rules" in (result.terminal_outcome.answer_text or "")
        assert retrieval.queries == [question]
        assert result.semantic_answer is not None
        decision = result.semantic_answer.checkpoint_recovery_decision
        assert decision is not None
        assert decision.failure_category == CheckpointRecoveryFailureCategory.provider_unavailable
        assert result.provider_diagnostics["post_draft_recovery"] == "search_proposal_provider_unavailable"
    elif recovery_case in {
        "duplicate_query", "no_fresh_evidence", "widened_requirements", "widened_documents", "outside_request_scope",
    }:
        assert result.terminal_outcome.kind == TerminalOutcomeKind.partial_answer
        assert "agents with explicit interaction rules" in (result.terminal_outcome.answer_text or "")
        assert "Repeated simulations" not in (result.terminal_outcome.answer_text or "")
        invalid = recovery_case in proposal_overrides
        assert result.provider_diagnostics["post_draft_recovery"] == (
            "invalid_search_proposal" if invalid else recovery_case
        )
        expected_rounds = 2 if recovery_case == "no_fresh_evidence" else 1
        assert result.snapshot.retrieval_rounds == expected_rounds
        assert len(retrieval.queries) == expected_rounds
        assert runtime.completed_call_count == (5 if invalid else 6)
    elif recovery_case == "out_of_scope_return":
        assert retrieval.query_scopes == [frozenset({"document:method"})]
        assert result.terminal_outcome.kind == TerminalOutcomeKind.internal_error
        assert result.semantic_answer is None
        assert "Repeated simulations" not in (result.terminal_outcome.answer_text or "")
    elif recovery_case == "cancelled":
        assert result.terminal_outcome.kind == TerminalOutcomeKind.cancelled
        assert result.semantic_answer is None
        assert result.terminal_outcome.diagnostics["cause"] == (
            "post_checkpoint_recovery_cancelled"
        )
    elif recovery_case == "deadline":
        assert result.terminal_outcome.kind == TerminalOutcomeKind.partial_answer
        assert "agents with explicit interaction rules" in (result.terminal_outcome.answer_text or "")
        assert result.provider_diagnostics["post_draft_recovery"] == "corrective_retrieval_timeout"
    elif recovery_case == "provider_failure":
        assert result.terminal_outcome.kind == TerminalOutcomeKind.partial_answer
        assert "agents with explicit interaction rules" in (
            result.terminal_outcome.answer_text or ""
        )
        assert result.semantic_answer is not None
        decision = result.semantic_answer.checkpoint_recovery_decision
        assert decision is not None
        assert decision.failing_stage == CheckpointRecoveryStage.corrective_retrieval
        assert decision.failure_category == (
            CheckpointRecoveryFailureCategory.corrective_retrieval_failed
        )
        assert result.provider_diagnostics["post_draft_recovery"] == (
            "corrective_retrieval_failed"
        )
        assert runtime.completed_call_count == 6
        admission = admit_verified_answer(
            result=result,
            title="Recovered partial must not enter completed memory",
            tenant_scope="public",
            access_scope=("public",),
            verified_at="2026-08-17T12:00:00Z",
            expires_at="2027-08-17T12:00:00Z",
            retention_policy=WikiRetentionPolicy(),
            answer_shape=plan.answer_shape,
        )
        assert admission.decision.status == WikiAdmissionStatus.rejected
        assert "terminal_outcome_not_complete:partial_answer" in admission.decision.reasons
    else:
        assert result.terminal_outcome.kind == TerminalOutcomeKind.completed, (
            result.terminal_outcome.diagnostics,
            result.provider_diagnostics.get("semantic_sufficiency_error"),
            result.provider_diagnostics.get("semantic_answer"),
            tuple(result.provider_diagnostics),
        )
        assert "Repeated simulations" in (result.terminal_outcome.answer_text or "")
        assert result.provider_diagnostics["post_draft_recovery"] == "completed"
        assert result.snapshot.retrieval_rounds == 2
        assert retrieval.queries == [question, corrective_query]
        if recovery_case == "scoped_request":
            assert retrieval.query_scopes == [selected_documents]
        assert runtime.completed_call_count == 11
        claim_extraction_task_ids = {
            record.task_id
            for record in call_records.records
            if record.task_id.endswith(":claim-extraction:1")
        }
        assert len(claim_extraction_task_ids) == 2
        assert any(
            ":post-draft-recovery:1:claim-extraction:1" in record.task_id
            for record in call_records.records
        )


def test_parent_gap_retains_alternative_queries_after_covered_child_focus() -> None:
    """A missing distributed alternative must survive a covered source obligation."""
    generation = GenerationRef(generation_id="generation:parent-gap", manifest_digest="sha256:" + "1" * 64,
                               corpus_root_digest="sha256:" + "2" * 64, activation_sequence=1)
    parent = "requirement:coordination"
    plan = ReasoningPlan(
        request_id="request:parent-gap", generation=generation,
        hops=[PlanHop(hop_id="hop:comparison", question="Compare central and peer coordination.")],
        rationale="Find both pathways", required_answer_shape="Comparison",
        retrieval_obligations=[RetrievalObligation(
            obligation_id="obligation:peer", proposal_alias="O1", parent_requirement_ids=[parent],
            evidence_need="Peer coordination without a central server", completion_criterion="Establish the alternative",
            query_expansions=["peer coordination", "distributed consensus", "autonomous peers"],
            materiality=RetrievalObligationMateriality.material, explicit_question_subject=False, slot=1,
        )],
    )
    coverage = CoverageReport(request_id=plan.request_id, generation_id=generation.generation_id,
        requirements=(RequirementCoverage(requirement_id=parent, state=RequirementCoverageState.missing,
            reasons=("semantic_evidence_gap", "semantic_follow_up_focus:Find the contrasting pathway.",
                     "semantic_follow_up_document_ids:document:central-service")),), overall="missing")
    runtime = _runtime()
    proposer = SemanticFollowUpProposer(runtime, reuse_semantic_follow_up_focus=True)
    first = proposer.propose_wave(plan=plan, coverage=coverage, round_number=1)
    assert [x.query for x in first] == ["Find the contrasting pathway."]
    assert first[0].document_ids == ("document:central-service",)
    # The focus returned nothing; the same material gap is still present.
    second = proposer.propose_wave(plan=plan, coverage=coverage, round_number=2)
    assert [x.query for x in second] == ["peer coordination", "distributed consensus", "autonomous peers"]
    assert all(x.requirement_ids == (parent,) and not x.document_ids for x in second)
    assert proposer.propose_wave(plan=plan, coverage=coverage, round_number=3) == ()
    complete = coverage.model_copy(update={"requirements": (coverage.requirements[0].model_copy(
        update={"state": RequirementCoverageState.covered}),), "overall": "complete"})
    assert proposer.propose_wave(plan=plan, coverage=complete, round_number=4) == ()
    assert runtime.completed_call_count == 0


@pytest.mark.parametrize("state,aliases,fields,valid", [
    ("qualified", ("E1",), ("publisher",), True),
    ("missing_recoverable", ("E1",), ("publication_time",), True),
    ("covered", ("E1",), ("publisher",), False),
    ("missing_unrecoverable", ("E1",), ("publisher",), False),
    ("qualified", (), ("publisher",), False),
    ("qualified", ("E1",), ("publisher", "publisher"), False),
    ("qualified", ("E1",), ("contributor",), False),
    ("qualified", ("E1",), ("event_date",), False),
])
def test_publication_gap_is_typed_and_source_bound(state, aliases, fields, valid):
    from super_rag.retrieval.semantic_capabilities import SemanticRequirementCoverageProposal
    from super_rag.retrieval.structural_context import StructuralContextRecoveryPolicy
    from super_rag.runtime.executor import _bounded_structural_recovery_requests

    payload = dict(requirement_id="requirement:materials", state=state,
                   evidence_aliases=aliases, publication_context_fields=fields)
    if not valid:
        with pytest.raises(ValidationError):
            SemanticRequirementCoverageProposal.model_validate(payload)
        return
    proposal = SemanticRequirementCoverageProposal.model_validate(payload)
    finding = SemanticRequirementCoverageFinding(
        requirement_id=proposal.requirement_id, state=proposal.state,
        evidence_ids=("evidence:materials-note",), publication_context_fields=proposal.publication_context_fields,
    )
    requests, omitted = _bounded_structural_recovery_requests(
        request_id="request:materials", generation_id="generation:materials",
        adjacent_findings=(finding,), policy=StructuralContextRecoveryPolicy(),
    )
    assert omitted == 0 and len(requests) == 1
    assert requests[0].publication_context_fields == fields
    assert requests[0].anchor_evidence_ids == ("evidence:materials-note",)
