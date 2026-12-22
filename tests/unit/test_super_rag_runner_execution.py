"""Behavioral tests for shared runner authority and provider adaptation."""

from __future__ import annotations

import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

import super_rag.runtime.executor as executor_module
from super_rag.retrieval.admission import (
    AdmissionRejectionCode,
    RequestAdmissionPolicy,
    SourcePolicyRecord,
    admit_retrieval_candidates,
)
from super_rag.retrieval.answer_detail import AdaptiveContextMode
from super_rag.retrieval.answer_pipeline import SemanticAnswerReview
from super_rag.retrieval.claim_verification import ClaimEvidence
from super_rag.retrieval.contracts import (
    AnswerRequirement,
    DocumentRetrievalScope,
    ExtractionAssurance,
    GenerationRef,
    QuestionRequirementPlan,
    ReasoningPlan,
    RepresentationKind,
    RequirementKind,
    RetrievalLane,
    SourceLeafRef,
    SufficiencyStatus,
    TerminalOutcomeKind,
    canonical_digest,
    text_digest,
)
from super_rag.retrieval.internal_reference_contracts import (
    ReferenceCandidateMethod,
    ReferenceDirection,
    ReferenceResolutionRequest,
    ReferenceTargetCandidate,
    ReferenceTargetKind,
    ReferenceTraversalMode,
    ReferenceTraversalPolicy,
    ReferenceTraversalRecord,
    ReferenceTraversalStep,
    SemanticReferenceProposal,
)
from super_rag.retrieval.reference_following import (
    InMemoryReferenceFollower,
    RecordedReferenceSemanticProvider,
    RecordedTargetPassageSelector,
    ReferenceFollowResult,
)
from super_rag.retrieval.referenced_figure_dispatch import (
    ReferencedFigureDispatchBatch,
    ReferencedFigureDispatchBatchStatus,
)
from super_rag.retrieval.referenced_figure_shortlist import (
    ReferencedFigureShortlistOutcome,
    ReferencedFigureShortlistStatus,
)
from super_rag.retrieval.relation_scope_proof import (
    PROPOSAL_VERSION,
    QualifierSupport,
    RelationScopeProofProposal,
    RelationScopeVerdict,
    RequirementProofProposal,
    ScopeAlignment,
    relation_scope_coverage_digest,
    relation_scope_plan_digest,
    relation_scope_requirements_digest,
    relation_scope_source_digest,
)
from super_rag.retrieval.semantic_capabilities import (
    SemanticEvidenceClosureError,
    SemanticReferenceContextProposal,
)
from super_rag.retrieval.semantic_control import SemanticGroundingControl
from super_rag.retrieval.source_bound_spans import segment_source_text
from super_rag.retrieval.structural_context import StructuralContextRecoveryPolicy
from super_rag.retrieval.sufficiency import (
    AnswerDisposition,
    CoverageReport,
    EvidenceRequirement,
    FollowUpProposal,
    SemanticRequirementCoverageFinding,
    SemanticRequirementCoverageState,
    SemanticSufficiencyProposal,
)
from super_rag.runner import RetrievalObservation, SyntheticRagProvider, run_rag
from super_rag.runtime import RequestBudget, RunnerState, replay_events
from super_rag.runtime.budget import BudgetLedger, RunnerStage
from super_rag.runtime.executor import (
    CancellationToken,
    DeterministicRequestRunner,
    RunnerRequest,
    RunnerRoute,
    RunnerStages,
    _bounded_semantic_source_text,
    _bounded_structural_recovery_requests,
    _eligible_decomposed_scope_document_ids,
    _ordered_unique_event_ids,
    _run_decomposed_scope_reading,
    _select_semantic_claim_evidence,
)
from super_rag.runtime.progress import (
    QuestionProgressStage,
    QuestionProgressStatus,
    QuestionProgressUpdate,
)
from super_rag.runtime.protocols import CallableStage, RuntimeStageResult
from super_rag.runtime.providers import (
    AdaptedProviderResult,
    ProviderCandidate,
    ProviderExecutionError,
    adapt_provider_observation,
)
from super_rag.runtime.settings import SettingState
from super_rag.semantic.concurrency import PARALLEL_SCOPE_CONCURRENCY_POLICY
from super_rag.semantic.providers import SemanticProviderUnavailableError
from super_rag.semantic.runtime import SemanticCancellationError


def _generation(name: str = "generation-1") -> GenerationRef:
    return GenerationRef(
        generation_id=name,
        manifest_digest=f"sha256:{'1' * 64}",
        corpus_root_digest=f"sha256:{'2' * 64}",
        activation_sequence=1,
    )


def _leaf(generation_id: str = "generation-1", *, suffix: str = "1") -> SourceLeafRef:
    return SourceLeafRef(
        evidence_id=f"source-leaf:{suffix}",
        generation_id=generation_id,
        document_id=f"document:{suffix}",
        leaf_id=f"leaf:{suffix}",
        citation_label=f"[Document {suffix}, section 1]",
        content_digest=text_digest(f"source text {suffix}"),
        extraction_assurance=ExtractionAssurance.verified,
        element_ids=[f"element:{suffix}"],
        region_ids=[f"region:{suffix}"],
    )


@pytest.fixture
def bell_observation() -> RetrievalObservation:
    text = "The harbour bell rings twice for a vessel entering the east lock."
    leaf = _leaf(suffix="harbour-handbook").model_copy(
        update={"content_digest": text_digest(text)}
    )
    return RetrievalObservation(
        provider_name="harbour-archive",
        source_leaves=(leaf,),
        answer_text="",
        diagnostics={"retrieval_kind": "ordinary_search"},
        returned_text_by_evidence_id={leaf.evidence_id: text},
        source_policy_records=(
            SourcePolicyRecord(
                evidence_id=leaf.evidence_id,
                generation_id=leaf.generation_id,
                document_id=leaf.document_id,
                content_digest=leaf.content_digest,
            ),
        ),
        candidate_source_leaf_ids=(leaf.leaf_id,),
    )


def test_recovery_routes_keep_distinct_candidates_for_one_admitted_leaf(
    bell_observation: RetrievalObservation,
) -> None:
    generation = _generation()
    query = "When does the harbour bell ring?"
    leaf = bell_observation.source_leaves[0]
    ordinary = adapt_provider_observation(
        bell_observation, generation=generation, query=f" {query.upper()} "
    )
    ordinary_id = "candidate:" + canonical_digest(
        {
            "provider": bell_observation.provider_name,
            "generation_id": generation.generation_id,
            "query_digest": text_digest(query.casefold()),
            "leaf_id": leaf.evidence_id,
            "rank": 1,
        }
    ).removeprefix("sha256:")[:32]
    assert ordinary.candidates[0].candidate_id == ordinary_id
    recovery = tuple(
        adapt_provider_observation(
            replace(bell_observation, diagnostics={"retrieval_kind": kind}),
            generation=generation,
            query=query,
            lane=RetrievalLane.structural,
        )
        for kind in (
            "authenticated_structural_context",
            "authenticated_internal_reference_context",
        )
    )
    results = (ordinary, *recovery)
    leaves, candidates, _, returned_texts, policies, _ = (
        executor_module._merge_provider_results(results)
    )

    candidate_ids = {candidate.candidate_id for candidate in candidates}
    assert len(candidate_ids) == 3
    assert [candidate.rank for candidate in candidates] == [1, 1, 1]
    assert leaves == (leaf,)
    assert policies == bell_observation.source_policy_records
    report = admit_retrieval_candidates(
        query=query,
        policy=RequestAdmissionPolicy(
            request_id="harbour-handbook", generation_id=generation.generation_id
        ),
        candidates=tuple(
            candidate for result in results for candidate in result.canonical_candidates()
        ),
        source_leaves=leaves,
        source_policy_records=policies,
        returned_text_by_candidate_id=returned_texts,
    )
    assert not report.rejected_candidate_ids
    assert len(report.admitted_items) == 1
    assert report.admitted_items[0].evidence_id == leaf.evidence_id
    assert set(report.admitted_items[0].candidate_ids) == candidate_ids


def test_recovery_routes_still_reject_conflicting_source_content(
    bell_observation: RetrievalObservation,
) -> None:
    generation = _generation()
    query = "When does the harbour bell ring?"
    leaf = bell_observation.source_leaves[0]
    alternative = "The harbour bell rings three times when the east lock is closed."
    ordinary = adapt_provider_observation(
        bell_observation, generation=generation, query=query
    )
    altered_recovery = replace(
        bell_observation,
        diagnostics={"retrieval_kind": "authenticated_structural_context"},
        returned_text_by_evidence_id={leaf.evidence_id: alternative},
    )
    recovered = adapt_provider_observation(
        altered_recovery, generation=generation, query=query, lane=RetrievalLane.structural
    )
    valid_recovery = adapt_provider_observation(
        replace(bell_observation, diagnostics=altered_recovery.diagnostics),
        generation=generation,
        query=query,
        lane=RetrievalLane.structural,
    )
    with pytest.raises(ProviderExecutionError, match="disagree on candidate text"):
        executor_module._merge_provider_results((valid_recovery, recovered))
    leaves, _, _, returned_texts, policies, _ = executor_module._merge_provider_results(
        (ordinary, recovered)
    )
    report = admit_retrieval_candidates(
        query=query,
        policy=RequestAdmissionPolicy(
            request_id="harbour-handbook", generation_id=generation.generation_id
        ),
        candidates=ordinary.canonical_candidates() + recovered.canonical_candidates(),
        source_leaves=leaves,
        source_policy_records=policies,
        returned_text_by_candidate_id=returned_texts,
    )
    assert report.rejected_candidate_ids == (recovered.candidates[0].candidate_id,)
    assert report.decisions[1].rejection_codes == (
        AdmissionRejectionCode.returned_text_hash_mismatch,
    )
    assert report.admitted_items[0].candidate_ids == [ordinary.candidates[0].candidate_id]

    new_digest = text_digest(alternative)
    conflicting_leaf = leaf.model_copy(update={"content_digest": new_digest})
    conflicting_policy = bell_observation.source_policy_records[0].model_copy(
        update={"content_digest": new_digest}
    )
    conflicting_recovery = adapt_provider_observation(
        replace(
            altered_recovery,
            source_leaves=(conflicting_leaf,),
            source_policy_records=(conflicting_policy,),
        ),
        generation=generation,
        query=query,
        lane=RetrievalLane.structural,
    )
    with pytest.raises(ProviderExecutionError, match="disagree on source leaf"):
        executor_module._merge_provider_results((ordinary, conflicting_recovery))


def test_semantic_evidence_budget_preserves_prior_selections_and_corrective_results() -> None:
    evidence = tuple(
        SimpleNamespace(
            source_leaf=SimpleNamespace(evidence_id=f"evidence:{index}"),
            source_text=f"source {index}",
        )
        for index in range(1, 7)
    )

    bounded, omitted = _bounded_semantic_source_text(
        evidence,  # type: ignore[arg-type]
        maximum_evidence_items=4,
        preferred_evidence_ids=("evidence:2", "evidence:1"),
        corrective_evidence_ids=("evidence:6", "evidence:5"),
    )

    assert tuple(bounded) == (
        "evidence:2",
        "evidence:1",
        "evidence:6",
        "evidence:5",
    )
    assert omitted == 2


@pytest.mark.parametrize(("companions", "expected"), [({}, ("0", "3")), ({"0": ("2",)}, ("1", "3"))])
def test_required_paper_passage_keeps_its_place_in_a_tight_packet(companions, expected) -> None:
    evidence = tuple(
        SimpleNamespace(source_leaf=SimpleNamespace(evidence_id=str(i), document_id=doc),
                        source_text=f"Passage {i}")
        for i, doc in enumerate(["mission", "mission", "mission", "calibration"])
    )
    packet, omitted = _bounded_semantic_source_text(
        evidence, maximum_evidence_items=2, required_document_ids=("mission", "calibration"), required_evidence_ids=companions,
        material_evidence_groups=(("0",), ("1",)), continuity_evidence_ids=("0", "1", "2", "3"),
    )
    assert tuple(packet) == expected
    assert omitted == 2


def test_semantic_finalization_keeps_reused_invocations_once_in_event_outputs() -> None:
    pack_digest = "sha256:" + "1" * 64
    reused_invocation_digest = "sha256:" + "2" * 64
    stage_artifact_digest = "sha256:" + "3" * 64

    assert _ordered_unique_event_ids(
        pack_digest,
        reused_invocation_digest,
        reused_invocation_digest,
        stage_artifact_digest,
        pack_digest,
    ) == (
        pack_digest,
        reused_invocation_digest,
        stage_artifact_digest,
    )


def test_semantic_evidence_budget_balances_corrective_and_original_ranked_context() -> None:
    evidence = tuple(
        SimpleNamespace(
            source_leaf=SimpleNamespace(evidence_id=f"evidence:{index}"),
            source_text=f"source {index}",
        )
        for index in range(1, 9)
    )

    bounded, omitted = _bounded_semantic_source_text(
        evidence,  # type: ignore[arg-type]
        maximum_evidence_items=5,
        preferred_evidence_ids=("evidence:8",),
        corrective_evidence_ids=("evidence:7", "evidence:6", "evidence:5"),
        continuity_evidence_ids=("evidence:1", "evidence:2", "evidence:3"),
    )

    assert tuple(bounded) == (
        "evidence:8",
        "evidence:7",
        "evidence:1",
        "evidence:6",
        "evidence:2",
    )
    assert omitted == 3


def test_semantic_claim_handoff_can_retain_the_whole_authenticated_bound() -> None:
    evidence = tuple(
        SimpleNamespace(source_leaf=SimpleNamespace(evidence_id=f"evidence:{index}"))
        for index in range(1, 4)
    )

    legacy = _select_semantic_claim_evidence(
        evidence,  # type: ignore[arg-type]
        selected_evidence_ids={"evidence:1"},
        bounded_evidence_ids={"evidence:1", "evidence:2"},
        retain_bounded_candidates=False,
    )
    retained = _select_semantic_claim_evidence(
        evidence,  # type: ignore[arg-type]
        selected_evidence_ids={"evidence:1"},
        preferred_evidence_ids=("evidence:2", "evidence:1"),
        bounded_evidence_ids={"evidence:1", "evidence:2"},
        retain_bounded_candidates=True,
    )

    assert [item.source_leaf.evidence_id for item in legacy] == ["evidence:1"]
    assert [item.source_leaf.evidence_id for item in retained] == [
        "evidence:2",
        "evidence:1",
    ]


@pytest.mark.parametrize("proposal_count", [1, 2])
@pytest.mark.parametrize(
    "scope_origin",
    ["proposal", "complete_document_plan", "focused_plan", "unscoped", "excluded_scope", "targetless_complete",
     "navigation_focus", "navigation_stale", "navigation_unbound", "navigation_no_focus",
     "navigation_hard_scope", "navigation_outside_allowlist", "navigation_incapable",
     "navigation_explicit", "navigation_excluded", "navigation_target_excluded"],
)
def test_follow_up_document_scope_uses_the_corrective_provider_contract(
    proposal_count: int,
    scope_origin: str,
) -> None:
    class DualScopedProvider(_Provider):
        def __init__(self) -> None:
            super().__init__("dual-scoped")
            self.planned_scoped_calls = 0
            self.corrective_scoped_calls = 0
            self.exclusion_calls = 0
            self.unscoped_corrective_calls = 0

        def retrieve_scoped(
            self,
            query: str,
            *,
            generation: GenerationRef,
            allowed_document_ids: frozenset[str],
        ) -> RetrievalObservation:
            assert allowed_document_ids == frozenset({"document:1"})
            self.planned_scoped_calls += 1
            return self.retrieve(query, generation=generation)

        def retrieve_corrective_scoped(
            self,
            query: str,
            *,
            generation: GenerationRef,
            allowed_document_ids: frozenset[str],
        ) -> RetrievalObservation:
            assert allowed_document_ids == frozenset({"document:1"})
            self.corrective_scoped_calls += 1
            return self.retrieve(query, generation=generation)

        def retrieve_corrective(
            self,
            query: str,
            *,
            generation: GenerationRef,
        ) -> RetrievalObservation:
            self.unscoped_corrective_calls += 1
            return self.retrieve(query, generation=generation)

        def retrieve_excluding(
            self,
            query: str,
            *,
            generation: GenerationRef,
            excluded_document_ids: frozenset[str],
        ) -> RetrievalObservation:
            assert excluded_document_ids == frozenset({
                "document:1" if scope_origin == "navigation_target_excluded" else "document:other"
            })
            self.exclusion_calls += 1
            return self.retrieve(query, generation=generation)

    provider = DualScopedProvider()
    runner = DeterministicRequestRunner(providers=(provider,))
    request = _request()
    navigation_case = scope_origin.startswith("navigation_")
    if navigation_case or scope_origin in {"complete_document_plan", "focused_plan", "excluded_scope", "targetless_complete"}:
        request = replace(
            request,
            question_requirement_plan=QuestionRequirementPlan(
                plan_id="plan:corrective-document-scope",
                query_digest=text_digest(request.user_query),
                answer_shape="Answer from the requested document.",
                requirements=[AnswerRequirement(
                    requirement_id="requirement:1",
                    kind=RequirementKind.requested_item,
                    query_anchor="source",
                    requested_value="The requested source information.",
                    slot=1,
                )],
                planner_version="planner:test.v1",
                proposal_version="proposal:test.v1",
                retrieval_scope=(
                    DocumentRetrievalScope.focused
                    if navigation_case or scope_origin == "focused_plan"
                    else DocumentRetrievalScope.document_complete
                ),
                adaptive_context_document_ids=(
                    () if scope_origin == "targetless_complete" else ("document:1",)
                ),
            ),
        )

    coverage = None
    requirements = ()
    if navigation_case:
        request = replace(
            request,
            authenticated_navigation_document_ids=(
                frozenset() if scope_origin == "navigation_unbound" else frozenset({"document:1"})
            ),
            navigation_generation_id=(
                "generation:stale" if scope_origin == "navigation_stale"
                else request.generation.generation_id
            ),
            allowed_document_ids=(
                frozenset({"document:other"})
                if scope_origin == "navigation_outside_allowlist" else frozenset()
            ),
        )
        coverage = CoverageReport(
            request_id=request.request_id,
            generation_id=request.generation.generation_id,
            requirements=({
                "requirement_id": "requirement:1", "state": "missing",
                "reasons": (
                    "semantic_follow_up_focus:"
                    + ("different query" if scope_origin == "navigation_no_focus"
                       else "focused recovery query 0"),
                ),
            },),
            overall="partial",
        )
        requirements = (EvidenceRequirement(
            requirement_id="requirement:1", hop_id="hop:1",
            allowed_document_ids=(
                ("document:1",) if scope_origin == "navigation_hard_scope" else ()
            ),
        ),)
        if scope_origin == "navigation_incapable":
            provider.retrieve_corrective_scoped = None  # type: ignore[assignment]

    runner._retrieve(
        request,
        BudgetLedger(request.budget),
        query=request.user_query,
        allowed_document_ids=frozenset({"document:1"}),
    )
    results, diagnostics = runner._retrieve_wave(
        request,
        BudgetLedger(request.budget),
        proposals=tuple(
            FollowUpProposal(
                proposal_id=f"follow-up:corrective-scope:{ordinal}",
                query=f"focused recovery query {ordinal}",
                requirement_ids=("requirement:1",),
                document_ids=(("document:1",) if scope_origin in {"proposal", "navigation_explicit"} else ()),
            )
            for ordinal in range(proposal_count)
        ),
        excluded_document_ids=(
            frozenset({"document:1" if scope_origin == "navigation_target_excluded" else "document:other"})
            if scope_origin in {"excluded_scope", "navigation_excluded", "navigation_target_excluded"}
            else frozenset()
        ),
        coverage_report=coverage,
        requirements=requirements,
    )

    soft_focus = scope_origin in {"navigation_focus", "navigation_excluded"} and proposal_count > 1
    assert len(results) == proposal_count
    assert ("navigation_focus" in diagnostics) == soft_focus
    if soft_focus:
        assert diagnostics["navigation_focus"]["document_ids"] == ("document:1",)
        assert diagnostics["navigation_focus"]["broad_query_count"] == proposal_count - 1
    assert provider.planned_scoped_calls == 1
    assert provider.corrective_scoped_calls == (
        proposal_count if scope_origin in {"proposal", "complete_document_plan", "navigation_explicit"}
        else 1 if soft_focus else 0
    )
    assert provider.unscoped_corrective_calls == (
        proposal_count - int(soft_focus)
        if scope_origin in {"focused_plan", "unscoped", "targetless_complete"}
        or (navigation_case and scope_origin not in {"navigation_explicit", "navigation_excluded", "navigation_target_excluded"})
        else 0
    )
    assert provider.exclusion_calls == (
        proposal_count - int(soft_focus)
        if scope_origin in {"excluded_scope", "navigation_excluded", "navigation_target_excluded"} else 0
    )


class _Provider:
    def __init__(
        self,
        name: str,
        *,
        leaf: SourceLeafRef | None = None,
        answer: str = "Supported answer. [Document 1, section 1]",
        error: Exception | None = None,
        charged_duration_ms: int = 0,
    ) -> None:
        self.name = name
        self.leaf = leaf
        self.answer = answer
        self.error = error
        self.charged_duration_ms = charged_duration_ms
        self.calls = 0

    def retrieve(self, query: str, *, generation: GenerationRef) -> RetrievalObservation:
        del query
        self.calls += 1
        if self.error is not None:
            raise self.error
        leaf = self.leaf if self.leaf is not None else _leaf(generation.generation_id)
        return RetrievalObservation(
            provider_name=self.name,
            source_leaves=(leaf,),
            answer_text=self.answer,
            diagnostics={"charged_duration_ms": self.charged_duration_ms},
            returned_text_by_evidence_id={
                leaf.evidence_id: f"source text {leaf.leaf_id.split(':')[-1]}"
            },
            source_policy_records=(
                SourcePolicyRecord(
                    evidence_id=leaf.evidence_id,
                    generation_id=leaf.generation_id,
                    document_id=leaf.document_id,
                    content_digest=leaf.content_digest,
                ),
            ),
        )


def _with_competing_initial_groups(observation):
    extra = _leaf(suffix="initial-background").model_copy(update={"document_id": "document:1"})
    background = _Provider(observation.provider_name, leaf=extra).retrieve("", generation=_generation())
    return replace(
        observation,
        source_leaves=(*observation.source_leaves, extra),
        source_policy_records=(*observation.source_policy_records, *background.source_policy_records),
        returned_text_by_evidence_id={**observation.returned_text_by_evidence_id, **background.returned_text_by_evidence_id},
        diagnostics={"ranked_evidence_groups": {"A": [observation.source_leaves[0].evidence_id], "B": [extra.evidence_id]}},
    )


class _RelationProofAssessor:
    def __init__(
        self,
        *,
        verdict: RelationScopeVerdict,
        confidence: float = 0.73,
        expected_source_ids: set[str] | None = None,
    ) -> None:
        self.verdict = verdict
        self.confidence = confidence
        self.expected_source_ids = expected_source_ids
        self.call_count = 0
        self.last_diagnostics = {"fixture": "invented-proof"}

    def assess(
        self,
        *,
        plan: ReasoningPlan,
        requirements: tuple[EvidenceRequirement, ...],
        coverage: CoverageReport,
        source_text_by_evidence_id: Mapping[str, str],
        control: SemanticGroundingControl,
    ) -> RelationScopeProofProposal:
        control.raise_if_stopped()
        self.call_count += 1
        if self.expected_source_ids is not None:
            assert set(source_text_by_evidence_id) == self.expected_source_ids
        supporting_span_ids: tuple[str, ...] = ()
        if self.verdict == RelationScopeVerdict.established:
            evidence_id = sorted(source_text_by_evidence_id)[0]
            supporting_span_ids = (
                segment_source_text(
                    evidence_id=evidence_id,
                    source_text=source_text_by_evidence_id[evidence_id],
                )[0].span_id,
            )
        return RelationScopeProofProposal(
            proposal_version=PROPOSAL_VERSION,
            plan_digest=relation_scope_plan_digest(plan),
            requirements_digest=relation_scope_requirements_digest(requirements),
            coverage_digest=relation_scope_coverage_digest(coverage),
            source_scope_digest=relation_scope_source_digest(source_text_by_evidence_id),
            proofs=(
                RequirementProofProposal(
                    requirement_id=requirements[0].requirement_id,
                    verdict=self.verdict,
                    scope_alignment=ScopeAlignment.exact,
                    qualifier_support=QualifierSupport.complete,
                    supporting_span_ids=supporting_span_ids,
                    confidence=self.confidence,
                ),
            ),
        )


def _request(**changes: object) -> RunnerRequest:
    request = RunnerRequest(
        request_id="request-1",
        user_query="What does the source say?",
        generation=_generation(),
    )
    return replace(request, **changes)


def _figure_dispatch_requirement_plan() -> QuestionRequirementPlan:
    return QuestionRequirementPlan(
        plan_id="plan:pre-sufficiency-figure-dispatch",
        query_digest=text_digest("What does the source say?"),
        answer_shape="A source-grounded answer.",
        requirements=(
            AnswerRequirement(
                requirement_id="requirement:figure-value",
                kind=RequirementKind.requested_item,
                query_anchor="source",
                requested_value="The supported value.",
                slot=1,
            ),
        ),
        planner_version="planner:test.v1",
        proposal_version="proposal:test.v1",
    )


def test_referenced_figure_dispatch_precedes_first_coverage_calculation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []
    original_assess_coverage = executor_module.assess_coverage
    original_decide_sufficiency = executor_module.decide_sufficiency

    class Assessor:
        def assess(self, **kwargs: object) -> SemanticSufficiencyProposal:
            requirements = kwargs["requirements"]
            source_text_by_evidence_id = kwargs["source_text_by_evidence_id"]
            source_document_id_by_evidence_id = kwargs[
                "source_document_id_by_evidence_id"
            ]
            evidence_ids = tuple(sorted(source_text_by_evidence_id))  # type: ignore[arg-type]
            requirement_ids = tuple(  # type: ignore[union-attr]
                requirement.requirement_id for requirement in requirements
            )
            return SemanticSufficiencyProposal(
                status=SufficiencyStatus.sufficient,
                disposition=AnswerDisposition.answer,
                assessed_requirement_ids=requirement_ids,
                referenced_evidence_ids=evidence_ids,
                referenced_document_ids=tuple(
                    sorted(set(source_document_id_by_evidence_id.values()))  # type: ignore[union-attr]
                ),
                reasons=("The admitted source supports the planned requirement.",),
                requirement_findings=tuple(
                    SemanticRequirementCoverageFinding(
                        requirement_id=requirement_id,
                        state=SemanticRequirementCoverageState.covered,
                        evidence_ids=evidence_ids,
                    )
                    for requirement_id in requirement_ids
                ),
            )

    def dispatch(**kwargs: object) -> ReferencedFigureDispatchBatch:
        assert kwargs["request_id"] == "request-1"
        assert kwargs["question"] == "What does the source say?"
        assert kwargs["active_generation_id"] == "generation-1"
        assert kwargs["requirement_plan"] == _figure_dispatch_requirement_plan()
        assert isinstance(kwargs["cancellation"], threading.Event)
        order.append("figure_dispatch")
        return ReferencedFigureDispatchBatch(
            request_id="request-1",
            active_generation_id="generation-1",
            status=ReferencedFigureDispatchBatchStatus.empty,
            shortlist_outcome=ReferencedFigureShortlistOutcome(
                status=ReferencedFigureShortlistStatus.empty,
                supplied_candidate_ids=(),
            ),
            reads=(),
        )

    def ordered_assess_coverage(*args: object, **kwargs: object) -> CoverageReport:
        assert order == ["figure_dispatch"]
        order.append("coverage")
        return original_assess_coverage(*args, **kwargs)  # type: ignore[arg-type]

    def ordered_decide_sufficiency(*args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        assert order == ["figure_dispatch", "coverage"]
        order.append("sufficiency")
        return original_decide_sufficiency(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(executor_module, "assess_coverage", ordered_assess_coverage)
    monkeypatch.setattr(executor_module, "decide_sufficiency", ordered_decide_sufficiency)
    result = DeterministicRequestRunner(
        providers=(_Provider("corpus"),),
        semantic_sufficiency_assessor=Assessor(),  # type: ignore[arg-type]
        referenced_figure_dispatcher=dispatch,
    ).run(
        _request(
            question_requirement_plan=_figure_dispatch_requirement_plan(),
            semantic_authoritative=True,
        )
    )

    assert order[:3] == ["figure_dispatch", "coverage", "sufficiency"]
    assert result.provider_diagnostics["referenced_figure_dispatch"]["status"] == "empty"


def test_cancelled_referenced_figure_dispatch_stops_before_coverage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def dispatch(**kwargs: object) -> ReferencedFigureDispatchBatch:
        return ReferencedFigureDispatchBatch(
            request_id=str(kwargs["request_id"]),
            active_generation_id=str(kwargs["active_generation_id"]),
            status=ReferencedFigureDispatchBatchStatus.cancelled,
            reads=(),
            limitation_code="referenced_figure_dispatch_cancelled",
        )

    def unexpected_coverage(*args: object, **kwargs: object) -> CoverageReport:
        raise AssertionError("coverage ran after cancelled referenced-figure dispatch")

    monkeypatch.setattr(executor_module, "assess_coverage", unexpected_coverage)
    result = DeterministicRequestRunner(
        providers=(_Provider("corpus"),),
        referenced_figure_dispatcher=dispatch,
    ).run(_request(question_requirement_plan=_figure_dispatch_requirement_plan()))

    assert result.terminal_outcome.kind == TerminalOutcomeKind.cancelled
    assert result.terminal_outcome.diagnostics["cause"] == (
        "referenced_figure_dispatch_cancelled"
    )


def test_unexpected_referenced_figure_dispatch_failure_is_a_fail_closed_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def dispatch(**_kwargs: object) -> ReferencedFigureDispatchBatch:
        raise ValueError("source caption should never appear in durable diagnostics")

    def unexpected_coverage(*args: object, **kwargs: object) -> CoverageReport:
        raise AssertionError("coverage ran after failed referenced-figure dispatch")

    monkeypatch.setattr(executor_module, "assess_coverage", unexpected_coverage)
    result = DeterministicRequestRunner(
        providers=(_Provider("corpus"),),
        referenced_figure_dispatcher=dispatch,
    ).run(_request(question_requirement_plan=_figure_dispatch_requirement_plan()))

    assert result.terminal_outcome.kind == TerminalOutcomeKind.internal_error
    assert result.terminal_outcome.diagnostics["cause"] == (
        "referenced_figure_dispatch_failed:ValueError"
    )
    diagnostic = result.provider_diagnostics["referenced_figure_dispatch"]
    assert diagnostic == {
        "schema_version": "ragi.referenced-figure-dispatch-diagnostic.v1",
        "status": "internal_error",
        "error_type": "ValueError",
        "limitation_code": "referenced_figure_dispatch_internal_error",
    }


def _decomposed_scope_fixture() -> tuple[
    RunnerRequest,
    ReasoningPlan,
    tuple[EvidenceRequirement, ...],
    tuple[ClaimEvidence, ...],
]:
    requirement_id = "requirement:comparison"
    requirement_plan = QuestionRequirementPlan(
        plan_id="plan:decomposed",
        query_digest=text_digest("Compare the sources."),
        answer_shape="A source-grounded comparison.",
        requirements=[
            AnswerRequirement(
                requirement_id=requirement_id,
                kind=RequirementKind.requested_item,
                query_anchor="sources",
                requested_value="The supported comparison.",
                slot=1,
            )
        ],
        planner_version="planner:test.v1",
        proposal_version="proposal:test.v1",
        adaptive_context_modes=(AdaptiveContextMode.multi_scope,),
        adaptive_context_document_ids=("document:1", "document:2", "document:3"),
        decomposed_scope_reading_required=True,
    )
    request = _request(
        question_requirement_plan=requirement_plan,
        semantic_pipeline_profile_id="semantic:test.v1",
        maximum_decomposed_scopes=2,
    )
    plan = ReasoningPlan(
        request_id=request.request_id,
        generation=request.generation,
        hops=[
            {
                "hop_id": "hop:comparison",
                "question": "Compare the sources.",
            }
        ],
        rationale="The answer requires evidence from distinct documents.",
        required_answer_shape="A source-grounded comparison.",
    )
    requirements = (
        EvidenceRequirement(
            requirement_id=requirement_id,
            hop_id="hop:comparison",
        ),
    )
    evidence = tuple(
        ClaimEvidence(
            source_leaf=_leaf(suffix=str(index)),
            source_text=f"source text {index}",
            source_policy=SourcePolicyRecord(
                evidence_id=f"source-leaf:{index}",
                generation_id="generation-1",
                document_id=f"document:{index}",
                content_digest=text_digest(f"source text {index}"),
            ),
        )
        for index in (3, 1, 2)
    )
    return request, plan, requirements, evidence


def test_decomposed_scope_progress_count_uses_admitted_evidence_when_plan_ids_empty() -> None:
    request, _plan, _requirements, evidence = _decomposed_scope_fixture()
    assert request.question_requirement_plan is not None
    requirement_plan = request.question_requirement_plan.model_copy(
        update={"adaptive_context_document_ids": ()}
    )

    assert _eligible_decomposed_scope_document_ids(
        requirement_plan=requirement_plan,
        evidence=evidence,
    ) == ("document:3", "document:1", "document:2")


def test_decomposed_scope_uses_evidence_rank_ahead_of_plan_hints() -> None:
    request, _plan, _requirements, evidence = _decomposed_scope_fixture()
    assert request.question_requirement_plan is not None
    requirement_plan = request.question_requirement_plan.model_copy(
        update={"adaptive_context_document_ids": ("document:2",)}
    )

    assert _eligible_decomposed_scope_document_ids(
        requirement_plan=requirement_plan,
        evidence=evidence,
    ) == ("document:3", "document:1", "document:2")


def test_decomposed_scope_reading_is_bounded_and_stably_joined() -> None:
    request, plan, requirements, evidence = _decomposed_scope_fixture()

    class Assessor:
        def assess(self, **kwargs: object) -> SemanticSufficiencyProposal:
            evidence_ids = tuple(sorted(kwargs["source_text_by_evidence_id"]))  # type: ignore[arg-type]
            return SemanticSufficiencyProposal(
                status=SufficiencyStatus.sufficient,
                disposition=AnswerDisposition.answer,
                assessed_requirement_ids=(requirements[0].requirement_id,),
                referenced_evidence_ids=evidence_ids,
                referenced_document_ids=tuple(
                    item.source_leaf.document_id
                    for item in evidence
                    if item.source_leaf.evidence_id in evidence_ids
                ),
                reasons=("The admitted source supports the requirement.",),
                requirement_findings=(
                    SemanticRequirementCoverageFinding(
                        requirement_id=requirements[0].requirement_id,
                        state=SemanticRequirementCoverageState.covered,
                        evidence_ids=evidence_ids,
                    ),
                ),
            )

    selected, diagnostics = _run_decomposed_scope_reading(
        request=request,
        plan=plan,
        requirements=requirements,
        coverage=CoverageReport(
            request_id=request.request_id,
            generation_id=request.generation.generation_id,
            requirements=(),
            overall="missing",
        ),
        evidence=evidence,
        semantic_assessor=Assessor(),  # type: ignore[arg-type]
        maximum_evidence_items=8,
    )

    assert selected == ()
    assert diagnostics["path"] == "decomposed_width_one_fallback_combined"
    assert diagnostics["fallback_reason"] == "scope_count_exceeded_admitted_ceiling"
    assert diagnostics["parallel_width"] == 1
    assert diagnostics["scope_reader_count"] == 2
    assert diagnostics["omitted_scope_count"] == 1
    assert diagnostics["failed_scope_count"] == 0
    assert diagnostics["join_digest"].startswith("sha256:")


def test_decomposed_scope_reading_prefers_dossiers_when_every_scope_settles() -> None:
    request, plan, requirements, evidence = _decomposed_scope_fixture()
    plan = plan.model_copy(update={"retrieval_scope": DocumentRetrievalScope.document_complete})
    request = replace(request, maximum_decomposed_scopes=3)

    class Assessor:
        def assess(self, **kwargs: object) -> SemanticSufficiencyProposal:
            assert kwargs["plan"].retrieval_scope == DocumentRetrievalScope.focused  # type: ignore[union-attr]
            evidence_ids = tuple(sorted(kwargs["source_text_by_evidence_id"]))  # type: ignore[arg-type]
            return SemanticSufficiencyProposal(
                status=SufficiencyStatus.sufficient,
                disposition=AnswerDisposition.answer,
                assessed_requirement_ids=(requirements[0].requirement_id,),
                referenced_evidence_ids=evidence_ids,
                referenced_document_ids=tuple(
                    item.source_leaf.document_id
                    for item in evidence
                    if item.source_leaf.evidence_id in evidence_ids
                ),
                reasons=("The admitted source supports the requirement.",),
                requirement_findings=(
                    SemanticRequirementCoverageFinding(
                        requirement_id=requirements[0].requirement_id,
                        state=SemanticRequirementCoverageState.covered,
                        evidence_ids=evidence_ids,
                    ),
                ),
            )

    selected, diagnostics = _run_decomposed_scope_reading(
        request=request,
        plan=plan,
        requirements=requirements,
        coverage=CoverageReport(
            request_id=request.request_id,
            generation_id=request.generation.generation_id,
            requirements=(),
            overall="missing",
        ),
        evidence=evidence,
        semantic_assessor=Assessor(),  # type: ignore[arg-type]
        maximum_evidence_items=8,
    )

    assert selected == ("source-leaf:3", "source-leaf:1", "source-leaf:2")
    assert diagnostics["path"] == "decomposed_width_one"
    assert diagnostics["failed_scope_count"] == 0
    assert diagnostics["omitted_scope_count"] == 0
    assert plan.retrieval_scope == DocumentRetrievalScope.document_complete


def test_decomposed_scope_reading_width_two_overlaps_and_preserves_stable_join() -> None:
    request, plan, requirements, evidence = _decomposed_scope_fixture()
    request = replace(
        request,
        maximum_decomposed_scopes=3,
        semantic_concurrency_policy=PARALLEL_SCOPE_CONCURRENCY_POLICY,
        semantic_concurrency_limit=2,
    )

    class Assessor:
        active = 0
        maximum_active = 0
        lock = threading.Lock()

        def fork_for_scope(self) -> Assessor:
            return Assessor()

        def assess(self, **kwargs: object) -> SemanticSufficiencyProposal:
            with self.lock:
                Assessor.active += 1
                Assessor.maximum_active = max(Assessor.maximum_active, Assessor.active)
            try:
                time.sleep(0.02)
                evidence_ids = tuple(
                    sorted(kwargs["source_text_by_evidence_id"])  # type: ignore[arg-type]
                )
                return SemanticSufficiencyProposal(
                    status=SufficiencyStatus.sufficient,
                    disposition=AnswerDisposition.answer,
                    assessed_requirement_ids=(requirements[0].requirement_id,),
                    referenced_evidence_ids=evidence_ids,
                    referenced_document_ids=tuple(
                        item.source_leaf.document_id
                        for item in evidence
                        if item.source_leaf.evidence_id in evidence_ids
                    ),
                    reasons=("The admitted source supports the requirement.",),
                    requirement_findings=(
                        SemanticRequirementCoverageFinding(
                            requirement_id=requirements[0].requirement_id,
                            state=SemanticRequirementCoverageState.covered,
                            evidence_ids=evidence_ids,
                        ),
                    ),
                )
            finally:
                with self.lock:
                    Assessor.active -= 1

    selected, diagnostics = _run_decomposed_scope_reading(
        request=request,
        plan=plan,
        requirements=requirements,
        coverage=CoverageReport(
            request_id=request.request_id,
            generation_id=request.generation.generation_id,
            requirements=(),
            overall="missing",
        ),
        evidence=evidence,
        semantic_assessor=Assessor(),  # type: ignore[arg-type]
        maximum_evidence_items=8,
    )

    assert selected == ("source-leaf:3", "source-leaf:1", "source-leaf:2")
    assert diagnostics["path"] == "decomposed_width_two"
    assert diagnostics["parallel_width"] == 2
    assert diagnostics["maximum_active_branches"] == 2
    assert diagnostics["branch_overlap_ms"] > 0
    assert diagnostics["summed_branch_ms"] > diagnostics["wave_elapsed_ms"]
    assert len(diagnostics["work_item_ids"]) == 3


def test_decomposed_scope_reader_failure_settles_without_foreign_evidence() -> None:
    request, plan, requirements, evidence = _decomposed_scope_fixture()

    class BrokenAssessor:
        def assess(self, **_kwargs: object) -> SemanticSufficiencyProposal:
            raise ValueError("malformed scope result")

    selected, diagnostics = _run_decomposed_scope_reading(
        request=request,
        plan=plan,
        requirements=requirements,
        coverage=SimpleNamespace(),
        evidence=evidence,
        semantic_assessor=BrokenAssessor(),  # type: ignore[arg-type]
        maximum_evidence_items=8,
    )

    assert selected == ()
    assert diagnostics["scope_reader_count"] == 2
    assert diagnostics["failed_scope_count"] == 2
    assert diagnostics["path"] == "decomposed_width_one_fallback_combined"
    assert diagnostics["fallback_reason"] == "scope_reader_failure"
    assert diagnostics["qualifying_evidence_count"] == 0
    assert diagnostics["missing_aspect_count"] == 1


def test_decomposed_scope_reading_propagates_cancellation() -> None:
    request, plan, requirements, evidence = _decomposed_scope_fixture()

    class CancelledAssessor:
        def assess(self, **_kwargs: object) -> SemanticSufficiencyProposal:
            raise SemanticCancellationError("cancelled")

    with pytest.raises(SemanticCancellationError, match="cancelled"):
        _run_decomposed_scope_reading(
            request=request,
            plan=plan,
            requirements=requirements,
            coverage=SimpleNamespace(),
            evidence=evidence,
            semantic_assessor=CancelledAssessor(),  # type: ignore[arg-type]
            maximum_evidence_items=8,
        )


def test_complete_run_uses_every_authoritative_stage_and_checkpoints_each_transition() -> None:
    progress: list[QuestionProgressUpdate] = []
    result = DeterministicRequestRunner(
        providers=(_Provider("corpus"),),
        progress=progress.append,
    ).run(_request())

    assert result.terminal_outcome.kind == TerminalOutcomeKind.completed
    assert result.snapshot.state == RunnerState.complete
    assert result.snapshot.retrieval_rounds == 1
    assert len(result.events) == len(result.checkpoints)
    assert [event.sequence for event in result.events] == list(range(1, len(result.events) + 1))
    assert RunnerState.disclosure_reviewed in {event.to_state for event in result.events}
    assert result.admitted_evidence_ids == ["source-leaf:1"]
    assert result.candidates[0].generation_id == "generation-1"
    assert result.candidates[0].returned_text_digest.startswith("sha256:")
    replayed = replay_events(
        request_id="request-1",
        total_budget_ms=30_000,
        events=result.events,
    )
    assert replayed.model_dump(mode="json") == result.snapshot.model_dump(mode="json")
    assert [
        update.status
        for update in progress
        if update.stage == QuestionProgressStage.producing_answer
    ] == [
        QuestionProgressStatus.started,
        QuestionProgressStatus.completed,
    ]


def test_semantic_sufficiency_can_block_topical_but_unsupported_answer() -> None:
    class Assessor:
        def assess(self, **kwargs: object) -> SemanticSufficiencyProposal:
            assert kwargs["source_text_by_evidence_id"] == {"source-leaf:1": "source text 1"}
            return SemanticSufficiencyProposal(
                status=SufficiencyStatus.insufficient,
                disposition=AnswerDisposition.abstain,
                assessed_requirement_ids=("requirement:source-hop-1",),
                referenced_evidence_ids=("source-leaf:1",),
                referenced_document_ids=("document:1",),
                reasons=("the source does not establish the requested relation",),
            )

    result = DeterministicRequestRunner(
        providers=(_Provider("corpus"),),
        semantic_sufficiency_assessor=Assessor(),
    ).run(_request())

    assert result.terminal_outcome.kind == TerminalOutcomeKind.insufficient_evidence
    decision = result.provider_diagnostics["sufficiency_decision"]
    assert decision["semantic_assessor_used"] is True
    assert decision["status"] == "insufficient"
    assert decision["answerability_issue"] == "reasoning_uncertainty"


def test_invalid_optional_structural_recovery_continues_with_admitted_evidence() -> None:
    class BrokenStructuralProvider(_Provider):
        def recover_structural_context(self, *_args: object, **_kwargs: object) -> object:
            raise ValueError("invented invalid structural relation")

    class Assessor:
        def assess(self, **_kwargs: object) -> SemanticSufficiencyProposal:
            return SemanticSufficiencyProposal(
                status=SufficiencyStatus.insufficient,
                disposition=AnswerDisposition.abstain,
                assessed_requirement_ids=("requirement:source-hop-1",),
                referenced_evidence_ids=("source-leaf:1",),
                referenced_document_ids=("document:1",),
                reasons=("an adjacent passage may contain the missing support",),
                requirement_findings=(
                    SemanticRequirementCoverageFinding(
                        requirement_id="requirement:source-hop-1",
                        state=SemanticRequirementCoverageState.missing_recoverable,
                        evidence_ids=("source-leaf:1",),
                        gap_description="Adjacent support is unavailable.",
                        adjacent_context_needed=True,
                    ),
                ),
            )

    progress: list[QuestionProgressUpdate] = []
    result = DeterministicRequestRunner(
        providers=(BrokenStructuralProvider("corpus"),),
        semantic_sufficiency_assessor=Assessor(),
        structural_recovery_policy=StructuralContextRecoveryPolicy(),
        progress=progress.append,
    ).run(_request(semantic_authoritative=True))

    assert result.terminal_outcome.kind == TerminalOutcomeKind.insufficient_evidence
    assert result.provider_diagnostics["structural_context_recovery_status"] == (
        "failed_without_widening_scope"
    )
    assert result.provider_diagnostics["structural_recovery_error"] == "ValueError"
    structural = [
        update
        for update in progress
        if update.stage == QuestionProgressStage.recovering_structural_context
    ]
    assert [update.status for update in structural] == [
        QuestionProgressStatus.started,
        QuestionProgressStatus.failed,
    ]


@pytest.mark.parametrize(("late", "reorder_final"), [(False, False), (False, True), (True, False)])
def test_reference_context_joins_the_same_admission_and_reassessment_transaction(late, reorder_final) -> None:
    policy = ReferenceTraversalPolicy(
        policy_id="fixture-reference-policy.v1",
        mode=ReferenceTraversalMode.outgoing_only,
        maximum_waves=1,
        maximum_mentions=4,
        maximum_targets=4,
        maximum_targets_per_mention=1,
        maximum_context_characters=4_000,
        maximum_scoped_target_hits=2,
        detect_cycles=True,
        require_same_document=True,
    )

    class ReferenceProvider(_Provider):
        def retrieve(self, query, *, generation):
            if late:
                self.leaf = _leaf(suffix="3" if self.calls == 0 else "1").model_copy(update={"document_id": "document:1"})
            observation = super().retrieve(query, generation=generation)
            return _with_competing_initial_groups(observation) if late and self.calls == 1 else observation

        def recover_reference_context(self, **kwargs: object):
            proposal = kwargs["proposal"]
            mention = kwargs["mention"]
            target = _leaf(suffix="2").model_copy(update={"document_id": "document:1"})
            observation = RetrievalObservation(
                provider_name=self.name,
                source_leaves=(target,),
                answer_text="source text 2",
                diagnostics={"retrieval_kind": "authenticated_internal_reference_context"},
                returned_text_by_evidence_id={target.evidence_id: "source text 2"},
                source_policy_records=(
                    SourcePolicyRecord(
                        evidence_id=target.evidence_id,
                        generation_id=target.generation_id,
                        document_id=target.document_id,
                        content_digest=target.content_digest,
                    ),
                ),
            )
            step = ReferenceTraversalStep(
                step_id="reference-step:fixture",
                mention_id=mention.mention_id,  # type: ignore[union-attr]
                source_anchor_id="reference-anchor:origin",
                target_anchor_id="reference-anchor:target",
                edge_id="reference-edge:fixture",
                direction=ReferenceDirection.forward,
                wave=1,
                disposition="selected",
                source_order_from=0,
                source_order_to=1,
            )
            traversal = ReferenceTraversalRecord(
                record_id="reference-traversal:fixture",
                request_id="request-1",
                generation_id="generation-1",
                policy=policy,
                policy_digest=policy.digest,
                steps=(step,),
                context_character_count=len("source text 2"),
            )
            assert proposal.evidence_id == "source-leaf:1"  # type: ignore[union-attr]
            return observation, ReferenceFollowResult(
                traversal=traversal,
                selected_passages=(),
                attachments=(),
                limitations=(),
            )

    class Assessor:
        def __init__(self) -> None:
            self.limits = SimpleNamespace(maximum_evidence_items=2)
            self.calls = 0
            self.proposed_references = (
                SemanticReferenceContextProposal(
                    requirement_id="requirement:source-hop-1",
                    evidence_alias="E1",
                    quoted_mention="source text",
                    target_description="Appendix A",
                    expected_target_kind="appendix",
                    material=True,
                    reason="The target is needed to complete the requirement.",
                ),
            )
            self.last_reference_evidence_id_by_alias = {"E1": "source-leaf:1"}

        def assess(self, **_kwargs: object) -> SemanticSufficiencyProposal:
            self.calls += 1
            self.last_reference_context_requests = self.proposed_references
            if late and self.calls == 1:
                self.last_reference_context_requests = ()
                return SemanticSufficiencyProposal(
                    status="insufficient", disposition="abstain",
                    assessed_requirement_ids=("requirement:source-hop-1",),
                    referenced_evidence_ids=("source-leaf:3",), referenced_document_ids=("document:1",),
                    reasons=("The appendix pointer is missing.",),
                    requirement_findings=(SemanticRequirementCoverageFinding(
                        requirement_id="requirement:source-hop-1", state="missing_recoverable",
                        evidence_ids=("source-leaf:3",), gap_description="Find the appendix pointer.",
                    ),),
                )
            if self.calls == 1 + int(late):
                return SemanticSufficiencyProposal(
                    status=SufficiencyStatus.partial,
                    disposition=AnswerDisposition.qualified_answer,
                    assessed_requirement_ids=("requirement:source-hop-1",),
                    referenced_evidence_ids=("source-leaf:1",),
                    referenced_document_ids=("document:1",),
                    reasons=("The referenced appendix is required.",),
                    requirement_findings=(
                        SemanticRequirementCoverageFinding(
                            requirement_id="requirement:source-hop-1",
                            state=SemanticRequirementCoverageState.qualified,
                            evidence_ids=("source-leaf:1",),
                            gap_description="The target has not yet been attached.",
                        ),
                    ),
                )
            self.last_reference_context_requests = ()
            self.last_reference_evidence_id_by_alias = {}
            self.last_referenced_evidence_ids = (
                ("source-leaf:1", "source-leaf:2") if reorder_final else ("source-leaf:2", "source-leaf:1")
            )
            return SemanticSufficiencyProposal(
                status=SufficiencyStatus.sufficient,
                disposition=AnswerDisposition.answer,
                assessed_requirement_ids=("requirement:source-hop-1",),
                referenced_evidence_ids=("source-leaf:1", "source-leaf:2"),
                referenced_document_ids=("document:1",),
                reasons=("The referring and target passages jointly support the answer.",),
                requirement_findings=(
                    SemanticRequirementCoverageFinding(
                        requirement_id="requirement:source-hop-1",
                        state=SemanticRequirementCoverageState.covered,
                        evidence_ids=("source-leaf:1", "source-leaf:2"),
                    ),
                ),
            )

    class Proposer:
        def propose(self, **kwargs):
            return FollowUpProposal(
                proposal_id="proposal:appendix", query="source appendix pointer",
                requirement_ids=("requirement:source-hop-1",),
            )

    assessor = Assessor()
    progress: list[QuestionProgressUpdate] = []
    result = DeterministicRequestRunner(
        providers=(ReferenceProvider("saved-project-search"),),
        follow_up_proposer=Proposer() if late else None,
        semantic_sufficiency_assessor=assessor,
        reference_traversal_policy=policy,
        progress=progress.append,
    ).run(_request(semantic_authoritative=True))

    packets = result.provider_diagnostics["assessment_evidence_packets"]
    structural = next(item["evidence_ids"] for item in packets if item["stage"] == "structural")
    final = next(item["evidence_ids"] for item in packets if item["stage"] == "final")
    if late:
        assert set(structural) == {"source-leaf:1", "source-leaf:2"}
        assert set(final) == set(structural)
    if not late:
        assert set(structural) == set(final)
        assert (structural != final) == reorder_final
    assert ("final_semantic_assessment_reused" in result.provider_diagnostics) == (structural == final)
    assert assessor.calls == 2 + int(late) + int(structural != final)
    diagnostic = result.provider_diagnostics["reference_recovery_diagnostic"]
    assert diagnostic["status"] == "completed"
    assert diagnostic["stage"] == "complete"
    assert diagnostic["reason_code"] is None
    assert diagnostic["exception_type"] is None
    assert diagnostic["processed_request_count"] == 1
    assert diagnostic["observed_target_count"] == 1
    assert "source-leaf:2" in result.admitted_evidence_ids
    assert result.provider_diagnostics["reference_context_selected_evidence_ids"] == [
        "source-leaf:2"
    ]
    assert (
        result.provider_diagnostics["reference_context_recovery"][0]["traversal"]["record_id"]
        == "reference-traversal:fixture"
    )
    related_progress = [
        item.status
        for item in progress
        if item.stage == QuestionProgressStage.recovering_structural_context
    ]
    assert related_progress == [
        *((QuestionProgressStatus.skipped,) if late else ()),
        QuestionProgressStatus.started,
        QuestionProgressStatus.completed,
    ]
    reference_progress = [
        item.status
        for item in progress
        if item.stage == QuestionProgressStage.following_document_references
    ]
    assert reference_progress == [
        *((QuestionProgressStatus.skipped,) if late else ()),
        QuestionProgressStatus.started,
        QuestionProgressStatus.completed,
    ]


def test_reference_failure_keeps_admitted_evidence_and_records_public_limitation() -> None:
    policy = ReferenceTraversalPolicy(
        policy_id="fixture-reference-failure-policy.v1",
        mode=ReferenceTraversalMode.outgoing_only,
        maximum_waves=1,
        maximum_mentions=4,
        maximum_targets=4,
        maximum_targets_per_mention=1,
        maximum_context_characters=4_000,
        maximum_scoped_target_hits=2,
        detect_cycles=True,
        require_same_document=True,
    )

    class BrokenReferenceProvider(_Provider):
        def recover_reference_context(self, **_kwargs: object):
            raise RuntimeError("fixture resolver failure")

    class Assessor:
        def __init__(self) -> None:
            self.last_reference_context_requests = (
                SemanticReferenceContextProposal(
                    requirement_id="requirement:source-hop-1",
                    evidence_alias="E1",
                    quoted_mention="source text",
                    target_description="Appendix A",
                    expected_target_kind="appendix",
                    material=True,
                    reason="The target is material to the requirement.",
                ),
            )
            self.last_reference_evidence_id_by_alias = {"E1": "source-leaf:1"}

        def assess(self, **_kwargs: object) -> SemanticSufficiencyProposal:
            return SemanticSufficiencyProposal(
                status=SufficiencyStatus.partial,
                disposition=AnswerDisposition.qualified_answer,
                assessed_requirement_ids=("requirement:source-hop-1",),
                referenced_evidence_ids=("source-leaf:1",),
                referenced_document_ids=("document:1",),
                reasons=("The admitted source supports a bounded partial answer.",),
                requirement_findings=(
                    SemanticRequirementCoverageFinding(
                        requirement_id="requirement:source-hop-1",
                        state=SemanticRequirementCoverageState.qualified,
                        evidence_ids=("source-leaf:1",),
                        gap_description="The referenced appendix remains unresolved.",
                    ),
                ),
            )

    progress: list[QuestionProgressUpdate] = []
    result = DeterministicRequestRunner(
        providers=(BrokenReferenceProvider("corpus"),),
        semantic_sufficiency_assessor=Assessor(),
        reference_traversal_policy=policy,
        progress=progress.append,
    ).run(_request(semantic_authoritative=True))

    assert result.terminal_outcome.kind == TerminalOutcomeKind.partial_answer
    assert result.admitted_evidence_ids == ["source-leaf:1"]
    diagnostic = result.provider_diagnostics["reference_recovery_diagnostic"]
    assert diagnostic["stage"] == "reference_recovery"
    assert diagnostic["reason_code"] == "provider_recovery_failed"
    assert diagnostic["exception_type"] == "RuntimeError"
    assert diagnostic["processed_request_count"] == 0
    assert result.provider_diagnostics["structural_context_recovery_status"] == (
        "failed_internal_error"
    )
    assert result.provider_diagnostics["reference_context_limitations"] == [
        "One cross-reference in the document could not be checked. This answer is based "
        "on the source passages listed above, but may omit relevant context from that "
        "referenced section."
    ]
    assert [
        item.status
        for item in progress
        if item.stage == QuestionProgressStage.following_document_references
    ] == [QuestionProgressStatus.started, QuestionProgressStatus.failed]


def test_invalid_structural_recovery_anchor_fails_soft_before_request_creation() -> None:
    class Assessor:
        def assess(self, **_kwargs: object) -> SemanticSufficiencyProposal:
            return SemanticSufficiencyProposal(
                status=SufficiencyStatus.insufficient,
                disposition=AnswerDisposition.abstain,
                assessed_requirement_ids=("requirement:source-hop-1",),
                referenced_evidence_ids=("source-leaf:1",),
                referenced_document_ids=("document:1",),
                reasons=("an adjacent passage may contain the missing support",),
                requirement_findings=(
                    SemanticRequirementCoverageFinding(
                        requirement_id="requirement:source-hop-1",
                        state=SemanticRequirementCoverageState.missing_recoverable,
                        evidence_ids=(),
                        gap_description="Adjacent support has no admitted anchor.",
                        adjacent_context_needed=True,
                    ),
                ),
            )

    progress: list[QuestionProgressUpdate] = []
    result = DeterministicRequestRunner(
        providers=(_Provider("corpus"),),
        semantic_sufficiency_assessor=Assessor(),
        structural_recovery_policy=StructuralContextRecoveryPolicy(),
        progress=progress.append,
    ).run(_request(semantic_authoritative=True))

    assert result.terminal_outcome.kind == TerminalOutcomeKind.insufficient_evidence
    assert result.provider_diagnostics["structural_context_recovery_status"] == (
        "failed_without_widening_scope"
    )
    assert result.provider_diagnostics["structural_recovery_error"] == "ValueError"
    structural = [
        update
        for update in progress
        if update.stage == QuestionProgressStage.recovering_structural_context
    ]
    assert [update.status for update in structural] == [QuestionProgressStatus.failed]


def test_excess_structural_anchors_are_rank_truncated_within_policy() -> None:
    findings = (
        SemanticRequirementCoverageFinding(
            requirement_id="requirement:one",
            state=SemanticRequirementCoverageState.missing_recoverable,
            evidence_ids=("source-leaf:1", "source-leaf:2", "source-leaf:3"),
            gap_description="The next paragraph may complete requirement one.",
            adjacent_context_needed=True,
        ),
        SemanticRequirementCoverageFinding(
            requirement_id="requirement:two",
            state=SemanticRequirementCoverageState.missing_recoverable,
            evidence_ids=("source-leaf:2", "source-leaf:4", "source-leaf:5"),
            gap_description="The next paragraph may complete requirement two.",
            adjacent_context_needed=True,
        ),
    )

    requests, omitted = _bounded_structural_recovery_requests(
        request_id="request:one",
        generation_id="generation-1",
        adjacent_findings=findings,
        policy=StructuralContextRecoveryPolicy(),
    )

    assert [request.anchor_evidence_ids for request in requests] == [
        ("source-leaf:1", "source-leaf:2"),
        ("source-leaf:4", "source-leaf:5"),
    ]
    assert omitted == 1


def test_semantic_partial_support_releases_a_marked_qualified_answer() -> None:
    class Assessor:
        def assess(self, **_kwargs: object) -> SemanticSufficiencyProposal:
            return SemanticSufficiencyProposal(
                status=SufficiencyStatus.partial,
                disposition=AnswerDisposition.qualified_answer,
                assessed_requirement_ids=("requirement:source-hop-1",),
                referenced_evidence_ids=("source-leaf:1",),
                referenced_document_ids=("document:1",),
                reasons=("the core value is supported but a qualifier is unresolved",),
            )

    result = DeterministicRequestRunner(
        providers=(_Provider("corpus"),),
        semantic_sufficiency_assessor=Assessor(),
    ).run(_request())

    assert result.terminal_outcome.kind == TerminalOutcomeKind.partial_answer
    assert result.terminal_outcome.answer_text
    assert result.terminal_outcome.user_message
    assert result.provider_diagnostics["sufficiency_decision"]["disposition"] == (
        "qualified_answer"
    )


@pytest.mark.parametrize(
    ("error", "expected_kind", "expected_message"),
    (
        (
            TimeoutError("invented assessment timeout"),
            TerminalOutcomeKind.timeout,
            "timed out",
        ),
        (
            SemanticProviderUnavailableError("invented provider outage"),
            TerminalOutcomeKind.provider_unavailable,
            "unavailable",
        ),
    ),
)
def test_final_semantic_assessment_failure_is_typed_and_preserves_coverage(
    error: Exception,
    expected_kind: TerminalOutcomeKind,
    expected_message: str,
) -> None:
    class FailingAssessor:
        def assess(self, **_kwargs: object) -> SemanticSufficiencyProposal:
            raise error

    result = DeterministicRequestRunner(
        providers=(_Provider("corpus"),),
        semantic_sufficiency_assessor=FailingAssessor(),
    ).run(_request())

    assert result.terminal_outcome.kind == expected_kind
    assert expected_message in (result.terminal_outcome.user_message or "").lower()
    assert result.terminal_outcome.retryable is True
    failure_coverage = result.provider_diagnostics["coverage_at_failure"]
    assert failure_coverage["overall"] == "complete"
    assert failure_coverage["requirements"][0]["state"] == "covered"
    assert result.provider_diagnostics["semantic_sufficiency_error"] == type(error).__name__


def test_unexpected_final_semantic_assessment_failure_remains_internal() -> None:
    class FailingAssessor:
        def assess(self, **_kwargs: object) -> SemanticSufficiencyProposal:
            raise ValueError("invented programming error")

    result = DeterministicRequestRunner(
        providers=(_Provider("corpus"),),
        semantic_sufficiency_assessor=FailingAssessor(),
    ).run(_request())

    assert result.terminal_outcome.kind == TerminalOutcomeKind.internal_error
    assert result.terminal_outcome.retryable is False
    assert result.provider_diagnostics["coverage_at_failure"]["overall"] == "complete"


def test_initial_semantic_closure_failure_is_internal_not_provider_unavailable() -> None:
    class FailingAssessor:
        last_closure_error_codes = ("missing_coverage_mismatch",)

        def assess(self, **_kwargs: object) -> SemanticSufficiencyProposal:
            raise SemanticEvidenceClosureError("missing_coverage_mismatch")

    result = DeterministicRequestRunner(
        providers=(_Provider("corpus"),),
        semantic_sufficiency_assessor=FailingAssessor(),
    ).run(_request(semantic_authoritative=True))

    assert result.terminal_outcome.kind == TerminalOutcomeKind.internal_error
    assert result.terminal_outcome.retryable is False
    assert result.terminal_outcome.user_message == (
        "Semantic evidence assessment could not be closed safely."
    )
    assert result.provider_diagnostics["semantic_sufficiency_error_code"] == (
        "missing_coverage_mismatch"
    )
    assert result.provider_diagnostics["semantic_sufficiency_failure_stage"] == ("initial")


def test_unexpected_initial_semantic_assessment_failure_is_internal() -> None:
    class FailingAssessor:
        def assess(self, **_kwargs: object) -> SemanticSufficiencyProposal:
            raise AttributeError("invented contract mismatch")

    result = DeterministicRequestRunner(
        providers=(_Provider("corpus"),),
        semantic_sufficiency_assessor=FailingAssessor(),
    ).run(_request(semantic_authoritative=True))

    assert result.terminal_outcome.kind == TerminalOutcomeKind.internal_error
    assert result.terminal_outcome.retryable is False
    assert result.terminal_outcome.user_message == (
        "Semantic evidence assessment could not be processed safely."
    )
    assert result.provider_diagnostics["semantic_sufficiency_error"] == "AttributeError"
    assert result.provider_diagnostics["semantic_sufficiency_error_detail"] == (
        "invented contract mismatch"
    )


def test_final_semantic_closure_failure_reuses_valid_initial_qualified_decision() -> None:
    class Assessor:
        def __init__(self) -> None:
            self.calls = 0
            self.last_referenced_evidence_ids: tuple[str, ...] = ()
            self.last_closure_error_codes: tuple[str, ...] = ()

        def assess(self, **_kwargs: object) -> SemanticSufficiencyProposal:
            self.calls += 1
            if self.calls == 1:
                self.last_referenced_evidence_ids = ("source-leaf:1",)
                return SemanticSufficiencyProposal(
                    status=SufficiencyStatus.partial,
                    disposition=AnswerDisposition.qualified_answer,
                    assessed_requirement_ids=("requirement:source-hop-1",),
                    referenced_evidence_ids=("source-leaf:1",),
                    referenced_document_ids=("document:1",),
                    reasons=("the admitted passage supports a bounded answer",),
                )
            self.last_closure_error_codes = (
                "status_disposition_mismatch",
                "missing_requirement_coverage",
                "missing_coverage_mismatch",
            )
            raise SemanticEvidenceClosureError("missing_coverage_mismatch")

    assessor = Assessor()
    result = DeterministicRequestRunner(
        providers=(_Provider("corpus"),),
        semantic_sufficiency_assessor=assessor,
    ).run(_request(semantic_authoritative=True))

    assert assessor.calls == 2
    assert result.terminal_outcome.kind == TerminalOutcomeKind.partial_answer
    assert result.terminal_outcome.answer_text
    assert result.provider_diagnostics["final_semantic_assessment_fallback"] == (
        "initial_valid_assessment"
    )
    assert result.provider_diagnostics["final_semantic_assessment_error_code"] == (
        "missing_coverage_mismatch"
    )
    assert result.provider_diagnostics["final_semantic_closure_error_codes"] == [
        "status_disposition_mismatch",
        "missing_requirement_coverage",
        "missing_coverage_mismatch",
    ]


def test_relation_scope_assessor_is_mutually_exclusive_with_historical_assessor() -> None:
    class HistoricalAssessor:
        def assess(self, **_kwargs: object) -> SemanticSufficiencyProposal:
            raise AssertionError("constructor should reject both assessors")

    with pytest.raises(ValueError, match="mutually exclusive"):
        DeterministicRequestRunner(
            providers=(_Provider("corpus"),),
            semantic_sufficiency_assessor=HistoricalAssessor(),
            relation_scope_proof_assessor=_RelationProofAssessor(
                verdict=RelationScopeVerdict.established
            ),
        )


def test_relation_scope_proof_downgrade_controls_outcome_and_diagnostics() -> None:
    assessor = _RelationProofAssessor(
        verdict=RelationScopeVerdict.not_established,
        expected_source_ids={"source-leaf:1"},
    )

    result = DeterministicRequestRunner(
        providers=(_Provider("corpus"),),
        relation_scope_proof_assessor=assessor,
    ).run(_request())

    assert assessor.call_count == 1
    assert result.terminal_outcome.kind == TerminalOutcomeKind.insufficient_evidence
    decision = result.provider_diagnostics["sufficiency_decision"]
    assert decision["status"] == "insufficient"
    assert decision["disposition"] == "abstain"
    assert decision["answerability_issue"] == "relation_not_established"
    assert decision["reasons"] == ["requested_relation_not_established"]
    proof_diagnostics = result.provider_diagnostics["relation_scope_proof"]
    assert proof_diagnostics["reduction"]["confidence"] == 0.0
    assert proof_diagnostics["reduction"]["applied"] is True
    assert proof_diagnostics["assessor"] == {"fixture": "invented-proof"}


def test_relation_scope_proof_release_propagates_confidence() -> None:
    assessor = _RelationProofAssessor(
        verdict=RelationScopeVerdict.established,
        confidence=0.73,
        expected_source_ids={"source-leaf:1"},
    )

    result = DeterministicRequestRunner(
        providers=(_Provider("corpus"),),
        relation_scope_proof_assessor=assessor,
    ).run(_request())

    assert result.terminal_outcome.kind == TerminalOutcomeKind.completed
    proof_diagnostics = result.provider_diagnostics["relation_scope_proof"]
    assert proof_diagnostics["reduction"]["status"] == "sufficient"
    assert proof_diagnostics["reduction"]["disposition"] == "answer"
    assert proof_diagnostics["reduction"]["answerability_issue"] == "none"
    assert proof_diagnostics["reduction"]["reasons"] == [
        "every_relation_scope_and_material_qualifier_is_established"
    ]
    assert proof_diagnostics["reduction"]["confidence"] == pytest.approx(0.73)


def test_relation_scope_assessor_is_not_called_below_deterministic_floor() -> None:
    assessor = _RelationProofAssessor(verdict=RelationScopeVerdict.established)
    irrelevant_text = "The cafeteria opens at noon."
    irrelevant = _leaf(suffix="irrelevant").model_copy(
        update={"content_digest": text_digest(irrelevant_text)}
    )

    result = DeterministicRequestRunner(
        providers=(_Provider("irrelevant", leaf=irrelevant, answer=""),),
        relation_scope_proof_assessor=assessor,
    ).run(_request(user_query="What is the retention period?"))

    assert result.terminal_outcome.kind == TerminalOutcomeKind.insufficient_evidence
    assert assessor.call_count == 0
    assert "relation_scope_proof" not in result.provider_diagnostics


def test_invalid_relation_scope_proof_fails_closed() -> None:
    class InvalidAssessor(_RelationProofAssessor):
        def assess(
            self,
            *,
            plan: ReasoningPlan,
            requirements: tuple[EvidenceRequirement, ...],
            coverage: CoverageReport,
            source_text_by_evidence_id: Mapping[str, str],
            control: SemanticGroundingControl,
        ) -> RelationScopeProofProposal:
            proposal = super().assess(
                plan=plan,
                requirements=requirements,
                coverage=coverage,
                source_text_by_evidence_id=source_text_by_evidence_id,
                control=control,
            )
            return proposal.model_copy(update={"plan_digest": "sha256:" + "0" * 64})

    assessor = InvalidAssessor(verdict=RelationScopeVerdict.established)
    result = DeterministicRequestRunner(
        providers=(_Provider("corpus"),),
        relation_scope_proof_assessor=assessor,
    ).run(_request())

    assert assessor.call_count == 1
    assert result.terminal_outcome.kind == TerminalOutcomeKind.internal_error
    assert result.provider_diagnostics["relation_scope_proof_error"] == "ValueError"
    assert result.provider_diagnostics["relation_scope_proof_assessor"] == {
        "fixture": "invented-proof"
    }
    assert "relation_scope_proof" not in result.provider_diagnostics


def test_proof_release_excludes_extra_admitted_but_unproved_evidence() -> None:
    class MixedProvider:
        name = "mixed"

        def retrieve(self, query: str, *, generation: GenerationRef) -> RetrievalObservation:
            del query
            source_text = (
                "The source says the blue orchard is maintained. "
                "The same source also contains an unproved scarlet instruction."
            )
            proved = _leaf(generation.generation_id, suffix="proved").model_copy(
                update={"content_digest": text_digest(source_text)}
            )
            return RetrievalObservation(
                provider_name=self.name,
                source_leaves=(proved,),
                answer_text="",
                diagnostics={},
                returned_text_by_evidence_id={proved.evidence_id: source_text},
                source_policy_records=(
                    SourcePolicyRecord(
                        evidence_id=proved.evidence_id,
                        generation_id=proved.generation_id,
                        document_id=proved.document_id,
                        content_digest=proved.content_digest,
                    ),
                ),
            )

    assessor = _RelationProofAssessor(
        verdict=RelationScopeVerdict.established,
        expected_source_ids={"source-leaf:proved"},
    )
    result = DeterministicRequestRunner(
        providers=(MixedProvider(),),
        relation_scope_proof_assessor=assessor,
    ).run(_request(allow_unverified_extraction=True))

    assert result.terminal_outcome.kind == TerminalOutcomeKind.completed
    assert result.admitted_evidence_ids == ["source-leaf:proved"]
    assert result.terminal_outcome.answer_text is not None
    assert "blue orchard" in result.terminal_outcome.answer_text
    assert "scarlet instruction" not in result.terminal_outcome.answer_text
    assert result.verified_claim_graph is not None
    assert {
        evidence_id
        for claim in result.verified_claim_graph.claims
        for evidence_id in claim.source_evidence_ids
    } == {"source-leaf:proved"}


def test_relation_scope_proof_input_resolution_failure_is_typed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_resolution(**_kwargs: object) -> tuple[object, ...]:
        raise ValueError("invented proof-input resolution failure")

    monkeypatch.setattr(
        "super_rag.runtime.executor._claim_evidence_from_admission",
        fail_resolution,
    )

    assessor = _RelationProofAssessor(verdict=RelationScopeVerdict.established)
    result = DeterministicRequestRunner(
        providers=(_Provider("corpus"),),
        relation_scope_proof_assessor=assessor,
    ).run(_request())

    assert assessor.call_count == 0
    assert result.terminal_outcome.kind == TerminalOutcomeKind.internal_error
    assert result.provider_diagnostics["relation_scope_proof_error"] == "ValueError"
    assert result.provider_diagnostics["relation_scope_proof_call"] == {
        "attempted_model_calls": 0,
        "completed_model_calls": 0,
        "charged_duration_ms": 0,
    }


def test_relation_scope_proof_call_is_charged_and_counted() -> None:
    assessor = _RelationProofAssessor(verdict=RelationScopeVerdict.established)
    result = DeterministicRequestRunner(
        providers=(_Provider("corpus"),),
        relation_scope_proof_assessor=assessor,
    ).run(_request())

    diagnostics = result.provider_diagnostics["relation_scope_proof"]
    assert diagnostics["attempted_model_calls"] == 1
    assert diagnostics["completed_model_calls"] == 1
    assert diagnostics["charged_duration_ms"] >= 1
    sufficiency_event = next(
        event for event in result.events if event.to_state == RunnerState.sufficiency_assessed
    )
    assert sufficiency_event.diagnostics["relation_scope_model_calls"] == 1


def test_relation_scope_proof_respects_pre_call_assessment_budget() -> None:
    assessor = _RelationProofAssessor(verdict=RelationScopeVerdict.established)
    result = DeterministicRequestRunner(
        providers=(_Provider("corpus"),),
        relation_scope_proof_assessor=assessor,
    ).run(
        _request(
            budget=RequestBudget(
                stage_limits_ms={RunnerStage.assessment: 2},
            )
        )
    )

    assert assessor.call_count == 0
    assert result.terminal_outcome.kind == TerminalOutcomeKind.timeout
    assert result.provider_diagnostics["relation_scope_proof_error"] == ("BudgetExhaustedError")


def test_relation_scope_proof_maps_in_flight_cancellation() -> None:
    token = CancellationToken()

    class CancellingAssessor(_RelationProofAssessor):
        def assess(self, **kwargs: object) -> RelationScopeProofProposal:
            token.cancel()
            return super().assess(**kwargs)  # type: ignore[arg-type]

    assessor = CancellingAssessor(verdict=RelationScopeVerdict.established)
    result = DeterministicRequestRunner(
        providers=(_Provider("corpus"),),
        relation_scope_proof_assessor=assessor,
    ).run(_request(cancellation=token))

    assert assessor.call_count == 0
    assert result.terminal_outcome.kind == TerminalOutcomeKind.cancelled


def test_relation_scope_proof_maps_model_timeout() -> None:
    class TimingOutAssessor(_RelationProofAssessor):
        def assess(self, **_kwargs: object) -> RelationScopeProofProposal:
            self.call_count += 1
            raise TimeoutError("invented proof timeout")

    assessor = TimingOutAssessor(verdict=RelationScopeVerdict.established)
    result = DeterministicRequestRunner(
        providers=(_Provider("corpus"),),
        relation_scope_proof_assessor=assessor,
    ).run(_request())

    assert assessor.call_count == 1
    assert result.terminal_outcome.kind == TerminalOutcomeKind.timeout
    assert result.provider_diagnostics["relation_scope_proof_error"] == "TimeoutError"


def test_relation_scope_proof_does_not_count_a_prelaunch_failure_as_a_model_call() -> None:
    class PrelaunchFailureAssessor:
        attempt_count = 0
        completed_count = 0

        def assess(self, **_kwargs: object) -> RelationScopeProofProposal:
            raise ValueError("invented proof prelaunch failure")

    result = DeterministicRequestRunner(
        providers=(_Provider("corpus"),),
        relation_scope_proof_assessor=PrelaunchFailureAssessor(),
    ).run(_request())

    assert result.terminal_outcome.kind == TerminalOutcomeKind.internal_error
    assert result.provider_diagnostics["relation_scope_proof_call"] == {
        "attempted_model_calls": 0,
        "completed_model_calls": 0,
        "charged_duration_ms": 1,
    }


def test_disabled_relation_scope_path_preserves_historical_diagnostics() -> None:
    result = DeterministicRequestRunner(providers=(_Provider("corpus"),)).run(_request())

    assert "relation_scope_proof" not in result.provider_diagnostics
    assert result.provider_diagnostics["sufficiency_decision"] == {
        "request_id": "request-1",
        "generation_id": "generation-1",
        "status": "sufficient",
        "disposition": "answer",
        "coverage": {
            "request_id": "request-1",
            "generation_id": "generation-1",
            "requirements": [
                {
                    "requirement_id": "requirement:source-hop-1",
                    "state": "covered",
                    "evidence_ids": ["source-leaf:1"],
                    "document_ids": ["document:1"],
                    "reasons": [],
                }
            ],
            "overall": "complete",
        },
        "missing_requirement_ids": [],
        "weak_requirement_ids": [],
        "contradictory_requirement_ids": [],
        "semantic_assessor_used": False,
        "answerability_issue": "none",
        "reasons": ["all_requirements_meet_deterministic_floors"],
    }


def test_post_generation_review_can_abstain_or_accept_one_bounded_repair() -> None:
    class Reviewer:
        def __init__(self, *, pass_after: int) -> None:
            self.pass_after = pass_after
            self.calls = 0

        def review(self, *, binding, **_kwargs: object) -> SemanticAnswerReview:  # type: ignore[no-untyped-def]
            self.calls += 1
            passed = self.calls >= self.pass_after
            return SemanticAnswerReview(
                binding_id=binding.binding_id,
                passed=passed,
                finding_codes=() if passed else ("requested_relation_not_supported",),
                reviewer_version="fixture-reviewer.v1",
            )

    class Repairer:
        def __init__(self) -> None:
            self.calls = 0

        def repair(self, *, binding, **_kwargs: object):  # type: ignore[no-untyped-def]
            self.calls += 1
            return binding

    rejecting = Reviewer(pass_after=3)
    abstained = DeterministicRequestRunner(
        providers=(_Provider("abstain"),),
        semantic_answer_reviewer=rejecting,
    ).run(_request())
    assert abstained.terminal_outcome.kind == TerminalOutcomeKind.insufficient_evidence
    assert rejecting.calls == 1

    revising = Reviewer(pass_after=2)
    repairer = Repairer()
    revised = DeterministicRequestRunner(
        providers=(_Provider("revise"),),
        semantic_answer_reviewer=revising,
        answer_repairer=repairer,
    ).run(_request())
    assert revised.terminal_outcome.kind == TerminalOutcomeKind.completed
    assert revised.final_answer_artifacts is not None
    assert revised.final_answer_artifacts.repair_attempted is True
    assert revising.calls == 2
    assert repairer.calls == 1


def test_startup_and_request_configuration_use_the_same_resolver() -> None:
    runner = DeterministicRequestRunner(providers=(_Provider("corpus"),))
    configured = {"retrieval.max_rounds": 4}
    startup = runner.configuration_report(route=RunnerRoute.rag, configured=configured)
    result = runner.run(_request(configured_settings=configured))
    assert result.effective_configuration == startup
    assert startup.get("retrieval.max_rounds").state == SettingState.effective
    assert startup.get("safety.generation_identity").effective_value == "strict"


@pytest.mark.parametrize(
    ("route", "expected"),
    [
        (RunnerRoute.unsupported, TerminalOutcomeKind.clarification_required),
        (RunnerRoute.unsafe, TerminalOutcomeKind.security_blocked),
    ],
)
def test_non_rag_routes_never_dispatch_a_provider(
    route: RunnerRoute,
    expected: TerminalOutcomeKind,
) -> None:
    provider = _Provider("corpus")
    result = DeterministicRequestRunner(providers=(provider,)).run(_request(route=route))
    assert provider.calls == 0
    assert result.canonical_run is None
    assert result.terminal_outcome.kind == expected
    assert result.events[-1].to_state in {
        RunnerState.clarification_required,
        RunnerState.security_blocked,
    }


def test_parallel_provider_results_are_merged_in_stable_provider_order() -> None:
    later = _Provider("z-provider", leaf=_leaf(suffix="z"), answer="Answer from z.")
    earlier = _Provider("a-provider", leaf=_leaf(suffix="a"), answer="Answer from a.")
    result = DeterministicRequestRunner(providers=(later, earlier)).run(_request())
    assert [candidate.provider_name for candidate in result.candidates] == [
        "a-provider",
        "z-provider",
    ]
    assert result.terminal_outcome.answer_text == (
        "source text a [Document a, section 1]\n\nsource text z [Document z, section 1]"
    )
    assert result.admitted_evidence_ids == ["source-leaf:a", "source-leaf:z"]


def test_one_failed_provider_does_not_discard_a_verified_success() -> None:
    failed = _Provider("failed", error=RuntimeError("offline"))
    working = _Provider("working")
    result = DeterministicRequestRunner(providers=(failed, working)).run(_request())
    assert result.terminal_outcome.kind == TerminalOutcomeKind.completed
    assert result.provider_diagnostics["failed_providers"] == {"failed": "RuntimeError"}
    assert result.provider_diagnostics["successful_providers"] == ["working"]


def test_retry_limit_is_owned_by_runner() -> None:
    class FlakyProvider(_Provider):
        def retrieve(self, query: str, *, generation: GenerationRef) -> RetrievalObservation:
            self.calls += 1
            if self.calls == 1:
                raise TimeoutError("first attempt")
            return RetrievalObservation(
                provider_name=self.name,
                source_leaves=(_leaf(generation.generation_id),),
                answer_text=self.answer,
                diagnostics={},
                returned_text_by_evidence_id={"source-leaf:1": "source text 1"},
                source_policy_records=(
                    SourcePolicyRecord(
                        evidence_id="source-leaf:1",
                        generation_id=generation.generation_id,
                        document_id="document:1",
                        content_digest=text_digest("source text 1"),
                    ),
                ),
            )

    provider = FlakyProvider("flaky")
    result = DeterministicRequestRunner(providers=(provider,)).run(
        _request(budget=RequestBudget(retry_limit=1))
    )
    assert provider.calls == 2
    assert result.terminal_outcome.kind == TerminalOutcomeKind.completed


def test_bounded_follow_up_recovers_missing_requirement_without_widening_scope() -> None:
    class FollowUpProvider:
        name = "follow-up-provider"

        def retrieve(self, query: str, *, generation: GenerationRef) -> RetrievalObservation:
            if "exception" in query:
                text = "The retention period exception applies after seven years."
                suffix = "relevant"
                answer = "The exception applies after seven years. [Policy]"
            else:
                text = "The cafeteria opens at noon."
                suffix = "irrelevant"
                answer = ""
            leaf = _leaf(generation.generation_id, suffix=suffix).model_copy(
                update={"content_digest": text_digest(text)}
            )
            return RetrievalObservation(
                provider_name=self.name,
                source_leaves=(leaf,),
                answer_text=answer,
                diagnostics={},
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

    class Proposer:
        def propose(self, **_kwargs: object) -> FollowUpProposal:
            return FollowUpProposal(
                proposal_id="follow-up:retention-exception",
                query="retention period exception",
                requirement_ids=("requirement:source-hop-1",),
            )

    proof_assessor = _RelationProofAssessor(
        verdict=RelationScopeVerdict.established,
        expected_source_ids={"source-leaf:relevant"},
    )
    result = DeterministicRequestRunner(
        providers=(FollowUpProvider(),),
        follow_up_proposer=Proposer(),
        relation_scope_proof_assessor=proof_assessor,
    ).run(_request(user_query="What is the retention period?"))
    assert result.terminal_outcome.kind == TerminalOutcomeKind.completed
    assert result.snapshot.retrieval_rounds == 2
    assert [event.to_state for event in result.events].count(RunnerState.retrieval_running) == 2
    assert result.admitted_evidence_ids == ["source-leaf:relevant"]
    assert proof_assessor.call_count == 1


def test_follow_up_stops_at_deterministic_round_limit() -> None:
    class Proposer:
        def propose(self, **_kwargs: object) -> FollowUpProposal:
            return FollowUpProposal(
                proposal_id="follow-up:still-missing",
                query="still missing evidence",
                requirement_ids=("requirement:source-hop-1",),
            )

    irrelevant_text = "The cafeteria opens at noon."
    irrelevant = _leaf(suffix="irrelevant").model_copy(
        update={"content_digest": text_digest(irrelevant_text)}
    )
    provider = _Provider("irrelevant", leaf=irrelevant, answer="")
    result = DeterministicRequestRunner(
        providers=(provider,),
        follow_up_proposer=Proposer(),
    ).run(
        _request(
            user_query="What is the retention period?",
            budget=RequestBudget(max_retrieval_rounds=2),
        )
    )
    assert result.terminal_outcome.kind == TerminalOutcomeKind.insufficient_evidence
    assert result.snapshot.retrieval_rounds == 2
    assert provider.calls == 2


def test_invalid_follow_up_proposal_fails_closed_without_escaping_runner() -> None:
    class InvalidProposer:
        def propose_wave(self, **_kwargs: object) -> tuple[FollowUpProposal, ...]:
            raise ValueError("semantic follow-up widened the named gap")

    irrelevant_text = "The cafeteria opens at noon."
    irrelevant = _leaf(suffix="irrelevant-proposal").model_copy(
        update={"content_digest": text_digest(irrelevant_text)}
    )
    result = DeterministicRequestRunner(
        providers=(_Provider("irrelevant", leaf=irrelevant, answer=""),),
        follow_up_proposer=InvalidProposer(),
    ).run(_request(user_query="What kinds of cellular automata are described?"))

    assert result.terminal_outcome.kind == TerminalOutcomeKind.insufficient_evidence
    assert result.provider_diagnostics["follow_up_proposal_failure"] == "ValueError"
    assert result.provider_diagnostics["corrective_retrieval"] == [
        {
            "round": 1,
            "status": "rejected",
            "reason": "ValueError",
            "requirement_ids": (),
        }
    ]


def test_all_timeout_and_all_failure_have_distinct_terminal_outcomes() -> None:
    timeout = DeterministicRequestRunner(
        providers=(_Provider("timeout", error=TimeoutError("slow")),)
    ).run(_request(budget=RequestBudget(retry_limit=0)))
    unavailable = DeterministicRequestRunner(
        providers=(_Provider("failed", error=RuntimeError("offline")),)
    ).run(_request(budget=RequestBudget(retry_limit=0)))
    assert timeout.terminal_outcome.kind == TerminalOutcomeKind.timeout
    assert unavailable.terminal_outcome.kind == TerminalOutcomeKind.provider_unavailable
    assert unavailable.provider_diagnostics["failed_providers"] == {"failed": "RuntimeError"}


def test_retrieval_deadline_cooperatively_stops_running_provider() -> None:
    token = CancellationToken()
    provider_stopped = threading.Event()

    class CooperativeSlowProvider:
        name = "cooperative-slow"

        def retrieve(self, query: str, *, generation: GenerationRef) -> RetrievalObservation:
            del query, generation
            assert token.event.wait(timeout=1.0)
            provider_stopped.set()
            raise TimeoutError("cancelled after retrieval deadline")

    result = DeterministicRequestRunner(providers=(CooperativeSlowProvider(),)).run(
        _request(
            cancellation=token,
            budget=RequestBudget(total_ms=100, synthesis_reserve_ms=95, retry_limit=0),
        )
    )

    assert result.terminal_outcome.kind == TerminalOutcomeKind.timeout
    assert token.cancelled
    assert provider_stopped.wait(timeout=0.5)


def test_mid_request_generation_substitution_is_security_blocked() -> None:
    provider = _Provider("wrong-generation", leaf=_leaf("generation-2"))
    result = DeterministicRequestRunner(providers=(provider,)).run(_request())
    assert result.terminal_outcome.kind == TerminalOutcomeKind.security_blocked
    assert result.admitted_evidence_ids == []
    assert result.snapshot.generation_id == "generation-1"


def test_duplicate_source_leaf_with_conflicting_content_is_security_blocked() -> None:
    first = _Provider("a", leaf=_leaf(suffix="shared"))
    conflicting = _leaf(suffix="shared").model_copy(
        update={"content_digest": text_digest("different")}
    )
    second = _Provider("b", leaf=conflicting)
    result = DeterministicRequestRunner(providers=(first, second)).run(_request())
    assert result.terminal_outcome.kind == TerminalOutcomeKind.security_blocked


def test_cancellation_triggered_by_provider_stops_before_post_retrieval_stages() -> None:
    token = CancellationToken()

    class CancellingProvider(_Provider):
        def retrieve(self, query: str, *, generation: GenerationRef) -> RetrievalObservation:
            result = super().retrieve(query, generation=generation)
            token.cancel()
            return result

    result = DeterministicRequestRunner(providers=(CancellingProvider("cancel"),)).run(
        _request(cancellation=token)
    )
    assert result.terminal_outcome.kind == TerminalOutcomeKind.cancelled
    assert result.snapshot.state == RunnerState.cancelled
    assert RunnerState.coverage_assessed not in {event.to_state for event in result.events}


def test_budget_exhaustion_preserves_disclosure_reserve_and_returns_timeout() -> None:
    result = DeterministicRequestRunner(providers=(_Provider("corpus"),)).run(
        _request(budget=RequestBudget(total_ms=100, synthesis_reserve_ms=95))
    )
    assert result.terminal_outcome.kind == TerminalOutcomeKind.timeout
    assert result.snapshot.remaining_budget_ms >= 90


def test_stage_fault_fails_closed_as_internal_error() -> None:
    def fail(_context: object) -> RuntimeStageResult:
        raise RuntimeError("broken verifier")

    stages = replace(
        RunnerStages(),
        claim_verifier=CallableStage(stage_name="claim_verification", callback=fail),
    )
    result = DeterministicRequestRunner(
        providers=(_Provider("corpus"),),
        stages=stages,
    ).run(_request())
    assert result.terminal_outcome.kind == TerminalOutcomeKind.internal_error
    assert result.snapshot.state == RunnerState.internal_error


def test_public_compatibility_adapter_preserves_canonical_evidence_and_outcome() -> None:
    direct = DeterministicRequestRunner(providers=(SyntheticRagProvider(),)).run(_request())
    public = run_rag(
        request_id="request-1",
        user_query="What does the source say?",
        generation=_generation(),
        provider=SyntheticRagProvider(),
    )
    assert direct.canonical_run == public.canonical_run
    assert direct.admitted_evidence_ids == public.admitted_evidence_ids


def test_provider_candidate_rejects_unresolved_leaf_or_wrong_generation() -> None:
    candidate = ProviderCandidate(
        candidate_id="candidate:1",
        provider_name="provider",
        generation_id="generation-1",
        lane=RetrievalLane.dense,
        representation_id="representation:1",
        representation_kind=RepresentationKind.contextual_text,
        source_leaf_ids=("source-leaf:missing",),
        returned_text_digest=text_digest("returned text"),
        rank=1,
    )
    with pytest.raises(ValidationError, match="unresolved source leaves"):
        AdaptedProviderResult(
            provider_name="provider",
            generation=_generation(),
            candidates=(candidate,),
            source_leaves=(_leaf(),),
            answer_text="answer",
            returned_text_by_candidate_id={"candidate:1": "returned text"},
            source_policy_records=(
                SourcePolicyRecord(
                    evidence_id="source-leaf:1",
                    generation_id="generation-1",
                    document_id="document:1",
                    content_digest=_leaf().content_digest,
                ),
            ),
        )
    with pytest.raises(ValidationError, match="another generation"):
        AdaptedProviderResult(
            provider_name="provider",
            generation=_generation(),
            candidates=(),
            source_leaves=(_leaf("generation-2"),),
            answer_text="answer",
            returned_text_by_candidate_id={},
            source_policy_records=(
                SourcePolicyRecord(
                    evidence_id="source-leaf:1",
                    generation_id="generation-2",
                    document_id="document:1",
                    content_digest=_leaf("generation-2").content_digest,
                ),
            ),
        )


def test_missing_reference_provider_preserves_specific_failure_diagnostic() -> None:
    policy = ReferenceTraversalPolicy(
        policy_id="fixture-reference-failure-policy.v1",
        mode=ReferenceTraversalMode.outgoing_only,
        maximum_waves=1,
        maximum_mentions=4,
        maximum_targets=4,
        maximum_targets_per_mention=1,
        maximum_context_characters=4_000,
        maximum_scoped_target_hits=2,
        detect_cycles=True,
        require_same_document=True,
    )

    class Assessor:
        def __init__(self) -> None:
            self.last_reference_context_requests = (
                SemanticReferenceContextProposal(
                    requirement_id="requirement:source-hop-1",
                    evidence_alias="E1",
                    quoted_mention="source text",
                    target_description="Appendix A",
                    expected_target_kind="appendix",
                    material=True,
                    reason="The target is material to the requirement.",
                ),
            )
            self.last_reference_evidence_id_by_alias = {"E1": "source-leaf:1"}

        def assess(self, **_kwargs: object) -> SemanticSufficiencyProposal:
            return SemanticSufficiencyProposal(
                status=SufficiencyStatus.partial,
                disposition=AnswerDisposition.qualified_answer,
                assessed_requirement_ids=("requirement:source-hop-1",),
                referenced_evidence_ids=("source-leaf:1",),
                referenced_document_ids=("document:1",),
                reasons=("The admitted source supports a bounded partial answer.",),
                requirement_findings=(
                    SemanticRequirementCoverageFinding(
                        requirement_id="requirement:source-hop-1",
                        state=SemanticRequirementCoverageState.qualified,
                        evidence_ids=("source-leaf:1",),
                        gap_description="The referenced appendix remains unresolved.",
                    ),
                ),
            )

    progress: list[QuestionProgressUpdate] = []
    result = DeterministicRequestRunner(
        providers=(_Provider("corpus"),),
        semantic_sufficiency_assessor=Assessor(),
        reference_traversal_policy=policy,
        progress=progress.append,
    ).run(_request(semantic_authoritative=True))

    assert result.terminal_outcome.kind == TerminalOutcomeKind.partial_answer
    assert result.admitted_evidence_ids == ["source-leaf:1"]
    assert result.provider_diagnostics["structural_context_recovery_status"] == (
        "failed_without_widening_scope"
    )
    assert result.provider_diagnostics["reference_context_limitations"] == [
        "One cross-reference in the document could not be checked. This answer is based "
        "on the source passages listed above, but may omit relevant context from that "
        "referenced section."
    ]
    assert [
        item.status
        for item in progress
        if item.stage == QuestionProgressStage.following_document_references
    ] == [QuestionProgressStatus.started, QuestionProgressStatus.failed]

    diagnostic = result.provider_diagnostics["reference_recovery_diagnostic"]
    assert diagnostic["status"] == "failed"
    assert diagnostic["stage"] == "provider_selection"
    assert diagnostic["reason_code"] == "provider_unavailable"
    assert diagnostic["exception_type"] == "ProviderExecutionError"
    assert diagnostic["request_count"] == 1
    assert diagnostic["provider_selected"] is False
    assert diagnostic["processed_request_count"] == 0
    assert diagnostic["observed_target_count"] == 0


def _reference_policy() -> ReferenceTraversalPolicy:
    """Reuse the bounded policy from the existing reference-wave tests."""

    return ReferenceTraversalPolicy(
        policy_id="fixture-reference-failure-policy.v1",
        mode=ReferenceTraversalMode.outgoing_only,
        maximum_waves=1,
        maximum_mentions=4,
        maximum_targets=4,
        maximum_targets_per_mention=1,
        maximum_context_characters=4_000,
        maximum_scoped_target_hits=2,
        detect_cycles=True,
        require_same_document=True,
    )


def _partial_assessor(
    aliases: Sequence[str] = ("E1",),
    *,
    evidence_id_by_alias: dict[str, str] | None = None,
):
    """Return the same partial semantic assessor shape as the existing test."""

    evidence_id_by_alias = evidence_id_by_alias or {alias: "source-leaf:1" for alias in aliases}

    class Assessor:
        def __init__(self) -> None:
            self.last_reference_context_requests = tuple(
                SemanticReferenceContextProposal(
                    requirement_id="requirement:source-hop-1",
                    evidence_alias=alias,
                    quoted_mention="source text",
                    target_description=f"Appendix {alias}",
                    expected_target_kind="appendix",
                    material=True,
                    reason="The target is material to the requirement.",
                )
                for alias in aliases
            )
            self.last_reference_evidence_id_by_alias = dict(evidence_id_by_alias)

        def assess(self, **_kwargs: object) -> SemanticSufficiencyProposal:
            return SemanticSufficiencyProposal(
                status=SufficiencyStatus.partial,
                disposition=AnswerDisposition.qualified_answer,
                assessed_requirement_ids=("requirement:source-hop-1",),
                referenced_evidence_ids=("source-leaf:1",),
                referenced_document_ids=("document:1",),
                reasons=("The admitted source supports a bounded partial answer.",),
                requirement_findings=(
                    SemanticRequirementCoverageFinding(
                        requirement_id="requirement:source-hop-1",
                        state=SemanticRequirementCoverageState.qualified,
                        evidence_ids=("source-leaf:1",),
                        gap_description="The referenced appendix remains unresolved.",
                    ),
                ),
            )

    return Assessor()


def _resolution_request(
    *,
    proposal: SemanticReferenceProposal,
) -> ReferenceResolutionRequest:
    candidate = ReferenceTargetCandidate(
        candidate_alias="target-1",
        mention_id=proposal.mention_id,
        anchor_id="reference-anchor:target-1",
        document_id="document:1",
        target_kind=proposal.expected_target_kind or ReferenceTargetKind.appendix,
        label="Appendix A",
        method=ReferenceCandidateMethod.lexical,
        native_rank=1,
        native_score=1.0,
        direction=proposal.expected_direction,
        source_order_start=1,
    )
    return ReferenceResolutionRequest(
        request_id=f"request-1:resolution:{proposal.mention_id}",
        proposal=proposal,
        candidates=(candidate,),
        candidate_set_digest=canonical_digest([candidate.model_dump(mode="json")]),
    )


def _target_observation(*, provider_name: str, generation_id: str, suffix: str, document_id: str = "document:1"):
    source_text = f"source text {suffix}"
    leaf = _leaf(generation_id, suffix=suffix).model_copy(update={"document_id": document_id})
    return RetrievalObservation(
        provider_name=provider_name,
        source_leaves=(leaf,),
        answer_text=source_text,
        diagnostics={"retrieval_kind": "fixture_reference_context"},
        returned_text_by_evidence_id={leaf.evidence_id: source_text},
        source_policy_records=(
            SourcePolicyRecord(
                evidence_id=leaf.evidence_id,
                generation_id=leaf.generation_id,
                document_id=leaf.document_id,
                content_digest=leaf.content_digest,
            ),
        ),
    )


def _valid_reference_record(
    *,
    policy: ReferenceTraversalPolicy,
    mention_id: str,
    generation_id: str,
    suffix: str,
    context_characters: int = 17,
) -> ReferenceFollowResult:
    step = ReferenceTraversalStep(
        step_id=f"reference-step:{suffix}",
        mention_id=mention_id,
        source_anchor_id=f"reference-anchor:origin:{suffix}",
        target_anchor_id=f"reference-anchor:target:{suffix}",
        edge_id=f"reference-edge:{suffix}",
        direction=ReferenceDirection.forward,
        wave=1,
        disposition="selected",
        source_order_from=0,
        source_order_to=1,
    )
    traversal = ReferenceTraversalRecord(
        record_id=f"reference-traversal:{suffix}",
        request_id="request-1",
        generation_id=generation_id,
        policy=policy,
        policy_digest=policy.digest,
        steps=(step,),
        context_character_count=context_characters,
    )
    return ReferenceFollowResult(
        traversal=traversal,
        selected_passages=(),
        attachments=(),
        limitations=(),
    )


def _run_reference_case(provider, assessor, policy, *, progress):
    return DeterministicRequestRunner(
        providers=(provider,),
        semantic_sufficiency_assessor=assessor,
        reference_traversal_policy=policy,
        progress=progress.append,
    ).run(_request(semantic_authoritative=True))


@pytest.mark.parametrize("attach_target", [False, True])
def test_recovery_events_preserve_requests_sharing_empty_traversal(attach_target):
    policy = _reference_policy()
    plan = _figure_dispatch_requirement_plan()
    requirements = [
        plan.requirements[0].model_copy(update={"requirement_id": f"requirement:{i}", "slot": i})
        for i in range(1, 4)
    ]
    request = _request(
        semantic_authoritative=True,
        question_requirement_plan=plan.model_copy(update={"requirements": requirements}),
    )
    requirement_ids = tuple(requirement.requirement_id for requirement in requirements)
    partial = _partial_assessor(("E1", "E2", "E3"))

    class Assessor:
        last_reference_evidence_id_by_alias = partial.last_reference_evidence_id_by_alias
        last_reference_context_requests = tuple(
            proposal.model_copy(update={"requirement_id": rid})
            for proposal, rid in zip(partial.last_reference_context_requests, requirement_ids, strict=True)
        )

        def assess(self, **kwargs):
            base = partial.assess(**kwargs)
            return base.model_copy(update={
                "assessed_requirement_ids": requirement_ids,
                "requirement_findings": tuple(
                    base.requirement_findings[0].model_copy(update={"requirement_id": rid})
                    for rid in requirement_ids
                ),
            })

    class Provider(_Provider):
        def recover_reference_context(self, *, request_id, proposal, mention, allowed_access_scope, **kwargs):
            if attach_target and proposal.requirement_id == requirement_ids[1]:
                observation = _target_observation(
                    provider_name=self.name, generation_id=mention.generation_id, suffix="2",
                )
                return observation, _valid_reference_record(
                    policy=policy, mention_id=mention.mention_id, generation_id=mention.generation_id, suffix="2",
                )
            follower = InMemoryReferenceFollower(
                anchors=(), native_observations=(), target_passages=(),
                semantic_provider=RecordedReferenceSemanticProvider(proposals_by_mention={mention.mention_id: proposal}),
                passage_selector=RecordedTargetPassageSelector(evidence_ids_by_anchor={}),
            )
            record = follower.follow(
                request_id=request_id, requirement_id=proposal.requirement_id,
                origin_evidence_id=proposal.evidence_id, origin_anchor_id="reference-anchor:origin",
                source_text="source text 1", mentions=(mention,), allowed_access_scope=allowed_access_scope,
                policy=policy,
            )
            return RetrievalObservation(provider_name=self.name, source_leaves=(), answer_text="", diagnostics={}), record

    result = DeterministicRequestRunner(
        providers=(Provider("corpus"),), semantic_sufficiency_assessor=Assessor(), reference_traversal_policy=policy,
    ).run(request)
    records = result.provider_diagnostics["reference_context_recovery"]
    ids = [record["traversal"]["record_id"] for record in records]
    assert len(ids) == 3 and ids[0] == ids[2]
    assert len({limitation["mention_id"] for record in records for limitation in record["limitations"]}) == (
        2 if attach_target else 3
    )
    events = {event.to_state: event for event in result.events}
    if attach_target:
        requested = events[RunnerState.structural_context_requested]
        assert requested.input_ids == requirement_ids
        assert len(requested.output_ids) == 3
        recovered = events[RunnerState.structural_context_recovered]
        assert recovered.input_ids == requested.output_ids
        assert recovered.output_ids == (ids[0], ids[1])
        assert recovered.diagnostics["reference_limitation_count"] == 2
        assert recovered.diagnostics["selected_count"] == 1
        assert "source-leaf:2" in result.admitted_evidence_ids
    else:
        assert result.provider_diagnostics["structural_context_recovery_status"] == "completed_without_attachment"
        assert RunnerState.structural_context_recovered not in events
        assert result.admitted_evidence_ids == ["source-leaf:1"]
    assert replay_events(request_id=request.request_id, total_budget_ms=30_000, events=result.events) == result.snapshot


def _assert_reference_failure_progress(progress) -> None:
    assert [
        item.status
        for item in progress
        if item.stage == QuestionProgressStage.following_document_references
    ] == [QuestionProgressStatus.started, QuestionProgressStatus.failed]


def test_missing_reference_resolver_has_distinct_diagnostic() -> None:
    policy = _reference_policy()

    class PreparingProvider(_Provider):
        def __init__(self) -> None:
            super().__init__("corpus")
            self.reference_calls = 0

        def prepare_reference_resolution(self, *, proposal, **_kwargs):
            return _resolution_request(proposal=proposal)

        def recover_reference_context(self, **_kwargs):
            self.reference_calls += 1
            raise AssertionError("missing-resolver path must fail before provider recovery")

    provider = PreparingProvider()
    progress = []
    result = _run_reference_case(
        provider,
        _partial_assessor(),
        policy,
        progress=progress,
    )

    assert result.admitted_evidence_ids == ["source-leaf:1"]
    diagnostic = result.provider_diagnostics["reference_recovery_diagnostic"]
    assert diagnostic == {
        "status": "failed",
        "stage": "semantic_resolution",
        "reason_code": "resolver_unavailable",
        "exception_type": "ProviderExecutionError",
        "request_count": 1,
        "provider_selected": True,
        "prepared_count": 1,
        "processed_request_count": 0,
        "observed_target_count": 0,
        "observed_context_characters": 0,
    }
    assert provider.reference_calls == 0
    _assert_reference_failure_progress(progress)


def test_invalid_reference_traversal_record_has_distinct_diagnostic() -> None:
    policy = _reference_policy()

    class InvalidRecordProvider(_Provider):
        def recover_reference_context(self, **kwargs):
            mention = kwargs["mention"]
            return (
                _target_observation(
                    provider_name=self.name,
                    generation_id=mention.generation_id,
                    suffix="invalid-record",
                ),
                object(),
            )

    progress = []
    result = _run_reference_case(
        InvalidRecordProvider("corpus"),
        _partial_assessor(),
        policy,
        progress=progress,
    )

    diagnostic = result.provider_diagnostics["reference_recovery_diagnostic"]
    assert diagnostic["stage"] == "record_validation"
    assert diagnostic["reason_code"] == "invalid_traversal_record"
    assert diagnostic["exception_type"] == "ProviderExecutionError"
    assert diagnostic["request_count"] == 1
    assert diagnostic["provider_selected"] is True
    assert diagnostic["prepared_count"] == 0
    assert diagnostic["processed_request_count"] == 0
    assert diagnostic["observed_target_count"] == 0
    assert diagnostic["observed_context_characters"] == 0
    _assert_reference_failure_progress(progress)


def test_invalid_reference_observation_is_reported_at_adaptation_boundary() -> None:
    policy = _reference_policy()

    class InvalidObservationProvider(_Provider):
        def recover_reference_context(self, **kwargs):
            mention = kwargs["mention"]
            observation = _target_observation(
                provider_name=self.name,
                generation_id=mention.generation_id,
                suffix="invalid-observation",
            )
            invalid = RetrievalObservation(
                provider_name=observation.provider_name,
                source_leaves=observation.source_leaves,
                answer_text=observation.answer_text,
                diagnostics=observation.diagnostics,
                returned_text_by_evidence_id=observation.returned_text_by_evidence_id,
                source_policy_records=observation.source_policy_records,
                candidate_source_leaf_ids=("leaf:does-not-exist",),
            )
            return (
                invalid,
                _valid_reference_record(
                    policy=policy,
                    mention_id=mention.mention_id,
                    generation_id=mention.generation_id,
                    suffix="invalid-observation",
                ),
            )

    progress = []
    result = _run_reference_case(
        InvalidObservationProvider("corpus"),
        _partial_assessor(),
        policy,
        progress=progress,
    )

    diagnostic = result.provider_diagnostics["reference_recovery_diagnostic"]
    assert diagnostic["stage"] == "observation_adaptation"
    assert diagnostic["reason_code"] == "observation_adaptation_failed"
    assert diagnostic["exception_type"] == "ProviderExecutionError"
    assert diagnostic["processed_request_count"] == 0
    assert diagnostic["observed_target_count"] == 1
    assert diagnostic["observed_context_characters"] == 17
    _assert_reference_failure_progress(progress)


def test_late_reference_failure_reports_only_completed_work_and_never_completes_progress() -> None:
    policy = _reference_policy()

    class LateInvalidRecordProvider(_Provider):
        def __init__(self) -> None:
            super().__init__("corpus")
            self.reference_calls = 0

        def recover_reference_context(self, **kwargs):
            self.reference_calls += 1
            mention = kwargs["mention"]
            observation = _target_observation(
                provider_name=self.name,
                generation_id=mention.generation_id,
                suffix=f"late-{self.reference_calls}",
            )
            if self.reference_calls == 2:
                return observation, object()
            return observation, _valid_reference_record(
                policy=policy,
                mention_id=mention.mention_id,
                generation_id=mention.generation_id,
                suffix="late-1",
            )

    progress = []
    result = _run_reference_case(
        LateInvalidRecordProvider(),
        _partial_assessor(("E1", "E2")),
        policy,
        progress=progress,
    )

    diagnostic = result.provider_diagnostics["reference_recovery_diagnostic"]
    assert diagnostic["status"] == "failed"
    assert diagnostic["stage"] == "record_validation"
    assert diagnostic["reason_code"] == "invalid_traversal_record"
    assert diagnostic["request_count"] == 2
    assert diagnostic["provider_selected"] is True
    assert diagnostic["processed_request_count"] == 1
    assert diagnostic["observed_target_count"] == 1
    assert diagnostic["observed_context_characters"] == 17
    _assert_reference_failure_progress(progress)
    assert not any(
        item.status == QuestionProgressStatus.completed
        for item in progress
        if item.stage == QuestionProgressStage.following_document_references
    )
    # The first record is diagnostic work only; the failed wave admits no partial
    # reference result into the ordinary evidence set.
    assert result.admitted_evidence_ids == ["source-leaf:1"]


@pytest.mark.parametrize(
    ("boundary", "stage", "reason", "processed", "targets", "characters"),
    [
        ("targets", "target_budget", "target_limit_exceeded", 1, 2, 34),
        ("context", "context_budget", "context_limit_exceeded", 1, 2, 34),
        ("combined", "combined_context_budget", "combined_context_limit_exceeded", 1, 1, 1),
    ],
)
def test_reference_budget_failure_preserves_work_without_admitting_it(
    boundary,
    stage,
    reason,
    processed,
    targets,
    characters,
) -> None:
    policy = _reference_policy().model_copy(
        update={
            "maximum_targets": 1 if boundary == "targets" else 4,
            "maximum_context_characters": 20
            if boundary == "context"
            else (1 if boundary == "combined" else 4_000),
        }
    )

    class Provider(_Provider):
        def __init__(self):
            super().__init__("corpus")
            self.calls = 0

        def recover_reference_context(self, **kwargs):
            self.calls += 1
            mention = kwargs["mention"]
            suffix = f"budget-{self.calls}"
            return _target_observation(
                provider_name=self.name,
                generation_id=mention.generation_id,
                suffix=suffix,
            ), _valid_reference_record(
                policy=policy,
                mention_id=mention.mention_id,
                generation_id=mention.generation_id,
                suffix=suffix,
                context_characters=1 if boundary == "combined" else 17,
            )

    progress = []
    result = _run_reference_case(
        Provider(),
        _partial_assessor(("E1",) if boundary == "combined" else ("E1", "E2")),
        policy,
        progress=progress,
    )
    diagnostic = result.provider_diagnostics["reference_recovery_diagnostic"]
    assert diagnostic["status"] == "failed"
    assert diagnostic["stage"] == stage
    assert diagnostic["reason_code"] == reason
    assert diagnostic["processed_request_count"] == processed
    assert diagnostic["observed_target_count"] == targets
    assert diagnostic["observed_context_characters"] == characters
    assert result.admitted_evidence_ids == ["source-leaf:1"]
    _assert_reference_failure_progress(progress)


@pytest.mark.parametrize("cancelled", [False, True])
def test_reference_timeout_retains_safe_reason_and_progress(cancelled) -> None:
    request = _request(semantic_authoritative=True)

    class Provider(_Provider):
        def recover_reference_context(self, **kwargs):
            if cancelled:
                request.cancellation.cancel()
            raise TimeoutError("private source material must not enter diagnostics")

    progress = []
    result = DeterministicRequestRunner(
        providers=(Provider("corpus"),),
        semantic_sufficiency_assessor=_partial_assessor(),
        reference_traversal_policy=_reference_policy(),
        progress=progress.append,
    ).run(request)
    diagnostic = result.provider_diagnostics["reference_recovery_diagnostic"]
    assert diagnostic["reason_code"] == ("cancelled" if cancelled else "timeout")
    assert diagnostic["stage"] == "reference_recovery"
    assert diagnostic["exception_type"] == "TimeoutError"
    assert diagnostic["processed_request_count"] == 0
    assert "private source" not in str(diagnostic)
    assert result.admitted_evidence_ids == ["source-leaf:1"]
    assert [
        item.status
        for item in progress
        if item.stage == QuestionProgressStage.following_document_references
    ] == [
        QuestionProgressStatus.started,
        QuestionProgressStatus.cancelled if cancelled else QuestionProgressStatus.failed,
    ]


@pytest.mark.parametrize(
    ("failure", "stage", "reason", "exception", "prepared"),
    [
        ("multiple", "provider_selection", "multiple_providers", "ProviderExecutionError", 0),
        ("prepare", "reference_preparation", "preparation_failed", "RuntimeError", 0),
        ("resolve", "semantic_resolution", "resolution_failed", "RuntimeError", 1),
        (
            "mismatch",
            "semantic_resolution",
            "resolver_decisions_mismatch",
            "ProviderExecutionError",
            1,
        ),
        ("cancel", "semantic_resolution", "cancelled", "SemanticCancellationError", 1),
    ],
)
def test_reference_preparation_and_resolution_failures_remain_distinct(
    failure,
    stage,
    reason,
    exception,
    prepared,
) -> None:
    class Provider(_Provider):
        def prepare_reference_resolution(self, *, proposal, **kwargs):
            if failure == "prepare":
                raise RuntimeError("private preparation detail")
            return _resolution_request(proposal=proposal)

        def recover_reference_context(self, **kwargs):
            raise AssertionError("invalid preparation must not reach provider recovery")

    class Resolver:
        def resolve_batch(self, **kwargs):
            if failure == "resolve":
                raise RuntimeError("private resolution detail")
            if failure == "cancel":
                raise SemanticCancellationError("private cancellation detail")
            return {}

    progress = []
    providers = (Provider("corpus"),)
    if failure == "multiple":
        providers += (Provider("second-owner"),)
    result = DeterministicRequestRunner(
        providers=providers,
        semantic_sufficiency_assessor=_partial_assessor(),
        semantic_reference_resolver=Resolver(),
        reference_traversal_policy=_reference_policy(),
        progress=progress.append,
    ).run(_request(semantic_authoritative=True))
    diagnostic = result.provider_diagnostics["reference_recovery_diagnostic"]
    assert diagnostic["status"] == "failed"
    assert diagnostic["stage"] == stage
    assert diagnostic["reason_code"] == reason
    assert diagnostic["exception_type"] == exception
    assert diagnostic["prepared_count"] == prepared
    assert diagnostic["processed_request_count"] == 0
    assert diagnostic["provider_selected"] is (failure != "multiple")
    assert "private" not in str(diagnostic)
    assert result.admitted_evidence_ids == ["source-leaf:1"]
    _assert_reference_failure_progress(progress)


@pytest.mark.parametrize("anchor_round", [1, 2, 3])
@pytest.mark.parametrize("has_neighbour", [False, True])
def test_corrective_assessment_can_spend_unused_structural_wave(anchor_round, has_neighbour):
    from super_rag.retrieval.structural_context import StructuralContextRecoveryRecord

    requirement = "requirement:source-hop-1"
    anchor = f"source-leaf:{anchor_round}"
    lookups = []
    assessments = []

    class Source(_Provider):
        def retrieve(self, query, *, generation):
            self.leaf = _leaf(suffix=str(self.calls + 1)).model_copy(update={"document_id": "document:1"})
            observation = super().retrieve(query, generation=generation)
            return _with_competing_initial_groups(observation) if self.calls == 1 else observation

        def recover_reference_context(self, **kwargs):
            raise ValueError("The cited appendix is absent from the source edition.")

        def recover_structural_context(self, request, *, policy, **kwargs):
            lookups.append(request.anchor_evidence_ids)
            assert request.anchor_evidence_ids == (anchor,)
            assert anchor in {item.evidence_id for item in kwargs["admitted_source_leaves"]}
            target = _leaf(suffix="target").model_copy(update={"document_id": "document:1"})
            observation = _Provider(self.name, leaf=target).retrieve("", generation=_generation())
            if not has_neighbour:
                observation = RetrievalObservation(provider_name=self.name, source_leaves=(), answer_text="", diagnostics={})
            return observation, StructuralContextRecoveryRecord(
                record_id="record:late", request_id=request.request_id, requirement_id=requirement,
                generation_id=request.generation_id, policy_id=policy.policy_id, policy_digest=policy.digest,
                wave_number=1, anchor_evidence_ids=(anchor,), anchor_representation_ids=("rep:anchor",),
                decisions=(), candidate_representation_ids=("rep:target",) if has_neighbour else (),
                considered_count=int(has_neighbour), selected_count=int(has_neighbour),
                duplicate_count=0, omitted_by_limit_count=0,
            )

    class Proposer:
        def propose(self, *, round_number, **kwargs):
            return FollowUpProposal(proposal_id=f"proposal:{round_number}", query=f"lookup source {round_number}",
                                    requirement_ids=(requirement,))

    class Assessor:
        limits = SimpleNamespace(maximum_evidence_items=2)
        def assess(self, *, source_text_by_evidence_id, **kwargs):
            ids = tuple(source_text_by_evidence_id)
            assessments.append(ids)
            self.last_reference_context_requests = (
                (SemanticReferenceContextProposal(
                    requirement_id=requirement, evidence_alias="E1", quoted_mention="source text",
                    target_description="Appendix A", expected_target_kind="appendix", material=True,
                    reason="The appendix might supply the missing premise.",
                ),) if len(assessments) == 1 and anchor_round > 1 else ()
            )
            self.last_reference_evidence_id_by_alias = {"E1": ids[0]}
            found = "source-leaf:target" in ids
            chosen = "source-leaf:target" if found else anchor if anchor in ids else ids[0]
            return SemanticSufficiencyProposal(
                status="sufficient" if found else "insufficient", disposition="answer" if found else "abstain",
                assessed_requirement_ids=(requirement,), referenced_evidence_ids=(chosen,),
                referenced_document_ids=("document:1",), reasons=("Check the source continuation.",),
                requirement_findings=(SemanticRequirementCoverageFinding(
                    requirement_id=requirement, state="covered" if found else "missing_recoverable",
                    evidence_ids=(chosen,), gap_description="" if found else "Missing continuation.",
                    adjacent_context_needed=not found and anchor in ids,
                ),),
            )

    result = DeterministicRequestRunner(
        providers=(Source("saved-project-search"),), follow_up_proposer=Proposer(),
        semantic_sufficiency_assessor=Assessor(), structural_recovery_policy=StructuralContextRecoveryPolicy(),
        reference_traversal_policy=ReferenceTraversalPolicy(
            policy_id="fixture:early-reference", mode="outgoing_only", maximum_waves=1,
            maximum_mentions=1, maximum_targets=1, maximum_targets_per_mention=1,
            maximum_context_characters=4000, maximum_scoped_target_hits=1,
            detect_cycles=True, require_same_document=True,
        ),
    ).run(_request(semantic_authoritative=True, budget=RequestBudget(max_retrieval_rounds=3)))
    expected_rounds = [1, anchor_round] if anchor_round > 1 else [1]
    assert [item["retrieval_round"] for item in result.provider_diagnostics["context_recovery_schedule"]] == expected_rounds
    if has_neighbour:
        packets = result.provider_diagnostics["assessment_evidence_packets"]
        for packet in (p for p in packets if p["stage"] in {"structural", "final"}):
            assert set(packet["evidence_ids"]) == {anchor, "source-leaf:target"}
    assert lookups == [(anchor,)], result.provider_diagnostics
    assert any("source-leaf:target" in ids for ids in assessments) == has_neighbour
    assert result.snapshot.retrieval_rounds == (anchor_round if has_neighbour else 3)


def test_reference_recovery_rejects_target_from_a_different_document():
    policy = _reference_policy()

    class ForeignReference(_Provider):
        def recover_reference_context(self, *, mention, **kwargs):
            return _target_observation(
                provider_name=self.name, generation_id=mention.generation_id,
                suffix="foreign", document_id="document:similarly-named",
            ), _valid_reference_record(
                policy=policy, mention_id=mention.mention_id, generation_id=mention.generation_id,
                suffix="foreign",
            )

    result = _run_reference_case(ForeignReference("corpus"), _partial_assessor(), policy, progress=[])
    assert result.provider_diagnostics["reference_recovery_diagnostic"]["status"] == "failed"
    assert result.admitted_evidence_ids == ["source-leaf:1"]


def test_named_document_scope_stays_with_its_own_corrective_requirement():
    primary = EvidenceRequirement(requirement_id="primary", hop_id="rule",
                                  allowed_document_ids=frozenset({"document:primary-rule"}))
    definition = EvidenceRequirement(requirement_id="definition", hop_id="definition")
    proposal = FollowUpProposal(proposal_id="p", query="clarify the provision", requirement_ids=("primary",))
    requirements = (primary, definition)
    assert executor_module._bind_requirement_documents(proposal, requirements).document_ids == ("document:primary-rule",)
    for requirement_ids in (("definition",), ("definition", "primary")):
        other = proposal.model_copy(update={"requirement_ids": requirement_ids})
        assert not executor_module._bind_requirement_documents(other, requirements).document_ids


@pytest.mark.parametrize("limits,expected", [
    ({}, ["Section 4", "Table 2.1"]),
    ({"maximum_waves": 1}, ["Section 4"]),
    ({"maximum_mentions": 1}, ["Section 4"]),
    ({"maximum_targets": 1}, ["Section 4"]),
    ({"maximum_context_characters": 30}, ["Section 4", "Table 2.1"]),
])
def test_reassessment_can_follow_new_target_without_repeating_old_target(limits, expected):
    policy = _reference_policy().model_copy(update={"maximum_waves": 2, **limits})
    seen = []
    origin = "source-leaf:Section 4"
    intermediate = "source-leaf:Table 2.1"
    final = "source-leaf:result"

    class Provider(_Provider):
        def recover_reference_context(self, *, mention, **kwargs):
            seen.append(mention.mention_text)
            suffix = "Table 2.1" if len(seen) == 1 else "result"
            return _target_observation(provider_name=self.name, generation_id=mention.generation_id,
                                       suffix=suffix), _valid_reference_record(
                policy=policy, mention_id=mention.mention_id, generation_id=mention.generation_id, suffix=suffix,
            )

    partial = _partial_assessor()

    class Assessor:
        def assess(self, *, source_text_by_evidence_id, **kwargs):
            template, = partial.last_reference_context_requests
            self.last_reference_evidence_id_by_alias = {"E1": origin, "E2": intermediate}
            self.last_reference_context_requests = tuple(
                template.model_copy(update={"evidence_alias": alias, "quoted_mention": mention,
                                            "target_description": description})
                for alias, identity, mention, description in (
                    ("E1", origin, "Section 4", "Earlier heading" if intermediate in source_text_by_evidence_id else "Heading"),
                    ("E2", intermediate, "Table 2.1", "The baseline row"),
                ) if identity in source_text_by_evidence_id
            )
            base = partial.assess()
            finding = base.requirement_findings[0].model_copy(update={"evidence_ids": (origin,)})
            return base.model_copy(update={"referenced_evidence_ids": (origin,), "requirement_findings": (finding,)})

    provider = Provider("corpus", leaf=_leaf(suffix="Section 4").model_copy(update={"document_id": "document:1"}))
    result = _run_reference_case(provider, Assessor(), policy, progress=[])
    assert seen == expected
    admitted_final = len(expected) == 2 and "maximum_context_characters" not in limits
    assert (final in result.admitted_evidence_ids) == admitted_final
    assert intermediate in result.admitted_evidence_ids
    if "maximum_context_characters" in limits:
        assert result.provider_diagnostics["reference_recovery_diagnostic"]["stage"] == "context_budget"
    assert len(result.provider_diagnostics["reference_context_recovery"]) == 1 + admitted_final
    assert replay_events(request_id="request-1", total_budget_ms=30_000, events=result.events) == result.snapshot


@pytest.mark.parametrize("recoverable", [True, False])
def test_post_context_obligation_preserves_focused_search_or_source_limitation(recoverable):
    from super_rag.retrieval.contracts import RetrievalObligation
    from super_rag.retrieval.sufficiency import SemanticObligationCoverageFinding

    requirement_plan = _figure_dispatch_requirement_plan()
    requirement = requirement_plan.requirements[0].requirement_id
    obligation = RetrievalObligation(obligation_id="obligation:wait", proposal_alias="O1",
        parent_requirement_ids=[requirement], evidence_need="The hold duration", completion_criterion="Find the duration",
        query_expansions=["hold duration"], materiality="material", explicit_question_subject=False, slot=1)
    plan = requirement_plan.model_copy(update={"retrieval_obligations": [obligation]})
    policy = _reference_policy()
    partial = _partial_assessor()
    first_proposal, = partial.last_reference_context_requests
    search_instructions = []

    class Assessor:
        def assess(self, *, source_text_by_evidence_id, **kwargs):
            recovered = "source-leaf:hold" in source_text_by_evidence_id
            self.last_reference_evidence_id_by_alias = {"E1": "source-leaf:1"}
            self.last_reference_context_requests = () if recovered else (
                first_proposal.model_copy(update={"requirement_id": requirement}),)
            evidence = ("source-leaf:hold",) if recovered else ("source-leaf:1",)
            base = partial.assess()
            parent = base.requirement_findings[0].model_copy(update={"requirement_id": requirement, "evidence_ids": evidence})
            finding = SemanticObligationCoverageFinding(
                obligation_id=obligation.obligation_id,
                state="missing_recoverable" if recovered and recoverable else "qualified",
                evidence_ids=evidence, follow_up_focus="Find the remaining hold" if recovered and recoverable else "",
                gap_description="The source explicitly leaves the duration unspecified." if not recoverable else "Wait unknown.",
            )
            return base.model_copy(update={"assessed_requirement_ids": (requirement,),
                "referenced_evidence_ids": evidence, "requirement_findings": (parent,), "obligation_findings": (finding,)})

    class Provider(_Provider):
        def recover_reference_context(self, *, mention, **kwargs):
            return _target_observation(provider_name=self.name, generation_id=mention.generation_id,
                                       suffix="hold"), _valid_reference_record(
                policy=policy, mention_id=mention.mention_id, generation_id=mention.generation_id, suffix="hold")

    class Proposer:
        def propose(self, *, coverage, **kwargs):
            search_instructions.extend(coverage.requirements[0].reasons)
            return None

    result = DeterministicRequestRunner(providers=(Provider("corpus"),), follow_up_proposer=Proposer(),
        semantic_sufficiency_assessor=Assessor(), reference_traversal_policy=policy).run(
            _request(semantic_authoritative=True, question_requirement_plan=plan))
    assert result.provider_diagnostics["structural_context_reassessment"]
    focus = "semantic_obligation_follow_up_focus:obligation:wait:Find the remaining hold"
    scope = "semantic_obligation_follow_up_document_ids:obligation:wait:document:1"
    assert (focus in search_instructions) == recoverable
    assert (scope in search_instructions) == recoverable
    if not recoverable:
        assert not search_instructions
