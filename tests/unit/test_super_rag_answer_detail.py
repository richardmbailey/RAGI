from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from super_rag.library.application_profiles import (
    ADAPTIVE_CONTEXT_APPLICATION_PROFILE_ID,
    application_runtime_profile_by_id,
)
from super_rag.retrieval.answer_detail import (
    ADAPTIVE_ANSWER_DETAIL_POLICY_V1,
    LONG_FORM_ANSWER_DETAIL_POLICY_V2,
    AdaptiveContextMode,
    AdaptiveContextScopeProposal,
    AnswerDetailPreference,
    ContextBudgetDecision,
    ContextBudgetDisposition,
    LongFormAnswerArchitecture,
    LongFormConclusionContract,
    LongFormDisposition,
    LongFormMovement,
    SourceScopeEvidenceDossier,
    SourceScopeWorkItem,
    answer_detail_requires_long_form_architecture,
    decide_remote_context_disclosure,
    stable_join_scope_dossiers,
)
from super_rag.retrieval.contracts import (
    DocumentRetrievalScope,
    RequirementTaskRole,
    RetrievalObligationMateriality,
    text_digest,
)
from super_rag.retrieval.query_planning import (
    SEMANTIC_QUESTION_PLANNING_COMPILER_V4_VERSION,
    StructureDiscoveryRecord,
    StructureRecordKind,
)
from super_rag.retrieval.semantic_answer_slice import (
    AdaptiveSemanticAnswerDraftProposal,
    SemanticDerivedAnswerDraftUnit,
    semantic_answer_slice_registrations,
)
from super_rag.retrieval.semantic_capabilities import (
    AdaptiveSemanticObligationQuestionPlanProposal,
    ConciseSemanticQuestionRequirementProposal,
    ConciseSemanticRetrievalObligationProposal,
    SemanticQuestionPlanner,
    _close_adaptive_structure_targets,
    _compile_question_plan,
    _question_plan_prompt,
)
from super_rag.runtime.executor import (
    _complete_document_scope_was_admitted,
    _effective_semantic_retrieval_scope,
)
from super_rag.semantic.contracts import (
    ModelExecutionIdentity,
    SemanticLocality,
    SemanticProviderKind,
    SemanticTaskKind,
)
from super_rag.semantic.profiles import (
    CODEX_SEMANTIC_PROFILE_V61,
    CODEX_SEMANTIC_PROFILE_V62,
    semantic_pipeline_profile_by_id,
    semantic_task_registrations,
)
from super_rag.semantic.runtime import InMemorySemanticCallRecordSink, SemanticRuntime
from super_rag.semantic.testing import StubSemanticProvider, StubSemanticResponse


def test_answer_detail_policy_has_closed_modes_and_separate_reading_budgets() -> None:
    bundle = ADAPTIVE_ANSWER_DETAIL_POLICY_V1

    assert tuple(bundle.policies) == (
        AnswerDetailPreference.brief,
        AnswerDetailPreference.standard,
        AnswerDetailPreference.expanded,
    )
    assert bundle.default_preference == AnswerDetailPreference.standard
    assert bundle.policies[AnswerDetailPreference.brief].maximum_output_characters < (
        bundle.policies[AnswerDetailPreference.expanded].maximum_output_characters
    )
    assert bundle.policies[AnswerDetailPreference.brief].correctness_reserve == (
        bundle.policies[AnswerDetailPreference.expanded].correctness_reserve
    )
    assert bundle.digest.startswith("sha256:")


def _long_form_architecture() -> LongFormAnswerArchitecture:
    return LongFormAnswerArchitecture(
        disposition=LongFormDisposition.long_form,
        reason="The question asks for several interacting explanations and a judgement.",
        opening_goal="Answer the central question directly before developing the analysis.",
        movements=(
            LongFormMovement(
                alias="M1",
                purpose="Establish the main organising framework.",
                requirement_aliases=("R1",),
                development_goal="Develop the first material dimension.",
                relationship_goal="Explain how it shapes the later comparison.",
            ),
            LongFormMovement(
                alias="M2",
                purpose="Compare the alternatives and their interactions.",
                requirement_aliases=("R2",),
                dependency_aliases=("M1",),
                development_goal="Develop the second material dimension.",
                relationship_goal="Explain why the differences and dependencies matter.",
            ),
        ),
        conclusion=LongFormConclusionContract(
            synthesis_goal="Draw the material dimensions together.",
            robust_judgement_goal="State the conclusions that remain robust.",
            conditional_judgement_goal="State which conclusions depend on conditions.",
            unresolved_goal="Identify what the available evidence cannot resolve.",
        ),
    )


def test_successor_policy_changes_only_expanded_identity_and_requires_architecture() -> None:
    predecessor = ADAPTIVE_ANSWER_DETAIL_POLICY_V1
    successor = LONG_FORM_ANSWER_DETAIL_POLICY_V2

    assert successor.policies[AnswerDetailPreference.brief] == predecessor.policies[
        AnswerDetailPreference.brief
    ]
    assert successor.policies[AnswerDetailPreference.standard] == predecessor.policies[
        AnswerDetailPreference.standard
    ]
    assert successor.policies[AnswerDetailPreference.expanded].policy_id != (
        predecessor.policies[AnswerDetailPreference.expanded].policy_id
    )
    assert not answer_detail_requires_long_form_architecture(
        policy_bundle=successor,
        effective_preference=AnswerDetailPreference.standard,
    )
    assert answer_detail_requires_long_form_architecture(
        policy_bundle=successor,
        effective_preference=AnswerDetailPreference.expanded,
    )
    assert not answer_detail_requires_long_form_architecture(
        policy_bundle=predecessor,
        effective_preference=AnswerDetailPreference.expanded,
    )


def test_long_form_architecture_is_source_neutral_bounded_and_ordered() -> None:
    architecture = _long_form_architecture()

    assert architecture.digest.startswith("sha256:")
    assert architecture.movements[-1].dependency_aliases == ("M1",)

    with pytest.raises(ValidationError, match="earlier movements"):
        LongFormAnswerArchitecture.model_validate(
            architecture.model_dump(mode="json")
            | {
                "movements": [
                    architecture.movements[0].model_dump(mode="json")
                    | {"dependency_aliases": ["M2"]},
                    architecture.movements[1].model_dump(mode="json"),
                ]
            }
        )

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        LongFormAnswerArchitecture.model_validate(
            architecture.model_dump(mode="json") | {"source_ids": ["source:1"]}
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("requirement_aliases", ("R9",), "closed R1-R8"),
        ("dependency_aliases", ("M9",), "closed M1-M8"),
    ),
)
def test_long_form_movement_rejects_out_of_range_closed_aliases(
    field: str,
    value: tuple[str, ...],
    message: str,
) -> None:
    payload = {
        "alias": "M1",
        "purpose": "Develop one material dimension.",
        "requirement_aliases": ("R1",),
        "development_goal": "Explain the dimension.",
        "relationship_goal": "Relate it to the conclusion.",
        field: value,
    }

    with pytest.raises(ValidationError, match=message):
        LongFormMovement.model_validate(payload)


def test_context_scope_proposal_is_a_bounded_proposal_not_authority() -> None:
    proposal = AdaptiveContextScopeProposal(
        request_id="request:1",
        semantic_profile_id="semantic:v1",
        corpus_generation_id="generation:1",
        access_scope_digest="sha256:" + "a" * 64,
        disclosure_policy_digest="sha256:" + "b" * 64,
        provider_identity_digest="sha256:" + "c" * 64,
        requested_modes=(
            AdaptiveContextMode.structural_neighborhood,
            AdaptiveContextMode.section_complete,
        ),
        target_document_ids=("document:1",),
        target_section_ids=("section:1",),
        requirement_aliases=("R1",),
        rationale="The explanation depends on the definition and its continuation.",
        stopping_criterion="Stop when the mechanism and qualification are supported.",
    )

    assert proposal.requested_modes[-1] == AdaptiveContextMode.section_complete
    assert proposal.authoritative is False
    assert proposal.digest.startswith("sha256:")

    with pytest.raises(ValidationError):
        AdaptiveContextScopeProposal.model_validate(
            proposal.model_dump(mode="json") | {"requirement_aliases": ["unknown"]}
        )


def test_scope_dossier_join_is_stable_and_rejects_foreign_work() -> None:
    work_one = SourceScopeWorkItem(
        work_item_id="scope-work:1",
        request_id="request:1",
        semantic_profile_id="semantic:v1",
        corpus_generation_id="generation:1",
        access_scope_digest="sha256:" + "a" * 64,
        disclosure_policy_digest="sha256:" + "b" * 64,
        provider_identity_digest="sha256:" + "c" * 64,
        stable_ordinal=1,
        mode=AdaptiveContextMode.section_complete,
        document_id="document:1",
        section_ids=("section:1",),
        requirement_aliases=("R1",),
        obligation_aliases=("O1",),
        evidence_aliases=("E1", "E2"),
        estimated_context_characters=1_000,
        budget_lease_id="lease:1",
    )
    work_two = work_one.model_copy(
        update={
            "work_item_id": "scope-work:2",
            "stable_ordinal": 2,
            "document_id": "document:2",
            "section_ids": ("section:2",),
            "evidence_aliases": ("E2", "E3"),
            "budget_lease_id": "lease:2",
        }
    )
    dossier_one = SourceScopeEvidenceDossier(
        dossier_id="dossier:1",
        work_item=work_one,
        covered_requirement_aliases=("R1",),
        candidate_evidence_aliases=("E1", "E2"),
        qualifying_evidence_aliases=("E1",),
        missing_aspects=("A limitation remains outside this section.",),
    )
    dossier_two = SourceScopeEvidenceDossier(
        dossier_id="dossier:2",
        work_item=work_two,
        covered_requirement_aliases=("R1",),
        candidate_evidence_aliases=("E2", "E3"),
        qualifying_evidence_aliases=("E2", "E3"),
    )

    joined = stable_join_scope_dossiers(
        request_id="request:1",
        expected_work_items=(work_one, work_two),
        dossiers=(dossier_two, dossier_one),
    )

    assert joined.work_item_ids == ("scope-work:1", "scope-work:2")
    assert joined.qualifying_evidence_aliases == ("E1", "E2", "E3")
    assert joined.missing_aspects == ("A limitation remains outside this section.",)

    foreign = dossier_two.model_copy(
        update={"work_item": work_two.model_copy(update={"request_id": "request:other"})}
    )
    with pytest.raises(ValueError, match="foreign request"):
        stable_join_scope_dossiers(
            request_id="request:1",
            expected_work_items=(work_one, work_two),
            dossiers=(dossier_one, foreign),
        )


def test_budget_decision_cannot_admit_more_than_the_lease() -> None:
    with pytest.raises(ValidationError):
        ContextBudgetDecision(
            decision_id="budget:1",
            request_id="request:1",
            disposition=ContextBudgetDisposition.admitted,
            requested_characters=1_000,
            admitted_characters=1_001,
            maximum_characters=2_000,
            reason_code="within_policy",
        )


def test_remote_context_disclosure_is_explicit_and_fail_closed() -> None:
    policy = ADAPTIVE_ANSWER_DETAIL_POLICY_V1.remote_context_disclosure
    admitted = decide_remote_context_disclosure(
        request_id="request:1",
        modes=(AdaptiveContextMode.section_complete,),
        access_scopes=frozenset({"public"}),
        requested_characters=120_000,
        policy=policy,
    )
    denied = decide_remote_context_disclosure(
        request_id="request:2",
        modes=(AdaptiveContextMode.document_complete,),
        access_scopes=frozenset({"private"}),
        requested_characters=120_000,
        policy=policy,
    )

    assert admitted.disposition == ContextBudgetDisposition.admitted
    assert denied.disposition == ContextBudgetDisposition.rejected
    assert denied.admitted_characters == 0
    assert denied.reason_code == "access_scope_not_permitted_for_remote_context"


def test_complete_document_scope_requires_a_nonempty_provider_envelope() -> None:
    requested_but_too_large = {
        "providers": {
            "local": {
                "complete_document_scope_requested": True,
                "complete_document_scope_leaf_ids": [],
            }
        }
    }
    admitted = {
        "providers": {
            "local": {
                "complete_document_scope_requested": True,
                "complete_document_scope_leaf_ids": ["leaf:1"],
            }
        }
    }

    assert not _complete_document_scope_was_admitted(requested_but_too_large, supplied_leaf_ids=frozenset({"leaf:1"}))
    assert _complete_document_scope_was_admitted(admitted, supplied_leaf_ids=frozenset({"leaf:1"}))
    assert (
        _effective_semantic_retrieval_scope(
            DocumentRetrievalScope.document_complete,
            requested_but_too_large,
            supplied_leaf_ids=frozenset({"leaf:1"}),
        )
        == DocumentRetrievalScope.focused
    )
    assert (
        _effective_semantic_retrieval_scope(
            DocumentRetrievalScope.document_complete,
            admitted,
            supplied_leaf_ids=frozenset({"leaf:1"}),
        )
        == DocumentRetrievalScope.document_complete
    )
    assert (
        _effective_semantic_retrieval_scope(
            DocumentRetrievalScope.focused,
            requested_but_too_large,
            supplied_leaf_ids=frozenset({"leaf:1"}),
        )
        == DocumentRetrievalScope.focused
    )


def test_decomposed_reading_requires_an_explicit_multi_scope_plan() -> None:
    with pytest.raises(ValidationError, match="multi-scope"):
        AdaptiveSemanticObligationQuestionPlanProposal(
            question_digest="sha256:" + "f" * 64,
            user_goal="Compare the sources.",
            scope_and_depth="Read both sources.",
            answer_shape="A supported comparison.",
            organization_guidance="Compare shared dimensions.",
            retrieval_scope=DocumentRetrievalScope.focused,
            clarification_required=False,
            requirements=(
                ConciseSemanticQuestionRequirementProposal(
                    alias="R1",
                    requested_value="The supported comparison.",
                    expected_contribution="Answer the question.",
                    completion_criterion="Both sources are represented.",
                    task_role=RequirementTaskRole.comparison,
                    query_expansions=("source comparison",),
                ),
            ),
            retrieval_obligations=(
                ConciseSemanticRetrievalObligationProposal(
                    alias="O1",
                    parent_requirement_aliases=("R1",),
                    evidence_need="Evidence from both sources.",
                    completion_criterion="Both sources are supported.",
                    query_expansions=("source comparison",),
                    materiality=RetrievalObligationMateriality.material,
                    explicit_question_subject=False,
                ),
            ),
            effective_answer_detail=AnswerDetailPreference.standard,
            adaptive_context_modes=(AdaptiveContextMode.focused_passages,),
            decomposed_scope_reading_required=True,
        )


def test_adaptive_context_profile_is_immutable_and_not_the_root_default() -> None:
    application = application_runtime_profile_by_id(ADAPTIVE_CONTEXT_APPLICATION_PROFILE_ID)
    semantic = semantic_pipeline_profile_by_id(application.semantic_pipeline_profile_id)

    assert application.profile_id == "ragi-application-codex-semantic-v43"
    assert semantic.profile_id == "ragi-codex-semantic-pipeline.v42"
    assert semantic.answer_detail_policy_bundle == ADAPTIVE_ANSWER_DETAIL_POLICY_V1
    assert semantic.profile_digest.startswith("sha256:")


def test_adaptive_planning_prompt_separates_answer_detail_from_reading_depth() -> None:
    prompt = _question_plan_prompt(
        user_query="Explain the method in one sentence.",
        query_digest="sha256:" + "d" * 64,
        requested_answer_detail=AnswerDetailPreference.expanded,
        answer_detail_policy_bundle=ADAPTIVE_ANSWER_DETAIL_POLICY_V1,
        typed_retrieval_obligations=True,
        self_reviewed_single_pass=True,
    )

    assert "question explicitly asks for a different depth" in prompt
    assert "Reading depth is independent of response length" in prompt
    assert "without the user literally asking" in prompt
    assert "AdaptiveSemanticObligationQuestionPlanProposal" in prompt


def test_successor_prompt_requests_semantic_long_form_architecture_in_existing_call() -> None:
    prompt = _question_plan_prompt(
        user_query="Explain how the two mechanisms interact and assess the limits.",
        query_digest="sha256:" + "d" * 64,
        requested_answer_detail=AnswerDetailPreference.expanded,
        answer_detail_policy_bundle=LONG_FORM_ANSWER_DETAIL_POLICY_V2,
        typed_retrieval_obligations=True,
        self_reviewed_single_pass=True,
    )

    assert "long_form_architecture" in prompt
    assert "1,500 to 3,000 words" in prompt
    assert "source-neutral planning data" in prompt
    assert "When effective detail is Brief" in prompt
    assert "or Standard, return null" in prompt


def test_successor_expanded_plan_requires_and_carries_closed_architecture() -> None:
    question = "Explain how the two mechanisms interact and assess the limits."
    proposal = AdaptiveSemanticObligationQuestionPlanProposal(
        question_digest=text_digest(question),
        user_goal="Understand the interaction and reach a qualified judgement.",
        scope_and_depth="Develop the mechanisms, interaction, and limitations.",
        answer_shape="A structured analysis with a substantial conclusion.",
        organization_guidance="Lead directly, then develop and synthesize.",
        retrieval_scope=DocumentRetrievalScope.focused,
        clarification_required=False,
        requirements=(
            ConciseSemanticQuestionRequirementProposal(
                alias="R1",
                requested_value="The interaction between the mechanisms.",
                expected_contribution="Explain the interaction.",
                completion_criterion="The relationship is supported.",
                task_role=RequirementTaskRole.comparison,
                query_expansions=("mechanisms interaction",),
            ),
            ConciseSemanticQuestionRequirementProposal(
                alias="R2",
                requested_value="The limitations and resulting judgement.",
                expected_contribution="Qualify the conclusion.",
                completion_criterion="Limits and conditions are supported.",
                task_role=RequirementTaskRole.limitation,
                query_expansions=("mechanisms limitations",),
            ),
        ),
        retrieval_obligations=(
            ConciseSemanticRetrievalObligationProposal(
                alias="O1",
                parent_requirement_aliases=("R1",),
                evidence_need="Evidence about the interaction.",
                completion_criterion="The interaction is represented.",
                query_expansions=("mechanisms interaction",),
                materiality=RetrievalObligationMateriality.material,
                explicit_question_subject=False,
            ),
            ConciseSemanticRetrievalObligationProposal(
                alias="O2",
                parent_requirement_aliases=("R2",),
                evidence_need="Evidence about limitations.",
                completion_criterion="The limitations are represented.",
                query_expansions=("mechanisms limitations",),
                materiality=RetrievalObligationMateriality.material,
                explicit_question_subject=False,
            ),
        ),
        effective_answer_detail=AnswerDetailPreference.expanded,
        adaptive_context_modes=(AdaptiveContextMode.focused_passages,),
        long_form_architecture=_long_form_architecture(),
    )

    plan = _compile_question_plan(
        user_query=question,
        proposal=proposal,
        compiler_version=SEMANTIC_QUESTION_PLANNING_COMPILER_V4_VERSION,
        requested_answer_detail=AnswerDetailPreference.expanded,
        answer_detail_policy_bundle=LONG_FORM_ANSWER_DETAIL_POLICY_V2,
    )

    assert plan.long_form_architecture == proposal.long_form_architecture
    assert plan.long_form_architecture is not None
    assert plan.answer_detail_policy_id == "ragi-answer-detail-expanded-long-form.v1"
    assert plan.long_form_architecture.digest in plan.model_dump_json()

    with pytest.raises(ValueError, match="requires a long-form architecture"):
        _compile_question_plan(
            user_query=question,
            proposal=proposal.model_copy(update={"long_form_architecture": None}),
            compiler_version=SEMANTIC_QUESTION_PLANNING_COMPILER_V4_VERSION,
            requested_answer_detail=AnswerDetailPreference.expanded,
            answer_detail_policy_bundle=LONG_FORM_ANSWER_DETAIL_POLICY_V2,
        )


def test_v20_planner_keeps_typed_obligation_instructions_and_compiles_expanded_plan() -> None:
    question = "How do two maintenance strategies interact, and what limits the comparison?"
    architecture = LongFormAnswerArchitecture(
        disposition=LongFormDisposition.long_form,
        reason="The question asks for an interaction and a qualified comparison.",
        opening_goal="Answer the interaction directly.",
        movements=(
            LongFormMovement(
                alias="M1",
                purpose="Develop the interaction and its limits.",
                requirement_aliases=("R1",),
                development_goal="Explain the supported relationship.",
                relationship_goal="Show how the limitations qualify the comparison.",
            ),
        ),
        conclusion=LongFormConclusionContract(
            synthesis_goal="Bring the interaction and limits together.",
            robust_judgement_goal="State what remains well supported.",
            conditional_judgement_goal="State what depends on conditions.",
            unresolved_goal="State what the evidence may not resolve.",
        ),
    )
    proposal = AdaptiveSemanticObligationQuestionPlanProposal(
        question_digest=text_digest(question),
        user_goal="Understand the interaction and its limits.",
        scope_and_depth="Develop the supported relationship proportionately.",
        answer_shape="A structured explanation with a qualified conclusion.",
        organization_guidance="Lead directly, then develop and qualify the comparison.",
        retrieval_scope=DocumentRetrievalScope.focused,
        clarification_required=False,
        requirements=(
            ConciseSemanticQuestionRequirementProposal(
                alias="R1",
                requested_value="The interaction and limits of the two strategies.",
                expected_contribution="Explain and qualify the comparison.",
                completion_criterion="The interaction and limitations are supported.",
                task_role=RequirementTaskRole.comparison,
                query_expansions=("maintenance strategy interaction limits",),
            ),
        ),
        retrieval_obligations=(
            ConciseSemanticRetrievalObligationProposal(
                alias="O1",
                parent_requirement_aliases=("R1",),
                evidence_need="Evidence about the interaction and its limitations.",
                completion_criterion="The relationship and limits are represented.",
                query_expansions=("maintenance strategy interaction limits",),
                materiality=RetrievalObligationMateriality.material,
                explicit_question_subject=False,
            ),
        ),
        effective_answer_detail=AnswerDetailPreference.expanded,
        adaptive_context_modes=(AdaptiveContextMode.focused_passages,),
        long_form_architecture=architecture,
    )
    provider = StubSemanticProvider(
        identity=ModelExecutionIdentity(
            provider=SemanticProviderKind.test_stub,
            requested_model_id="stub",
            locality=SemanticLocality.in_process_test,
            client_name="stub",
            client_revision="1",
            client_digest="sha256:" + "7" * 64,
        ),
        responses=(StubSemanticResponse(output_json=proposal.model_dump_json()),),
    )
    runtime = SemanticRuntime(
        semantic_profile_id=CODEX_SEMANTIC_PROFILE_V61.profile_id,
        provider=provider,
        registrations=semantic_task_registrations(CODEX_SEMANTIC_PROFILE_V61),
        budget=CODEX_SEMANTIC_PROFILE_V61.budget,
    )

    plan = SemanticQuestionPlanner(
        runtime,
        answer_detail_policy_bundle=LONG_FORM_ANSWER_DETAIL_POLICY_V2,
    ).plan(
        user_query=question,
        requested_answer_detail=AnswerDetailPreference.expanded,
    )

    assert "Then return one to eight retrieval obligations" in provider.prompts[0]
    assert "This is the final planning pass" in provider.prompts[0]
    assert plan.long_form_architecture == architecture


def test_predecessor_rejects_successor_architecture_without_changing_old_detail() -> None:
    question = "Explain the method."
    proposal = AdaptiveSemanticObligationQuestionPlanProposal(
        question_digest=text_digest(question),
        user_goal="Understand the method.",
        scope_and_depth="Use proportionate detail.",
        answer_shape="A supported explanation.",
        organization_guidance="Lead with the direct answer.",
        retrieval_scope=DocumentRetrievalScope.focused,
        clarification_required=False,
        requirements=(
            ConciseSemanticQuestionRequirementProposal(
                alias="R1",
                requested_value="The method.",
                expected_contribution="Explain the method.",
                completion_criterion="The method is supported.",
                task_role=RequirementTaskRole.method,
                query_expansions=("method",),
            ),
        ),
        retrieval_obligations=(
            ConciseSemanticRetrievalObligationProposal(
                alias="O1",
                parent_requirement_aliases=("R1",),
                evidence_need="Method evidence.",
                completion_criterion="The method is represented.",
                query_expansions=("method",),
                materiality=RetrievalObligationMateriality.material,
                explicit_question_subject=False,
            ),
        ),
        effective_answer_detail=AnswerDetailPreference.expanded,
        adaptive_context_modes=(AdaptiveContextMode.focused_passages,),
        long_form_architecture=_long_form_architecture().model_copy(
            update={"movements": (_long_form_architecture().movements[0],)}
        ),
    )

    with pytest.raises(ValueError, match="not allowed"):
        _compile_question_plan(
            user_query=question,
            proposal=proposal,
            compiler_version=SEMANTIC_QUESTION_PLANNING_COMPILER_V4_VERSION,
            requested_answer_detail=AnswerDetailPreference.expanded,
            answer_detail_policy_bundle=ADAPTIVE_ANSWER_DETAIL_POLICY_V1,
        )


def test_adaptive_plan_records_semantic_override_and_policy_budget() -> None:
    proposal = AdaptiveSemanticObligationQuestionPlanProposal(
        question_digest="sha256:" + "e" * 64,
        user_goal="Explain how the method works.",
        scope_and_depth="Use the source detail needed for a reliable explanation.",
        answer_shape="One direct sentence.",
        organization_guidance="Lead with the mechanism.",
        retrieval_scope=DocumentRetrievalScope.focused,
        clarification_required=False,
        requirements=(
            ConciseSemanticQuestionRequirementProposal(
                alias="R1",
                requested_value="The method's operating mechanism.",
                expected_contribution="Explain the mechanism.",
                completion_criterion="The moving and fixed parts are clear.",
                task_role=RequirementTaskRole.method,
                query_expansions=("method operating mechanism",),
            ),
        ),
        retrieval_obligations=(
            ConciseSemanticRetrievalObligationProposal(
                alias="O1",
                parent_requirement_aliases=("R1",),
                evidence_need="Source description of the operating mechanism.",
                completion_criterion="The fixed and moving components are supported.",
                query_expansions=("method operating mechanism",),
                materiality=RetrievalObligationMateriality.material,
                explicit_question_subject=False,
            ),
        ),
        effective_answer_detail=AnswerDetailPreference.brief,
        answer_detail_resolution_reason=(
            "The current question explicitly asks for one sentence."
        ),
        adaptive_context_modes=(AdaptiveContextMode.focused_passages,),
    )

    plan = _compile_question_plan(
        user_query="Explain the method in one sentence.",
        proposal=proposal,
        compiler_version=SEMANTIC_QUESTION_PLANNING_COMPILER_V4_VERSION,
        requested_answer_detail=AnswerDetailPreference.expanded,
        answer_detail_policy_bundle=ADAPTIVE_ANSWER_DETAIL_POLICY_V1,
    )

    assert plan.requested_answer_detail == AnswerDetailPreference.expanded
    assert plan.effective_answer_detail == AnswerDetailPreference.brief
    assert plan.answer_detail_policy_id == "ragi-answer-detail-brief.v1"
    assert plan.max_output_characters == 12_000
    assert "Answer-detail policy (brief)" in (plan.scope_and_depth or "")
    assert plan.answer_detail_resolution_reason


def test_adaptive_plan_drops_redundant_reason_without_an_override() -> None:
    proposal = AdaptiveSemanticObligationQuestionPlanProposal(
        question_digest="sha256:" + "e" * 64,
        user_goal="Explain the method.",
        scope_and_depth="Use the source detail needed for a reliable explanation.",
        answer_shape="A supported explanation.",
        organization_guidance="Lead with the direct answer.",
        retrieval_scope=DocumentRetrievalScope.focused,
        clarification_required=False,
        requirements=(
            ConciseSemanticQuestionRequirementProposal(
                alias="R1",
                requested_value="The method.",
                expected_contribution="Explain the method.",
                completion_criterion="The method is supported.",
                task_role=RequirementTaskRole.method,
                query_expansions=("method",),
            ),
        ),
        retrieval_obligations=(
            ConciseSemanticRetrievalObligationProposal(
                alias="O1",
                parent_requirement_aliases=("R1",),
                evidence_need="A source description of the method.",
                completion_criterion="The method is represented.",
                query_expansions=("method",),
                materiality=RetrievalObligationMateriality.material,
                explicit_question_subject=False,
            ),
        ),
        effective_answer_detail=AnswerDetailPreference.standard,
        answer_detail_resolution_reason="The question calls for a proportionate answer.",
        adaptive_context_modes=(AdaptiveContextMode.focused_passages,),
    )

    plan = _compile_question_plan(
        user_query="Explain the method.",
        proposal=proposal,
        requested_answer_detail=AnswerDetailPreference.standard,
        answer_detail_policy_bundle=ADAPTIVE_ANSWER_DETAIL_POLICY_V1,
    )

    assert plan.effective_answer_detail == AnswerDetailPreference.standard
    assert plan.answer_detail_resolution_reason is None


def test_adaptive_navigation_targets_are_closed_before_retrieval() -> None:
    proposal = AdaptiveSemanticObligationQuestionPlanProposal(
        question_digest="sha256:" + "e" * 64,
        user_goal="Explain the method and its limitations.",
        scope_and_depth="Read the relevant sections.",
        answer_shape="A detailed supported explanation.",
        organization_guidance="Explain the mechanism before its limitations.",
        retrieval_scope=DocumentRetrievalScope.focused,
        clarification_required=False,
        requirements=(
            ConciseSemanticQuestionRequirementProposal(
                alias="R1",
                requested_value="The method and its limitations.",
                expected_contribution="Answer the question.",
                completion_criterion="Both requested aspects are supported.",
                task_role=RequirementTaskRole.method,
                query_expansions=("method limitations",),
            ),
        ),
        retrieval_obligations=(
            ConciseSemanticRetrievalObligationProposal(
                alias="O1",
                parent_requirement_aliases=("R1",),
                evidence_need="The method and limitation passages.",
                completion_criterion="Both aspects are represented.",
                query_expansions=("method limitations",),
                materiality=RetrievalObligationMateriality.material,
                explicit_question_subject=False,
            ),
        ),
        effective_answer_detail=AnswerDetailPreference.expanded,
        adaptive_context_modes=(
            AdaptiveContextMode.multi_scope,
            AdaptiveContextMode.section_complete,
            AdaptiveContextMode.structural_neighborhood,
        ),
        adaptive_context_document_ids=("document:1", "invented-document"),
        adaptive_context_section_labels=("invented section label",),
    )
    record = StructureDiscoveryRecord(
        record_id="structure:1",
        generation_id="generation:1",
        document_id="document:1",
        source_leaf_id="leaf:1",
        kind=StructureRecordKind.heading,
        label="3. Method",
        label_digest=text_digest("3. Method"),
        access_scope=("public",),
    )

    closed = _close_adaptive_structure_targets(
        proposal,
        structure_records=(record,),
    )

    assert isinstance(closed, AdaptiveSemanticObligationQuestionPlanProposal)
    assert closed.adaptive_context_document_ids == ("document:1",)
    assert closed.adaptive_context_section_labels == ()
    assert AdaptiveContextMode.section_complete not in closed.adaptive_context_modes
    assert closed.adaptive_context_modes == (
        AdaptiveContextMode.multi_scope,
        AdaptiveContextMode.structural_neighborhood,
    )


@pytest.mark.parametrize(
    ("plan_mode", "revision_instruction", "revised_targets", "expected_indexes"),
    [
        ("document_complete", "Clarify the criterion.", ("D1", "document:clibraton"), (0, 1)),
        ("multi_scope", "Reword the criterion.", ("D1",), (0, 1)),
        ("multi_scope", "Reword the criterion.", (), (0, 1)),
        ("multi_scope", "Reword the criterion.", ("D1", "D3"), (0, 1)),
        ("multi_scope", "Revise document targets.", ("D1", "D3"), (0, 2)),
        ("multi_scope", "Revise document targets.", ("D1", "D999"), (0, 1)),
        ("multi_scope", "Revise document targets.", ("D1", "document:outside-navigation"), (0, 1)),
        ("multi_scope", "Revise document targets.", (), ()),
        ("multi_scope", None, ("D1", "d2"), (0, 1)),
        ("focused_passages", "Resolve the candidate identity.", (), ()),
    ],
)
def test_adaptive_planner_preserves_verified_sources_across_review(
    plan_mode, revision_instruction, revised_targets, expected_indexes,
) -> None:
    question = "What do the instrument overview and calibration paper jointly establish?"
    digest = text_digest(question)
    ids = ("document:instrument", "document:calibration", "document:other")
    names = ("Instrument overview", "Calibration paper", "Other paper")
    records = tuple(
        StructureDiscoveryRecord(
            record_id=f"record:{slot}",
            generation_id="generation:papers",
            document_id=document_id,
            kind=StructureRecordKind.document_title,
            label=name,
            label_digest=text_digest(name),
            access_scope=("public",),
        )
        for slot, (document_id, name) in enumerate(zip(ids, names, strict=True))
    )
    proposal = {
        "question_digest": digest,
        "answer_shape": "A supported method note.",
        "scope_and_depth": (
            "Two candidate locations are available, but the actual gauge identity is unclear."
            if plan_mode == "focused_passages" else "Explain the material reading scopes."
        ),
        "retrieval_scope": "document_complete" if plan_mode == "document_complete" else "focused",
        "clarification_required": False,
        "requirements": [{
            "alias": "R1",
            "requested_value": "The combined account.",
            "expected_contribution": "Explain how both accounts fit together.",
            "completion_criterion": "The contribution of each source is established.",
            "task_role": "comparison",
            "query_expansions": ["instrument calibration"],
        }],
        "retrieval_obligations": [{
            "alias": "O1",
            "parent_requirement_aliases": ["R1"],
            "evidence_need": "Both sources' descriptions of validation.",
            "completion_criterion": "Evidence about validation from both sources.",
            "query_expansions": ["instrument calibration", "validation protocol"],
            "materiality": "material",
            "explicit_question_subject": False,
        }],
        "effective_answer_detail": "standard",
        "adaptive_context_modes": [plan_mode],
        "adaptive_context_document_ids": ids[:2],
        "decomposed_scope_reading_required": plan_mode == "multi_scope",
    }
    review = {
        "question_digest": digest,
        "proposed_contract_digest": digest,
        "action": "revise",
        "reasons": ["The answer contract requires correction."],
        "inconsistencies": ["The requested correction is material."],
        "revision_instructions": [revision_instruction],
    }
    revised = proposal | {"adaptive_context_document_ids": revised_targets}
    if plan_mode == "document_complete":
        revised |= {
            "retrieval_scope": "focused",
            "adaptive_context_modes": ["focused_passages"],
        }
    accepted = review | {"action": "accept", "revision_instructions": []}
    if revision_instruction is None:
        # Anchor repair has the same source-preservation contract as an ordinary
        # revision, even though it has no independent reviewer between proposals.
        obligation, = proposal["retrieval_obligations"]
        initial = proposal | {
            "adaptive_context_document_ids": ids[:2],
            "retrieval_obligations": [obligation | {
                "explicit_question_subject": True,
                "question_anchor": "Calibration Paper",
            }],
        }
        responses = (initial, revised, accepted)
        revision_index, review_index = 1, 2
    else:
        responses = (proposal, review, revised, accepted)
        revision_index, review_index = 2, 1
    provider = StubSemanticProvider(
        identity=CODEX_SEMANTIC_PROFILE_V62.execution_identity,
        responses=tuple(
            StubSemanticResponse(output_json=json.dumps(response))
            for response in responses
        ),
    )
    call_records = InMemorySemanticCallRecordSink()
    runtime = SemanticRuntime(
        semantic_profile_id=CODEX_SEMANTIC_PROFILE_V62.profile_id,
        provider=provider,
        registrations=semantic_task_registrations(CODEX_SEMANTIC_PROFILE_V62),
        budget=CODEX_SEMANTIC_PROFILE_V62.budget,
        call_record_sink=call_records,
    )

    planner = SemanticQuestionPlanner(
        runtime,
        answer_detail_policy_bundle=LONG_FORM_ANSWER_DETAIL_POLICY_V2,
    )
    plan = planner.plan(
        user_query=question,
        structure_records=records,
        corpus_document_ids=(*ids, "document:outside-navigation"),
        corpus_document_names=(*names, "Unmatched paper"),
    )

    assert provider.invocation_count == planner.call_count == len(responses)
    assert plan.adaptive_context_document_ids == tuple(ids[index] for index in expected_indexes)
    if plan_mode == "document_complete":
        assert plan.retrieval_scope == DocumentRetrievalScope.focused
        assert plan.adaptive_context_modes == (
            AdaptiveContextMode.focused_passages,
            AdaptiveContextMode.multi_scope,
        )
    assert f'"document_id": "{ids[0]}"' in provider.prompts[0]
    assert '"document_id": "D1"' not in provider.prompts[0]
    if plan_mode == "focused_passages":
        assert json.dumps(ids[:2], separators=(",", ":")) in provider.prompts[review_index]
        assert "AUTHENTICATED DOCUMENT TARGETS" not in provider.prompts[review_index]
        assert f'"document_id": "{ids[0]}"' in provider.prompts[revision_index]
        assert "VERIFIED DOCUMENT TARGETS" not in provider.prompts[revision_index]
        assert "AUTHENTICATED DOCUMENT ALIASES" not in provider.prompts[revision_index]
        return
    assert '"document_id": "D1"' in provider.prompts[revision_index]
    assert '"adaptive_context_document_ids":["D1","D2"]' in provider.prompts[review_index]
    review_disclosure = call_records.records[review_index].disclosure
    assert review_disclosure is not None
    assert tuple(entry.document_id for entry in review_disclosure.entries) == ids[:2]
    assert 'VERIFIED DOCUMENT TARGETS FROM THE PRIOR PROPOSAL\n["D1", "D2"]' in (
        provider.prompts[revision_index]
    )


def test_adaptive_draft_uses_typed_source_closed_derivations() -> None:
    unit = SemanticDerivedAnswerDraftUnit(
        text="Together, the two supported premises imply the stated bounded result.",
        claim_aliases=("C1", "C2"),
        requirement_aliases=("R1",),
        unit_kind="explanation",
        derived_explanation_kind="inference",
        premise_claim_aliases=("C1", "C2"),
        derivation_description="The conclusion is the direct conjunction of C1 and C2.",
    )
    proposal = AdaptiveSemanticAnswerDraftProposal(units=(unit,))
    registrations = semantic_answer_slice_registrations(
        typed_derived_explanations=True
    )
    draft_registration = next(
        item
        for item in registrations
        if item.binding.task_kind == SemanticTaskKind.answer_draft
    )

    assert proposal.units[0].premise_claim_aliases == ("C1", "C2")
    assert draft_registration.output_model is AdaptiveSemanticAnswerDraftProposal
    assert draft_registration.binding.prompt_version.endswith(".v10")

    with pytest.raises(ValidationError, match="premises"):
        SemanticDerivedAnswerDraftUnit(
            text="An invalid derivation.",
            claim_aliases=("C1",),
            requirement_aliases=("R1",),
            unit_kind="explanation",
            derived_explanation_kind="inference",
            premise_claim_aliases=("C2",),
            derivation_description="Uses a claim that is not bound to the unit.",
        )


@pytest.mark.parametrize("count", [16, 17])
def test_derived_synthesis_keeps_the_existing_premise_bound(count: int) -> None:
    aliases = tuple(f"C{index}" for index in range(1, count + 1))
    payload = dict(
        text="A conjunction of the explicitly bound source premises.",
        claim_aliases=aliases, requirement_aliases=("R1",), unit_kind="explanation",
        derived_explanation_kind="inference", premise_claim_aliases=aliases,
        derivation_description="The bound premises jointly establish this conclusion.",
    )
    if count > 16:
        with pytest.raises(ValidationError, match="premise_claim_aliases"):
            SemanticDerivedAnswerDraftUnit.model_validate(payload)
    else:
        unit = SemanticDerivedAnswerDraftUnit.model_validate(payload)
        assert unit.premise_claim_aliases == aliases
        with pytest.raises(ValidationError, match="premises"):
            SemanticDerivedAnswerDraftUnit.model_validate(payload | {
                "premise_claim_aliases": (*aliases[:-2], ",".join(aliases[-2:])),
            })
