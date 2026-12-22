"""Coverage and source qualifications survive reviewed answer publication."""

from dataclasses import replace

import pytest

from super_rag.semantic.runtime import SemanticCancellationError
from tests.unit import test_super_rag_semantic_pipeline as fixture

SCOPE_WARNING = (
    "This answer uses selected excerpts because the complete document could not be "
    "included within the evidence limits. Whole-document coverage has not been verified."
)
SOURCE_WARNING = "One synthetic source section could not be checked."


def _run(
    *, complete: bool, admitted: bool, warnings: tuple[str, ...] = (),
    preserved=None, failure=None, assessment_scopes=None, missing_leaf=False,
):
    class Provider(fixture._Provider):
        def retrieve(self, query, *, generation):
            observation = super().retrieve(query, generation=generation)
            return replace(
                observation,
                diagnostics={
                    "complete_document_scope_leaf_ids": (
                        (["leaf:semantic", "leaf:missing"] if missing_leaf else ["leaf:semantic"])
                        if admitted else []
                    ),
                },
            )

    question = "Summarize the synthetic manual."
    scope = (
        fixture.DocumentRetrievalScope.document_complete
        if complete else fixture.DocumentRetrievalScope.focused
    )
    plan = fixture.QuestionRequirementPlan(
        plan_id="question-requirement-plan:coverage-warning",
        query_digest=fixture.text_digest(question),
        answer_shape="A source-grounded summary.",
        requirements=[fixture.AnswerRequirement(
            requirement_id="requirement:source-hop-1",
            kind=fixture.RequirementKind.requested_item,
            query_anchor=question,
            requested_value="Summarize the synthetic manual",
            slot=1,
            citation_decision=fixture.CitationDecision.required,
        )],
        planner_version="semantic-question-planner.v1",
        proposal_version="semantic-question-plan-proposal.v1",
        retrieval_scope=scope,
    )
    class Slice(fixture.SemanticAnswerSlice):
        def answer(self, **kwargs):
            if failure is not None:
                raise failure
            kwargs["inherited_evidence_limitations"] = tuple(dict.fromkeys((
                *kwargs.get("inherited_evidence_limitations", ()), *warnings,
            )))
            return super().answer(**kwargs)

    class Assessor(fixture.SemanticEvidenceAssessor):
        def assess(self, **kwargs):
            if assessment_scopes is not None:
                assessment_scopes.append(kwargs["plan"].retrieval_scope)
            return super().assess(**kwargs)

    runtime = fixture._runtime()
    runner = fixture.DeterministicRequestRunner(
        providers=(Provider(),),
        reader_variant=fixture.ReaderVariant.claim_plan,
        semantic_sufficiency_assessor=Assessor(runtime),
        semantic_answer_slice=Slice(runtime),
    )
    request = fixture.RunnerRequest(
        request_id="request:coverage-warning",
        user_query=question,
        generation=fixture.GenerationRef(
            generation_id="generation:semantic",
            manifest_digest="sha256:" + "1" * 64,
            corpus_root_digest="sha256:" + "2" * 64,
            activation_sequence=1,
        ),
        reader_profile_id="semantic-pipeline-test.v1",
        semantic_pipeline_profile_id="semantic-pipeline-test.v1",
        semantic_authoritative=True,
        minimum_query_term_overlap=0,
        question_requirement_plan=plan,
    )
    if preserved is not None:
        return runner.run_preserved_semantic_answer(
            request, semantic_answer=preserved,
            semantic_evidence_id_by_alias={"E1": "source-leaf:semantic"},
        )
    return runner.run(request)


def _admit(result):
    bundle = fixture.admit_verified_answer(
        result=result,
        title="Synthetic manual",
        tenant_scope="public",
        access_scope=("public",),
        verified_at="2026-08-05T12:00:00Z",
        expires_at="2027-08-05T12:00:00Z",
        retention_policy=fixture.WikiRetentionPolicy(),
        answer_shape="source-grounded answer",
    )
    assert bundle.decision.status == fixture.WikiAdmissionStatus.accepted
    assert bundle.revision is not None
    return bundle.revision


@pytest.mark.parametrize("complete,admitted,missing_leaf", [
    (True, False, False), (True, True, False), (False, False, False), (True, True, True),
])
def test_reviewed_answer_discloses_only_actual_complete_scope_fallback(complete, admitted, missing_leaf):
    assessment_scopes = []
    result = _run(complete=complete, admitted=admitted, assessment_scopes=assessment_scopes, missing_leaf=missing_leaf)
    assert result.terminal_outcome.kind.value == "completed"
    expected_scope = (
        fixture.DocumentRetrievalScope.document_complete
        if complete and admitted and not missing_leaf else fixture.DocumentRetrievalScope.focused
    )
    assert assessment_scopes and set(assessment_scopes) == {expected_scope}
    assert result.question_requirement_plan.retrieval_scope == (
        fixture.DocumentRetrievalScope.document_complete if complete else fixture.DocumentRetrievalScope.focused
    )
    answer = result.semantic_answer
    assert answer is not None
    expected = (SCOPE_WARNING,) if complete and (not admitted or missing_leaf) else ()
    assert answer.evidence_limitations == expected
    assert answer.draft.limitations == ()
    assert tuple(_admit(result).limitations) == expected


def test_wiki_revision_retains_inherited_warning_without_model_repetition():
    result = _run(complete=False, admitted=False, warnings=(SOURCE_WARNING, SOURCE_WARNING))
    assert result.semantic_answer is not None
    assert result.semantic_answer.evidence_limitations == (SOURCE_WARNING,)
    assert result.semantic_answer.draft.limitations == ()
    assert _admit(result).limitations == [SOURCE_WARNING]


def test_scope_warning_does_not_discard_existing_warnings_at_cardinality_limit():
    warnings = tuple(f"Synthetic section {index} could not be checked." for index in range(100))
    result = _run(complete=True, admitted=False, warnings=warnings)
    assert result.terminal_outcome.kind.value == "completed"
    assert result.semantic_answer is not None
    assert result.semantic_answer.evidence_limitations[0] == SCOPE_WARNING
    joined = "\n".join(result.semantic_answer.evidence_limitations)
    assert SCOPE_WARNING in joined
    assert all(warning in joined for warning in warnings)
    assert len(result.semantic_answer.evidence_limitations) <= 100
    assert "\n".join(_admit(result).limitations) == joined


@pytest.mark.parametrize("admitted", [False, True])
def test_preserved_answer_uses_its_validated_scope_without_new_provider_envelope(admitted):
    original = _run(complete=True, admitted=admitted)
    assert original.semantic_answer is not None
    result = _run(complete=True, admitted=False, preserved=original.semantic_answer)
    assert result.terminal_outcome.kind.value == "completed"
    assert result.semantic_answer is not None
    assert result.semantic_answer.evidence_limitations == original.semantic_answer.evidence_limitations
    if admitted:
        assert "complete_document_scope_fallback" not in result.provider_diagnostics
    else:
        assert result.semantic_answer.evidence_limitations == (SCOPE_WARNING,)


@pytest.mark.parametrize("failure,expected", [
    (SemanticCancellationError("synthetic cancellation"), "cancelled"),
    (TimeoutError("synthetic answer timeout"), "timeout"),
    (fixture.SemanticProviderUnavailableError("synthetic unavailable"), "provider_unavailable"),
])
def test_scope_fallback_does_not_invent_an_answer_when_composition_fails(failure, expected):
    result = _run(complete=True, admitted=False, failure=failure)
    assert result.terminal_outcome.kind.value == expected
    assert result.semantic_answer is None
    assert result.terminal_outcome.answer_text is None
