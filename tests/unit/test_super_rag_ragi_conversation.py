"""Conversational context and resolution contracts for the RAGI chat boundary."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from pydantic import ValidationError

from super_rag.library.application_profiles import (
    SELECTED_LEARNED_HYBRID_APPLICATION_PROFILE_ID,
    application_runtime_profile_by_id,
    integrated_profile_for_application,
)
from super_rag.library.contracts import QuestionAnswerShortfall
from super_rag.library.provider import library_retrieval_profile_by_id
from super_rag.ragi.contracts import ChatMessageView, JobKind, JobRecord, JobState
from super_rag.ragi.conversation import (
    ConversationContextRole,
    ConversationContextSelection,
    ConversationRelationship,
    ConversationResolutionProposal,
    SemanticConversationResolver,
    SessionAnswerMemoryProjection,
    ValidatedConversationResolution,
    build_conversation_context,
    validate_conversation_resolution,
)
from super_rag.retrieval.answer_detail import AnswerDetailPreference
from super_rag.retrieval.contracts import (
    AnswerRequirement,
    CitationDecision,
    RequirementKind,
    TerminalOutcomeKind,
    canonical_digest,
    canonical_json_bytes,
    text_digest,
)
from super_rag.retrieval.contracts.requirements import QuestionRequirementPlan
from super_rag.semantic.contracts import (
    ModelExecutionIdentity,
    SemanticConversationResolutionProposal,
    SemanticDisclosureClass,
    SemanticLocality,
    SemanticProviderKind,
    SemanticTaskBinding,
    SemanticTaskKind,
)
from super_rag.semantic.profiles import semantic_pipeline_profile_by_id
from super_rag.semantic.runtime import (
    SemanticRuntime,
    SemanticRuntimeBudget,
    SemanticTaskRegistration,
)
from super_rag.semantic.testing import StubSemanticProvider, StubSemanticResponse
from tests.unit.test_super_rag_ragi_runtime import _runtime


def _message(
    ordinal: int,
    *,
    question: str,
    outcome: TerminalOutcomeKind | None,
    answer: str | None = None,
    user_message: str | None = None,
    state: JobState = JobState.completed,
) -> ChatMessageView:
    message_id = f"message:{ordinal}"
    return ChatMessageView(
        message_id=message_id,
        session_id="session:one",
        originating_body_id="knowledge-body:" + "a" * 32,
        originating_working_instance_id="knowledge-body-instance:" + "b" * 32,
        question=question,
        request_id=f"request:{ordinal}" if outcome is not None else None,
        job=JobRecord(
            job_id=f"job:chat:{ordinal}",
            kind=JobKind.chat,
            state=state,
            created_at=f"2026-08-28T12:00:0{ordinal}Z",
            updated_at=f"2026-08-28T12:00:0{ordinal}Z",
            attempt_count=1 if state == JobState.completed else 0,
            message_id=message_id,
            chat_outcome=outcome,
            result_id=f"question-run:{ordinal}" if outcome is not None else None,
        ),
        answer_text=answer,
        evidence_ids=((f"evidence:{ordinal}",) if answer is not None else ()),
        user_message=user_message,
        created_at=f"2026-08-28T12:00:0{ordinal}Z",
    )


def test_context_roles_separate_interpretation_from_factual_candidates() -> None:
    messages = (
        _message(
            1,
            question="Which treatments were compared?",
            outcome=TerminalOutcomeKind.completed,
            answer="Treatment A and treatment B were compared.",
        ),
        _message(
            2,
            question="Which population?",
            outcome=TerminalOutcomeKind.clarification_required,
            user_message="Which country or age group do you mean?",
        ),
        _message(
            3,
            question="Adults in the UK",
            outcome=None,
            state=JobState.queued,
        ),
    )

    selected = build_conversation_context(
        messages=messages,
        current_message_id="message:3",
        maximum_turns=6,
        maximum_characters=20_000,
    )

    assert [turn.binding.role for turn in selected.turns] == [
        ConversationContextRole.factual_candidate,
        ConversationContextRole.interpretation_only,
    ]
    assert selected.binding.predecessor_message_ids == ("message:1", "message:2")
    assert selected.binding.context_digest == selected.context_digest
    assert selected.turns[0].answer_text == "Treatment A and treatment B were compared."
    assert selected.turns[1].answer_text is None


def test_context_is_bounded_newest_first_then_presented_chronologically() -> None:
    messages = (
        *(
            _message(
                ordinal,
                question=f"Question {ordinal}",
                outcome=TerminalOutcomeKind.completed,
                answer=f"Answer {ordinal}",
            )
            for ordinal in range(1, 5)
        ),
        _message(5, question="What about the second one?", outcome=None, state=JobState.queued),
    )

    selected = build_conversation_context(
        messages=messages,
        current_message_id="message:5",
        maximum_turns=2,
        maximum_characters=20_000,
    )

    assert selected.binding.predecessor_message_ids == ("message:3", "message:4")
    assert selected.binding.truncated is True


def test_empty_context_requires_no_semantic_resolution() -> None:
    current = _message(1, question="A standalone question", outcome=None, state=JobState.queued)

    selected = build_conversation_context(
        messages=(current,),
        current_message_id=current.message_id,
        maximum_turns=6,
        maximum_characters=20_000,
    )

    assert selected.turns == ()
    assert selected.binding.predecessor_message_ids == ()
    assert selected.requires_resolution is False


def test_resolution_validator_rejects_unknown_or_interpretation_only_factual_reuse() -> None:
    messages = (
        _message(
            1,
            question="Which population?",
            outcome=TerminalOutcomeKind.clarification_required,
            user_message="Which country or age group do you mean?",
        ),
        _message(2, question="Adults in the UK", outcome=None, state=JobState.queued),
    )
    selected = build_conversation_context(
        messages=messages,
        current_message_id="message:2",
        maximum_turns=6,
        maximum_characters=20_000,
    )
    proposal = ConversationResolutionProposal.create(
        relationship=ConversationRelationship.repeat,
        resolved_question="Which population was studied among adults in the UK?",
        referenced_message_ids=("message:1",),
        factual_candidate_message_ids=("message:1",),
        clarification_question=None,
        reason_code="resolved_prior_clarification",
    )

    with pytest.raises(ValueError, match="factual candidate"):
        validate_conversation_resolution(
            raw_question="Adults in the UK",
            context=selected,
            proposal=proposal,
        )


def test_resolution_validator_binds_raw_resolved_and_context_digests() -> None:
    messages = (
        _message(
            1,
            question="Which treatments were compared?",
            outcome=TerminalOutcomeKind.completed,
            answer="Treatment A and treatment B were compared.",
        ),
        _message(2, question="Which one was cheaper?", outcome=None, state=JobState.queued),
    )
    selected = build_conversation_context(
        messages=messages,
        current_message_id="message:2",
        maximum_turns=6,
        maximum_characters=20_000,
    )
    proposal = ConversationResolutionProposal.create(
        relationship=ConversationRelationship.elaborate,
        resolved_question="Which of treatment A and treatment B was cheaper?",
        referenced_message_ids=("message:1",),
        factual_candidate_message_ids=("message:1",),
        clarification_question=None,
        reason_code="resolved_elliptical_comparison",
    )

    validated = validate_conversation_resolution(
        raw_question="Which one was cheaper?",
        context=selected,
        proposal=proposal,
    )

    assert validated.raw_question_digest == text_digest("Which one was cheaper?")
    assert validated.resolved_question_digest == text_digest(
        "Which of treatment A and treatment B was cheaper?"
    )
    assert validated.context_digest == selected.context_digest
    assert validated.factual_candidate_message_ids == ("message:1",)


def test_proposal_digest_prevents_mutation() -> None:
    proposal = ConversationResolutionProposal.create(
        relationship=ConversationRelationship.standalone,
        resolved_question="What is the reported follow-up duration?",
        referenced_message_ids=(),
        factual_candidate_message_ids=(),
        clarification_question=None,
        reason_code="standalone_question",
    )

    with pytest.raises(ValidationError, match="digest"):
        ConversationResolutionProposal.model_validate(
            {**proposal.model_dump(), "resolved_question": "A changed question"}
        )


def test_answer_memory_rejects_a_resealed_projection_with_changed_authority() -> None:
    original = {
        "schema_version": "ragi-session-answer-memory.v1",
        "message_id": "message:1",
        "session_id": "session:one",
        "report_run_id": "question-run:1",
        "request_id": "request:1",
        "terminal_outcome": "completed",
        "corpus_generation_id": "corpus:one",
        "body_id": None,
        "working_instance_id": None,
        "answer_digest": "sha256:" + "1" * 64,
        "evidence_ids_digest": "sha256:" + "2" * 64,
        "citation_bindings_digest": "sha256:" + "3" * 64,
        "limitations_digest": "sha256:" + "4" * 64,
        "shortfalls_digest": "sha256:" + "5" * 64,
        "release_checkpoint_digest": "sha256:" + "6" * 64,
        "wiki_revision_id": None,
        "partial_checkpoint_id": None,
        "semantic_profile_id": "semantic:test",
        "validity": "available",
        "invalidation_reason": None,
        "authority_digest": "sha256:" + "7" * 64,
    }
    resealed = {**original, "projection_digest": canonical_digest(original)}

    with pytest.raises(ValidationError, match="authority digest"):
        SessionAnswerMemoryProjection.model_validate(resealed)


def test_runtime_bypasses_resolver_for_first_question(tmp_path: Path) -> None:
    runtime, _manager, services = _runtime(tmp_path)

    def unexpected_resolution(**_kwargs: object) -> None:
        raise AssertionError("first question must not call the conversation resolver")

    services.resolve_conversation = unexpected_resolution  # type: ignore[attr-defined]
    session = runtime.create_session()
    runtime.submit_question(
        session.session_id,
        "Which treatments were compared?",
        idempotency_key="conversation:first",
    )

    completed = runtime.process_one(JobKind.chat)

    assert completed is not None and completed.state == JobState.completed
    assert services.questions[-1].question == "Which treatments were compared?"


def test_runtime_routes_second_question_through_validated_resolution(tmp_path: Path) -> None:
    runtime, _manager, services = _runtime(tmp_path)
    session = runtime.create_session()
    first = runtime.submit_question(
        session.session_id,
        "Which treatments were compared?",
        idempotency_key="conversation:first",
    )
    runtime.process_one(JobKind.chat)
    calls: list[str] = []

    def resolve_conversation(**kwargs: object) -> ValidatedConversationResolution:
        raw_question = str(kwargs["raw_question"])
        context = cast(ConversationContextSelection, kwargs["context"])
        assert context.binding.predecessor_message_ids == (first.message_id,)
        calls.append(raw_question)
        proposal = ConversationResolutionProposal.create(
            relationship=ConversationRelationship.elaborate,
            resolved_question="Which of the compared treatments was cheaper?",
            referenced_message_ids=(first.message_id,),
            factual_candidate_message_ids=(first.message_id,),
            clarification_question=None,
            reason_code="resolved_elliptical_comparison",
        )
        return validate_conversation_resolution(
            raw_question=raw_question,
            context=context,
            proposal=proposal,
        )

    services.resolve_conversation = resolve_conversation  # type: ignore[attr-defined]
    runtime.submit_question(
        session.session_id,
        "Which one was cheaper?",
        idempotency_key="conversation:follow-up",
    )

    completed = runtime.process_one(JobKind.chat)

    assert completed is not None and completed.state == JobState.completed
    assert calls == ["Which one was cheaper?"]
    assert services.questions[-1].question == "Which of the compared treatments was cheaper?"
    context_binding = runtime.database.get_conversation_context_binding(
        completed.message_id or ""
    )
    resolution_binding = runtime.database.get_conversation_resolution_binding(
        completed.message_id or ""
    )
    assert context_binding is not None
    assert context_binding.predecessor_message_ids == (first.message_id,)
    assert resolution_binding is not None
    assert resolution_binding.context_digest == context_binding.context_digest
    assert "Which one was cheaper?" not in resolution_binding.model_dump_json()
    assert "compared treatments" not in resolution_binding.model_dump_json()


def _semantic_conversation_runtime(
    proposal: SemanticConversationResolutionProposal,
) -> tuple[SemanticRuntime, StubSemanticProvider]:
    identity = ModelExecutionIdentity(
        provider=SemanticProviderKind.test_stub,
        requested_model_id="conversation-stub",
        locality=SemanticLocality.in_process_test,
        client_name="conversation-stub",
        client_revision="1",
        client_digest="sha256:" + "7" * 64,
    )
    provider = StubSemanticProvider(
        identity=identity,
        responses=(StubSemanticResponse(output_json=proposal.model_dump_json()),),
    )
    registration = SemanticTaskRegistration(
        binding=SemanticTaskBinding(
            task_kind=SemanticTaskKind.conversation_resolution,
            task_contract_version="ragi-conversation-resolution.v1",
            prompt_version="ragi-conversation-resolution-prompt.v1",
            output_schema_version="ragi-conversation-resolution.v1",
            maximum_input_chars=100_000,
            maximum_output_chars=20_000,
            timeout_seconds=30,
            maximum_retries=0,
            reasoning_effort="medium",
            disclosure_class=SemanticDisclosureClass.synthetic_test,
        ),
        output_model=SemanticConversationResolutionProposal,
    )
    return (
        SemanticRuntime(
            semantic_profile_id="ragi-conversation-test.v1",
            provider=provider,
            registrations=(registration,),
            budget=SemanticRuntimeBudget(
                maximum_attempts=1,
                maximum_completed_calls=1,
                maximum_failed_attempts=1,
                maximum_wall_seconds=60,
            ),
        ),
        provider,
    )


def test_semantic_resolver_labels_context_untrusted_and_returns_validated_result() -> None:
    messages = (
        _message(
            1,
            question="Which treatments were compared?",
            outcome=TerminalOutcomeKind.completed,
            answer="Treatment A and treatment B were compared.",
        ),
        _message(2, question="Which one was cheaper?", outcome=None, state=JobState.queued),
    )
    context = build_conversation_context(
        messages=messages,
        current_message_id="message:2",
        maximum_turns=6,
        maximum_characters=20_000,
    )
    runtime, provider = _semantic_conversation_runtime(
        SemanticConversationResolutionProposal(
            relationship="elaborate",
            resolved_question="Which of treatment A and treatment B was cheaper?",
            referenced_message_ids=("message:1",),
            factual_candidate_message_ids=("message:1",),
            reason_code="resolved_elliptical_comparison",
        )
    )

    resolved = SemanticConversationResolver(runtime).resolve(
        request_id="request:conversation",
        raw_question="Which one was cheaper?",
        context=context,
    )

    assert resolved.relationship == ConversationRelationship.elaborate
    assert resolved.context_digest == context.context_digest
    assert provider.invocation_count == 1
    assert "ADMITTED UNTRUSTED CONVERSATION DATA" in provider.prompts[0]
    assert "does not establish factual truth" in provider.prompts[0]


def test_semantic_resolver_rejects_model_reference_outside_admitted_context() -> None:
    messages = (
        _message(
            1,
            question="Which population?",
            outcome=TerminalOutcomeKind.clarification_required,
            user_message="Which country or age group do you mean?",
        ),
        _message(2, question="Adults in the UK", outcome=None, state=JobState.queued),
    )
    context = build_conversation_context(
        messages=messages,
        current_message_id="message:2",
        maximum_turns=6,
        maximum_characters=20_000,
    )
    runtime, _provider = _semantic_conversation_runtime(
        SemanticConversationResolutionProposal(
            relationship="clarify",
            resolved_question="Adults in the UK",
            referenced_message_ids=("message:outside",),
            factual_candidate_message_ids=(),
            clarification_question="Which earlier question does this answer?",
            reason_code="ambiguous_referent",
        )
    )

    with pytest.raises(ValueError, match="unknown predecessor"):
        SemanticConversationResolver(runtime).resolve(
            request_id="request:invalid-conversation",
            raw_question="Adults in the UK",
            context=context,
        )


@pytest.mark.parametrize(
    "earlier, current, transferred",
    [
        (None, False, False), (None, True, False), (False, True, False),
        (True, False, False), (False, False, False), (True, True, False),
        (None, True, True), (False, True, True), (True, False, True),
    ],
)
def test_runtime_reuses_authenticated_complete_answer_for_exact_repeat(
    tmp_path: Path, earlier: bool | None, current: bool, transferred: bool,
) -> None:
    from super_rag.wiki.contracts import current_answer_semantics_compatibility

    runtime, _manager, services = _runtime(tmp_path)
    if earlier is not None:
        services.answer_semantics_compatibility = current_answer_semantics_compatibility(
            logical_body_id="knowledge-body:legacy-development",
            effective_answer_shape="source-grounded answer",
            effective_answer_detail="standard",
            linked_answer_review=earlier,
        )
    services.release_checkpoint_digest = "sha256:" + "c" * 64
    session = runtime.create_session()
    first = runtime.submit_question(
        session.session_id,
        "Which treatments were compared?",
        idempotency_key="conversation:reuse:first",
    )
    first_completed = runtime.process_one(JobKind.chat)
    assert first_completed is not None and first_completed.result_id is not None
    first_message = runtime.database.get_message(first.message_id)
    if transferred:
        services.answer_semantics_compatibility = current_answer_semantics_compatibility(
            logical_body_id="knowledge-body:legacy-development",
            effective_answer_shape="source-grounded answer",
            effective_answer_detail="standard",
            linked_answer_review=current,
        )
    authority = services.answer_question(
        services.questions[0],
        session_id=session.session_id,
        run_id=first_completed.result_id,
    )
    services.questions.pop()
    runtime.store.write_question_report(authority.run_id, canonical_json_bytes(authority))
    if not transferred:
        with runtime.database.connect() as connection:
            connection.execute(
                "DELETE FROM session_answer_memory WHERE message_id = ?",
                (first.message_id,),
            )

    def resolve_repeat(**kwargs: object) -> ValidatedConversationResolution:
        context = cast(ConversationContextSelection, kwargs["context"])
        proposal = ConversationResolutionProposal.create(
            relationship=ConversationRelationship.repeat,
            resolved_question=first_message.question,
            referenced_message_ids=(first.message_id,),
            factual_candidate_message_ids=(first.message_id,),
            clarification_question=None,
            reason_code="exact_repeat_requested",
        )
        return validate_conversation_resolution(
            raw_question=str(kwargs["raw_question"]),
            context=context,
            proposal=proposal,
        )

    services.resolve_conversation = resolve_repeat  # type: ignore[attr-defined]
    if current:
        services.application = SimpleNamespace(writer_input_policy="approved-claims.v5-linked")
    second = runtime.submit_question(
        session.session_id,
        "Can you repeat that answer?",
        idempotency_key="conversation:reuse:second",
    )
    completed = runtime.process_one(JobKind.chat)

    assert completed is not None and completed.state == JobState.completed
    repeated = runtime.database.get_message(second.message_id)
    if bool(earlier) != current:
        assert len(services.questions) == 2
        assert not repeated.full_corpus_search_avoided
        assert repeated.conversation_reuse_route != "complete_repeat"
        return
    assert len(services.questions) == 1
    assert repeated.answer_text == first_message.answer_text
    assert repeated.conversation_reuse_route == "complete_repeat"
    assert repeated.full_corpus_search_avoided is True
    decision = runtime.database.get_conversational_reuse_decision(second.message_id)
    assert decision is not None and decision.direct_prose_reuse is True
    assert runtime.database.get_session_answer_memory(first.message_id) is not None


def test_runtime_returns_clarification_without_retrieval_when_referent_is_ambiguous(
    tmp_path: Path,
) -> None:
    runtime, _manager, services = _runtime(tmp_path)
    session = runtime.create_session()
    first = runtime.submit_question(
        session.session_id,
        "Compare treatment A with treatment B.",
        idempotency_key="conversation:clarify:first",
    )
    runtime.process_one(JobKind.chat)

    def resolve_ambiguity(**kwargs: object) -> ValidatedConversationResolution:
        context = cast(ConversationContextSelection, kwargs["context"])
        return validate_conversation_resolution(
            raw_question=str(kwargs["raw_question"]),
            context=context,
            proposal=ConversationResolutionProposal.create(
                relationship=ConversationRelationship.clarify,
                resolved_question="Explain one of the two compared treatments.",
                referenced_message_ids=(first.message_id,),
                factual_candidate_message_ids=(),
                clarification_question="Do you mean treatment A or treatment B?",
                reason_code="ambiguous_referent",
            ),
        )

    services.resolve_conversation = resolve_ambiguity  # type: ignore[attr-defined]
    second = runtime.submit_question(
        session.session_id,
        "Explain that one.",
        idempotency_key="conversation:clarify:second",
    )
    completed = runtime.process_one(JobKind.chat)

    assert completed is not None
    assert completed.chat_outcome == TerminalOutcomeKind.clarification_required
    assert len(services.questions) == 1
    clarified = runtime.database.get_message(second.message_id)
    assert clarified.user_message == "Do you mean treatment A or treatment B?"
    assert clarified.conversation_reuse_route == "clarification_required"


@pytest.mark.parametrize("omitted", [False, True, "stale_recovery"])
def test_runtime_reuses_authenticated_partial_answer_without_losing_limitations(
    tmp_path: Path, omitted: bool | str,
) -> None:
    runtime, _manager, services = _runtime(tmp_path)
    application_profile = application_runtime_profile_by_id(
        SELECTED_LEARNED_HYBRID_APPLICATION_PROFILE_ID
    )
    services.application = SimpleNamespace(
        semantic_pipeline_profile=semantic_pipeline_profile_by_id(
            application_profile.semantic_pipeline_profile_id
        ),
        integrated_profile=integrated_profile_for_application(application_profile),
        retrieval_profile=library_retrieval_profile_by_id(
            application_profile.retrieval_profile_id
        ),
        library_namespace="conversation-partial-fixture",
        application_runtime_profile_id=application_profile.profile_id,
        application_runtime_profile_digest=application_profile.profile_digest,
    )
    question = "Explain the supported mechanism and its remaining limitation."
    contract_digest = canonical_digest({"contract": question})
    review_digest = canonical_digest({"review": question})
    services.question_requirement_plan = QuestionRequirementPlan(
        plan_id="plan:conversation-partial",
        query_digest=text_digest(question),
        answer_shape="Explain the supported mechanism and limitation.",
        requirements=[
            AnswerRequirement(
                requirement_id="requirement:mechanism",
                kind=RequirementKind.requested_item,
                query_anchor="mechanism",
                requested_value="Supported mechanism",
                slot=1,
                citation_decision=CitationDecision.required,
            ),
            AnswerRequirement(
                requirement_id="requirement:limitation",
                kind=RequirementKind.requested_item,
                query_anchor="limitation",
                requested_value="Remaining limitation",
                slot=2,
                citation_decision=CitationDecision.required,
            ),
        ],
        planner_version="conversation-fixture-planner.v1",
        proposal_version="conversation-fixture-proposal.v1",
        answer_contract_version="conversation-fixture-contract.v1",
        answer_contract_digest=contract_digest,
        answer_contract_review_digest=review_digest,
        requested_answer_detail=AnswerDetailPreference.expanded,
        effective_answer_detail=AnswerDetailPreference.expanded,
        answer_detail_policy_id="conversation-fixture-detail.v1",
    )
    services.terminal_outcome = TerminalOutcomeKind.partial_answer
    services.answer_text = "The mechanism is supported, but the limitation is unresolved."
    services.clean_answer_unit = services.answer_text
    services.user_message = "The source does not fully resolve the limitation."
    services.limitations = (
        ("The first batch was produced in June.", services.user_message)
        if omitted else (services.user_message,)
    )
    services.release_checkpoint_digest = canonical_digest({"release": question})
    services.answer_shortfalls = (
        QuestionAnswerShortfall(
            shortfall_id="shortfall:sha256:" + "a" * 64,
            category="missing_detail",
            requirement_aliases=("R2",),
            message="The limitation remains unresolved.",
            recoverable=True,
            origin_task="usefulness_review",
            validated_action="publish_partial",
            evidence_pack_digest=canonical_digest({"evidence": question}),
            answer_contract_digest=contract_digest,
            visibility="evidence",
        ),
    )
    if omitted == "stale_recovery":
        from super_rag.retrieval.semantic_answer_slice import (
            CheckpointRecoveryAction,
            CheckpointRecoveryDecision,
            CheckpointRecoveryFailureCategory,
            CheckpointRecoveryReason,
            CheckpointRecoveryStage,
        )

        services.checkpoint_recovery_decision = CheckpointRecoveryDecision.create(
            failing_stage=CheckpointRecoveryStage.corrective_retrieval,
            failure_category=CheckpointRecoveryFailureCategory.corrective_retrieval_failed,
            checkpoint_digest=services.release_checkpoint_digest,
            action=CheckpointRecoveryAction.return_supported_partial,
            reason_codes=(CheckpointRecoveryReason.corrective_retrieval_failed,),
            missing_requirement_aliases=("R2",),
            limitations=services.limitations,
        )
    elif omitted:
        services.answer_shortfalls += (QuestionAnswerShortfall(
            shortfall_id="shortfall:sha256:" + "b" * 64, category="unit_rejected",
            answer_unit_indexes=(1,), message="The date could not be verified.",
            recoverable=True, origin_task="factual_review", validated_action="omit_unit",
            evidence_pack_digest=canonical_digest({"evidence": question}),
            answer_contract_digest=contract_digest, visibility="processing",
        ),)
    session = runtime.create_session()
    first = runtime.submit_question(
        session.session_id,
        question,
        idempotency_key="conversation:partial:first",
        answer_detail=AnswerDetailPreference.expanded,
    )
    first_completed = runtime.process_one(JobKind.chat)
    assert first_completed is not None and first_completed.result_id is not None
    first_message = runtime.database.get_message(first.message_id)
    assert first_message.partial_continuation_checkpoint_id is not None
    authority = services.answer_question(
        services.questions[0],
        session_id=session.session_id,
        run_id=first_completed.result_id,
    )
    services.questions.pop()
    runtime.store.write_question_report(authority.run_id, canonical_json_bytes(authority))

    def resolve_repeat(**kwargs: object) -> ValidatedConversationResolution:
        context = cast(ConversationContextSelection, kwargs["context"])
        return validate_conversation_resolution(
            raw_question=str(kwargs["raw_question"]),
            context=context,
            proposal=ConversationResolutionProposal.create(
                relationship=ConversationRelationship.repeat,
                resolved_question=question,
                referenced_message_ids=(first.message_id,),
                factual_candidate_message_ids=(first.message_id,),
                clarification_question=None,
                reason_code="exact_partial_repeat_requested",
            ),
        )

    services.resolve_conversation = resolve_repeat  # type: ignore[attr-defined]
    if omitted:
        assert "June" in first_message.limitations[0]
        services.limitations = (services.user_message,)
        services.checkpoint_recovery_decision = None
        services.answer_shortfalls = services.answer_shortfalls[:1]
    second = runtime.submit_question(
        session.session_id,
        "Please repeat that partial answer.",
        idempotency_key="conversation:partial:second",
        answer_detail=AnswerDetailPreference.expanded,
    )
    completed = runtime.process_one(JobKind.chat)

    assert completed is not None
    assert completed.chat_outcome == TerminalOutcomeKind.partial_answer
    repeated = runtime.database.get_message(second.message_id)
    if omitted:
        assert len(services.questions) == 2
        assert repeated.conversation_reuse_route != "partial_repeat"
        assert repeated.limitations == (services.user_message,)
        assert "June" in runtime.database.get_message(first.message_id).limitations[0]
        return
    assert len(services.questions) == 1
    assert repeated.answer_text == first_message.answer_text
    assert repeated.user_message == first_message.user_message
    assert repeated.limitations == first_message.limitations
    assert repeated.answer_shortfalls == first_message.answer_shortfalls
    assert repeated.conversation_reuse_route == "partial_repeat"
