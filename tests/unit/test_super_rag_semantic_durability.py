"""Frozen contracts for durable semantic execution and local effects."""

from __future__ import annotations

from pathlib import PurePosixPath

import pytest
from pydantic import ValidationError

from super_rag.semantic.durability import (
    ApplicationEffectEvent,
    ApplicationEffectKind,
    ApplicationEffectRecord,
    ApplicationEffectState,
    BudgetReservationState,
    DurableArtifactReference,
    DurableQuestionExecution,
    DurableQuestionExecutionState,
    DurableSemanticInvocation,
    InvocationState,
    SemanticBudgetReservation,
    SemanticInvocationEvent,
    SettlementKind,
    assert_application_effect_transition,
    assert_invocation_transition,
    make_application_effect_id,
    make_question_execution_id,
    make_semantic_invocation_id,
    make_semantic_slot_id,
)

DIGEST_A = f"sha256:{'a' * 64}"
DIGEST_B = f"sha256:{'b' * 64}"
DIGEST_C = f"sha256:{'c' * 64}"
STAMP = "2026-08-14T12:00:00Z"


def _artifact(name: str = "typed.json") -> DurableArtifactReference:
    return DurableArtifactReference(
        relative_path=f"state/semantic-results/{name}",
        content_digest=DIGEST_A,
        byte_count=12,
        schema_id="semantic-result.fixture.v1",
    )


def _question(**updates: object) -> DurableQuestionExecution:
    values: dict[str, object] = {
        "question_execution_id": make_question_execution_id("job:1", "message:1"),
        "job_id": "job:1",
        "message_id": "message:1",
        "session_id": "session:1",
        "submission_digest": DIGEST_A,
        "question_digest": DIGEST_B,
        "corpus_generation_id": "corpus-generation:one",
        "corpus_root_digest": DIGEST_C,
        "access_scope_digest": DIGEST_A,
        "application_profile_id": "ragi-application-codex-semantic-v2",
        "application_profile_digest": DIGEST_B,
        "semantic_profile_id": "ragi-codex-semantic-pipeline.v2",
        "semantic_profile_digest": DIGEST_C,
        "disclosure_authority_digest": DIGEST_A,
        "state": DurableQuestionExecutionState.prepared,
        "payload_retention_state": "retained",
        "revision": 0,
        "created_at": STAMP,
        "updated_at": STAMP,
    }
    values.update(updates)
    return DurableQuestionExecution.model_validate(values)


def _invocation(**updates: object) -> DurableSemanticInvocation:
    question_execution_id = make_question_execution_id("job:1", "message:1")
    slot_id = make_semantic_slot_id(question_execution_id, "question-plan/1", 1)
    values: dict[str, object] = {
        "semantic_slot_id": slot_id,
        "question_execution_id": question_execution_id,
        "logical_task_path": "question-plan/1",
        "provider_retry_ordinal": 1,
        "semantic_task_kind": "question_requirement_planner",
        "semantic_profile_id": "ragi-codex-semantic-pipeline.v2",
        "semantic_profile_digest": DIGEST_A,
        "task_binding_digest": DIGEST_B,
        "provider_identity_digest": DIGEST_C,
        "corpus_generation_id": "corpus-generation:one",
        "corpus_root_digest": DIGEST_A,
        "access_scope_digest": DIGEST_B,
        "disclosure_authority_digest": DIGEST_C,
        "disclosure_manifest_digest": DIGEST_A,
        "prompt_digest": DIGEST_B,
        "ordered_input_artifact_digests": (DIGEST_A, DIGEST_C),
        "output_schema_digest": DIGEST_C,
        "budget_reservation_id": "semantic-budget:one",
        "state": InvocationState.prepared,
        "revision": 0,
        "prepared_at": STAMP,
    }
    values["semantic_invocation_id"] = make_semantic_invocation_id(values)
    values.update(updates)
    return DurableSemanticInvocation.model_validate(values)


def _effect(**updates: object) -> ApplicationEffectRecord:
    question_execution_id = make_question_execution_id("job:1", "message:1")
    values: dict[str, object] = {
        "question_execution_id": question_execution_id,
        "effect_kind": ApplicationEffectKind.question_report,
        "effect_ordinal": 3,
        "critical": True,
        "payload": _artifact("prepublication.json"),
        "prerequisite_effect_digests": (DIGEST_B,),
        "state": ApplicationEffectState.prepared,
        "revision": 0,
        "created_at": STAMP,
        "updated_at": STAMP,
    }
    values["application_effect_id"] = make_application_effect_id(
        question_execution_id=question_execution_id,
        effect_kind=ApplicationEffectKind.question_report,
        effect_ordinal=3,
        payload_digest=DIGEST_A,
        prerequisite_effect_digests=(DIGEST_B,),
    )
    values.update(updates)
    return ApplicationEffectRecord.model_validate(values)


def test_question_execution_identity_is_stable_across_lease_attempts() -> None:
    execution = _question()
    assert execution.question_execution_id == make_question_execution_id(
        execution.job_id,
        execution.message_id,
    )
    assert execution.model_copy(update={"revision": 9}).question_execution_id == (
        execution.question_execution_id
    )
    with pytest.raises(ValidationError, match="question-execution identity"):
        _question(question_execution_id="question-execution:foreign")


def test_artifact_paths_are_confined_and_content_free() -> None:
    assert PurePosixPath(_artifact().relative_path).parts[0] == "state"
    for path in ("/tmp/result.json", "../result.json", "state/../result.json", ""):
        with pytest.raises(ValidationError, match="confined relative path"):
            DurableArtifactReference.model_validate(
                {**_artifact().model_dump(mode="json"), "relative_path": path}
            )


def test_invocation_identity_binds_every_immutable_input() -> None:
    invocation = _invocation()
    assert invocation.semantic_invocation_id == make_semantic_invocation_id(
        invocation.model_dump(mode="json")
    )
    changed = invocation.model_dump(mode="json")
    changed["prompt_digest"] = DIGEST_C
    with pytest.raises(ValidationError, match="semantic invocation identity"):
        DurableSemanticInvocation.model_validate(changed)


def test_slot_identity_is_stable_but_retry_ordinal_is_distinct() -> None:
    question_execution_id = make_question_execution_id("job:1", "message:1")
    first = make_semantic_slot_id(question_execution_id, "answer-draft/1", 1)
    second = make_semantic_slot_id(question_execution_id, "answer-draft/1", 2)
    assert first != second
    assert first == make_semantic_slot_id(
        question_execution_id,
        "answer-draft/1",
        1,
    )


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (InvocationState.prepared, InvocationState.admitted),
        (InvocationState.admitted, InvocationState.running),
        (InvocationState.running, InvocationState.output_received),
        (InvocationState.output_received, InvocationState.completed),
        (InvocationState.output_received, InvocationState.invalid),
        (InvocationState.output_received, InvocationState.failed),
        (InvocationState.running, InvocationState.external_execution_indeterminate),
    ],
)
def test_legal_invocation_transitions(before: InvocationState, after: InvocationState) -> None:
    assert_invocation_transition(before, after)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (InvocationState.prepared, InvocationState.completed),
        (InvocationState.admitted, InvocationState.completed),
        (InvocationState.running, InvocationState.completed),
        (InvocationState.running, InvocationState.invalid),
        (InvocationState.completed, InvocationState.running),
        (InvocationState.external_execution_indeterminate, InvocationState.running),
    ],
)
def test_illegal_invocation_transitions_fail_closed(
    before: InvocationState,
    after: InvocationState,
) -> None:
    with pytest.raises(ValueError, match="illegal semantic invocation transition"):
        assert_invocation_transition(before, after)


def test_only_completed_invocation_can_bind_a_typed_result() -> None:
    with pytest.raises(ValidationError, match="completed invocation"):
        _invocation(typed_result=_artifact())
    completed = _invocation(
        state=InvocationState.completed,
        revision=3,
        provider_dispatch_possible=True,
        provider_started_at=STAMP,
        provider_completed_at=STAMP,
        output_receipt=_artifact("received.jsonl"),
        typed_result=_artifact(),
        observed_input_tokens=10,
        observed_output_tokens=5,
    )
    assert completed.typed_result is not None


def test_indeterminate_invocation_cannot_claim_output_or_observed_usage() -> None:
    with pytest.raises(ValidationError, match="indeterminate invocation"):
        _invocation(
            state=InvocationState.external_execution_indeterminate,
            provider_dispatch_possible=True,
            typed_result=_artifact(),
        )


def test_event_digest_closes_sequence_and_transition() -> None:
    invocation = _invocation()
    event = SemanticInvocationEvent.create(
        semantic_invocation_id=invocation.semantic_invocation_id,
        sequence=1,
        previous_state=None,
        next_state=InvocationState.prepared,
        occurred_at=STAMP,
        reason_code="created",
        previous_event_digest=None,
    )
    assert event.event_digest.startswith("sha256:")
    with pytest.raises(ValidationError, match="event digest"):
        SemanticInvocationEvent.model_validate(
            {**event.model_dump(mode="json"), "event_digest": DIGEST_A}
        )


def test_application_effect_event_digest_closes_sequence_and_transition() -> None:
    effect = _effect()
    created = ApplicationEffectEvent.create(
        application_effect_id=effect.application_effect_id,
        sequence=1,
        previous_state=None,
        next_state=ApplicationEffectState.prepared,
        occurred_at=STAMP,
        reason_code="created",
        previous_event_digest=None,
    )
    applying = ApplicationEffectEvent.create(
        application_effect_id=effect.application_effect_id,
        sequence=2,
        previous_state=ApplicationEffectState.prepared,
        next_state=ApplicationEffectState.applying,
        occurred_at=STAMP,
        reason_code="applying",
        previous_event_digest=created.event_digest,
    )

    assert applying.previous_event_digest == created.event_digest
    with pytest.raises(ValidationError, match="application effect event digest"):
        ApplicationEffectEvent.model_validate(
            {**applying.model_dump(mode="json"), "event_digest": DIGEST_A}
        )


def test_budget_indeterminate_settlement_is_conservative_and_not_observed() -> None:
    reservation = SemanticBudgetReservation(
        reservation_id="semantic-budget:one",
        question_execution_id=make_question_execution_id("job:1", "message:1"),
        semantic_invocation_id=_invocation().semantic_invocation_id,
        state=BudgetReservationState.charged_indeterminate,
        reserved_calls=1,
        reserved_attempts=1,
        reserved_input_tokens=10_000,
        reserved_output_tokens=2_000,
        reserved_wall_time_ms=120_000,
        observed_calls=None,
        observed_input_tokens=None,
        observed_output_tokens=None,
        charged_calls=1,
        charged_input_tokens=10_000,
        charged_output_tokens=2_000,
        settlement_kind=SettlementKind.indeterminate_upper_bound,
        created_at=STAMP,
        updated_at=STAMP,
    )
    assert reservation.observed_input_tokens is None
    with pytest.raises(ValidationError, match="indeterminate budget"):
        SemanticBudgetReservation.model_validate(
            {**reservation.model_dump(mode="json"), "observed_calls": 1}
        )


def test_application_effect_identity_and_transitions_are_closed() -> None:
    question_execution_id = make_question_execution_id("job:1", "message:1")
    effect_id = make_application_effect_id(
        question_execution_id=question_execution_id,
        effect_kind=ApplicationEffectKind.question_report,
        effect_ordinal=3,
        payload_digest=DIGEST_A,
        prerequisite_effect_digests=(DIGEST_B,),
    )
    effect = ApplicationEffectRecord(
        application_effect_id=effect_id,
        question_execution_id=question_execution_id,
        effect_kind=ApplicationEffectKind.question_report,
        effect_ordinal=3,
        critical=True,
        payload=_artifact("prepublication.json"),
        prerequisite_effect_digests=(DIGEST_B,),
        state=ApplicationEffectState.prepared,
        revision=0,
        created_at=STAMP,
        updated_at=STAMP,
    )
    assert effect.application_effect_id == effect_id
    assert_application_effect_transition(
        ApplicationEffectState.prepared,
        ApplicationEffectState.applying,
    )
    assert_application_effect_transition(
        ApplicationEffectState.applying,
        ApplicationEffectState.applied,
    )
    with pytest.raises(ValueError, match="illegal application effect transition"):
        assert_application_effect_transition(
            ApplicationEffectState.applied,
            ApplicationEffectState.applying,
        )


def test_completed_question_requires_final_result_and_purged_payload_drops_refs() -> None:
    completed = _question(
        state=DurableQuestionExecutionState.completed,
        final_result_digest=DIGEST_B,
        revision=4,
    )
    assert completed.final_result_digest == DIGEST_B
    with pytest.raises(ValidationError, match="completed question execution"):
        _question(state=DurableQuestionExecutionState.completed)
    with pytest.raises(ValidationError, match="purged payload"):
        _question(
            payload_retention_state="purged_by_corpus_mutation",
            prepublication_artifact=_artifact("prepublication.json"),
        )
