"""Serial durable-ledger tests for semantic invocations and application effects."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from super_rag.ragi.contracts import (
    ChatMessageView,
    ChatSessionView,
    JobKind,
    JobRecord,
    JobState,
)
from super_rag.ragi.database import RagiDatabase, StateConflictError
from super_rag.ragi.durable_publication import (
    DurablePublicationCoordinator,
    DurablePublicationReconciliationError,
)
from super_rag.ragi.durable_semantic import (
    DurableExternalExecutionIndeterminateError,
    DurableReplayBlockedError,
    DurableSemanticAttemptRunner,
)
from super_rag.ragi.invocation_ledger import (
    DurableFigureImageLimitError,
    DurableInvocationLedger,
    DurableSlotConflictError,
    DurableStateConflictError,
)
from super_rag.ragi.protected_artifacts import ProtectedArtifactStore
from super_rag.retrieval.contracts import TerminalOutcomeKind
from super_rag.retrieval.referenced_figure_reading import (
    referenced_figure_image_task_id,
    referenced_figure_reading_prompt,
    referenced_figure_reading_registration,
)
from super_rag.runtime.progress import (
    QuestionProgressStage,
    QuestionProgressStatus,
    QuestionProgressUpdate,
)
from super_rag.semantic.contracts import (
    ModelExecutionIdentity,
    SemanticDisclosureClass,
    SemanticLocality,
    SemanticProviderKind,
    SemanticTaskBinding,
    SemanticTaskKind,
)
from super_rag.semantic.durability import (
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
    SettlementKind,
    make_application_effect_id,
    make_question_execution_id,
    make_semantic_invocation_id,
    make_semantic_slot_id,
)
from super_rag.semantic.profiles import (
    CODEX_SEMANTIC_PROFILE_V80,
    semantic_task_registrations,
)
from super_rag.semantic.providers import (
    SemanticProviderLifecycle,
    SemanticProviderReadiness,
    SemanticProviderResponse,
    SemanticProviderUsage,
)
from super_rag.semantic.runtime import (
    SemanticFigureCallStage,
    SemanticFigureCallStatus,
    SemanticFigureSourceBinding,
    SemanticInvocation,
    SemanticPreDispatchRejectedError,
    SemanticRuntime,
    SemanticRuntimeBudget,
    bind_semantic_source_disclosures,
)

DIGEST_A = f"sha256:{'a' * 64}"
DIGEST_B = f"sha256:{'b' * 64}"
DIGEST_C = f"sha256:{'c' * 64}"
STAMP = "2026-08-14T12:00:00Z"


class _DurableProvider:
    def __init__(
        self,
        *,
        fail_after_dispatch: bool = False,
        fail_after_output: bool = False,
        output_exit_code: int = 0,
    ) -> None:
        self._identity = ModelExecutionIdentity(
            provider=SemanticProviderKind.test_stub,
            requested_model_id="durable-stub",
            locality=SemanticLocality.in_process_test,
            client_name="durable-test",
            client_revision="1",
            client_digest=DIGEST_A,
        )
        self.fail_after_dispatch = fail_after_dispatch
        self.fail_after_output = fail_after_output
        self.output_exit_code = output_exit_code
        self.dispatch_count = 0
        self.recovery_count = 0

    @property
    def identity(self) -> ModelExecutionIdentity:
        return self._identity

    def preflight(self) -> SemanticProviderReadiness:
        return SemanticProviderReadiness(ready=True, execution_identity=self.identity)

    def invoke(
        self,
        *,
        prompt: str,
        output_schema: dict[str, Any],
        binding: SemanticTaskBinding,
        cancellation: threading.Event,
    ) -> SemanticProviderResponse:
        raise AssertionError("durable runner must use the lifecycle provider boundary")

    def invoke_durable(
        self,
        *,
        prompt: str,
        output_schema: dict[str, Any],
        binding: SemanticTaskBinding,
        cancellation: threading.Event,
        lifecycle: SemanticProviderLifecycle,
    ) -> SemanticProviderResponse:
        lifecycle.before_dispatch()
        self.dispatch_count += 1
        if self.fail_after_dispatch:
            raise RuntimeError("synthetic provider crash")
        raw = b'{"type":"turn.completed"}\n'
        lifecycle.output_received(raw, exit_code=self.output_exit_code)
        if self.fail_after_output:
            raise ValueError("synthetic complete output is invalid")
        return SemanticProviderResponse(
            output_json='{"answer":"grounded"}',
            usage=SemanticProviderUsage(input_tokens=10, output_tokens=4),
        )

    def recover_durable_output(
        self,
        *,
        payload: bytes,
        exit_code: int,
    ) -> SemanticProviderResponse:
        assert payload == b'{"type":"turn.completed"}\n'
        assert exit_code == 0
        self.recovery_count += 1
        return SemanticProviderResponse(
            output_json='{"answer":"grounded"}',
            usage=SemanticProviderUsage(input_tokens=10, output_tokens=4),
        )


class _DurableImageProvider:
    def __init__(self, *, output_json: str | None = None) -> None:
        self._identity = ModelExecutionIdentity(
            provider=SemanticProviderKind.codex_cli,
            requested_model_id="gpt-6-sol",
            locality=SemanticLocality.service_backed,
            client_name="codex-cli-test",
            client_revision="durable-image-test",
            client_digest=DIGEST_A,
            reasoning_effort="high",
        )
        self.dispatch_count = 0
        self.output_json = output_json or json.dumps(
            {
                "schema_version": "referenced-figure-reading-response.v2",
                "readability": "readable",
                "question_relevance": "relevant",
                "supported_observations": [
                    {
                        "panel_label": None,
                        "category_label": "Region A",
                        "series_label": "Waste",
                        "measure_label": "Methane emissions",
                        "value_text": "7.4",
                        "unit_text": "Mt",
                        "period_text": "2017",
                        "qualifiers": [],
                    }
                ],
                "uncertainty": "none",
                "uncertainty_notes": [],
            }
        )

    @property
    def identity(self) -> ModelExecutionIdentity:
        return self._identity

    def preflight(self) -> SemanticProviderReadiness:
        return SemanticProviderReadiness(ready=True, execution_identity=self.identity)

    def invoke(
        self,
        *,
        prompt: str,
        output_schema: dict[str, Any],
        binding: SemanticTaskBinding,
        cancellation: threading.Event,
    ) -> SemanticProviderResponse:
        raise AssertionError("durable image runtime must use the lifecycle provider boundary")

    def invoke_durable_with_image(
        self,
        *,
        prompt: str,
        output_schema: dict[str, Any],
        binding: SemanticTaskBinding,
        cancellation: threading.Event,
        lifecycle: SemanticProviderLifecycle,
        image_path: Path,
        image_sha256: str,
    ) -> SemanticProviderResponse:
        lifecycle.before_dispatch()
        self.dispatch_count += 1
        lifecycle.output_received(b'{"type":"turn.completed"}\n', exit_code=0)
        return SemanticProviderResponse(
            output_json=self.output_json,
            usage=SemanticProviderUsage(input_tokens=20, output_tokens=12),
        )

def _binding() -> SemanticTaskBinding:
    return SemanticTaskBinding(
        task_kind=SemanticTaskKind.answer_draft,
        task_contract_version="answer-draft.test.v1",
        prompt_version="answer-draft-prompt.test.v1",
        output_schema_version="answer-draft-schema.test.v1",
        maximum_input_chars=10_000,
        maximum_output_chars=10_000,
        timeout_seconds=10,
        initial_input_tokens=100,
        initial_output_tokens=50,
        disclosure_class=SemanticDisclosureClass.synthetic_test,
    )


def _artifact(name: str, *, digest: str = DIGEST_A) -> DurableArtifactReference:
    return DurableArtifactReference(
        relative_path=f"state/semantic-results/{name}",
        content_digest=digest,
        byte_count=12,
        schema_id="semantic-result.fixture.v1",
    )


def _database_and_execution(
    tmp_path: Path,
) -> tuple[RagiDatabase, DurableInvocationLedger, DurableQuestionExecution]:
    database = RagiDatabase(tmp_path / "library")
    database.initialize()
    session = ChatSessionView(
        session_id="session:one",
        created_at=STAMP,
        updated_at=STAMP,
    )
    database.create_session(session)
    job = JobRecord(
        job_id="job:chat:one",
        kind=JobKind.chat,
        state=JobState.queued,
        created_at=STAMP,
        updated_at=STAMP,
        attempt_count=0,
        message_id="message:one",
    )
    database.create_chat_submission(
        ChatMessageView(
            message_id="message:one",
            session_id=session.session_id,
            question="What is durable execution?",
            job=job,
            created_at=STAMP,
        )
    )
    execution = DurableQuestionExecution(
        question_execution_id=make_question_execution_id(
            job.job_id,
            job.message_id,
        ),
        job_id=job.job_id,
        message_id=job.message_id,
        session_id=session.session_id,
        submission_digest=DIGEST_A,
        question_digest=DIGEST_B,
        corpus_generation_id="corpus-generation:one",
        corpus_root_digest=DIGEST_C,
        access_scope_digest=DIGEST_A,
        application_profile_id="ragi-application-codex-semantic-v2",
        application_profile_digest=DIGEST_B,
        semantic_profile_id="ragi-codex-semantic-pipeline.v2",
        semantic_profile_digest=DIGEST_C,
        disclosure_authority_digest=DIGEST_A,
        state=DurableQuestionExecutionState.prepared,
        payload_retention_state="retained",
        revision=0,
        created_at=STAMP,
        updated_at=STAMP,
    )
    ledger = DurableInvocationLedger(database)
    ledger.bind_question_execution(execution)
    return database, ledger, execution


def _durable_v81_runtime(
    *,
    execution: DurableQuestionExecution,
    ledger: DurableInvocationLedger,
    artifacts: ProtectedArtifactStore,
    provider: _DurableImageProvider,
    maximum_figure_images_per_request: int = 3,
) -> SemanticRuntime:
    return SemanticRuntime(
        semantic_profile_id="ragi-codex-semantic-pipeline.v81",
        provider=provider,
        registrations=(referenced_figure_reading_registration(),),
        budget=SemanticRuntimeBudget(maximum_attempts=20, maximum_completed_calls=20),
        durable_attempt_runner=DurableSemanticAttemptRunner(
            question_execution=execution,
            ledger=ledger,
            artifacts=artifacts,
            semantic_profile_id="ragi-codex-semantic-pipeline.v81",
            semantic_profile_digest=DIGEST_C,
        ),
        authorized_figure_document_raw_digests=frozenset({DIGEST_B}),
        maximum_figure_images_per_request=maximum_figure_images_per_request,
    )


def _durable_v80_runtime(
    *,
    execution: DurableQuestionExecution,
    ledger: DurableInvocationLedger,
    artifacts: ProtectedArtifactStore,
    provider: _DurableImageProvider,
) -> SemanticRuntime:
    return SemanticRuntime(
        semantic_profile_id=CODEX_SEMANTIC_PROFILE_V80.profile_id,
        provider=provider,
        registrations=semantic_task_registrations(CODEX_SEMANTIC_PROFILE_V80),
        budget=SemanticRuntimeBudget(maximum_attempts=20, maximum_completed_calls=20),
        durable_attempt_runner=DurableSemanticAttemptRunner(
            question_execution=execution,
            ledger=ledger,
            artifacts=artifacts,
            semantic_profile_id=CODEX_SEMANTIC_PROFILE_V80.profile_id,
            semantic_profile_digest=DIGEST_C,
        ),
        authorized_figure_document_raw_digests=frozenset({DIGEST_B}),
    )


def _durable_v81_figure_invocation(
    *,
    tmp_path: Path,
    ordinal: int,
    request_id: str,
    stage: SemanticFigureCallStage,
    caption_evidence_id: str | None = None,
) -> SemanticInvocation:
    image_path = tmp_path / f"durable-figure-{ordinal}.png"
    image_payload = b"\x89PNG\r\n\x1a\n" + f"durable-figure-{ordinal}".encode()
    image_path.write_bytes(image_payload)
    image_sha256 = "sha256:" + hashlib.sha256(image_payload).hexdigest()
    caption = f"Figure {ordinal}. Methane emissions by region and sector in 2017."
    prompt = referenced_figure_reading_prompt(
        question="What methane value is shown by region and sector in 2017?",
        caption=caption,
    )
    source_artifact_id = caption_evidence_id or f"source-leaf:caption-{ordinal}"
    caption_json = json.dumps(caption, ensure_ascii=False)
    caption_field = prompt.index('"source_caption":')
    disclosures = bind_semantic_source_disclosures(
        prompt=prompt,
        sources=(
            (
                "document:gma",
                source_artifact_id,
                "evidence_text",
                caption,
                caption_json,
            ),
        ),
        search_start=caption_field + len('"source_caption":'),
    )
    return SemanticInvocation(
        request_id=request_id,
        task_id=referenced_figure_image_task_id(image_sha256),
        task_kind=SemanticTaskKind.figure_interpretation,
        prompt=prompt,
        input_artifact_digests=(image_sha256,),
        image_path=image_path,
        image_sha256=image_sha256,
        figure_document_raw_digest=DIGEST_B,
        figure_source_binding=SemanticFigureSourceBinding(
            generation_id="generation:pilot",
            document_id="document:gma",
            document_raw_digest=DIGEST_B,
            figure_element_id=f"figure:{ordinal}",
            caption_element_id=f"caption:{ordinal}",
            caption_evidence_id=source_artifact_id,
            image_sha256=image_sha256,
            asset_id="marker-figure-" + image_sha256.removeprefix("sha256:"),
        ),
        figure_call_stage=stage,
        source_disclosures=disclosures,
    )


def _invocation(
    execution: DurableQuestionExecution,
    **updates: object,
) -> DurableSemanticInvocation:
    slot_id = make_semantic_slot_id(
        execution.question_execution_id,
        "question-plan/1",
        1,
    )
    values: dict[str, object] = {
        "semantic_slot_id": slot_id,
        "question_execution_id": execution.question_execution_id,
        "logical_task_path": "question-plan/1",
        "provider_retry_ordinal": 1,
        "semantic_task_kind": "question_requirement_planner",
        "semantic_profile_id": execution.semantic_profile_id,
        "semantic_profile_digest": execution.semantic_profile_digest,
        "task_binding_digest": DIGEST_A,
        "provider_identity_digest": DIGEST_B,
        "corpus_generation_id": execution.corpus_generation_id,
        "corpus_root_digest": execution.corpus_root_digest,
        "access_scope_digest": execution.access_scope_digest,
        "disclosure_authority_digest": execution.disclosure_authority_digest,
        "disclosure_manifest_digest": DIGEST_C,
        "prompt_digest": DIGEST_A,
        "ordered_input_artifact_digests": (DIGEST_B,),
        "output_schema_digest": DIGEST_C,
        "budget_reservation_id": "semantic-budget:one",
        "state": InvocationState.prepared,
        "revision": 0,
        "prepared_at": STAMP,
    }
    values["semantic_invocation_id"] = make_semantic_invocation_id(values)
    values.update(updates)
    return DurableSemanticInvocation.model_validate(values)


def _budget(
    execution: DurableQuestionExecution,
    invocation: DurableSemanticInvocation,
) -> SemanticBudgetReservation:
    return SemanticBudgetReservation(
        reservation_id=invocation.budget_reservation_id,
        question_execution_id=execution.question_execution_id,
        semantic_invocation_id=invocation.semantic_invocation_id,
        state=BudgetReservationState.reserved,
        reserved_calls=1,
        reserved_attempts=1,
        reserved_input_tokens=10_000,
        reserved_output_tokens=2_000,
        reserved_wall_time_ms=120_000,
        charged_calls=0,
        charged_input_tokens=0,
        charged_output_tokens=0,
        created_at=STAMP,
        updated_at=STAMP,
    )


def _replace_invocation(
    invocation: DurableSemanticInvocation,
    **updates: object,
) -> DurableSemanticInvocation:
    return DurableSemanticInvocation.model_validate(
        {**invocation.model_dump(mode="json"), **updates}
    )


def _effect(execution: DurableQuestionExecution) -> ApplicationEffectRecord:
    payload = _artifact("prepublication.json")
    effect_id = make_application_effect_id(
        question_execution_id=execution.question_execution_id,
        effect_kind=ApplicationEffectKind.question_report,
        effect_ordinal=1,
        payload_digest=payload.content_digest,
        prerequisite_effect_digests=(),
    )
    return ApplicationEffectRecord(
        application_effect_id=effect_id,
        question_execution_id=execution.question_execution_id,
        effect_kind=ApplicationEffectKind.question_report,
        effect_ordinal=1,
        critical=True,
        payload=payload,
        state=ApplicationEffectState.prepared,
        revision=0,
        created_at=STAMP,
        updated_at=STAMP,
    )


def _running_chat(
    database: RagiDatabase,
) -> tuple[JobRecord, ChatMessageView]:
    leased = database.claim_next_job(
        JobKind.chat,
        owner="worker:atomic-finalization",
        now="2026-08-14T12:00:01Z",
        lease_expires_at="2026-08-14T12:05:01Z",
    )
    assert leased is not None
    running = JobRecord.model_validate(
        leased.model_copy(
            update={
                "state": JobState.running,
                "updated_at": "2026-08-14T12:00:02Z",
            }
        ).model_dump()
    )
    database.replace_job(
        running,
        expected_state=JobState.leased,
        event_type="running",
    )
    message = database.get_message(running.message_id or "")
    running_message = ChatMessageView.model_validate(
        message.model_copy(update={"job": running}).model_dump()
    )
    database.replace_message(running_message)
    return running, running_message


def _applying_chat_effect(
    ledger: DurableInvocationLedger,
    execution: DurableQuestionExecution,
) -> ApplicationEffectRecord:
    payload = _artifact("chat-finalization.json")
    effect_id = make_application_effect_id(
        question_execution_id=execution.question_execution_id,
        effect_kind=ApplicationEffectKind.chat_finalization,
        effect_ordinal=1,
        payload_digest=payload.content_digest,
        prerequisite_effect_digests=(),
    )
    prepared = ApplicationEffectRecord(
        application_effect_id=effect_id,
        question_execution_id=execution.question_execution_id,
        effect_kind=ApplicationEffectKind.chat_finalization,
        effect_ordinal=1,
        critical=True,
        payload=payload,
        state=ApplicationEffectState.prepared,
        revision=0,
        created_at=STAMP,
        updated_at=STAMP,
    )
    ledger.prepare_application_effect(prepared)
    applying = ApplicationEffectRecord.model_validate(
        {
            **prepared.model_dump(mode="json"),
            "state": ApplicationEffectState.applying,
            "revision": 1,
            "updated_at": "2026-08-14T12:00:02Z",
        }
    )
    ledger.transition_application_effect(
        applying,
        expected_state=ApplicationEffectState.prepared,
        expected_revision=0,
        occurred_at=applying.updated_at,
        reason_code="atomic_chat_finalization_started",
    )
    return applying


def _stop_at_crash_boundary(process, ready: Path, boundary: str) -> None:
    # Start a fresh interpreter so the test never inherits a lock from a
    # running server thread. Even a failed readiness check must reap the child.
    process.start()
    try:
        deadline = time.monotonic() + 30
        while process.is_alive() and time.monotonic() < deadline:
            if ready.exists() and ready.read_text(encoding="ascii") == boundary:
                break
            time.sleep(0.01)
        assert process.is_alive() and ready.is_file(), (boundary, process.exitcode)
        assert ready.read_text(encoding="ascii") == boundary
    finally:
        if process.is_alive():
            process.kill()
        process.join(timeout=10)
    assert not process.is_alive()


def _crash_boundary_worker(root: str, boundary: str, ready_path: str) -> None:
    path = Path(root)
    database, ledger, execution = _database_and_execution(path)
    if boundary in {"prepared", "admitted", "running"}:
        invocation = _invocation(execution)
        ledger.prepare_invocation(invocation, _budget(execution, invocation))
        if boundary in {"admitted", "running"}:
            admitted = _replace_invocation(
                invocation,
                state=InvocationState.admitted,
                revision=1,
            )
            ledger.transition_invocation(
                admitted,
                expected_state=InvocationState.prepared,
                expected_revision=0,
                occurred_at="2026-08-14T12:00:01Z",
                reason_code="budget_admitted",
            )
            invocation = admitted
        if boundary == "running":
            running = _replace_invocation(
                invocation,
                state=InvocationState.running,
                revision=2,
                provider_dispatch_possible=True,
                provider_started_at="2026-08-14T12:00:02Z",
            )
            ledger.transition_invocation(
                running,
                expected_state=InvocationState.admitted,
                expected_revision=1,
                occurred_at="2026-08-14T12:00:02Z",
                reason_code="provider_dispatch_boundary",
            )
    else:
        runner = DurableSemanticAttemptRunner(
            question_execution=execution,
            ledger=ledger,
            artifacts=ProtectedArtifactStore(database.library_root),
        )
        semantic_invocation = SemanticInvocation(
            request_id="request:subprocess",
            task_id="answer-draft:subprocess",
            task_kind=SemanticTaskKind.answer_draft,
            prompt="Use the durable subprocess fixture.",
        )
        handle = runner.invoke(
            invocation=semantic_invocation,
            binding=_binding(),
            prompt=semantic_invocation.prompt,
            output_schema={"type": "object"},
            provider_retry_ordinal=1,
            provider=_DurableProvider(),
        )
        if boundary == "completed":
            runner.complete(handle)
    Path(ready_path).write_text(boundary, encoding="ascii")
    while True:
        time.sleep(1)


def _publication_crash_worker(root: str, boundary: str, ready_path: str) -> None:
    path = Path(root)
    database, ledger, execution = _database_and_execution(path)
    coordinator = DurablePublicationCoordinator(
        question_execution=execution,
        ledger=ledger,
        artifacts=ProtectedArtifactStore(database.library_root),
        timestamp=lambda: STAMP,
    )

    def apply_effect() -> str:
        if boundary == "applying":
            Path(ready_path).write_text(boundary, encoding="ascii")
            while True:
                time.sleep(1)
        return DIGEST_C

    coordinator.apply(
        effect_kind=ApplicationEffectKind.wiki_publication,
        effect_ordinal=1,
        payload=b"stable subprocess publication",
        payload_schema_id="wiki-publication.fixture.v1",
        apply_effect=apply_effect,
        reconcile_effect=lambda: None,
    )
    Path(ready_path).write_text(boundary, encoding="ascii")
    while True:
        time.sleep(1)


def _chat_finalization_crash_worker(
    root: str,
    boundary: str,
    ready_path: str,
) -> None:
    database, ledger, execution = _database_and_execution(Path(root))
    running, running_message = _running_chat(database)
    applying = _applying_chat_effect(ledger, execution)
    completed = JobRecord.model_validate(
        running.model_copy(
            update={
                "state": JobState.completed,
                "updated_at": "2026-08-14T12:00:03Z",
                "lease_owner": None,
                "lease_expires_at": None,
                "chat_outcome": TerminalOutcomeKind.completed,
                "result_id": "question-report:crash-boundary",
            }
        ).model_dump()
    )
    finished_message = ChatMessageView.model_validate(
        running_message.model_copy(
            update={
                "job": completed,
                "answer_text": "The durable crash-boundary answer.",
                "evidence_ids": ("evidence:crash-boundary",),
            }
        ).model_dump()
    )
    applied = ApplicationEffectRecord.model_validate(
        {
            **applying.model_dump(mode="json"),
            "state": ApplicationEffectState.applied,
            "revision": applying.revision + 1,
            "receipt_digest": DIGEST_B,
            "updated_at": completed.updated_at,
        }
    )
    if boundary == "before_transaction":
        Path(ready_path).write_text(boundary, encoding="ascii")
        while True:
            time.sleep(1)
    database.finalize_chat(
        completed,
        finished_message,
        expected_state=JobState.running,
        event_type="completed",
        terminal_progress=QuestionProgressUpdate(
            stage=QuestionProgressStage.providing_response,
            status=QuestionProgressStatus.completed,
            safe_message="The final response is ready to display.",
        ),
        reject_if_cancellation_requested=True,
        terminal_application_effect=applied,
    )
    Path(ready_path).write_text(boundary, encoding="ascii")
    while True:
        time.sleep(1)


def test_question_execution_binding_is_exact_and_idempotent(tmp_path: Path) -> None:
    _, ledger, execution = _database_and_execution(tmp_path)

    assert ledger.bind_question_execution(execution) == execution
    assert ledger.get_question_execution(execution.question_execution_id) == execution
    changed = DurableQuestionExecution.model_validate(
        {**execution.model_dump(mode="json"), "submission_digest": DIGEST_C}
    )
    with pytest.raises(DurableSlotConflictError, match="question execution"):
        ledger.bind_question_execution(changed)


def test_prepare_invocation_and_budget_is_atomic_and_exactly_reusable(
    tmp_path: Path,
) -> None:
    _, ledger, execution = _database_and_execution(tmp_path)
    invocation = _invocation(execution)
    budget = _budget(execution, invocation)

    assert ledger.prepare_invocation(invocation, budget) == invocation
    assert ledger.prepare_invocation(invocation, budget) == invocation
    assert ledger.get_budget_reservation(budget.reservation_id) == budget
    assert [event.next_state for event in ledger.invocation_events(invocation.semantic_invocation_id)] == [
        InvocationState.prepared
    ]


def test_same_logical_slot_with_different_input_fails_before_provider(
    tmp_path: Path,
) -> None:
    _, ledger, execution = _database_and_execution(tmp_path)
    invocation = _invocation(execution)
    ledger.prepare_invocation(invocation, _budget(execution, invocation))
    changed_values = invocation.model_dump(mode="json")
    changed_values["prompt_digest"] = DIGEST_C
    changed_values["semantic_invocation_id"] = make_semantic_invocation_id(
        changed_values
    )
    changed = DurableSemanticInvocation.model_validate(changed_values)

    with pytest.raises(DurableSlotConflictError, match="semantic slot"):
        ledger.prepare_invocation(changed, _budget(execution, changed))


def test_invocation_transition_is_compare_and_swap_with_hash_chained_events(
    tmp_path: Path,
) -> None:
    _, ledger, execution = _database_and_execution(tmp_path)
    invocation = _invocation(execution)
    ledger.prepare_invocation(invocation, _budget(execution, invocation))
    admitted = _replace_invocation(
        invocation,
        state=InvocationState.admitted,
        revision=1,
    )

    ledger.transition_invocation(
        admitted,
        expected_state=InvocationState.prepared,
        expected_revision=0,
        occurred_at="2026-08-14T12:00:01Z",
        reason_code="budget_admitted",
    )

    with pytest.raises(DurableStateConflictError, match="state changed"):
        ledger.transition_invocation(
            admitted,
            expected_state=InvocationState.prepared,
            expected_revision=0,
            occurred_at="2026-08-14T12:00:01Z",
            reason_code="stale_writer",
        )
    events = ledger.invocation_events(invocation.semantic_invocation_id)
    assert [event.sequence for event in events] == [1, 2]
    assert events[1].previous_event_digest == events[0].event_digest


def test_running_recovery_is_terminal_indeterminate_and_charges_upper_bound(
    tmp_path: Path,
) -> None:
    _, ledger, execution = _database_and_execution(tmp_path)
    invocation = _invocation(execution)
    budget = _budget(execution, invocation)
    ledger.prepare_invocation(invocation, budget)
    admitted = _replace_invocation(invocation, state=InvocationState.admitted, revision=1)
    ledger.transition_invocation(
        admitted,
        expected_state=InvocationState.prepared,
        expected_revision=0,
        occurred_at="2026-08-14T12:00:01Z",
        reason_code="budget_admitted",
    )
    running = _replace_invocation(
        admitted,
        state=InvocationState.running,
        revision=2,
        provider_dispatch_possible=True,
        provider_started_at="2026-08-14T12:00:02Z",
    )
    ledger.transition_invocation(
        running,
        expected_state=InvocationState.admitted,
        expected_revision=1,
        occurred_at="2026-08-14T12:00:02Z",
        reason_code="provider_spawned",
    )

    recovered = ledger.recover_running_invocations(
        occurred_at="2026-08-14T12:05:00Z"
    )

    assert recovered == (invocation.semantic_invocation_id,)
    terminal = ledger.get_invocation(invocation.semantic_invocation_id)
    assert terminal.state == InvocationState.external_execution_indeterminate
    assert terminal.output_receipt is None and terminal.typed_result is None
    charged = ledger.get_budget_reservation(budget.reservation_id)
    assert charged.state == BudgetReservationState.charged_indeterminate
    assert charged.settlement_kind == SettlementKind.indeterminate_upper_bound
    assert charged.charged_input_tokens == charged.reserved_input_tokens
    assert charged.observed_input_tokens is None


@pytest.mark.parametrize(
    ("boundary", "expected_state"),
    [
        ("prepared", InvocationState.prepared),
        ("admitted", InvocationState.admitted),
        ("running", InvocationState.external_execution_indeterminate),
        ("output_received", InvocationState.output_received),
        ("completed", InvocationState.completed),
    ],
)
def test_subprocess_death_recovers_each_provider_boundary_without_redispatch(
    tmp_path: Path,
    boundary: str,
    expected_state: InvocationState,
) -> None:
    root = tmp_path / boundary
    ready = root / "ready"
    process = multiprocessing.get_context("spawn").Process(
        target=_crash_boundary_worker,
        args=(str(root), boundary, str(ready)),
    )
    _stop_at_crash_boundary(process, ready, boundary)

    database = RagiDatabase(root / "library")
    database.initialize()
    ledger = DurableInvocationLedger(database)
    ledger.recover_running_invocations(occurred_at="2026-08-14T12:10:00Z")
    stored = ledger.all_invocations()[0]
    assert stored.state == expected_state

    if boundary in {"output_received", "completed"}:
        execution = ledger.all_question_executions()[0]
        provider = _DurableProvider()
        runner = DurableSemanticAttemptRunner(
            question_execution=execution,
            ledger=ledger,
            artifacts=ProtectedArtifactStore(database.library_root),
        )
        semantic_invocation = SemanticInvocation(
            request_id="request:subprocess",
            task_id="answer-draft:subprocess",
            task_kind=SemanticTaskKind.answer_draft,
            prompt="Use the durable subprocess fixture.",
        )
        handle = runner.invoke(
            invocation=semantic_invocation,
            binding=_binding(),
            prompt=semantic_invocation.prompt,
            output_schema={"type": "object"},
            provider_retry_ordinal=1,
            provider=provider,
        )
        runner.complete(handle)
        assert provider.dispatch_count == 0
        assert provider.recovery_count == (1 if boundary == "output_received" else 0)


def test_application_effect_slot_and_transition_are_durable(tmp_path: Path) -> None:
    _, ledger, execution = _database_and_execution(tmp_path)
    effect = _effect(execution)

    assert ledger.prepare_application_effect(effect) == effect
    assert ledger.prepare_application_effect(effect) == effect
    applying = ApplicationEffectRecord.model_validate(
        {
            **effect.model_dump(mode="json"),
            "state": ApplicationEffectState.applying,
            "revision": 1,
            "updated_at": "2026-08-14T12:00:01Z",
        }
    )
    ledger.transition_application_effect(
        applying,
        expected_state=ApplicationEffectState.prepared,
        expected_revision=0,
        occurred_at="2026-08-14T12:00:01Z",
        reason_code="publication_started",
    )

    assert ledger.get_application_effect(effect.application_effect_id) == applying
    events = ledger.application_effect_events(effect.application_effect_id)
    assert [event.next_state for event in events] == [
        ApplicationEffectState.prepared,
        ApplicationEffectState.applying,
    ]


def test_chat_answer_and_application_effect_receipt_commit_atomically(
    tmp_path: Path,
) -> None:
    database, ledger, execution = _database_and_execution(tmp_path)
    running, running_message = _running_chat(database)
    applying = _applying_chat_effect(ledger, execution)
    completed = JobRecord.model_validate(
        running.model_copy(
            update={
                "state": JobState.completed,
                "updated_at": "2026-08-14T12:00:03Z",
                "lease_owner": None,
                "lease_expires_at": None,
                "chat_outcome": TerminalOutcomeKind.completed,
                "result_id": "question-report:atomic",
            }
        ).model_dump()
    )
    finished_message = ChatMessageView.model_validate(
        running_message.model_copy(
            update={
                "job": completed,
                "answer_text": "The durable answer.",
                "evidence_ids": ("evidence:atomic",),
            }
        ).model_dump()
    )
    applied = ApplicationEffectRecord.model_validate(
        {
            **applying.model_dump(mode="json"),
            "state": ApplicationEffectState.applied,
            "revision": applying.revision + 1,
            "receipt_digest": DIGEST_B,
            "updated_at": completed.updated_at,
        }
    )

    database.finalize_chat(
        completed,
        finished_message,
        expected_state=JobState.running,
        event_type="completed",
        terminal_progress=QuestionProgressUpdate(
            stage=QuestionProgressStage.providing_response,
            status=QuestionProgressStatus.completed,
            safe_message="The final response is ready to display.",
        ),
        reject_if_cancellation_requested=True,
        terminal_application_effect=applied,
    )

    assert database.get_job(completed.job_id) == completed
    assert database.get_message(finished_message.message_id) == finished_message
    assert ledger.get_application_effect(applied.application_effect_id) == applied
    assert ledger.application_effect_events(applied.application_effect_id)[
        -1
    ].reason_code == "atomic_chat_finalization_committed"


def test_chat_finalization_rolls_back_when_application_effect_receipt_conflicts(
    tmp_path: Path,
) -> None:
    database, ledger, execution = _database_and_execution(tmp_path)
    running, running_message = _running_chat(database)
    applying = _applying_chat_effect(ledger, execution)
    completed = JobRecord.model_validate(
        running.model_copy(
            update={
                "state": JobState.completed,
                "updated_at": "2026-08-14T12:00:03Z",
                "lease_owner": None,
                "lease_expires_at": None,
                "chat_outcome": TerminalOutcomeKind.completed,
                "result_id": "question-report:must-not-publish",
            }
        ).model_dump()
    )
    finished_message = ChatMessageView.model_validate(
        running_message.model_copy(
            update={
                "job": completed,
                "answer_text": "Must remain hidden.",
                "evidence_ids": ("evidence:must-not-publish",),
            }
        ).model_dump()
    )
    conflicting = ApplicationEffectRecord.model_validate(
        {
            **applying.model_dump(mode="json"),
            "state": ApplicationEffectState.applied,
            "revision": applying.revision + 2,
            "receipt_digest": DIGEST_B,
            "updated_at": completed.updated_at,
        }
    )

    with pytest.raises(StateConflictError, match="application effect changed"):
        database.finalize_chat(
            completed,
            finished_message,
            expected_state=JobState.running,
            event_type="completed",
            terminal_progress=QuestionProgressUpdate(
                stage=QuestionProgressStage.providing_response,
                status=QuestionProgressStatus.completed,
                safe_message="The final response is ready to display.",
            ),
            reject_if_cancellation_requested=True,
            terminal_application_effect=conflicting,
        )

    assert database.get_job(running.job_id) == running
    assert database.get_message(running_message.message_id) == running_message
    assert ledger.get_application_effect(applying.application_effect_id) == applying
    assert ledger.application_effect_events(applying.application_effect_id)[
        -1
    ].reason_code == "atomic_chat_finalization_started"


@pytest.mark.parametrize(
    ("boundary", "expected_job_state", "expected_effect_state"),
    [
        (
            "before_transaction",
            JobState.running,
            ApplicationEffectState.applying,
        ),
        (
            "after_transaction",
            JobState.completed,
            ApplicationEffectState.applied,
        ),
    ],
)
def test_subprocess_death_never_splits_chat_answer_from_effect_receipt(
    tmp_path: Path,
    boundary: str,
    expected_job_state: JobState,
    expected_effect_state: ApplicationEffectState,
) -> None:
    root = tmp_path / boundary
    ready = root / "ready"
    process = multiprocessing.get_context("spawn").Process(
        target=_chat_finalization_crash_worker,
        args=(str(root), boundary, str(ready)),
    )
    _stop_at_crash_boundary(process, ready, boundary)

    database = RagiDatabase(root / "library")
    database.initialize()
    ledger = DurableInvocationLedger(database)
    job = database.get_job("job:chat:one")
    message = database.get_message("message:one")
    effect = ledger.all_application_effects()[0]

    assert job.state == expected_job_state
    assert effect.state == expected_effect_state
    assert (message.answer_text is not None) == (job.state == JobState.completed)


def test_semantic_ledger_rows_never_store_prompt_or_source_text(tmp_path: Path) -> None:
    database, ledger, execution = _database_and_execution(tmp_path)
    invocation = _invocation(execution)
    ledger.prepare_invocation(invocation, _budget(execution, invocation))

    with database.connect() as connection:
        values = [
            str(row[0])
            for table in (
                "question_executions",
                "semantic_invocations",
                "semantic_invocation_events",
                "semantic_budget_reservations",
            )
            for row in connection.execute(f"SELECT record_json FROM {table}").fetchall()
            if row[0] is not None
        ]
    joined = "\n".join(values)
    assert "SOURCE_TEXT_SENTINEL" not in joined
    assert "PROMPT_TEXT_SENTINEL" not in joined


def test_durable_attempt_persists_then_reuses_completed_typed_result(
    tmp_path: Path,
) -> None:
    database, ledger, execution = _database_and_execution(tmp_path)
    runner = DurableSemanticAttemptRunner(
        question_execution=execution,
        ledger=ledger,
        artifacts=ProtectedArtifactStore(database.library_root),
    )
    provider = _DurableProvider()
    invocation = SemanticInvocation(
        request_id="request:one",
        task_id="answer-draft:one",
        task_kind=SemanticTaskKind.answer_draft,
        prompt="Use the admitted source.",
    )

    first = runner.invoke(
        invocation=invocation,
        binding=_binding(),
        prompt=invocation.prompt,
        output_schema={"type": "object"},
        provider_retry_ordinal=1,
        provider=provider,
    )
    runner.complete(first)
    second = runner.invoke(
        invocation=invocation,
        binding=_binding(),
        prompt=invocation.prompt,
        output_schema={"type": "object"},
        provider_retry_ordinal=1,
        provider=provider,
    )

    assert first.reused is False and second.reused is True
    assert second.response == first.response
    assert provider.dispatch_count == 1
    stored = ledger.get_invocation(first.semantic_invocation_id)
    assert stored.state == InvocationState.completed
    assert stored.typed_result is not None
    budget = ledger.get_budget_reservation(stored.budget_reservation_id)
    assert budget.state == BudgetReservationState.committed
    assert budget.settlement_kind == SettlementKind.observed


def test_v81_durable_figure_read_reuses_across_fresh_runtime_and_rejects_rebinding(
    tmp_path: Path,
) -> None:
    database, ledger, execution = _database_and_execution(tmp_path)
    artifacts = ProtectedArtifactStore(database.library_root)
    provider = _DurableImageProvider()
    early = _durable_v81_figure_invocation(
        tmp_path=tmp_path,
        ordinal=1,
        request_id="request:attempt-1",
        stage=SemanticFigureCallStage.early,
    )
    first_runtime = _durable_v81_runtime(
        execution=execution,
        ledger=ledger,
        artifacts=artifacts,
        provider=provider,
    )

    first = first_runtime.invoke(early)
    late = early.model_copy(
        update={
            "request_id": "request:attempt-2",
            "figure_call_stage": SemanticFigureCallStage.late,
        }
    )
    second_runtime = _durable_v81_runtime(
        execution=execution,
        ledger=ledger,
        artifacts=artifacts,
        provider=provider,
    )
    second = second_runtime.invoke(late)

    assert provider.dispatch_count == 1
    assert second.proposal == first.proposal
    second_entry = second_runtime.figure_call_entry(
        request_id=late.request_id,
        image_sha256=late.image_sha256 or "",
    )
    assert second_entry is not None
    assert second_entry.status == SemanticFigureCallStatus.succeeded
    assert second_entry.stage == SemanticFigureCallStage.late
    assert ledger.figure_image_digests_for_question(
        execution.question_execution_id
    ) == frozenset({early.image_sha256})

    rebound = _durable_v81_figure_invocation(
        tmp_path=tmp_path,
        ordinal=1,
        request_id="request:attempt-3",
        stage=SemanticFigureCallStage.late,
        caption_evidence_id="source-leaf:changed-caption",
    )
    third_runtime = _durable_v81_runtime(
        execution=execution,
        ledger=ledger,
        artifacts=artifacts,
        provider=provider,
    )
    with pytest.raises(DurableSlotConflictError, match="different immutable inputs"):
        third_runtime.invoke(rebound)
    assert provider.dispatch_count == 1


def test_v81_durable_figure_cap_survives_fresh_runtime_attempts(
    tmp_path: Path,
) -> None:
    database, ledger, execution = _database_and_execution(tmp_path)
    artifacts = ProtectedArtifactStore(database.library_root)
    provider = _DurableImageProvider()
    consumed_digests: set[str] = set()
    for ordinal in range(1, 4):
        invocation = _durable_v81_figure_invocation(
            tmp_path=tmp_path,
            ordinal=ordinal,
            request_id=f"request:attempt-{ordinal}",
            stage=(
                SemanticFigureCallStage.early
                if ordinal == 1
                else SemanticFigureCallStage.late
            ),
        )
        runtime = _durable_v81_runtime(
            execution=execution,
            ledger=ledger,
            artifacts=artifacts,
            provider=provider,
        )
        runtime.invoke(invocation)
        assert invocation.image_sha256 is not None
        consumed_digests.add(invocation.image_sha256)

    fourth = _durable_v81_figure_invocation(
        tmp_path=tmp_path,
        ordinal=4,
        request_id="request:attempt-4",
        stage=SemanticFigureCallStage.late,
    )
    fourth_runtime = _durable_v81_runtime(
        execution=execution,
        ledger=ledger,
        artifacts=artifacts,
        provider=provider,
    )
    with pytest.raises(
        SemanticPreDispatchRejectedError,
        match="at most three distinct figure images",
    ):
        fourth_runtime.invoke(fourth)

    assert provider.dispatch_count == 3
    assert ledger.figure_image_digests_for_question(
        execution.question_execution_id
    ) == frozenset(consumed_digests)

    raced = _durable_v81_figure_invocation(
        tmp_path=tmp_path,
        ordinal=5,
        request_id="request:attempt-5",
        stage=SemanticFigureCallStage.late,
    )
    raced_runtime = _durable_v81_runtime(
        execution=execution,
        ledger=ledger,
        artifacts=artifacts,
        provider=provider,
    )
    durable_runner = raced_runtime.durable_attempt_runner
    assert durable_runner is not None
    durable_runner.figure_image_digests = lambda: frozenset()  # type: ignore[method-assign]
    with pytest.raises(
        SemanticPreDispatchRejectedError,
        match="at most three distinct figure images",
    ) as rejected:
        raced_runtime.invoke(raced)
    assert isinstance(rejected.value.__cause__, DurableFigureImageLimitError)
    assert provider.dispatch_count == 3
    assert ledger.figure_image_digests_for_question(
        execution.question_execution_id
    ) == frozenset(consumed_digests)


def test_zero_image_permission_rejects_figure_before_durable_dispatch(
    tmp_path: Path,
) -> None:
    database, ledger, execution = _database_and_execution(tmp_path)
    artifacts = ProtectedArtifactStore(database.library_root)
    provider = _DurableImageProvider()
    runtime = _durable_v81_runtime(
        execution=execution,
        ledger=ledger,
        artifacts=artifacts,
        provider=provider,
        maximum_figure_images_per_request=0,
    )
    invocation = _durable_v81_figure_invocation(
        tmp_path=tmp_path,
        ordinal=1,
        request_id="request:no-images",
        stage=SemanticFigureCallStage.early,
    )

    with pytest.raises(
        SemanticPreDispatchRejectedError,
        match="no permission to dispatch figure images",
    ):
        runtime.invoke(invocation)

    assert provider.dispatch_count == 0
    assert runtime.figure_call_ledger(request_id=invocation.request_id) == ()
    assert ledger.figure_image_digests_for_question(execution.question_execution_id) == frozenset()


def test_one_image_permission_rejects_second_distinct_image(
    tmp_path: Path,
) -> None:
    database, ledger, execution = _database_and_execution(tmp_path)
    artifacts = ProtectedArtifactStore(database.library_root)
    provider = _DurableImageProvider()
    runtime = _durable_v81_runtime(
        execution=execution,
        ledger=ledger,
        artifacts=artifacts,
        provider=provider,
        maximum_figure_images_per_request=1,
    )
    first = _durable_v81_figure_invocation(
        tmp_path=tmp_path,
        ordinal=1,
        request_id="request:one-image",
        stage=SemanticFigureCallStage.early,
    )
    second = _durable_v81_figure_invocation(
        tmp_path=tmp_path,
        ordinal=2,
        request_id="request:one-image",
        stage=SemanticFigureCallStage.early,
    )

    runtime.invoke(first)
    with pytest.raises(
        SemanticPreDispatchRejectedError,
        match="permitted distinct figure image count",
    ):
        runtime.invoke(second)

    assert provider.dispatch_count == 1
    assert ledger.figure_image_digests_for_question(execution.question_execution_id) == frozenset(
        {first.image_sha256}
    )


def test_v80_fresh_runtime_figure_attempts_keep_legacy_request_local_cap(
    tmp_path: Path,
) -> None:
    database, ledger, execution = _database_and_execution(tmp_path)
    artifacts = ProtectedArtifactStore(database.library_root)
    provider = _DurableImageProvider(
        output_json=json.dumps(
            {
                "status": "readable",
                "observations": [
                    {
                        "category_label": "Region A",
                        "value_text": "7.4",
                        "unit_text": "Mt",
                        "period_text": "2017",
                    }
                ],
                "ambiguity_notes": [],
            }
        )
    )

    for ordinal in range(1, 5):
        image_path = tmp_path / f"legacy-durable-figure-{ordinal}.png"
        image_payload = b"\x89PNG\r\n\x1a\n" + f"legacy-{ordinal}".encode()
        image_path.write_bytes(image_payload)
        image_sha256 = "sha256:" + hashlib.sha256(image_payload).hexdigest()
        runtime = _durable_v80_runtime(
            execution=execution,
            ledger=ledger,
            artifacts=artifacts,
            provider=provider,
        )
        runtime.invoke(
            SemanticInvocation(
                request_id=f"request:legacy-attempt-{ordinal}",
                task_id=f"request:legacy-attempt-{ordinal}:figure:1",
                task_kind=SemanticTaskKind.figure_interpretation,
                prompt="Read the attached source figure.",
                input_artifact_digests=(image_sha256,),
                image_path=image_path,
                image_sha256=image_sha256,
                figure_document_raw_digest=DIGEST_B,
            )
        )

    assert provider.dispatch_count == 4
    assert ledger.figure_image_digests_for_question(
        execution.question_execution_id
    ) == frozenset()

def test_child_semantic_profile_is_recorded_on_its_durable_invocation(
    tmp_path: Path,
) -> None:
    database, ledger, execution = _database_and_execution(tmp_path)
    runner = DurableSemanticAttemptRunner(
        question_execution=execution,
        ledger=ledger,
        artifacts=ProtectedArtifactStore(database.library_root),
    ).for_semantic_profile(
        semantic_profile_id="ragi-semantic-pipeline-v0.1",
        semantic_profile_digest=DIGEST_C,
    )
    invocation = SemanticInvocation(
        request_id="request:scope-profile",
        task_id="answer-draft:scope-profile",
        task_kind=SemanticTaskKind.answer_draft,
        prompt="Use the source-scope profile identity.",
    )

    handle = runner.invoke(
        invocation=invocation,
        binding=_binding(),
        prompt=invocation.prompt,
        output_schema={"type": "object"},
        provider_retry_ordinal=1,
        provider=_DurableProvider(),
    )

    stored = ledger.get_invocation(handle.semantic_invocation_id)
    assert stored.semantic_profile_id == "ragi-semantic-pipeline-v0.1"
    assert stored.semantic_profile_digest == DIGEST_C


def test_received_output_is_validated_offline_without_provider_redispatch(
    tmp_path: Path,
) -> None:
    database, ledger, execution = _database_and_execution(tmp_path)
    artifacts = ProtectedArtifactStore(database.library_root)
    runner = DurableSemanticAttemptRunner(
        question_execution=execution,
        ledger=ledger,
        artifacts=artifacts,
    )
    provider = _DurableProvider()
    invocation = SemanticInvocation(
        request_id="request:received",
        task_id="answer-draft:received",
        task_kind=SemanticTaskKind.answer_draft,
        prompt="Use the already received output.",
    )

    interrupted = runner.invoke(
        invocation=invocation,
        binding=_binding(),
        prompt=invocation.prompt,
        output_schema={"type": "object"},
        provider_retry_ordinal=1,
        provider=provider,
    )
    received = ledger.get_invocation(interrupted.semantic_invocation_id)
    assert received.state == InvocationState.output_received

    recovered = runner.invoke(
        invocation=invocation,
        binding=_binding(),
        prompt=invocation.prompt,
        output_schema={"type": "object"},
        provider_retry_ordinal=1,
        provider=provider,
    )
    runner.complete(recovered)

    assert provider.dispatch_count == 1
    assert provider.recovery_count == 1
    assert ledger.get_invocation(recovered.semantic_invocation_id).state == (
        InvocationState.completed
    )


def test_durable_attempt_blocks_automatic_replay_after_possible_dispatch(
    tmp_path: Path,
) -> None:
    database, ledger, execution = _database_and_execution(tmp_path)
    runner = DurableSemanticAttemptRunner(
        question_execution=execution,
        ledger=ledger,
        artifacts=ProtectedArtifactStore(database.library_root),
    )
    provider = _DurableProvider(fail_after_dispatch=True)
    invocation = SemanticInvocation(
        request_id="request:indeterminate",
        task_id="answer-draft:indeterminate",
        task_kind=SemanticTaskKind.answer_draft,
        prompt="Use the admitted source once.",
    )

    with pytest.raises(
        DurableExternalExecutionIndeterminateError,
        match="indeterminate",
    ):
        runner.invoke(
            invocation=invocation,
            binding=_binding(),
            prompt=invocation.prompt,
            output_schema={"type": "object"},
            provider_retry_ordinal=1,
            provider=provider,
        )

    assert provider.dispatch_count == 1


def test_complete_but_invalid_provider_output_fails_and_settles_budget(
    tmp_path: Path,
) -> None:
    database, ledger, execution = _database_and_execution(tmp_path)
    runner = DurableSemanticAttemptRunner(
        question_execution=execution,
        ledger=ledger,
        artifacts=ProtectedArtifactStore(database.library_root),
    )
    provider = _DurableProvider(fail_after_output=True)
    invocation = SemanticInvocation(
        request_id="request:invalid-complete-output",
        task_id="answer-draft:invalid-complete-output",
        task_kind=SemanticTaskKind.answer_draft,
        prompt="Use the complete but invalid output once.",
    )

    with pytest.raises(ValueError, match="synthetic complete output is invalid"):
        runner.invoke(
            invocation=invocation,
            binding=_binding(),
            prompt=invocation.prompt,
            output_schema={"type": "object"},
            provider_retry_ordinal=1,
            provider=provider,
        )

    stored = ledger.invocations_for_question(execution.question_execution_id)[0]
    assert stored.state == InvocationState.failed
    assert stored.terminal_reason_code == "provider_output_could_not_be_parsed"
    budget = ledger.get_budget_reservation(stored.budget_reservation_id)
    assert budget.state == BudgetReservationState.committed
    assert budget.settlement_kind == SettlementKind.completed_upper_bound
    assert budget.observed_calls == 1
    assert budget.charged_calls == budget.reserved_calls


def test_nonzero_provider_output_fails_and_settles_budget(tmp_path: Path) -> None:
    database, ledger, execution = _database_and_execution(tmp_path)
    runner = DurableSemanticAttemptRunner(
        question_execution=execution,
        ledger=ledger,
        artifacts=ProtectedArtifactStore(database.library_root),
    )
    provider = _DurableProvider(output_exit_code=9)
    invocation = SemanticInvocation(
        request_id="request:nonzero-output",
        task_id="answer-draft:nonzero-output",
        task_kind=SemanticTaskKind.answer_draft,
        prompt="Use the nonzero output once.",
    )

    with pytest.raises(DurableReplayBlockedError, match="output is incomplete"):
        runner.invoke(
            invocation=invocation,
            binding=_binding(),
            prompt=invocation.prompt,
            output_schema={"type": "object"},
            provider_retry_ordinal=1,
            provider=provider,
        )

    stored = ledger.invocations_for_question(execution.question_execution_id)[0]
    assert stored.state == InvocationState.failed
    assert stored.terminal_reason_code == "provider_output_receipt_is_incomplete"
    budget = ledger.get_budget_reservation(stored.budget_reservation_id)
    assert budget.state == BudgetReservationState.committed
    assert budget.settlement_kind == SettlementKind.completed_upper_bound
    assert budget.observed_calls == 1


def test_terminal_and_conflicting_replays_do_not_recreate_or_poison_prompt(
    tmp_path: Path,
) -> None:
    database, ledger, execution = _database_and_execution(tmp_path)
    artifacts = ProtectedArtifactStore(database.library_root)
    runner = DurableSemanticAttemptRunner(
        question_execution=execution,
        ledger=ledger,
        artifacts=artifacts,
    )
    provider = _DurableProvider()
    invocation = SemanticInvocation(
        request_id="request:terminal-prompt",
        task_id="answer-draft:terminal-prompt",
        task_kind=SemanticTaskKind.answer_draft,
        prompt="Original source-bearing prompt.",
    )
    handle = runner.invoke(
        invocation=invocation,
        binding=_binding(),
        prompt=invocation.prompt,
        output_schema={"type": "object"},
        provider_retry_ordinal=1,
        provider=provider,
    )
    assert handle.prompt_reference is not None
    prompt_path = artifacts.resolve(handle.prompt_reference)
    runner.invalid(handle, reason_code="typed_result_rejected")
    assert not prompt_path.exists()

    with pytest.raises(DurableReplayBlockedError, match="cannot be replayed"):
        runner.invoke(
            invocation=invocation,
            binding=_binding(),
            prompt=invocation.prompt,
            output_schema={"type": "object"},
            provider_retry_ordinal=1,
            provider=provider,
        )
    assert not prompt_path.exists()

    conflicting = invocation.model_copy(update={"prompt": "Foreign prompt bytes."})
    with pytest.raises(DurableSlotConflictError, match="different immutable inputs"):
        runner.invoke(
            invocation=conflicting,
            binding=_binding(),
            prompt=conflicting.prompt,
            output_schema={"type": "object"},
            provider_retry_ordinal=1,
            provider=provider,
        )
    assert not prompt_path.exists()
    with pytest.raises(RuntimeError, match="cannot be replayed"):
        runner.invoke(
            invocation=invocation,
            binding=_binding(),
            prompt=invocation.prompt,
            output_schema={"type": "object"},
            provider_retry_ordinal=1,
            provider=provider,
        )
    assert provider.dispatch_count == 1


def test_publication_effect_applies_once_and_reuses_its_receipt(tmp_path: Path) -> None:
    database, ledger, execution = _database_and_execution(tmp_path)
    coordinator = DurablePublicationCoordinator(
        question_execution=execution,
        ledger=ledger,
        artifacts=ProtectedArtifactStore(database.library_root),
        timestamp=lambda: STAMP,
    )
    applications = 0

    def apply_effect() -> str:
        nonlocal applications
        applications += 1
        return DIGEST_C

    first = coordinator.apply(
        effect_kind=ApplicationEffectKind.wiki_publication,
        effect_ordinal=1,
        payload=b"source-bearing publication payload",
        payload_schema_id="wiki-publication.fixture.v1",
        apply_effect=apply_effect,
        reconcile_effect=lambda: None,
    )
    second = coordinator.apply(
        effect_kind=ApplicationEffectKind.wiki_publication,
        effect_ordinal=1,
        payload=b"source-bearing publication payload",
        payload_schema_id="wiki-publication.fixture.v1",
        apply_effect=apply_effect,
        reconcile_effect=lambda: DIGEST_C,
    )

    assert first == second == DIGEST_C
    assert applications == 1


@pytest.mark.parametrize("boundary", ["applying", "applied"])
def test_subprocess_death_reconciles_publication_without_duplicate_effect(
    tmp_path: Path,
    boundary: str,
) -> None:
    root = tmp_path / boundary
    ready = root / "ready"
    process = multiprocessing.get_context("spawn").Process(
        target=_publication_crash_worker,
        args=(str(root), boundary, str(ready)),
    )
    _stop_at_crash_boundary(process, ready, boundary)

    database = RagiDatabase(root / "library")
    database.initialize()
    ledger = DurableInvocationLedger(database)
    coordinator = DurablePublicationCoordinator(
        question_execution=ledger.all_question_executions()[0],
        ledger=ledger,
        artifacts=ProtectedArtifactStore(database.library_root),
        timestamp=lambda: STAMP,
    )
    duplicate_applications = 0

    def apply_again() -> str:
        nonlocal duplicate_applications
        duplicate_applications += 1
        return DIGEST_C

    receipt = coordinator.apply(
        effect_kind=ApplicationEffectKind.wiki_publication,
        effect_ordinal=1,
        payload=b"stable subprocess publication",
        payload_schema_id="wiki-publication.fixture.v1",
        apply_effect=apply_again,
        reconcile_effect=lambda: DIGEST_C,
    )

    assert receipt == DIGEST_C
    assert duplicate_applications == 0
    effect = ledger.all_application_effects()[0]
    assert effect.state == ApplicationEffectState.applied


def test_unreceipted_publication_failure_requires_reconciliation(tmp_path: Path) -> None:
    database, ledger, execution = _database_and_execution(tmp_path)
    coordinator = DurablePublicationCoordinator(
        question_execution=execution,
        ledger=ledger,
        artifacts=ProtectedArtifactStore(database.library_root),
        timestamp=lambda: STAMP,
    )

    with pytest.raises(RuntimeError, match="synthetic effect failure"):
        coordinator.apply(
            effect_kind=ApplicationEffectKind.question_graph_publication,
            effect_ordinal=1,
            payload=b"graph payload",
            payload_schema_id="graph-publication.fixture.v1",
            apply_effect=lambda: (_ for _ in ()).throw(
                RuntimeError("synthetic effect failure")
            ),
            reconcile_effect=lambda: None,
        )
    with pytest.raises(DurablePublicationReconciliationError, match="reconciliation"):
        coordinator.apply(
            effect_kind=ApplicationEffectKind.question_graph_publication,
            effect_ordinal=1,
            payload=b"graph payload",
            payload_schema_id="graph-publication.fixture.v1",
            apply_effect=lambda: DIGEST_A,
            reconcile_effect=lambda: None,
        )


def test_conclusively_reconciled_publication_continues_after_apply_error(
    tmp_path: Path,
) -> None:
    database, ledger, execution = _database_and_execution(tmp_path)
    coordinator = DurablePublicationCoordinator(
        question_execution=execution,
        ledger=ledger,
        artifacts=ProtectedArtifactStore(database.library_root),
        timestamp=lambda: STAMP,
    )

    receipt = coordinator.apply(
        effect_kind=ApplicationEffectKind.wiki_publication,
        effect_ordinal=1,
        payload=b"stable wiki payload",
        payload_schema_id="wiki-publication.fixture.v1",
        apply_effect=lambda: (_ for _ in ()).throw(RuntimeError("after commit")),
        reconcile_effect=lambda: DIGEST_C,
    )

    assert receipt == DIGEST_C
    assert coordinator.prepared_payload(
        effect_kind=ApplicationEffectKind.wiki_publication,
        effect_ordinal=1,
    ) == b"stable wiki payload"
    assert coordinator.applied_receipt_digests() == (DIGEST_C,)
    assert coordinator.stable_timestamp() == execution.updated_at



def test_runtime_replay_identity_survives_changed_remaining_deadline(tmp_path):
    from pydantic import BaseModel

    from super_rag.semantic.runtime import SemanticRuntime, SemanticTaskRegistration

    class Output(BaseModel):
        answer: str
    database, ledger, execution = _database_and_execution(tmp_path)
    provider = _DurableProvider()
    runner = DurableSemanticAttemptRunner(question_execution=execution, ledger=ledger,
        artifacts=ProtectedArtifactStore(database.library_root))
    def runtime():
        return SemanticRuntime(semantic_profile_id=execution.semantic_profile_id,
            provider=provider, registrations=(SemanticTaskRegistration(
                binding=_binding(), output_model=Output),), durable_attempt_runner=runner)
    first = runtime()
    first._clock = lambda: 0.0
    first._started = -first.budget.maximum_wall_seconds + 0.5
    invocation = SemanticInvocation(request_id='deadline:replay', task_id='answer:replay',
        task_kind=SemanticTaskKind.answer_draft, prompt='Controlled replay input')
    result = first.invoke(invocation)
    assert runtime().invoke(invocation).proposal == result.proposal
    assert provider.dispatch_count == 1
