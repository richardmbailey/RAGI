"""Bridge one semantic runtime attempt to the durable RAGI authority."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, cast

from super_rag.ragi.invocation_ledger import (
    DurableFigureImageLimitError,
    DurableInvocationLedger,
    DurableSlotConflictError,
)
from super_rag.ragi.protected_artifacts import ProtectedArtifactStore
from super_rag.retrieval.contracts import canonical_digest, text_digest
from super_rag.semantic.contracts import SemanticTaskBinding
from super_rag.semantic.durability import (
    BudgetReservationState,
    DurableArtifactReference,
    DurableQuestionExecution,
    DurableSemanticInvocation,
    InvocationState,
    SemanticBudgetReservation,
    SemanticProviderOutputReceipt,
    SettlementKind,
    make_semantic_invocation_id,
    make_semantic_slot_id,
)
from super_rag.semantic.providers import (
    DurableSemanticProvider,
    SemanticProvider,
    SemanticProviderLifecycle,
    SemanticProviderResponse,
)
from super_rag.semantic.runtime import (
    SemanticInvocation,
    SemanticPreDispatchRejectedError,
)


class DurableExternalExecutionIndeterminateError(RuntimeError):
    """A provider may have received source text but no reusable result is proven."""


class DurableReplayBlockedError(RuntimeError):
    """A durable terminal attempt cannot be replayed automatically."""


@dataclass(frozen=True)
class DurableAttemptHandle:
    semantic_invocation_id: str
    response: SemanticProviderResponse
    reused: bool
    receipt_reference: DurableArtifactReference | None = None
    prompt_reference: DurableArtifactReference | None = None


class DurableSemanticAttemptRunner:
    """Prepare, dispatch, receive, validate, and settle one provider attempt."""

    def __init__(
        self,
        *,
        question_execution: DurableQuestionExecution,
        ledger: DurableInvocationLedger,
        artifacts: ProtectedArtifactStore,
        semantic_profile_id: str | None = None,
        semantic_profile_digest: str | None = None,
    ) -> None:
        self.question_execution = question_execution
        self.ledger = ledger
        self.artifacts = artifacts
        self.semantic_profile_id = semantic_profile_id or question_execution.semantic_profile_id
        self.semantic_profile_digest = (
            semantic_profile_digest or question_execution.semantic_profile_digest
        )

    def for_semantic_profile(
        self,
        *,
        semantic_profile_id: str,
        semantic_profile_digest: str,
    ) -> DurableSemanticAttemptRunner:
        """Bind child semantic calls to their actual immutable profile identity."""

        return DurableSemanticAttemptRunner(
            question_execution=self.question_execution,
            ledger=self.ledger,
            artifacts=self.artifacts,
            semantic_profile_id=semantic_profile_id,
            semantic_profile_digest=semantic_profile_digest,
        )

    def figure_image_digests(self) -> frozenset[str]:
        """Return durable distinct-image history for this question execution."""

        return self.ledger.figure_image_digests_for_question(
            self.question_execution.question_execution_id
        )

    def invoke(
        self,
        *,
        invocation: SemanticInvocation,
        binding: SemanticTaskBinding,
        prompt: str,
        output_schema: dict[str, Any],
        provider_retry_ordinal: int,
        provider: SemanticProvider,
        dispatch_timeout_seconds: Callable[[], float] | None = None,
    ) -> DurableAttemptHandle:
        prepared, budget = self._prepared_records(
            invocation=invocation,
            binding=binding,
            prompt=prompt,
            output_schema=output_schema,
            provider_retry_ordinal=provider_retry_ordinal,
            provider=provider,
        )
        existing = self.ledger.find_invocation_by_slot(prepared.semantic_slot_id)
        if existing is not None:
            if existing.semantic_invocation_id != prepared.semantic_invocation_id:
                raise DurableSlotConflictError(
                    "semantic slot is already bound to different immutable inputs"
                )
            if existing.state == InvocationState.completed:
                if existing.typed_result is None:
                    raise DurableReplayBlockedError("completed invocation has no typed result")
                response = SemanticProviderResponse.model_validate_json(
                    self.artifacts.read(existing.typed_result)
                )
                return DurableAttemptHandle(
                    semantic_invocation_id=existing.semantic_invocation_id,
                    response=response,
                    reused=True,
                )
            if existing.state == InvocationState.output_received:
                prompt_artifact = self._write_prompt_artifact(prepared, prompt)
                return self._recover_received_output(
                    existing,
                    prompt_artifact=prompt_artifact,
                    provider=provider,
                )
            if existing.state not in {InvocationState.prepared, InvocationState.admitted}:
                raise DurableReplayBlockedError(
                    f"semantic invocation cannot be replayed from {existing.state.value}"
                )
            prompt_artifact = self._write_prompt_artifact(prepared, prompt)
            if existing.prompt_artifact != prompt_artifact:
                raise DurableReplayBlockedError(
                    "semantic invocation prompt reference differs from its durable record"
                )
            current = existing
        else:
            prompt_artifact = self._write_prompt_artifact(prepared, prompt)
            prepared = DurableSemanticInvocation.model_validate(
                {
                    **prepared.model_dump(mode="json"),
                    "prompt_artifact": prompt_artifact.model_dump(mode="json"),
                }
            )
            try:
                self.ledger.prepare_invocation(prepared, budget)
            except DurableFigureImageLimitError as exc:
                self.artifacts.delete(prompt_artifact)
                raise SemanticPreDispatchRejectedError(
                    "a question may dispatch at most three distinct figure images"
                ) from exc
            except BaseException:
                self.artifacts.delete(prompt_artifact)
                raise
            current = prepared
        if current.state == InvocationState.prepared:
            admitted = DurableSemanticInvocation.model_validate(
                {
                    **current.model_dump(mode="json"),
                    "state": InvocationState.admitted,
                    "revision": current.revision + 1,
                }
            )
            self.ledger.transition_invocation(
                admitted,
                expected_state=InvocationState.prepared,
                expected_revision=current.revision,
                occurred_at=_timestamp(),
                reason_code="budget_admitted",
            )
            current = admitted
        lifecycle = _DurableProviderLifecycle(
            invocation=current,
            ledger=self.ledger,
            artifacts=self.artifacts,
        )
        durable_invoke = getattr(
            provider,
            "invoke_durable_with_image" if invocation.image_path is not None else "invoke_durable",
            None,
        )
        if durable_invoke is None:
            self._fail_before_dispatch(current, budget, prompt_artifact)
            raise DurableReplayBlockedError(
                "selected semantic provider lacks the required durable dispatch boundary"
            )
        try:
            # Moving execution limits must not change immutable replay inputs.
            transport_binding = binding
            if dispatch_timeout_seconds is not None:
                transport_binding = binding.model_copy(
                    update={
                        "timeout_seconds": min(binding.timeout_seconds, dispatch_timeout_seconds())
                    }
                )
            if invocation.image_path is not None:
                if invocation.image_sha256 is None:
                    raise DurableReplayBlockedError(
                        "durable figure invocation has no image digest"
                    )
                response = durable_invoke(
                    prompt=prompt,
                    output_schema=output_schema,
                    binding=transport_binding,
                    cancellation=invocation.cancellation,
                    lifecycle=lifecycle,
                    image_path=invocation.image_path,
                    image_sha256=invocation.image_sha256,
                )
            else:
                response = cast(DurableSemanticProvider, provider).invoke_durable(
                    prompt=prompt,
                    output_schema=output_schema,
                    binding=transport_binding,
                    cancellation=invocation.cancellation,
                    lifecycle=lifecycle,
                )
        except BaseException as exc:
            if lifecycle.receipt_reference is not None:
                self._fail_after_received_output(
                    self.ledger.get_invocation(current.semantic_invocation_id),
                    reason_code="provider_output_could_not_be_parsed",
                )
                raise
            elif lifecycle.dispatched:
                self.ledger.mark_invocation_indeterminate(
                    current.semantic_invocation_id,
                    occurred_at=_timestamp(),
                    reason_code="provider_execution_did_not_yield_a_typed_result",
                )
                raise DurableExternalExecutionIndeterminateError(
                    "external semantic execution is indeterminate"
                ) from exc
            self._fail_before_dispatch(current, budget, prompt_artifact)
            raise
        if (
            lifecycle.receipt is None
            or lifecycle.receipt_reference is None
            or not lifecycle.receipt.output_complete
        ):
            if lifecycle.receipt_reference is not None:
                self._fail_after_received_output(
                    self.ledger.get_invocation(current.semantic_invocation_id),
                    reason_code="provider_output_receipt_is_incomplete",
                )
                raise DurableReplayBlockedError("external semantic output is incomplete")
            self.ledger.mark_invocation_indeterminate(
                current.semantic_invocation_id,
                occurred_at=_timestamp(),
                reason_code="provider_output_receipt_is_missing",
            )
            raise DurableExternalExecutionIndeterminateError(
                "external semantic output is missing"
            )
        return DurableAttemptHandle(
            semantic_invocation_id=current.semantic_invocation_id,
            response=response,
            reused=False,
            receipt_reference=lifecycle.receipt_reference,
            prompt_reference=prompt_artifact,
        )

    def complete(self, handle: DurableAttemptHandle) -> None:
        if handle.reused:
            return
        current = self.ledger.get_invocation(handle.semantic_invocation_id)
        if handle.receipt_reference is None or handle.prompt_reference is None:
            raise RuntimeError("durable attempt handle lacks its protected artifacts")
        receipt = SemanticProviderOutputReceipt.model_validate_json(
            self.artifacts.read(handle.receipt_reference)
        )
        typed = self.artifacts.write(
            category="semantic-results",
            artifact_id=f"{current.semantic_invocation_id}:typed",
            payload=handle.response.model_dump_json().encode("utf-8"),
            schema_id="ragi-semantic-provider-response.v1",
        )
        completed_at = _timestamp()
        completed = DurableSemanticInvocation.model_validate(
            {
                **current.model_dump(mode="json"),
                "state": InvocationState.completed,
                "revision": current.revision + 1,
                "provider_completed_at": receipt.provider_completed_at,
                "output_receipt": handle.receipt_reference.model_dump(mode="json"),
                "typed_result": typed.model_dump(mode="json"),
                "observed_input_tokens": handle.response.usage.input_tokens,
                "observed_output_tokens": handle.response.usage.output_tokens,
                "terminal_reason_code": "typed_output_validated",
            }
        )
        budget = self._committed_budget(current, handle.response, completed_at)
        self.ledger.settle_invocation(
            completed,
            budget,
            expected_state=InvocationState.output_received,
            expected_revision=current.revision,
            occurred_at=completed_at,
            reason_code="typed_output_validated",
        )
        self.artifacts.delete(receipt.raw_output)
        self.artifacts.delete(handle.prompt_reference)

    def invalid(self, handle: DurableAttemptHandle, *, reason_code: str) -> None:
        if handle.reused:
            raise DurableReplayBlockedError("a completed reused result cannot become invalid")
        current = self.ledger.get_invocation(handle.semantic_invocation_id)
        if handle.receipt_reference is None or handle.prompt_reference is None:
            raise RuntimeError("durable attempt handle lacks its protected artifacts")
        receipt = SemanticProviderOutputReceipt.model_validate_json(
            self.artifacts.read(handle.receipt_reference)
        )
        terminal_at = _timestamp()
        invalid = DurableSemanticInvocation.model_validate(
            {
                **current.model_dump(mode="json"),
                "state": InvocationState.invalid,
                "revision": current.revision + 1,
                "provider_completed_at": receipt.provider_completed_at,
                "output_receipt": handle.receipt_reference.model_dump(mode="json"),
                "terminal_reason_code": reason_code,
            }
        )
        budget = self._committed_budget(current, handle.response, terminal_at)
        self.ledger.settle_invocation(
            invalid,
            budget,
            expected_state=InvocationState.output_received,
            expected_revision=current.revision,
            occurred_at=terminal_at,
            reason_code=reason_code,
        )
        self.artifacts.delete(receipt.raw_output)
        self.artifacts.delete(handle.prompt_reference)

    def _recover_received_output(
        self,
        invocation: DurableSemanticInvocation,
        *,
        prompt_artifact: DurableArtifactReference,
        provider: SemanticProvider,
    ) -> DurableAttemptHandle:
        if invocation.output_receipt is None:
            raise DurableReplayBlockedError("received invocation has no output receipt")
        durable_recover = getattr(provider, "recover_durable_output", None)
        if durable_recover is None:
            self._fail_after_received_output(
                invocation,
                reason_code="provider_cannot_recover_received_output",
            )
            raise DurableReplayBlockedError(
                "selected provider cannot validate its durable output"
            )
        receipt = SemanticProviderOutputReceipt.model_validate_json(
            self.artifacts.read(invocation.output_receipt)
        )
        try:
            response = cast(DurableSemanticProvider, provider).recover_durable_output(
                payload=self.artifacts.read(receipt.raw_output),
                exit_code=receipt.exit_code,
            )
        except BaseException:
            self._fail_after_received_output(
                invocation,
                reason_code="persisted_provider_output_could_not_be_parsed",
            )
            raise
        return DurableAttemptHandle(
            semantic_invocation_id=invocation.semantic_invocation_id,
            response=response,
            reused=False,
            receipt_reference=invocation.output_receipt,
            prompt_reference=prompt_artifact,
        )

    def _fail_after_received_output(
        self,
        invocation: DurableSemanticInvocation,
        *,
        reason_code: str,
    ) -> None:
        failed_at = _timestamp()
        failed = DurableSemanticInvocation.model_validate(
            {
                **invocation.model_dump(mode="json"),
                "state": InvocationState.failed,
                "revision": invocation.revision + 1,
                "terminal_reason_code": reason_code,
            }
        )
        current_budget = self.ledger.get_budget_reservation(
            invocation.budget_reservation_id
        )
        committed = SemanticBudgetReservation.model_validate(
            {
                **current_budget.model_dump(mode="json"),
                "state": BudgetReservationState.committed,
                "observed_calls": 1,
                "charged_calls": current_budget.reserved_calls,
                "charged_input_tokens": current_budget.reserved_input_tokens,
                "charged_output_tokens": current_budget.reserved_output_tokens,
                "settlement_kind": SettlementKind.completed_upper_bound,
                "updated_at": failed_at,
            }
        )
        self.ledger.settle_invocation(
            failed,
            committed,
            expected_state=InvocationState.output_received,
            expected_revision=invocation.revision,
            occurred_at=failed_at,
            reason_code=reason_code,
        )
        if invocation.output_receipt is not None:
            receipt = SemanticProviderOutputReceipt.model_validate_json(
                self.artifacts.read(invocation.output_receipt)
            )
            self.artifacts.delete(receipt.raw_output)
        if invocation.prompt_artifact is not None:
            self.artifacts.delete(invocation.prompt_artifact)

    def _prepared_records(
        self,
        *,
        invocation: SemanticInvocation,
        binding: SemanticTaskBinding,
        prompt: str,
        output_schema: dict[str, Any],
        provider_retry_ordinal: int,
        provider: SemanticProvider,
    ) -> tuple[
        DurableSemanticInvocation,
        SemanticBudgetReservation,
    ]:
        logical_task_path = f"{invocation.task_kind.value}/{invocation.task_id}"
        slot_id = make_semantic_slot_id(
            self.question_execution.question_execution_id,
            logical_task_path,
            provider_retry_ordinal,
        )
        prompt_content_digest = text_digest(prompt)
        reservation_id = f"semantic-budget:{canonical_digest({'slot_id': slot_id})}"
        values: dict[str, object] = {
            "semantic_slot_id": slot_id,
            "question_execution_id": self.question_execution.question_execution_id,
            "logical_task_path": logical_task_path,
            "provider_retry_ordinal": provider_retry_ordinal,
            "semantic_task_kind": invocation.task_kind.value,
            "semantic_profile_id": self.semantic_profile_id,
            "semantic_profile_digest": self.semantic_profile_digest,
            "task_binding_digest": canonical_digest(binding.model_dump(mode="json")),
            "provider_identity_digest": canonical_digest(
                provider.identity.model_dump(mode="json")
            ),
            "corpus_generation_id": self.question_execution.corpus_generation_id,
            "corpus_root_digest": self.question_execution.corpus_root_digest,
            "access_scope_digest": self.question_execution.access_scope_digest,
            "disclosure_authority_digest": (
                self.question_execution.disclosure_authority_digest
            ),
            "disclosure_manifest_digest": canonical_digest(
                [
                    item.model_dump(mode="json", exclude={"source_text"})
                    for item in invocation.source_disclosures
                ]
            ),
            "prompt_digest": text_digest(prompt),
            "ordered_input_artifact_digests": (
                prompt_content_digest,
                *invocation.input_artifact_digests,
                *(
                    (
                        canonical_digest(
                            invocation.figure_source_binding.model_dump(mode="json")
                        ),
                    )
                    if invocation.figure_source_binding is not None
                    else ()
                ),
            ),
            "output_schema_digest": canonical_digest(output_schema),
            "budget_reservation_id": reservation_id,
            "state": InvocationState.prepared,
            "revision": 0,
            "prepared_at": _timestamp(),
        }
        values["semantic_invocation_id"] = make_semantic_invocation_id(values)
        prepared = DurableSemanticInvocation.model_validate(values)
        budget = SemanticBudgetReservation(
            reservation_id=reservation_id,
            question_execution_id=prepared.question_execution_id,
            semantic_invocation_id=prepared.semantic_invocation_id,
            state=BudgetReservationState.reserved,
            reserved_calls=1,
            reserved_attempts=1,
            reserved_input_tokens=binding.initial_input_tokens,
            reserved_output_tokens=binding.initial_output_tokens,
            reserved_wall_time_ms=round(binding.timeout_seconds * 1_000),
            charged_calls=0,
            charged_input_tokens=0,
            charged_output_tokens=0,
            created_at=prepared.prepared_at,
            updated_at=prepared.prepared_at,
        )
        return prepared, budget

    def _write_prompt_artifact(
        self,
        invocation: DurableSemanticInvocation,
        prompt: str,
    ) -> DurableArtifactReference:
        prompt_artifact = self.artifacts.write(
            category="semantic-outbox",
            artifact_id=f"{invocation.semantic_slot_id}:prompt",
            payload=prompt.encode("utf-8"),
            schema_id="ragi-semantic-prompt.v1",
        )
        if (
            not invocation.ordered_input_artifact_digests
            or prompt_artifact.content_digest
            != invocation.ordered_input_artifact_digests[0]
        ):
            raise RuntimeError("semantic prompt differs from its prepared identity")
        return prompt_artifact

    def _committed_budget(
        self,
        invocation: DurableSemanticInvocation,
        response: SemanticProviderResponse,
        updated_at: str,
    ) -> SemanticBudgetReservation:
        current = self.ledger.get_budget_reservation(invocation.budget_reservation_id)
        observed_input = response.usage.input_tokens
        observed_output = response.usage.output_tokens
        observed = observed_input is not None and observed_output is not None
        return SemanticBudgetReservation.model_validate(
            {
                **current.model_dump(mode="json"),
                "state": BudgetReservationState.committed,
                "observed_calls": 1,
                "observed_input_tokens": observed_input,
                "observed_output_tokens": observed_output,
                "charged_calls": 1 if observed else current.reserved_calls,
                "charged_input_tokens": (
                    observed_input if observed else current.reserved_input_tokens
                ),
                "charged_output_tokens": (
                    observed_output if observed else current.reserved_output_tokens
                ),
                "settlement_kind": (
                    SettlementKind.observed
                    if observed
                    else SettlementKind.completed_upper_bound
                ),
                "updated_at": updated_at,
            }
        )

    def _fail_before_dispatch(
        self,
        invocation: DurableSemanticInvocation,
        budget: SemanticBudgetReservation,
        prompt_artifact: DurableArtifactReference,
    ) -> None:
        failed_at = _timestamp()
        failed = DurableSemanticInvocation.model_validate(
            {
                **invocation.model_dump(mode="json"),
                "state": InvocationState.failed,
                "revision": invocation.revision + 1,
                "terminal_reason_code": "provider_not_dispatched",
            }
        )
        released = SemanticBudgetReservation.model_validate(
            {
                **budget.model_dump(mode="json"),
                "state": BudgetReservationState.released,
                "settlement_kind": SettlementKind.unused_released,
                "updated_at": failed_at,
            }
        )
        self.ledger.settle_invocation(
            failed,
            released,
            expected_state=InvocationState.admitted,
            expected_revision=invocation.revision,
            occurred_at=failed_at,
            reason_code="provider_not_dispatched",
        )
        self.artifacts.delete(prompt_artifact)


class _DurableProviderLifecycle(SemanticProviderLifecycle):
    def __init__(
        self,
        *,
        invocation: DurableSemanticInvocation,
        ledger: DurableInvocationLedger,
        artifacts: ProtectedArtifactStore,
    ) -> None:
        self.invocation = invocation
        self.ledger = ledger
        self.artifacts = artifacts
        self.dispatched = False
        self.receipt: SemanticProviderOutputReceipt | None = None
        self.receipt_reference: DurableArtifactReference | None = None

    def before_dispatch(self) -> None:
        if self.dispatched:
            raise RuntimeError("provider dispatch boundary was recorded twice")
        started_at = _timestamp()
        running = DurableSemanticInvocation.model_validate(
            {
                **self.invocation.model_dump(mode="json"),
                "state": InvocationState.running,
                "revision": self.invocation.revision + 1,
                "provider_dispatch_possible": True,
                "provider_started_at": started_at,
            }
        )
        self.ledger.transition_invocation(
            running,
            expected_state=InvocationState.admitted,
            expected_revision=self.invocation.revision,
            occurred_at=started_at,
            reason_code="provider_dispatch_boundary",
        )
        self.invocation = running
        self.dispatched = True

    def output_received(self, payload: bytes, *, exit_code: int) -> None:
        if not self.dispatched or self.receipt is not None:
            raise RuntimeError("provider output boundary is out of order")
        completed_at = _timestamp()
        raw = self.artifacts.write(
            category="semantic-outbox",
            artifact_id=f"{self.invocation.semantic_invocation_id}:raw-output",
            payload=payload,
            schema_id="ragi-semantic-provider-jsonl.v1",
        )
        receipt = SemanticProviderOutputReceipt.create(
            semantic_invocation_id=self.invocation.semantic_invocation_id,
            raw_output=raw,
            exit_code=exit_code,
            output_complete=exit_code == 0,
            provider_completed_at=completed_at,
        )
        self.receipt_reference = self.artifacts.write(
            category="semantic-results",
            artifact_id=f"{self.invocation.semantic_invocation_id}:receipt",
            payload=receipt.model_dump_json().encode("utf-8"),
            schema_id=receipt.schema_version,
        )
        self.receipt = receipt
        received = DurableSemanticInvocation.model_validate(
            {
                **self.invocation.model_dump(mode="json"),
                "state": InvocationState.output_received,
                "revision": self.invocation.revision + 1,
                "provider_completed_at": completed_at,
                "output_receipt": self.receipt_reference.model_dump(mode="json"),
            }
        )
        self.ledger.transition_invocation(
            received,
            expected_state=InvocationState.running,
            expected_revision=self.invocation.revision,
            occurred_at=completed_at,
            reason_code="provider_output_received",
        )
        self.invocation = received


def _timestamp() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


__all__ = [
    "DurableAttemptHandle",
    "DurableExternalExecutionIndeterminateError",
    "DurableReplayBlockedError",
    "DurableSemanticAttemptRunner",
]
