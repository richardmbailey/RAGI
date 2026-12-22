"""Crash-safe application-effect owner for local RAGI publication."""

from __future__ import annotations

from collections.abc import Callable

from super_rag.ragi.invocation_ledger import DurableInvocationLedger
from super_rag.ragi.protected_artifacts import ProtectedArtifactStore
from super_rag.semantic.durability import (
    ApplicationEffectKind,
    ApplicationEffectRecord,
    ApplicationEffectState,
    DurableQuestionExecution,
    make_application_effect_id,
)


class DurablePublicationReconciliationError(RuntimeError):
    """A possibly applied local effect lacks a conclusive durable receipt."""


class DurablePublicationCoordinator:
    """Persist intent before a local effect and record one authenticated receipt."""

    def __init__(
        self,
        *,
        question_execution: DurableQuestionExecution,
        ledger: DurableInvocationLedger,
        artifacts: ProtectedArtifactStore,
        timestamp: Callable[[], str],
    ) -> None:
        self.question_execution = question_execution
        self.ledger = ledger
        self.artifacts = artifacts
        self.timestamp = timestamp

    def apply(
        self,
        *,
        effect_kind: ApplicationEffectKind,
        effect_ordinal: int,
        payload: bytes,
        payload_schema_id: str,
        prerequisite_effect_digests: tuple[str, ...] = (),
        critical: bool = True,
        apply_effect: Callable[[], str],
        reconcile_effect: Callable[[], str | None],
    ) -> str:
        artifact = self.artifacts.write(
            category="question-execution-results",
            artifact_id=(
                f"{self.question_execution.question_execution_id}:"
                f"{effect_kind.value}:{effect_ordinal}"
            ),
            payload=payload,
            schema_id=payload_schema_id,
        )
        effect = ApplicationEffectRecord(
            application_effect_id=make_application_effect_id(
                question_execution_id=self.question_execution.question_execution_id,
                effect_kind=effect_kind,
                effect_ordinal=effect_ordinal,
                payload_digest=artifact.content_digest,
                prerequisite_effect_digests=prerequisite_effect_digests,
            ),
            question_execution_id=self.question_execution.question_execution_id,
            effect_kind=effect_kind,
            effect_ordinal=effect_ordinal,
            critical=critical,
            payload=artifact,
            prerequisite_effect_digests=prerequisite_effect_digests,
            state=ApplicationEffectState.prepared,
            revision=0,
            created_at=self.timestamp(),
            updated_at=self.timestamp(),
        )
        existing = next(
            (
                item
                for item in self.ledger.application_effects_for_question(
                    self.question_execution.question_execution_id
                )
                if item.effect_kind == effect_kind
                and item.effect_ordinal == effect_ordinal
            ),
            None,
        )
        if existing is None:
            existing = self.ledger.prepare_application_effect(effect)
        elif existing.application_effect_id != effect.application_effect_id:
            self.ledger.prepare_application_effect(effect)
            raise AssertionError("conflicting effect preparation should have failed")
        if existing.state == ApplicationEffectState.applied:
            assert existing.receipt_digest is not None
            return existing.receipt_digest
        if existing.state == ApplicationEffectState.applying:
            reconciled = reconcile_effect()
            if reconciled is None:
                self._mark_reconciliation_required(existing)
                raise DurablePublicationReconciliationError(
                    "local publication effect may have been applied"
                )
            return self._mark_applied(existing, reconciled)
        if existing.state != ApplicationEffectState.prepared:
            raise DurablePublicationReconciliationError(
                f"local publication effect is {existing.state.value}"
            )
        applying = ApplicationEffectRecord.model_validate(
            {
                **existing.model_dump(mode="json"),
                "state": ApplicationEffectState.applying,
                "revision": existing.revision + 1,
                "updated_at": self.timestamp(),
            }
        )
        self.ledger.transition_application_effect(
            applying,
            expected_state=ApplicationEffectState.prepared,
            expected_revision=existing.revision,
            occurred_at=applying.updated_at,
            reason_code="local_effect_started",
        )
        try:
            receipt_digest = apply_effect()
        except BaseException:
            try:
                reconciled = reconcile_effect()
            except BaseException:
                self._mark_reconciliation_required(applying)
                raise
            if reconciled is not None:
                return self._mark_applied(applying, reconciled)
            self._mark_reconciliation_required(applying)
            raise
        return self._mark_applied(applying, receipt_digest)

    def stable_timestamp(self) -> str:
        """Return the question-bound timestamp used by replayable effects."""

        return self.question_execution.updated_at

    def prepared_payload(
        self,
        *,
        effect_kind: ApplicationEffectKind,
        effect_ordinal: int,
    ) -> bytes | None:
        """Return the authenticated first-prepared payload, when one exists."""

        existing = next(
            (
                item
                for item in self.ledger.application_effects_for_question(
                    self.question_execution.question_execution_id
                )
                if item.effect_kind == effect_kind
                and item.effect_ordinal == effect_ordinal
            ),
            None,
        )
        if existing is None:
            return None
        return self.artifacts.read(existing.payload)

    def applied_receipt_digests(self) -> tuple[str, ...]:
        """Return ordered receipts that may be prerequisites of a later effect."""

        return tuple(
            item.receipt_digest
            for item in self.ledger.application_effects_for_question(
                self.question_execution.question_execution_id
            )
            if item.state == ApplicationEffectState.applied
            and item.receipt_digest is not None
        )

    def _mark_applied(
        self,
        effect: ApplicationEffectRecord,
        receipt_digest: str,
    ) -> str:
        applied = ApplicationEffectRecord.model_validate(
            {
                **effect.model_dump(mode="json"),
                "state": ApplicationEffectState.applied,
                "revision": effect.revision + 1,
                "receipt_digest": receipt_digest,
                "updated_at": self.timestamp(),
            }
        )
        self.ledger.transition_application_effect(
            applied,
            expected_state=ApplicationEffectState.applying,
            expected_revision=effect.revision,
            occurred_at=applied.updated_at,
            reason_code="local_effect_receipt_authenticated",
        )
        return receipt_digest

    def _mark_reconciliation_required(self, effect: ApplicationEffectRecord) -> None:
        unresolved = ApplicationEffectRecord.model_validate(
            {
                **effect.model_dump(mode="json"),
                "state": ApplicationEffectState.reconciliation_required,
                "revision": effect.revision + 1,
                "reason_code": "local_effect_receipt_missing",
                "updated_at": self.timestamp(),
            }
        )
        self.ledger.transition_application_effect(
            unresolved,
            expected_state=ApplicationEffectState.applying,
            expected_revision=effect.revision,
            occurred_at=unresolved.updated_at,
            reason_code="local_effect_receipt_missing",
        )


__all__ = [
    "DurablePublicationCoordinator",
    "DurablePublicationReconciliationError",
]
