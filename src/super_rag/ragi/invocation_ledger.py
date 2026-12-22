"""Content-free SQLite authority for semantic invocations and local effects."""

from __future__ import annotations

import sqlite3
from itertools import pairwise

from super_rag.ragi.database import RagiDatabase
from super_rag.semantic.durability import (
    ApplicationEffectEvent,
    ApplicationEffectRecord,
    ApplicationEffectState,
    BudgetReservationState,
    DurableQuestionExecution,
    DurableQuestionExecutionState,
    DurableSemanticInvocation,
    InvocationState,
    SemanticBudgetReservation,
    SemanticInvocationEvent,
    SettlementKind,
    assert_application_effect_transition,
    assert_invocation_transition,
    assert_question_execution_transition,
)


class DurableSlotConflictError(RuntimeError):
    """A stable logical slot was rebound to different immutable inputs."""


class DurableStateConflictError(RuntimeError):
    """A durable record changed before a compare-and-swap transition."""


class DurableFigureImageLimitError(DurableSlotConflictError):
    """A question execution has already consumed three distinct image slots."""


_MAXIMUM_FIGURE_IMAGES_PER_QUESTION = 3


def _figure_image_digests(
    invocations: tuple[DurableSemanticInvocation, ...],
) -> frozenset[str]:
    return frozenset(
        invocation.ordered_input_artifact_digests[1]
        for invocation in invocations
        if invocation.semantic_task_kind == "figure-interpretation"
        and invocation.semantic_profile_id == "ragi-codex-semantic-pipeline.v81"
        and len(invocation.ordered_input_artifact_digests) >= 2
    )


class DurableInvocationLedger:
    """Serialize semantic-call and publication-effect state in SQLite."""

    def __init__(self, database: RagiDatabase) -> None:
        self.database = database
        self.database.initialize()

    def bind_question_execution(
        self,
        record: DurableQuestionExecution,
    ) -> DurableQuestionExecution:
        with self.database.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM question_executions "
                "WHERE question_execution_id = ? OR job_id = ? OR message_id = ?",
                (record.question_execution_id, record.job_id, record.message_id),
            ).fetchone()
            if row is None:
                raise KeyError(record.question_execution_id)
            if (
                str(row["question_execution_id"]) != record.question_execution_id
                or str(row["job_id"]) != record.job_id
                or str(row["message_id"]) != record.message_id
            ):
                raise DurableSlotConflictError("question execution binding conflicts")
            if row["record_json"] is not None:
                existing = DurableQuestionExecution.model_validate_json(
                    row["record_json"]
                )
                immutable_fields = (
                    "question_execution_id",
                    "job_id",
                    "message_id",
                    "session_id",
                    "submission_digest",
                    "question_digest",
                    "corpus_generation_id",
                    "corpus_root_digest",
                    "access_scope_digest",
                    "application_profile_id",
                    "application_profile_digest",
                    "semantic_profile_id",
                    "semantic_profile_digest",
                    "disclosure_authority_digest",
                    "created_at",
                )
                if any(
                    getattr(existing, field) != getattr(record, field)
                    for field in immutable_fields
                ):
                    raise DurableSlotConflictError("question execution record conflicts")
                return existing
            if (
                str(row["state"]) != DurableQuestionExecutionState.prepared.value
                or record.state != DurableQuestionExecutionState.prepared
                or int(row["revision"]) != 0
                or record.revision != 0
            ):
                raise DurableSlotConflictError(
                    "legacy question execution cannot accept a new durable record"
                )
            cursor = connection.execute(
                """
                UPDATE question_executions
                SET state = ?, revision = ?, updated_at = ?, record_json = ?
                WHERE question_execution_id = ? AND record_json IS NULL
                  AND state = ? AND revision = 0
                """,
                (
                    record.state.value,
                    record.revision,
                    record.updated_at,
                    record.model_dump_json(),
                    record.question_execution_id,
                    DurableQuestionExecutionState.prepared.value,
                ),
            )
            if cursor.rowcount != 1:
                raise DurableStateConflictError("question execution changed before binding")
        return record

    def get_question_execution(
        self,
        question_execution_id: str,
    ) -> DurableQuestionExecution:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT record_json FROM question_executions "
                "WHERE question_execution_id = ?",
                (question_execution_id,),
            ).fetchone()
        if row is None or row["record_json"] is None:
            raise KeyError(question_execution_id)
        return DurableQuestionExecution.model_validate_json(row["record_json"])

    def question_execution_for_job(
        self,
        job_id: str,
    ) -> DurableQuestionExecution | None:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT record_json FROM question_executions WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if row is None or row["record_json"] is None:
            return None
        return DurableQuestionExecution.model_validate_json(row["record_json"])

    def question_execution_state_for_job(
        self,
        job_id: str,
    ) -> DurableQuestionExecutionState | None:
        """Return the authoritative scalar state, including legacy unbound rows."""
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT state FROM question_executions WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if row is None:
            return None
        return DurableQuestionExecutionState(str(row["state"]))

    def all_question_executions(self) -> tuple[DurableQuestionExecution, ...]:
        with self.database.connect() as connection:
            rows = connection.execute(
                "SELECT record_json FROM question_executions "
                "WHERE record_json IS NOT NULL "
                "ORDER BY question_execution_id"
            ).fetchall()
        return tuple(
            DurableQuestionExecution.model_validate_json(row["record_json"])
            for row in rows
        )

    def transition_question_execution(
        self,
        updated: DurableQuestionExecution,
        *,
        expected_state: DurableQuestionExecutionState,
        expected_revision: int,
    ) -> DurableQuestionExecution:
        with self.database.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT record_json FROM question_executions "
                "WHERE question_execution_id = ?",
                (updated.question_execution_id,),
            ).fetchone()
            if row is None or row["record_json"] is None:
                raise KeyError(updated.question_execution_id)
            current = DurableQuestionExecution.model_validate_json(row["record_json"])
            if current.state != expected_state or current.revision != expected_revision:
                raise DurableStateConflictError("question execution state changed")
            if updated.revision != current.revision + 1:
                raise ValueError("question execution revision must increment by one")
            immutable = {
                key: value
                for key, value in current.model_dump(mode="json").items()
                if key
                not in {
                    "state",
                    "payload_retention_state",
                    "prepublication_artifact",
                    "final_result_digest",
                    "revision",
                    "updated_at",
                }
            }
            if any(
                updated.model_dump(mode="json")[key] != value
                for key, value in immutable.items()
            ):
                raise DurableSlotConflictError("question execution identity changed")
            assert_question_execution_transition(current.state, updated.state)
            cursor = connection.execute(
                """
                UPDATE question_executions
                SET state = ?, revision = ?, updated_at = ?, record_json = ?
                WHERE question_execution_id = ? AND state = ? AND revision = ?
                """,
                (
                    updated.state.value,
                    updated.revision,
                    updated.updated_at,
                    updated.model_dump_json(),
                    updated.question_execution_id,
                    expected_state.value,
                    expected_revision,
                ),
            )
            if cursor.rowcount != 1:
                raise DurableStateConflictError("question execution state changed")
        return updated

    def prepare_invocation(
        self,
        invocation: DurableSemanticInvocation,
        budget: SemanticBudgetReservation,
    ) -> DurableSemanticInvocation:
        if invocation.state != InvocationState.prepared or invocation.revision != 0:
            raise ValueError("new semantic invocation must be prepared at revision zero")
        if (
            budget.state != BudgetReservationState.reserved
            or budget.semantic_invocation_id != invocation.semantic_invocation_id
            or budget.question_execution_id != invocation.question_execution_id
            or budget.reservation_id != invocation.budget_reservation_id
        ):
            raise ValueError("semantic invocation requires its own reserved budget")
        with self.database.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            _require_bound_question_execution(
                connection,
                invocation.question_execution_id,
            )
            row = connection.execute(
                "SELECT record_json FROM semantic_invocations "
                "WHERE semantic_slot_id = ? OR semantic_invocation_id = ?",
                (invocation.semantic_slot_id, invocation.semantic_invocation_id),
            ).fetchone()
            if row is not None:
                existing = DurableSemanticInvocation.model_validate_json(
                    row["record_json"]
                )
                budget_row = connection.execute(
                    "SELECT record_json FROM semantic_budget_reservations "
                    "WHERE semantic_invocation_id = ?",
                    (existing.semantic_invocation_id,),
                ).fetchone()
                existing_budget = (
                    SemanticBudgetReservation.model_validate_json(
                        budget_row["record_json"]
                    )
                    if budget_row is not None
                    else None
                )
                if existing != invocation or existing_budget != budget:
                    raise DurableSlotConflictError(
                        "semantic slot is already bound to different immutable inputs"
                    )
                return existing
            if (
                invocation.semantic_task_kind == "figure-interpretation"
                and invocation.semantic_profile_id
                == "ragi-codex-semantic-pipeline.v81"
            ):
                question_rows = connection.execute(
                    "SELECT record_json FROM semantic_invocations "
                    "WHERE question_execution_id = ?",
                    (invocation.question_execution_id,),
                ).fetchall()
                existing_image_digests = _figure_image_digests(
                    tuple(
                        DurableSemanticInvocation.model_validate_json(
                            item["record_json"]
                        )
                        for item in question_rows
                    )
                )
                image_digest = invocation.ordered_input_artifact_digests[1]
                if (
                    image_digest not in existing_image_digests
                    and len(existing_image_digests)
                    >= _MAXIMUM_FIGURE_IMAGES_PER_QUESTION
                ):
                    raise DurableFigureImageLimitError(
                        "question execution has already consumed three distinct figure image slots"
                    )
            connection.execute(
                """
                INSERT INTO semantic_invocations(
                    semantic_invocation_id, semantic_slot_id, question_execution_id,
                    state, revision, updated_at, record_json
                ) VALUES(?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    invocation.semantic_invocation_id,
                    invocation.semantic_slot_id,
                    invocation.question_execution_id,
                    invocation.state.value,
                    invocation.revision,
                    invocation.prepared_at,
                    invocation.model_dump_json(),
                ),
            )
            self.database.inherit_operational_body_binding(
                connection,
                source_kind="question_execution",
                source_id=invocation.question_execution_id,
                target_kind="semantic_invocation",
                target_id=invocation.semantic_invocation_id,
                bound_at=invocation.prepared_at,
            )
            event = SemanticInvocationEvent.create(
                semantic_invocation_id=invocation.semantic_invocation_id,
                sequence=1,
                previous_state=None,
                next_state=InvocationState.prepared,
                occurred_at=invocation.prepared_at,
                reason_code="prepared",
                previous_event_digest=None,
            )
            _insert_invocation_event(connection, event)
            connection.execute(
                """
                INSERT INTO semantic_budget_reservations(
                    reservation_id, semantic_invocation_id, question_execution_id,
                    state, updated_at, record_json
                ) VALUES(?, ?, ?, ?, ?, ?)
                """,
                (
                    budget.reservation_id,
                    budget.semantic_invocation_id,
                    budget.question_execution_id,
                    budget.state.value,
                    budget.updated_at,
                    budget.model_dump_json(),
                ),
            )
            self.database.inherit_operational_body_binding(
                connection,
                source_kind="question_execution",
                source_id=budget.question_execution_id,
                target_kind="semantic_budget_reservation",
                target_id=budget.reservation_id,
                bound_at=budget.updated_at,
            )
        return invocation

    def get_invocation(self, semantic_invocation_id: str) -> DurableSemanticInvocation:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT record_json FROM semantic_invocations "
                "WHERE semantic_invocation_id = ?",
                (semantic_invocation_id,),
            ).fetchone()
            if row is None:
                raise KeyError(semantic_invocation_id)
            invocation = DurableSemanticInvocation.model_validate_json(
                row["record_json"]
            )
            _load_invocation_events(connection, semantic_invocation_id)
        return invocation

    def find_invocation_by_slot(
        self,
        semantic_slot_id: str,
    ) -> DurableSemanticInvocation | None:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT record_json FROM semantic_invocations WHERE semantic_slot_id = ?",
                (semantic_slot_id,),
            ).fetchone()
            if row is None:
                return None
            invocation = DurableSemanticInvocation.model_validate_json(
                row["record_json"]
            )
            _load_invocation_events(connection, invocation.semantic_invocation_id)
            return invocation

    def invocations_for_question(
        self,
        question_execution_id: str,
    ) -> tuple[DurableSemanticInvocation, ...]:
        with self.database.connect() as connection:
            rows = connection.execute(
                "SELECT record_json FROM semantic_invocations "
                "WHERE question_execution_id = ? ORDER BY semantic_slot_id",
                (question_execution_id,),
            ).fetchall()
            invocations = tuple(
                DurableSemanticInvocation.model_validate_json(row["record_json"])
                for row in rows
            )
            for invocation in invocations:
                _load_invocation_events(connection, invocation.semantic_invocation_id)
            return invocations

    def figure_image_digests_for_question(
        self,
        question_execution_id: str,
    ) -> frozenset[str]:
        """Return every distinct figure image slot consumed by one question."""

        return _figure_image_digests(
            self.invocations_for_question(question_execution_id)
        )

    def all_invocations(self) -> tuple[DurableSemanticInvocation, ...]:
        with self.database.connect() as connection:
            rows = connection.execute(
                "SELECT record_json FROM semantic_invocations "
                "ORDER BY semantic_invocation_id"
            ).fetchall()
        return tuple(
            DurableSemanticInvocation.model_validate_json(row["record_json"])
            for row in rows
        )

    def all_application_effects(self) -> tuple[ApplicationEffectRecord, ...]:
        with self.database.connect() as connection:
            rows = connection.execute(
                "SELECT record_json FROM application_effects "
                "ORDER BY application_effect_id"
            ).fetchall()
        return tuple(
            ApplicationEffectRecord.model_validate_json(row["record_json"])
            for row in rows
        )

    def get_budget_reservation(
        self,
        reservation_id: str,
    ) -> SemanticBudgetReservation:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT record_json FROM semantic_budget_reservations "
                "WHERE reservation_id = ?",
                (reservation_id,),
            ).fetchone()
        if row is None:
            raise KeyError(reservation_id)
        return SemanticBudgetReservation.model_validate_json(row["record_json"])

    def invocation_events(
        self,
        semantic_invocation_id: str,
    ) -> tuple[SemanticInvocationEvent, ...]:
        with self.database.connect() as connection:
            return _load_invocation_events(connection, semantic_invocation_id)

    def transition_invocation(
        self,
        updated: DurableSemanticInvocation,
        *,
        expected_state: InvocationState,
        expected_revision: int,
        occurred_at: str,
        reason_code: str,
    ) -> DurableSemanticInvocation:
        with self.database.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            _transition_invocation(
                connection,
                updated,
                expected_state=expected_state,
                expected_revision=expected_revision,
                occurred_at=occurred_at,
                reason_code=reason_code,
            )
        return updated

    def settle_invocation(
        self,
        updated: DurableSemanticInvocation,
        budget: SemanticBudgetReservation,
        *,
        expected_state: InvocationState,
        expected_revision: int,
        occurred_at: str,
        reason_code: str,
    ) -> DurableSemanticInvocation:
        if updated.state not in {
            InvocationState.completed,
            InvocationState.invalid,
            InvocationState.cancelled,
            InvocationState.failed,
        }:
            raise ValueError("settled invocation requires a non-indeterminate terminal state")
        if (
            budget.semantic_invocation_id != updated.semantic_invocation_id
            or budget.question_execution_id != updated.question_execution_id
            or budget.reservation_id != updated.budget_reservation_id
            or budget.state
            not in {BudgetReservationState.committed, BudgetReservationState.released}
        ):
            raise ValueError("settled invocation requires its own settled budget")
        with self.database.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            _transition_invocation(
                connection,
                updated,
                expected_state=expected_state,
                expected_revision=expected_revision,
                occurred_at=occurred_at,
                reason_code=reason_code,
            )
            row = connection.execute(
                "SELECT record_json FROM semantic_budget_reservations "
                "WHERE reservation_id = ?",
                (budget.reservation_id,),
            ).fetchone()
            if row is None:
                raise RuntimeError("semantic invocation has no budget reservation")
            current_budget = SemanticBudgetReservation.model_validate_json(
                row["record_json"]
            )
            if current_budget.state != BudgetReservationState.reserved:
                raise DurableStateConflictError("semantic budget was already settled")
            cursor = connection.execute(
                """
                UPDATE semantic_budget_reservations
                SET state = ?, updated_at = ?, record_json = ?
                WHERE reservation_id = ? AND state = ?
                """,
                (
                    budget.state.value,
                    budget.updated_at,
                    budget.model_dump_json(),
                    budget.reservation_id,
                    BudgetReservationState.reserved.value,
                ),
            )
            if cursor.rowcount != 1:
                raise DurableStateConflictError("semantic budget was already settled")
        return updated

    def recover_running_invocations(
        self,
        *,
        occurred_at: str,
    ) -> tuple[str, ...]:
        recovered: list[str] = []
        with self.database.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                "SELECT record_json FROM semantic_invocations WHERE state = ? "
                "ORDER BY semantic_invocation_id",
                (InvocationState.running.value,),
            ).fetchall()
            affected_questions: set[str] = set()
            for row in rows:
                current = DurableSemanticInvocation.model_validate_json(
                    row["record_json"]
                )
                terminal = DurableSemanticInvocation.model_validate(
                    {
                        **current.model_dump(mode="json"),
                        "state": InvocationState.external_execution_indeterminate,
                        "revision": current.revision + 1,
                        "provider_completed_at": None,
                        "output_receipt": None,
                        "typed_result": None,
                        "observed_input_tokens": None,
                        "observed_output_tokens": None,
                        "terminal_reason_code": "worker_restarted_after_provider_dispatch",
                    }
                )
                _transition_invocation(
                    connection,
                    terminal,
                    expected_state=InvocationState.running,
                    expected_revision=current.revision,
                    occurred_at=occurred_at,
                    reason_code="worker_restarted_after_provider_dispatch",
                )
                _charge_indeterminate_budget(
                    connection,
                    terminal,
                    occurred_at=occurred_at,
                )
                affected_questions.add(current.question_execution_id)
                recovered.append(current.semantic_invocation_id)
            for question_execution_id in sorted(affected_questions):
                _mark_question_execution_indeterminate(
                    connection,
                    question_execution_id,
                    occurred_at=occurred_at,
                )
        return tuple(recovered)

    def mark_invocation_indeterminate(
        self,
        semantic_invocation_id: str,
        *,
        occurred_at: str,
        reason_code: str,
    ) -> DurableSemanticInvocation:
        with self.database.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT record_json FROM semantic_invocations "
                "WHERE semantic_invocation_id = ?",
                (semantic_invocation_id,),
            ).fetchone()
            if row is None:
                raise KeyError(semantic_invocation_id)
            current = DurableSemanticInvocation.model_validate_json(row["record_json"])
            if current.state == InvocationState.external_execution_indeterminate:
                return current
            if current.state != InvocationState.running:
                raise DurableStateConflictError(
                    "only a running invocation can become indeterminate"
                )
            terminal = DurableSemanticInvocation.model_validate(
                {
                    **current.model_dump(mode="json"),
                    "state": InvocationState.external_execution_indeterminate,
                    "revision": current.revision + 1,
                    "provider_completed_at": None,
                    "output_receipt": None,
                    "typed_result": None,
                    "observed_input_tokens": None,
                    "observed_output_tokens": None,
                    "terminal_reason_code": reason_code,
                }
            )
            _transition_invocation(
                connection,
                terminal,
                expected_state=InvocationState.running,
                expected_revision=current.revision,
                occurred_at=occurred_at,
                reason_code=reason_code,
            )
            _charge_indeterminate_budget(
                connection,
                terminal,
                occurred_at=occurred_at,
            )
            _mark_question_execution_indeterminate(
                connection,
                current.question_execution_id,
                occurred_at=occurred_at,
            )
            return terminal

    def prepare_application_effect(
        self,
        effect: ApplicationEffectRecord,
    ) -> ApplicationEffectRecord:
        if effect.state != ApplicationEffectState.prepared or effect.revision != 0:
            raise ValueError("new application effect must be prepared at revision zero")
        with self.database.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            _require_bound_question_execution(connection, effect.question_execution_id)
            row = connection.execute(
                "SELECT record_json FROM application_effects "
                "WHERE application_effect_id = ? OR "
                "(question_execution_id = ? AND effect_kind = ? AND effect_ordinal = ?)",
                (
                    effect.application_effect_id,
                    effect.question_execution_id,
                    effect.effect_kind.value,
                    effect.effect_ordinal,
                ),
            ).fetchone()
            if row is not None:
                existing = ApplicationEffectRecord.model_validate_json(
                    row["record_json"]
                )
                if existing != effect:
                    raise DurableSlotConflictError(
                        "application effect slot is already bound differently"
                    )
                return existing
            connection.execute(
                """
                INSERT INTO application_effects(
                    application_effect_id, question_execution_id, effect_kind,
                    effect_ordinal, state, revision, updated_at, record_json
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    effect.application_effect_id,
                    effect.question_execution_id,
                    effect.effect_kind.value,
                    effect.effect_ordinal,
                    effect.state.value,
                    effect.revision,
                    effect.updated_at,
                    effect.model_dump_json(),
                ),
            )
            self.database.inherit_operational_body_binding(
                connection,
                source_kind="question_execution",
                source_id=effect.question_execution_id,
                target_kind="application_effect",
                target_id=effect.application_effect_id,
                bound_at=effect.updated_at,
            )
            event = ApplicationEffectEvent.create(
                application_effect_id=effect.application_effect_id,
                sequence=1,
                previous_state=None,
                next_state=ApplicationEffectState.prepared,
                occurred_at=effect.created_at,
                reason_code="prepared",
                previous_event_digest=None,
            )
            _insert_application_effect_event(connection, event)
        return effect

    def get_application_effect(
        self,
        application_effect_id: str,
    ) -> ApplicationEffectRecord:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT record_json FROM application_effects "
                "WHERE application_effect_id = ?",
                (application_effect_id,),
            ).fetchone()
            if row is None:
                raise KeyError(application_effect_id)
            effect = ApplicationEffectRecord.model_validate_json(row["record_json"])
            _load_application_effect_events(connection, application_effect_id)
        return effect

    def application_effects_for_question(
        self,
        question_execution_id: str,
    ) -> tuple[ApplicationEffectRecord, ...]:
        with self.database.connect() as connection:
            rows = connection.execute(
                "SELECT record_json FROM application_effects "
                "WHERE question_execution_id = ? ORDER BY effect_ordinal, effect_kind",
                (question_execution_id,),
            ).fetchall()
            effects = tuple(
                ApplicationEffectRecord.model_validate_json(row["record_json"])
                for row in rows
            )
            for effect in effects:
                _load_application_effect_events(connection, effect.application_effect_id)
            return effects

    def application_effect_events(
        self,
        application_effect_id: str,
    ) -> tuple[ApplicationEffectEvent, ...]:
        with self.database.connect() as connection:
            return _load_application_effect_events(connection, application_effect_id)

    def transition_application_effect(
        self,
        updated: ApplicationEffectRecord,
        *,
        expected_state: ApplicationEffectState,
        expected_revision: int,
        occurred_at: str,
        reason_code: str,
    ) -> ApplicationEffectRecord:
        with self.database.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT record_json FROM application_effects "
                "WHERE application_effect_id = ?",
                (updated.application_effect_id,),
            ).fetchone()
            if row is None:
                raise KeyError(updated.application_effect_id)
            current = ApplicationEffectRecord.model_validate_json(row["record_json"])
            if current.state != expected_state or current.revision != expected_revision:
                raise DurableStateConflictError("application effect state changed")
            if updated.revision != current.revision + 1:
                raise ValueError("application effect revision must increment by one")
            if (
                updated.application_effect_id != current.application_effect_id
                or updated.question_execution_id != current.question_execution_id
                or updated.payload != current.payload
                or updated.created_at != current.created_at
            ):
                raise DurableSlotConflictError("application effect identity changed")
            assert_application_effect_transition(current.state, updated.state)
            events = _load_application_effect_events(
                connection,
                updated.application_effect_id,
            )
            event = ApplicationEffectEvent.create(
                application_effect_id=updated.application_effect_id,
                sequence=len(events) + 1,
                previous_state=current.state,
                next_state=updated.state,
                occurred_at=occurred_at,
                reason_code=reason_code,
                previous_event_digest=events[-1].event_digest,
            )
            cursor = connection.execute(
                """
                UPDATE application_effects
                SET state = ?, revision = ?, updated_at = ?, record_json = ?
                WHERE application_effect_id = ? AND state = ? AND revision = ?
                """,
                (
                    updated.state.value,
                    updated.revision,
                    updated.updated_at,
                    updated.model_dump_json(),
                    updated.application_effect_id,
                    expected_state.value,
                    expected_revision,
                ),
            )
            if cursor.rowcount != 1:
                raise DurableStateConflictError("application effect state changed")
            _insert_application_effect_event(connection, event)
        return updated


def _require_bound_question_execution(
    connection: sqlite3.Connection,
    question_execution_id: str,
) -> DurableQuestionExecution:
    row = connection.execute(
        "SELECT record_json FROM question_executions WHERE question_execution_id = ?",
        (question_execution_id,),
    ).fetchone()
    if row is None or row["record_json"] is None:
        raise KeyError(question_execution_id)
    return DurableQuestionExecution.model_validate_json(row["record_json"])


def _transition_invocation(
    connection: sqlite3.Connection,
    updated: DurableSemanticInvocation,
    *,
    expected_state: InvocationState,
    expected_revision: int,
    occurred_at: str,
    reason_code: str,
) -> None:
    row = connection.execute(
        "SELECT record_json FROM semantic_invocations WHERE semantic_invocation_id = ?",
        (updated.semantic_invocation_id,),
    ).fetchone()
    if row is None:
        raise KeyError(updated.semantic_invocation_id)
    current = DurableSemanticInvocation.model_validate_json(row["record_json"])
    if current.state != expected_state or current.revision != expected_revision:
        raise DurableStateConflictError("semantic invocation state changed")
    if updated.revision != current.revision + 1:
        raise ValueError("semantic invocation revision must increment by one")
    if (
        updated.semantic_invocation_id != current.semantic_invocation_id
        or updated.semantic_slot_id != current.semantic_slot_id
        or updated.question_execution_id != current.question_execution_id
        or updated.prepared_at != current.prepared_at
    ):
        raise DurableSlotConflictError("semantic invocation identity changed")
    assert_invocation_transition(current.state, updated.state)
    events = _load_invocation_events(connection, updated.semantic_invocation_id)
    event = SemanticInvocationEvent.create(
        semantic_invocation_id=updated.semantic_invocation_id,
        sequence=len(events) + 1,
        previous_state=current.state,
        next_state=updated.state,
        occurred_at=occurred_at,
        reason_code=reason_code,
        previous_event_digest=events[-1].event_digest,
    )
    cursor = connection.execute(
        """
        UPDATE semantic_invocations
        SET state = ?, revision = ?, updated_at = ?, record_json = ?
        WHERE semantic_invocation_id = ? AND state = ? AND revision = ?
        """,
        (
            updated.state.value,
            updated.revision,
            occurred_at,
            updated.model_dump_json(),
            updated.semantic_invocation_id,
            expected_state.value,
            expected_revision,
        ),
    )
    if cursor.rowcount != 1:
        raise DurableStateConflictError("semantic invocation state changed")
    _insert_invocation_event(connection, event)


def _insert_invocation_event(
    connection: sqlite3.Connection,
    event: SemanticInvocationEvent,
) -> None:
    connection.execute(
        """
        INSERT INTO semantic_invocation_events(
            semantic_invocation_id, sequence, event_digest, state,
            occurred_at, record_json
        ) VALUES(?, ?, ?, ?, ?, ?)
        """,
        (
            event.semantic_invocation_id,
            event.sequence,
            event.event_digest,
            event.next_state.value,
            event.occurred_at,
            event.model_dump_json(),
        ),
    )


def _load_invocation_events(
    connection: sqlite3.Connection,
    semantic_invocation_id: str,
) -> tuple[SemanticInvocationEvent, ...]:
    rows = connection.execute(
        "SELECT record_json FROM semantic_invocation_events "
        "WHERE semantic_invocation_id = ? ORDER BY sequence",
        (semantic_invocation_id,),
    ).fetchall()
    events = tuple(
        SemanticInvocationEvent.model_validate_json(row["record_json"])
        for row in rows
    )
    if not events:
        raise RuntimeError("semantic invocation has no durable event chain")
    for before, after in pairwise(events):
        if (
            after.sequence != before.sequence + 1
            or after.previous_state != before.next_state
            or after.previous_event_digest != before.event_digest
        ):
            raise RuntimeError("semantic invocation event chain is invalid")
    return events


def _charge_indeterminate_budget(
    connection: sqlite3.Connection,
    invocation: DurableSemanticInvocation,
    *,
    occurred_at: str,
) -> None:
    row = connection.execute(
        "SELECT record_json FROM semantic_budget_reservations "
        "WHERE semantic_invocation_id = ?",
        (invocation.semantic_invocation_id,),
    ).fetchone()
    if row is None:
        raise RuntimeError("semantic invocation has no reserved budget")
    current = SemanticBudgetReservation.model_validate_json(row["record_json"])
    if current.state != BudgetReservationState.reserved:
        raise DurableStateConflictError("semantic budget was already settled")
    charged = SemanticBudgetReservation.model_validate(
        {
            **current.model_dump(mode="json"),
            "state": BudgetReservationState.charged_indeterminate,
            "observed_calls": None,
            "observed_input_tokens": None,
            "observed_output_tokens": None,
            "charged_calls": current.reserved_calls,
            "charged_input_tokens": current.reserved_input_tokens,
            "charged_output_tokens": current.reserved_output_tokens,
            "settlement_kind": SettlementKind.indeterminate_upper_bound,
            "updated_at": occurred_at,
        }
    )
    cursor = connection.execute(
        """
        UPDATE semantic_budget_reservations
        SET state = ?, updated_at = ?, record_json = ?
        WHERE reservation_id = ? AND state = ?
        """,
        (
            charged.state.value,
            charged.updated_at,
            charged.model_dump_json(),
            charged.reservation_id,
            BudgetReservationState.reserved.value,
        ),
    )
    if cursor.rowcount != 1:
        raise DurableStateConflictError("semantic budget was already settled")


def _mark_question_execution_indeterminate(
    connection: sqlite3.Connection,
    question_execution_id: str,
    *,
    occurred_at: str,
) -> None:
    current = _require_bound_question_execution(connection, question_execution_id)
    if current.state in {
        DurableQuestionExecutionState.completed,
        DurableQuestionExecutionState.terminal_failure,
        DurableQuestionExecutionState.external_execution_indeterminate,
        DurableQuestionExecutionState.legacy_completed_unreplayable,
    }:
        return
    terminal = DurableQuestionExecution.model_validate(
        {
            **current.model_dump(mode="json"),
            "state": DurableQuestionExecutionState.external_execution_indeterminate,
            "revision": current.revision + 1,
            "prepublication_artifact": None,
            "final_result_digest": None,
            "updated_at": occurred_at,
        }
    )
    cursor = connection.execute(
        """
        UPDATE question_executions
        SET state = ?, revision = ?, updated_at = ?, record_json = ?
        WHERE question_execution_id = ? AND state = ? AND revision = ?
        """,
        (
            terminal.state.value,
            terminal.revision,
            terminal.updated_at,
            terminal.model_dump_json(),
            terminal.question_execution_id,
            current.state.value,
            current.revision,
        ),
    )
    if cursor.rowcount != 1:
        raise DurableStateConflictError("question execution state changed")


def _insert_application_effect_event(
    connection: sqlite3.Connection,
    event: ApplicationEffectEvent,
) -> None:
    connection.execute(
        """
        INSERT INTO application_effect_events(
            application_effect_id, sequence, previous_state, next_state,
            occurred_at, reason_code, previous_event_digest, event_digest
        ) VALUES(?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            event.application_effect_id,
            event.sequence,
            event.previous_state.value if event.previous_state else None,
            event.next_state.value,
            event.occurred_at,
            event.reason_code,
            event.previous_event_digest,
            event.event_digest,
        ),
    )


def _load_application_effect_events(
    connection: sqlite3.Connection,
    application_effect_id: str,
) -> tuple[ApplicationEffectEvent, ...]:
    rows = connection.execute(
        "SELECT * FROM application_effect_events "
        "WHERE application_effect_id = ? ORDER BY sequence",
        (application_effect_id,),
    ).fetchall()
    events = tuple(
        ApplicationEffectEvent.model_validate(
            {
                "application_effect_id": row["application_effect_id"],
                "sequence": row["sequence"],
                "previous_state": row["previous_state"],
                "next_state": row["next_state"],
                "occurred_at": row["occurred_at"],
                "reason_code": row["reason_code"],
                "previous_event_digest": row["previous_event_digest"],
                "event_digest": row["event_digest"],
            }
        )
        for row in rows
    )
    if not events:
        raise RuntimeError("application effect has no durable event chain")
    for before, after in pairwise(events):
        if (
            after.sequence != before.sequence + 1
            or after.previous_state != before.next_state
            or after.previous_event_digest != before.event_digest
        ):
            raise RuntimeError("application effect event chain is invalid")
    return events


__all__ = [
    "DurableInvocationLedger",
    "DurableSlotConflictError",
    "DurableStateConflictError",
]
