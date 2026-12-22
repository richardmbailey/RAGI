"""Content-free durable identities and state contracts for semantic execution."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from super_rag.retrieval.contracts import canonical_digest

SHA256_PATTERN = r"^sha256:[0-9a-f]{64}$"


class _FrozenRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class InvocationState(StrEnum):
    prepared = "prepared"
    admitted = "admitted"
    running = "running"
    output_received = "output_received"
    completed = "completed"
    invalid = "invalid"
    cancelled = "cancelled"
    failed = "failed"
    external_execution_indeterminate = "external_execution_indeterminate"


INVOCATION_TRANSITIONS: dict[InvocationState, frozenset[InvocationState]] = {
    InvocationState.prepared: frozenset(
        {InvocationState.admitted, InvocationState.cancelled, InvocationState.failed}
    ),
    InvocationState.admitted: frozenset(
        {InvocationState.running, InvocationState.cancelled, InvocationState.failed}
    ),
    InvocationState.running: frozenset(
        {
            InvocationState.output_received,
            InvocationState.external_execution_indeterminate,
        }
    ),
    InvocationState.output_received: frozenset(
        {
            InvocationState.completed,
            InvocationState.invalid,
            InvocationState.failed,
        }
    ),
    InvocationState.completed: frozenset(),
    InvocationState.invalid: frozenset(),
    InvocationState.cancelled: frozenset(),
    InvocationState.failed: frozenset(),
    InvocationState.external_execution_indeterminate: frozenset(),
}


def assert_invocation_transition(before: InvocationState, after: InvocationState) -> None:
    if after not in INVOCATION_TRANSITIONS[before]:
        raise ValueError(
            f"illegal semantic invocation transition: {before.value} -> {after.value}"
        )


class DurableQuestionExecutionState(StrEnum):
    prepared = "prepared"
    running = "running"
    prepublication_ready = "prepublication_ready"
    publishing = "publishing"
    completed = "completed"
    terminal_failure = "terminal_failure"
    external_execution_indeterminate = "external_execution_indeterminate"
    legacy_completed_unreplayable = "legacy_completed_unreplayable"


QUESTION_EXECUTION_TRANSITIONS: dict[
    DurableQuestionExecutionState,
    frozenset[DurableQuestionExecutionState],
] = {
    DurableQuestionExecutionState.prepared: frozenset(
        {
            DurableQuestionExecutionState.running,
            DurableQuestionExecutionState.terminal_failure,
        }
    ),
    DurableQuestionExecutionState.running: frozenset(
        {
            DurableQuestionExecutionState.prepublication_ready,
            DurableQuestionExecutionState.terminal_failure,
            DurableQuestionExecutionState.external_execution_indeterminate,
        }
    ),
    DurableQuestionExecutionState.prepublication_ready: frozenset(
        {
            DurableQuestionExecutionState.publishing,
            DurableQuestionExecutionState.terminal_failure,
        }
    ),
    DurableQuestionExecutionState.publishing: frozenset(
        {
            DurableQuestionExecutionState.completed,
            DurableQuestionExecutionState.terminal_failure,
        }
    ),
    DurableQuestionExecutionState.completed: frozenset(),
    DurableQuestionExecutionState.terminal_failure: frozenset(),
    DurableQuestionExecutionState.external_execution_indeterminate: frozenset(),
    DurableQuestionExecutionState.legacy_completed_unreplayable: frozenset(),
}


def assert_question_execution_transition(
    before: DurableQuestionExecutionState,
    after: DurableQuestionExecutionState,
) -> None:
    if after not in QUESTION_EXECUTION_TRANSITIONS[before]:
        raise ValueError(
            f"illegal question execution transition: {before.value} -> {after.value}"
        )


class BudgetReservationState(StrEnum):
    reserved = "reserved"
    committed = "committed"
    released = "released"
    charged_indeterminate = "charged_indeterminate"


class SettlementKind(StrEnum):
    observed = "observed"
    completed_upper_bound = "completed_upper_bound"
    unused_released = "unused_released"
    indeterminate_upper_bound = "indeterminate_upper_bound"


class ApplicationEffectState(StrEnum):
    prepared = "prepared"
    applying = "applying"
    applied = "applied"
    skipped = "skipped"
    failed = "failed"
    reconciliation_required = "reconciliation_required"


class ApplicationEffectKind(StrEnum):
    wiki_publication = "wiki_publication"
    question_graph_publication = "question_graph_publication"
    question_report = "question_report"
    chat_finalization = "chat_finalization"


APPLICATION_EFFECT_TRANSITIONS: dict[
    ApplicationEffectState, frozenset[ApplicationEffectState]
] = {
    ApplicationEffectState.prepared: frozenset(
        {
            ApplicationEffectState.applying,
            ApplicationEffectState.skipped,
            ApplicationEffectState.failed,
        }
    ),
    ApplicationEffectState.applying: frozenset(
        {
            ApplicationEffectState.applied,
            ApplicationEffectState.failed,
            ApplicationEffectState.reconciliation_required,
        }
    ),
    ApplicationEffectState.applied: frozenset(),
    ApplicationEffectState.skipped: frozenset(),
    ApplicationEffectState.failed: frozenset(),
    ApplicationEffectState.reconciliation_required: frozenset(),
}


def assert_application_effect_transition(
    before: ApplicationEffectState,
    after: ApplicationEffectState,
) -> None:
    if after not in APPLICATION_EFFECT_TRANSITIONS[before]:
        raise ValueError(
            f"illegal application effect transition: {before.value} -> {after.value}"
        )


def _prefixed_digest(prefix: str, payload: Mapping[str, object]) -> str:
    return f"{prefix}:{canonical_digest(dict(payload))}"


def make_question_execution_id(job_id: str, message_id: str) -> str:
    return _prefixed_digest(
        "question-execution",
        {
            "schema_version": "ragi-question-execution-id.v1",
            "job_id": job_id,
            "message_id": message_id,
        },
    )


def make_semantic_slot_id(
    question_execution_id: str,
    logical_task_path: str,
    provider_retry_ordinal: int,
) -> str:
    return _prefixed_digest(
        "semantic-slot",
        {
            "schema_version": "ragi-semantic-slot-id.v1",
            "question_execution_id": question_execution_id,
            "logical_task_path": logical_task_path,
            "provider_retry_ordinal": provider_retry_ordinal,
        },
    )


_INVOCATION_ID_FIELDS = (
    "semantic_slot_id",
    "semantic_task_kind",
    "semantic_profile_id",
    "semantic_profile_digest",
    "task_binding_digest",
    "provider_identity_digest",
    "corpus_generation_id",
    "corpus_root_digest",
    "access_scope_digest",
    "disclosure_authority_digest",
    "disclosure_manifest_digest",
    "prompt_digest",
    "ordered_input_artifact_digests",
    "output_schema_digest",
    "budget_reservation_id",
)


def make_semantic_invocation_id(values: Mapping[str, object]) -> str:
    payload = {field: values[field] for field in _INVOCATION_ID_FIELDS}
    payload["schema_version"] = "ragi-semantic-invocation-id.v1"
    ordered = payload["ordered_input_artifact_digests"]
    if isinstance(ordered, tuple):
        payload["ordered_input_artifact_digests"] = list(ordered)
    return _prefixed_digest("semantic-invocation", payload)


def make_application_effect_id(
    *,
    question_execution_id: str,
    effect_kind: ApplicationEffectKind,
    effect_ordinal: int,
    payload_digest: str,
    prerequisite_effect_digests: Sequence[str],
) -> str:
    return _prefixed_digest(
        "application-effect",
        {
            "schema_version": "ragi-application-effect-id.v1",
            "question_execution_id": question_execution_id,
            "effect_kind": effect_kind.value,
            "effect_ordinal": effect_ordinal,
            "payload_digest": payload_digest,
            "prerequisite_effect_digests": list(prerequisite_effect_digests),
        },
    )


class DurableArtifactReference(_FrozenRecord):
    schema_version: Literal["ragi-durable-artifact-reference.v1"] = (
        "ragi-durable-artifact-reference.v1"
    )
    relative_path: str = Field(max_length=1_000)
    content_digest: str = Field(pattern=SHA256_PATTERN)
    byte_count: int = Field(ge=0, le=1_000_000_000)
    schema_id: str = Field(min_length=1, max_length=200)

    @field_validator("relative_path")
    @classmethod
    def _path_is_confined(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError("durable artifact requires a confined relative path")
        if path.parts[0] != "state":
            raise ValueError("durable artifact requires a confined relative path under state")
        return path.as_posix()


class SemanticProviderOutputReceipt(_FrozenRecord):
    schema_version: Literal["ragi-semantic-provider-output-receipt.v1"] = (
        "ragi-semantic-provider-output-receipt.v1"
    )
    semantic_invocation_id: str = Field(min_length=1, max_length=200)
    raw_output: DurableArtifactReference
    exit_code: int
    output_complete: bool
    provider_completed_at: str = Field(min_length=1, max_length=100)
    receipt_digest: str = Field(pattern=SHA256_PATTERN)

    @classmethod
    def create(
        cls,
        *,
        semantic_invocation_id: str,
        raw_output: DurableArtifactReference,
        exit_code: int,
        output_complete: bool,
        provider_completed_at: str,
    ) -> SemanticProviderOutputReceipt:
        payload = {
            "schema_version": "ragi-semantic-provider-output-receipt.v1",
            "semantic_invocation_id": semantic_invocation_id,
            "raw_output": raw_output.model_dump(mode="json"),
            "exit_code": exit_code,
            "output_complete": output_complete,
            "provider_completed_at": provider_completed_at,
        }
        return cls.model_validate(
            {**payload, "receipt_digest": canonical_digest(payload)}
        )

    @model_validator(mode="after")
    def _receipt_is_closed(self) -> SemanticProviderOutputReceipt:
        if self.receipt_digest != canonical_digest(
            self.model_dump(mode="json", exclude={"receipt_digest"})
        ):
            raise ValueError("semantic provider output receipt digest differs")
        if self.output_complete != (self.exit_code == 0):
            raise ValueError("semantic provider output completion differs from exit code")
        return self


class DurableQuestionExecution(_FrozenRecord):
    schema_version: Literal["ragi-question-execution.v1"] = (
        "ragi-question-execution.v1"
    )
    question_execution_id: str = Field(min_length=1, max_length=200)
    job_id: str = Field(min_length=1, max_length=300)
    message_id: str = Field(min_length=1, max_length=300)
    session_id: str = Field(min_length=1, max_length=300)
    submission_digest: str = Field(pattern=SHA256_PATTERN)
    question_digest: str = Field(pattern=SHA256_PATTERN)
    corpus_generation_id: str = Field(min_length=1, max_length=300)
    corpus_root_digest: str = Field(pattern=SHA256_PATTERN)
    access_scope_digest: str = Field(pattern=SHA256_PATTERN)
    application_profile_id: str = Field(min_length=1, max_length=300)
    application_profile_digest: str = Field(pattern=SHA256_PATTERN)
    semantic_profile_id: str = Field(min_length=1, max_length=300)
    semantic_profile_digest: str = Field(pattern=SHA256_PATTERN)
    disclosure_authority_digest: str = Field(pattern=SHA256_PATTERN)
    state: DurableQuestionExecutionState
    payload_retention_state: Literal[
        "retained",
        "purged_after_finalization",
        "purged_by_corpus_mutation",
        "legacy_no_payload",
    ]
    prepublication_artifact: DurableArtifactReference | None = None
    final_result_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    revision: int = Field(ge=0)
    created_at: str = Field(min_length=1, max_length=100)
    updated_at: str = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def _identity_state_and_retention_are_closed(self) -> DurableQuestionExecution:
        if self.question_execution_id != make_question_execution_id(
            self.job_id,
            self.message_id,
        ):
            raise ValueError("question-execution identity is invalid")
        if self.state == DurableQuestionExecutionState.completed:
            if self.final_result_digest is None:
                raise ValueError("completed question execution requires a final result")
        elif self.final_result_digest is not None:
            raise ValueError("only a completed question execution may bind a final result")
        if self.payload_retention_state != "retained" and (
            self.prepublication_artifact is not None
        ):
            raise ValueError("purged payload cannot retain an artifact reference")
        if self.prepublication_artifact is not None and self.state not in {
            DurableQuestionExecutionState.prepublication_ready,
            DurableQuestionExecutionState.publishing,
        }:
            raise ValueError("prepublication artifact requires a publication state")
        return self


class DurableSemanticInvocation(_FrozenRecord):
    schema_version: Literal["ragi-semantic-invocation.v1"] = (
        "ragi-semantic-invocation.v1"
    )
    semantic_invocation_id: str = Field(min_length=1, max_length=200)
    semantic_slot_id: str = Field(min_length=1, max_length=200)
    question_execution_id: str = Field(min_length=1, max_length=200)
    logical_task_path: str = Field(min_length=1, max_length=500)
    provider_retry_ordinal: int = Field(ge=1, le=100)
    semantic_task_kind: str = Field(min_length=1, max_length=200)
    semantic_profile_id: str = Field(min_length=1, max_length=300)
    semantic_profile_digest: str = Field(pattern=SHA256_PATTERN)
    task_binding_digest: str = Field(pattern=SHA256_PATTERN)
    provider_identity_digest: str = Field(pattern=SHA256_PATTERN)
    corpus_generation_id: str = Field(min_length=1, max_length=300)
    corpus_root_digest: str = Field(pattern=SHA256_PATTERN)
    access_scope_digest: str = Field(pattern=SHA256_PATTERN)
    disclosure_authority_digest: str = Field(pattern=SHA256_PATTERN)
    disclosure_manifest_digest: str = Field(pattern=SHA256_PATTERN)
    prompt_digest: str = Field(pattern=SHA256_PATTERN)
    prompt_artifact: DurableArtifactReference | None = None
    ordered_input_artifact_digests: tuple[str, ...]
    output_schema_digest: str = Field(pattern=SHA256_PATTERN)
    budget_reservation_id: str = Field(min_length=1, max_length=300)
    state: InvocationState
    revision: int = Field(ge=0)
    provider_dispatch_possible: bool = False
    output_receipt: DurableArtifactReference | None = None
    typed_result: DurableArtifactReference | None = None
    observed_input_tokens: int | None = Field(default=None, ge=0)
    observed_output_tokens: int | None = Field(default=None, ge=0)
    prepared_at: str = Field(min_length=1, max_length=100)
    provider_started_at: str | None = Field(default=None, max_length=100)
    provider_completed_at: str | None = Field(default=None, max_length=100)
    terminal_reason_code: str | None = Field(default=None, max_length=200)

    @field_validator("ordered_input_artifact_digests")
    @classmethod
    def _input_digests_are_valid(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for digest in value:
            if not digest.startswith("sha256:") or len(digest) != 71:
                raise ValueError("ordered input artifact digests must be SHA-256")
        return value

    @model_validator(mode="after")
    def _identity_and_result_are_closed(self) -> DurableSemanticInvocation:
        if self.semantic_slot_id != make_semantic_slot_id(
            self.question_execution_id,
            self.logical_task_path,
            self.provider_retry_ordinal,
        ):
            raise ValueError("semantic slot identity is invalid")
        if self.semantic_invocation_id != make_semantic_invocation_id(
            self.model_dump(mode="json")
        ):
            raise ValueError("semantic invocation identity is invalid")
        if self.prompt_artifact is not None and (
            not self.ordered_input_artifact_digests
            or self.ordered_input_artifact_digests[0]
            != self.prompt_artifact.content_digest
        ):
            raise ValueError("semantic prompt artifact is not bound to the invocation")
        if self.provider_completed_at is not None and self.provider_started_at is None:
            raise ValueError("provider completion requires provider start")
        if (
            self.provider_started_at is not None
            and self.provider_completed_at is not None
            and self.provider_completed_at < self.provider_started_at
        ):
            raise ValueError("provider completion cannot precede provider start")
        if self.state == InvocationState.external_execution_indeterminate:
            if not self.provider_dispatch_possible:
                raise ValueError("indeterminate invocation requires possible dispatch")
            if any(
                value is not None
                for value in (
                    self.output_receipt,
                    self.typed_result,
                    self.observed_input_tokens,
                    self.observed_output_tokens,
                )
            ):
                raise ValueError("indeterminate invocation cannot claim output or observed usage")
        if self.state == InvocationState.completed:
            if not (
                self.provider_dispatch_possible
                and self.output_receipt is not None
                and self.typed_result is not None
                and self.provider_started_at
                and self.provider_completed_at
            ):
                raise ValueError(
                    "completed invocation requires dispatch, output, typed result, and timing"
                )
        elif self.typed_result is not None:
            raise ValueError("only a completed invocation may bind a typed result")
        if self.state == InvocationState.output_received and not (
            self.provider_dispatch_possible
            and self.output_receipt is not None
            and self.provider_started_at
            and self.provider_completed_at
        ):
            raise ValueError(
                "received invocation requires dispatch, output receipt, and timing"
            )
        if self.state not in {
            InvocationState.output_received,
            InvocationState.completed,
            InvocationState.invalid,
            InvocationState.failed,
        }:
            if self.output_receipt is not None:
                raise ValueError("only received or completed invocation may bind output")
        if self.state == InvocationState.prepared and self.provider_dispatch_possible:
            raise ValueError("prepared invocation cannot claim possible dispatch")
        if self.state == InvocationState.running and not (
            self.provider_dispatch_possible and self.provider_started_at
        ):
            raise ValueError("running invocation requires a recorded dispatch boundary")
        return self


class SemanticInvocationEvent(_FrozenRecord):
    schema_version: Literal["ragi-semantic-invocation-event.v1"] = (
        "ragi-semantic-invocation-event.v1"
    )
    semantic_invocation_id: str = Field(min_length=1, max_length=200)
    sequence: int = Field(ge=1)
    previous_state: InvocationState | None
    next_state: InvocationState
    occurred_at: str = Field(min_length=1, max_length=100)
    reason_code: str = Field(min_length=1, max_length=200)
    previous_event_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    event_digest: str = Field(pattern=SHA256_PATTERN)

    @classmethod
    def create(
        cls,
        *,
        semantic_invocation_id: str,
        sequence: int,
        previous_state: InvocationState | None,
        next_state: InvocationState,
        occurred_at: str,
        reason_code: str,
        previous_event_digest: str | None,
    ) -> SemanticInvocationEvent:
        payload = {
            "schema_version": "ragi-semantic-invocation-event.v1",
            "semantic_invocation_id": semantic_invocation_id,
            "sequence": sequence,
            "previous_state": previous_state.value if previous_state else None,
            "next_state": next_state.value,
            "occurred_at": occurred_at,
            "reason_code": reason_code,
            "previous_event_digest": previous_event_digest,
        }
        return cls.model_validate(
            {**payload, "event_digest": canonical_digest(payload)}
        )

    @model_validator(mode="after")
    def _digest_and_sequence_are_closed(self) -> SemanticInvocationEvent:
        payload = self.model_dump(mode="json", exclude={"event_digest"})
        if self.event_digest != canonical_digest(payload):
            raise ValueError("semantic invocation event digest is invalid")
        if self.sequence == 1:
            if self.previous_state is not None or self.previous_event_digest is not None:
                raise ValueError("first event cannot claim predecessor state or digest")
            if self.next_state != InvocationState.prepared:
                raise ValueError("first event must create a prepared invocation")
        else:
            if self.previous_state is None or self.previous_event_digest is None:
                raise ValueError("later events require predecessor state and digest")
            assert_invocation_transition(self.previous_state, self.next_state)
        return self


class SemanticBudgetReservation(_FrozenRecord):
    schema_version: Literal["ragi-semantic-budget-reservation.v1"] = (
        "ragi-semantic-budget-reservation.v1"
    )
    reservation_id: str = Field(min_length=1, max_length=300)
    question_execution_id: str = Field(min_length=1, max_length=200)
    semantic_invocation_id: str = Field(min_length=1, max_length=200)
    wave_id: str | None = Field(default=None, max_length=300)
    state: BudgetReservationState
    reserved_calls: int = Field(ge=1, le=100)
    reserved_attempts: int = Field(ge=1, le=100)
    reserved_input_tokens: int = Field(ge=0)
    reserved_output_tokens: int = Field(ge=0)
    reserved_wall_time_ms: int = Field(ge=0)
    observed_calls: int | None = Field(default=None, ge=0)
    observed_input_tokens: int | None = Field(default=None, ge=0)
    observed_output_tokens: int | None = Field(default=None, ge=0)
    charged_calls: int = Field(ge=0)
    charged_input_tokens: int = Field(ge=0)
    charged_output_tokens: int = Field(ge=0)
    settlement_kind: SettlementKind | None = None
    created_at: str = Field(min_length=1, max_length=100)
    updated_at: str = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def _settlement_is_closed(self) -> SemanticBudgetReservation:
        if self.state == BudgetReservationState.reserved:
            if self.settlement_kind is not None:
                raise ValueError("reserved budget cannot be settled")
        elif self.settlement_kind is None:
            raise ValueError("settled budget requires a settlement kind")
        if self.state == BudgetReservationState.charged_indeterminate:
            if self.settlement_kind != SettlementKind.indeterminate_upper_bound:
                raise ValueError("indeterminate budget requires upper-bound settlement")
            if any(
                value is not None
                for value in (
                    self.observed_calls,
                    self.observed_input_tokens,
                    self.observed_output_tokens,
                )
            ):
                raise ValueError("indeterminate budget cannot claim observed usage")
            if (
                self.charged_calls != self.reserved_calls
                or self.charged_input_tokens != self.reserved_input_tokens
                or self.charged_output_tokens != self.reserved_output_tokens
            ):
                raise ValueError("indeterminate budget must charge the reserved upper bound")
        elif self.state == BudgetReservationState.committed:
            if self.settlement_kind == SettlementKind.observed:
                if any(
                    value is None
                    for value in (
                        self.observed_calls,
                        self.observed_input_tokens,
                        self.observed_output_tokens,
                    )
                ):
                    raise ValueError("observed settlement requires observed usage")
                if (
                    self.charged_calls != self.observed_calls
                    or self.charged_input_tokens != self.observed_input_tokens
                    or self.charged_output_tokens != self.observed_output_tokens
                ):
                    raise ValueError("committed budget charge differs from observed usage")
            elif self.settlement_kind == SettlementKind.completed_upper_bound:
                if self.observed_calls != 1:
                    raise ValueError("completed upper-bound settlement requires one call")
                if (
                    self.charged_calls != self.reserved_calls
                    or self.charged_input_tokens != self.reserved_input_tokens
                    or self.charged_output_tokens != self.reserved_output_tokens
                ):
                    raise ValueError("completed upper-bound settlement must charge its reserve")
            else:
                raise ValueError("committed budget requires a completed settlement")
        elif self.state == BudgetReservationState.released and any(
            value != 0
            for value in (
                self.charged_calls,
                self.charged_input_tokens,
                self.charged_output_tokens,
            )
        ):
            raise ValueError("released budget cannot retain a charge")
        return self


class ApplicationEffectRecord(_FrozenRecord):
    schema_version: Literal["ragi-application-effect.v1"] = "ragi-application-effect.v1"
    application_effect_id: str = Field(min_length=1, max_length=200)
    question_execution_id: str = Field(min_length=1, max_length=200)
    effect_kind: ApplicationEffectKind
    effect_ordinal: int = Field(ge=1, le=100)
    critical: bool
    payload: DurableArtifactReference
    prerequisite_effect_digests: tuple[str, ...] = ()
    state: ApplicationEffectState
    revision: int = Field(ge=0)
    receipt_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    reason_code: str | None = Field(default=None, max_length=200)
    created_at: str = Field(min_length=1, max_length=100)
    updated_at: str = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def _identity_and_terminal_receipt_are_closed(self) -> ApplicationEffectRecord:
        expected = make_application_effect_id(
            question_execution_id=self.question_execution_id,
            effect_kind=self.effect_kind,
            effect_ordinal=self.effect_ordinal,
            payload_digest=self.payload.content_digest,
            prerequisite_effect_digests=self.prerequisite_effect_digests,
        )
        if self.application_effect_id != expected:
            raise ValueError("application effect identity is invalid")
        if self.state == ApplicationEffectState.applied and self.receipt_digest is None:
            raise ValueError("applied application effect requires a receipt")
        if self.state != ApplicationEffectState.applied and self.receipt_digest is not None:
            raise ValueError("only an applied application effect may bind a receipt")
        return self


class ApplicationEffectEvent(_FrozenRecord):
    schema_version: Literal["ragi-application-effect-event.v1"] = (
        "ragi-application-effect-event.v1"
    )
    application_effect_id: str = Field(min_length=1, max_length=200)
    sequence: int = Field(ge=1)
    previous_state: ApplicationEffectState | None
    next_state: ApplicationEffectState
    occurred_at: str = Field(min_length=1, max_length=100)
    reason_code: str = Field(min_length=1, max_length=200)
    previous_event_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    event_digest: str = Field(pattern=SHA256_PATTERN)

    @classmethod
    def create(
        cls,
        *,
        application_effect_id: str,
        sequence: int,
        previous_state: ApplicationEffectState | None,
        next_state: ApplicationEffectState,
        occurred_at: str,
        reason_code: str,
        previous_event_digest: str | None,
    ) -> ApplicationEffectEvent:
        payload = {
            "schema_version": "ragi-application-effect-event.v1",
            "application_effect_id": application_effect_id,
            "sequence": sequence,
            "previous_state": previous_state.value if previous_state else None,
            "next_state": next_state.value,
            "occurred_at": occurred_at,
            "reason_code": reason_code,
            "previous_event_digest": previous_event_digest,
        }
        return cls.model_validate(
            {**payload, "event_digest": canonical_digest(payload)}
        )

    @model_validator(mode="after")
    def _digest_and_sequence_are_closed(self) -> ApplicationEffectEvent:
        payload = self.model_dump(mode="json", exclude={"event_digest"})
        if self.event_digest != canonical_digest(payload):
            raise ValueError("application effect event digest is invalid")
        if self.sequence == 1:
            if self.previous_state is not None or self.previous_event_digest is not None:
                raise ValueError("first application effect event cannot claim a predecessor")
            if self.next_state != ApplicationEffectState.prepared:
                raise ValueError("first application effect event must create a prepared effect")
        else:
            if self.previous_state is None or self.previous_event_digest is None:
                raise ValueError("later application effect events require a predecessor")
            assert_application_effect_transition(self.previous_state, self.next_state)
        return self


__all__ = [
    "APPLICATION_EFFECT_TRANSITIONS",
    "INVOCATION_TRANSITIONS",
    "QUESTION_EXECUTION_TRANSITIONS",
    "ApplicationEffectEvent",
    "ApplicationEffectKind",
    "ApplicationEffectRecord",
    "ApplicationEffectState",
    "BudgetReservationState",
    "DurableArtifactReference",
    "DurableQuestionExecution",
    "DurableQuestionExecutionState",
    "DurableSemanticInvocation",
    "InvocationState",
    "SemanticBudgetReservation",
    "SemanticInvocationEvent",
    "SemanticProviderOutputReceipt",
    "SettlementKind",
    "assert_application_effect_transition",
    "assert_invocation_transition",
    "assert_question_execution_transition",
    "make_application_effect_id",
    "make_question_execution_id",
    "make_semantic_invocation_id",
    "make_semantic_slot_id",
]
