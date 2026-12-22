"""Deterministic state transitions, checkpoints, and replay."""

from __future__ import annotations

import copy
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from super_rag.retrieval.contracts import TerminalOutcomeKind, canonical_digest


class RunnerState(StrEnum):
    received = "received"
    request_validated = "request_validated"
    evidence_need_classified = "evidence_need_classified"
    plan_validated = "plan_validated"
    generation_pinned = "generation_pinned"
    retrieval_running = "retrieval_running"
    evidence_admitted = "evidence_admitted"
    structural_context_requested = "structural_context_requested"
    structural_context_recovered = "structural_context_recovered"
    structural_context_admitted = "structural_context_admitted"
    structural_context_reassessed = "structural_context_reassessed"
    coverage_assessed = "coverage_assessed"
    sufficiency_assessed = "sufficiency_assessed"
    claims_built = "claims_built"
    claims_verified = "claims_verified"
    answer_planned = "answer_planned"
    context_compiled = "context_compiled"
    answer_drafted = "answer_drafted"
    answer_audited = "answer_audited"
    disclosure_reviewed = "disclosure_reviewed"
    complete = "complete"
    partial = "partial"
    insufficient = "insufficient"
    no_evidence_lane_enabled = "no_evidence_lane_enabled"
    clarification_required = "clarification_required"
    confirmation_required = "confirmation_required"
    security_blocked = "security_blocked"
    unavailable = "unavailable"
    processing_limited = "processing_limited"
    cancelled = "cancelled"
    timeout = "timeout"
    internal_error = "internal_error"
    refused = "refused"


TERMINAL_STATES = frozenset(
    {
        RunnerState.complete,
        RunnerState.partial,
        RunnerState.insufficient,
        RunnerState.no_evidence_lane_enabled,
        RunnerState.clarification_required,
        RunnerState.confirmation_required,
        RunnerState.security_blocked,
        RunnerState.unavailable,
        RunnerState.processing_limited,
        RunnerState.cancelled,
        RunnerState.timeout,
        RunnerState.internal_error,
        RunnerState.refused,
    }
)

_WORKFLOW_TRANSITIONS: dict[RunnerState, frozenset[RunnerState]] = {
    RunnerState.received: frozenset({RunnerState.request_validated}),
    RunnerState.request_validated: frozenset({RunnerState.evidence_need_classified}),
    RunnerState.evidence_need_classified: frozenset({RunnerState.plan_validated}),
    RunnerState.plan_validated: frozenset({RunnerState.generation_pinned}),
    RunnerState.generation_pinned: frozenset({RunnerState.retrieval_running}),
    RunnerState.retrieval_running: frozenset({RunnerState.evidence_admitted}),
    RunnerState.evidence_admitted: frozenset(
        {RunnerState.coverage_assessed, RunnerState.structural_context_requested}
    ),
    RunnerState.structural_context_requested: frozenset(
        {RunnerState.structural_context_recovered}
    ),
    RunnerState.structural_context_recovered: frozenset(
        {RunnerState.structural_context_admitted}
    ),
    RunnerState.structural_context_admitted: frozenset(
        {RunnerState.structural_context_reassessed}
    ),
    RunnerState.structural_context_reassessed: frozenset(
        {RunnerState.coverage_assessed, RunnerState.structural_context_requested}
    ),
    RunnerState.coverage_assessed: frozenset(
        {RunnerState.retrieval_running, RunnerState.sufficiency_assessed}
    ),
    RunnerState.sufficiency_assessed: frozenset(
        {RunnerState.retrieval_running, RunnerState.claims_built}
    ),
    RunnerState.claims_built: frozenset({RunnerState.claims_verified}),
    RunnerState.claims_verified: frozenset(
        {RunnerState.retrieval_running, RunnerState.answer_planned}
    ),
    RunnerState.answer_planned: frozenset({RunnerState.context_compiled}),
    RunnerState.context_compiled: frozenset({RunnerState.answer_drafted}),
    RunnerState.answer_drafted: frozenset({RunnerState.answer_audited}),
    RunnerState.answer_audited: frozenset(
        {RunnerState.answer_drafted, RunnerState.disclosure_reviewed}
    ),
    RunnerState.disclosure_reviewed: frozenset(),
}

_NON_TERMINAL_STATES = frozenset(_WORKFLOW_TRANSITIONS)

TERMINAL_TRANSITION_TABLE: dict[TerminalOutcomeKind, frozenset[RunnerState]] = {
    TerminalOutcomeKind.completed: frozenset({RunnerState.disclosure_reviewed}),
    TerminalOutcomeKind.partial_answer: frozenset({RunnerState.disclosure_reviewed}),
    TerminalOutcomeKind.insufficient_evidence: frozenset(
        {
            RunnerState.evidence_admitted,
            RunnerState.structural_context_requested,
            RunnerState.structural_context_recovered,
            RunnerState.structural_context_admitted,
            RunnerState.structural_context_reassessed,
            RunnerState.coverage_assessed,
            RunnerState.sufficiency_assessed,
            RunnerState.claims_verified,
            RunnerState.disclosure_reviewed,
        }
    ),
    TerminalOutcomeKind.no_evidence_lane_enabled: frozenset({RunnerState.generation_pinned}),
    TerminalOutcomeKind.clarification_required: frozenset(
        {
            RunnerState.request_validated,
            RunnerState.evidence_need_classified,
            RunnerState.plan_validated,
            RunnerState.disclosure_reviewed,
        }
    ),
    TerminalOutcomeKind.confirmation_required: frozenset(
        {RunnerState.plan_validated, RunnerState.disclosure_reviewed}
    ),
    TerminalOutcomeKind.security_blocked: _NON_TERMINAL_STATES,
    TerminalOutcomeKind.provider_unavailable: frozenset(
        {
            RunnerState.evidence_need_classified,
            RunnerState.generation_pinned,
            RunnerState.retrieval_running,
            RunnerState.evidence_admitted,
            RunnerState.coverage_assessed,
            RunnerState.sufficiency_assessed,
            RunnerState.claims_built,
            RunnerState.claims_verified,
            RunnerState.answer_planned,
            RunnerState.context_compiled,
            RunnerState.answer_drafted,
            RunnerState.answer_audited,
            RunnerState.disclosure_reviewed,
        }
    ),
    TerminalOutcomeKind.cancelled: _NON_TERMINAL_STATES,
    TerminalOutcomeKind.timeout: frozenset(_NON_TERMINAL_STATES - {RunnerState.received}),
    TerminalOutcomeKind.processing_limited: _NON_TERMINAL_STATES,
    TerminalOutcomeKind.internal_error: _NON_TERMINAL_STATES,
    TerminalOutcomeKind.refused: frozenset(
        {
            RunnerState.received,
            RunnerState.request_validated,
            RunnerState.evidence_need_classified,
            RunnerState.plan_validated,
            RunnerState.disclosure_reviewed,
        }
    ),
}

_TERMINAL_STATE_BY_OUTCOME: dict[TerminalOutcomeKind, RunnerState] = {
    TerminalOutcomeKind.completed: RunnerState.complete,
    TerminalOutcomeKind.partial_answer: RunnerState.partial,
    TerminalOutcomeKind.insufficient_evidence: RunnerState.insufficient,
    TerminalOutcomeKind.no_evidence_lane_enabled: RunnerState.no_evidence_lane_enabled,
    TerminalOutcomeKind.clarification_required: RunnerState.clarification_required,
    TerminalOutcomeKind.confirmation_required: RunnerState.confirmation_required,
    TerminalOutcomeKind.security_blocked: RunnerState.security_blocked,
    TerminalOutcomeKind.provider_unavailable: RunnerState.unavailable,
    TerminalOutcomeKind.cancelled: RunnerState.cancelled,
    TerminalOutcomeKind.timeout: RunnerState.timeout,
    TerminalOutcomeKind.processing_limited: RunnerState.processing_limited,
    TerminalOutcomeKind.internal_error: RunnerState.internal_error,
    TerminalOutcomeKind.refused: RunnerState.refused,
}


def terminal_state_for_outcome(kind: TerminalOutcomeKind) -> RunnerState:
    return _TERMINAL_STATE_BY_OUTCOME[kind]


LEGAL_TRANSITIONS: dict[RunnerState, frozenset[RunnerState]] = {
    state: frozenset(
        set(destinations)
        | {
            terminal_state_for_outcome(kind)
            for kind, sources in TERMINAL_TRANSITION_TABLE.items()
            if state in sources
        }
    )
    for state, destinations in _WORKFLOW_TRANSITIONS.items()
}
LEGAL_TRANSITIONS.update({state: frozenset() for state in TERMINAL_STATES})


class IllegalTransitionError(ValueError):
    """Raised before an event can change authoritative runner state."""


_REDACTED_KEY_PARTS = (
    "answer",
    "authorization",
    "content",
    "cookie",
    "credential",
    "password",
    "prompt",
    "query",
    "secret",
    "text",
    "token",
)


def _redact_metadata(value: Any) -> Any:
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for raw_key, raw_value in sorted(value.items(), key=lambda item: str(item[0])):
            key = str(raw_key)
            if any(part in key.casefold() for part in _REDACTED_KEY_PARTS):
                result[key] = "[redacted]"
            else:
                result[key] = _redact_metadata(raw_value)
        return result
    if isinstance(value, list | tuple):
        return [_redact_metadata(item) for item in value]
    if value is None or isinstance(value, bool | int | float | str):
        return value
    return f"[{type(value).__name__}]"


class RunnerEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    event_id: str = Field(min_length=1, max_length=300)
    request_id: str = Field(min_length=1, max_length=200)
    sequence: int = Field(ge=1)
    from_state: RunnerState
    to_state: RunnerState
    cause: str = Field(min_length=1, max_length=500)
    input_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=1_000)
    output_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=1_000)
    policy_version: str = Field(min_length=1, max_length=200)
    remaining_budget_ms: int = Field(ge=0)
    generation_id: str | None = Field(default=None, max_length=200)
    diagnostics: dict[str, Any] = Field(default_factory=dict, max_length=100)
    snapshot_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")

    @field_validator("input_ids", "output_ids")
    @classmethod
    def _unique_ids(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = tuple(item.strip() for item in value if item.strip())
        if len(cleaned) != len(set(cleaned)):
            raise ValueError("runner event identity lists must be unique")
        return cleaned

    @field_validator("diagnostics", mode="before")
    @classmethod
    def _redact(cls, value: Any) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise TypeError("runner event diagnostics must be an object")
        redacted = _redact_metadata(value)
        assert isinstance(redacted, dict)
        return redacted

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


class RunnerCheckpoint(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str = Field(min_length=1, max_length=200)
    sequence: int = Field(ge=0)
    state: RunnerState
    remaining_budget_ms: int = Field(ge=0)
    generation_id: str | None = Field(default=None, max_length=200)
    transition_event_digests: tuple[str, ...] = Field(default_factory=tuple, max_length=1_000)
    snapshot_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


class RunnerSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    request_id: str = Field(min_length=1, max_length=200)
    state: RunnerState = RunnerState.received
    remaining_budget_ms: int = Field(ge=0)
    generation_id: str | None = Field(default=None, max_length=200)
    sequence: int = Field(default=0, ge=0)
    retrieval_rounds: int = Field(default=0, ge=0)
    answer_revisions: int = Field(default=0, ge=0)
    event_digests: list[str] = Field(default_factory=list, max_length=1_000)
    checkpoints: list[RunnerCheckpoint] = Field(default_factory=list, max_length=1_000)


def _snapshot_payload(snapshot: RunnerSnapshot) -> dict[str, Any]:
    return {
        "request_id": snapshot.request_id,
        "state": snapshot.state.value,
        "remaining_budget_ms": snapshot.remaining_budget_ms,
        "generation_id": snapshot.generation_id,
        "sequence": snapshot.sequence,
        "retrieval_rounds": snapshot.retrieval_rounds,
        "answer_revisions": snapshot.answer_revisions,
        "event_digests": list(snapshot.event_digests),
    }


def snapshot_digest(snapshot: RunnerSnapshot) -> str:
    return canonical_digest(_snapshot_payload(snapshot))


def new_snapshot(*, request_id: str, total_budget_ms: int) -> RunnerSnapshot:
    return RunnerSnapshot(request_id=request_id, remaining_budget_ms=total_budget_ms)


def validate_transition(
    from_state: RunnerState,
    to_state: RunnerState,
    *,
    outcome_kind: TerminalOutcomeKind | None = None,
) -> None:
    if from_state in TERMINAL_STATES:
        raise IllegalTransitionError(f"terminal state {from_state.value!r} has no successors")
    if to_state not in LEGAL_TRANSITIONS[from_state]:
        raise IllegalTransitionError(
            f"illegal runner transition: {from_state.value} -> {to_state.value}"
        )
    if to_state in TERMINAL_STATES:
        if outcome_kind is None:
            raise IllegalTransitionError("terminal transitions require a terminal outcome kind")
        expected = terminal_state_for_outcome(outcome_kind)
        if to_state != expected:
            raise IllegalTransitionError(
                f"outcome {outcome_kind.value!r} requires terminal state {expected.value!r}"
            )
        if from_state not in TERMINAL_TRANSITION_TABLE[outcome_kind]:
            raise IllegalTransitionError(
                f"outcome {outcome_kind.value!r} is not legal from {from_state.value!r}"
            )
    elif outcome_kind is not None:
        raise IllegalTransitionError("non-terminal transitions cannot carry a terminal outcome")


def apply_transition(
    snapshot: RunnerSnapshot,
    to_state: RunnerState,
    *,
    cause: str,
    policy_version: str,
    remaining_budget_ms: int,
    generation_id: str | None = None,
    input_ids: tuple[str, ...] = (),
    output_ids: tuple[str, ...] = (),
    diagnostics: dict[str, Any] | None = None,
    outcome_kind: TerminalOutcomeKind | None = None,
) -> RunnerEvent:
    """Validate and apply one authoritative transition, then checkpoint it."""

    validate_transition(snapshot.state, to_state, outcome_kind=outcome_kind)
    if remaining_budget_ms > snapshot.remaining_budget_ms:
        raise IllegalTransitionError("remaining request budget cannot increase")
    if snapshot.generation_id is not None and generation_id not in {
        None,
        snapshot.generation_id,
    }:
        raise IllegalTransitionError("a request cannot switch its pinned generation")

    before = snapshot.state
    next_sequence = snapshot.sequence + 1
    preview = copy.deepcopy(snapshot)
    preview.state = to_state
    preview.remaining_budget_ms = remaining_budget_ms
    preview.sequence = next_sequence
    if generation_id is not None:
        preview.generation_id = generation_id
    if to_state == RunnerState.retrieval_running:
        preview.retrieval_rounds += 1
    if before == RunnerState.answer_audited and to_state == RunnerState.answer_drafted:
        preview.answer_revisions += 1
    preview_digest = snapshot_digest(preview)
    event = RunnerEvent(
        event_id=f"{snapshot.request_id}:event:{next_sequence:04d}",
        request_id=snapshot.request_id,
        sequence=next_sequence,
        from_state=before,
        to_state=to_state,
        cause=cause,
        input_ids=input_ids,
        output_ids=output_ids,
        policy_version=policy_version,
        remaining_budget_ms=remaining_budget_ms,
        generation_id=preview.generation_id,
        diagnostics=diagnostics or {},
        snapshot_digest=preview_digest,
    )

    snapshot.state = preview.state
    snapshot.remaining_budget_ms = preview.remaining_budget_ms
    snapshot.generation_id = preview.generation_id
    snapshot.sequence = preview.sequence
    snapshot.retrieval_rounds = preview.retrieval_rounds
    snapshot.answer_revisions = preview.answer_revisions
    snapshot.event_digests.append(event.digest)
    if snapshot.sequence != len(snapshot.event_digests):
        raise IllegalTransitionError("runner snapshot sequence differs from event count")
    checkpoint_snapshot_digest = snapshot_digest(snapshot)
    snapshot.checkpoints.append(
        RunnerCheckpoint(
            request_id=snapshot.request_id,
            sequence=snapshot.sequence,
            state=snapshot.state,
            remaining_budget_ms=snapshot.remaining_budget_ms,
            generation_id=snapshot.generation_id,
            transition_event_digests=tuple(snapshot.event_digests),
            snapshot_digest=checkpoint_snapshot_digest,
        )
    )
    return event


def replay_events(
    *,
    request_id: str,
    total_budget_ms: int,
    events: tuple[RunnerEvent, ...] | list[RunnerEvent],
) -> RunnerSnapshot:
    snapshot = new_snapshot(request_id=request_id, total_budget_ms=total_budget_ms)
    for expected_sequence, event in enumerate(events, start=1):
        if event.request_id != request_id or event.sequence != expected_sequence:
            raise IllegalTransitionError("event stream identity or sequence is invalid")
        outcome_kind = None
        if event.to_state in TERMINAL_STATES:
            matching = [
                kind
                for kind, terminal_state in _TERMINAL_STATE_BY_OUTCOME.items()
                if terminal_state == event.to_state
            ]
            if len(matching) != 1:
                raise IllegalTransitionError("terminal event does not resolve to one outcome kind")
            outcome_kind = matching[0]
        replayed = apply_transition(
            snapshot,
            event.to_state,
            cause=event.cause,
            policy_version=event.policy_version,
            remaining_budget_ms=event.remaining_budget_ms,
            generation_id=event.generation_id,
            input_ids=event.input_ids,
            output_ids=event.output_ids,
            diagnostics=event.diagnostics,
            outcome_kind=outcome_kind,
        )
        if replayed != event:
            raise IllegalTransitionError(f"event {event.event_id!r} is not deterministic")
    return snapshot


__all__ = [
    "LEGAL_TRANSITIONS",
    "TERMINAL_STATES",
    "TERMINAL_TRANSITION_TABLE",
    "IllegalTransitionError",
    "RunnerCheckpoint",
    "RunnerEvent",
    "RunnerSnapshot",
    "RunnerState",
    "apply_transition",
    "new_snapshot",
    "replay_events",
    "snapshot_digest",
    "terminal_state_for_outcome",
    "validate_transition",
]
