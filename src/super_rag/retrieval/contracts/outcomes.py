"""Canonical route and terminal-outcome contracts."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import Field, field_validator, model_validator

from super_rag.retrieval.contracts.base import CanonicalContract
from super_rag.retrieval.contracts.status import CanonicalTerminalStatus


class RequestRoute(StrEnum):
    rag = "rag"
    unsupported = "unsupported"


class TerminalOutcomeKind(StrEnum):
    completed = "completed"
    partial_answer = "partial_answer"
    insufficient_evidence = "insufficient_evidence"
    no_evidence_lane_enabled = "no_evidence_lane_enabled"
    clarification_required = "clarification_required"
    confirmation_required = "confirmation_required"
    security_blocked = "security_blocked"
    provider_unavailable = "provider_unavailable"
    cancelled = "cancelled"
    timeout = "timeout"
    processing_limited = "processing_limited"
    internal_error = "internal_error"
    refused = "refused"


_TERMINAL_STATUS_BY_KIND: dict[TerminalOutcomeKind, CanonicalTerminalStatus] = {
    TerminalOutcomeKind.completed: CanonicalTerminalStatus.complete,
    TerminalOutcomeKind.partial_answer: CanonicalTerminalStatus.partial,
    TerminalOutcomeKind.insufficient_evidence: CanonicalTerminalStatus.insufficient,
    TerminalOutcomeKind.no_evidence_lane_enabled: CanonicalTerminalStatus.insufficient,
    TerminalOutcomeKind.clarification_required: CanonicalTerminalStatus.partial,
    TerminalOutcomeKind.confirmation_required: CanonicalTerminalStatus.partial,
    TerminalOutcomeKind.security_blocked: CanonicalTerminalStatus.security_blocked,
    TerminalOutcomeKind.provider_unavailable: CanonicalTerminalStatus.unavailable,
    TerminalOutcomeKind.cancelled: CanonicalTerminalStatus.refused,
    TerminalOutcomeKind.timeout: CanonicalTerminalStatus.unavailable,
    TerminalOutcomeKind.processing_limited: CanonicalTerminalStatus.unavailable,
    TerminalOutcomeKind.internal_error: CanonicalTerminalStatus.error,
    TerminalOutcomeKind.refused: CanonicalTerminalStatus.refused,
}


class TerminalOutcome(CanonicalContract):
    request_id: str = Field(min_length=1, max_length=200)
    generation_id: str = Field(min_length=1, max_length=200)
    kind: TerminalOutcomeKind
    status: CanonicalTerminalStatus
    evidence_ids: list[str] = Field(default_factory=list, max_length=600)
    answer_text: str | None = Field(default=None, max_length=100_000)
    user_message: str | None = Field(default=None, max_length=20_000)
    retryable: bool = False
    diagnostics: dict[str, Any] = Field(default_factory=dict, max_length=200)

    @model_validator(mode="after")
    def _status_matches_kind(self) -> TerminalOutcome:
        expected = _TERMINAL_STATUS_BY_KIND[self.kind]
        if self.status != expected:
            raise ValueError(
                f"terminal status {self.status.value!r} is inconsistent with outcome kind "
                f"{self.kind.value!r}"
            )
        return self

    @field_validator("evidence_ids")
    @classmethod
    def _unique_ids(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value if item.strip()]
        if len(cleaned) != len(set(cleaned)):
            raise ValueError("terminal outcome evidence IDs must be unique")
        return cleaned

    @model_validator(mode="after")
    def _validate_payload(self) -> TerminalOutcome:
        answer = (self.answer_text or "").strip()
        message = (self.user_message or "").strip()
        if self.kind in {
            TerminalOutcomeKind.completed,
            TerminalOutcomeKind.partial_answer,
        }:
            if not answer:
                raise ValueError(f"{self.kind.value} outcomes require answer_text")
            object.__setattr__(self, "answer_text", answer)
            if self.kind == TerminalOutcomeKind.partial_answer:
                if not message:
                    raise ValueError("partial-answer outcomes require a limitation message")
                object.__setattr__(self, "user_message", message)
        else:
            if answer:
                raise ValueError(f"{self.kind.value} outcomes cannot contain answer_text")
            if not message:
                raise ValueError(f"{self.kind.value} outcomes require user_message")
            object.__setattr__(self, "user_message", message)
        if (
            self.kind
            not in {
                TerminalOutcomeKind.completed,
                TerminalOutcomeKind.partial_answer,
                TerminalOutcomeKind.insufficient_evidence,
            }
            and self.evidence_ids
        ):
            raise ValueError(f"{self.kind.value} outcomes cannot bind evidence IDs")
        return self


__all__ = ["RequestRoute", "TerminalOutcome", "TerminalOutcomeKind"]
