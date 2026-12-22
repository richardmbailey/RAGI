"""Private, opt-in snapshots of semantic invocation identity and lifecycle."""

from __future__ import annotations

import threading
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field


class SemanticInvocationAuditLimits(BaseModel):
    """Bounds applied only when a caller explicitly enables audit capture."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    maximum_events: int = Field(default=2_048, ge=1, le=100_000)
    maximum_prompt_utf8_bytes: int = Field(default=256_000_000, ge=1, le=2_000_000_000)
    maximum_event_metadata_utf8_bytes: int = Field(default=8_000_000, ge=1, le=64_000_000)
    maximum_metadata_utf8_bytes: int = Field(default=256_000_000, ge=1, le=2_000_000_000)


class SemanticInvocationAuditEvent(BaseModel):
    """One immutable event; prompt text is absent from the ordinary model dump."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    event_ordinal: int = Field(ge=1)
    invocation_ordinal: int = Field(ge=1)
    event_kind: str = Field(min_length=1, max_length=80)
    request_id: str = Field(min_length=1, max_length=300)
    task_id: str = Field(min_length=1, max_length=300)
    task_kind: str = Field(min_length=1, max_length=100)
    semantic_profile_id: str = Field(min_length=1, max_length=300)

    base_prompt_digest: str | None = Field(default=None, max_length=80)
    base_prompt_characters: int | None = Field(default=None, ge=0)
    base_prompt_utf8_bytes: int | None = Field(default=None, ge=0)
    ordered_artifact_digests: tuple[str, ...] = Field(default_factory=tuple, max_length=1_000)
    disclosure_identity_json: str | None = Field(default=None, max_length=20_000_000)
    figure_source_binding_json: str | None = Field(default=None, max_length=20_000)
    figure_call_stage: str | None = Field(default=None, max_length=100)
    provider_identity_json: str | None = Field(default=None, max_length=20_000)
    registered_binding_json: str | None = Field(default=None, max_length=20_000)
    output_model_identity: str | None = Field(default=None, max_length=1_000)
    strict_output_schema_digest: str | None = Field(default=None, max_length=80)

    prompt_kind: str | None = Field(default=None, max_length=20)
    prompt_digest: str | None = Field(default=None, max_length=80)
    prompt_characters: int | None = Field(default=None, ge=0)
    prompt_utf8_bytes: int | None = Field(default=None, ge=0)
    captured_prompt: str | None = Field(default=None, exclude=True, repr=False)

    attempt_ordinal: int | None = Field(default=None, ge=1)
    call_record_json: str | None = Field(default=None, max_length=20_000_000)
    call_record_digest: str | None = Field(default=None, max_length=80)
    output_digest: str | None = Field(default=None, max_length=80)
    output_characters: int | None = Field(default=None, ge=0)
    output_utf8_bytes: int | None = Field(default=None, ge=0)
    validation_failure_codes: tuple[str, ...] = Field(default_factory=tuple, max_length=20)
    failure_code: str | None = Field(default=None, max_length=200)
    provider_started_ns: int | None = Field(default=None, ge=0)
    provider_completed_ns: int | None = Field(default=None, ge=0)

    owner_invocation_ordinal: int | None = Field(default=None, ge=1)
    result_invocation_digest: str | None = Field(default=None, max_length=80)

    def private_snapshot(self) -> dict[str, object]:
        """Return a serialization that deliberately includes captured prompt text."""

        snapshot = self.model_dump(mode="json")
        if self.captured_prompt is not None:
            snapshot["captured_prompt"] = self.captured_prompt
        return snapshot


class SemanticInvocationAuditSink(Protocol):
    def append(self, event: SemanticInvocationAuditEvent) -> None: ...


class InMemorySemanticInvocationAuditSink:
    """Collect private events for explicit pilot-side persistence after a request."""

    def __init__(self) -> None:
        self._events: list[SemanticInvocationAuditEvent] = []
        self._lock = threading.Lock()

    def append(self, event: SemanticInvocationAuditEvent) -> None:
        if not isinstance(event, SemanticInvocationAuditEvent):
            raise TypeError("semantic invocation audit sink requires typed events")
        with self._lock:
            self._events.append(event)

    def snapshot(self) -> tuple[dict[str, object], ...]:
        """Return event metadata without prompt text."""

        with self._lock:
            return tuple(event.model_dump(mode="json") for event in self._events)

    def private_snapshot(self) -> tuple[dict[str, object], ...]:
        """Return the explicit private export, including exact captured prompts."""

        with self._lock:
            return tuple(event.private_snapshot() for event in self._events)
