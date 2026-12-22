"""Versioned, source-safe trace events for referenced-figure reading."""

from __future__ import annotations

import threading
from enum import StrEnum
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.answer_trace import AnswerTrace, TraceStage
from super_rag.retrieval.contracts import text_digest
from super_rag.retrieval.referenced_figure_reading import (
    ReferencedFigureReadingResponse,
    referenced_figure_image_task_id,
)
from super_rag.retrieval.referenced_figure_shortlist import ReferencedFigureSelectedImage

_SHA256_PATTERN = r"^sha256:[0-9a-f]{64}$"


class ReferencedFigureTraceReadStatus(StrEnum):
    success = "success"
    revalidation_failed = "revalidation_failed"
    invalid_output = "invalid_output"
    unavailable = "unavailable"
    timeout = "timeout"
    budget_failure = "budget_failure"
    cancelled = "cancelled"
    dispatch_rejected = "dispatch_rejected"


_READ_LIMITATION_BY_STATUS = {
    ReferencedFigureTraceReadStatus.revalidation_failed: (
        "referenced_figure_dispatch_revalidation_failed"
    ),
    ReferencedFigureTraceReadStatus.invalid_output: (
        "referenced_figure_dispatch_invalid_output"
    ),
    ReferencedFigureTraceReadStatus.unavailable: "referenced_figure_dispatch_unavailable",
    ReferencedFigureTraceReadStatus.timeout: "referenced_figure_dispatch_timeout",
    ReferencedFigureTraceReadStatus.budget_failure: (
        "referenced_figure_dispatch_budget_failure"
    ),
    ReferencedFigureTraceReadStatus.cancelled: "referenced_figure_dispatch_cancelled",
    ReferencedFigureTraceReadStatus.dispatch_rejected: "referenced_figure_dispatch_rejected",
}


class ReferencedFigureTraceBatchStatus(StrEnum):
    empty = "empty"
    shortlist_failed = "shortlist_failed"
    complete = "complete"
    partial = "partial"
    cancelled = "cancelled"


class ReferencedFigureTraceAdmissionDecision(StrEnum):
    admitted = "admitted"
    failed = "failed"
    unrelated = "unrelated"
    uncertain = "uncertain"
    unreadable = "unreadable"


class ReferencedFigureTraceIdentity(BaseModel):
    """Content-safe identity for one selected image and its verified source."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ordinal: int = Field(ge=1, le=3)
    task_id: str = Field(pattern=r"^referenced-figure-image:[0-9a-f]{64}$")
    selected_image: ReferencedFigureSelectedImage
    document_raw_digest: str = Field(pattern=_SHA256_PATTERN)
    figure_element_id: str = Field(min_length=1, max_length=500)
    caption_element_id: str = Field(min_length=1, max_length=500)
    caption_content_digest: str = Field(pattern=_SHA256_PATTERN)
    image_sha256: str = Field(pattern=_SHA256_PATTERN)
    asset_id: str = Field(pattern=r"^marker-figure-[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _identity_is_closed(self) -> ReferencedFigureTraceIdentity:
        if (
            self.selected_image.image_sha256 != self.image_sha256
            or self.task_id != referenced_figure_image_task_id(self.image_sha256)
            or self.asset_id
            != "marker-figure-" + self.image_sha256.removeprefix("sha256:")
        ):
            raise ValueError("figure trace identity differs from its selected image")
        return self


class ReferencedFigureImageVerifiedTracePayload(BaseModel):
    """Image bytes were reopened and matched the authenticated digest."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    event_type: Literal["referenced_figure_image_verified"] = (
        "referenced_figure_image_verified"
    )
    identity: ReferencedFigureTraceIdentity
    exact_prompt: str = Field(min_length=1)
    prompt_digest: str = Field(pattern=_SHA256_PATTERN)
    prompt_characters: int = Field(gt=0)
    verification_duration_ms: float = Field(ge=0)
    image_digest_verified: Literal[True] = True
    source_image_bytes_embedded: Literal[False] = False

    @model_validator(mode="after")
    def _prompt_identity_is_exact(self) -> ReferencedFigureImageVerifiedTracePayload:
        if (
            text_digest(self.exact_prompt) != self.prompt_digest
            or len(self.exact_prompt) != self.prompt_characters
        ):
            raise ValueError("figure trace prompt identity differs from its exact prompt")
        return self


class ReferencedFigureReadTerminalTracePayload(BaseModel):
    """Terminal parsed result or typed failure for one selected image."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    event_type: Literal["referenced_figure_read_terminal"] = (
        "referenced_figure_read_terminal"
    )
    identity: ReferencedFigureTraceIdentity
    status: ReferencedFigureTraceReadStatus
    image_digest_verified: bool
    prompt_digest: str | None = Field(default=None, pattern=_SHA256_PATTERN)
    prompt_characters: int | None = Field(default=None, gt=0)
    duration_ms: float = Field(ge=0)
    runtime_invoke_count: int = Field(ge=0, le=1)
    attempt_count: int | None = Field(default=None, ge=1, le=1)
    output_digest: str | None = Field(default=None, pattern=_SHA256_PATTERN)
    invocation_digest: str | None = Field(default=None, pattern=_SHA256_PATTERN)
    parsed_response: ReferencedFigureReadingResponse | None = None
    limitation_code: str | None = Field(default=None, min_length=1, max_length=100)

    @model_validator(mode="after")
    def _terminal_result_is_closed(self) -> ReferencedFigureReadTerminalTracePayload:
        if (self.prompt_digest is None) != (self.prompt_characters is None):
            raise ValueError("figure read trace prompt identity is partial")
        result_values = (
            self.attempt_count,
            self.output_digest,
            self.invocation_digest,
            self.parsed_response,
        )
        if self.status == ReferencedFigureTraceReadStatus.success:
            if (
                not self.image_digest_verified
                or self.runtime_invoke_count != 1
                or self.prompt_digest is None
                or any(value is None for value in result_values)
                or self.limitation_code is not None
            ):
                raise ValueError("successful figure read trace lacks its complete result")
        elif any(value is not None for value in result_values):
            raise ValueError("failed figure read trace cannot contain a parsed result")
        elif self.limitation_code is None:
            raise ValueError("failed figure read trace requires a limitation code")
        elif self.limitation_code != _READ_LIMITATION_BY_STATUS[self.status]:
            raise ValueError("figure read trace limitation differs from its status")
        if self.status == ReferencedFigureTraceReadStatus.revalidation_failed:
            if self.image_digest_verified or self.runtime_invoke_count != 0:
                raise ValueError("revalidation failure cannot claim a verified image call")
        elif not self.image_digest_verified or self.runtime_invoke_count != 1:
            raise ValueError("post-verification figure failure requires one image call")
        return self


class ReferencedFigureTraceReadSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    ordinal: int = Field(ge=1, le=3)
    image_sha256: str = Field(pattern=_SHA256_PATTERN)
    status: ReferencedFigureTraceReadStatus


class ReferencedFigureDispatchTerminalTracePayload(BaseModel):
    """Terminal state for the whole bounded image-dispatch batch."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    event_type: Literal["referenced_figure_dispatch_terminal"] = (
        "referenced_figure_dispatch_terminal"
    )
    status: ReferencedFigureTraceBatchStatus
    reads: tuple[ReferencedFigureTraceReadSummary, ...] = Field(max_length=3)
    duration_ms: float = Field(ge=0)
    limitation_code: str | None = Field(default=None, min_length=1, max_length=100)

    @model_validator(mode="after")
    def _batch_terminal_is_closed(self) -> ReferencedFigureDispatchTerminalTracePayload:
        ordinals = tuple(item.ordinal for item in self.reads)
        if ordinals != tuple(range(1, len(self.reads) + 1)):
            raise ValueError("figure dispatch trace reads are not a chronological prefix")
        if self.status in {
            ReferencedFigureTraceBatchStatus.complete,
            ReferencedFigureTraceBatchStatus.empty,
        }:
            if self.limitation_code is not None:
                raise ValueError("successful or empty dispatch trace cannot have a limitation")
        elif self.limitation_code is None:
            raise ValueError("failed dispatch trace requires a limitation code")
        return self


class ReferencedFigureTraceAdmission(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    read_ordinal: int = Field(ge=1, le=3)
    image_sha256: str = Field(pattern=_SHA256_PATTERN)
    decision: ReferencedFigureTraceAdmissionDecision
    evidence_ids: tuple[str, ...] = Field(max_length=100)
    limitation_code: str | None = Field(default=None, min_length=1, max_length=100)

    @model_validator(mode="after")
    def _admission_is_closed(self) -> ReferencedFigureTraceAdmission:
        if self.decision == ReferencedFigureTraceAdmissionDecision.admitted:
            if not self.evidence_ids or self.limitation_code is not None:
                raise ValueError("admitted figure trace requires evidence IDs")
        elif self.evidence_ids or self.limitation_code is None:
            raise ValueError("non-admitted figure trace requires one limitation")
        return self


class ReferencedFigureObservationAdmissionTracePayload(BaseModel):
    """Per-read evidence-admission decisions written before sufficiency."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    event_type: Literal["referenced_figure_observation_admission"] = (
        "referenced_figure_observation_admission"
    )
    status: Literal["completed", "failed"]
    batch_status: ReferencedFigureTraceBatchStatus
    admissions: tuple[ReferencedFigureTraceAdmission, ...] = Field(max_length=3)
    admitted_evidence_ids: tuple[str, ...] = Field(max_length=300)
    duration_ms: float = Field(ge=0)
    limitation_code: str | None = Field(default=None, min_length=1, max_length=100)
    error_type: str | None = Field(default=None, min_length=1, max_length=200)

    @model_validator(mode="after")
    def _observation_admission_is_closed(
        self,
    ) -> ReferencedFigureObservationAdmissionTracePayload:
        if self.status == "completed":
            ordinals = tuple(admission.read_ordinal for admission in self.admissions)
            expected_ids = tuple(
                evidence_id
                for admission in self.admissions
                for evidence_id in admission.evidence_ids
            )
            if (
                ordinals != tuple(range(1, len(self.admissions) + 1))
                or len({item.image_sha256 for item in self.admissions})
                != len(self.admissions)
                or len(set(expected_ids)) != len(expected_ids)
                or expected_ids != self.admitted_evidence_ids
                or self.limitation_code is not None
                or self.error_type is not None
            ):
                raise ValueError("completed figure admission trace is inconsistent")
        elif (
            self.admissions
            or self.admitted_evidence_ids
            or self.limitation_code
            != "referenced_figure_observation_admission_failed"
            or self.error_type is None
        ):
            raise ValueError("failed figure admission trace lacks its failure identity")
        return self


ReferencedFigureTracePayload = Annotated[
    ReferencedFigureImageVerifiedTracePayload
    | ReferencedFigureReadTerminalTracePayload
    | ReferencedFigureDispatchTerminalTracePayload
    | ReferencedFigureObservationAdmissionTracePayload,
    Field(discriminator="event_type"),
]


class ReferencedFigureLifecycleTraceEvent(BaseModel):
    """One append-only event in the referenced-figure lifecycle journal."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["ragi.referenced-figure-lifecycle-trace.v1"] = (
        "ragi.referenced-figure-lifecycle-trace.v1"
    )
    request_id: str = Field(min_length=1, max_length=300)
    payload: ReferencedFigureTracePayload


class ReferencedFigureLifecycleTraceSink(Protocol):
    def append(self, event: ReferencedFigureLifecycleTraceEvent) -> None: ...


class InMemoryReferencedFigureLifecycleTraceSink:
    """Thread-safe sink used by deterministic component tests."""

    def __init__(self) -> None:
        self.events: list[ReferencedFigureLifecycleTraceEvent] = []
        self._lock = threading.Lock()

    def append(self, event: ReferencedFigureLifecycleTraceEvent) -> None:
        with self._lock:
            self.events.append(event)


class AnswerTraceReferencedFigureLifecycleSink:
    """Append lifecycle JSON to the dedicated incremental answer-trace stage."""

    def __init__(self, trace: AnswerTrace) -> None:
        self._trace = trace

    def append(self, event: ReferencedFigureLifecycleTraceEvent) -> None:
        event_type = event.payload.event_type.replace("_", " ")
        self._trace.record(
            TraceStage.referenced_figure_dispatch,
            event_type.capitalize(),
            event.model_dump_json(indent=2),
        )


__all__ = [
    "AnswerTraceReferencedFigureLifecycleSink",
    "InMemoryReferencedFigureLifecycleTraceSink",
    "ReferencedFigureDispatchTerminalTracePayload",
    "ReferencedFigureImageVerifiedTracePayload",
    "ReferencedFigureLifecycleTraceEvent",
    "ReferencedFigureLifecycleTraceSink",
    "ReferencedFigureObservationAdmissionTracePayload",
    "ReferencedFigureReadTerminalTracePayload",
    "ReferencedFigureTraceAdmission",
    "ReferencedFigureTraceAdmissionDecision",
    "ReferencedFigureTraceBatchStatus",
    "ReferencedFigureTraceIdentity",
    "ReferencedFigureTraceReadStatus",
    "ReferencedFigureTraceReadSummary",
]
