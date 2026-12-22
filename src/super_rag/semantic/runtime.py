"""Deterministic control plane for bounded, typed semantic model calls."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Generic, Literal, Protocol, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from super_rag.answer_trace import active_trace, trace_for, use_trace
from super_rag.retrieval.evidence_budget import EvidenceInputSizeError
from super_rag.semantic.concurrency import (
    ProviderConcurrencyGovernor,
    SemanticWaveBudgetLease,
    SemanticWaveLeaseState,
)
from super_rag.semantic.contracts import (
    ModelExecutionIdentity,
    SemanticProviderKind,
    SemanticTaskBinding,
    SemanticTaskKind,
)
from super_rag.semantic.invocation_audit import (
    SemanticInvocationAuditEvent,
    SemanticInvocationAuditLimits,
    SemanticInvocationAuditSink,
)
from super_rag.semantic.local_generation_schema import (
    RequirementReviewContext,
    bind_limitation_count,
    local_generation_schema,
)
from super_rag.semantic.providers import (
    SemanticProvider,
    SemanticProviderCancelledError,
    SemanticProviderReadiness,
    SemanticProviderResponse,
    SemanticProviderTimeoutError,
    SemanticProviderUnavailableError,
    SemanticProviderUsage,
)

if TYPE_CHECKING:
    from super_rag.semantic.serving_disclosure_authority import ServingDisclosureDecision

AdmissionT = TypeVar("AdmissionT")
OutputT = TypeVar("OutputT", bound=BaseModel)

_MAX_SOURCE_DISCLOSURES_PER_INVOCATION = 100_000
_MAXIMUM_FIGURE_IMAGES_PER_REQUEST = 3


_ANSWER_TRACE_STAGE_BY_TASK: dict[SemanticTaskKind, str] = {
    SemanticTaskKind.question_plan: "question_decomposition",
    SemanticTaskKind.answer_contract_review: "question_decomposition",
    SemanticTaskKind.evidence_assessment: "evidence_assessment",
    SemanticTaskKind.source_scope_reading: "follow_up_research",
    SemanticTaskKind.reference_resolution: "follow_up_research",
    SemanticTaskKind.follow_up: "follow_up_research",
    SemanticTaskKind.claim_extraction: "claims_reasoning",
    SemanticTaskKind.fast_answer_draft: "draft_model_requests",
    SemanticTaskKind.referenced_figure_shortlist: "referenced_figure_shortlist",
    SemanticTaskKind.figure_interpretation: "referenced_figure_dispatch",
    SemanticTaskKind.evidence_pack_cleanup: "claims_reasoning",
    SemanticTaskKind.factual_review: "quality_checks",
    SemanticTaskKind.usefulness_review: "quality_checks",
    SemanticTaskKind.narrow_credit_review: "quality_checks",
    SemanticTaskKind.narrow_amendment_verification: "quality_checks",
    SemanticTaskKind.transfer_origin_review: "quality_checks",
    SemanticTaskKind.narrow_identity_review: "quality_checks",
    SemanticTaskKind.selective_finding_proposal: "quality_checks",
    SemanticTaskKind.selective_finding_verification: "quality_checks",
    SemanticTaskKind.reuse_equivalence: "conversation_resolution",
    SemanticTaskKind.conversation_resolution: "conversation_resolution",
}


def _record_answer_trace(
    *,
    request_id: str,
    stage: str,
    heading: str,
    content: str,
) -> None:
    """Append raw semantic call text only when this request has an active trace."""
    trace = trace_for(request_id) or active_trace()
    if trace is not None and trace.supports_stage(stage):
        trace.record(stage, heading, content)


def _answer_trace_request_content(
    prompt: str,
    output_schema: dict[str, object],
) -> str:
    schema_json = json.dumps(output_schema, sort_keys=True, separators=(",", ":"))
    return (
        f"Prompt text ({len(prompt)} characters; exact):\n{prompt}\n\n"
        f"Output schema JSON (exact):\n{schema_json}"
    )


def _answer_trace_prompt_stages(
    task_kind: SemanticTaskKind,
) -> tuple[str, ...]:
    if task_kind == SemanticTaskKind.answer_draft:
        return ("draft_model_requests",)
    stage = _ANSWER_TRACE_STAGE_BY_TASK.get(task_kind)
    return (stage,) if stage is not None else ()


def _answer_trace_response_stage(task_kind: SemanticTaskKind) -> str | None:
    if task_kind in {SemanticTaskKind.answer_draft, SemanticTaskKind.fast_answer_draft}:
        return "draft_model_responses"
    return _ANSWER_TRACE_STAGE_BY_TASK.get(task_kind)


def _record_answer_trace_failure(
    *,
    request_id: str,
    task_kind: SemanticTaskKind,
    attempt: int,
    failure_code: str,
    error: Exception,
) -> None:
    stage = _answer_trace_response_stage(task_kind)
    if stage is None:
        return
    _record_answer_trace(
        request_id=request_id,
        stage=stage,
        heading=f"Semantic provider attempt {attempt} failed ({failure_code})",
        content=(
            f"No accepted structured response was produced. Error type: "
            f"{type(error).__name__}."
        ),
    )


def _digest_text(value: str) -> str:
    return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()


def _audit_prompt_utf8_size(value: str) -> int:
    """Count exact UTF-8 bytes without allocating a prompt-sized encoding."""

    size = 0
    for character in value:
        codepoint = ord(character)
        if codepoint < 0x80:
            size += 1
        elif codepoint < 0x800:
            size += 2
        elif 0xD800 <= codepoint <= 0xDFFF:
            raise ValueError("audit prompt contains a surrogate codepoint")
        elif codepoint <= 0xFFFF:
            size += 3
        else:
            size += 4
    return size


def _audit_prompt_digest(value: str) -> str:
    """Hash an admitted prompt with bounded temporary text and byte chunks."""

    digest = hashlib.sha256()
    for start in range(0, len(value), 4_096):
        digest.update(value[start : start + 4_096].encode("utf-8"))
    return "sha256:" + digest.hexdigest()


def _canonical_digest(value: object) -> str:
    material = _canonical_json(value)
    return _digest_text(material)


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def referenced_figure_image_task_id(image_sha256: str) -> str:
    """Return the canonical durable task slot for one figure image."""

    if re.fullmatch(r"sha256:[0-9a-f]{64}", image_sha256) is None:
        raise ValueError("referenced figure image task requires a SHA-256 digest")
    return "referenced-figure-image:" + image_sha256.removeprefix("sha256:")


class SemanticDisclosureAuthority(BaseModel):
    """Content-free binding to the operator authority for a provider disclosure."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    authority_id: str = Field(min_length=1, max_length=1_000)
    authority_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    session_nonce_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


class SemanticSourceDisclosure(BaseModel):
    """Ephemeral source fragment plus the identities retained after the call."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str = Field(min_length=1, max_length=300)
    source_artifact_id: str = Field(min_length=1, max_length=500)
    source_kind: Literal["document_name", "structure_label", "evidence_text"]
    source_text: str = Field(min_length=1, max_length=500_000, exclude=True, repr=False)
    source_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    source_characters: int = Field(gt=0, le=500_000)
    transformation: Literal["verbatim", "json_string_encoded"]
    prompt_start: int = Field(ge=0, le=2_000_000)
    prompt_end: int = Field(gt=0, le=2_000_000)
    prompt_fragment_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    prompt_fragment_characters: int = Field(gt=0, le=2_000_000)

    @model_validator(mode="after")
    def _text_matches_retained_identity(self) -> SemanticSourceDisclosure:
        if self.source_digest != _digest_text(self.source_text):
            raise ValueError("semantic source disclosure digest differs from its text")
        if self.source_characters != len(self.source_text):
            raise ValueError("semantic source disclosure character count differs from its text")
        if self.prompt_end <= self.prompt_start:
            raise ValueError("semantic source disclosure prompt span is empty")
        if self.prompt_fragment_characters != self.prompt_end - self.prompt_start:
            raise ValueError("semantic source disclosure prompt span length differs")
        expected_fragment = (
            self.source_text
            if self.transformation == "verbatim"
            else json.dumps(self.source_text, ensure_ascii=False)
        )
        if self.prompt_fragment_digest != _digest_text(expected_fragment):
            raise ValueError("semantic source disclosure transformation differs")
        if self.prompt_fragment_characters != len(expected_fragment):
            raise ValueError("semantic source disclosure transformed length differs")
        return self


class SemanticFigureCallStage(StrEnum):
    early = "early"
    late = "late"


class SemanticFigureSourceBinding(BaseModel):
    """Authenticated asset identity used by the shared figure-call ledger."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    generation_id: str = Field(min_length=1, max_length=500)
    document_id: str = Field(min_length=1, max_length=500)
    document_raw_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    figure_element_id: str = Field(min_length=1, max_length=500)
    caption_element_id: str = Field(min_length=1, max_length=500)
    caption_evidence_id: str = Field(min_length=1, max_length=500)
    image_sha256: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    asset_id: str = Field(pattern=r"^marker-figure-[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _asset_matches_image(self) -> SemanticFigureSourceBinding:
        if self.asset_id != "marker-figure-" + self.image_sha256.removeprefix("sha256:"):
            raise ValueError("semantic figure binding asset differs from its image digest")
        return self


class SemanticInvocation(BaseModel):
    """Ephemeral raw input plus durable non-content identities."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)

    request_id: str = Field(min_length=1, max_length=300)
    task_id: str = Field(min_length=1, max_length=300)
    task_kind: SemanticTaskKind
    prompt: str = Field(min_length=1, max_length=2_000_000, exclude=True, repr=False)
    input_artifact_digests: tuple[str, ...] = Field(default_factory=tuple, max_length=1_000)
    check_recommendations: bool = False
    verification_review: bool = Field(default=False, strict=True, exclude_if=lambda value: not value)
    associative_evidence_task: Literal["read"] | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    passage_search: bool = Field(default=False, strict=True, exclude_if=lambda value: not value)
    review_unit_count: int | None = Field(default=None, ge=1, le=100)
    requirement_review_context: RequirementReviewContext | None = None
    approved_draft_claim_aliases: tuple[str, ...] | None = Field(default=None, min_length=1, max_length=64)
    image_path: Path | None = Field(default=None, exclude=True, repr=False)
    image_sha256: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
        exclude=True,
        repr=False,
    )
    figure_document_raw_digest: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
        exclude=True,
        repr=False,
    )
    figure_source_binding: SemanticFigureSourceBinding | None = Field(
        default=None,
        exclude=True,
        repr=False,
    )
    figure_call_stage: SemanticFigureCallStage | None = Field(
        default=None,
        exclude=True,
        repr=False,
    )
    source_disclosures: tuple[SemanticSourceDisclosure, ...] = Field(
        default_factory=tuple,
        max_length=_MAX_SOURCE_DISCLOSURES_PER_INVOCATION,
        exclude=True,
        repr=False,
    )
    cancellation: threading.Event = Field(
        default_factory=threading.Event,
        exclude=True,
        repr=False,
    )

    @property
    def independent_reading(self) -> bool:
        """Study calls require fresh context, their own schema and exact usage."""
        return self.associative_evidence_task is not None or self.verification_review

    def input_digest(self) -> str:
        if not self.input_artifact_digests:
            return _digest_text(self.prompt)
        return _canonical_digest({
            "prompt_digest": _digest_text(self.prompt),
            "input_artifact_digests": self.input_artifact_digests,
        })

    @model_validator(mode="after")
    def _source_disclosures_match_exact_prompt_spans(self) -> SemanticInvocation:
        if self.independent_reading and (
            self.task_kind != (
                SemanticTaskKind.factual_review if self.verification_review else SemanticTaskKind.claim_extraction
            )
            or (self.verification_review and self.associative_evidence_task is not None)
            or self.passage_search or self.check_recommendations
            or self.requirement_review_context is not None or self.review_unit_count is not None
            or not self.source_disclosures
            or any(item.source_kind != "evidence_text" for item in self.source_disclosures)
            or self.input_artifact_digests != tuple(s.source_digest for s in self.source_disclosures)
        ):
            raise ValueError("an independent reading needs its own disclosed source inputs")
        if self.passage_search and (
            self.task_kind != SemanticTaskKind.follow_up
            or self.check_recommendations
            or not 1 <= len(self.source_disclosures) <= 20
            or any(item.source_kind != "evidence_text" for item in self.source_disclosures)
            or len({s.source_artifact_id for s in self.source_disclosures}) != len(self.source_disclosures)
            or self.input_artifact_digests != tuple(s.source_digest for s in self.source_disclosures)
        ):
            raise ValueError("passage search requires distinct, disclosed original follow-up inputs")
        if self.review_unit_count is not None and self.task_kind != SemanticTaskKind.factual_review:
            raise ValueError("only factual review may carry a draft unit count")
        if self.requirement_review_context is not None and self.task_kind not in (
            SemanticTaskKind.factual_review, SemanticTaskKind.usefulness_review,
        ):
            raise ValueError("only review tasks may carry requirement bindings")
        if self.approved_draft_claim_aliases is not None:
            if self.task_kind != SemanticTaskKind.answer_draft:
                raise ValueError("only answer drafts may carry approved draft claims")
            if (len(set(self.approved_draft_claim_aliases)) != len(self.approved_draft_claim_aliases)
                    or any(not alias for alias in self.approved_draft_claim_aliases)):
                raise ValueError("approved draft claims must be nonempty and unique")
        image_values_present = any(
            value is not None
            for value in (self.image_path, self.image_sha256, self.figure_document_raw_digest)
        )
        if self.task_kind == SemanticTaskKind.figure_interpretation:
            if (
                self.image_path is None
                or self.image_sha256 is None
                or self.figure_document_raw_digest is None
                or self.input_artifact_digests != (self.image_sha256,)
            ):
                raise ValueError("figure interpretation requires one digest-bound image")
            source_binding = self.figure_source_binding
            if (source_binding is None) != (self.figure_call_stage is None):
                raise ValueError(
                    "figure interpretation source binding and call stage must be paired"
                )
            if source_binding is not None and (
                source_binding.image_sha256 != self.image_sha256
                or source_binding.document_raw_digest
                != self.figure_document_raw_digest
            ):
                raise ValueError(
                    "figure interpretation source binding differs from its image input"
                )
        elif (
            image_values_present
            or self.figure_source_binding is not None
            or self.figure_call_stage is not None
        ):
            raise ValueError("only figure interpretation may carry an image")
        prior_end = -1
        for item in self.source_disclosures:
            if item.prompt_start < prior_end:
                raise ValueError("semantic source disclosure prompt spans overlap")
            prompt_fragment = self.prompt[item.prompt_start : item.prompt_end]
            if len(prompt_fragment) != item.prompt_fragment_characters:
                raise ValueError("semantic source disclosure prompt span is out of range")
            if _digest_text(prompt_fragment) != item.prompt_fragment_digest:
                raise ValueError("semantic source disclosure prompt fragment differs")
            prior_end = item.prompt_end
        return self


def bind_semantic_source_disclosures(
    *,
    prompt: str,
    sources: tuple[
        tuple[
            str,
            str,
            Literal["document_name", "structure_label", "evidence_text"],
            str,
            str,
        ],
        ...,
    ],
    search_start: int = 0,
) -> tuple[SemanticSourceDisclosure, ...]:
    """Bind known source fragments to exact, ordered prompt spans during assembly."""

    cursor = search_start
    disclosures: list[SemanticSourceDisclosure] = []
    for document_id, artifact_id, source_kind, source_text, prompt_fragment in sources:
        if prompt_fragment == source_text:
            transformation: Literal["verbatim", "json_string_encoded"] = "verbatim"
        elif prompt_fragment == json.dumps(source_text, ensure_ascii=False):
            transformation = "json_string_encoded"
        else:
            raise ValueError("semantic source fragment uses an unsupported transformation")
        start = prompt.find(prompt_fragment, cursor)
        if start < 0:
            raise ValueError("semantic source fragment is absent from its assembled prompt")
        end = start + len(prompt_fragment)
        disclosures.append(
            SemanticSourceDisclosure(
                document_id=document_id,
                source_artifact_id=artifact_id,
                source_kind=source_kind,
                source_text=source_text,
                source_digest=_digest_text(source_text),
                source_characters=len(source_text),
                transformation=transformation,
                prompt_start=start,
                prompt_end=end,
                prompt_fragment_digest=_digest_text(prompt_fragment),
                prompt_fragment_characters=len(prompt_fragment),
            )
        )
        cursor = end
    return tuple(disclosures)


class SemanticDisclosureEntry(BaseModel):
    """Content-free identity of one source fragment supplied to one prompt."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str = Field(min_length=1, max_length=300)
    source_artifact_id: str = Field(min_length=1, max_length=500)
    source_kind: Literal["document_name", "structure_label", "evidence_text"]
    source_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    source_characters: int = Field(gt=0, le=500_000)
    transformation: Literal["verbatim", "json_string_encoded"]
    prompt_start: int = Field(ge=0, le=2_000_000)
    prompt_end: int = Field(gt=0, le=2_000_000)
    prompt_fragment_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    prompt_fragment_characters: int = Field(gt=0, le=2_000_000)

    @model_validator(mode="after")
    def _span_length_is_closed(self) -> SemanticDisclosureEntry:
        if self.prompt_end <= self.prompt_start:
            raise ValueError("semantic disclosure entry prompt span is empty")
        if self.prompt_fragment_characters != self.prompt_end - self.prompt_start:
            raise ValueError("semantic disclosure entry prompt span length differs")
        return self


class SemanticPreDispatchContext(BaseModel):
    """Frozen, content-free facts supplied to a trusted pre-dispatch verifier."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    semantic_profile_id: str = Field(min_length=1, max_length=500)
    request_id: str = Field(min_length=1, max_length=300)
    task_id: str = Field(min_length=1, max_length=300)
    task_kind: SemanticTaskKind
    provider_identity: ModelExecutionIdentity
    binding: SemanticTaskBinding
    attempt_ordinal: int = Field(ge=1, le=2)
    attempt_prompt_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    attempt_prompt_characters: int = Field(gt=0, le=2_000_000)
    output_schema_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    input_artifact_digests: tuple[str, ...] = Field(default_factory=tuple, max_length=1_000)
    source_disclosures: tuple[SemanticDisclosureEntry, ...] = Field(
        default_factory=tuple,
        max_length=_MAX_SOURCE_DISCLOSURES_PER_INVOCATION,
    )
    timeout_seconds: float = Field(gt=0, le=600)
    dispatch_target: Literal["provider", "durable_attempt_runner"]
    context_bindings: tuple[tuple[str, str], ...] = Field(default_factory=tuple, max_length=64)

    @model_validator(mode="after")
    def _context_bindings_are_canonical(self) -> SemanticPreDispatchContext:
        names = tuple(name for name, _value in self.context_bindings)
        if any(not name or not value for name, value in self.context_bindings):
            raise ValueError("pre-dispatch context bindings must be non-empty")
        if len(names) != len(set(names)):
            raise ValueError("pre-dispatch context bindings repeat a name")
        if names != tuple(sorted(names)):
            raise ValueError("pre-dispatch context bindings must be sorted by name")
        return self


class SemanticPreDispatchGuard(Protocol):
    def __call__(
        self,
        context: SemanticPreDispatchContext,
        /,
    ) -> ServingDisclosureDecision: ...


class SemanticCallDisclosureRecord(BaseModel):
    """Auditable source disclosure for one semantic provider attempt."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[
        "ragi-semantic-call-disclosure.v1",
        "ragi-semantic-call-disclosure.v2",
    ] = "ragi-semantic-call-disclosure.v1"
    disclosure_class: str = Field(min_length=1, max_length=100)
    authority: SemanticDisclosureAuthority | None = None
    provider_invocation_started: bool
    count_semantics: Literal["conservative-provider-invocation-upper-bound.v1"] = (
        "conservative-provider-invocation-upper-bound.v1"
    )
    call_binding_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    entries: tuple[SemanticDisclosureEntry, ...] = Field(
        default_factory=tuple,
        max_length=_MAX_SOURCE_DISCLOSURES_PER_INVOCATION,
    )
    disclosed_characters: int = Field(ge=0, le=500_000_000)
    transmitted_characters: int = Field(ge=0, le=500_000_000)
    serving_disclosure_grant_digest: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
        exclude_if=lambda value: value is None,
    )
    serving_disclosure_decision_digest: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
        exclude_if=lambda value: value is None,
    )
    disclosure_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _identity_is_closed(self) -> SemanticCallDisclosureRecord:
        has_grant_digest = self.serving_disclosure_grant_digest is not None
        has_decision_digest = self.serving_disclosure_decision_digest is not None
        if has_grant_digest != has_decision_digest:
            raise ValueError("serving disclosure proof requires both grant and decision digests")
        if has_grant_digest:
            if self.schema_version != "ragi-semantic-call-disclosure.v2":
                raise ValueError("serving disclosure proof requires disclosure schema v2")
            if not self.provider_invocation_started:
                raise ValueError("serving disclosure proof requires a provider invocation")
        elif self.schema_version != "ragi-semantic-call-disclosure.v1":
            raise ValueError("disclosure schema v2 requires serving disclosure proof digests")
        expected_characters = (
            sum(item.source_characters for item in self.entries)
            if self.provider_invocation_started
            else 0
        )
        if self.disclosed_characters != expected_characters:
            raise ValueError("semantic disclosed character total differs from its entries")
        expected_transmitted = (
            sum(item.prompt_fragment_characters for item in self.entries)
            if self.provider_invocation_started
            else 0
        )
        if self.transmitted_characters != expected_transmitted:
            raise ValueError("semantic transmitted character total differs from its entries")
        expected_digest = _canonical_digest(
            self.model_dump(mode="json", exclude={"disclosure_digest"})
        )
        if self.disclosure_digest != expected_digest:
            raise ValueError("semantic call disclosure digest differs from its contents")
        return self


class SemanticRuntimeBudget(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    maximum_attempts: int = Field(default=16, ge=1, le=100)
    maximum_completed_calls: int = Field(default=12, ge=1, le=100)
    maximum_failed_attempts: int = Field(default=4, ge=0, le=100)
    maximum_wall_seconds: float = Field(default=300, gt=0, le=3_600)
    maximum_input_tokens: int = Field(default=500_000, ge=1)
    maximum_output_tokens: int = Field(default=48_000, ge=1)


class SemanticBudgetReserveDecision(BaseModel):
    """Content-free decision about whether optional semantic work may start."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    admitted: bool
    reason: str = Field(min_length=1, max_length=300)
    remaining_attempts: int = Field(ge=0)
    remaining_completed_calls: int = Field(ge=0)
    remaining_input_tokens: int = Field(ge=0)
    remaining_output_tokens: int = Field(ge=0)
    remaining_wall_seconds: float = Field(ge=0)
    estimated_required_wall_seconds: float = Field(ge=0)


class SemanticInvocationProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    semantic_profile_id: str = Field(min_length=1, max_length=300)
    task_kind: SemanticTaskKind
    task_contract_version: str = Field(min_length=1, max_length=300)
    prompt_version: str = Field(min_length=1, max_length=300)
    output_schema_version: str = Field(min_length=1, max_length=300)
    output_schema_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    execution_identity: ModelExecutionIdentity
    observed_provider_revision: str | None = Field(default=None, max_length=300)


def invocation_receipt(
    request_id: str, task_id: str, input_digest: str, output_digest: str,
    provenance: SemanticInvocationProvenance, attempt_count: int,
) -> str:
    """Identify a particular completion, including the provider and both sides of the call."""
    return _canonical_digest({
        "request_id": request_id, "task_id": task_id,
        "input_digest": input_digest, "output_digest": output_digest,
        "provenance": provenance.model_dump(mode="json"), "attempt_count": attempt_count,
    })


class SemanticInvocationResult(BaseModel, Generic[OutputT]):
    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str = Field(min_length=1, max_length=300)
    task_id: str = Field(min_length=1, max_length=300)
    proposal: OutputT
    usage: SemanticProviderUsage
    duration_ms: float = Field(ge=0)
    attempt_count: int = Field(ge=1, le=2)
    input_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    output_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    invocation_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    provenance: SemanticInvocationProvenance
    raw_output_json: str | None = Field(default=None, exclude=True, repr=False)

    @model_validator(mode="after")
    def _raw_output_matches_digest(self) -> SemanticInvocationResult[OutputT]:
        if self.raw_output_json is not None and _digest_text(self.raw_output_json) != self.output_digest:
            raise ValueError("raw semantic output differs from its recorded digest")
        return self


class SemanticFigureCallStatus(StrEnum):
    reserved = "reserved"
    succeeded = "succeeded"
    failed = "failed"


class SemanticFigureCallLedgerEntry(BaseModel):
    """One request-local distinct image call and its authenticated result state."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)

    request_id: str = Field(min_length=1, max_length=300)
    image_sha256: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    document_raw_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    source_binding: SemanticFigureSourceBinding | None = None
    stage: SemanticFigureCallStage | None = None
    status: SemanticFigureCallStatus
    result: SemanticInvocationResult[BaseModel] | None = Field(
        default=None,
        exclude=True,
        repr=False,
    )
    failure_code: str | None = Field(default=None, min_length=1, max_length=100)

    @model_validator(mode="after")
    def _state_is_closed(self) -> SemanticFigureCallLedgerEntry:
        if (self.source_binding is None) != (self.stage is None):
            raise ValueError("figure call ledger source binding and stage must be paired")
        if self.source_binding is not None and (
            self.source_binding.image_sha256 != self.image_sha256
            or self.source_binding.document_raw_digest != self.document_raw_digest
        ):
            raise ValueError("figure call ledger binding differs from its image identity")
        if self.status == SemanticFigureCallStatus.reserved:
            if self.result is not None or self.failure_code is not None:
                raise ValueError("reserved figure call cannot contain a terminal result")
        elif self.status == SemanticFigureCallStatus.succeeded:
            if self.result is None or self.failure_code is not None:
                raise ValueError("successful figure call requires exactly one result")
        elif self.result is not None or self.failure_code is None:
            raise ValueError("failed figure call requires one failure code and no result")
        return self


class SemanticCallRecord(BaseModel):
    """Append-only record deliberately excluding raw prompt and output content."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str = Field(min_length=1, max_length=300)
    task_id: str = Field(min_length=1, max_length=300)
    task_kind: SemanticTaskKind
    semantic_profile_id: str = Field(min_length=1, max_length=300)
    provider: str = Field(min_length=1, max_length=100)
    requested_model_id: str = Field(min_length=1, max_length=300)
    prompt_version: str = Field(min_length=1, max_length=300)
    output_schema_version: str = Field(min_length=1, max_length=300)
    attempt_count: int = Field(ge=1, le=2)
    provider_call: bool = True
    reused_from_invocation_digest: str | None = Field(
        default=None, pattern=r"^sha256:[0-9a-f]{64}$"
    )
    completed: bool
    duration_ms: float = Field(ge=0)
    input_chars: int = Field(ge=0)
    output_chars: int = Field(ge=0)
    input_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    output_digest: str | None = Field(default=None, pattern=r"^sha256:[0-9a-f]{64}$")
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    failure_code: str | None = Field(default=None, max_length=200)
    validation_failure_codes: tuple[str, ...] = Field(default_factory=tuple, max_length=20)
    provider_queue_ms: float = Field(default=0, ge=0)
    provider_started_ns: int | None = Field(default=None, ge=0)
    provider_completed_ns: int | None = Field(default=None, ge=0)
    disclosure: SemanticCallDisclosureRecord | None = None

    @model_validator(mode="after")
    def _provider_call_state_is_closed(self) -> SemanticCallRecord:
        if self.reused_from_invocation_digest is not None:
            if self.provider_call:
                raise ValueError("semantic reuse cannot claim a provider call")
            if not self.completed or self.failure_code is not None:
                raise ValueError("semantic reuse must refer to a completed invocation")
        elif not self.provider_call and (
            self.completed or self.failure_code != "pre_dispatch_rejected"
        ):
            raise ValueError("only pre-dispatch rejection can fail without a provider call")
        if (
            self.provider_started_ns is not None
            and self.provider_completed_ns is not None
            and self.provider_completed_ns < self.provider_started_ns
        ):
            raise ValueError("semantic provider completion precedes its start")
        if self.disclosure is not None:
            expected_binding = _canonical_digest(
                {
                    "request_id": self.request_id,
                    "task_id": self.task_id,
                    "task_kind": self.task_kind.value,
                    "semantic_profile_id": self.semantic_profile_id,
                    "provider": self.provider,
                    "requested_model_id": self.requested_model_id,
                    "prompt_version": self.prompt_version,
                    "output_schema_version": self.output_schema_version,
                    "attempt_count": self.attempt_count,
                    "provider_call": self.provider_call,
                    "input_digest": self.input_digest,
                    "provider_started_ns": self.provider_started_ns,
                    "provider_completed_ns": self.provider_completed_ns,
                }
            )
            if self.disclosure.call_binding_digest != expected_binding:
                raise ValueError("semantic call disclosure belongs to another call attempt")
            if not self.disclosure.provider_invocation_started and self.disclosure.entries:
                raise ValueError("non-invoked semantic disclosure contains source entries")
            previous_end = 0
            for entry in self.disclosure.entries:
                if entry.prompt_end > self.input_chars:
                    raise ValueError("semantic disclosure span exceeds the provider input")
                if entry.prompt_start < previous_end:
                    raise ValueError("semantic disclosure spans overlap or are unordered")
                if (
                    entry.transformation == "verbatim"
                    and entry.source_characters != entry.prompt_fragment_characters
                ):
                    raise ValueError(
                        "verbatim semantic disclosure changed the source character count"
                    )
                previous_end = entry.prompt_end
        return self


_DISPATCH_OBSERVATIONS: ContextVar[list[bool] | None] = ContextVar(
    "semantic_dispatch_observations", default=None
)


@contextmanager
def observe_provider_dispatches() -> Iterator[list[bool]]:
    """Read this invocation's audited dispatch flags, including retries and exact reuse."""
    observations: list[bool] = []
    token = _DISPATCH_OBSERVATIONS.set(observations)
    try:
        yield observations
    finally:
        _DISPATCH_OBSERVATIONS.reset(token)


class SemanticCallRecordSink(Protocol):
    def append(self, record: SemanticCallRecord) -> None: ...


class InMemorySemanticCallRecordSink:
    def __init__(self) -> None:
        self.records: list[SemanticCallRecord] = []
        self._lock = threading.Lock()

    def append(self, record: SemanticCallRecord) -> None:
        with self._lock:
            self.records.append(record)


class NullSemanticCallRecordSink:
    def append(self, record: SemanticCallRecord) -> None:
        del record


@dataclass(frozen=True)
class SemanticTaskRegistration(Generic[OutputT]):
    binding: SemanticTaskBinding
    output_model: type[OutputT]
    recommendation_assessment: SemanticTaskRegistration[OutputT] | None = None
    passage_search: SemanticTaskRegistration[OutputT] | None = None
    associative_evidence: Mapping[str, SemanticTaskRegistration[OutputT]] | None = None
    verification: SemanticTaskRegistration[OutputT] | None = None
    # An optional reader may be rejected while the question continues.
    settle_before_validation: bool = False

    def for_invocation(self, invocation: SemanticInvocation) -> SemanticTaskRegistration[OutputT]:
        if invocation.verification_review:
            if self.verification is None:
                raise ValueError("independent verification not registered")
            return self.verification
        if invocation.associative_evidence_task is not None:
            if not self.associative_evidence or invocation.associative_evidence_task not in self.associative_evidence:
                raise ValueError("associative evidence is not registered for this task")
            return self.associative_evidence[invocation.associative_evidence_task]
        if invocation.passage_search:
            if self.passage_search is None:
                raise ValueError("passage search is not registered for this task")
            return self.passage_search
        if invocation.check_recommendations:
            if self.recommendation_assessment is None:
                raise ValueError("recommendation assessment is not registered for this task")
            return self.recommendation_assessment
        return self


@dataclass
class _WaveLeaseLedger:
    lease_id: str
    request_id: str
    reserved_attempts: int
    reserved_completed_calls: int
    reserved_input_tokens: int
    reserved_output_tokens: int
    reserved_wall_seconds: float
    original_attempts: int
    original_completed_calls: int
    original_input_tokens: int
    original_output_tokens: int
    original_wall_seconds: float
    consumed_attempts: int = 0
    committed_calls: int = 0
    committed_input_tokens: int = 0
    committed_output_tokens: int = 0
    closed: bool = False


@dataclass
class _InvocationFlight:
    event: threading.Event
    owner_invocation_ordinal: int | None = None
    result: SemanticInvocationResult[BaseModel] | None = None
    error: BaseException | None = None


class SemanticRuntimeError(RuntimeError):
    pass


class SemanticInvocationAuditRefusalError(SemanticRuntimeError):
    """The opt-in audit stream is incomplete, so this runtime cannot continue."""


SemanticInvocationAuditRefusal = SemanticInvocationAuditRefusalError


class DurableSemanticAttempt(Protocol):
    response: SemanticProviderResponse


class DurableSemanticAttemptRunner(Protocol):
    def figure_image_digests(self) -> frozenset[str]: ...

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
    ) -> DurableSemanticAttempt: ...

    def complete(self, handle: DurableSemanticAttempt) -> None: ...

    def invalid(self, handle: DurableSemanticAttempt, *, reason_code: str) -> None: ...


class SemanticInvalidOutputError(SemanticRuntimeError):
    pass


class SemanticPreDispatchRejectedError(SemanticRuntimeError):
    """A trusted pre-dispatch guard rejected an attempt before provider invocation."""


class SemanticBudgetExceededError(SemanticRuntimeError):
    pass


class _WallTimeExhaustedError(SemanticBudgetExceededError):
    def __init__(self, missing_seconds: float) -> None:
        super().__init__("semantic request wall-time budget is exhausted")
        self.missing_seconds = missing_seconds


class SemanticCancellationError(SemanticRuntimeError):
    pass


class SemanticRuntime:
    """Own budgets and validation while providers perform one isolated generation."""

    def __init__(
        self,
        *,
        semantic_profile_id: str,
        provider: SemanticProvider,
        registrations: tuple[SemanticTaskRegistration[BaseModel], ...],
        task_providers: Mapping[SemanticTaskKind, SemanticProvider] | None = None,
        budget: SemanticRuntimeBudget | None = None,
        call_record_sink: SemanticCallRecordSink | None = None,
        enable_exact_in_run_reuse: bool = False,
        provider_governor: ProviderConcurrencyGovernor | None = None,
        disclosure_authority: SemanticDisclosureAuthority | None = None,
        authorized_figure_document_raw_digests: frozenset[str] = frozenset(),
        maximum_figure_images_per_request: int = _MAXIMUM_FIGURE_IMAGES_PER_REQUEST,
        pre_dispatch_guard: SemanticPreDispatchGuard | None = None,
        pre_dispatch_context_bindings: tuple[tuple[str, str], ...] = (),
        durable_attempt_runner: DurableSemanticAttemptRunner | None = None,
        invocation_audit_sink: SemanticInvocationAuditSink | None = None,
        invocation_audit_limits: SemanticInvocationAuditLimits | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not semantic_profile_id:
            raise ValueError("semantic profile ID cannot be empty")
        by_kind = {item.binding.task_kind: item for item in registrations}
        if not registrations or len(by_kind) != len(registrations):
            raise ValueError("semantic task registrations must be non-empty and unique")
        selected_task_providers = dict(task_providers or {})
        if any(not isinstance(task_kind, SemanticTaskKind) for task_kind in selected_task_providers):
            raise ValueError("task-specific provider overrides require semantic task kinds")
        unregistered_task_kinds = set(selected_task_providers) - set(by_kind)
        if unregistered_task_kinds:
            raise ValueError("task-specific provider overrides reference an unregistered semantic task")
        self.semantic_profile_id = semantic_profile_id
        self.provider = provider
        self.task_providers: Mapping[SemanticTaskKind, SemanticProvider] = MappingProxyType(
            selected_task_providers
        )
        self.registrations = by_kind
        self.question_task_completed: Callable[[SemanticTaskKind, BaseModel], None] | None = None
        self.question_generation_guard: Callable[[], None] | None = None
        self.question_correction: Callable[[SemanticTaskKind, str, object, object | None], bool] | None = None
        self.question_advice: Callable[[SemanticInvocation], SemanticInvocation] | None = None
        self.question_reviewed: Callable[[SemanticInvocation, str], None] | None = None
        self.question_composed: Callable[[SemanticInvocation, str], None] | None = None
        self.question_capture: Callable[[SemanticInvocation, str], None] | None = None
        # A question may request a separate, non-authoritative annotation on a
        # review. Downstream release code still receives its exact registered model.
        self.question_annotations: dict[SemanticTaskKind, type[BaseModel]] = {}
        self.question_instructions: Callable[[SemanticTaskKind], str] | None = None
        self.budget = budget or SemanticRuntimeBudget()
        self.call_record_sink = call_record_sink or NullSemanticCallRecordSink()
        self.invocation_audit_sink = invocation_audit_sink
        self.invocation_audit_limits = invocation_audit_limits or SemanticInvocationAuditLimits()
        self.enable_exact_in_run_reuse = enable_exact_in_run_reuse
        self.provider_governor = provider_governor
        self.disclosure_authority = disclosure_authority
        self.authorized_figure_document_raw_digests = frozenset(
            authorized_figure_document_raw_digests
        )
        if (
            type(maximum_figure_images_per_request) is not int
            or not 0 <= maximum_figure_images_per_request <= _MAXIMUM_FIGURE_IMAGES_PER_REQUEST
        ):
            raise ValueError("figure image permission must be an integer from zero to three")
        self.maximum_figure_images_per_request = maximum_figure_images_per_request
        if any(
            not re.fullmatch(r"sha256:[0-9a-f]{64}", digest)
            for digest in self.authorized_figure_document_raw_digests
        ):
            raise ValueError("figure pilot allowlist contains an invalid raw digest")
        self.pre_dispatch_guard = pre_dispatch_guard
        self.pre_dispatch_context_bindings = tuple(
            sorted(
                (
                    (name, value)
                    for name, value in pre_dispatch_context_bindings
                ),
                key=lambda item: item[0],
            )
        )
        self.durable_attempt_runner = durable_attempt_runner
        self._clock = clock
        self._lock = threading.Lock()
        self._started = self._clock()
        self._wall_extension_seconds = 0.0
        self._extension_lock = threading.Lock()
        self.request_wall_extension: Callable[[float], int] | None = None
        self._attempt_count = 0
        self._completed_call_count = 0
        self._failed_attempt_count = 0
        self._input_tokens = 0
        self._output_tokens = 0
        self._observed_duration_seconds: dict[SemanticTaskKind, list[float]] = defaultdict(list)
        self._observed_input_tokens: dict[SemanticTaskKind, list[int]] = defaultdict(list)
        self._observed_output_tokens: dict[SemanticTaskKind, list[int]] = defaultdict(list)
        self._completed_invocations: dict[str, SemanticInvocationResult[BaseModel]] = {}
        self._completed_invocation_owner_ordinals: dict[str, int] = {}
        self._inflight_invocations: dict[str, _InvocationFlight] = {}
        self._figure_call_ledger_by_request_id: dict[
            str, dict[str, SemanticFigureCallLedgerEntry]
        ] = {}
        self._reserved_attempts = 0
        self._reserved_completed_calls = 0
        self._reserved_input_tokens = 0
        self._reserved_output_tokens = 0
        self._reserved_wall_seconds = 0.0
        self._wave_leases: dict[str, _WaveLeaseLedger] = {}
        self._thread_context = threading.local()
        self._invocation_audit_sequence_lock = threading.Lock()
        self._next_invocation_audit_event_ordinal = 1
        self._next_invocation_audit_invocation_ordinal = 1
        self._invocation_audit_event_count = 0
        self._invocation_audit_prompt_utf8_bytes = 0
        self._invocation_audit_metadata_utf8_bytes = 0
        self._invocation_audit_poisoned = False

    @property
    def attempt_count(self) -> int:
        with self._lock:
            return self._attempt_count

    @property
    def completed_call_count(self) -> int:
        with self._lock:
            return self._completed_call_count

    @property
    def failed_attempt_count(self) -> int:
        with self._lock:
            return self._failed_attempt_count

    def figure_call_ledger(
        self,
        request_id: str,
    ) -> tuple[SemanticFigureCallLedgerEntry, ...]:
        """Return the immutable distinct-image history for one request."""

        with self._lock:
            return tuple(
                self._figure_call_ledger_by_request_id.get(request_id, {}).values()
            )

    def figure_call_entry(
        self,
        *,
        request_id: str,
        image_sha256: str,
    ) -> SemanticFigureCallLedgerEntry | None:
        with self._lock:
            return self._figure_call_ledger_by_request_id.get(request_id, {}).get(
                image_sha256
            )

    def _settle_figure_call(
        self,
        invocation: SemanticInvocation,
        *,
        result: SemanticInvocationResult[BaseModel] | None = None,
        failure_code: str | None = None,
    ) -> None:
        if invocation.task_kind != SemanticTaskKind.figure_interpretation:
            return
        assert invocation.image_sha256 is not None
        with self._lock:
            request_ledger = self._figure_call_ledger_by_request_id.get(
                invocation.request_id
            )
            existing = (
                request_ledger.get(invocation.image_sha256)
                if request_ledger is not None
                else None
            )
            if existing is None or existing.status != SemanticFigureCallStatus.reserved:
                return
            if result is not None:
                settled = SemanticFigureCallLedgerEntry(
                    request_id=existing.request_id,
                    image_sha256=existing.image_sha256,
                    document_raw_digest=existing.document_raw_digest,
                    source_binding=existing.source_binding,
                    stage=existing.stage,
                    status=SemanticFigureCallStatus.succeeded,
                    result=result,
                )
            else:
                settled = SemanticFigureCallLedgerEntry(
                    request_id=existing.request_id,
                    image_sha256=existing.image_sha256,
                    document_raw_digest=existing.document_raw_digest,
                    source_binding=existing.source_binding,
                    stage=existing.stage,
                    status=SemanticFigureCallStatus.failed,
                    failure_code=failure_code or "semantic_runtime_error",
                )
            assert request_ledger is not None
            request_ledger[invocation.image_sha256] = settled

    @staticmethod
    def _figure_failure_code(error: BaseException) -> str:
        if isinstance(
            error,
            (SemanticCancellationError, SemanticProviderCancelledError),
        ):
            return "cancelled"
        if isinstance(error, (TimeoutError, SemanticProviderTimeoutError)):
            return "timeout"
        if isinstance(error, (SemanticInvalidOutputError, ValidationError)):
            return "invalid_output"
        if isinstance(error, SemanticPreDispatchRejectedError):
            return "pre_dispatch_rejected"
        if isinstance(error, SemanticBudgetExceededError):
            return "budget_exceeded"
        if isinstance(error, SemanticProviderUnavailableError):
            return "provider_unavailable"
        return "semantic_runtime_error"

    @property
    def input_token_count(self) -> int:
        with self._lock:
            return self._input_tokens

    @property
    def output_token_count(self) -> int:
        with self._lock:
            return self._output_tokens

    def provider_for_task(self, task_kind: SemanticTaskKind) -> SemanticProvider:
        """Return the task override or the runtime's default provider."""

        if task_kind not in self.registrations:
            raise ValueError(f"semantic task {task_kind.value!r} is not registered")
        return self.task_providers.get(task_kind, self.provider)

    def preflight(self) -> SemanticProviderReadiness:
        if not self.task_providers:
            return self.provider.preflight()
        providers = (self.provider, *self.task_providers.values())
        unique_providers: list[SemanticProvider] = []
        seen_provider_ids: set[int] = set()
        for provider in providers:
            if id(provider) not in seen_provider_ids:
                seen_provider_ids.add(id(provider))
                unique_providers.append(provider)
        readiness_results: list[SemanticProviderReadiness] = []
        for provider in unique_providers:
            try:
                readiness_results.append(provider.preflight())
            except Exception:
                readiness_results.append(
                    SemanticProviderReadiness(
                        ready=False,
                        execution_identity=provider.identity,
                        failure_code="semantic_provider_preflight_failed",
                    )
                )
        return next(
            (readiness for readiness in readiness_results if not readiness.ready),
            readiness_results[0],
        )

    @property
    def _wall_deadline(self) -> float:
        return self._started + self.budget.maximum_wall_seconds + self._wall_extension_seconds

    @property
    def deadline_expired(self) -> bool:
        return self._clock() >= self._wall_deadline

    def _admit_with_time_extension(self, admit: Callable[[], AdmissionT]) -> AdmissionT:
        request_extension = self.request_wall_extension
        if request_extension is None:
            return admit()
        # Only admissions share this lock. In-flight provider calls can still finish.
        with self._extension_lock:
            while True:
                try:
                    return admit()
                except _WallTimeExhaustedError as error:
                    now = self._clock()
                    remaining = max(0.0, self._wall_deadline - now)
                    seconds = request_extension(error.missing_seconds)
                    if seconds <= 0:
                        raise SemanticCancellationError("Time extension cancelled") from error
                    self._wall_extension_seconds += self._clock() + remaining + seconds - self._wall_deadline

    def reserve_wave(
        self, *, request_id: str, lease_id: str, task_kinds: tuple[SemanticTaskKind, ...],
    ) -> SemanticWaveBudgetLease:
        return self._admit_with_time_extension(lambda: self._reserve_wave(
            request_id=request_id, lease_id=lease_id, task_kinds=task_kinds,
        ))

    def _reserve_wave(
        self,
        *,
        request_id: str,
        lease_id: str,
        task_kinds: tuple[SemanticTaskKind, ...],
    ) -> SemanticWaveBudgetLease:
        """Atomically reserve the worst-case binding envelope for one wave."""

        if not task_kinds:
            raise ValueError("semantic wave lease requires at least one task")
        registrations = tuple(self.registrations.get(kind) for kind in task_kinds)
        if any(item is None for item in registrations):
            raise ValueError("semantic wave lease references an unregistered task")
        bindings = tuple(item.binding for item in registrations if item is not None)
        reserved_attempts = sum(1 + item.maximum_retries for item in bindings)
        reserved_calls = len(bindings)
        with self._lock:
            if lease_id in self._wave_leases:
                raise ValueError("semantic wave lease identity already exists")
            reserved_input = sum(
                self._estimated_tokens(
                    self._observed_input_tokens[item.task_kind],
                    item.initial_input_tokens,
                )
                for item in bindings
            )
            reserved_output = sum(
                self._estimated_tokens(
                    self._observed_output_tokens[item.task_kind],
                    item.initial_output_tokens,
                )
                for item in bindings
            )
            reserved_wall = sum(
                self._estimated_duration_seconds(
                    item.task_kind,
                    item.initial_duration_seconds,
                )
                for item in bindings
            )
            remaining_wall = self._wall_deadline - self._clock()
            checks = (
                (
                    self._attempt_count + self._reserved_attempts + reserved_attempts
                    <= self.budget.maximum_attempts,
                    "semantic attempt budget is exhausted",
                ),
                (
                    self._completed_call_count + self._reserved_completed_calls + reserved_calls
                    <= self.budget.maximum_completed_calls,
                    "semantic completed-call budget is exhausted",
                ),
                (
                    self._input_tokens + self._reserved_input_tokens + reserved_input
                    <= self.budget.maximum_input_tokens,
                    "semantic input-token budget is exhausted",
                ),
                (
                    self._output_tokens + self._reserved_output_tokens + reserved_output
                    <= self.budget.maximum_output_tokens,
                    "semantic output-token budget is exhausted",
                ),
            )
            failure = next((reason for passed, reason in checks if not passed), None)
            if failure is not None:
                raise SemanticBudgetExceededError(failure)
            required_wall = self._reserved_wall_seconds + reserved_wall
            tolerance = 0.1 if self.request_wall_extension else 0.0
            if required_wall - remaining_wall > tolerance:
                raise _WallTimeExhaustedError(required_wall - max(0.0, remaining_wall))
            ledger = _WaveLeaseLedger(
                lease_id=lease_id,
                request_id=request_id,
                reserved_attempts=reserved_attempts,
                reserved_completed_calls=reserved_calls,
                reserved_input_tokens=reserved_input,
                reserved_output_tokens=reserved_output,
                reserved_wall_seconds=reserved_wall,
                original_attempts=reserved_attempts,
                original_completed_calls=reserved_calls,
                original_input_tokens=reserved_input,
                original_output_tokens=reserved_output,
                original_wall_seconds=reserved_wall,
            )
            self._wave_leases[lease_id] = ledger
            self._reserved_attempts += reserved_attempts
            self._reserved_completed_calls += reserved_calls
            self._reserved_input_tokens += reserved_input
            self._reserved_output_tokens += reserved_output
            self._reserved_wall_seconds += reserved_wall
            return self._lease_snapshot(ledger, SemanticWaveLeaseState.reserved)

    @contextmanager
    def activate_wave_lease(self, lease_id: str):
        """Bind one admitted lease to calls made by the current branch thread."""

        with self._lock:
            ledger = self._wave_leases.get(lease_id)
            if ledger is None or ledger.closed:
                raise ValueError("semantic wave lease is not active")
        previous = getattr(self._thread_context, "wave_lease_id", None)
        self._thread_context.wave_lease_id = lease_id
        try:
            yield
        finally:
            self._thread_context.wave_lease_id = previous

    def release_wave(self, lease_id: str) -> SemanticWaveBudgetLease:
        """Release every unconsumed reservation exactly once after children are reaped."""

        with self._lock:
            ledger = self._wave_leases.get(lease_id)
            if ledger is None:
                raise ValueError("unknown semantic wave lease")
            if ledger.closed:
                raise ValueError("semantic wave lease was already settled")
            self._reserved_attempts -= ledger.reserved_attempts
            self._reserved_completed_calls -= ledger.reserved_completed_calls
            self._reserved_input_tokens -= ledger.reserved_input_tokens
            self._reserved_output_tokens -= ledger.reserved_output_tokens
            self._reserved_wall_seconds -= ledger.reserved_wall_seconds
            ledger.reserved_attempts = 0
            ledger.reserved_completed_calls = 0
            ledger.reserved_input_tokens = 0
            ledger.reserved_output_tokens = 0
            ledger.reserved_wall_seconds = 0
            ledger.closed = True
            state = (
                SemanticWaveLeaseState.committed
                if ledger.committed_calls
                else SemanticWaveLeaseState.released
            )
            return self._lease_snapshot(ledger, state)

    @staticmethod
    def _lease_snapshot(
        ledger: _WaveLeaseLedger,
        state: SemanticWaveLeaseState,
    ) -> SemanticWaveBudgetLease:
        return SemanticWaveBudgetLease(
            lease_id=ledger.lease_id,
            request_id=ledger.request_id,
            state=state,
            reserved_attempts=ledger.original_attempts,
            reserved_completed_calls=ledger.original_completed_calls,
            reserved_input_tokens=ledger.original_input_tokens,
            reserved_output_tokens=ledger.original_output_tokens,
            reserved_wall_seconds=ledger.original_wall_seconds,
            consumed_attempts=ledger.consumed_attempts,
            committed_calls=ledger.committed_calls,
            committed_input_tokens=ledger.committed_input_tokens,
            committed_output_tokens=ledger.committed_output_tokens,
        )

    def optional_work_decision(
        self,
        task_kind: SemanticTaskKind,
        *,
        protected_task_kinds: tuple[SemanticTaskKind, ...] = (),
        invocation: SemanticInvocation | None = None,
    ) -> SemanticBudgetReserveDecision:
        """Admit optional work only when it leaves the declared release reserve."""

        task_sequence = (task_kind, *protected_task_kinds)
        registrations = tuple(self.registrations.get(kind) for kind in task_sequence)
        if any(item is None for item in registrations):
            raise ValueError("optional reserve references an unregistered semantic task")
        bindings = tuple(item.binding for item in registrations if item is not None)
        if invocation is not None:
            if invocation.task_kind != task_kind:
                raise ValueError("optional work must match the requested task")
            selected = self.registrations[task_kind].for_invocation(invocation).binding
            # Reserve the optional call's full timeout. Count source text conservatively,
            # including JSON escapes and an allowance for the template and schema.
            bindings = (
                selected.model_copy(update={
                    "initial_duration_seconds": selected.timeout_seconds,
                    "initial_input_tokens": max(
                        selected.initial_input_tokens, len(invocation.prompt.encode()) + 2_000
                    ),
                }),
                *bindings[1:],
            )
        required_attempts = sum(1 + item.maximum_retries for item in bindings)
        required_calls = len(bindings)
        required_wall = sum(
            self._estimated_duration_seconds(item.task_kind, item.initial_duration_seconds)
            for item in bindings
        )
        required_input = sum(
            self._estimated_tokens(
                self._observed_input_tokens[item.task_kind],
                item.initial_input_tokens,
            )
            for item in bindings
        )
        required_output = sum(
            self._estimated_tokens(
                self._observed_output_tokens[item.task_kind],
                item.initial_output_tokens,
            )
            for item in bindings
        )
        with self._lock:
            remaining_attempts = max(
                0,
                self.budget.maximum_attempts - self._attempt_count - self._reserved_attempts,
            )
            remaining_calls = max(
                0,
                self.budget.maximum_completed_calls
                - self._completed_call_count
                - self._reserved_completed_calls,
            )
            remaining_input = max(
                0,
                self.budget.maximum_input_tokens - self._input_tokens - self._reserved_input_tokens,
            )
            remaining_output = max(
                0,
                self.budget.maximum_output_tokens
                - self._output_tokens
                - self._reserved_output_tokens,
            )
            remaining_wall = max(
                0.0,
                self._wall_deadline - self._clock()
                - self._reserved_wall_seconds,
            )
        checks = (
            (remaining_attempts >= required_attempts, "semantic attempt reserve is too small"),
            (remaining_calls >= required_calls, "semantic completed-call reserve is too small"),
            (remaining_input >= required_input, "semantic input-token reserve is too small"),
            (remaining_output >= required_output, "semantic output-token reserve is too small"),
            (remaining_wall >= required_wall, "semantic wall-time reserve is too small"),
        )
        failure = next((reason for passed, reason in checks if not passed), None)
        return SemanticBudgetReserveDecision(
            admitted=failure is None,
            reason=failure or "optional work fits within the protected semantic reserve",
            remaining_attempts=remaining_attempts,
            remaining_completed_calls=remaining_calls,
            remaining_input_tokens=remaining_input,
            remaining_output_tokens=remaining_output,
            remaining_wall_seconds=remaining_wall,
            estimated_required_wall_seconds=required_wall,
        )

    def _estimated_duration_seconds(
        self,
        task_kind: SemanticTaskKind,
        initial_duration_seconds: float,
    ) -> float:
        observed = self._observed_duration_seconds[task_kind]
        if not observed:
            return initial_duration_seconds
        return max(initial_duration_seconds, sum(observed) / len(observed))

    @staticmethod
    def _estimated_tokens(observed: list[int], initial_tokens: int) -> int:
        if not observed:
            return initial_tokens
        return max(initial_tokens, round(sum(observed) / len(observed)))

    def _begin_invocation_audit(
        self,
        invocation: SemanticInvocation,
    ) -> int | None:
        if self.invocation_audit_sink is None:
            return None
        try:
            self._require_bounded_audit_identity(invocation)
            registration = self.registrations.get(invocation.task_kind)
            if registration is not None:
                registration = registration.for_invocation(invocation)
            provider = self.provider_for_task(invocation.task_kind)
            schema_digest = (
                _canonical_digest(
                    self._generation_schema(invocation)
                )
                if registration is not None
                else None
            )
            binding_json = (
                _canonical_json(registration.binding.model_dump(mode="json"))
                if registration is not None
                else None
            )
            provider_identity_json = _canonical_json(
                provider.identity.model_dump(mode="json")
            )
            disclosure_identity_json = _canonical_json(self._disclosure_identity(invocation))
            figure_binding_json = (
                _canonical_json(invocation.figure_source_binding.model_dump(mode="json"))
                if invocation.figure_source_binding is not None
                else None
            )
            output_model_identity = (
                f"{registration.output_model.__module__}.{registration.output_model.__qualname__}"
                if registration is not None
                else None
            )
            return self._append_invocation_audit_event(
                invocation=invocation,
                event_kind="invocation_started",
                starts_invocation=True,
                captured_prompt=invocation.prompt,
                prompt_kind="base",
                ordered_artifact_digests=invocation.input_artifact_digests,
                disclosure_identity_json=disclosure_identity_json,
                figure_source_binding_json=figure_binding_json,
                figure_call_stage=(
                    invocation.figure_call_stage.value
                    if invocation.figure_call_stage is not None
                    else None
                ),
                provider_identity_json=provider_identity_json,
                registered_binding_json=binding_json,
                output_model_identity=output_model_identity,
                strict_output_schema_digest=schema_digest,
            )
        except SemanticInvocationAuditRefusal:
            raise
        except Exception as exc:
            self._poison_invocation_audit()
            raise SemanticInvocationAuditRefusal(
                "semantic invocation identity could not be captured; runtime is poisoned"
            ) from exc

    def _require_bounded_audit_identity(self, invocation: SemanticInvocation) -> None:
        """Refuse huge identity lists before serializing their JSON representation."""

        size_bound = self._bounded_source_identity_size(invocation.source_disclosures)
        authority = self.disclosure_authority
        if authority is not None:
            size_bound += self._bounded_string_size(
                (authority.authority_id, authority.authority_digest, authority.session_nonce_digest)
            )
        if size_bound > self.invocation_audit_limits.maximum_event_metadata_utf8_bytes:
            self._poison_invocation_audit()
            raise SemanticInvocationAuditRefusal(
                "semantic invocation identity exceeds the audit event metadata limit"
            )

    @staticmethod
    def _bounded_string_size(values: Iterable[str]) -> int:
        """Conservatively bound JSON text without first allocating its encoding."""

        return sum(12 * len(value) + 16 for value in values)

    @classmethod
    def _bounded_source_identity_size(cls, entries: Iterable[SemanticSourceDisclosure]) -> int:
        size_bound = 4_096
        for entry in entries:
            size_bound += 512
            size_bound += cls._bounded_string_size(
                (
                    entry.document_id,
                    entry.source_artifact_id,
                    entry.source_kind,
                    entry.source_digest,
                    entry.transformation,
                    entry.prompt_fragment_digest,
                )
            )
        return size_bound

    @classmethod
    def _bounded_event_metadata_size(cls, values: Iterable[str | None]) -> int:
        return 4_096 + sum(
            12 * len(value) + 16 for value in values if value is not None
        )

    def _append_invocation_audit_event(
        self,
        *,
        invocation: SemanticInvocation,
        event_kind: str,
        invocation_ordinal: int | None = None,
        starts_invocation: bool = False,
        captured_prompt: str | None = None,
        prompt_kind: str | None = None,
        base_prompt_digest: str | None = None,
        base_prompt_characters: int | None = None,
        base_prompt_utf8_bytes: int | None = None,
        ordered_artifact_digests: tuple[str, ...] = (),
        disclosure_identity_json: str | None = None,
        figure_source_binding_json: str | None = None,
        figure_call_stage: str | None = None,
        provider_identity_json: str | None = None,
        registered_binding_json: str | None = None,
        output_model_identity: str | None = None,
        strict_output_schema_digest: str | None = None,
        attempt_ordinal: int | None = None,
        call_record_json: str | None = None,
        call_record_digest: str | None = None,
        output_digest: str | None = None,
        output_characters: int | None = None,
        output_utf8_bytes: int | None = None,
        validation_failure_codes: tuple[str, ...] = (),
        failure_code: str | None = None,
        provider_started_ns: int | None = None,
        provider_completed_ns: int | None = None,
        owner_invocation_ordinal: int | None = None,
        result_invocation_digest: str | None = None,
    ) -> int:
        sink = self.invocation_audit_sink
        if sink is None:
            raise SemanticInvocationAuditRefusal(
                "semantic invocation audit sink is not configured"
            )
        try:
            prompt_utf8_bytes = (
                _audit_prompt_utf8_size(captured_prompt) if captured_prompt is not None else 0
            )
            metadata_utf8_bytes = self._bounded_event_metadata_size(
                (
                    event_kind,
                    invocation.request_id,
                    invocation.task_id,
                    invocation.task_kind.value,
                    self.semantic_profile_id,
                    *ordered_artifact_digests,
                    disclosure_identity_json,
                    figure_source_binding_json,
                    figure_call_stage,
                    provider_identity_json,
                    registered_binding_json,
                    output_model_identity,
                    strict_output_schema_digest,
                    prompt_kind,
                    # The fixed SHA-256 length preserves the existing metadata charge
                    # without hashing or encoding a prompt before admission.
                    "sha256:" + "0" * 64 if captured_prompt is not None else None,
                    call_record_json,
                    call_record_digest,
                    output_digest,
                    *validation_failure_codes,
                    failure_code,
                    result_invocation_digest,
                )
            )
        except Exception as exc:
            self._poison_invocation_audit()
            raise SemanticInvocationAuditRefusal(
                "semantic audit event size could not be bounded; runtime is poisoned"
            ) from exc
        with self._invocation_audit_sequence_lock:
            if self._invocation_audit_poisoned:
                raise SemanticInvocationAuditRefusal(
                    "semantic invocation audit is incomplete; runtime is poisoned"
                )
            if self._invocation_audit_event_count >= self.invocation_audit_limits.maximum_events:
                self._invocation_audit_poisoned = True
                raise SemanticInvocationAuditRefusal(
                    "semantic invocation audit event limit was exhausted"
                )
            if (
                self._invocation_audit_prompt_utf8_bytes + prompt_utf8_bytes
                > self.invocation_audit_limits.maximum_prompt_utf8_bytes
            ):
                self._invocation_audit_poisoned = True
                raise SemanticInvocationAuditRefusal(
                    "semantic invocation audit prompt limit was exhausted"
                )
            if (
                metadata_utf8_bytes
                > self.invocation_audit_limits.maximum_event_metadata_utf8_bytes
                or self._invocation_audit_metadata_utf8_bytes + metadata_utf8_bytes
                > self.invocation_audit_limits.maximum_metadata_utf8_bytes
            ):
                self._invocation_audit_poisoned = True
                raise SemanticInvocationAuditRefusal(
                    "semantic invocation audit metadata limit was exhausted"
                )
            if starts_invocation:
                assigned_invocation_ordinal = self._next_invocation_audit_invocation_ordinal
            elif invocation_ordinal is not None:
                assigned_invocation_ordinal = invocation_ordinal
            else:
                self._invocation_audit_poisoned = True
                raise SemanticInvocationAuditRefusal(
                    "semantic invocation audit event has no invocation identity"
                )
            event_ordinal = self._next_invocation_audit_event_ordinal
            prompt_characters = len(captured_prompt) if captured_prompt is not None else None
            try:
                prompt_digest = (
                    _audit_prompt_digest(captured_prompt)
                    if captured_prompt is not None
                    else None
                )
            except Exception as exc:
                self._invocation_audit_poisoned = True
                raise SemanticInvocationAuditRefusal(
                    "semantic audit event size could not be bounded; runtime is poisoned"
                ) from exc
            if starts_invocation and captured_prompt is not None:
                base_prompt_digest = prompt_digest
                base_prompt_characters = prompt_characters
                base_prompt_utf8_bytes = prompt_utf8_bytes
            try:
                event = SemanticInvocationAuditEvent(
                    event_ordinal=event_ordinal,
                    invocation_ordinal=assigned_invocation_ordinal,
                    event_kind=event_kind,
                    request_id=invocation.request_id,
                    task_id=invocation.task_id,
                    task_kind=invocation.task_kind.value,
                    semantic_profile_id=self.semantic_profile_id,
                    base_prompt_digest=base_prompt_digest,
                    base_prompt_characters=base_prompt_characters,
                    base_prompt_utf8_bytes=base_prompt_utf8_bytes,
                    ordered_artifact_digests=ordered_artifact_digests,
                    disclosure_identity_json=disclosure_identity_json,
                    figure_source_binding_json=figure_source_binding_json,
                    figure_call_stage=figure_call_stage,
                    provider_identity_json=provider_identity_json,
                    registered_binding_json=registered_binding_json,
                    output_model_identity=output_model_identity,
                    strict_output_schema_digest=strict_output_schema_digest,
                    prompt_kind=prompt_kind,
                    prompt_digest=prompt_digest,
                    prompt_characters=prompt_characters,
                    prompt_utf8_bytes=(
                        prompt_utf8_bytes if captured_prompt is not None else None
                    ),
                    captured_prompt=captured_prompt,
                    attempt_ordinal=attempt_ordinal,
                    call_record_json=call_record_json,
                    call_record_digest=call_record_digest,
                    output_digest=output_digest,
                    output_characters=output_characters,
                    output_utf8_bytes=output_utf8_bytes,
                    validation_failure_codes=validation_failure_codes,
                    failure_code=failure_code,
                    provider_started_ns=provider_started_ns,
                    provider_completed_ns=provider_completed_ns,
                    owner_invocation_ordinal=owner_invocation_ordinal,
                    result_invocation_digest=result_invocation_digest,
                )
                sink.append(event)
            except Exception as exc:
                self._invocation_audit_poisoned = True
                raise SemanticInvocationAuditRefusal(
                    "semantic invocation audit sink failed; runtime is poisoned"
                ) from exc
            self._next_invocation_audit_event_ordinal += 1
            if starts_invocation:
                self._next_invocation_audit_invocation_ordinal += 1
            self._invocation_audit_event_count += 1
            self._invocation_audit_prompt_utf8_bytes += prompt_utf8_bytes
            self._invocation_audit_metadata_utf8_bytes += metadata_utf8_bytes
            return assigned_invocation_ordinal

    def _append_audit_call_record(
        self,
        record: SemanticCallRecord,
        *,
        invocation: SemanticInvocation,
        invocation_ordinal: int | None,
        raw_output_json: str | None = None,
    ) -> None:
        try:
            self.call_record_sink.append(record)
            if (observations := _DISPATCH_OBSERVATIONS.get()) is not None:
                observations.append(record.provider_call)
        except Exception as exc:
            if self.invocation_audit_sink is None:
                raise
            with self._invocation_audit_sequence_lock:
                self._invocation_audit_poisoned = True
            raise SemanticInvocationAuditRefusal(
                "semantic call-record capture failed; runtime is poisoned"
            ) from exc
        if self.invocation_audit_sink is None or invocation_ordinal is None:
            return
        try:
            self._require_bounded_audit_identity(invocation)
            record_payload = record.model_dump(mode="json")
            record_json = _canonical_json(record_payload)
            is_reuse_record = record.reused_from_invocation_digest is not None
            self._append_invocation_audit_event(
                invocation=invocation,
                invocation_ordinal=invocation_ordinal,
                event_kind=(
                    "reuse_record_captured" if is_reuse_record else "attempt_record_captured"
                ),
                attempt_ordinal=None if is_reuse_record else record.attempt_count,
                call_record_json=record_json,
                call_record_digest=_canonical_digest(record_payload),
                output_digest=record.output_digest,
                output_characters=(
                    len(raw_output_json) if raw_output_json is not None else record.output_chars
                ),
                output_utf8_bytes=(
                    len(raw_output_json.encode("utf-8"))
                    if raw_output_json is not None
                    else None
                ),
                validation_failure_codes=record.validation_failure_codes,
                failure_code=record.failure_code,
                provider_started_ns=record.provider_started_ns,
                provider_completed_ns=record.provider_completed_ns,
                result_invocation_digest=record.reused_from_invocation_digest,
            )
        except SemanticInvocationAuditRefusal:
            raise
        except Exception as exc:
            self._poison_invocation_audit()
            raise SemanticInvocationAuditRefusal(
                "semantic call record could not be serialized for audit; runtime is poisoned"
            ) from exc

    @staticmethod
    def _invocation_failure_code(error: BaseException) -> str:
        if isinstance(error, SemanticInvocationAuditRefusal):
            return "audit_capture_refused"
        if isinstance(error, (SemanticCancellationError, SemanticProviderCancelledError)):
            return "cancelled"
        if isinstance(error, (TimeoutError, SemanticProviderTimeoutError)):
            return "timeout"
        if isinstance(error, (SemanticInvalidOutputError, ValidationError)):
            return "invalid_output"
        if isinstance(error, SemanticPreDispatchRejectedError):
            return "pre_dispatch_rejected"
        if isinstance(error, SemanticBudgetExceededError):
            return "budget_exceeded"
        if isinstance(error, SemanticProviderUnavailableError):
            return "provider_unavailable"
        return type(error).__name__[:200]

    def invoke(self, invocation: SemanticInvocation) -> SemanticInvocationResult[BaseModel]:
        """Run one exact invocation, sharing an in-flight owner when admitted."""

        if self.question_generation_guard is not None:
            from super_rag.semantic.generation_guard import guard_generation

            self.question_generation_guard()
            with guard_generation(self.question_generation_guard):
                result = self._invoke_checked(invocation)
            self.question_generation_guard()
            if invocation.task_kind == SemanticTaskKind.factual_review and self.question_reviewed:
                self.question_reviewed(invocation, result.invocation_digest)
            return result
        return self._invoke_checked(invocation)

    def _invoke_checked(self, invocation: SemanticInvocation) -> SemanticInvocationResult[BaseModel]:
        # Append before hashing, fitting, auditing and dispatch. Existing source spans do not move.
        if (not invocation.independent_reading and self.question_instructions
                and (extra := self.question_instructions(invocation.task_kind))):
            invocation = invocation.model_copy(update={"prompt": invocation.prompt + "\n" + extra})
        if self.question_advice is not None and not invocation.independent_reading and invocation.task_kind in (
            SemanticTaskKind.claim_extraction, SemanticTaskKind.answer_draft, SemanticTaskKind.fast_answer_draft,
        ):
            invocation = self.question_advice(invocation)
        audit_invocation_ordinal = self._begin_invocation_audit(invocation)
        if not self.enable_exact_in_run_reuse or invocation.independent_reading:
            try:
                result = self._invoke_owner(
                    invocation,
                    audit_invocation_ordinal=audit_invocation_ordinal,
                )
            except BaseException as exc:
                self._settle_figure_call(
                    invocation,
                    failure_code=self._figure_failure_code(exc),
                )
                if (
                    audit_invocation_ordinal is not None
                    and not isinstance(exc, SemanticInvocationAuditRefusal)
                ):
                    try:
                        self._append_invocation_audit_event(
                            invocation=invocation,
                            invocation_ordinal=audit_invocation_ordinal,
                            event_kind="invocation_failed",
                            failure_code=self._invocation_failure_code(exc),
                        )
                    except SemanticInvocationAuditRefusal as audit_error:
                        raise audit_error from exc
                raise
            self._settle_figure_call(invocation, result=result)
            if audit_invocation_ordinal is not None:
                self._append_invocation_audit_event(
                    invocation=invocation,
                    invocation_ordinal=audit_invocation_ordinal,
                    event_kind="invocation_returned",
                    owner_invocation_ordinal=audit_invocation_ordinal,
                    result_invocation_digest=result.invocation_digest,
                    output_digest=result.output_digest,
                )
            return result
        try:
            reuse_key = self._reuse_key(invocation)
        except BaseException as exc:
            if (
                audit_invocation_ordinal is not None
                and not isinstance(exc, SemanticInvocationAuditRefusal)
            ):
                try:
                    self._append_invocation_audit_event(
                        invocation=invocation,
                        invocation_ordinal=audit_invocation_ordinal,
                        event_kind="invocation_failed",
                        failure_code=self._invocation_failure_code(exc),
                    )
                except SemanticInvocationAuditRefusal as audit_error:
                    raise audit_error from exc
            raise
        with self._lock:
            flight = self._inflight_invocations.get(reuse_key)
            if flight is None:
                flight = _InvocationFlight(
                    event=threading.Event(),
                    owner_invocation_ordinal=audit_invocation_ordinal,
                )
                self._inflight_invocations[reuse_key] = flight
                owner = True
            else:
                owner = False
        if not owner:
            if audit_invocation_ordinal is not None:
                self._append_invocation_audit_event(
                    invocation=invocation,
                    invocation_ordinal=audit_invocation_ordinal,
                    event_kind="inflight_follower_joined",
                    owner_invocation_ordinal=flight.owner_invocation_ordinal,
                )
            while not flight.event.wait(timeout=0.02):
                if invocation.cancellation.is_set():
                    error = SemanticCancellationError(
                        "semantic single-flight follower was cancelled"
                    )
                    if audit_invocation_ordinal is not None:
                        self._append_invocation_audit_event(
                            invocation=invocation,
                            invocation_ordinal=audit_invocation_ordinal,
                            event_kind="inflight_follower_failed",
                            owner_invocation_ordinal=flight.owner_invocation_ordinal,
                            failure_code="cancelled",
                        )
                    raise error
            if flight.error is not None:
                if audit_invocation_ordinal is not None:
                    self._append_invocation_audit_event(
                        invocation=invocation,
                        invocation_ordinal=audit_invocation_ordinal,
                        event_kind="inflight_follower_failed",
                        owner_invocation_ordinal=flight.owner_invocation_ordinal,
                        failure_code=self._invocation_failure_code(flight.error),
                    )
                raise flight.error
            if flight.result is None:
                missing_result_error = SemanticRuntimeError(
                    "semantic single-flight owner settled without a result"
                )
                if audit_invocation_ordinal is not None:
                    self._append_invocation_audit_event(
                        invocation=invocation,
                        invocation_ordinal=audit_invocation_ordinal,
                        event_kind="inflight_follower_failed",
                        owner_invocation_ordinal=flight.owner_invocation_ordinal,
                        failure_code="owner_result_missing",
                    )
                raise missing_result_error
            self._append_reuse_record(
                invocation,
                flight.result,
                audit_invocation_ordinal=audit_invocation_ordinal,
            )
            if audit_invocation_ordinal is not None:
                with self._lock:
                    result_owner_ordinal = self._completed_invocation_owner_ordinals.get(reuse_key)
                if result_owner_ordinal is None:
                    self._poison_invocation_audit()
                    raise SemanticInvocationAuditRefusal(
                        "single-flight result has no captured owner identity"
                    )
                self._append_invocation_audit_event(
                    invocation=invocation,
                    invocation_ordinal=audit_invocation_ordinal,
                    event_kind="inflight_follower_returned",
                    owner_invocation_ordinal=result_owner_ordinal,
                    result_invocation_digest=flight.result.invocation_digest,
                )
            return flight.result
        try:
            result = self._invoke_owner(
                invocation,
                audit_invocation_ordinal=audit_invocation_ordinal,
            )
            self._settle_figure_call(invocation, result=result)
        except BaseException as exc:
            self._settle_figure_call(
                invocation,
                failure_code=self._figure_failure_code(exc),
            )
            final_error = exc
            if (
                audit_invocation_ordinal is not None
                and not isinstance(exc, SemanticInvocationAuditRefusal)
            ):
                try:
                    self._append_invocation_audit_event(
                        invocation=invocation,
                        invocation_ordinal=audit_invocation_ordinal,
                        event_kind="invocation_failed",
                        failure_code=self._invocation_failure_code(exc),
                    )
                except SemanticInvocationAuditRefusal as audit_error:
                    final_error = audit_error
            with self._lock:
                flight.error = final_error
                self._inflight_invocations.pop(reuse_key, None)
                flight.event.set()
            if final_error is exc:
                raise
            raise final_error from exc
        with self._lock:
            flight.result = result
            self._inflight_invocations.pop(reuse_key, None)
            flight.event.set()
        return result

    def _poison_invocation_audit(self) -> None:
        with self._invocation_audit_sequence_lock:
            self._invocation_audit_poisoned = True

    def _generation_schema(self, invocation: SemanticInvocation) -> dict[str, Any]:
        registration = self.registrations[invocation.task_kind].for_invocation(invocation)
        model = registration.output_model if invocation.independent_reading else (
            self.question_annotations.get(invocation.task_kind, registration.output_model)
        )
        schema = strict_output_schema(model.model_json_schema())
        if invocation.requirement_review_context is not None:
            bind_limitation_count(schema, invocation.requirement_review_context)
        if self.provider_for_task(invocation.task_kind).identity.provider == SemanticProviderKind.llama_cpp:
            return local_generation_schema(
                schema, review_unit_count=invocation.review_unit_count,
                requirement_review=invocation.requirement_review_context,
                approved_draft_claim_aliases=invocation.approved_draft_claim_aliases,
            )
        return schema

    def _reuse_key(self, invocation: SemanticInvocation) -> str:
        registration = self.registrations.get(invocation.task_kind)
        if registration is None:
            raise ValueError(f"semantic task {invocation.task_kind.value!r} is not registered")
        registration = registration.for_invocation(invocation)
        binding = registration.binding
        provider = self.provider_for_task(invocation.task_kind)
        self._validate_figure_dispatch(invocation, provider)
        schema_digest = _canonical_digest(
            self._generation_schema(invocation)
        )
        return _canonical_digest(
            {
                "semantic_profile_id": self.semantic_profile_id,
                "request_id": invocation.request_id,
                "task_kind": invocation.task_kind.value,
                "input_digest": _digest_text(invocation.prompt),
                "input_artifact_digests": invocation.input_artifact_digests,
                "binding": binding.model_dump(mode="json"),
                "output_schema_digest": schema_digest,
                "provider_identity": provider.identity.model_dump(mode="json"),
                "disclosure_identity": self._disclosure_identity(invocation),
                "figure_source_binding": (
                    invocation.figure_source_binding.model_dump(mode="json")
                    if invocation.figure_source_binding is not None
                    else None
                ),
                "figure_call_stage": invocation.figure_call_stage,
            }
        )

    def _invoke_owner(
        self,
        invocation: SemanticInvocation,
        *,
        audit_invocation_ordinal: int | None = None,
    ) -> SemanticInvocationResult[BaseModel]:
        registration = self.registrations.get(invocation.task_kind)
        if registration is None:
            raise ValueError(f"semantic task {invocation.task_kind.value!r} is not registered")
        registration = registration.for_invocation(invocation)
        binding = registration.binding
        provider = self.provider_for_task(invocation.task_kind)
        self._validate_figure_dispatch(invocation, provider)
        if len(invocation.prompt) > binding.maximum_input_chars:
            raise EvidenceInputSizeError(
                invocation.task_kind.value, len(invocation.prompt), binding.maximum_input_chars
            )
        if invocation.cancellation.is_set():
            raise SemanticCancellationError("semantic invocation was cancelled before dispatch")
        schema = self._generation_schema(invocation)
        schema_digest = _canonical_digest(schema)
        input_digest = invocation.input_digest()
        # One exact identity joins flights, completed results and audit owners.
        # The published invocation digest intentionally remains unchanged.
        reuse_key = self._reuse_key(invocation)
        with self._lock:
            reused = (
                self._completed_invocations.get(reuse_key)
                if self.enable_exact_in_run_reuse and not invocation.independent_reading
                else None
            )
            reused_owner_ordinal = (
                self._completed_invocation_owner_ordinals.get(reuse_key)
                if reused is not None
                else None
            )
        if reused is not None:
            self._append_reuse_record(
                invocation,
                reused,
                audit_invocation_ordinal=audit_invocation_ordinal,
            )
            if audit_invocation_ordinal is not None:
                if reused_owner_ordinal is None:
                    self._poison_invocation_audit()
                    raise SemanticInvocationAuditRefusal(
                        "completed cache result has no captured owner identity"
                    )
                self._append_invocation_audit_event(
                    invocation=invocation,
                    invocation_ordinal=audit_invocation_ordinal,
                    event_kind="completed_cache_reuse",
                    owner_invocation_ordinal=reused_owner_ordinal,
                    result_invocation_digest=reused.invocation_digest,
                )
            return reused
        maximum_attempts = (
            1
            if invocation.task_kind == SemanticTaskKind.figure_interpretation or self.question_correction
            else 1 + binding.maximum_retries
        )
        if invocation.task_kind == SemanticTaskKind.figure_interpretation:
            assert invocation.image_sha256 is not None
            assert invocation.figure_document_raw_digest is not None
            durable_image_digests = (
                self.durable_attempt_runner.figure_image_digests()
                if self.durable_attempt_runner is not None
                and self.semantic_profile_id
                in {
                    "ragi-codex-semantic-pipeline.v81",
                    "ragi-codex-semantic-pipeline.v82",
                    "ragi-codex-semantic-pipeline.v83",
                    "ragi-codex-semantic-pipeline.v84",
                    "ragi-codex-semantic-pipeline.v85",
                    "ragi-codex-semantic-pipeline.v86",
                    "ragi-codex-semantic-pipeline.v87",
                }
                else frozenset()
            )
            with self._lock:
                request_ledger = self._figure_call_ledger_by_request_id.setdefault(
                    invocation.request_id, {}
                )
                existing = request_ledger.get(invocation.image_sha256)
                if (
                    existing is not None
                    and existing.source_binding != invocation.figure_source_binding
                ):
                    raise SemanticPreDispatchRejectedError(
                        "a repeated figure image cannot change its authenticated source binding"
                    )
                if existing is not None:
                    raise SemanticPreDispatchRejectedError(
                        "a question cannot dispatch the same figure image more than once"
                    )
                consumed_image_digests = durable_image_digests.union(request_ledger)
                if (
                    invocation.image_sha256 not in consumed_image_digests
                    and len(consumed_image_digests)
                    >= self.maximum_figure_images_per_request
                ):
                    raise SemanticPreDispatchRejectedError(
                        "a question may dispatch at most three distinct figure images"
                        if self.maximum_figure_images_per_request
                        == _MAXIMUM_FIGURE_IMAGES_PER_REQUEST
                        else "a question exceeded its permitted distinct figure image count"
                    )
                request_ledger[invocation.image_sha256] = SemanticFigureCallLedgerEntry(
                    request_id=invocation.request_id,
                    image_sha256=invocation.image_sha256,
                    document_raw_digest=invocation.figure_document_raw_digest,
                    source_binding=invocation.figure_source_binding,
                    stage=invocation.figure_call_stage,
                    status=SemanticFigureCallStatus.reserved,
                )
        last_error: Exception | None = None
        schema_repair_hint = ""
        retry_reason: str | None = None
        started = time.perf_counter_ns()
        for local_attempt in range(1, maximum_attempts + 1):
            prompt = invocation.prompt
            if local_attempt > 1 and retry_reason == "invalid_output":
                prompt += (
                    "\n\nThe previous response did not match the required JSON schema. "
                    "Return only one JSON object that matches it exactly." + schema_repair_hint
                )
                if len(prompt) > binding.maximum_input_chars:
                    raise EvidenceInputSizeError(
                        invocation.task_kind.value, len(prompt), binding.maximum_input_chars
                    )
            # A dispatched call cannot be paused safely. Ask at the boundary before
            # sending it if the request could cut short its normal provider timeout.
            required_wall = binding.timeout_seconds if self.request_wall_extension else 0.0
            self._admit_with_time_extension(partial(self._reserve_attempt, required_wall))
            attempt_started = time.perf_counter_ns()
            attempt_started_clock = self._clock()
            if audit_invocation_ordinal is not None:
                self._append_invocation_audit_event(
                    invocation=invocation,
                    invocation_ordinal=audit_invocation_ordinal,
                    event_kind="attempt_prompt_prepared",
                    prompt_kind="attempt",
                    captured_prompt=prompt,
                    attempt_ordinal=local_attempt,
                )
            remaining_wall_seconds = max(
                0.01,
                self._wall_deadline - self._clock(),
            )
            attempt_binding = binding.model_copy(
                update={"timeout_seconds": min(binding.timeout_seconds, remaining_wall_seconds)}
            )
            attempt_deadline = min(
                self._wall_deadline,
                attempt_started_clock + binding.timeout_seconds,
            )

            def remaining_dispatch_seconds(deadline: float = attempt_deadline) -> float:
                if invocation.cancellation.is_set():
                    raise SemanticProviderCancelledError("semantic dispatch cancelled")
                remaining = deadline - self._clock()
                if remaining <= 0:
                    raise SemanticProviderTimeoutError("semantic dispatch deadline expired")
                return remaining
            attempted_input_digest = _digest_text(prompt)
            response: SemanticProviderResponse | None = None
            settle_first = invocation.independent_reading or registration.settle_before_validation
            provider_queue_ms = 0.0
            provider_started_ns: int | None = None
            provider_completed_ns: int | None = None
            durable_handle: DurableSemanticAttempt | None = None
            serving_disclosure_decision: object | None = None
            try:
                capacity_lease = None
                if self.provider_governor is not None:
                    queue_started_ns = time.perf_counter_ns()
                    try:
                        capacity_lease = self.provider_governor.acquire(
                            cancellation=invocation.cancellation,
                            timeout_seconds=remaining_dispatch_seconds(),
                        )
                    except InterruptedError as exc:
                        provider_queue_ms = (time.perf_counter_ns() - queue_started_ns) / 1_000_000
                        raise SemanticProviderCancelledError(
                            "provider_capacity_wait_cancelled"
                        ) from exc
                    except TimeoutError as exc:
                        provider_queue_ms = (time.perf_counter_ns() - queue_started_ns) / 1_000_000
                        raise SemanticProviderTimeoutError(
                            "provider_capacity_wait_timeout"
                        ) from exc
                    provider_queue_ms = (time.perf_counter_ns() - queue_started_ns) / 1_000_000
                try:
                    transport_binding = attempt_binding.model_copy(
                        update={"timeout_seconds": remaining_dispatch_seconds()}
                    )
                    serving_disclosure_decision = self._run_pre_dispatch_guard(
                        invocation=invocation,
                        binding=binding,
                        provider=provider,
                        prompt=prompt,
                        output_schema_digest=schema_digest,
                        attempt_ordinal=local_attempt,
                        timeout_seconds=transport_binding.timeout_seconds,
                    )
                    # A verifier or live revocation lookup may take time. Keep the
                    # provider's actual timeout anchored to the remaining deadline.
                    transport_binding = transport_binding.model_copy(
                        update={"timeout_seconds": remaining_dispatch_seconds()}
                    )
                    provider_started_ns = time.perf_counter_ns()
                    for trace_stage in _answer_trace_prompt_stages(invocation.task_kind):
                        heading = (
                            f"Semantic provider request for {invocation.task_kind.value}, "
                            f"task {invocation.task_id}, attempt {local_attempt}"
                        )
                        _record_answer_trace(
                            request_id=invocation.request_id,
                            stage=trace_stage,
                            heading=heading,
                            content=_answer_trace_request_content(prompt, schema),
                        )
                    if self.durable_attempt_runner is not None:
                        if invocation.image_path is not None:
                            durable_image_invoke = getattr(
                                provider, "invoke_durable_with_image", None
                            )
                            if durable_image_invoke is None:
                                raise SemanticProviderUnavailableError(
                                    "semantic provider lacks durable image dispatch"
                                )
                        # The durable runner owns authorization, budget, and lifecycle.
                        with use_trace(trace_for(invocation.request_id) or active_trace()):
                            durable_handle = self.durable_attempt_runner.invoke(
                                invocation=invocation,
                                binding=binding,
                                prompt=prompt,
                                output_schema=schema,
                                provider_retry_ordinal=local_attempt,
                                provider=provider,
                                dispatch_timeout_seconds=remaining_dispatch_seconds,
                            )
                        response = durable_handle.response
                        response_trace_stage = _answer_trace_response_stage(
                            invocation.task_kind
                        )
                        if response_trace_stage is not None:
                            _record_answer_trace(
                                request_id=invocation.request_id,
                                stage=response_trace_stage,
                                heading=(
                                    f"Raw semantic provider response for "
                                    f"{invocation.task_kind.value}, attempt {local_attempt}"
                                ),
                                content=response.output_json,
                            )
                    elif invocation.image_path is not None:
                        image_invoke = getattr(provider, "invoke_with_image", None)
                        if image_invoke is None:
                            raise SemanticProviderUnavailableError(
                                "semantic provider does not support image input"
                            )
                        try:
                            with use_trace(trace_for(invocation.request_id) or active_trace()):
                                response = image_invoke(
                                    prompt=prompt,
                                    output_schema=schema,
                                    binding=transport_binding,
                                    cancellation=invocation.cancellation,
                                    image_path=invocation.image_path,
                                    image_sha256=invocation.image_sha256,
                                )
                        except (
                            SemanticProviderCancelledError,
                            SemanticProviderTimeoutError,
                            SemanticProviderUnavailableError,
                            SemanticPreDispatchRejectedError,
                        ):
                            raise
                        except Exception as exc:
                            raise SemanticProviderUnavailableError(
                                "semantic image provider failed"
                            ) from exc
                        response_trace_stage = _answer_trace_response_stage(
                            invocation.task_kind
                        )
                        if response_trace_stage is not None:
                            _record_answer_trace(
                                request_id=invocation.request_id,
                                stage=response_trace_stage,
                                heading=(
                                    f"Raw semantic provider response for "
                                    f"{invocation.task_kind.value}, attempt {local_attempt}"
                                ),
                                content=response.output_json,
                            )
                    else:
                        with use_trace(trace_for(invocation.request_id) or active_trace()):
                            response = provider.invoke(
                                prompt=prompt,
                                output_schema=schema,
                                binding=transport_binding,
                                cancellation=invocation.cancellation,
                            )
                        response_trace_stage = _answer_trace_response_stage(
                            invocation.task_kind
                        )
                        if response_trace_stage is not None:
                            _record_answer_trace(
                                request_id=invocation.request_id,
                                stage=response_trace_stage,
                                heading=(
                                    f"Raw semantic provider response for "
                                    f"{invocation.task_kind.value}, attempt {local_attempt}"
                                ),
                                content=response.output_json,
                            )
                    provider_completed_ns = time.perf_counter_ns()
                finally:
                    if capacity_lease is not None:
                        capacity_lease.release()
                if settle_first:
                    # The provider completed the call even if the proposal is invalid.
                    # Account for it exactly once before another reader may start.
                    usage = response.usage
                    if not usage.input_tokens or not usage.output_tokens or usage.usage_is_estimated:
                        raise SemanticBudgetExceededError("unknown usage for independent reading")
                    self._record_success(
                        usage, task_kind=binding.task_kind,
                        duration_seconds=max(0.0, self._clock() - attempt_started_clock),
                    )
                # The isolated direct study retains even a malformed first response, before parsing.
                if self.question_capture is not None:
                    self.question_capture(invocation, response.output_json)
                if len(response.output_json) > binding.maximum_output_chars:
                    raise SemanticInvalidOutputError(
                        "semantic provider output exceeds its character budget"
                    )
                base = registration.output_model
                model = None if invocation.independent_reading else self.question_annotations.get(invocation.task_kind)
                if model is None:
                    annotated = proposal = base.model_validate_json(response.output_json)
                else:
                    # Optional reporting must not turn a valid review into a failed
                    # answer or another provider call. Strip only registered extras.
                    try:
                        raw = json.loads(response.output_json)
                    except ValueError:
                        raw = None
                    ordinary = response.output_json
                    if isinstance(raw, dict):
                        for name in model.model_fields.keys() - base.model_fields.keys():
                            raw.pop(name, None)
                        ordinary = json.dumps(raw)
                    proposal = base.model_validate_json(ordinary)
                    try:
                        annotated = model.model_validate_json(response.output_json)
                    except ValidationError:
                        annotated = proposal
                if self.question_task_completed and not invocation.independent_reading:
                    self.question_task_completed(invocation.task_kind, annotated)
                if durable_handle is not None:
                    assert self.durable_attempt_runner is not None
                    self.durable_attempt_runner.complete(durable_handle)
                if not settle_first:
                    self._record_success(
                        response.usage,
                        task_kind=binding.task_kind,
                        duration_seconds=max(0.0, self._clock() - attempt_started_clock),
                    )
                duration_ms = (time.perf_counter_ns() - started) / 1_000_000
                output_digest = _digest_text(response.output_json)
                provenance = SemanticInvocationProvenance(
                    semantic_profile_id=self.semantic_profile_id,
                    task_kind=binding.task_kind,
                    task_contract_version=binding.task_contract_version,
                    prompt_version=binding.prompt_version,
                    output_schema_version=binding.output_schema_version,
                    output_schema_digest=schema_digest,
                    execution_identity=provider.identity,
                    observed_provider_revision=response.observed_provider_revision,
                )
                invocation_digest = invocation_receipt(
                    invocation.request_id, invocation.task_id, input_digest,
                    output_digest, provenance, local_attempt,
                )
                call_record = self._call_record(
                    invocation=invocation,
                    binding=binding,
                    response=response,
                    attempt_count=local_attempt,
                    duration_ms=(time.perf_counter_ns() - attempt_started) / 1_000_000,
                    input_digest=attempted_input_digest,
                    input_chars=len(prompt),
                    output_digest=output_digest,
                    failure_code=None,
                    provider_queue_ms=provider_queue_ms,
                    provider_started_ns=provider_started_ns,
                    provider_completed_ns=provider_completed_ns,
                    serving_disclosure_decision=serving_disclosure_decision,
                )
                self._append_audit_call_record(
                    call_record,
                    invocation=invocation,
                    invocation_ordinal=audit_invocation_ordinal,
                    raw_output_json=response.output_json,
                )
                result = SemanticInvocationResult(
                    request_id=invocation.request_id,
                    task_id=invocation.task_id,
                    proposal=proposal,
                    usage=response.usage,
                    duration_ms=duration_ms,
                    attempt_count=local_attempt,
                    input_digest=input_digest,
                    output_digest=output_digest,
                    invocation_digest=invocation_digest,
                    provenance=provenance,
                    raw_output_json=response.output_json,
                )
                if self.question_composed and invocation.task_kind in (
                    SemanticTaskKind.claim_extraction, SemanticTaskKind.fast_answer_draft,
                    SemanticTaskKind.answer_draft,
                ):
                    self.question_composed(invocation, invocation_digest)
                if audit_invocation_ordinal is not None:
                    self._append_invocation_audit_event(
                        invocation=invocation,
                        invocation_ordinal=audit_invocation_ordinal,
                        event_kind="owner_completed",
                        owner_invocation_ordinal=audit_invocation_ordinal,
                        result_invocation_digest=result.invocation_digest,
                        output_digest=result.output_digest,
                        output_characters=len(response.output_json),
                        output_utf8_bytes=len(response.output_json.encode("utf-8")),
                        provider_started_ns=provider_started_ns,
                        provider_completed_ns=provider_completed_ns,
                    )
                if self.enable_exact_in_run_reuse and not invocation.independent_reading:
                    with self._lock:
                        self._completed_invocations.setdefault(reuse_key, result)
                        if audit_invocation_ordinal is not None:
                            self._completed_invocation_owner_ordinals.setdefault(
                                reuse_key,
                                audit_invocation_ordinal,
                            )
                return result
            except SemanticProviderCancelledError as exc:
                _record_answer_trace_failure(
                    request_id=invocation.request_id,
                    task_kind=invocation.task_kind,
                    attempt=local_attempt,
                    failure_code="cancelled",
                    error=exc,
                )
                self._record_failure()
                self._append_failure_record(
                    invocation,
                    attempt_binding,
                    response,
                    local_attempt,
                    attempt_started,
                    attempted_input_digest,
                    "cancelled",
                    audit_invocation_ordinal=audit_invocation_ordinal,
                    input_chars=len(prompt),
                    provider_queue_ms=provider_queue_ms,
                    provider_started_ns=provider_started_ns,
                    provider_completed_ns=provider_completed_ns,
                    serving_disclosure_decision=serving_disclosure_decision,
                )
                self._settle_failed_invocation_reservation()
                raise SemanticCancellationError(
                    "semantic provider invocation was cancelled"
                ) from exc
            except SemanticPreDispatchRejectedError as exc:
                _record_answer_trace_failure(
                    request_id=invocation.request_id,
                    task_kind=invocation.task_kind,
                    attempt=local_attempt,
                    failure_code="pre_dispatch_rejected",
                    error=exc,
                )
                self._record_failure()
                self._append_failure_record(
                    invocation,
                    attempt_binding,
                    response,
                    local_attempt,
                    attempt_started,
                    attempted_input_digest,
                    "pre_dispatch_rejected",
                    audit_invocation_ordinal=audit_invocation_ordinal,
                    input_chars=len(prompt),
                    provider_queue_ms=provider_queue_ms,
                    provider_started_ns=provider_started_ns,
                    provider_completed_ns=provider_completed_ns,
                    provider_call=False,
                    serving_disclosure_decision=serving_disclosure_decision,
                )
                self._settle_failed_invocation_reservation()
                raise
            except SemanticProviderTimeoutError as exc:
                _record_answer_trace_failure(
                    request_id=invocation.request_id,
                    task_kind=invocation.task_kind,
                    attempt=local_attempt,
                    failure_code="timeout",
                    error=exc,
                )
                self._record_failure()
                self._append_failure_record(
                    invocation,
                    attempt_binding,
                    response,
                    local_attempt,
                    attempt_started,
                    attempted_input_digest,
                    "timeout",
                    audit_invocation_ordinal=audit_invocation_ordinal,
                    input_chars=len(prompt),
                    provider_queue_ms=provider_queue_ms,
                    provider_started_ns=provider_started_ns,
                    provider_completed_ns=provider_completed_ns,
                    serving_disclosure_decision=serving_disclosure_decision,
                )
                last_error = exc
                retry_reason = "timeout"
                if local_attempt == maximum_attempts:
                    self._settle_failed_invocation_reservation()
                    raise TimeoutError(
                        f"semantic provider invocation timed out after {local_attempt} attempts"
                    ) from exc
            except SemanticProviderUnavailableError as exc:
                _record_answer_trace_failure(
                    request_id=invocation.request_id,
                    task_kind=invocation.task_kind,
                    attempt=local_attempt,
                    failure_code="provider_unavailable",
                    error=exc,
                )
                self._record_failure()
                self._append_failure_record(
                    invocation,
                    attempt_binding,
                    response,
                    local_attempt,
                    attempt_started,
                    attempted_input_digest,
                    "provider_unavailable",
                    audit_invocation_ordinal=audit_invocation_ordinal,
                    input_chars=len(prompt),
                    provider_queue_ms=provider_queue_ms,
                    provider_started_ns=provider_started_ns,
                    provider_completed_ns=provider_completed_ns,
                    serving_disclosure_decision=serving_disclosure_decision,
                )
                self._settle_failed_invocation_reservation()
                raise
            except SemanticBudgetExceededError as exc:
                _record_answer_trace_failure(
                    request_id=invocation.request_id,
                    task_kind=invocation.task_kind,
                    attempt=local_attempt,
                    failure_code="budget_exceeded",
                    error=exc,
                )
                self._record_failure()
                self._append_failure_record(
                    invocation,
                    attempt_binding,
                    response,
                    local_attempt,
                    attempt_started,
                    attempted_input_digest,
                    "budget_exceeded",
                    audit_invocation_ordinal=audit_invocation_ordinal,
                    input_chars=len(prompt),
                    provider_queue_ms=provider_queue_ms,
                    provider_started_ns=provider_started_ns,
                    provider_completed_ns=provider_completed_ns,
                    serving_disclosure_decision=serving_disclosure_decision,
                )
                if response is None:
                    self._settle_failed_invocation_reservation()
                raise
            except (ValidationError, SemanticInvalidOutputError) as exc:
                _record_answer_trace(
                    request_id=invocation.request_id,
                    stage="rejected_model_outputs",
                    heading=f"Rejected {binding.task_kind.value} attempt {local_attempt}",
                    content=json.dumps({
                        "request_id": invocation.request_id,
                        "task_id": invocation.task_id,
                        "task_kind": binding.task_kind.value,
                        "attempt": local_attempt,
                        "binding": binding.model_dump(mode="json"),
                        "execution_identity": provider.identity.model_dump(mode="json"),
                        "output_mode": getattr(provider, "output_mode", None),
                        "execution_options": {
                            key: getattr(provider, key, None)
                            for key in ("context_tokens", "maximum_output_tokens", "thinking", "seed")
                        },
                        "prompt": prompt,
                        "output_schema": schema,
                        "output_model": registration.output_model.__name__,
                        "output_json": response.output_json if response is not None else None,
                        "input_tokens": response.usage.input_tokens if response is not None else None,
                        "output_tokens": response.usage.output_tokens if response is not None else None,
                        "error_type": type(exc).__name__,
                        "validation_errors": (
                            exc.errors(include_url=False, include_context=False, include_input=False)
                            if isinstance(exc, ValidationError) else [{"msg": str(exc)}]
                        ),
                    }, ensure_ascii=False),
                )
                _record_answer_trace_failure(
                    request_id=invocation.request_id,
                    task_kind=invocation.task_kind,
                    attempt=local_attempt,
                    failure_code="invalid_output",
                    error=exc,
                )
                if durable_handle is not None:
                    assert self.durable_attempt_runner is not None
                    self.durable_attempt_runner.invalid(
                        durable_handle,
                        reason_code="schema_invalid_output",
                    )
                self._record_failure()
                last_error = exc
                retry_reason = "invalid_output"
                schema_repair_hint = _schema_repair_hint(
                    exc,
                    planning_schema=(
                        schema
                        if attempt_binding.task_kind == SemanticTaskKind.question_plan
                        and attempt_binding.prompt_version in {
                            "ragi-answer-contract-prompt.v20",
                            "ragi-answer-contract-prompt.v21",
                            "ragi-answer-contract-prompt.v22",
                        }
                        else None
                    ),
                    field_specific=attempt_binding.task_kind != SemanticTaskKind.question_plan,
                    reference_anchor_repair=(
                        attempt_binding.task_kind == SemanticTaskKind.evidence_assessment
                        and attempt_binding.prompt_version in {
                            "ragi-evidence-assessment-prompt.v13",
                            "ragi-evidence-assessment-prompt.v14",
                            "ragi-evidence-assessment-prompt.v15",
                        }
                    ),
                )
                self._append_failure_record(
                    invocation,
                    attempt_binding,
                    response,
                    local_attempt,
                    attempt_started,
                    attempted_input_digest,
                    "invalid_output",
                    validation_failure_codes=_schema_failure_codes(exc),
                    audit_invocation_ordinal=audit_invocation_ordinal,
                    input_chars=len(prompt),
                    provider_queue_ms=provider_queue_ms,
                    provider_started_ns=provider_started_ns,
                    provider_completed_ns=provider_completed_ns,
                    serving_disclosure_decision=serving_disclosure_decision,
                )
                if local_attempt == maximum_attempts:
                    if response is None or not settle_first:
                        self._settle_failed_invocation_reservation()
                    raise SemanticInvalidOutputError(
                        "semantic provider returned schema-invalid output"
                    ) from exc
        raise SemanticInvalidOutputError(
            "semantic provider output validation failed"
        ) from last_error

    def _run_pre_dispatch_guard(
        self,
        *,
        invocation: SemanticInvocation,
        binding: SemanticTaskBinding,
        provider: SemanticProvider,
        prompt: str,
        output_schema_digest: str,
        attempt_ordinal: int,
        timeout_seconds: float,
    ) -> object | None:
        guard = self.pre_dispatch_guard
        if guard is None:
            return None
        source_disclosures = tuple(
            SemanticDisclosureEntry(
                document_id=item.document_id,
                source_artifact_id=item.source_artifact_id,
                source_kind=item.source_kind,
                source_digest=item.source_digest,
                source_characters=item.source_characters,
                transformation=item.transformation,
                prompt_start=item.prompt_start,
                prompt_end=item.prompt_end,
                prompt_fragment_digest=item.prompt_fragment_digest,
                prompt_fragment_characters=item.prompt_fragment_characters,
            )
            for item in invocation.source_disclosures
        )
        context = SemanticPreDispatchContext(
            semantic_profile_id=self.semantic_profile_id,
            request_id=invocation.request_id,
            task_id=invocation.task_id,
            task_kind=binding.task_kind,
            provider_identity=provider.identity,
            binding=binding,
            attempt_ordinal=attempt_ordinal,
            attempt_prompt_digest=_digest_text(prompt),
            attempt_prompt_characters=len(prompt),
            output_schema_digest=output_schema_digest,
            input_artifact_digests=invocation.input_artifact_digests,
            source_disclosures=source_disclosures,
            timeout_seconds=timeout_seconds,
            dispatch_target=(
                "durable_attempt_runner"
                if self.durable_attempt_runner is not None
                else "provider"
            ),
            context_bindings=self.pre_dispatch_context_bindings,
        )
        try:
            result = guard(context)
        except SemanticPreDispatchRejectedError:
            raise
        except Exception:
            raise SemanticPreDispatchRejectedError(
                "semantic pre-dispatch guard rejected the attempt"
            ) from None
        from super_rag.semantic.serving_disclosure_authority import (
            ServingDisclosureDecision,
            is_verified_serving_disclosure_decision,
        )

        if not isinstance(result, ServingDisclosureDecision) or not (
            is_verified_serving_disclosure_decision(result)
        ):
            raise SemanticPreDispatchRejectedError(
                "semantic pre-dispatch guard did not return a verified serving decision"
            )
        granted_binding = result.binding
        if (
            granted_binding.semantic_profile_id != context.semantic_profile_id
            or granted_binding.provider_id != context.provider_identity.provider.value
            or granted_binding.model_id != context.provider_identity.requested_model_id
        ):
            raise SemanticPreDispatchRejectedError(
                "serving disclosure decision does not match the semantic execution identity"
            )
        source_classes = {entry.source_kind for entry in context.source_disclosures}
        if source_classes != {granted_binding.source_class}:
            raise SemanticPreDispatchRejectedError(
                "serving disclosure decision does not match the disclosed source class"
            )
        binding_values = granted_binding.model_dump(mode="json")
        context_binding_aliases = {
            "active_body_digest": "application_body_digest",
            "generation_id": "active_generation_id",
            "generation_digest": "active_generation_digest",
        }
        for name, value in context.context_bindings:
            binding_name = context_binding_aliases.get(name, name)
            if binding_name not in binding_values or binding_values[binding_name] != value:
                raise SemanticPreDispatchRejectedError(
                    "serving disclosure decision does not match a runtime context binding"
                )
        return result

    def _validate_figure_dispatch(
        self,
        invocation: SemanticInvocation,
        provider: SemanticProvider,
    ) -> None:
        if invocation.task_kind != SemanticTaskKind.figure_interpretation:
            if invocation.image_path is not None:
                raise ValueError("non-figure semantic task cannot dispatch an image")
            return
        if self.maximum_figure_images_per_request == 0:
            raise SemanticPreDispatchRejectedError(
                "this question has no permission to dispatch figure images"
            )
        if (
            self.semantic_profile_id
            not in {
                "ragi-codex-semantic-pipeline.v78",
                "ragi-codex-semantic-pipeline.v79",
                "ragi-codex-semantic-pipeline.v80",
                "ragi-codex-semantic-pipeline.v81",
                "ragi-codex-semantic-pipeline.v82",
                "ragi-codex-semantic-pipeline.v83",
                "ragi-codex-semantic-pipeline.v84",
                "ragi-codex-semantic-pipeline.v85",
                "ragi-codex-semantic-pipeline.v86",
                "ragi-codex-semantic-pipeline.v87",
            }
            or invocation.figure_document_raw_digest
            not in self.authorized_figure_document_raw_digests
            or invocation.image_path is None
            or invocation.image_sha256 is None
            or invocation.input_artifact_digests != (invocation.image_sha256,)
        ):
            raise SemanticPreDispatchRejectedError(
                "figure interpretation is outside the authorized five-document pilot"
            )
        if self.semantic_profile_id in {
            "ragi-codex-semantic-pipeline.v81",
            "ragi-codex-semantic-pipeline.v82",
            "ragi-codex-semantic-pipeline.v83",
            "ragi-codex-semantic-pipeline.v84",
            "ragi-codex-semantic-pipeline.v85",
            "ragi-codex-semantic-pipeline.v86",
            "ragi-codex-semantic-pipeline.v87",
        } and (
            invocation.figure_source_binding is None
            or invocation.figure_call_stage is None
        ):
            pilot_version = self.semantic_profile_id.rsplit(".", 1)[-1]
            raise SemanticPreDispatchRejectedError(
                f"{pilot_version} figure interpretation requires authenticated source binding and stage"
            )
        if self.semantic_profile_id in {
            "ragi-codex-semantic-pipeline.v81",
            "ragi-codex-semantic-pipeline.v82",
            "ragi-codex-semantic-pipeline.v83",
            "ragi-codex-semantic-pipeline.v84",
            "ragi-codex-semantic-pipeline.v85",
            "ragi-codex-semantic-pipeline.v86",
            "ragi-codex-semantic-pipeline.v87",
        }:
            assert invocation.figure_source_binding is not None
            assert invocation.image_sha256 is not None
            pilot_version = self.semantic_profile_id.rsplit(".", 1)[-1]
            if invocation.task_id != referenced_figure_image_task_id(
                invocation.image_sha256
            ):
                raise SemanticPreDispatchRejectedError(
                    f"{pilot_version} figure interpretation requires its canonical image task id"
                )
            if len(invocation.source_disclosures) != 1:
                raise SemanticPreDispatchRejectedError(
                    f"{pilot_version} figure interpretation requires exactly one caption disclosure"
                )
            disclosure = invocation.source_disclosures[0]
            if (
                disclosure.document_id
                != invocation.figure_source_binding.document_id
                or disclosure.source_artifact_id
                != invocation.figure_source_binding.caption_evidence_id
                or disclosure.source_kind != "evidence_text"
            ):
                raise SemanticPreDispatchRejectedError(
                    f"{pilot_version} figure interpretation caption disclosure differs from its authenticated source binding"
                )
        identity = provider.identity
        if (
            identity.provider.value != "codex-cli"
            or identity.requested_model_id != "gpt-6-sol"
            or identity.reasoning_effort != "high"
        ):
            raise SemanticPreDispatchRejectedError(
                "figure interpretation requires GPT-6-Sol with high reasoning through Codex"
            )

    def _append_reuse_record(
        self,
        invocation: SemanticInvocation,
        reused: SemanticInvocationResult[BaseModel],
        *,
        audit_invocation_ordinal: int | None = None,
    ) -> None:
        reused_stage = _answer_trace_response_stage(invocation.task_kind)
        if reused_stage is not None:
            _record_answer_trace(
                request_id=invocation.request_id,
                stage=reused_stage,
                heading=f"Reused semantic result for task {invocation.task_id}",
                content=(
                    "No new model request was sent. "
                    f"Reused invocation digest: {reused.invocation_digest}\n"
                    f"Structured result:\n{reused.proposal.model_dump_json(indent=2)}"
                ),
            )
        binding = self.registrations[invocation.task_kind].for_invocation(invocation).binding
        provider = self.provider_for_task(invocation.task_kind)
        record = SemanticCallRecord(
            request_id=invocation.request_id,
            task_id=invocation.task_id,
            task_kind=binding.task_kind,
            semantic_profile_id=self.semantic_profile_id,
            provider=provider.identity.provider.value,
            requested_model_id=provider.identity.requested_model_id,
            prompt_version=binding.prompt_version,
            output_schema_version=binding.output_schema_version,
            attempt_count=reused.attempt_count,
            provider_call=False,
            reused_from_invocation_digest=reused.invocation_digest,
            completed=True,
            duration_ms=0,
            input_chars=len(invocation.prompt),
            output_chars=len(reused.proposal.model_dump_json()),
            input_digest=_digest_text(invocation.prompt),
            output_digest=reused.output_digest,
            input_tokens=0,
            output_tokens=0,
            failure_code=None,
            disclosure=self._call_disclosure(
                invocation=invocation,
                binding=binding,
                provider_invocation_started=False,
                attempt_count=reused.attempt_count,
                provider_call=False,
                input_digest=_digest_text(invocation.prompt),
                provider_started_ns=None,
                provider_completed_ns=None,
            ),
        )
        self._append_audit_call_record(
            record,
            invocation=invocation,
            invocation_ordinal=audit_invocation_ordinal,
            raw_output_json=reused.raw_output_json,
        )

    def _call_disclosure(
        self,
        *,
        invocation: SemanticInvocation,
        binding: SemanticTaskBinding,
        provider_invocation_started: bool,
        attempt_count: int,
        provider_call: bool,
        input_digest: str,
        provider_started_ns: int | None,
        provider_completed_ns: int | None,
        serving_disclosure_decision: object | None = None,
    ) -> SemanticCallDisclosureRecord:
        provider = self.provider_for_task(binding.task_kind)
        entries = (
            tuple(
                SemanticDisclosureEntry(
                    document_id=item.document_id,
                    source_artifact_id=item.source_artifact_id,
                    source_kind=item.source_kind,
                    source_digest=item.source_digest,
                    source_characters=item.source_characters,
                    transformation=item.transformation,
                    prompt_start=item.prompt_start,
                    prompt_end=item.prompt_end,
                    prompt_fragment_digest=item.prompt_fragment_digest,
                    prompt_fragment_characters=item.prompt_fragment_characters,
                )
                for item in invocation.source_disclosures
            )
            if provider_invocation_started
            else ()
        )
        call_binding_digest = _canonical_digest(
            {
                "request_id": invocation.request_id,
                "task_id": invocation.task_id,
                "task_kind": binding.task_kind.value,
                "semantic_profile_id": self.semantic_profile_id,
                "provider": provider.identity.provider.value,
                "requested_model_id": provider.identity.requested_model_id,
                "prompt_version": binding.prompt_version,
                "output_schema_version": binding.output_schema_version,
                "attempt_count": attempt_count,
                "provider_call": provider_call,
                "input_digest": input_digest,
                "provider_started_ns": provider_started_ns,
                "provider_completed_ns": provider_completed_ns,
            }
        )
        serving_disclosure_grant_digest: str | None = None
        serving_disclosure_decision_digest: str | None = None
        if serving_disclosure_decision is not None:
            from super_rag.semantic.serving_disclosure_authority import (
                ServingDisclosureDecision,
                is_verified_serving_disclosure_decision,
            )

            if not isinstance(serving_disclosure_decision, ServingDisclosureDecision) or not (
                is_verified_serving_disclosure_decision(serving_disclosure_decision)
            ):
                raise ValueError("semantic call disclosure received an unverified serving decision")
            if not provider_invocation_started:
                raise ValueError("semantic call disclosure proof lacks a provider invocation")
            serving_disclosure_grant_digest = serving_disclosure_decision.grant_digest
            serving_disclosure_decision_digest = serving_disclosure_decision.decision_digest
        schema_version: Literal[
            "ragi-semantic-call-disclosure.v1",
            "ragi-semantic-call-disclosure.v2",
        ] = (
            "ragi-semantic-call-disclosure.v2"
            if serving_disclosure_grant_digest is not None
            else "ragi-semantic-call-disclosure.v1"
        )
        payload = {
            "schema_version": schema_version,
            "disclosure_class": binding.disclosure_class.value,
            "authority": (
                self.disclosure_authority.model_dump(mode="json")
                if self.disclosure_authority is not None
                else None
            ),
            "provider_invocation_started": provider_invocation_started,
            "count_semantics": "conservative-provider-invocation-upper-bound.v1",
            "call_binding_digest": call_binding_digest,
            "entries": [item.model_dump(mode="json") for item in entries],
            "disclosed_characters": (
                sum(item.source_characters for item in entries)
                if provider_invocation_started
                else 0
            ),
            "transmitted_characters": (
                sum(item.prompt_fragment_characters for item in entries)
                if provider_invocation_started
                else 0
            ),
        }
        if (
            serving_disclosure_grant_digest is not None
            and serving_disclosure_decision_digest is not None
        ):
            payload["serving_disclosure_grant_digest"] = serving_disclosure_grant_digest
            payload["serving_disclosure_decision_digest"] = serving_disclosure_decision_digest
        return SemanticCallDisclosureRecord(
            schema_version=schema_version,
            disclosure_class=binding.disclosure_class.value,
            authority=self.disclosure_authority,
            provider_invocation_started=provider_invocation_started,
            call_binding_digest=call_binding_digest,
            entries=entries,
            disclosed_characters=(
                sum(item.source_characters for item in entries)
                if provider_invocation_started
                else 0
            ),
            transmitted_characters=(
                sum(item.prompt_fragment_characters for item in entries)
                if provider_invocation_started
                else 0
            ),
            serving_disclosure_grant_digest=serving_disclosure_grant_digest,
            serving_disclosure_decision_digest=serving_disclosure_decision_digest,
            disclosure_digest=_canonical_digest(payload),
        )

    def _disclosure_identity(self, invocation: SemanticInvocation) -> dict[str, object]:
        return {
            "authority": (
                self.disclosure_authority.model_dump(mode="json")
                if self.disclosure_authority is not None
                else None
            ),
            "entries": [
                item.model_dump(mode="json", exclude={"source_text"})
                for item in invocation.source_disclosures
            ],
        }

    def _reserve_attempt(self, required_wall: float = 0.0) -> None:
        with self._lock:
            if self.request_wall_extension is None and self._clock() >= self._wall_deadline:
                raise _WallTimeExhaustedError(0)
            lease_id = getattr(self._thread_context, "wave_lease_id", None)
            lease = self._wave_leases.get(lease_id) if lease_id is not None else None
            if lease is not None:
                if lease.closed or lease.reserved_attempts <= 0:
                    raise SemanticBudgetExceededError(
                        "semantic wave attempt reservation is exhausted"
                    )
            elif self._attempt_count + self._reserved_attempts >= self.budget.maximum_attempts:
                raise SemanticBudgetExceededError("semantic attempt budget is exhausted")
            if (
                lease is None
                and self._completed_call_count + self._reserved_completed_calls
                >= self.budget.maximum_completed_calls
            ):
                raise SemanticBudgetExceededError("semantic completed-call budget is exhausted")
            if (
                self._failed_attempt_count > 0
                and self._failed_attempt_count >= self.budget.maximum_failed_attempts
            ):
                raise SemanticBudgetExceededError("semantic failed-attempt budget is exhausted")
            remaining = self._wall_deadline - self._clock()
            # Transport still enforces the exact deadline. Allow for the time
            # spent returning from approval and re-entering this admission check.
            if remaining <= 0 or required_wall - remaining > 0.1:
                raise _WallTimeExhaustedError(max(0.0, required_wall - max(0.0, remaining)))
            if lease is not None:
                lease.reserved_attempts -= 1
                lease.consumed_attempts += 1
                self._reserved_attempts -= 1
            self._attempt_count += 1

    def _record_success(
        self,
        usage: SemanticProviderUsage,
        *,
        task_kind: SemanticTaskKind,
        duration_seconds: float,
    ) -> None:
        with self._lock:
            input_tokens = usage.input_tokens or 0
            output_tokens = usage.output_tokens or 0
            lease_id = getattr(self._thread_context, "wave_lease_id", None)
            lease = self._wave_leases.get(lease_id) if lease_id is not None else None
            reserved_input_after_settlement = self._reserved_input_tokens
            reserved_output_after_settlement = self._reserved_output_tokens
            if lease is not None:
                if lease.closed or lease.reserved_completed_calls <= 0:
                    raise SemanticBudgetExceededError(
                        "semantic wave completed-call reservation is exhausted"
                    )
                calls_before = lease.reserved_completed_calls
                input_release = (lease.reserved_input_tokens + calls_before - 1) // calls_before
                output_release = (lease.reserved_output_tokens + calls_before - 1) // calls_before
                reserved_input_after_settlement -= min(
                    input_release,
                    lease.reserved_input_tokens,
                )
                reserved_output_after_settlement -= min(
                    output_release,
                    lease.reserved_output_tokens,
                )
            if (
                self._input_tokens + reserved_input_after_settlement + input_tokens
                > self.budget.maximum_input_tokens
            ):
                raise SemanticBudgetExceededError("semantic input-token budget is exhausted")
            if (
                self._output_tokens + reserved_output_after_settlement + output_tokens
                > self.budget.maximum_output_tokens
            ):
                raise SemanticBudgetExceededError("semantic output-token budget is exhausted")
            if lease is not None:
                self._settle_lease_call_reservation_locked(
                    lease,
                    committed=True,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                )
            self._input_tokens += input_tokens
            self._output_tokens += output_tokens
            self._completed_call_count += 1
            self._observed_duration_seconds[task_kind].append(duration_seconds)
            self._observed_input_tokens[task_kind].append(input_tokens)
            self._observed_output_tokens[task_kind].append(output_tokens)

    def _settle_failed_invocation_reservation(self) -> None:
        with self._lock:
            lease_id = getattr(self._thread_context, "wave_lease_id", None)
            lease = self._wave_leases.get(lease_id) if lease_id is not None else None
            if lease is not None and lease.reserved_completed_calls > 0:
                self._settle_lease_call_reservation_locked(
                    lease,
                    committed=False,
                    input_tokens=0,
                    output_tokens=0,
                )

    def _settle_lease_call_reservation_locked(
        self,
        lease: _WaveLeaseLedger,
        *,
        committed: bool,
        input_tokens: int,
        output_tokens: int,
    ) -> None:
        if lease.closed or lease.reserved_completed_calls <= 0:
            raise SemanticBudgetExceededError(
                "semantic wave completed-call reservation is exhausted"
            )
        calls_before = lease.reserved_completed_calls
        input_release = (lease.reserved_input_tokens + calls_before - 1) // calls_before
        output_release = (lease.reserved_output_tokens + calls_before - 1) // calls_before
        wall_release = lease.reserved_wall_seconds / calls_before
        lease.reserved_completed_calls -= 1
        lease.reserved_input_tokens -= min(input_release, lease.reserved_input_tokens)
        lease.reserved_output_tokens -= min(output_release, lease.reserved_output_tokens)
        lease.reserved_wall_seconds = max(0.0, lease.reserved_wall_seconds - wall_release)
        self._reserved_completed_calls -= 1
        self._reserved_input_tokens -= min(input_release, self._reserved_input_tokens)
        self._reserved_output_tokens -= min(output_release, self._reserved_output_tokens)
        self._reserved_wall_seconds = max(0.0, self._reserved_wall_seconds - wall_release)
        if committed:
            lease.committed_calls += 1
            lease.committed_input_tokens += input_tokens
            lease.committed_output_tokens += output_tokens

    def _record_failure(self) -> None:
        with self._lock:
            self._failed_attempt_count += 1

    def _append_failure_record(
        self,
        invocation: SemanticInvocation,
        binding: SemanticTaskBinding,
        response: SemanticProviderResponse | None,
        attempt_count: int,
        started_ns: int,
        input_digest: str,
        failure_code: str,
        validation_failure_codes: tuple[str, ...] = (),
        audit_invocation_ordinal: int | None = None,
        input_chars: int | None = None,
        provider_queue_ms: float = 0,
        provider_started_ns: int | None = None,
        provider_completed_ns: int | None = None,
        provider_call: bool = True,
        serving_disclosure_decision: object | None = None,
    ) -> None:
        record = self._call_record(
            invocation=invocation,
            binding=binding,
            response=response,
            attempt_count=attempt_count,
            duration_ms=(time.perf_counter_ns() - started_ns) / 1_000_000,
            input_digest=input_digest,
            input_chars=input_chars or len(invocation.prompt),
            output_digest=(
                _digest_text(response.output_json) if response is not None else None
            ),
            failure_code=failure_code,
            validation_failure_codes=validation_failure_codes,
            provider_queue_ms=provider_queue_ms,
            provider_started_ns=provider_started_ns,
            provider_completed_ns=provider_completed_ns,
            provider_call=provider_call,
            serving_disclosure_decision=serving_disclosure_decision,
        )
        self._append_audit_call_record(
            record,
            invocation=invocation,
            invocation_ordinal=audit_invocation_ordinal,
            raw_output_json=response.output_json if response is not None else None,
        )

    def _call_record(
        self,
        *,
        invocation: SemanticInvocation,
        binding: SemanticTaskBinding,
        response: SemanticProviderResponse | None,
        attempt_count: int,
        duration_ms: float,
        input_digest: str,
        input_chars: int,
        output_digest: str | None,
        failure_code: str | None,
        validation_failure_codes: tuple[str, ...] = (),
        provider_queue_ms: float = 0,
        provider_started_ns: int | None = None,
        provider_completed_ns: int | None = None,
        provider_call: bool = True,
        serving_disclosure_decision: object | None = None,
    ) -> SemanticCallRecord:
        usage = response.usage if response is not None else SemanticProviderUsage()
        provider = self.provider_for_task(binding.task_kind)
        return SemanticCallRecord(
            request_id=invocation.request_id,
            task_id=invocation.task_id,
            task_kind=binding.task_kind,
            semantic_profile_id=self.semantic_profile_id,
            provider=provider.identity.provider.value,
            requested_model_id=provider.identity.requested_model_id,
            prompt_version=binding.prompt_version,
            output_schema_version=binding.output_schema_version,
            attempt_count=attempt_count,
            completed=failure_code is None,
            duration_ms=duration_ms,
            input_chars=input_chars,
            output_chars=len(response.output_json) if response is not None else 0,
            input_digest=input_digest,
            output_digest=output_digest,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            failure_code=failure_code,
            validation_failure_codes=validation_failure_codes,
            provider_queue_ms=provider_queue_ms,
            provider_started_ns=provider_started_ns,
            provider_completed_ns=provider_completed_ns,
            provider_call=provider_call,
            disclosure=self._call_disclosure(
                invocation=invocation,
                binding=binding,
                provider_invocation_started=provider_started_ns is not None,
                attempt_count=attempt_count,
                provider_call=provider_call,
                input_digest=input_digest,
                provider_started_ns=provider_started_ns,
                provider_completed_ns=provider_completed_ns,
                serving_disclosure_decision=(
                    serving_disclosure_decision
                    if provider_started_ns is not None
                    else None
                ),
            ),
        )


def strict_output_schema(schema: dict[str, object]) -> dict[str, object]:
    """Return the strict structured-output subset accepted by both providers."""

    normalized = copy.deepcopy(schema)

    def visit(value: object) -> None:
        if isinstance(value, dict):
            value.pop("default", None)
            properties = value.get("properties")
            if isinstance(properties, dict):
                value["required"] = list(properties)
                value["additionalProperties"] = False
            for nested in value.values():
                visit(nested)
        elif isinstance(value, list):
            for nested in value:
                visit(nested)

    visit(normalized)
    return normalized


def _schema_failure_codes(error: Exception) -> tuple[str, ...]:
    """Return bounded schema locations and error types without rejected content."""
    if not isinstance(error, ValidationError):
        return ()
    structural_errors: list[str] = []
    for detail in error.errors(include_url=False, include_context=False, include_input=False):
        error_type = str(detail.get("type", "schema_error"))
        location = (
            "$"
            if error_type == "extra_forbidden"
            else ".".join(str(part) for part in detail.get("loc", ())) or "$"
        )
        structural_errors.append(f"{location}:{error_type}")
    return tuple(structural_errors[:20])


def _schema_repair_hint(
    error: Exception, *, field_specific: bool = False, reference_anchor_repair: bool = False,
    planning_schema: dict[str, object] | None = None,
) -> str:
    """Give schema locations and allowlisted guidance, never rejected content."""

    if planning_schema is not None and isinstance(error, ValidationError):
        return _planning_repair_hint(error, planning_schema)
    structural_errors = _schema_failure_codes(error)
    if not structural_errors:
        return ""
    if not field_specific:
        return " Correct these schema locations: $:value_error."
    hint = " Correct these schema locations: " + ", ".join(structural_errors) + "."
    if reference_anchor_repair and "$:reference_requirement_anchor_mismatch" in structural_errors:
        hint += (
            " Every reference_context_requests evidence_alias must belong to the same "
            "requirement's requirement_coverage.evidence_aliases. Being selected for "
            "another requirement or listed as a candidate is not enough. Reassess the "
            "supplied native passages for that requirement and its specific gap. "
            "Do not add an alias merely to make a reference request valid. "
            "If no genuinely relevant admitted anchor contains the material reference, "
            "omit that request and preserve the gap. Quote one unique exact native "
            "source mention. Do not mark the gap covered before reading its target."
        )
    return hint


_PLANNING_REPAIR_GUIDANCE = {
    "extra_forbidden": "Remove fields not declared in the schema at this location.",
    "missing": "Include this required field using its exact schema name.",
    "json_invalid": "Return valid JSON without Markdown fences, commentary or surrounding text.",
    "json_type": "Return one JSON object.",
    "model_type": "Use an object with the fields declared in the schema.",
    "string_type": "Use a JSON string.",
    "bool_parsing": "Use a JSON boolean: true or false.",
    "bool_type": "Use a JSON boolean: true or false.",
    "tuple_type": "Use a JSON array.",
    "enum": "Use one of the values listed in the schema.",
    "literal_error": "Use one of the values listed in the schema.",
    "string_pattern_mismatch": "Match the field's schema pattern exactly.",
    "string_too_long": "Shorten the string to the schema's maximum length.",
    "string_too_short": "Meet the schema's minimum string length.",
    "too_long": "Keep the number of items within the schema's maximum.",
    "too_short": "Supply valid items to meet the schema's minimum.",
    "adaptive_context_document_target_missing": (
        "For document_complete, supply adaptive_context_document_ids copied exactly from the "
        "supplied navigation inventory. If no justified target is available, choose an "
        "appropriate supported context mode instead. Do not invent document identities."
    ),
    "adaptive_context_section_target_missing": (
        "For section_complete, supply adaptive_context_section_labels copied exactly from the "
        "supplied navigation inventory. If no justified target is available, choose an "
        "appropriate supported context mode instead. Do not invent section labels."
    ),
    "adaptive_context_modes_not_unique": "Use each adaptive_context_modes value only once.",
    "adaptive_context_document_identities_not_unique": "Do not repeat adaptive_context_document_ids.",
    "adaptive_context_section_labels_not_unique": "Do not repeat adaptive_context_section_labels.",
    "adaptive_context_decomposition_requires_multi_scope": (
        "When decomposed_scope_reading_required is true, include multi_scope in adaptive_context_modes."
    ),
    "question_plan_requirement_aliases_not_unique": "Give each requirement a unique alias.",
    "question_plan_unknown_dependency_alias": "Use only declared requirement aliases in dependency_aliases.",
    "question_plan_requirement_dependency_cycle": "Make requirement dependencies acyclic.",
    "question_plan_clarification_reason_missing": "Explain why clarification is required in clarification_reason.",
    "question_plan_answerable_requirements_missing": "Include at least one requirement when clarification is not required.",
    "retrieval_obligation_aliases_not_unique": "Give each retrieval obligation a unique alias.",
    "retrieval_obligation_unknown_requirement_alias": "Use only declared requirement aliases in parent_requirement_aliases.",
    "retrieval_obligation_requirement_bindings_not_unique": "Do not repeat parent_requirement_aliases within an obligation.",
    "retrieval_obligation_query_expansions_not_unique": "Make query_expansions unique across retrieval obligations.",
    "question_plan_material_retrieval_obligation_limit": "Include at most six material retrieval obligations.",
    "retrieval_obligation_question_anchor_incoherent": (
        "Supply question_anchor when explicit_question_subject is true; otherwise use null."
    ),
}


def _planning_repair_location(location: tuple[object, ...], schema: dict[str, object]) -> str:
    """Retain only paths proved by the schema, excluding model-supplied map keys."""
    def expand(node: object, depth: int = 0) -> list[dict[str, Any]]:
        if not isinstance(node, dict) or depth > 16:
            return []
        reference = node.get("$ref")
        if isinstance(reference, str) and reference.startswith("#/$defs/"):
            definitions = schema.get("$defs", {})
            if isinstance(definitions, dict):
                return expand(definitions.get(reference.removeprefix("#/$defs/")), depth + 1)
            return []
        alternatives = node.get("anyOf", node.get("oneOf"))
        if isinstance(alternatives, list):
            return [branch for item in alternatives for branch in expand(item, depth + 1)]
        return [node]

    nodes = expand(schema)
    parts: list[str] = []
    for part in location[:16]:
        children = []
        for node in nodes:
            properties = node.get("properties", {})
            if isinstance(part, str) and isinstance(properties, dict) and part in properties:
                children.extend(expand(properties[part]))
            elif type(part) is int and 0 <= part < 10_000 and node.get("type") == "array":
                children.extend(expand(node.get("items")))
        if not children:
            break
        parts.append(str(part))
        nodes = children
    return ".".join(parts) or "$"


def _planning_repair_hint(error: ValidationError, schema: dict[str, object]) -> str:
    """Describe bounded validation failures without trusting error messages or input."""
    hints: list[str] = []
    for detail in error.errors(include_url=False, include_context=False, include_input=False)[:20]:
        kind = detail["type"]
        location = detail.get("loc", ())
        if kind == "extra_forbidden":
            location = location[:-1]
        path = _planning_repair_location(location, schema)
        guidance = _PLANNING_REPAIR_GUIDANCE.get(kind)
        if guidance is None:
            kind = "schema_error"
            guidance = "Follow the field types and constraints in the supplied schema."
        hint = f"{path}:{kind}. {guidance}"
        if hint not in hints:
            hints.append(hint)
    return " Correct these planning errors:\n- " + "\n- ".join(hints)


__all__ = [
    "InMemorySemanticCallRecordSink",
    "SemanticBudgetExceededError",
    "SemanticBudgetReserveDecision",
    "SemanticCallDisclosureRecord",
    "SemanticCallRecord",
    "SemanticCancellationError",
    "SemanticDisclosureAuthority",
    "SemanticDisclosureEntry",
    "SemanticInvalidOutputError",
    "SemanticInvocation",
    "SemanticInvocationResult",
    "SemanticPreDispatchContext",
    "SemanticPreDispatchGuard",
    "SemanticPreDispatchRejectedError",
    "SemanticRuntime",
    "SemanticRuntimeBudget",
    "SemanticSourceDisclosure",
    "SemanticTaskRegistration",
    "bind_semantic_source_disclosures",
    "referenced_figure_image_task_id",
    "strict_output_schema",
]
