"""Dispatch authenticated referenced figures before evidence sufficiency.

Revalidate the figures selected from the text and return typed visual readings.
The evidence adapter decides which observations qualify as evidence.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from super_rag.retrieval.admission import AccessClass, DocumentStatus
from super_rag.retrieval.contracts import text_digest
from super_rag.retrieval.contracts.requirements import QuestionRequirementPlan
from super_rag.retrieval.referenced_figure_reading import (
    REFERENCED_FIGURE_READING_PROMPT_VERSION,
    REFERENCED_FIGURE_READING_SCHEMA_VERSION,
    REFERENCED_FIGURE_READING_TASK_CONTRACT_VERSION,
    ReferencedFigureReadingResponse,
    referenced_figure_image_task_id,
    referenced_figure_reading_prompt,
)
from super_rag.retrieval.referenced_figure_shortlist import (
    REFERENCED_FIGURE_SHORTLIST_IMAGE_BUDGET,
    REFERENCED_FIGURE_SHORTLIST_SELECTION_CONTRACT_V1,
    AuthenticatedReferencedFigureCandidateV2,
    ReferencedFigureSelectedImage,
    ReferencedFigureShortlistOutcome,
    ReferencedFigureShortlistOutcomeV2,
    ReferencedFigureShortlistOutcomeV3,
    ReferencedFigureShortlistSourceBinding,
    ReferencedFigureShortlistStatus,
    ReferencedFigureShortlistTraceSink,
    _authenticated_source_bindings_by_candidate,
    _uses_v1_selection_contract,
    build_authenticated_figure_candidate_roster_v2,
    build_referenced_figure_shortlist_request,
    referenced_figure_candidate_id,
    run_referenced_figure_shortlist,
    run_referenced_figure_shortlist_v2,
)
from super_rag.retrieval.referenced_figure_trace import (
    ReferencedFigureDispatchTerminalTracePayload,
    ReferencedFigureImageVerifiedTracePayload,
    ReferencedFigureLifecycleTraceEvent,
    ReferencedFigureLifecycleTraceSink,
    ReferencedFigureReadTerminalTracePayload,
    ReferencedFigureTraceBatchStatus,
    ReferencedFigureTraceIdentity,
    ReferencedFigureTraceReadStatus,
    ReferencedFigureTraceReadSummary,
)
from super_rag.semantic.contracts import SemanticProviderKind, SemanticTaskKind
from super_rag.semantic.providers import SemanticProviderUnavailableError
from super_rag.semantic.runtime import (
    SemanticBudgetExceededError,
    SemanticCancellationError,
    SemanticFigureCallStage,
    SemanticFigureSourceBinding,
    SemanticInvalidOutputError,
    SemanticInvocation,
    SemanticInvocationProvenance,
    SemanticPreDispatchRejectedError,
    SemanticRuntime,
    bind_semantic_source_disclosures,
)

if TYPE_CHECKING:
    from super_rag.library.figure_assets import ResolvedFigureAsset
    from super_rag.library.provider import (
        CaptionDiscoveryResolution,
        RawFigureReferenceResolution,
    )

_SHA256_PATTERN = r"^sha256:[0-9a-f]{64}$"
_PUBLIC_ACCESS_CLASSES = frozenset({AccessClass.public})
_PUBLIC_ACCESS_SCOPE = frozenset({"public"})
_FIGURE_INPUT_MARKER = "REFERENCED FIGURE INPUT JSON:\n"
_SOURCE_CAPTION_FIELD = '"source_caption":'


class ReferencedFigureRawRosterResolver(Protocol):
    """Resolve the provider's request-local raw roster through trusted stores."""

    def __call__(
        self,
        *,
        authorized_document_raw_digests: frozenset[str],
        allowed_access_classes: frozenset[AccessClass],
        allowed_access_scope: frozenset[str],
    ) -> tuple[RawFigureReferenceResolution, ...]: ...


class ReferencedFigureCaptionDiscoveryResolver(Protocol):
    """Resolve the request-local planned-query caption roster."""

    def __call__(
        self,
        *,
        authorized_document_raw_digests: frozenset[str],
        allowed_access_classes: frozenset[AccessClass],
        allowed_access_scope: frozenset[str],
    ) -> tuple[CaptionDiscoveryResolution, ...]: ...


class ReferencedFigureAssetResolver(Protocol):
    """Reopen one selected Marker asset immediately before image dispatch."""

    def __call__(
        self,
        *,
        generation_id: str,
        document_id: str,
        figure_element_id: str,
        authorized_document_raw_digests: frozenset[str],
    ) -> ResolvedFigureAsset | None: ...


class ReferencedFigureDispatchBatchStatus(StrEnum):
    empty = "empty"
    shortlist_failed = "shortlist_failed"
    complete = "complete"
    partial = "partial"
    cancelled = "cancelled"


class ReferencedFigureDispatchReadStatus(StrEnum):
    success = "success"
    revalidation_failed = "revalidation_failed"
    invalid_output = "invalid_output"
    unavailable = "unavailable"
    timeout = "timeout"
    budget_failure = "budget_failure"
    cancelled = "cancelled"
    dispatch_rejected = "dispatch_rejected"


_FAILURE_LIMITATION_BY_STATUS = {
    ReferencedFigureDispatchReadStatus.revalidation_failed: (
        "referenced_figure_dispatch_revalidation_failed"
    ),
    ReferencedFigureDispatchReadStatus.invalid_output: (
        "referenced_figure_dispatch_invalid_output"
    ),
    ReferencedFigureDispatchReadStatus.unavailable: (
        "referenced_figure_dispatch_unavailable"
    ),
    ReferencedFigureDispatchReadStatus.timeout: "referenced_figure_dispatch_timeout",
    ReferencedFigureDispatchReadStatus.budget_failure: (
        "referenced_figure_dispatch_budget_failure"
    ),
    ReferencedFigureDispatchReadStatus.cancelled: (
        "referenced_figure_dispatch_cancelled"
    ),
    ReferencedFigureDispatchReadStatus.dispatch_rejected: (
        "referenced_figure_dispatch_rejected"
    ),
}


class ReferencedFigureDispatchRead(BaseModel):
    """One content-safe result for a distinct selected image digest."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = Field(
        default="referenced-figure-dispatch-read.v1",
        pattern=r"^referenced-figure-dispatch-read\.v1$",
    )
    ordinal: int = Field(ge=1, le=3)
    status: ReferencedFigureDispatchReadStatus
    selected_image: ReferencedFigureSelectedImage
    source_bindings: tuple[ReferencedFigureShortlistSourceBinding, ...] = Field(
        min_length=1,
        max_length=128,
    )
    document_raw_digest: str = Field(pattern=_SHA256_PATTERN)
    figure_element_id: str = Field(min_length=1, max_length=500)
    caption_element_id: str = Field(min_length=1, max_length=500)
    caption_content_digest: str = Field(pattern=_SHA256_PATTERN)
    image_sha256: str = Field(pattern=_SHA256_PATTERN)
    asset_id: str = Field(pattern=r"^marker-figure-[0-9a-f]{64}$")
    runtime_invoke_count: int = Field(ge=0, le=1)
    response: ReferencedFigureReadingResponse | None = None
    attempt_count: int | None = Field(default=None, ge=1, le=1)
    output_digest: str | None = Field(default=None, pattern=_SHA256_PATTERN)
    invocation_digest: str | None = Field(default=None, pattern=_SHA256_PATTERN)
    provenance: SemanticInvocationProvenance | None = None
    limitation_code: str | None = Field(default=None, min_length=1, max_length=100)

    @model_validator(mode="after")
    def _read_is_closed(self) -> ReferencedFigureDispatchRead:
        if self.selected_image.image_sha256 != self.image_sha256:
            raise ValueError("dispatch read image digest differs from its selection")
        if tuple(item.candidate_id for item in self.source_bindings) != (
            self.selected_image.candidate_ids
        ):
            raise ValueError("dispatch read source bindings differ from selected candidates")
        if any(item.image_sha256 != self.image_sha256 for item in self.source_bindings):
            raise ValueError("dispatch read source binding differs from selected digest")
        dispatch_binding = self.source_bindings[0]
        if (
            dispatch_binding.candidate_id != self.selected_image.dispatch_candidate_id
            or dispatch_binding.caption_element_id != self.caption_element_id
            or dispatch_binding.caption_content_digest != self.caption_content_digest
            or self.asset_id
            != "marker-figure-" + self.image_sha256.removeprefix("sha256:")
        ):
            raise ValueError("dispatch read identity differs from its representative source")

        success_values = (
            self.response,
            self.attempt_count,
            self.output_digest,
            self.invocation_digest,
            self.provenance,
        )
        if self.status == ReferencedFigureDispatchReadStatus.success:
            if (
                self.runtime_invoke_count != 1
                or any(value is None for value in success_values)
                or self.limitation_code is not None
            ):
                raise ValueError("successful dispatch read requires one complete semantic result")
            assert self.provenance is not None
            identity = self.provenance.execution_identity
            if (
                self.provenance.task_kind != SemanticTaskKind.figure_interpretation
                or self.provenance.task_contract_version
                != REFERENCED_FIGURE_READING_TASK_CONTRACT_VERSION
                or self.provenance.prompt_version
                != REFERENCED_FIGURE_READING_PROMPT_VERSION
                or self.provenance.output_schema_version
                != REFERENCED_FIGURE_READING_SCHEMA_VERSION
                or identity.provider != SemanticProviderKind.codex_cli
                or identity.requested_model_id != "gpt-6-sol"
                or identity.reasoning_effort != "high"
            ):
                raise ValueError("successful dispatch read used an unapproved semantic route")
        elif (
            any(value is not None for value in success_values)
            or self.limitation_code is None
        ):
            raise ValueError("failed dispatch read cannot contain a semantic result")
        if self.status != ReferencedFigureDispatchReadStatus.success and (
            self.limitation_code != _FAILURE_LIMITATION_BY_STATUS[self.status]
        ):
            raise ValueError("failed dispatch read has the wrong limitation code")
        if (
            self.status == ReferencedFigureDispatchReadStatus.revalidation_failed
            and self.runtime_invoke_count != 0
        ):
            raise ValueError("asset revalidation failure cannot claim a runtime invocation")
        if self.status not in {
            ReferencedFigureDispatchReadStatus.revalidation_failed,
        } and self.status != ReferencedFigureDispatchReadStatus.success:
            if self.runtime_invoke_count != 1:
                raise ValueError("post-revalidation failure requires one runtime invocation")
        return self


class ReferencedFigureDispatchReadV2(ReferencedFigureDispatchRead):
    """Image reading bound to the caption-aware normalized candidate roster."""

    schema_version: Literal["referenced-figure-dispatch-read.v2"] = (
        "referenced-figure-dispatch-read.v2"
    )
    source_bindings: tuple[AuthenticatedReferencedFigureCandidateV2, ...] = Field(
        min_length=1, max_length=128  # type: ignore[assignment]
    )

    @model_validator(mode="after")
    def _normalized_sources_match_read(self) -> ReferencedFigureDispatchReadV2:
        representative = self.source_bindings[0]
        if (
            representative.document_raw_digest != self.document_raw_digest
            or representative.figure_element_id != self.figure_element_id
            or representative.asset_id != self.asset_id
            or representative.caption_element_id != self.caption_element_id
            or representative.caption_content_digest != self.caption_content_digest
        ):
            raise ValueError("caption-aware dispatch read differs from its source identity")
        return self


class ReferencedFigureDispatchBatch(BaseModel):
    """Typed handoff from image dispatch to the later evidence adapter."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = Field(
        default="referenced-figure-dispatch-batch.v1",
        pattern=r"^referenced-figure-dispatch-batch\.v1$",
    )
    request_id: str = Field(min_length=1, max_length=300)
    active_generation_id: str = Field(min_length=1, max_length=500)
    status: ReferencedFigureDispatchBatchStatus
    shortlist_outcome: ReferencedFigureShortlistOutcome | None = None
    reads: tuple[ReferencedFigureDispatchRead, ...] = Field(max_length=3)
    limitation_code: str | None = Field(default=None, min_length=1, max_length=100)

    @model_validator(mode="after")
    def _batch_is_closed(self) -> ReferencedFigureDispatchBatch:
        outcome = self.shortlist_outcome
        selection = outcome.selection if outcome is not None else None
        if outcome is not None and outcome.status == ReferencedFigureShortlistStatus.success:
            if selection is None:
                raise ValueError("successful shortlist lacks a selection")
            selected = selection.selected_images
            if tuple(item.selected_image for item in self.reads) != selected[: len(self.reads)]:
                raise ValueError("dispatch reads are not an ordered selection prefix")
        elif self.reads:
            raise ValueError("dispatch reads require a successful shortlist")

        if self.status == ReferencedFigureDispatchBatchStatus.empty:
            v2_successful_zero_selection = (
                isinstance(self, ReferencedFigureDispatchBatchV2)
                and outcome is not None
                and outcome.status == ReferencedFigureShortlistStatus.success
                and selection is not None
                and not selection.selected_images
            )
            if (
                outcome is None
                or (
                    outcome.status != ReferencedFigureShortlistStatus.empty
                    and not v2_successful_zero_selection
                )
                or self.reads
                or self.limitation_code is not None
            ):
                if isinstance(self, ReferencedFigureDispatchBatchV2):
                    raise ValueError(
                        "empty dispatch requires an empty or zero-selection shortlist"
                    )
                raise ValueError("empty dispatch requires an empty shortlist")
        elif self.status == ReferencedFigureDispatchBatchStatus.shortlist_failed:
            if self.reads or self.limitation_code is None:
                raise ValueError("failed dispatch shortlist requires one limitation")
            if outcome is not None and outcome.status in {
                ReferencedFigureShortlistStatus.empty,
                ReferencedFigureShortlistStatus.success,
            }:
                raise ValueError("failed dispatch cannot carry a usable shortlist")
        elif self.status == ReferencedFigureDispatchBatchStatus.complete:
            if (
                selection is None
                or len(self.reads) != len(selection.selected_images)
                or not self.reads
                or any(
                    item.status != ReferencedFigureDispatchReadStatus.success
                    for item in self.reads
                )
                or self.limitation_code is not None
            ):
                raise ValueError("complete dispatch requires every selected image to succeed")
        elif self.status == ReferencedFigureDispatchBatchStatus.partial:
            if (
                selection is None
                or len(self.reads) != len(selection.selected_images)
                or not self.reads
                or all(
                    item.status == ReferencedFigureDispatchReadStatus.success
                    for item in self.reads
                )
                or self.limitation_code != "referenced_figure_dispatch_partial"
            ):
                raise ValueError("partial dispatch requires a failed selected image")
        elif self.status == ReferencedFigureDispatchBatchStatus.cancelled:
            if self.limitation_code != "referenced_figure_dispatch_cancelled":
                raise ValueError("cancelled dispatch requires its exact limitation")
            if any(
                item.status == ReferencedFigureDispatchReadStatus.cancelled
                for item in self.reads[:-1]
            ):
                raise ValueError("only the terminal dispatch read may be cancelled")
            if outcome is None:
                if self.reads:
                    raise ValueError("pre-shortlist cancellation cannot contain reads")
            elif outcome.status == ReferencedFigureShortlistStatus.cancellation:
                if self.reads:
                    raise ValueError("shortlist cancellation cannot contain image reads")
            elif outcome.status == ReferencedFigureShortlistStatus.success:
                assert selection is not None
                completed_every_selected_image = len(self.reads) == len(
                    selection.selected_images
                )
                terminal_read_is_cancelled = bool(
                    self.reads
                    and self.reads[-1].status
                    == ReferencedFigureDispatchReadStatus.cancelled
                )
                if completed_every_selected_image and not terminal_read_is_cancelled:
                    raise ValueError(
                        "cancelled dispatch cannot contain a complete successful read set"
                    )
            else:
                raise ValueError("cancelled dispatch has an incompatible shortlist outcome")
        return self


class ReferencedFigureDispatchBatchV2(ReferencedFigureDispatchBatch):
    """Successor dispatch batch carrying a variable-budget shortlist outcome."""

    schema_version: str = Field(
        default="referenced-figure-dispatch-batch.v2",
        pattern=r"^referenced-figure-dispatch-batch\.v2$",
    )
    shortlist_outcome: ReferencedFigureShortlistOutcomeV2 | None = None


class ReferencedFigureDispatchBatchV3(ReferencedFigureDispatchBatchV2):
    """Caption-aware dispatch with a retained V3 shortlist and V2 image reads."""

    schema_version: Literal["referenced-figure-dispatch-batch.v3"] = (
        "referenced-figure-dispatch-batch.v3"
    )
    shortlist_outcome: ReferencedFigureShortlistOutcomeV3 | None = None
    reads: tuple[ReferencedFigureDispatchReadV2, ...] = Field(max_length=3)

    @model_validator(mode="after")
    def _reads_match_authenticated_roster(self) -> ReferencedFigureDispatchBatchV3:
        outcome = self.shortlist_outcome
        if outcome is None:
            if self.reads:
                raise ValueError("caption-aware reads lack a shortlist")
            return self
        authenticated = {item.candidate_id: item for item in outcome.authenticated_candidates}
        for read in self.reads:
            if any(
                binding.generation_id != self.active_generation_id
                or authenticated.get(binding.candidate_id) != binding
                for binding in read.source_bindings
            ):
                raise ValueError("caption-aware read differs from authenticated shortlist")
        return self


def _dispatch_batch(
    *,
    image_budget: int,
    uses_v1_contract: bool,
    request_id: str,
    active_generation_id: str,
    status: ReferencedFigureDispatchBatchStatus,
    reads: tuple[ReferencedFigureDispatchRead, ...],
    shortlist_outcome: (
        ReferencedFigureShortlistOutcome | ReferencedFigureShortlistOutcomeV2 | None
    ) = None,
    limitation_code: str | None = None,
) -> ReferencedFigureDispatchBatch | ReferencedFigureDispatchBatchV2:
    batch_model = (
        ReferencedFigureDispatchBatch
        if uses_v1_contract
        else ReferencedFigureDispatchBatchV2
    )
    return batch_model(
        request_id=request_id,
        active_generation_id=active_generation_id,
        status=status,
        shortlist_outcome=cast(
            ReferencedFigureShortlistOutcomeV2 | None,
            shortlist_outcome,
        ),
        reads=reads,
        limitation_code=limitation_code,
    )


def _cancelled_batch(
    *,
    request_id: str,
    active_generation_id: str,
    shortlist_outcome: (
        ReferencedFigureShortlistOutcome | ReferencedFigureShortlistOutcomeV2 | None
    ),
    reads: list[ReferencedFigureDispatchRead],
    image_budget: int = REFERENCED_FIGURE_SHORTLIST_IMAGE_BUDGET,
    uses_v1_contract: bool = True,
) -> ReferencedFigureDispatchBatch | ReferencedFigureDispatchBatchV2:
    return _dispatch_batch(
        image_budget=image_budget,
        uses_v1_contract=uses_v1_contract,
        request_id=request_id,
        active_generation_id=active_generation_id,
        status=ReferencedFigureDispatchBatchStatus.cancelled,
        shortlist_outcome=shortlist_outcome,
        reads=tuple(reads),
        limitation_code="referenced_figure_dispatch_cancelled",
    )


def _caption_disclosures(
    *,
    prompt: str,
    binding: ReferencedFigureShortlistSourceBinding | AuthenticatedReferencedFigureCandidateV2,
    caption: str,
):
    data_start = prompt.index(_FIGURE_INPUT_MARKER) + len(_FIGURE_INPUT_MARKER)
    caption_field = prompt.index(_SOURCE_CAPTION_FIELD, data_start)
    return bind_semantic_source_disclosures(
        prompt=prompt,
        sources=(
            (
                binding.document_id,
                binding.caption_artifact_id,
                "evidence_text",
                caption,
                json.dumps(caption, ensure_ascii=False),
            ),
        ),
        search_start=caption_field + len(_SOURCE_CAPTION_FIELD),
    )


def _original_resolution_by_candidate(
    resolutions: tuple[RawFigureReferenceResolution, ...],
) -> dict[str, RawFigureReferenceResolution]:
    resolved: dict[str, RawFigureReferenceResolution] = {}
    for resolution in resolutions:
        if not resolution.resolved:
            continue
        mention = resolution.mention
        candidate_id = referenced_figure_candidate_id(
            mention.generation_id,
            mention.document_id,
            mention.normalized_label,
        )
        if candidate_id in resolved:
            raise ValueError("resolved figure roster repeats a candidate identity")
        resolved[candidate_id] = resolution
    return resolved


def _validate_revalidated_asset(
    *,
    original: RawFigureReferenceResolution,
    fresh: ResolvedFigureAsset | None,
    selected: ReferencedFigureSelectedImage,
    bindings: tuple[ReferencedFigureShortlistSourceBinding, ...],
    active_generation_id: str,
    authorized_document_raw_digests: frozenset[str],
) -> ResolvedFigureAsset:
    caption = original.caption
    asset = original.asset
    if caption is None or asset is None or fresh is None:
        raise ValueError("selected figure asset is unavailable during revalidation")
    dispatch_binding = bindings[0]
    expected_origins = tuple(
        (
            origin.parent_representation_id,
            origin.source_leaf_ids,
            text_digest(origin.citing_excerpt),
            len(origin.citing_excerpt),
        )
        for origin in original.authenticated_origins
    )
    actual_origins = tuple(
        (
            origin.parent_artifact_id,
            origin.source_leaf_ids,
            origin.excerpt_digest,
            origin.excerpt_characters,
        )
        for origin in dispatch_binding.origins
    )
    if len(caption.source_leaf.element_ids) != 1:
        raise ValueError("selected caption must bind exactly one element")
    caption_element_id = caption.source_leaf.element_ids[0]
    if (
        original.rejection_reason is not None
        or not original.authenticated_origins
        or expected_origins != actual_origins
        or original.mention.generation_id != active_generation_id
        or dispatch_binding.generation_id != active_generation_id
        or dispatch_binding.document_id != original.mention.document_id
        or dispatch_binding.printed_label != original.mention.printed_label
        or dispatch_binding.normalized_label != original.mention.normalized_label
        or dispatch_binding.caption_artifact_id != caption.source_leaf.evidence_id
        or dispatch_binding.caption_leaf_id != caption.source_leaf.leaf_id
        or dispatch_binding.caption_element_id != caption_element_id
        or dispatch_binding.caption_content_digest != caption.source_leaf.content_digest
        or caption.source_leaf.source_modality != "caption"
        or caption.source_leaf.content_digest != text_digest(caption.source_text)
        or caption.source_policy.evidence_id != caption.source_leaf.evidence_id
        or caption.source_policy.generation_id != active_generation_id
        or caption.source_policy.document_id != original.mention.document_id
        or caption.source_policy.content_digest != caption.source_leaf.content_digest
        or caption.source_policy.access_class != AccessClass.public
        or caption.source_policy.document_status != DocumentStatus.active
        or asset.generation_id != active_generation_id
        or asset.document_id != original.mention.document_id
        or asset.document_raw_digest not in authorized_document_raw_digests
        or asset.caption_element_id != caption_element_id
        or asset.caption_text != caption.source_text
        or asset.image_sha256 != selected.image_sha256
        or asset.image_path.is_symlink()
        or not asset.image_path.is_file()
        or fresh.generation_id != asset.generation_id
        or fresh.document_id != asset.document_id
        or fresh.document_raw_digest != asset.document_raw_digest
        or fresh.figure_element_id != asset.figure_element_id
        or fresh.caption_element_id != asset.caption_element_id
        or fresh.caption_text != asset.caption_text
        or fresh.caption_text is None
        or text_digest(fresh.caption_text) != dispatch_binding.caption_content_digest
        or fresh.image_sha256 != asset.image_sha256
        or fresh.asset_id != asset.asset_id
        or fresh.asset_id
        != "marker-figure-" + selected.image_sha256.removeprefix("sha256:")
        or fresh.image_path != asset.image_path
        or fresh.image_path.is_symlink()
        or not fresh.image_path.is_file()
        or _image_file_digest(fresh.image_path) != fresh.image_sha256
    ):
        raise ValueError("selected figure asset changed during pre-dispatch revalidation")
    return fresh


def _image_file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()


def _failure_read(
    *,
    ordinal: int,
    status: ReferencedFigureDispatchReadStatus,
    selected: ReferencedFigureSelectedImage,
    bindings: tuple[ReferencedFigureShortlistSourceBinding, ...],
    original_asset: ResolvedFigureAsset,
    runtime_invoke_count: int,
    limitation_code: str,
) -> ReferencedFigureDispatchRead:
    dispatch_binding = bindings[0]
    return ReferencedFigureDispatchRead(
        ordinal=ordinal,
        status=status,
        selected_image=selected,
        source_bindings=bindings,
        document_raw_digest=original_asset.document_raw_digest,
        figure_element_id=original_asset.figure_element_id,
        caption_element_id=dispatch_binding.caption_element_id,
        caption_content_digest=dispatch_binding.caption_content_digest,
        image_sha256=selected.image_sha256,
        asset_id=original_asset.asset_id,
        runtime_invoke_count=runtime_invoke_count,
        limitation_code=limitation_code,
    )


def _trace_identity(
    *,
    ordinal: int,
    selected: ReferencedFigureSelectedImage,
    bindings: tuple[ReferencedFigureShortlistSourceBinding, ...],
    asset: ResolvedFigureAsset,
) -> ReferencedFigureTraceIdentity:
    binding = bindings[0]
    return ReferencedFigureTraceIdentity(
        ordinal=ordinal,
        task_id=referenced_figure_image_task_id(selected.image_sha256),
        selected_image=selected,
        document_raw_digest=asset.document_raw_digest,
        figure_element_id=asset.figure_element_id,
        caption_element_id=binding.caption_element_id,
        caption_content_digest=binding.caption_content_digest,
        image_sha256=selected.image_sha256,
        asset_id=asset.asset_id,
    )


def _validate_revalidated_asset_v2(
    *,
    binding: AuthenticatedReferencedFigureCandidateV2,
    originals: tuple[ResolvedFigureAsset, ...],
    fresh: ResolvedFigureAsset | None,
    active_generation_id: str,
    authorized_document_raw_digests: frozenset[str],
) -> ResolvedFigureAsset:
    """Reopen the exact normalized asset and verify the bytes before dispatch."""

    if fresh is None or not originals:
        raise ValueError("selected caption-aware image is unavailable")
    assets = (*originals, fresh)
    if any(
        asset.generation_id != active_generation_id
        or asset.generation_id != binding.generation_id
        or asset.document_id != binding.document_id
        or asset.document_raw_digest != binding.document_raw_digest
        or asset.document_raw_digest not in authorized_document_raw_digests
        or asset.figure_element_id != binding.figure_element_id
        or asset.caption_element_id != binding.caption_element_id
        or asset.caption_text != binding.full_caption
        or asset.image_sha256 != binding.image_sha256
        or asset.asset_id != binding.asset_id
        or asset.image_path != fresh.image_path
        or asset.image_path.is_symlink()
        or not asset.image_path.is_file()
        for asset in assets
    ) or _image_file_digest(fresh.image_path) != binding.image_sha256:
        raise ValueError("caption-aware image changed before dispatch")
    return fresh


def _failure_read_v2(
    *,
    ordinal: int,
    status: ReferencedFigureDispatchReadStatus,
    selected: ReferencedFigureSelectedImage,
    bindings: tuple[AuthenticatedReferencedFigureCandidateV2, ...],
    runtime_invoke_count: int,
) -> ReferencedFigureDispatchReadV2:
    representative = bindings[0]
    return ReferencedFigureDispatchReadV2(
        ordinal=ordinal,
        status=status,
        selected_image=selected,
        source_bindings=bindings,
        document_raw_digest=representative.document_raw_digest,
        figure_element_id=representative.figure_element_id,
        caption_element_id=representative.caption_element_id,
        caption_content_digest=representative.caption_content_digest,
        image_sha256=representative.image_sha256,
        asset_id=representative.asset_id,
        runtime_invoke_count=runtime_invoke_count,
        limitation_code=_FAILURE_LIMITATION_BY_STATUS[status],
    )


def _trace_identity_v2(
    *,
    ordinal: int,
    selected: ReferencedFigureSelectedImage,
    binding: AuthenticatedReferencedFigureCandidateV2,
) -> ReferencedFigureTraceIdentity:
    return ReferencedFigureTraceIdentity(
        ordinal=ordinal,
        task_id=referenced_figure_image_task_id(selected.image_sha256),
        selected_image=selected,
        document_raw_digest=binding.document_raw_digest,
        figure_element_id=binding.figure_element_id,
        caption_element_id=binding.caption_element_id,
        caption_content_digest=binding.caption_content_digest,
        image_sha256=binding.image_sha256,
        asset_id=binding.asset_id,
    )


def run_referenced_figure_dispatch(
    *,
    runtime: SemanticRuntime,
    request_id: str,
    question: str,
    requirement_plan: QuestionRequirementPlan,
    active_generation_id: str,
    authorized_document_raw_digests: frozenset[str],
    raw_roster_resolver: ReferencedFigureRawRosterResolver,
    asset_revalidator: ReferencedFigureAssetResolver,
    cancellation: threading.Event | None = None,
    shortlist_trace_sink: ReferencedFigureShortlistTraceSink | None = None,
    lifecycle_trace_sink: ReferencedFigureLifecycleTraceSink | None = None,
    image_budget: int = REFERENCED_FIGURE_SHORTLIST_IMAGE_BUDGET,
    selection_contract_version: Literal["v1", "v2"] = (
        REFERENCED_FIGURE_SHORTLIST_SELECTION_CONTRACT_V1
    ),
) -> ReferencedFigureDispatchBatch | ReferencedFigureDispatchBatchV2:
    """Resolve, shortlist, revalidate, and read selected figure images once."""

    uses_v1_contract = _uses_v1_selection_contract(
        selection_contract_version=selection_contract_version,
        image_budget=image_budget,
    )
    dispatch_started_ns = time.perf_counter_ns()

    def terminal(
        batch: ReferencedFigureDispatchBatch | ReferencedFigureDispatchBatchV2,
    ) -> ReferencedFigureDispatchBatch | ReferencedFigureDispatchBatchV2:
        if lifecycle_trace_sink is not None:
            lifecycle_trace_sink.append(
                ReferencedFigureLifecycleTraceEvent(
                    request_id=request_id,
                    payload=ReferencedFigureDispatchTerminalTracePayload(
                        status=ReferencedFigureTraceBatchStatus(batch.status.value),
                        reads=tuple(
                            ReferencedFigureTraceReadSummary(
                                ordinal=read.ordinal,
                                image_sha256=read.image_sha256,
                                status=ReferencedFigureTraceReadStatus(read.status.value),
                            )
                            for read in batch.reads
                        ),
                        duration_ms=(time.perf_counter_ns() - dispatch_started_ns)
                        / 1_000_000,
                        limitation_code=batch.limitation_code,
                    ),
                )
            )
        return batch

    def trace_read_terminal(
        read: ReferencedFigureDispatchRead,
        *,
        identity: ReferencedFigureTraceIdentity,
        prompt: str | None,
        started_ns: int,
    ) -> None:
        if lifecycle_trace_sink is None:
            return
        lifecycle_trace_sink.append(
            ReferencedFigureLifecycleTraceEvent(
                request_id=request_id,
                payload=ReferencedFigureReadTerminalTracePayload(
                    identity=identity,
                    status=ReferencedFigureTraceReadStatus(read.status.value),
                    image_digest_verified=(
                        read.status
                        != ReferencedFigureDispatchReadStatus.revalidation_failed
                    ),
                    prompt_digest=(text_digest(prompt) if prompt is not None else None),
                    prompt_characters=(len(prompt) if prompt is not None else None),
                    duration_ms=(time.perf_counter_ns() - started_ns) / 1_000_000,
                    runtime_invoke_count=read.runtime_invoke_count,
                    attempt_count=read.attempt_count,
                    output_digest=read.output_digest,
                    invocation_digest=read.invocation_digest,
                    parsed_response=read.response,
                    limitation_code=read.limitation_code,
                ),
            )
        )

    if not authorized_document_raw_digests or len(authorized_document_raw_digests) > 5:
        raise ValueError("referenced figure dispatch requires one to five authorized documents")
    if any(
        len(digest) != 71
        or not digest.startswith("sha256:")
        or any(character not in "0123456789abcdef" for character in digest[7:])
        for digest in authorized_document_raw_digests
    ):
        raise ValueError("referenced figure dispatch requires SHA-256 document digests")
    if not request_id or not active_generation_id:
        raise ValueError("referenced figure dispatch requires request and generation identities")
    selected_cancellation = cancellation or threading.Event()
    if selected_cancellation.is_set():
        return terminal(
            _cancelled_batch(
                request_id=request_id,
                active_generation_id=active_generation_id,
                shortlist_outcome=None,
                reads=[],
                image_budget=image_budget,
                uses_v1_contract=uses_v1_contract,
            )
        )

    try:
        resolutions = raw_roster_resolver(
            authorized_document_raw_digests=authorized_document_raw_digests,
            allowed_access_classes=_PUBLIC_ACCESS_CLASSES,
            allowed_access_scope=_PUBLIC_ACCESS_SCOPE,
        )
    except (OSError, RuntimeError, ValueError):
        return terminal(
            _dispatch_batch(
                image_budget=image_budget,
                uses_v1_contract=uses_v1_contract,
                request_id=request_id,
                active_generation_id=active_generation_id,
                status=ReferencedFigureDispatchBatchStatus.shortlist_failed,
                reads=(),
                limitation_code="referenced_figure_dispatch_roster_rejected",
            )
        )

    outcome = run_referenced_figure_shortlist(
        runtime=runtime,
        request_id=request_id,
        question=question,
        requirement_plan=requirement_plan,
        resolutions=resolutions,
        active_generation_id=active_generation_id,
        authorized_document_raw_digests=authorized_document_raw_digests,
        cancellation=selected_cancellation,
        trace_sink=shortlist_trace_sink,
        image_budget=image_budget,
        selection_contract_version=selection_contract_version,
    )
    try:
        outcome_model = (
            ReferencedFigureShortlistOutcome
            if uses_v1_contract
            else ReferencedFigureShortlistOutcomeV2
        )
        outcome = outcome_model.model_validate(
            outcome.model_dump(mode="python")
        )
    except (AttributeError, TypeError, ValidationError):
        return terminal(
            _dispatch_batch(
                image_budget=image_budget,
                uses_v1_contract=uses_v1_contract,
                request_id=request_id,
                active_generation_id=active_generation_id,
                status=ReferencedFigureDispatchBatchStatus.shortlist_failed,
                reads=(),
                limitation_code="referenced_figure_dispatch_invalid_shortlist",
            )
        )
    if outcome.status == ReferencedFigureShortlistStatus.empty:
        return terminal(
            _dispatch_batch(
                image_budget=image_budget,
                uses_v1_contract=uses_v1_contract,
                request_id=request_id,
                active_generation_id=active_generation_id,
                status=ReferencedFigureDispatchBatchStatus.empty,
                shortlist_outcome=outcome,
                reads=(),
            )
        )
    if outcome.status == ReferencedFigureShortlistStatus.cancellation:
        return terminal(
            _cancelled_batch(
                request_id=request_id,
                active_generation_id=active_generation_id,
                shortlist_outcome=outcome,
                reads=[],
                image_budget=image_budget,
                uses_v1_contract=uses_v1_contract,
            )
        )
    if outcome.status != ReferencedFigureShortlistStatus.success:
        return terminal(
            _dispatch_batch(
                image_budget=image_budget,
                uses_v1_contract=uses_v1_contract,
                request_id=request_id,
                active_generation_id=active_generation_id,
                status=ReferencedFigureDispatchBatchStatus.shortlist_failed,
                shortlist_outcome=outcome,
                reads=(),
                limitation_code=(
                    outcome.limitation_code
                    or "referenced_figure_dispatch_shortlist_failed"
                ),
            )
        )
    selection = outcome.selection
    assert selection is not None
    selected_images = selection.selected_images
    if selection.image_budget != image_budget:
        return terminal(
            _dispatch_batch(
                image_budget=image_budget,
                uses_v1_contract=uses_v1_contract,
                request_id=request_id,
                active_generation_id=active_generation_id,
                status=ReferencedFigureDispatchBatchStatus.shortlist_failed,
                reads=(),
                limitation_code="referenced_figure_dispatch_invalid_shortlist",
            )
        )
    if not selected_images:
        if uses_v1_contract:
            return terminal(
                _dispatch_batch(
                    image_budget=image_budget,
                    uses_v1_contract=True,
                    request_id=request_id,
                    active_generation_id=active_generation_id,
                    status=ReferencedFigureDispatchBatchStatus.shortlist_failed,
                    reads=(),
                    limitation_code="referenced_figure_dispatch_invalid_shortlist",
                )
            )
        return terminal(
            _dispatch_batch(
                image_budget=image_budget,
                uses_v1_contract=uses_v1_contract,
                request_id=request_id,
                active_generation_id=active_generation_id,
                status=ReferencedFigureDispatchBatchStatus.empty,
                shortlist_outcome=outcome,
                reads=(),
            )
        )
    if (
        len(selected_images) > image_budget
        or len({item.image_sha256 for item in selected_images}) != len(selected_images)
    ):
        return terminal(
            _dispatch_batch(
                image_budget=image_budget,
                uses_v1_contract=uses_v1_contract,
                request_id=request_id,
                active_generation_id=active_generation_id,
                status=ReferencedFigureDispatchBatchStatus.shortlist_failed,
                reads=(),
                limitation_code="referenced_figure_dispatch_invalid_shortlist",
            )
        )

    request = build_referenced_figure_shortlist_request(
        question=question,
        requirement_plan=requirement_plan,
        resolutions=resolutions,
        active_generation_id=active_generation_id,
        authorized_document_raw_digests=authorized_document_raw_digests,
    )
    if request is None:
        return terminal(
            _dispatch_batch(
                image_budget=image_budget,
                uses_v1_contract=uses_v1_contract,
                request_id=request_id,
                active_generation_id=active_generation_id,
                status=ReferencedFigureDispatchBatchStatus.shortlist_failed,
                reads=(),
                limitation_code="referenced_figure_dispatch_invalid_shortlist",
            )
        )
    source_binding_by_candidate = _authenticated_source_bindings_by_candidate(
        request=request,
        resolutions=resolutions,
        authorized_document_raw_digests=authorized_document_raw_digests,
    )
    original_by_candidate = _original_resolution_by_candidate(resolutions)
    reads: list[ReferencedFigureDispatchRead] = []

    for ordinal, selected in enumerate(selected_images, start=1):
        read_started_ns = time.perf_counter_ns()
        if selected_cancellation.is_set():
            return terminal(
                _cancelled_batch(
                    request_id=request_id,
                    active_generation_id=active_generation_id,
                    shortlist_outcome=outcome,
                    reads=reads,
                    image_budget=image_budget,
                    uses_v1_contract=uses_v1_contract,
                )
            )
        bindings: tuple[ReferencedFigureShortlistSourceBinding, ...] = ()
        original_asset: ResolvedFigureAsset | None = None
        try:
            bindings = tuple(
                source_binding_by_candidate[candidate_id]
                for candidate_id in selected.candidate_ids
            )
            original = original_by_candidate[selected.dispatch_candidate_id]
            original_asset = original.asset
            if original_asset is None:
                raise ValueError("selected figure lacks its original asset")
            fresh = asset_revalidator(
                generation_id=active_generation_id,
                document_id=bindings[0].document_id,
                figure_element_id=original_asset.figure_element_id,
                authorized_document_raw_digests=authorized_document_raw_digests,
            )
            fresh = _validate_revalidated_asset(
                original=original,
                fresh=fresh,
                selected=selected,
                bindings=bindings,
                active_generation_id=active_generation_id,
                authorized_document_raw_digests=authorized_document_raw_digests,
            )
        except (KeyError, OSError, RuntimeError, ValueError):
            if original_asset is None or not bindings:
                raise ValueError("shortlist dispatch identity is absent from its roster") from None
            read = _failure_read(
                ordinal=ordinal,
                status=ReferencedFigureDispatchReadStatus.revalidation_failed,
                selected=selected,
                bindings=bindings,
                original_asset=original_asset,
                runtime_invoke_count=0,
                limitation_code="referenced_figure_dispatch_revalidation_failed",
            )
            reads.append(read)
            trace_read_terminal(
                read,
                identity=_trace_identity(
                    ordinal=ordinal,
                    selected=selected,
                    bindings=bindings,
                    asset=original_asset,
                ),
                prompt=None,
                started_ns=read_started_ns,
            )
            continue

        if selected_cancellation.is_set():
            return terminal(
                _cancelled_batch(
                    request_id=request_id,
                    active_generation_id=active_generation_id,
                    shortlist_outcome=outcome,
                    reads=reads,
                    image_budget=image_budget,
                    uses_v1_contract=uses_v1_contract,
                )
            )
        assert fresh.caption_text is not None
        prompt = referenced_figure_reading_prompt(
            question=question,
            caption=fresh.caption_text,
        )
        identity = _trace_identity(
            ordinal=ordinal,
            selected=selected,
            bindings=bindings,
            asset=fresh,
        )
        if lifecycle_trace_sink is not None:
            lifecycle_trace_sink.append(
                ReferencedFigureLifecycleTraceEvent(
                    request_id=request_id,
                    payload=ReferencedFigureImageVerifiedTracePayload(
                        identity=identity,
                        exact_prompt=prompt,
                        prompt_digest=text_digest(prompt),
                        prompt_characters=len(prompt),
                        verification_duration_ms=(
                            time.perf_counter_ns() - read_started_ns
                        )
                        / 1_000_000,
                    ),
                )
            )
        disclosures = _caption_disclosures(
            prompt=prompt,
            binding=bindings[0],
            caption=fresh.caption_text,
        )
        invocation = SemanticInvocation(
            request_id=request_id,
            task_id=referenced_figure_image_task_id(fresh.image_sha256),
            task_kind=SemanticTaskKind.figure_interpretation,
            prompt=prompt,
            input_artifact_digests=(fresh.image_sha256,),
            image_path=fresh.image_path,
            image_sha256=fresh.image_sha256,
            figure_document_raw_digest=fresh.document_raw_digest,
            figure_call_stage=SemanticFigureCallStage.early,
            figure_source_binding=SemanticFigureSourceBinding(
                generation_id=fresh.generation_id,
                document_id=fresh.document_id,
                document_raw_digest=fresh.document_raw_digest,
                figure_element_id=fresh.figure_element_id,
                caption_element_id=bindings[0].caption_element_id,
                caption_evidence_id=bindings[0].caption_artifact_id,
                image_sha256=fresh.image_sha256,
                asset_id=fresh.asset_id,
            ),
            source_disclosures=disclosures,
            cancellation=selected_cancellation,
        )
        failure_status: ReferencedFigureDispatchReadStatus | None = None
        failure_code: str | None = None
        try:
            result = runtime.invoke(invocation)
        except SemanticCancellationError:
            read = _failure_read(
                ordinal=ordinal,
                status=ReferencedFigureDispatchReadStatus.cancelled,
                selected=selected,
                bindings=bindings,
                original_asset=fresh,
                runtime_invoke_count=1,
                limitation_code="referenced_figure_dispatch_cancelled",
            )
            reads.append(read)
            trace_read_terminal(
                read,
                identity=identity,
                prompt=prompt,
                started_ns=read_started_ns,
            )
            return terminal(
                _cancelled_batch(
                    request_id=request_id,
                    active_generation_id=active_generation_id,
                    shortlist_outcome=outcome,
                    reads=reads,
                    image_budget=image_budget,
                    uses_v1_contract=uses_v1_contract,
                )
            )
        except TimeoutError:
            failure_status = ReferencedFigureDispatchReadStatus.timeout
            failure_code = "referenced_figure_dispatch_timeout"
        except SemanticInvalidOutputError:
            failure_status = ReferencedFigureDispatchReadStatus.invalid_output
            failure_code = "referenced_figure_dispatch_invalid_output"
        except SemanticBudgetExceededError:
            failure_status = ReferencedFigureDispatchReadStatus.budget_failure
            failure_code = "referenced_figure_dispatch_budget_failure"
        except SemanticProviderUnavailableError:
            failure_status = ReferencedFigureDispatchReadStatus.unavailable
            failure_code = "referenced_figure_dispatch_unavailable"
        except SemanticPreDispatchRejectedError:
            failure_status = ReferencedFigureDispatchReadStatus.dispatch_rejected
            failure_code = "referenced_figure_dispatch_rejected"
        if failure_status is not None and failure_code is not None:
            read = _failure_read(
                ordinal=ordinal,
                status=failure_status,
                selected=selected,
                bindings=bindings,
                original_asset=fresh,
                runtime_invoke_count=1,
                limitation_code=failure_code,
            )
            reads.append(read)
            trace_read_terminal(
                read,
                identity=identity,
                prompt=prompt,
                started_ns=read_started_ns,
            )
            continue

        if (
            not isinstance(result.proposal, ReferencedFigureReadingResponse)
            or result.raw_output_json is None
            or result.output_digest != text_digest(result.raw_output_json)
            or result.attempt_count != 1
            or result.provenance.semantic_profile_id != runtime.semantic_profile_id
        ):
            read = _failure_read(
                ordinal=ordinal,
                status=ReferencedFigureDispatchReadStatus.invalid_output,
                selected=selected,
                bindings=bindings,
                original_asset=fresh,
                runtime_invoke_count=1,
                limitation_code="referenced_figure_dispatch_invalid_output",
            )
            reads.append(read)
            trace_read_terminal(
                read,
                identity=identity,
                prompt=prompt,
                started_ns=read_started_ns,
            )
            continue
        try:
            read = ReferencedFigureDispatchRead(
                ordinal=ordinal,
                status=ReferencedFigureDispatchReadStatus.success,
                selected_image=selected,
                source_bindings=bindings,
                document_raw_digest=fresh.document_raw_digest,
                figure_element_id=fresh.figure_element_id,
                caption_element_id=bindings[0].caption_element_id,
                caption_content_digest=bindings[0].caption_content_digest,
                image_sha256=fresh.image_sha256,
                asset_id=fresh.asset_id,
                runtime_invoke_count=1,
                response=result.proposal,
                attempt_count=result.attempt_count,
                output_digest=result.output_digest,
                invocation_digest=result.invocation_digest,
                provenance=result.provenance,
            )
            reads.append(read)
            trace_read_terminal(
                read,
                identity=identity,
                prompt=prompt,
                started_ns=read_started_ns,
            )
        except ValidationError:
            read = _failure_read(
                ordinal=ordinal,
                status=ReferencedFigureDispatchReadStatus.invalid_output,
                selected=selected,
                bindings=bindings,
                original_asset=fresh,
                runtime_invoke_count=1,
                limitation_code="referenced_figure_dispatch_invalid_output",
            )
            reads.append(read)
            trace_read_terminal(
                read,
                identity=identity,
                prompt=prompt,
                started_ns=read_started_ns,
            )

    failed = any(item.status != ReferencedFigureDispatchReadStatus.success for item in reads)
    return terminal(
        _dispatch_batch(
            image_budget=image_budget,
            uses_v1_contract=uses_v1_contract,
            request_id=request_id,
            active_generation_id=active_generation_id,
            status=(
                ReferencedFigureDispatchBatchStatus.partial
                if failed
                else ReferencedFigureDispatchBatchStatus.complete
            ),
            shortlist_outcome=outcome,
            reads=tuple(reads),
            limitation_code=("referenced_figure_dispatch_partial" if failed else None),
        )
    )


def run_referenced_figure_dispatch_v2(
    *,
    runtime: SemanticRuntime,
    request_id: str,
    question: str,
    requirement_plan: QuestionRequirementPlan,
    active_generation_id: str,
    authorized_document_raw_digests: frozenset[str],
    raw_roster_resolver: ReferencedFigureRawRosterResolver,
    caption_discovery_resolver: ReferencedFigureCaptionDiscoveryResolver,
    asset_revalidator: ReferencedFigureAssetResolver,
    cancellation: threading.Event | None = None,
    shortlist_trace_sink: ReferencedFigureShortlistTraceSink | None = None,
    lifecycle_trace_sink: ReferencedFigureLifecycleTraceSink | None = None,
    image_budget: int = REFERENCED_FIGURE_SHORTLIST_IMAGE_BUDGET,
    zero_image_budget_trace: Callable[[], None] | None = None,
) -> ReferencedFigureDispatchBatchV3:
    """Dispatch authenticated explicit and caption-discovered figures together."""

    _uses_v1_selection_contract(selection_contract_version="v2", image_budget=image_budget)
    started_ns = time.perf_counter_ns()

    def batch(
        status: ReferencedFigureDispatchBatchStatus,
        *,
        outcome: ReferencedFigureShortlistOutcomeV3 | None = None,
        reads: tuple[ReferencedFigureDispatchReadV2, ...] = (),
        limitation_code: str | None = None,
    ) -> ReferencedFigureDispatchBatchV3:
        return ReferencedFigureDispatchBatchV3(
            request_id=request_id,
            active_generation_id=active_generation_id,
            status=status,
            shortlist_outcome=outcome,
            reads=reads,
            limitation_code=limitation_code,
        )

    def terminal(result: ReferencedFigureDispatchBatchV3) -> ReferencedFigureDispatchBatchV3:
        if lifecycle_trace_sink is not None:
            lifecycle_trace_sink.append(
                ReferencedFigureLifecycleTraceEvent(
                    request_id=request_id,
                    payload=ReferencedFigureDispatchTerminalTracePayload(
                        status=ReferencedFigureTraceBatchStatus(result.status.value),
                        reads=tuple(
                            ReferencedFigureTraceReadSummary(
                                ordinal=read.ordinal,
                                image_sha256=read.image_sha256,
                                status=ReferencedFigureTraceReadStatus(read.status.value),
                            )
                            for read in result.reads
                        ),
                        duration_ms=(time.perf_counter_ns() - started_ns) / 1_000_000,
                        limitation_code=result.limitation_code,
                    ),
                )
            )
        return result

    def read_terminal(
        read: ReferencedFigureDispatchReadV2,
        *,
        identity: ReferencedFigureTraceIdentity,
        prompt: str | None,
        read_started_ns: int,
    ) -> None:
        if lifecycle_trace_sink is None:
            return
        lifecycle_trace_sink.append(
            ReferencedFigureLifecycleTraceEvent(
                request_id=request_id,
                payload=ReferencedFigureReadTerminalTracePayload(
                    identity=identity,
                    status=ReferencedFigureTraceReadStatus(read.status.value),
                    image_digest_verified=(
                        read.status != ReferencedFigureDispatchReadStatus.revalidation_failed
                    ),
                    prompt_digest=(text_digest(prompt) if prompt is not None else None),
                    prompt_characters=(len(prompt) if prompt is not None else None),
                    duration_ms=(time.perf_counter_ns() - read_started_ns) / 1_000_000,
                    runtime_invoke_count=read.runtime_invoke_count,
                    attempt_count=read.attempt_count,
                    output_digest=read.output_digest,
                    invocation_digest=read.invocation_digest,
                    parsed_response=read.response,
                    limitation_code=read.limitation_code,
                ),
            )
        )

    if not authorized_document_raw_digests or len(authorized_document_raw_digests) > 5:
        raise ValueError("referenced figure dispatch requires one to five authorized documents")
    if any(
        len(digest) != 71
        or not digest.startswith("sha256:")
        or any(character not in "0123456789abcdef" for character in digest[7:])
        for digest in authorized_document_raw_digests
    ):
        raise ValueError("referenced figure dispatch requires SHA-256 document digests")
    if not request_id or not active_generation_id:
        raise ValueError("referenced figure dispatch requires request and generation identities")
    selected_cancellation = cancellation or threading.Event()
    if selected_cancellation.is_set():
        return terminal(
            batch(
                ReferencedFigureDispatchBatchStatus.cancelled,
                limitation_code="referenced_figure_dispatch_cancelled",
            )
        )

    if image_budget == 0:
        if zero_image_budget_trace is not None:
            try:
                zero_image_budget_trace()
            except (OSError, RuntimeError, ValueError):
                return terminal(
                    batch(
                        ReferencedFigureDispatchBatchStatus.shortlist_failed,
                        limitation_code="referenced_figure_dispatch_roster_rejected",
                    )
                )
        resolutions: tuple[RawFigureReferenceResolution, ...] = ()
        discoveries: tuple[CaptionDiscoveryResolution, ...] = ()
    else:
        try:
            resolutions = raw_roster_resolver(
                authorized_document_raw_digests=authorized_document_raw_digests,
                allowed_access_classes=_PUBLIC_ACCESS_CLASSES,
                allowed_access_scope=_PUBLIC_ACCESS_SCOPE,
            )
            discoveries = caption_discovery_resolver(
                authorized_document_raw_digests=authorized_document_raw_digests,
                allowed_access_classes=_PUBLIC_ACCESS_CLASSES,
                allowed_access_scope=_PUBLIC_ACCESS_SCOPE,
            )
        except (OSError, RuntimeError, ValueError):
            return terminal(
                batch(
                    ReferencedFigureDispatchBatchStatus.shortlist_failed,
                    limitation_code="referenced_figure_dispatch_roster_rejected",
                )
            )

    outcome = run_referenced_figure_shortlist_v2(
        runtime=runtime,
        request_id=request_id,
        question=question,
        requirement_plan=requirement_plan,
        resolutions=resolutions,
        caption_discoveries=discoveries,
        active_generation_id=active_generation_id,
        authorized_document_raw_digests=authorized_document_raw_digests,
        cancellation=selected_cancellation,
        trace_sink=shortlist_trace_sink,
        image_budget=image_budget,
    )
    try:
        outcome = ReferencedFigureShortlistOutcomeV3.model_validate(
            outcome.model_dump(mode="python")
        )
    except (AttributeError, TypeError, ValidationError):
        return terminal(
            batch(
                ReferencedFigureDispatchBatchStatus.shortlist_failed,
                limitation_code="referenced_figure_dispatch_invalid_shortlist",
            )
        )
    if outcome.status == ReferencedFigureShortlistStatus.empty:
        return terminal(batch(ReferencedFigureDispatchBatchStatus.empty, outcome=outcome))
    if outcome.status == ReferencedFigureShortlistStatus.cancellation:
        return terminal(
            batch(
                ReferencedFigureDispatchBatchStatus.cancelled,
                outcome=outcome,
                limitation_code="referenced_figure_dispatch_cancelled",
            )
        )
    if outcome.status != ReferencedFigureShortlistStatus.success:
        return terminal(
            batch(
                ReferencedFigureDispatchBatchStatus.shortlist_failed,
                outcome=outcome,
                limitation_code=(
                    outcome.limitation_code or "referenced_figure_dispatch_shortlist_failed"
                ),
            )
        )

    selection = outcome.selection
    assert selection is not None
    selected_images = selection.selected_images
    if (
        selection.image_budget != image_budget
        or len(selected_images) > image_budget
        or len(selected_images) > 3
        or len({item.image_sha256 for item in selected_images}) != len(selected_images)
    ):
        return terminal(
            batch(
                ReferencedFigureDispatchBatchStatus.shortlist_failed,
                limitation_code="referenced_figure_dispatch_invalid_shortlist",
            )
        )

    try:
        authenticated_roster = build_authenticated_figure_candidate_roster_v2(
            resolutions=resolutions,
            caption_discoveries=discoveries,
            active_generation_id=active_generation_id,
            authorized_document_raw_digests=authorized_document_raw_digests,
        )
    except ValueError:
        authenticated_roster = ()
    if authenticated_roster != outcome.authenticated_candidates:
        return terminal(
            batch(
                ReferencedFigureDispatchBatchStatus.shortlist_failed,
                limitation_code="referenced_figure_dispatch_invalid_shortlist",
            )
        )
    if not selected_images:
        return terminal(batch(ReferencedFigureDispatchBatchStatus.empty, outcome=outcome))

    bindings_by_id = {item.candidate_id: item for item in authenticated_roster}
    original_assets: dict[str, list[ResolvedFigureAsset]] = {}
    for resolved in resolutions:
        if resolved.resolved:
            asset = resolved.asset
            assert asset is not None
            mention = resolved.mention
            candidate_id = referenced_figure_candidate_id(
                mention.generation_id, mention.document_id, mention.normalized_label
            )
            original_assets.setdefault(candidate_id, []).append(asset)
    for discovered in discoveries:
        if discovered.resolved:
            asset = discovered.asset
            assert asset is not None
            discovered_mention = discovered.mention
            candidate_id = referenced_figure_candidate_id(
                discovered_mention.generation_id,
                discovered_mention.document_id,
                discovered_mention.normalized_label,
            )
            original_assets.setdefault(candidate_id, []).append(asset)

    reads: list[ReferencedFigureDispatchReadV2] = []
    for ordinal, selected in enumerate(selected_images, start=1):
        read_started_ns = time.perf_counter_ns()
        if selected_cancellation.is_set():
            return terminal(
                batch(
                    ReferencedFigureDispatchBatchStatus.cancelled,
                    outcome=outcome,
                    reads=tuple(reads),
                    limitation_code="referenced_figure_dispatch_cancelled",
                )
            )
        try:
            bindings = tuple(bindings_by_id[item] for item in selected.candidate_ids)
        except KeyError:
            return terminal(
                batch(
                    ReferencedFigureDispatchBatchStatus.shortlist_failed,
                    limitation_code="referenced_figure_dispatch_invalid_shortlist",
                )
            )
        representative = bindings[0]
        identity = _trace_identity_v2(
            ordinal=ordinal, selected=selected, binding=representative
        )
        try:
            verified_assets = tuple(
                _validate_revalidated_asset_v2(
                    binding=binding,
                    originals=tuple(original_assets.get(binding.candidate_id, ())),
                    fresh=asset_revalidator(
                        generation_id=active_generation_id,
                        document_id=binding.document_id,
                        figure_element_id=binding.figure_element_id,
                        authorized_document_raw_digests=authorized_document_raw_digests,
                    ),
                    active_generation_id=active_generation_id,
                    authorized_document_raw_digests=authorized_document_raw_digests,
                )
                for binding in bindings
            )
            fresh = verified_assets[0]
        except (OSError, RuntimeError, ValueError):
            read = _failure_read_v2(
                ordinal=ordinal,
                status=ReferencedFigureDispatchReadStatus.revalidation_failed,
                selected=selected,
                bindings=bindings,
                runtime_invoke_count=0,
            )
            reads.append(read)
            read_terminal(
                read, identity=identity, prompt=None, read_started_ns=read_started_ns
            )
            continue

        if selected_cancellation.is_set():
            return terminal(
                batch(
                    ReferencedFigureDispatchBatchStatus.cancelled,
                    outcome=outcome,
                    reads=tuple(reads),
                    limitation_code="referenced_figure_dispatch_cancelled",
                )
            )
        assert fresh.caption_text is not None
        prompt = referenced_figure_reading_prompt(
            question=question, caption=fresh.caption_text
        )
        if lifecycle_trace_sink is not None:
            lifecycle_trace_sink.append(
                ReferencedFigureLifecycleTraceEvent(
                    request_id=request_id,
                    payload=ReferencedFigureImageVerifiedTracePayload(
                        identity=identity,
                        exact_prompt=prompt,
                        prompt_digest=text_digest(prompt),
                        prompt_characters=len(prompt),
                        verification_duration_ms=(time.perf_counter_ns() - read_started_ns)
                        / 1_000_000,
                    ),
                )
            )
        invocation = SemanticInvocation(
            request_id=request_id,
            task_id=referenced_figure_image_task_id(fresh.image_sha256),
            task_kind=SemanticTaskKind.figure_interpretation,
            prompt=prompt,
            input_artifact_digests=(fresh.image_sha256,),
            image_path=fresh.image_path,
            image_sha256=fresh.image_sha256,
            figure_document_raw_digest=fresh.document_raw_digest,
            figure_call_stage=SemanticFigureCallStage.early,
            figure_source_binding=SemanticFigureSourceBinding(
                generation_id=representative.generation_id,
                document_id=representative.document_id,
                document_raw_digest=representative.document_raw_digest,
                figure_element_id=representative.figure_element_id,
                caption_element_id=representative.caption_element_id,
                caption_evidence_id=representative.caption_artifact_id,
                image_sha256=representative.image_sha256,
                asset_id=representative.asset_id,
            ),
            source_disclosures=_caption_disclosures(
                prompt=prompt,
                binding=representative,
                caption=fresh.caption_text,
            ),
            cancellation=selected_cancellation,
        )
        try:
            result = runtime.invoke(invocation)
        except SemanticCancellationError:
            read = _failure_read_v2(
                ordinal=ordinal,
                status=ReferencedFigureDispatchReadStatus.cancelled,
                selected=selected,
                bindings=bindings,
                runtime_invoke_count=1,
            )
            reads.append(read)
            read_terminal(
                read, identity=identity, prompt=prompt, read_started_ns=read_started_ns
            )
            return terminal(
                batch(
                    ReferencedFigureDispatchBatchStatus.cancelled,
                    outcome=outcome,
                    reads=tuple(reads),
                    limitation_code="referenced_figure_dispatch_cancelled",
                )
            )
        except (
            TimeoutError,
            SemanticInvalidOutputError,
            SemanticBudgetExceededError,
            SemanticProviderUnavailableError,
            SemanticPreDispatchRejectedError,
        ) as exc:
            if isinstance(exc, TimeoutError):
                status = ReferencedFigureDispatchReadStatus.timeout
            elif isinstance(exc, SemanticInvalidOutputError):
                status = ReferencedFigureDispatchReadStatus.invalid_output
            elif isinstance(exc, SemanticBudgetExceededError):
                status = ReferencedFigureDispatchReadStatus.budget_failure
            elif isinstance(exc, SemanticProviderUnavailableError):
                status = ReferencedFigureDispatchReadStatus.unavailable
            else:
                status = ReferencedFigureDispatchReadStatus.dispatch_rejected
            read = _failure_read_v2(
                ordinal=ordinal,
                status=status,
                selected=selected,
                bindings=bindings,
                runtime_invoke_count=1,
            )
            reads.append(read)
            read_terminal(
                read, identity=identity, prompt=prompt, read_started_ns=read_started_ns
            )
            continue
        if (
            not isinstance(result.proposal, ReferencedFigureReadingResponse)
            or result.raw_output_json is None
            or result.output_digest != text_digest(result.raw_output_json)
            or result.attempt_count != 1
            or result.provenance.semantic_profile_id != runtime.semantic_profile_id
        ):
            read = _failure_read_v2(
                ordinal=ordinal,
                status=ReferencedFigureDispatchReadStatus.invalid_output,
                selected=selected,
                bindings=bindings,
                runtime_invoke_count=1,
            )
        else:
            try:
                read = ReferencedFigureDispatchReadV2(
                    ordinal=ordinal,
                    status=ReferencedFigureDispatchReadStatus.success,
                    selected_image=selected,
                    source_bindings=bindings,
                    document_raw_digest=representative.document_raw_digest,
                    figure_element_id=representative.figure_element_id,
                    caption_element_id=representative.caption_element_id,
                    caption_content_digest=representative.caption_content_digest,
                    image_sha256=representative.image_sha256,
                    asset_id=representative.asset_id,
                    runtime_invoke_count=1,
                    response=result.proposal,
                    attempt_count=result.attempt_count,
                    output_digest=result.output_digest,
                    invocation_digest=result.invocation_digest,
                    provenance=result.provenance,
                )
            except ValidationError:
                read = _failure_read_v2(
                    ordinal=ordinal,
                    status=ReferencedFigureDispatchReadStatus.invalid_output,
                    selected=selected,
                    bindings=bindings,
                    runtime_invoke_count=1,
                )
        reads.append(read)
        read_terminal(read, identity=identity, prompt=prompt, read_started_ns=read_started_ns)

    failed = any(read.status != ReferencedFigureDispatchReadStatus.success for read in reads)
    return terminal(
        batch(
            ReferencedFigureDispatchBatchStatus.partial
            if failed
            else ReferencedFigureDispatchBatchStatus.complete,
            outcome=outcome,
            reads=tuple(reads),
            limitation_code="referenced_figure_dispatch_partial" if failed else None,
        )
    )


__all__ = [
    "ReferencedFigureAssetResolver",
    "ReferencedFigureCaptionDiscoveryResolver",
    "ReferencedFigureDispatchBatch",
    "ReferencedFigureDispatchBatchStatus",
    "ReferencedFigureDispatchBatchV2",
    "ReferencedFigureDispatchBatchV3",
    "ReferencedFigureDispatchRead",
    "ReferencedFigureDispatchReadStatus",
    "ReferencedFigureDispatchReadV2",
    "ReferencedFigureRawRosterResolver",
    "run_referenced_figure_dispatch",
    "run_referenced_figure_dispatch_v2",
]
