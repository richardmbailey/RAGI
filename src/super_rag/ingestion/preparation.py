"""Immutable per-upload PDF preparation selection; importing starts no runtime."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.ingestion.components import ReconstructionRegistryProfile
from super_rag.ingestion.contracts import (
    CoverageStatus,
    DocumentIR,
    DocumentReconstructionRecord,
    ReconstructionLimits,
)

PdfExtractor = Literal["original", "marker"]
DEFAULT_MARKER_POLICY = Path.home() / ".local/share/ragi/marker-local-ocr-v1/policy-table-ocr-v3.json"
PDF_ORIGINAL_FALLBACK_ARTIFACT = "pdf-original-fallback"
PdfFallbackReason = Literal["marker_wall_clock_limit", "marker_unrepresented_list_structure"]


class PdfOriginalFallbackReceipt(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal["ragi-pdf-original-fallback.v1"] = "ragi-pdf-original-fallback.v1"
    reason: PdfFallbackReason
    marker_failure: str = Field(min_length=1, max_length=4000)
    document_id: str = Field(min_length=1)
    document_version: str = Field(min_length=1)
    raw_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    reconstruction_id: str = Field(min_length=1)
    coverage_status: CoverageStatus
    review_page_indexes: tuple[int, ...]
    excluded_page_indexes: tuple[int, ...]
    prohibited_claim_scopes: tuple[str, ...]
    marker_unrepresented_page_index: int | None = Field(default=None, ge=0)

    @property
    def permits_complete_document_scope(self) -> bool:
        return (
            self.reason != "marker_unrepresented_list_structure"
            and self.coverage_status == CoverageStatus.complete
            and not self.review_page_indexes
            and not self.excluded_page_indexes
            and not self.prohibited_claim_scopes
        )

    @property
    def unresolved_page_indexes(self) -> tuple[int, ...]:
        pages = set(self.review_page_indexes) | set(self.excluded_page_indexes)
        if self.marker_unrepresented_page_index is not None:
            pages.add(self.marker_unrepresented_page_index)
        return tuple(sorted(pages))

    def verify_reconstruction(self, document: DocumentIR, reconstruction: DocumentReconstructionRecord) -> None:
        if (
            self.document_id != document.document_id
            or self.document_version != document.document_version
            or self.raw_digest != document.raw_file_hash.digest
            or self.reconstruction_id != reconstruction.reconstruction_id
            or self.coverage_status != reconstruction.coverage_status
            or self.excluded_page_indexes != tuple(reconstruction.excluded_page_indexes)
            or self.prohibited_claim_scopes != tuple(reconstruction.prohibited_claim_scopes)
            or self.review_page_indexes != tuple(sorted({
                element.page_index for element in document.elements if element.requires_review
            }))
            or reconstruction.marker_native_artifact_hash is not None
            or (
                self.marker_unrepresented_page_index is not None
                and (
                    self.reason != "marker_unrepresented_list_structure"
                    or self.marker_unrepresented_page_index not in {page.page_index for page in document.pages}
                )
            )
        ):
            raise ValueError("Original fallback receipt differs from the published reconstruction")


class PdfPreparationPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal["ragi-pdf-preparation.v1"] = "ragi-pdf-preparation.v1"
    extractor: PdfExtractor = "original"
    policy_id: Literal[
        "original-poppler-tesseract.v1",
        "marker-local-ocr.v1",
        "marker-local-ocr.v2",
        "marker-local-ocr.v3",
    ] = "original-poppler-tesseract.v1"
    registry_profile: ReconstructionRegistryProfile = "reference.v1"
    limits: ReconstructionLimits = Field(default_factory=ReconstructionLimits)
    allow_http_link_annotations: bool = True
    native_layout_cross_check: bool = True
    marker_policy_path: str | None = None
    marker_policy_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    marker_original_fallback: bool = Field(default=False, exclude_if=lambda enabled: not enabled)

    @model_validator(mode="after")
    def _selection_is_closed(self) -> PdfPreparationPolicy:
        if self.extractor == "marker":
            if (
                self.policy_id
                not in {"marker-local-ocr.v1", "marker-local-ocr.v2", "marker-local-ocr.v3"}
                or not self.marker_policy_path
                or not self.marker_policy_sha256
            ):
                raise ValueError("Marker requires a pinned local OCR policy")
            if not Path(self.marker_policy_path).is_absolute():
                raise ValueError("Marker policy path must be absolute")
        elif (
            self.policy_id != "original-poppler-tesseract.v1"
            or self.marker_policy_path
            or self.marker_policy_sha256
            or self.marker_original_fallback
        ):
            raise ValueError("Original preparation cannot carry a Marker policy")
        return self


def bind_pdf_preparation(
    extractor: PdfExtractor = "original",
    *,
    marker_policy: Path = DEFAULT_MARKER_POLICY,
    registry_profile: ReconstructionRegistryProfile = "reference.v1",
    limits: ReconstructionLimits | None = None,
    allow_http_link_annotations: bool = True,
    native_layout_cross_check: bool = True,
    marker_original_fallback: bool = False,
) -> PdfPreparationPolicy:
    """Freeze settings before queue admission; no service/model discovery or start."""
    effective_limits = limits or ReconstructionLimits()
    if extractor == "marker":
        path = marker_policy.expanduser().absolute()
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 8 * 1024**2:
            raise ValueError("Marker local OCR policy is missing or unsafe")
        policy_bytes = path.read_bytes()
        payload = json.loads(policy_bytes)
        # Admission freezes bytes; runtime readiness validates the complete schema.
        version_two = (
            isinstance(payload, dict)
            and payload.get("schema_version") == "ragi-marker-local-ocr.v2"
        )
        version_three = (
            isinstance(payload, dict)
            and payload.get("schema_version") == "ragi-marker-local-ocr.v3"
        )
        return PdfPreparationPolicy(
            extractor=extractor,
            registry_profile=registry_profile,
            limits=effective_limits,
            allow_http_link_annotations=allow_http_link_annotations,
            native_layout_cross_check=native_layout_cross_check,
            policy_id="marker-local-ocr.v3"
            if version_three
            else ("marker-local-ocr.v2" if version_two else "marker-local-ocr.v1"),
            marker_policy_path=str(path),
            marker_policy_sha256=hashlib.sha256(policy_bytes).hexdigest(),
            marker_original_fallback=marker_original_fallback,
        )
    return PdfPreparationPolicy(
        extractor=extractor,
        registry_profile=registry_profile,
        limits=effective_limits,
        allow_http_link_annotations=allow_http_link_annotations,
        native_layout_cross_check=native_layout_cross_check,
        marker_original_fallback=marker_original_fallback,
    )


def check_marker_installation(policy_path: Path = DEFAULT_MARKER_POLICY) -> None:
    """Check the local policy and executable before offering Marker for new imports."""
    bind_pdf_preparation("marker", marker_policy=policy_path)
    policy = json.loads(policy_path.read_bytes())
    runtime = Path(policy["runtime_root"])
    if not runtime.is_absolute() or not (runtime / "venv/bin/marker_single").is_file():
        raise ValueError("the configured Marker installation is missing")
